"""Existing raw objects -> main-window fixed-share public-core account execution.

Input identity is caller-declared provenance. Prices, states, CA and historical
fees retain their existing semantics; this module does not establish source PIT.
"""
from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import date, datetime, time
from math import isfinite

from backtest_core.contracts.cash_policy import CashPolicy
from backtest_core.contracts.config import CostConfig, ExecutionConfig, PortfolioConfig
from backtest_core.contracts.enums import EventStatus, Side
from backtest_core.contracts.execution_feedback import ExecutionUpdate
from backtest_core.contracts.market import MarketBar
from backtest_core.contracts.order import OrderIntent
from backtest_core.contracts.order import QuantityRule as CoreQuantityRule
from backtest_core.contracts.predecision import PredecisionSnapshot
from backtest_core.contracts.protocols import AccountView, ExecutionObserver, MarketView, OrderStrategy
from backtest_core.contracts.result import EvaluationResult
from backtest_core.engine import run_account_backtest_from_orders
from backtest_core.ext.ashare_ca.ashare_io.raw_market_provider import CnnRawMarketDataProvider
from backtest_core.ext.ashare_ca.ca_core.corporate_actions import CorporateActionProvider

from backtest.cnn_adapter.benchmark import benchmark_window
from backtest.cnn_adapter.quantity_rules import QuantityRule, to_core_quantity_rule
from scripts.research.walkforward_actions import build_execution_calendar

MARKET_BINDING_VERSION = "dated_execution_quantity_v1"


def _days(values: Sequence[date]) -> tuple[date, ...]:
    result = tuple(values)
    if not result or any(type(day) is not date for day in result) or result != tuple(sorted(set(result))):
        raise ValueError("dates must be nonempty, pure, strictly increasing and unique")
    return result


def _shares(value: float) -> int:
    if isinstance(value, bool) or not isfinite(value) or value < 0 or int(value) != value:
        raise ValueError("quantity must remain an exact nonnegative integer number of shares")
    return int(value)


@dataclass(frozen=True)
class BoundEpisodeMarket:
    """References to existing inputs; only dates and caller identity are owned here."""
    provider: CnnRawMarketDataProvider
    states: Mapping
    actions: CorporateActionProvider | None
    calendar: tuple[date, ...]
    decision_dates: tuple[date, ...]
    requested_decision_dates: tuple[date, ...]
    benchmark: Mapping[str, float]
    benchmark_summary: Mapping
    main_start: date
    main_end: date
    quantity_resolver: Callable[[date, str], QuantityRule]
    cost_resolver: Callable[[date, str], CostConfig]
    input_identity: str
    run_id: str
    codes: frozenset[str] | None
    formal_actual: bool = field(default=False, init=False)

    def check_code(self, code: str) -> None:
        if not isinstance(code, str) or not code or self.codes is not None and code not in self.codes:
            raise ValueError("code lies outside the caller-declared episode code range")

    def quotes_for(self, snapshot: PredecisionSnapshot, codes: Sequence[str]) -> Mapping[str, MarketBar | None]:
        """Daily-close quotes at this run's actual snapshot cutoff; flags remain unmodified."""
        if (snapshot.run_id != self.run_id or snapshot.model_id != "portfolio-market-binding"
                or snapshot.trading_date not in self.calendar or snapshot.info_cutoff.utcoffset() is None
                or snapshot.info_cutoff != snapshot.signal_time):
            raise ValueError("quotes require this episode's actual same-point cutoff identity")
        result = {}
        for code in codes:
            self.check_code(code)
            result[code] = self.provider.get_bar(code, snapshot.trading_date)
        return result


def bind_episode_market(existing_provider: CnnRawMarketDataProvider, states: Mapping,
                        actions: CorporateActionProvider | None, calendar: Sequence[date],
                        benchmark: Mapping[str, float], *, main_start: date, main_end: date,
                        decision_dates: Sequence[date], quantity_resolver: Callable[[date, str], QuantityRule],
                        cost_resolver: Callable[[date, str], CostConfig],
                        input_identity: Mapping[str, object]) -> BoundEpisodeMarket:
    """Bind an existing HS300 calendar (including its prior anchor), with zero buffer."""
    days, decisions = _days(calendar), _days(decision_dates)
    if type(main_start) is not date or type(main_end) is not date or main_start >= main_end:
        raise ValueError("main window must contain at least two actual trading dates")
    if main_start not in days or main_end not in days or not set(decisions) <= set(days):
        raise ValueError("window endpoints and decisions must belong to the supplied calendar")
    if existing_provider.verified_states is not states:
        raise ValueError("provider must retain the exact supplied execution-state lookup")
    if existing_provider.signal_start > main_start or existing_provider.execution_end < main_end:
        raise ValueError("existing provider does not cover the bound main window")
    if actions is not None and not isinstance(actions, CorporateActionProvider):
        raise TypeError("actions must use the CorporateActionProvider route, not a second CA context")
    if not callable(quantity_resolver) or not callable(cost_resolver):
        raise TypeError("existing quantity and historical cost resolvers must be callable")
    execution = build_execution_calendar(days, signal_start=main_start, signal_end=main_end, buffer_days=0)
    main = execution[1:]
    if not set(decisions) <= set(main):
        raise ValueError("decision dates must lie in the main window")
    identity = json.dumps(dict(input_identity), sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    declaration = json.loads(identity)
    codes = declaration.get("codes")
    if codes is not None and (not isinstance(codes, list) or any(not isinstance(code, str) or not code for code in codes)
                              or len(set(codes)) != len(codes)):
        raise ValueError("caller-declared codes must be unique nonempty strings")
    for day in main:
        value = benchmark.get(day.isoformat())
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value) or value <= 0:
            raise ValueError("benchmark must cover every main-window close with positive finite values")
    summary = benchmark_window(benchmark, [day.isoformat() for day in main])
    run_payload = json.dumps([MARKET_BINDING_VERSION, identity, [day.isoformat() for day in main], [day.isoformat() for day in decisions]])
    run_id = "bound-market:" + hashlib.sha256(run_payload.encode()).hexdigest()
    return BoundEpisodeMarket(existing_provider, states, actions, main,
        tuple(day for day in decisions if day != main_end), decisions, benchmark, summary,
        main_start, main_end, quantity_resolver, cost_resolver, identity, run_id,
        None if codes is None else frozenset(codes))


class _EngineMarket:
    def __init__(self, binding: BoundEpisodeMarket):
        self.binding = binding

    def get_bar(self, instrument_id: str, trading_date: date) -> MarketBar | None:
        self.binding.check_code(instrument_id)
        if trading_date > self.binding.main_end:
            raise ValueError("engine market cannot read a post-main buffer bar")
        return self.binding.provider.get_bar(instrument_id, trading_date)

    def get_history(self, instrument_id: str, end_date: date, lookback_days: int) -> Sequence[MarketBar]:
        self.binding.check_code(instrument_id)
        if end_date > self.binding.main_end:
            raise ValueError("engine history cannot extend into a post-main buffer")
        return self.binding.provider.get_history(instrument_id, end_date, lookback_days)


class _CutoffMarket:
    def __init__(self, market: MarketView, binding: BoundEpisodeMarket, cutoff: date):
        self._market, self._binding, self._cutoff = market, binding, cutoff

    def get_bars(self, instrument_ids: str | Sequence[str], start: date, end: date,
                 interval: str = "1d") -> Mapping[str, Sequence[MarketBar]]:
        if type(start) is not date or type(end) is not date or start > end or end > self._cutoff:
            raise ValueError("actor market request must remain at or before its current cutoff")
        for code in (instrument_ids,) if isinstance(instrument_ids, str) else instrument_ids:
            self._binding.check_code(code)
        bars = self._market.get_bars(instrument_ids, start, end, interval)
        if any(bar.trading_date > self._cutoff for series in bars.values() for bar in series):
            raise ValueError("future bar returned through the current-cutoff view")
        return bars


def _source_rule(binding: BoundEpisodeMarket, day: date, code: str, side: Side) -> QuantityRule:
    binding.check_code(code)
    source = binding.quantity_resolver(day, code)
    to_core_quantity_rule(source, day, side)
    return source


class _BoundStrategy:
    def __init__(self, binding: BoundEpisodeMarket, strategy: OrderStrategy):
        self.binding, self.strategy = binding, strategy

    def orders_for(self, *, trading_date: date, signal_time: datetime,
                   account: AccountView, market: MarketView) -> Sequence[OrderIntent]:
        if trading_date not in self.binding.decision_dates:
            return ()
        execution_day = self.binding.calendar[self.binding.calendar.index(trading_date) + 1]
        orders = tuple(self.strategy.orders_for(trading_date=trading_date, signal_time=signal_time,
            account=account, market=_CutoffMarket(market, self.binding, trading_date)))
        for order in orders:
            self.binding.check_code(order.instrument_id)
            if order.shares is None or order.cash_amount is not None:
                raise ValueError("bound entry accepts explicit fixed-share intents, not cash-amount sizing")
            position = account.positions.get(order.instrument_id)
            # This checks the submitted full-position/partial quantity only;
            # execution availability is adjudicated by core at its real clock.
            available = 0 if position is None else _shares(position.shares)
            _source_rule(self.binding, execution_day, order.instrument_id, order.side).validate(
                order.side, order.shares, execution_day, available_shares=available)
        return orders


class _QuantityAudit:
    def __init__(self, delegate: ExecutionObserver | None, rules: Mapping[tuple[date, str, Side], QuantityRule]):
        self.delegate, self.rules = delegate, rules

    def on_update(self, update: ExecutionUpdate) -> None:
        if self.delegate is not None:
            self.delegate.on_update(update)
        trade = update.trade
        if trade is not None and trade.status in (EventStatus.FILLED, EventStatus.FORCED_EXIT):
            code = trade.instrument_id
            available = max(0, update.pre_state.positions.get(code, 0) - update.pre_state.locked.get(code, 0))
            # Core enforces the actual execution-date grid before committing.
            # Audit uses that same resolved source, never a replacement rule.
            self.rules[update.trading_date, code, trade.side].validate(
                trade.side, _shares(trade.shares), update.trading_date, available_shares=_shares(available))


def _bound_quantity_execution(binding: BoundEpisodeMarket, observer: ExecutionObserver | None = None):
    """One sourced execution-date resolver and its corresponding leaf/delegate audit."""
    rules: dict[tuple[date, str, Side], QuantityRule] = {}
    def resolve(day: date, code: str, side: Side) -> CoreQuantityRule:
        source = _source_rule(binding, day, code, side)
        rules[day, code, side] = source
        return to_core_quantity_rule(source, day, side)
    return resolve, _QuantityAudit(observer, rules), rules


def _bound_quantity_provenance(rules: Mapping[tuple[date, str, Side], QuantityRule]) -> dict[str, str]:
    audit = [{"execution_date": day.isoformat(), "code": code, "side": side.value, "source_id": source.source_id,
        "effective_from": source.effective_from.isoformat(), "effective_through": source.effective_through.isoformat(),
        "minimum": source.minimum, "step": source.step, "maximum": source.maximum}
        for (day, code, side), source in rules.items()]
    return {"market_binding_version": MARKET_BINDING_VERSION,
            "quantity_rule_sources": json.dumps(audit, sort_keys=True, separators=(",", ":"))}


def run_bound_market_account(binding: BoundEpisodeMarket, *, strategy: OrderStrategy,
                             predecision_callback: Callable[[PredecisionSnapshot], object] | None,
                             observer: ExecutionObserver | None, initial_cash: float,
                             cash_policy: CashPolicy | None = None,
                             cash_policy_preflight: bool = False) -> EvaluationResult:
    """Run only bound main dates and final mark; callback/account DTO identity is core-owned.

    Core resolves sourced rules at actual execution-day buy/sell attempts and
    applies that grid to affordability, capacity clipping, preview and commit.
    Fixed-share cash insufficiency retains native whole-order rejection.
    """
    if isinstance(initial_cash, bool) or not isfinite(initial_cash) or initial_cash <= 0:
        raise ValueError("initial_cash must be positive and finite")
    if type(cash_policy_preflight) is not bool:
        raise TypeError("cash_policy_preflight must be bool")
    resolve, quantity_audit, rules = _bound_quantity_execution(binding, observer)
    actions = binding.actions
    action_hook = None if actions is None else lambda day: actions.account_operations_for_day(
        day, period_id=binding.run_id, tax_policy="pretax")
    result = run_account_backtest_from_orders(
        execution_calendar=binding.calendar, signal_dates=binding.decision_dates,
        evaluation_end=binding.main_end, stop_after_close=binding.main_end,
        strategy=_BoundStrategy(binding, strategy), market=_EngineMarket(binding),
        execution_config=ExecutionConfig(final_liquidation="mark"),
        portfolio_config=PortfolioConfig(), cost_config_resolver=binding.cost_resolver,
        account_actions_provider=action_hook, predecision_callback=predecision_callback,
        observer=quantity_audit, run_id=binding.run_id, model_id="portfolio-market-binding",
        initial_capital=initial_cash, signal_time_of_day=time(15, 0),
        cash_policy=cash_policy, cash_policy_preflight=cash_policy_preflight,
        quantity_rule_resolver=resolve)
    return replace(result, provenance={**result.provenance, **_bound_quantity_provenance(rules)})
