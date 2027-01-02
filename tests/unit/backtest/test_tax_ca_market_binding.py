"""Own in-memory dated-rule/unique-tax-owner controls; no real source or learning."""
import hashlib
import json
import unittest
from dataclasses import replace
from datetime import date, datetime, time
from decimal import Decimal
from types import MappingProxyType
from typing import Any
from zoneinfo import ZoneInfo

from backtest_core.contracts import CostConfig, ExecutionConfig, PortfolioConfig, Side
from backtest_core.contracts.cash_policy import CashPhase
from backtest_core.contracts.execution_feedback import ExecutionPhase
from backtest_core.contracts.order import OrderIntent
from backtest_core.engine import run_account_backtest_from_orders
from backtest_core.ext.ashare_ca.ashare_io.raw_market_provider import CnnRawMarketDataProvider
from backtest_core.ext.ashare_ca.ca_core.snapshot_loader import CorporateActionSnapshot, descriptor_from_row
from backtest_core.ext.ashare_ca.ca_core.tax_binding import BindingScope, CashSourceFact
from backtest_core.ext.ashare_ca.ca_core.tax_delegation import (
    SourceCoverage,
    build_tax_delegation_plan,
    execution_calendar_sha256,
)
from backtest_core.ext.ashare_ca.tax_exec.tax_cash_policy import StatutoryTaxCashPolicy
from backtest_core.ext.ashare_ca.tax_exec.tax_execution import TaxExecutionState
from backtest_core.ext.ashare_ca.tax_ledger.contracts import OpeningPosition
from backtest_core.testing import make_bar

from backtest.cnn_adapter.portfolio_market_binding import bind_episode_market, run_bound_market_account
from backtest.cnn_adapter.quantity_rules import QuantityRule, to_core_quantity_rule
from backtest.cnn_adapter.tax_ca_runner import run_statutory_ca_backtest

DAYS = tuple(date(2024, 1, day) for day in (4, 5, 8, 9, 10))
ANCHOR = date(2024, 1, 3)
SH = ZoneInfo("Asia/Shanghai")
PROFILE = "raw_order_integer_target_dated_delta_v1"
ZERO = CostConfig(commission_rate=0, min_commission=0, stamp_tax_rate=0, transfer_fee_rate=0, spread_floor=0)


class MemoryRaw(CnnRawMarketDataProvider):
    def __init__(self, states):
        super().__init__("synthetic-no-source.parquet", signal_start=DAYS[0], signal_end=DAYS[-1],
                         execution_end=DAYS[-1], verified_states=states)
        self._bars = {("AAA", day): make_bar("AAA", day, 10, open_=10) for day in (ANCHOR, *DAYS)}

    def _load(self, instrument_id):
        raise AssertionError("synthetic case must never read source files")

    def get_history(self, instrument_id, end_date, lookback_days):
        return tuple(bar for (code, day), bar in self._bars.items() if code == instrument_id and day <= end_date)[-lookback_days:]


class Rules:
    def __init__(self, mode="dated", step=1):
        self.mode, self.step, self.calls = mode, step, []

    def __call__(self, day, code):
        self.calls.append((day, code))
        if self.mode == "legacy": return QuantityRule(100, 100, 100000, "synthetic-100", ANCHOR, DAYS[-1])
        if day <= DAYS[0] or self.mode == "expired":
            return QuantityRule(100, 100, 100000, "synthetic-old-grid", ANCHOR, DAYS[0])
        return QuantityRule(200, self.step, 100000, "synthetic-execution-grid", DAYS[1], DAYS[-1])


class Fees:
    def __init__(self): self.calls = []
    def __call__(self, day, code):
        self.calls.append((day, code))
        return CostConfig(**{**ZERO.model_dump(), "commission_rate": 0.002 if day == DAYS[1] else 0.003})


class Orders:
    def __init__(self, schedule): self.schedule, self.calls = schedule, []
    def orders_for(self, *, trading_date, signal_time, account, market):
        self.calls.append((trading_date, account))
        return self.schedule.get(trading_date, ())


class Reader:
    def __init__(self): self.updates = []
    def on_update(self, update): self.updates.append(update)


def phase_clock(context):
    if context.buy_preview is not None: return context.buy_preview.execution_time
    if context.trades: return max(item.execution_time for item in context.trades)
    hour = 9 if context.phase == CashPhase.BEFORE_OPEN_ORDERS else 16 if context.phase == CashPhase.AFTER_ALL_FILLS_AND_TERMINAL_ACTIONS else 15
    return datetime.combine(context.trading_date, time(hour), SH)


class Cutoff:
    def __init__(self): self.cache, self.snapshots = {}, {}
    def __call__(self, update):
        if update.event_id in self.cache: return self.cache[update.event_id]
        if update.trade is not None: value = update.trade.execution_time
        elif update.cash_operation is not None:
            phase = update.cash_operation.phase
            hour = 9 if phase in ("before_open_orders", "before_buy_commit") else 16 if phase == "after_all_fills_and_terminal_actions" else 15
            value = datetime.combine(update.trading_date, time(hour, 30 if phase == "before_buy_commit" else 0), SH)
        elif update.phase == ExecutionPhase.SNAPSHOT:
            count = self.snapshots.get(update.trading_date, 0)
            self.snapshots[update.trading_date] = count+1
            value = datetime.combine(update.trading_date, time(9 if count == 0 else 16), SH)
        else: value = datetime.combine(update.trading_date, time(9, 30) if update.attempt_id else time(15), SH)
        self.cache[update.event_id] = value
        return value


def fixture(mode="dated", step=1):
    row = {"id": 18, "证券代码": "AAA", "公告日期": 20240102, "方案进度": "synthetic-claim",
           "股权登记日": 20240105, "除权除息日": 20240108, "派息日": 20240109,
           "红股上市日": None, "每股派息税前": "0.50", "每股送转": "0",
           "每股送股比例": "0", "每股转增比例": "0"}
    row["_row_hash"] = hashlib.sha256(json.dumps(row, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()).hexdigest()
    descriptor = descriptor_from_row(row, table="dividend", file_sha256="a"*64)
    snapshot = CorporateActionSnapshot((descriptor,), MappingProxyType({"dividend": "a"*64}), "b"*64, MappingProxyType({}))
    states = {("AAA", day): {"market_state": "trading", "st_known": True, "reference_known": True,
                           "limit_known": True, "limit_up": False, "limit_down": False} for day in DAYS}
    provider, fees, rules = MemoryRaw(states), Fees(), Rules(mode, step)
    binding = bind_episode_market(provider, states, snapshot.provider, (ANCHOR, *DAYS),
        {day.isoformat(): 3000.+index for index, day in enumerate(DAYS)}, main_start=DAYS[0], main_end=DAYS[-1],
        decision_dates=DAYS, quantity_resolver=rules, cost_resolver=fees,
        input_identity={"codes": ["AAA"], "source": "own-synthetic-only"})
    scope = BindingScope("dated-account", binding.run_id, DAYS[0], DAYS[-1], provenance_id="own-synthetic-dated-tax-binding")
    fact = CashSourceFact(scope, descriptor.event_id, "AAA", "dividend", "a"*64, row["_row_hash"], Decimal("0.50"),
                          "synthetic-decimal", True, "synthetic-implementation-claim", datetime(2024, 1, 3, tzinfo=SH), "synthetic-clock")
    return snapshot, binding, scope, (fact,), SourceCoverage(scope, "synthetic-source-coverage", True, True)


def policy_for(parts):
    snapshot, _, scope, facts, coverage = parts
    plan = build_tax_delegation_plan(snapshot, scope=scope, source_facts=facts)
    state = TaxExecutionState.open(ANCHOR, (OpeningPosition(scope.account_id, "AAA", "opening", (), True, True, "synthetic-opening"),))
    return StatutoryTaxCashPolicy(state, account_id=scope.account_id, declarations=plan.binding.declarations,
        phase_clock=phase_clock, settlement_day=lambda trade: trade.execution_time.date(), settlement_source="synthetic-settlement",
        next_execution_day=lambda day: next(candidate for candidate in (*DAYS, date(2024, 1, 11)) if candidate > day),
        guard_records=plan.guard_records, source_coverage_id=coverage.source_id,
        ca_source_complete=coverage.ca_events_complete, quantity_source_complete=coverage.quantity_facts_complete)


def invoke(parts, strategy, *, bound=True, readers=(), before=None, **extra):
    snapshot, binding, scope, facts, coverage = parts
    policy = policy_for(parts)
    options: dict[str, Any] = {"market_binding": binding} if bound else {"market": binding.provider, "run_id": binding.run_id,
        "model_id": "portfolio-market-binding", "signal_dates": binding.decision_dates, "evaluation_end": binding.main_end,
        "cost_config_resolver": binding.cost_resolver}
    options.update(extra)
    result = run_statutory_ca_backtest(snapshot=snapshot, binding_scope=scope, source_facts=facts, source_coverage=coverage,
        policy=policy, dates=DAYS, expected_calendar_sha256=execution_calendar_sha256(DAYS), observer_cutoff=Cutoff(),
        observer_clock_source="own-synthetic-cutoff", execution_config=ExecutionConfig(final_liquidation="mark"),
        portfolio_config=PortfolioConfig(), cost_config=ZERO, observers=readers, strategy=strategy, predecision_callback=before,
        initial_capital=10000., signal_timezone=SH, **options)
    return result, policy


def schedule(first=200, second=201):
    result = {DAYS[0]: (OrderIntent("AAA", Side.BUY, shares=first, order_id=f"{PROFILE}:first"),)}
    if second: result[DAYS[1]] = (OrderIntent("AAA", Side.BUY, shares=second, order_id=f"{PROFILE}:delta"),)
    return result


class TaxCAMarketBindingTests(unittest.TestCase):
    def test_dated_delta_uses_same_fees_one_ca_owner_and_transparent_feedback(self):
        parts = fixture()
        snapshot, binding, scope, facts, _ = parts
        assert binding.actions is not None
        assert isinstance(binding.cost_resolver, Fees)
        legacy_hook_calls = []
        def forbidden_hook(*args, **kwargs):
            legacy_hook_calls.append(args)
            raise AssertionError("bound pretax hook must not own tax CA execution")
        setattr(binding.actions, "account_operations_for_day", forbidden_hook)
        readers, before_snapshots = (Reader(), Reader(), Reader()), []
        def before(point):
            before_snapshots.append(point)
            self.assertIsNotNone(binding.quotes_for(point, ("AAA",))["AAA"])
        orders = Orders(schedule())
        result, policy = invoke(parts, orders, readers=readers, before=before)
        account = result.final_account_state
        assert account is not None
        self.assertEqual(account.positions, {"AAA": 401})
        fills = [item for item in result.trades if item.status.value == "filled"]
        self.assertEqual([item.shares for item in fills], [200, 201])
        self.assertEqual([item.order_id for item in fills], [f"{PROFILE}:first", f"{PROFILE}:delta"])
        self.assertEqual([item.execution_time.date() for item in fills], [DAYS[1], DAYS[2]])
        self.assertEqual([item.commission for item in fills], [fills[0].amount*0.002, fills[1].amount*0.003])
        self.assertTrue(all((item.execution_time.date(), "AAA") in binding.cost_resolver.calls for item in fills))
        sources = json.loads(result.provenance["quantity_rule_sources"])
        self.assertTrue(sources)
        self.assertTrue(all(item["source_id"] == "synthetic-execution-grid" for item in sources))
        self.assertFalse(legacy_hook_calls)
        self.assertEqual(policy.tax_state.ledger.receipts[0].actual_amount, Decimal("100"))
        self.assertEqual(account.cash_book.reserved, 20)
        self.assertEqual(result.provenance["ca_execution_owner"], "context")
        self.assertEqual(result.provenance["formal_actual"], "false")
        self.assertTrue(readers[0].updates)
        self.assertTrue(all(a is b is c for a, b, c in zip(*(reader.updates for reader in readers), strict=True)))
        self.assertEqual(int(result.provenance["occupancy_updates"]), len(readers[0].updates))
        added, seen = [], set()
        for update in readers[0].updates:
            added.extend(set(update.post_state.processed_action_operations)-seen)
            seen.update(update.post_state.processed_action_operations)
        plan = build_tax_delegation_plan(snapshot, scope=scope, source_facts=facts)
        self.assertCountEqual(added, [item.operation_id for item in plan.operations])
        for point, (day, account_view) in zip(before_snapshots, orders.calls, strict=True):
            self.assertEqual(point.trading_date, day)
            self.assertIs(point.account, account_view)
        self.assertNotIn(DAYS[-1], [day for day, _ in orders.calls])

    def test_200_plus_3k_rule_reaches_native_execution_without_global_100_rounding(self):
        parts = fixture(step=3)
        result, policy = invoke(parts, Orders(schedule(first=203, second=0)))
        account = result.final_account_state
        assert account is not None
        self.assertEqual(account.positions["AAA"], 203)
        self.assertEqual(policy.tax_state.ledger.receipts[0].actual_amount, Decimal("101.5"))
        self.assertTrue(all(item["step"] == 3 for item in json.loads(result.provenance["quantity_rule_sources"])))

    def test_legacy_tax_default_and_explicit_100_binding_have_same_cash_and_trades(self):
        legacy_parts, bound_parts = fixture("legacy"), fixture("legacy")
        legacy, legacy_policy = invoke(legacy_parts, Orders(schedule(second=0)), bound=False)
        bound, bound_policy = invoke(bound_parts, Orders(schedule(second=0)))
        self.assertEqual(legacy.trades, bound.trades)
        self.assertEqual(legacy.account_snapshots, bound.account_snapshots)
        self.assertEqual(legacy.final_account_state, bound.final_account_state)
        self.assertEqual(legacy_policy.tax_state, bound_policy.tax_state)

    def test_legacy_market_v1_still_matches_its_direct_public_core_route(self):
        _, binding, _, _, _ = fixture("legacy")
        actions = binding.actions
        assert actions is not None
        direct = run_account_backtest_from_orders(execution_calendar=DAYS, signal_dates=binding.decision_dates,
            evaluation_end=DAYS[-1], stop_after_close=DAYS[-1], strategy=Orders(schedule(second=0)), market=binding.provider,
            execution_config=ExecutionConfig(final_liquidation="mark"), portfolio_config=PortfolioConfig(),
            cost_config_resolver=binding.cost_resolver, account_actions_provider=lambda day: actions.account_operations_for_day(day, period_id=binding.run_id),
            quantity_rule_resolver=lambda day, code, side: to_core_quantity_rule(binding.quantity_resolver(day, code), day, side),
            run_id=binding.run_id, model_id="portfolio-market-binding", initial_capital=10000., signal_timezone=SH, observer=Reader())
        wrapped = run_bound_market_account(binding, strategy=Orders(schedule(second=0)), predecision_callback=None,
                                           observer=None, initial_cash=10000.)
        self.assertEqual(direct.trades, wrapped.trades)
        self.assertEqual(direct.account_snapshots, wrapped.account_snapshots)
        self.assertEqual(direct.final_account_state, wrapped.final_account_state)

    def test_binding_scope_source_state_and_owned_argument_conflicts_are_rejected(self):
        parts = fixture()
        _, binding, _, _, _ = parts
        cases = ({"market_binding": object()}, {"market_binding": replace(binding, run_id="wrong-period")},
                 {"market_binding": replace(binding, calendar=DAYS[:-1])}, {"market_binding": replace(binding, actions=None)},
                 {"market_binding": replace(binding, states={})}, {"market_binding": replace(binding, cost_resolver=None)},
                 {"market_binding": replace(binding, decision_dates=DAYS)}, {"market": binding.provider},
                 {"cost_config_resolver": binding.cost_resolver}, {"quantity_rule_resolver": lambda *args: None},
                 {"account_actions_provider": lambda day: ()}, {"cash_policy": object()})
        for extra in cases:
            with self.subTest(extra=tuple(extra)):
                orders = Orders(schedule())
                with self.assertRaises((TypeError, ValueError)):
                    invoke(parts, orders, **extra)
                self.assertFalse(orders.calls)

    def test_missing_execution_date_rule_does_not_fall_back_to_100(self):
        parts, reader = fixture("expired"), Reader()
        with self.assertRaises(ValueError):
            invoke(parts, Orders(schedule(second=0)), readers=(reader,))
        self.assertFalse(any(update.trade is not None for update in reader.updates))

    def test_bound_fanout_rejects_duplicates_and_keeps_observer_exception(self):
        parts, reader = fixture(), Reader()
        with self.assertRaisesRegex(ValueError, "duplicate observer"):
            invoke(parts, Orders(schedule()), readers=(reader, reader))
        class Broken:
            def on_update(self, update): raise RuntimeError("observer-sentinel")
        with self.assertRaisesRegex(RuntimeError, "observer-sentinel"):
            invoke(parts, Orders(schedule()), readers=(Broken(),))
