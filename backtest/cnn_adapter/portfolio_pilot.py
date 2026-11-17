"""Synthetic CPU same-point actor/core bridge; no optimizer or real market input.

Snapshot availability remains unknown. Fixture times explicitly declare when
synthetic windows and quotes are known; they do not attest real-market PIT.
"""
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, datetime
from hashlib import sha256
from math import isclose, isfinite

import torch
from backtest_core.contracts.config import CostConfig, ExecutionConfig
from backtest_core.contracts.enums import Side
from backtest_core.contracts.execution_feedback import ExecutionPhase, ExecutionUpdate
from backtest_core.contracts.market import MarketBar
from backtest_core.contracts.predecision import PredecisionSnapshot

from backtest.cnn_adapter.portfolio_execution import occupied, project_intent
from backtest.cnn_adapter.quantity_rules import QuantityRule, to_core_quantity_rule
from models.portfolio_policy import UNIT_SCHEMA, ActionTrace, EncoderPolicy, FixedEquity, Observation, RawIntent
from training.portfolio_trajectory import PortfolioTrajectory, SamePointBinding, SamplingStamp, Transition, known_value


def tensor_identity(value: torch.Tensor) -> str:
    value = value.detach().cpu().contiguous()
    return sha256(str((value.dtype, tuple(value.shape))).encode() + value.numpy().tobytes()).hexdigest()


@dataclass(frozen=True)
class FixturePoint:
    """Complete synthetic candidate universe plus actual holdings/carry, in order."""
    run_id: str
    decision_ordinal: int
    info_cutoff: datetime
    codes: tuple[str, ...]
    universe: tuple[str, ...]
    windows: torch.Tensor
    windows_known_at: datetime
    bars: dict[str, MarketBar]
    quote_known_at: dict[str, datetime]
    eligible: tuple[bool, ...]
    unit_schema: str = UNIT_SCHEMA


@dataclass(frozen=True)
class ObservationPoint:
    """Same-point observation metadata; window values are supplied by owned refs."""
    run_id: str
    decision_ordinal: int
    info_cutoff: datetime
    codes: tuple[str, ...]
    universe: tuple[str, ...]
    windows_known_at: datetime
    bars: dict[str, MarketBar]
    quote_known_at: dict[str, datetime]
    eligible: tuple[bool, ...]
    unit_schema: str = UNIT_SCHEMA
    window_dtype: torch.dtype = torch.float32
    window_device: str = 'cpu'


def build_observation(snapshot: PredecisionSnapshot, point: FixturePoint | ObservationPoint,
                      policy: EncoderPolicy, commitments: float = 0.) -> Observation:
    if ((point.run_id, point.decision_ordinal, point.info_cutoff)
            != (snapshot.run_id, snapshot.decision_ordinal, snapshot.info_cutoff)):
        raise ValueError('Snapshot/input cutoff or account decision identity mismatch')
    if (point.info_cutoff.utcoffset() is None or point.windows_known_at.utcoffset() is None
            or point.windows_known_at > point.info_cutoff):
        raise ValueError('Unknown or future window availability')
    required = set(point.universe) | occupied(snapshot)
    required.update(order.instrument_id for order in snapshot.active_pending_orders)
    if (set(point.codes) != required or len(set(point.codes)) != len(point.codes)
            or len(set(point.universe)) != len(point.universe)
            or len(point.eligible) != len(point.codes)):
        raise ValueError('Complete candidate universe plus actual occupancy required')
    if point.unit_schema != UNIT_SCHEMA:
        raise ValueError('Unknown actor unit schema')
    component = snapshot.components
    nav = component.authoritative_nav
    if nav is None or component.valuation_status != 'known' or nav <= 0:
        raise ValueError('Complete positive authoritative valuation required')
    if any(p.cash_amount is not None or p.shares is None for p in snapshot.active_pending_orders):
        raise ValueError('Pending cash_amount quantity is unsupported')
    parameter = next(policy.parameters())
    dtype = point.windows.dtype if isinstance(point, FixturePoint) else point.window_dtype
    device = point.windows.device.type if isinstance(point, FixturePoint) else point.window_device
    if parameter.device.type != 'cpu' or device != 'cpu' or dtype != parameter.dtype:
        raise ValueError('Pilot requires CPU and matching policy dtype')
    marks, rows, eligibility = [], [], []
    for i, code in enumerate(point.codes):
        bar = point.bars.get(code)
        known_at = point.quote_known_at.get(code)
        if (bar is None or bar.instrument_id != code or bar.trading_date != snapshot.trading_date
                or known_at is None or known_at.utcoffset() is None or known_at > snapshot.info_cutoff
                or bar.close is None or not isfinite(bar.close) or bar.close <= 0):
            raise ValueError('Missing or future same-cutoff fixture mark')
        position = snapshot.account.positions.get(code)
        q, cost = (position.shares, position.cost) if position else (0, 0.)
        locked = snapshot.account.locked.get(code, 0)
        mark = bar.close
        if position:
            valuation = snapshot.listed_valuations.get(code)
            if (position.price is None or valuation is None or valuation.price != position.price
                    or valuation.market_value != position.market_value
                    or not isclose(mark, position.price, rel_tol=1e-12, abs_tol=1e-12)):
                raise ValueError('Fixture mark must match same-source DTO valuation')
        pending = 0
        for order in snapshot.active_pending_orders:
            if order.instrument_id == code:
                assert order.shares is not None
                pending += (1 if order.side == Side.BUY else -1) * order.shares
        rows.append((q, q - locked, locked, q * mark, cost, q * (mark - cost), pending))
        marks.append(mark)
        if type(point.eligible[i]) is not bool:
            raise ValueError('Explicit legal eligibility bool required')
        eligibility.append(point.eligible[i])
    fixed = [FixedEquity('receivable', component.net_receivables),
             FixedEquity('liability', -component.cashbook_liabilities)]
    fixed.extend(FixedEquity('unlisted', known_value(e.valuation.market_value), e.instrument_id)
                 for e in snapshot.unlisted_entitlements.values())
    carry = {e.instrument_id for e in snapshot.unlisted_entitlements.values() if e.shares > 0}
    carry.update(p.instrument_id for p in snapshot.active_pending_orders if p.side == Side.BUY)
    n = len(point.codes)
    tensor = lambda values: torch.tensor(values, dtype=parameter.dtype, device='cpu')
    obs = Observation(point.codes, torch.zeros(n, policy.actor.embedding_dim, dtype=parameter.dtype),
                      tensor(rows).reshape(n, 7), torch.tensor(eligibility, dtype=torch.bool),
                      torch.tensor([row[0] > 0 for row in rows], dtype=torch.bool), tuple(sorted(carry)),
                      tensor([snapshot.account.cash, component.blocked_cash]), nav, tuple(fixed),
                      snapshot.account.available_cash, commitments, point.unit_schema, tensor(marks),
                      torch.ones(n, dtype=torch.bool), ('cash_total', 'blocked_cash'), ('amount', 'amount'))
    if not isclose(nav, snapshot.account.cash + obs.fixed_value + sum(r[3] for r in rows),
                   rel_tol=1e-10, abs_tol=1e-8):
        raise ValueError('NAV components do not close')
    return obs


class PortfolioPilot:
    """One callback record is consumed only by the immediately following orders_for."""
    def __init__(self, policy: EncoderPolicy, inputs: Callable[[PredecisionSnapshot], FixturePoint],
                  *, generator: torch.Generator, rules: dict[str, QuantityRule], costs: CostConfig,
                   execution: ExecutionConfig, initial_nav: float,
                   sampling_hook: Callable[..., tuple[RawIntent, ActionTrace, SamplingStamp]] | None = None,
                   quantity_resolver: Callable[[date, str], QuantityRule] | None = None,
                   prospective_execution_date: Callable[[date], date] | None = None,
                   cost_resolver: Callable[[date, str], CostConfig] | None = None):
        self.policy, self.inputs, self.generator = policy, inputs, generator
        self.rules, self.costs, self.execution = rules, costs, execution
        self.trajectory = PortfolioTrajectory(initial_nav)
        self._ready: tuple[PredecisionSnapshot, FixturePoint, Transition] | None = None
        self._commitments: dict[str, float] = {}
        self.updates: list[ExecutionUpdate] = []
        self.peak_union = 0
        self.synthetic_universe: frozenset[str] | None = None
        self.sampling_hook = sampling_hook
        if (quantity_resolver is None) != (prospective_execution_date is None):
            raise ValueError('Dated quantity resolver and prospective execution-date mapper are required together')
        self.quantity_resolver = quantity_resolver
        self.prospective_execution_date = prospective_execution_date
        self.cost_resolver = cost_resolver

    def predecision_callback(self, snapshot: PredecisionSnapshot) -> None:
        if self._ready is not None:
            raise ValueError('Previous same-point callback was not consumed')
        point = self.inputs(snapshot)
        quantity_resolver = self.quantity_resolver
        execution_day = None if self.prospective_execution_date is None else self.prospective_execution_date(snapshot.trading_date)
        if self.quantity_resolver is not None and (type(execution_day) is not date or execution_day <= snapshot.trading_date):
            raise ValueError('Prospective execution date must follow the current snapshot')
        if self.synthetic_universe is not None:
            if set(point.universe) != self.synthetic_universe:
                raise ValueError('Synthetic provider universe must be complete; no candidate filtering')
        for code, eligible in zip(point.codes, point.eligible, strict=True):
            if quantity_resolver is not None and execution_day is not None:
                rule = quantity_resolver(execution_day, code)
                to_core_quantity_rule(rule, execution_day, Side.BUY)
            else:
                rule = self.rules.get(code)
                if rule is None or (rule.minimum, rule.step) != (100, 100):
                    raise ValueError('Explicit static ordinary 100-share QuantityRule required')
                rule.validate(Side.BUY, rule.minimum, snapshot.trading_date)
            # Every candidate is statically admitted; occupancy-only codes are not new-buy candidates.
            if eligible != (code in point.universe):
                raise ValueError('Synthetic eligibility must match static candidate admission')
        observation = build_observation(snapshot, point, self.policy, sum(self._commitments.values()))
        windows = point.windows.detach().clone()
        stamp = None
        if self.sampling_hook is None:
            raw, trace = self.policy.sample(windows, observation, generator=self.generator)
        else:
            raw, trace, stamp = self.sampling_hook((snapshot.run_id, snapshot.decision_ordinal), windows,
                                                  observation, generator=self.generator)
        projection = project_intent(raw, observation, snapshot, bars=point.bars, rules=self.rules,
                                    costs=self.costs, execution=self.execution, quantity_resolver=quantity_resolver,
                                    execution_day=execution_day, cost_resolver=self.cost_resolver)
        binding = SamePointBinding(snapshot.run_id, snapshot.decision_ordinal, snapshot.info_cutoff.isoformat(),
                                   tensor_identity(windows), tensor_identity(observation.reference_mark),
                                   snapshot.availability_status)
        transition = Transition(binding, snapshot, windows, observation, raw, trace, projection,
                                unresolved=tuple(snapshot.active_pending_orders), sampling_stamp=stamp)
        self._ready = snapshot, point, transition

    def orders_for(self, *, trading_date: date, signal_time: datetime, account, market):
        if self._ready is None:
            raise ValueError('Same-point predecision callback required')
        snapshot, point, transition = self._ready
        self._ready = None
        if (account is not snapshot.account or trading_date != snapshot.trading_date
                or signal_time != snapshot.signal_time or point.info_cutoff != snapshot.info_cutoff):
            raise ValueError('Account identity/cutoff mismatch')
        self.trajectory.append(transition)
        self._commitments.update(dict(transition.projection.commitments))
        return transition.projection.orders

    def on_update(self, update: ExecutionUpdate) -> None:
        state = update.post_state
        codes = {c for c, q in state.positions.items() if q > 0}
        codes.update(c for c, q in state.locked.items() if q > 0)
        codes.update(e.instrument_id for e in state.unlisted_entitlements.values() if e.shares > 0)
        codes.update(o.instrument_id for o in update.active_orders.values() if o.side == Side.BUY)
        self.peak_union = max(self.peak_union, len(codes))
        if len(codes) > 10 or state.available_cash < 0:
            raise ValueError('Core event violated cash/occupancy constraints')
        self.updates.append(update)
        if self.trajectory.transitions:
            self.trajectory.transitions[-1].receipts.append(update)
        if update.phase == ExecutionPhase.TERMINAL and update.order_id is not None:
            # Remove only the adapter estimate; core cash is never credited here.
            self._commitments.pop(update.order_id, None)

    def finish(self, result, evaluation_end: date) -> None:
        if self._ready is not None:
            raise ValueError('Unconsumed callback at finish')
        snapshots = [s for s in result.account_snapshots if s.date == evaluation_end]
        if len(snapshots) != 1:
            raise ValueError('Unique main-window final close snapshot required')
        last = self.updates[-1]
        unresolved = tuple(last.active_orders.values()) + tuple(last.post_state.unlisted_entitlements.values())
        unresolved += tuple(last.post_state.cash_receivables.values())
        unresolved += tuple(('locked', c, q) for c, q in last.post_state.locked.items() if q > 0)
        unresolved += tuple(('pending_cash', c, value) for c, value in last.post_state.pending_cash.items())
        unresolved += tuple(('liability', c, value) for c, value in last.post_state.cash_book.liabilities.items())
        unresolved += tuple(('reservation', c, value) for c, value in last.post_state.cash_book.reservations.items())
        self.trajectory.finish(snapshots[0].nav, unresolved)


def run_synthetic_pilot(pilot: PortfolioPilot, *, market, calendar: tuple[date, ...],
                        signal_dates: tuple[date, ...], evaluation_end: date,
                        run_id: str, account_actions_provider=None):
    """Run only the explicit short synthetic domain against core 0.2.1."""
    import backtest_core
    from backtest_core.contracts.config import PortfolioConfig
    from backtest_core.engine.account_runner import run_account_backtest_from_orders
    from backtest_core.testing.synthetic import SyntheticMarketProvider

    if backtest_core.__version__ != '0.2.1' or not isinstance(market, SyntheticMarketProvider):
        raise ValueError('Pilot requires core 0.2.1 and synthetic provider')
    if (not 1 <= len(signal_dates) <= 3 or not calendar or evaluation_end not in calendar
            or any(day > evaluation_end for day in signal_dates)
            or signal_dates[0] < calendar[0] or len(set(signal_dates)) != len(signal_dates)):
        raise ValueError('One through three unique main-window decisions required')
    if pilot.execution.execution_mode != 't1_open' or pilot.execution.final_liquidation != 'mark':
        raise ValueError('Pilot requires T1_OPEN and final mark')
    if pilot.trajectory.transitions or pilot.synthetic_universe is not None:
        raise ValueError('Pilot instance may run only one synthetic episode')
    pilot.synthetic_universe = frozenset(market.instrument_ids())
    result = run_account_backtest_from_orders(
        execution_calendar=calendar, signal_dates=signal_dates, evaluation_end=evaluation_end,
        stop_after_close=evaluation_end, strategy=pilot, observer=pilot,
        predecision_callback=pilot.predecision_callback, market=market,
        execution_config=pilot.execution, portfolio_config=PortfolioConfig(lot_size=100),
        cost_config=pilot.costs, initial_capital=pilot.trajectory.initial_nav,
        run_id=run_id, model_id='synthetic-portfolio-pilot',
        account_actions_provider=account_actions_provider)
    pilot.finish(result, evaluation_end)
    return result
