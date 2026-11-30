"""Alpha-free raw-order projection with legacy and dated quantity versions.

The no-resolver branch retains ordinary 100-share target rounding. The dated
branch converts integer targets to deltas before applying sourced execution-day
grids and single-order maxima; optional historical fees share that date.
Both use T1_OPEN, final mark and no cash-amount pending orders. Fixed-share
market orders preserve quantity maxima. Compile budgets at mark*(1+slip_max) are
estimates, not cash reservations or debit bounds. Gaps can exceed an estimate or
cause core cash rejection. Sells never finance buys or free slots at compile time.
The core uses its actual execution-day bar, price and fees for final adjudication.
Its ordinary T1 buy locks unlock before the next scheduled open: sell planning
uses current listed quantity at that execution clock, without adding unlisted
shares or assuming release of any other lock type.
"""
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date
from math import isfinite

from backtest_core.contracts.account import AccountState
from backtest_core.contracts.config import CostConfig, ExecutionConfig
from backtest_core.contracts.enums import Side
from backtest_core.contracts.order import OrderIntent, floor_quantity
from backtest_core.contracts.predecision import PredecisionSnapshot
from backtest_core.engine.account import apply_buy, max_affordable_shares
from backtest_core.policies.cost import AShareCostModel

from backtest.cnn_adapter.quantity_rules import QuantityRule, to_core_quantity_rule
from models.portfolio_policy import Observation, RawIntent

TARGET_VERSION = 'raw_amount_legal_quantity_delta_v2_market'
DATED_TARGET_VERSION = 'raw_order_integer_target_dated_delta_v1'


@dataclass(frozen=True)
class ProjectionRow:
    code: str
    requested_target: float
    legal_target: int
    delta: int
    order_shares: int
    reason: str
    budget_before: float
    budget_after: float


@dataclass(frozen=True)
class DatedProjectionRow(ProjectionRow):
    source_id: str
    effective_from: date
    effective_through: date
    execution_date: date


@dataclass(frozen=True)
class Projection:
    """Commitments are adapter-only debit estimates, not core cash reservations."""
    version: str
    activated: bool
    override: str | None
    targets: tuple[tuple[str, int], ...]
    orders: tuple[OrderIntent, ...]
    audit: tuple[ProjectionRow, ...]
    commitments: tuple[tuple[str, float], ...]


def occupied(snapshot: PredecisionSnapshot) -> set[str]:
    codes = {c for c, p in snapshot.account.positions.items() if p.shares > 0}
    codes.update(c for c, q in snapshot.account.locked.items() if q > 0)
    codes.update(e.instrument_id for e in snapshot.unlisted_entitlements.values() if e.shares > 0)
    codes.update(p.instrument_id for p in snapshot.active_pending_orders if p.side == Side.BUY)
    return codes


def project_intent(raw: RawIntent, obs: Observation, snapshot: PredecisionSnapshot,
                   *, bars: dict, rules: dict[str, QuantityRule], costs: CostConfig,
                   execution: ExecutionConfig,
                   quantity_resolver: Callable[[date, str], QuantityRule] | None = None,
                   execution_day: date | None = None,
                   cost_resolver: Callable[[date, str], CostConfig] | None = None) -> Projection:
    """Preserve raw intent; audit each quantity clipping in original raw order."""
    if execution.execution_mode != 't1_open' or execution.final_liquidation != 'mark':
        raise ValueError('Pilot requires T1_OPEN and final mark')
    dated = quantity_resolver is not None
    version = DATED_TARGET_VERSION if dated else TARGET_VERSION
    if dated and (type(execution_day) is not date or execution_day <= snapshot.trading_date):
        raise ValueError('Dated projection requires an explicit prospective execution day after the snapshot')
    if any(p.cash_amount is not None or p.shares is None for p in snapshot.active_pending_orders):
        raise ValueError('Pending cash_amount quantity is unsupported')
    slots = occupied(snapshot)
    if len(slots) > 10:
        raise ValueError('Existing occupancy exceeds ten')
    if raw.branch == 'NO_NEW_ORDER':
        return Projection(version, False, None, (), (), (), ())
    if raw.branch != 'RETARGET':
        raise ValueError('Unknown raw branch')
    if snapshot.active_pending_orders:
        return Projection(version, False, 'RETARGET_BLOCKED_PENDING_NO_CANCEL', (), (), (), ())
    positions = snapshot.account.positions
    indices = {c: i for i, c in enumerate(obs.codes)}
    keeps = dict(raw.keep)
    requested = list(raw.targets) + [(c, 0.) for c in raw.exits]
    if len({c for c, _ in requested} | set(keeps)) != len(requested) + len(keeps):
        raise ValueError('Duplicate raw target partition')
    if set(positions) - set(keeps) - {c for c, _ in requested}:
        raise ValueError('Raw target partition omits listed inventory')
    for c, q in keeps.items():
        if c not in positions or q != positions[c].shares:
            raise ValueError('KEEP must preserve actual quantity including locked')
    cash = obs.available_cash - obs.commitments
    if not isfinite(cash) or cash < 0:
        raise ValueError('Adapter commitments exceed available cash')
    scratch = AccountState(cash=cash, available_cash=cash, positions={}, locked={}, cost={}, last_marks={})
    model = AShareCostModel(costs)
    orders = []
    audit = []
    commitments = []
    targets = [(c, int(q)) for c, q in raw.keep]
    for c, amount in requested:
        if c not in indices or not isfinite(amount) or amount < 0:
            raise ValueError('Invalid raw target amount/code')
        index = indices[c]
        if not bool(obs.reference_mark_known[index]):
            raise ValueError('Target requires known mark')
        mark = float(obs.reference_mark[index])
        rule = quantity_resolver(execution_day, c) if quantity_resolver is not None and execution_day is not None else rules[c]
        core_rule = to_core_quantity_rule(rule, execution_day, Side.BUY) if dated and execution_day is not None else None
        if not dated and (rule.minimum, rule.step) != (100, 100):
            raise ValueError('Pilot only supports core-compatible ordinary 100-share lots')
        actual = positions[c].shares if c in positions else 0
        target = int(amount / mark) if dated else int(amount / mark) // 100 * 100
        delta = target - actual
        quantity = 0
        before = scratch.available_cash
        reason = 'unchanged'
        side = Side.BUY if delta > 0 else Side.SELL
        estimated_price = None
        candidate_costs = cost_resolver(execution_day, c) if dated and cost_resolver is not None and execution_day is not None else costs
        candidate_model = AShareCostModel(candidate_costs) if dated else model
        if delta < 0:
            sellable = actual  # Core ordinary T1 locks unlock before next-open execution.
            quantity = min(-delta, sellable, rule.maximum)
            if core_rule is not None:
                quantity = floor_quantity(quantity, core_rule, side=Side.SELL, available_shares=sellable)
            elif quantity != sellable:
                quantity = quantity // 100 * 100
            reason = 'sellable_lot_clipped' if quantity != -delta else 'legal'
        elif delta > 0:
            estimated_price = mark * (1 + candidate_costs.slip_max)
            affordable = max_affordable_shares(scratch, estimated_price, candidate_model,
                quantity_rule=core_rule) if core_rule is not None else max_affordable_shares(scratch, estimated_price, model, lot_size=100)
            quantity = min(delta, rule.maximum, affordable)
            quantity = floor_quantity(quantity, core_rule) if core_rule is not None else quantity // 100 * 100
            reason = 'cash_fee_lot_clipped' if quantity != delta else 'legal'
            if not bool(obs.eligible[index]):
                quantity, reason = 0, 'not_statically_admitted'
            if len(slots | {c}) > 10:
                quantity, reason = 0, 'occupancy_no_sell_credit'
        if quantity:
            rule.validate(side, quantity, execution_day if dated and execution_day is not None else snapshot.trading_date,
                          available_shares=actual)
            identity = f'{snapshot.run_id}:pilot:{snapshot.decision_ordinal}:{len(orders)}'
            if dated:
                identity = f'{identity}:{version}'
            order = OrderIntent(c, side, shares=quantity, order_id=identity,
                                episode_id=f'{snapshot.run_id}:decision:{snapshot.decision_ordinal}',
                                limit_price=None)
            orders.append(order)
            if side == Side.BUY:
                assert estimated_price is not None
                debit = apply_buy(scratch, c, quantity, estimated_price, candidate_model,
                    quantity_rule=core_rule) if core_rule is not None else apply_buy(scratch, c, quantity, estimated_price, model, lot_size=100)
                if not debit.filled:
                    raise ValueError('Public broker budget inconsistency')
                scratch = debit.state
                commitments.append((identity, before - scratch.available_cash))
                slots.add(c)
        legal = actual + quantity if delta > 0 else actual - quantity
        targets.append((c, legal))
        row = (c, amount, legal, delta, quantity, reason, before, scratch.available_cash)
        audit.append(DatedProjectionRow(*row, rule.source_id, rule.effective_from, rule.effective_through,
            execution_day) if dated and execution_day is not None else ProjectionRow(*row))
    return Projection(version, True, None, tuple(targets), tuple(orders), tuple(audit), tuple(commitments))
