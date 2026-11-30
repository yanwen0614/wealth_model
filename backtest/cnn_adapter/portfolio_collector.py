"""Reference collection and independent fixed decode on the same native shell.

The frozen LEARN API alone issues/accepts samples and episodes. Caller-owned
metadata retains original DayRefs and compact values, never feature windows or
encoder graphs. Runtime requires the separately released reference dependency.
Fixed evaluation uses only existing main encoder/actor APIs, without that batch.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import date
from math import isclose, isfinite
from typing import TYPE_CHECKING, Any, Protocol

if TYPE_CHECKING:
    from backtest_core.contracts.execution_feedback import ExecutionUpdate
    from backtest_core.contracts.predecision import PredecisionSnapshot
    from backtest_core.contracts.result import EvaluationResult

    from backtest.cnn_adapter.portfolio_market_binding import BoundEpisodeMarket
    from data.portfolio_episode_inputs import DayRef, EpisodeRowStore
    from models.portfolio_policy import ActionTrace, EncoderPolicy, Observation, RawIntent
    from training.portfolio_streaming import ReferencedEpisode
    from training.portfolio_trajectory import SamplingStamp


class ReferencedSampling(Protocol):
    """Signature-only adapter to the frozen public ABI; no issuer implementation."""
    def register_episode(self, name: str, store: EpisodeRowStore, dates: tuple[str, ...],
                         terminal_date: str, initial_nav: float) -> None: ...

    def sample_referenced(self, key: tuple[str, int], source: Any,
                          observation: Observation, *, generator: Any
                          ) -> tuple[RawIntent, ActionTrace, SamplingStamp]: ...

    def finish_referenced(self, name: str, final_nav: float, terminal_date: str) -> ReferencedEpisode: ...


def _known(value: float | None, *, positive: bool = False) -> float:
    if isinstance(value, bool) or value is None or not isfinite(value) or positive and value <= 0:
        raise ValueError('Explicit finite known value required')
    return float(value)


def _quantity(value: float) -> int:
    if isinstance(value, bool) or not isfinite(value) or value < 0 or int(value) != value:
        raise ValueError('Exact nonnegative integer shares required')
    return int(value)


@dataclass(frozen=True)
class InventoryInput:
    code: str
    ref: DayRef
    shares: int
    sellable: int
    locked: int
    mark: float
    cost: float
    pending_shares: int
    eligible: bool
    mark_source: str
    mark_date: date


@dataclass(frozen=True)
class DecisionInputs:
    store: EpisodeRowStore
    run_id: str
    ordinal: int
    cutoff: str
    rows: tuple[InventoryInput, ...]
    candidates: tuple[str, ...]
    occupied: tuple[str, ...]
    carry: tuple[str, ...]
    fixed_equity: tuple[tuple[str, str | None, float], ...]
    nav: float
    cash: float
    available_cash: float
    blocked_cash: float
    commitments: float
    pending_orders: tuple[tuple[str, str, int, date, str], ...]
    window_issues: tuple[tuple[str, str, int], ...]

    @property
    def refs(self) -> tuple[DayRef, ...]:
        return tuple(row.ref for row in self.rows)


def prepare_decision_inputs(episode_rows: EpisodeRowStore, bound_market: BoundEpisodeMarket,
                            snapshot: PredecisionSnapshot, *, commitments: float = 0.) -> DecisionInputs:
    """Prepare values only; caller-supplied input timing does not establish PIT."""
    day = snapshot.trading_date
    if (snapshot.run_id != bound_market.run_id or day not in bound_market.decision_dates
            or snapshot.info_cutoff.utcoffset() is None or snapshot.info_cutoff != snapshot.signal_time
            or snapshot.info_cutoff.date() != day):
        raise ValueError('Actual bound main-window decision/cutoff required')
    if (episode_rows.spec.start_date != bound_market.main_start.isoformat()
            or episode_rows.spec.end_date != bound_market.main_end.isoformat()):
        raise ValueError('Episode rows and bound main window differ')
    nav = _known(snapshot.components.authoritative_nav, positive=True)
    if snapshot.components.valuation_status != 'known' or not isclose(nav, snapshot.account.nav):
        raise ValueError('Complete authoritative decision valuation required')
    cash, available = _known(snapshot.account.cash), _known(snapshot.account.available_cash)
    blocked, commitments = _known(snapshot.components.blocked_cash), _known(commitments)
    if min(cash, available, blocked, commitments) < 0 or commitments > available:
        raise ValueError('Invalid actual cash or adapter debit estimate')
    if (not isclose(available, snapshot.components.core_available_cash)
            or not isclose(cash, snapshot.components.cash_total) or not isclose(cash-available, blocked)):
        raise ValueError('Cash components disagree with actual account')
    held = {code for code, position in snapshot.account.positions.items() if _quantity(position.shares) > 0}
    locked = {code for code, quantity in snapshot.account.locked.items() if _quantity(quantity) > 0}
    if not locked <= held:
        raise ValueError('Locked listed shares must remain within actual listed positions')
    carry = {item.instrument_id for item in snapshot.unlisted_entitlements.values() if item.shares > 0}
    pending: dict[str, int] = {}
    pending_orders = []
    for order in snapshot.active_pending_orders:
        if order.cash_amount is not None or order.shares is None:
            raise ValueError('Pending cash-amount quantities remain unsupported')
        quantity = _quantity(order.shares)
        pending_orders.append((order.instrument_id, order.side.value, quantity, order.execution_date, order.local_ticket))
        pending[order.instrument_id] = pending.get(order.instrument_id, 0) + (
            quantity if order.side.value == 'buy' else -quantity)
        if order.side.value == 'buy':
            carry.add(order.instrument_id)
    occupied = held | locked | carry
    if len(occupied) > 10:
        raise ValueError('Actual occupied union exceeds ten')
    day_refs = episode_rows.day_refs(day.isoformat(), list(episode_rows.codes))
    refs = {ref.code: ref for ref in day_refs.refs}
    candidates = day_refs.candidates
    required = set(candidates) | held
    if not required <= refs.keys():
        issues = {issue.code: (issue.reason, issue.history_rows) for issue in day_refs.issues}
        missing = tuple((code, issues.get(code, ('missing_ref', 0))) for code in sorted(required-refs.keys()))
        raise ValueError(f'Actual inventory/candidate is missing a usable owned feature reference: {missing}')
    codes = tuple(code for code in episode_rows.codes if code in required)
    quotes = bound_market.quotes_for(snapshot, codes)
    rows = []
    for code in codes:
        position = snapshot.account.positions.get(code)
        quantity = _quantity(position.shares) if position else 0
        locked_quantity = _quantity(snapshot.account.locked.get(code, 0))
        if locked_quantity > quantity:
            raise ValueError('Listed locked shares exceed actual quantity')
        bar = quotes.get(code)
        eligible = code in candidates
        if bar is not None and (bar.instrument_id != code or bar.trading_date != day):
            raise ValueError('Quote code/date lies outside this exact cutoff')
        if eligible and bar is None:
            raise ValueError('Current candidate has no same-cutoff market quote')
        if quantity:
            assert position is not None
            valuation = snapshot.listed_valuations.get(code)
            if (valuation is None or type(valuation.source_date) is not date or valuation.source_date > day
                    or valuation.instrument_id != code or valuation.shares != quantity or not valuation.source):
                raise ValueError('Explicit cutoff-bounded listed valuation provenance required')
            mark = _known(valuation.price, positive=True)
            if (not isclose(_known(position.price, positive=True), mark)
                    or not isclose(_known(position.market_value), quantity*mark)
                    or not isclose(_known(valuation.market_value), quantity*mark)):
                raise ValueError('Actual listed values disagree')
            source, mark_date = valuation.source, valuation.source_date
            if bar is not None and not isclose(_known(bar.close, positive=True), mark):
                raise ValueError('Current quote differs from authoritative listed mark')
        else:
            if bar is None:
                raise ValueError('Pending-only feature row needs an explicit current mark')
            mark, source, mark_date = _known(bar.close, positive=True), 'current_bar', day
        rows.append(InventoryInput(code, refs[code], quantity, quantity-locked_quantity, locked_quantity,
            mark, _known(position.cost) if position else 0., pending.get(code, 0), eligible, source, mark_date))
    fixed: list[tuple[str, str | None, float]] = [
        ('receivable', None, _known(snapshot.components.net_receivables)),
        ('liability', None, -_known(snapshot.components.cashbook_liabilities))]
    for item in snapshot.unlisted_entitlements.values():
        valuation = item.valuation
        if (type(valuation.source_date) is not date or valuation.source_date > day
                or valuation.instrument_id != item.instrument_id):
            raise ValueError('Unlisted value requires cutoff-bounded provenance')
        fixed.append(('unlisted', item.instrument_id, _known(valuation.market_value)))
    if not isclose(nav, cash+sum(row.shares*row.mark for row in rows)+sum(value for _, _, value in fixed),
                   rel_tol=1e-10, abs_tol=1e-7):
        raise ValueError('Compact actual values do not reconcile to authoritative NAV')
    return DecisionInputs(episode_rows, snapshot.run_id, snapshot.decision_ordinal, snapshot.info_cutoff.isoformat(),
        tuple(rows), candidates, tuple(sorted(occupied)), tuple(sorted(carry)), tuple(fixed),
        nav, cash, available, blocked, commitments, tuple(pending_orders),
        tuple((issue.code, issue.reason, issue.history_rows) for issue in day_refs.issues))


class OccupancyAudit:
    """Compact observations of public execution updates; no retained account graph."""
    def __init__(self, calendar: tuple[date, ...]):
        if not calendar or calendar != tuple(sorted(set(calendar))):
            raise ValueError('Explicit ordered main calendar required')
        self.calendar = calendar
        self.peak = 0
        self.events = 0
        self.last_sequence = 0
        self.last_day: date | None = None
        self.last_codes: tuple[str, ...] = ()
        self.snapshot_dates: list[date] = []
        self.last_phase: str | None = None

    def on_update(self, update: ExecutionUpdate) -> None:
        if (update.trading_date not in self.calendar or update.sequence_no != self.last_sequence+1
                or self.last_day is not None and update.trading_date < self.last_day):
            raise ValueError('Complete ordered main-window execution update prefix required')
        state = update.post_state
        codes = {code for code, quantity in state.positions.items() if _quantity(quantity) > 0}
        codes.update(code for code, quantity in state.locked.items() if _quantity(quantity) > 0)
        codes.update(item.instrument_id for item in state.unlisted_entitlements.values() if item.shares > 0)
        codes.update(order.instrument_id for order in update.active_orders.values() if order.side.value == 'buy')
        if len(codes) > 10 or _known(state.available_cash) < 0:
            raise ValueError('Actual occupied union/cash constraint violated')
        self.peak = max(self.peak, len(codes))
        self.events += 1
        self.last_sequence, self.last_day = update.sequence_no, update.trading_date
        self.last_codes = tuple(sorted(codes))
        self.last_phase = update.phase.value
        # Core emits SNAPSHOT both before open and after close. Deduplicate
        # daily coverage here; only EvaluationResult owns the closing marks.
        if update.phase.value == 'snapshot' and (not self.snapshot_dates or self.snapshot_dates[-1] != update.trading_date):
            self.snapshot_dates.append(update.trading_date)


@dataclass(frozen=True)
class ExecutionSummary:
    run_id: str
    final_day: date
    final_nav: float
    final_cash: float
    occupied_peak: int
    observed_events: int
    final_codes: tuple[str, ...]


@dataclass(frozen=True)
class CollectorSpec:
    """Runner-supplied registration metadata, not an owner seal or runtime grant."""
    name: str
    dates: tuple[str, ...]
    terminal_date: str
    initial_nav: float
    registered_slot: int
    owner_seed: int
    completed_updates: int

    @property
    def seed(self) -> int:
        return self.owner_seed+4*self.completed_updates+self.registered_slot


def _check_schedule(spec: CollectorSpec, store: EpisodeRowStore, market: BoundEpisodeMarket) -> None:
    if not isinstance(spec.name, str) or not spec.name or _known(spec.initial_nav, positive=True) <= 0:
        raise ValueError('Explicit episode registration and initial NAV required')
    if (type(spec.dates) is not tuple or not spec.dates or spec.dates != tuple(sorted(set(spec.dates)))
            or spec.dates != tuple(day.isoformat() for day in market.decision_dates)
            or spec.terminal_date != market.main_end.isoformat() or spec.terminal_date != store.spec.end_date
            or spec.terminal_date <= spec.dates[-1] or store.spec.start_date != market.main_start.isoformat()):
        raise ValueError('Complete registered main schedule/store/binding required')
    if (type(spec.registered_slot) is not int or not 0 <= spec.registered_slot < 4
            or type(spec.completed_updates) is not int or spec.completed_updates < 0
            or type(spec.owner_seed) is not int or not 0 <= spec.owner_seed < 2**63-8
            or not 0 <= spec.seed < 2**63):
        raise ValueError('Explicit registered slot and valid paired RNG seed required')


def register_bound_episodes(batch: ReferencedSampling,
                            episodes: tuple[tuple[CollectorSpec, EpisodeRowStore, BoundEpisodeMarket], ...]) -> None:
    """Validate four complete plans before the first public registration/sample."""
    if (type(episodes) is not tuple or len(episodes) != 4
            or len({spec.name for spec, _, _ in episodes}) != 4
            or tuple(spec.registered_slot for spec, _, _ in episodes) != (0, 1, 2, 3)):
        raise ValueError('Four distinct complete episodes in registered-slot order required')
    for spec, store, market in episodes:
        _check_schedule(spec, store, market)
    if len({(spec.owner_seed, spec.completed_updates) for spec, _, _ in episodes}) != 1:
        raise ValueError('All four plans must share owner seed and completed-update identity')
    for spec, store, _market in episodes:
        batch.register_episode(spec.name, store, spec.dates, spec.terminal_date, spec.initial_nav)


def summarize_execution(bound_market: BoundEpisodeMarket, result: EvaluationResult,
                        audit: OccupancyAudit) -> ExecutionSummary:
    """Require unique complete main-end mark; this is not a learning acceptance."""
    if (result.run_id != bound_market.run_id or audit.calendar != bound_market.calendar
            or result.model_id != 'portfolio-market-binding'
            or audit.last_day != bound_market.main_end or audit.events == 0
            or tuple(audit.snapshot_dates) != bound_market.calendar or audit.last_phase != 'snapshot'):
        raise ValueError('Actual bound main-end result/update coverage required: '
            f'run={result.run_id!r}, model={result.model_id!r}, end={audit.last_day!r}, '
            f'snapshot_dates={audit.snapshot_dates!r}, phase={audit.last_phase!r}')
    snapshots = result.account_snapshots
    closes = [snapshot for snapshot in snapshots if snapshot.date == bound_market.main_end]
    if len(closes) != 1 or tuple(snapshot.date for snapshot in snapshots) != bound_market.calendar:
        raise ValueError('Unique main-end close without buffer values required')
    close = closes[0]
    final_nav = _known(close.nav, positive=True)
    final_codes = {code for code, position in close.positions.items() if position.shares > 0}
    for position in close.positions.values():
        if position.shares > 0:
            _known(position.price, positive=True)
            _known(position.market_value)
    final_codes.update(item.instrument_id for item in close.unlisted_entitlements.values() if item.shares > 0)
    if len(final_codes) > 10 or not final_codes <= set(audit.last_codes) or len(final_codes) > audit.peak:
        raise ValueError('Main-end occupancy is not covered by execution audit')
    return ExecutionSummary(result.run_id, close.date, final_nav, _known(close.cash),
        audit.peak, audit.events, audit.last_codes)


def _observation(values: DecisionInputs, policy: EncoderPolicy) -> Observation:
    import torch

    from models.portfolio_policy import UNIT_SCHEMA, FixedEquity, Observation

    parameter = next(policy.parameters())
    device = parameter.device
    if (device.type not in ('cpu', 'cuda') or parameter.dtype != torch.float32
            or device.type == 'cuda' and device.index is None
            or any(module.training for module in policy.modules())
            or policy.encoder.config.featurenum != 80 or policy.encoder.config.seq_len != 60
            or policy.actor.account_dim != 2):
        message = ('CPU FP32 eval/F80/T60 and explicit two-field account schema required' if device.type == 'cpu'
                   else 'CUDA FP32 eval/F80/T60 and explicit two-field account schema required')
        raise ValueError(message)
    tensor = lambda value: torch.tensor(value, dtype=parameter.dtype, device=device)
    rows = values.rows
    inventory = [(r.shares, r.sellable, r.locked, r.shares*r.mark, r.cost,
                  r.shares*(r.mark-r.cost), r.pending_shares) for r in rows]
    return Observation(tuple(r.code for r in rows),
        torch.zeros((len(rows), policy.actor.embedding_dim), dtype=parameter.dtype, device=device),
        tensor(inventory).reshape(len(rows), 7), torch.tensor([r.eligible for r in rows], dtype=torch.bool, device=device),
        torch.tensor([r.shares > 0 for r in rows], dtype=torch.bool, device=device), values.carry,
        tensor([values.cash, values.blocked_cash]), values.nav,
        tuple(FixedEquity(kind, amount, code) for kind, code, amount in values.fixed_equity),
        values.available_cash, values.commitments, UNIT_SCHEMA, tensor([r.mark for r in rows]),
        torch.ones(len(rows), dtype=torch.bool, device=device), ('cash_total', 'blocked_cash'), ('amount', 'amount'))


@dataclass(frozen=True)
class CollectorDecision:
    core_ordinal: int
    registered_ordinal: int
    inputs: DecisionInputs
    raw: RawIntent
    trace: ActionTrace
    stamp: SamplingStamp
    projection: Any


@dataclass(frozen=True)
class CollectorDecisionSummary:
    core_ordinal: int
    registered_ordinal: int
    occupied: tuple[str, ...]


@dataclass(frozen=True)
class CollectorResult:
    episode: ReferencedEpisode
    execution: ExecutionSummary
    decisions: tuple[CollectorDecision | CollectorDecisionSummary, ...]
    unresolved_orders: str
    terminal_state: object


class _Collector:
    def __init__(self, policy: EncoderPolicy, store: EpisodeRowStore, market: BoundEpisodeMarket,
                 batch: ReferencedSampling, spec: CollectorSpec, source_factory: Any, *,
                 retain_decision_inputs: bool):
        import torch
        self.policy, self.store, self.market, self.batch, self.spec = policy, store, market, batch, spec
        self.source_factory = source_factory
        self.retain_decision_inputs = retain_decision_inputs
        self.generator = torch.Generator(device=next(policy.parameters()).device).manual_seed(spec.seed)
        self.audit = OccupancyAudit(market.calendar)
        self.decisions: list[CollectorDecision | CollectorDecisionSummary] = []
        self.commitments: dict[str, float] = {}
        self.pending: tuple[date, Any, Any, tuple] | None = None

    def predecision(self, snapshot: PredecisionSnapshot) -> None:
        ordinal = len(self.decisions)
        if (self.pending is not None or ordinal >= len(self.spec.dates)
                or snapshot.decision_ordinal != ordinal+1
                or snapshot.trading_date.isoformat() != self.spec.dates[ordinal]):
            raise ValueError('Actual core ordinal/date must match the next complete registered decision')
        values = prepare_decision_inputs(self.store, self.market, snapshot,
            commitments=sum(self.commitments.values()))
        if not values.rows:
            raise ValueError('No feature references to certify this decision cutoff')
        observation = _observation(values, self.policy)
        source = self.source_factory(self.store, values.refs)
        if source.codes != observation.codes or source.cutoff != self.spec.dates[ordinal]:
            raise ValueError('Owned source codes/cutoff differ from the actual observation')
        raw, trace, stamp = self.batch.sample_referenced((self.spec.name, ordinal), source, observation,
            generator=self.generator)
        projection = _project_raw(raw, observation, snapshot, self.market)
        if self.retain_decision_inputs:
            self.decisions.append(CollectorDecision(snapshot.decision_ordinal, ordinal, values, raw, trace, stamp, projection))
        else:
            self.decisions.append(CollectorDecisionSummary(snapshot.decision_ordinal, ordinal, values.occupied))
        self.commitments.update(projection.commitments)
        self.pending = (snapshot.trading_date, snapshot.signal_time, snapshot.account, projection.orders)

    def orders_for(self, *, trading_date: date, signal_time: Any, account: Any, market: Any) -> tuple:
        if (self.pending is None or self.pending[:2] != (trading_date, signal_time)
                or self.pending[2] is not account):
            raise ValueError('Orders must consume this actual same-point callback AccountView exactly once')
        orders = self.pending[3]
        self.pending = None
        return orders

    def on_update(self, update: ExecutionUpdate) -> None:
        self.audit.on_update(update)
        if update.order_id is not None and update.phase.value != 'submitted':
            self.commitments.pop(update.order_id, None)

    def finish(self, result: EvaluationResult) -> CollectorResult:
        if self.pending is not None or len(self.decisions) != len(self.spec.dates):
            raise ValueError('Full registered decision schedule has not been executed/consumed')
        summary = summarize_execution(self.market, result, self.audit)
        if result.final_account_state is None:
            raise ValueError('Actual final core state required to retain terminal obligations')
        episode = self.batch.finish_referenced(self.spec.name, summary.final_nav, self.spec.terminal_date)
        return CollectorResult(episode, summary, tuple(self.decisions),
            result.provenance.get('pending_orders', '[]'), result.final_account_state)


def collect_bound_episode(policy: EncoderPolicy, episode_rows: EpisodeRowStore,
                           bound_market: BoundEpisodeMarket, *, sampling_batch: ReferencedSampling,
                           collector_spec: CollectorSpec,
                           account_runner: Any | None = None,
                           retain_decision_inputs: bool = True) -> CollectorResult:
    """Collect one preregistered episode; never register late or execute an update.

    Four complete schedules must already have been registered through the public
    batch API. Runtime capacity/budgets are separate from this signature; a larger
    real schedule must be explicitly bound to an authorized owner max_decisions.
    Set retain_decision_inputs=False to keep per-decision ordinals and occupancy
    summaries alongside the same sealed learning episode and terminal evidence.
    """
    import torch

    from backtest.cnn_adapter.portfolio_market_binding import BoundEpisodeMarket, run_bound_market_account
    from data.portfolio_episode_inputs import EpisodeRowStore

    try:
        from training.portfolio_references import WindowReference
        from training.portfolio_streaming import ReferencedBatch
    except ModuleNotFoundError as exc:
        if exc.name in ('training.portfolio_references', 'training.portfolio_streaming'):
            raise RuntimeError('Released frozen LEARN refs dependency is not present; no legacy/fake-module fallback') from exc
        raise
    if not isinstance(sampling_batch, ReferencedBatch) or type(episode_rows) is not EpisodeRowStore:
        raise TypeError('Actual public ReferencedBatch and owned EpisodeRowStore required')
    if not isinstance(bound_market, BoundEpisodeMarket):
        raise TypeError('Actual public bound market required')
    device = sampling_batch.owner.device
    if next(policy.parameters()).device != device:
        raise ValueError('Collection policy device differs from the registered owner device')
    if (not torch.is_grad_enabled() or torch.is_inference_mode_enabled() or torch.is_autocast_enabled('cpu')
            or device.type == 'cuda' and torch.is_autocast_enabled('cuda')):
        raise ValueError('Caller must remain in ordinary autograd; the sampler controls internal no_grad')
    _check_schedule(collector_spec, episode_rows, bound_market)
    collector = _Collector(policy, episode_rows, bound_market, sampling_batch, collector_spec, WindowReference,
        retain_decision_inputs=retain_decision_inputs)
    if account_runner is None:
        result = run_bound_market_account(bound_market, strategy=collector,
            predecision_callback=collector.predecision, observer=collector, initial_cash=collector_spec.initial_nav)
    else:
        result = account_runner(bound_market=bound_market, strategy=collector,
            predecision_callback=collector.predecision, observer=collector, initial_cash=collector_spec.initial_nav)
    return collector.finish(result)


def _project_raw(raw: RawIntent, observation: Observation, snapshot: PredecisionSnapshot,
                  market: BoundEpisodeMarket) -> Any:
    from backtest_core.contracts.config import ExecutionConfig

    from backtest.cnn_adapter.portfolio_execution import DATED_TARGET_VERSION, project_intent

    execution_day = market.calendar[market.calendar.index(snapshot.trading_date)+1]
    projection = project_intent(raw, observation, snapshot, bars={}, rules={},
        costs=market.cost_resolver(execution_day, observation.codes[0]),
        execution=ExecutionConfig(final_liquidation='mark'), quantity_resolver=market.quantity_resolver,
        execution_day=execution_day, cost_resolver=market.cost_resolver)
    if projection.version != DATED_TARGET_VERSION:
        raise ValueError('Closed four-arm raw-order projection version changed')
    return projection


FIXED_DECODE_VERSION = 'fixed_actor_decode_argmax_mu_v1'


@dataclass(frozen=True)
class FixedEvaluationDecision:
    core_ordinal: int
    day: date
    nav: float
    feature_count: int
    raw: RawIntent
    orders: tuple
    quantity_audit: tuple
    occupied: tuple[str, ...]
    held_marks: tuple[tuple[str, float, str, date], ...]
    window_issue_counts: tuple[tuple[str, int], ...]


@dataclass(frozen=True)
class FixedEvaluationResult:
    version: str
    execution: ExecutionSummary
    decisions: tuple[FixedEvaluationDecision, ...]
    terminal_components: tuple[tuple[str, float], ...]
    unresolved_orders: str


def _fixed_decode(policy: EncoderPolicy, values: DecisionInputs, chunk_windows: int) -> tuple[RawIntent, Observation]:
    import torch

    observation = _observation(values, policy)
    refs = values.refs
    latent = observation.embeddings
    for start in range(0, len(refs), chunk_windows):
        end = min(start+chunk_windows, len(refs))
        array = values.store.gather(refs[start:end], max_windows=chunk_windows)
        windows = torch.from_numpy(array)
        if windows.dtype != torch.float32 or windows.shape != (end-start, 80, 60) or not torch.isfinite(windows).all():
            raise ValueError('Owned gather must supply finite bounded FP32 F80/T60 windows')
        # EncoderPolicy.forward consumes every code in order. No actor runs on
        # partial universes; its global context is formed only after all latents.
        chunk = replace(observation, codes=observation.codes[start:end], embeddings=latent[start:end],
            inventory=observation.inventory[start:end], eligible=observation.eligible[start:end],
            listed_held=observation.listed_held[start:end], reference_mark=observation.reference_mark[start:end],
            reference_mark_known=observation.reference_mark_known[start:end])
        device = observation.embeddings.device
        model_windows = windows if device.type == 'cpu' else windows.to(device)
        encoded = policy(model_windows, chunk).embeddings
        if (encoded.shape != (end-start, policy.actor.embedding_dim) or encoded.dtype != torch.float32
                or encoded.device != device or encoded.requires_grad or not torch.isfinite(encoded).all()):
            raise ValueError('Fixed evaluation requires finite detached same-device FP32 chunk latents')
        latent[start:end].copy_(encoded)
        del array, windows, model_windows, chunk, encoded
    return policy.actor.decode(observation), observation


class _FixedEvaluator:
    """Native execution bridge with no sampling batch, generator or episode issuer."""
    def __init__(self, policy: EncoderPolicy, store: EpisodeRowStore, market: BoundEpisodeMarket, chunk_windows: int):
        self.policy, self.store, self.market, self.chunk_windows = policy, store, market, chunk_windows
        self.audit = OccupancyAudit(market.calendar)
        self.decisions: list[FixedEvaluationDecision] = []
        self.commitments: dict[str, float] = {}
        self.pending: tuple[Any, Any, Any] | None = None

    def predecision(self, snapshot: PredecisionSnapshot) -> None:
        ordinal = len(self.decisions)
        if (self.pending is not None or ordinal >= len(self.market.decision_dates)
                or snapshot.decision_ordinal != ordinal+1
                or snapshot.trading_date != self.market.decision_dates[ordinal]):
            raise ValueError('Fixed evaluation requires the full ordered native decision schedule')
        values = prepare_decision_inputs(self.store, self.market, snapshot, commitments=sum(self.commitments.values()))
        if not values.rows:
            raise ValueError('No usable market feature reference for fixed evaluation; no fabricated inputs')
        raw, observation = _fixed_decode(self.policy, values, self.chunk_windows)
        projection = _project_raw(raw, observation, snapshot, self.market)
        counts: dict[str, int] = {}
        for _code, reason, _history in values.window_issues:
            counts[reason] = counts.get(reason, 0)+1
        held = tuple((row.code, row.mark, row.mark_source, row.mark_date) for row in values.rows if row.shares > 0)
        self.decisions.append(FixedEvaluationDecision(snapshot.decision_ordinal, snapshot.trading_date,
            values.nav, len(values.rows), raw, projection.orders, projection.audit, values.occupied,
            held, tuple(sorted(counts.items()))))
        self.commitments.update(projection.commitments)
        self.pending = (snapshot.trading_date, snapshot.signal_time, snapshot.account)

    def orders_for(self, *, trading_date: date, signal_time: Any, account: Any, market: Any) -> tuple:
        if (self.pending is None or self.pending[:2] != (trading_date, signal_time)
                or self.pending[2] is not account):
            raise ValueError('Fixed orders require the identical actual callback AccountView')
        self.pending = None
        return self.decisions[-1].orders

    def on_update(self, update: ExecutionUpdate) -> None:
        self.audit.on_update(update)
        if update.order_id is not None and update.phase.value != 'submitted':
            self.commitments.pop(update.order_id, None)


def evaluate_bound_episode(policy: EncoderPolicy, episode_rows: EpisodeRowStore,
                            bound_market: BoundEpisodeMarket, *, initial_nav: float,
                            chunk_windows: int, account_runner: Any | None = None,
                            device: str = 'cpu') -> FixedEvaluationResult:
    """Fixed argmax/z=mu eval; no batch/RNG/update/accepted-episode protocol.

    Explicit-device FP32/eval is required, never coerced. Only this evaluation entry owns
    no_grad; training collection keeps its ordinary-autograd ABI untouched.
    """
    import torch

    from backtest.cnn_adapter.portfolio_market_binding import BoundEpisodeMarket, run_bound_market_account
    from data.portfolio_episode_inputs import EpisodeRowStore
    from training.portfolio_updater import execution_device

    requested_device = execution_device(device)
    if type(episode_rows) is not EpisodeRowStore or not isinstance(bound_market, BoundEpisodeMarket):
        raise TypeError('Actual public owned rows and bound market required')
    if type(chunk_windows) is not int or chunk_windows <= 0:
        raise ValueError('Explicit positive bounded gather chunk required')
    initial_nav = _known(initial_nav, positive=True)
    if (episode_rows.spec.start_date != bound_market.main_start.isoformat()
            or episode_rows.spec.end_date != bound_market.main_end.isoformat()
            or not bound_market.decision_dates or bound_market.decision_dates[-1] >= bound_market.main_end):
        raise ValueError('Complete main-window source/schedule and a later terminal date required')
    if (torch.is_autocast_enabled('cpu') or requested_device.type == 'cuda' and torch.is_autocast_enabled('cuda')
            or any(module.training for module in policy.modules())):
        message = ('Fixed evaluation requires CPU FP32 eval without autocast' if requested_device.type == 'cpu'
                   else 'Fixed evaluation requires CUDA FP32 eval without autocast')
        raise ValueError(message)
    for value in (*policy.parameters(), *policy.buffers()):
        if (value.device != requested_device or value.is_complex() or value.is_floating_point() and value.dtype != torch.float32
                or not torch.isfinite(value).all()):
            message = ('Fixed evaluation cannot change non-CPU/non-FP32/nonfinite policy values'
                       if requested_device.type == 'cpu' else 'Fixed evaluation cannot change device/non-FP32/nonfinite policy values')
            raise ValueError(message)
    evaluator = _FixedEvaluator(policy, episode_rows, bound_market, chunk_windows)
    with torch.no_grad():
        if account_runner is None:
            result = run_bound_market_account(bound_market, strategy=evaluator,
                predecision_callback=evaluator.predecision, observer=evaluator, initial_cash=initial_nav)
        else:
            result = account_runner(bound_market=bound_market, strategy=evaluator,
                predecision_callback=evaluator.predecision, observer=evaluator, initial_cash=initial_nav)
    if evaluator.pending is not None or len(evaluator.decisions) != len(bound_market.decision_dates):
        raise ValueError('Fixed evaluation did not consume the complete bound schedule')
    summary = summarize_execution(bound_market, result, evaluator.audit)
    close = result.account_snapshots[-1]
    components = (('listed', sum(_known(p.market_value) for p in close.positions.values() if p.shares > 0)),
        ('unlisted', sum(_known(item.market_value) for item in close.unlisted_entitlements.values())),
        ('receivables', _known(close.receivables_value)), ('liabilities', -_known(close.cash_book.liability_value)))
    if not isclose(summary.final_nav, summary.final_cash+sum(value for _, value in components), rel_tol=1e-9, abs_tol=1e-6):
        raise ValueError('Actual terminal NAV components do not reconcile')
    return FixedEvaluationResult(FIXED_DECODE_VERSION, summary, tuple(evaluator.decisions),
        components, result.provenance.get('pending_orders', '[]'))
