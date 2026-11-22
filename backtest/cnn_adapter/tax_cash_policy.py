"""Opt-in T1_OPEN tax cash planning with actual fill/CA feedback and journal publication.

Declaration availability and settlement mapping remain explicit caller assertions;
calendar and cent rounding follow the declared model, without FORMAL_ACTUAL promotion.
"""

from collections.abc import Callable
from dataclasses import dataclass, replace
from datetime import date, datetime, time
from decimal import Decimal
from typing import Any

from backtest_core.contracts.account import AccountState
from backtest_core.contracts.account_actions import CashReceivable, RecordPosition
from backtest_core.contracts.cash import CashOperation, CashOperationKind, cash_key
from backtest_core.contracts.cash_policy import CashPhase, CashPolicyContext
from backtest_core.contracts.config import ExecutionConfig, PortfolioConfig
from backtest_core.contracts.enums import EventStatus, ExecutionMode
from backtest_core.contracts.events import TradeEvent
from backtest_core.contracts.execution_feedback import ExecutionUpdate
from backtest_core.engine import run_account_backtest_from_orders
from backtest_core.engine.cash import apply_cash_operation

from .tax_execution import (
    OWNER,
    RESERVATION,
    TaxExecutionState,
    _advance_tax,
    _commit_on_ledger,
    advance_tax,
    calendar_binding_for,
    ceil_cents,
    receipt_amount_matches_entitlement,
    receipt_entitlement_issues,
    reconcile_tax_cash_journal,
    tax_cash_source,
)
from .tax_ledger.contracts import (
    CAQuantityBinding,
    CAQuantityBindingV2,
    CAQuantityFact,
    DayClose,
    DividendAllocationV2,
    DividendEvent,
    DividendEventV2,
    DividendReceipt,
    FillFact,
    PositionCoverage,
    canonical,
    exact_tax,
    rational,
    rational_cents,
    stable_id,
    text,
)
from .tax_ledger.ledger import HoldingTaxLedger


def quantity_actions(account, bindings, cutoff):
    known = {identifier for b in bindings for identifier in (b.record_id, b.create_id, b.list_id)}
    for b in bindings:
        if b.known_asof > cutoff:
            raise ValueError("quantity source knowledge not yet available")
    for identifier, item in account.unlisted_entitlements.items():
        b = next((b for b in bindings if b.create_id == identifier), None)
        if b is None:
            continue
        if (item.event_id, item.instrument_id, item.listing_date) != (b.event_id, b.code, b.listing_date):
            raise ValueError("authoritative entitlement binding mismatch")
    return known


@dataclass(frozen=True)
class DividendDeclaration:
    event: DividendEvent
    record_operation_id: str
    known_asof: datetime
    availability_source: str
    receivable_operation_id: str | None = None
    payment_operation_id: str | None = None
    core_event_id: str | None = None

    def __post_init__(self) -> None:
        text(self.record_operation_id, "record_operation_id")
        text(self.availability_source, "availability_source caller assertion")
        if self.known_asof.tzinfo is None or self.known_asof.utcoffset() is None:
            raise ValueError("declaration knowledge requires a timezone-aware fixture/source clock")
        if (self.receivable_operation_id is None) != (self.payment_operation_id is None):
            raise ValueError("receipt mapping requires both receivable and payment operation IDs")
        for identifier in (self.receivable_operation_id, self.payment_operation_id):
            if identifier is not None:
                text(identifier, "CA operation ID")
        if self.core_event_id is not None:
            text(self.core_event_id, "core_event_id")

    @property
    def cash_event_id(self) -> str:
        return self.core_event_id or self.event.event_id


@dataclass(frozen=True)
class PolicyCashPlan:
    operations: tuple[CashOperation, ...]
    reserve_upper_cents: int | None
    unreserved_cents: int | None
    issues: tuple[str, ...]
    failures: tuple[str, ...]

    @property
    def cash_funded(self) -> bool:
        return self.unreserved_cents == 0 and not self.failures


@dataclass(frozen=True, slots=True)
class GuardRecordMapping:
    account_id: str
    event_id: str
    instrument_id: str
    source_id: str
    record: RecordPosition | None

    def __post_init__(self) -> None:
        for value in (self.account_id, self.event_id, self.instrument_id, self.source_id):
            text(value, "guard record/source identity")
        if self.record is not None:
            if type(self.record) is not RecordPosition or (self.record.event_id, self.record.instrument_id) != (self.event_id, self.instrument_id):
                raise ValueError("guard mapping requires matching public record operation")
            object.__setattr__(self, "record", replace(self.record))

    def zero_proven(self, account: AccountState) -> bool:
        if self.record is None or self.record.operation_id not in account.processed_action_operations:
            return False
        quantity = account.record_positions.get(self.record.operation_id)
        if type(quantity) not in (int, float) or quantity != 0:
            return False
        for entry in account.unlisted_entitlements.values():
            if (entry.event_id == self.event_id or entry.instrument_id == self.instrument_id) and (
                type(entry.shares) not in (int, float) or entry.shares != 0
            ):
                return False
        for entry in account.cash_receivables.values():
            if (entry.event_id == self.event_id or entry.instrument_id == self.instrument_id) and (
                type(entry.gross_amount) not in (int, float) or entry.gross_amount != 0
            ):
                return False
        return True

    def exposure_status(self, account: AccountState, day: date, *, record_due: bool) -> str:
        if self.record is not None:
            if self.record.operation_id in account.processed_action_operations:
                return "PROVEN_ZERO" if self.zero_proven(account) else "UNKNOWN"
            if self.record.effective_date > day or (self.record.effective_date == day and not record_due):
                return "PENDING_RECORD"
        return "UNKNOWN"


def known_guard_actions(
    account: AccountState, guards: tuple[GuardRecordMapping, ...], day: date,
    *, record_due: bool = True,
) -> tuple[set[str], set[str]]:
    known, issues = set(), set()
    for guard in guards:
        status = guard.exposure_status(account, day, record_due=record_due)
        if status == "PENDING_RECORD":
            continue
        if status == "PROVEN_ZERO":
            assert guard.record is not None
            known.add(guard.record.operation_id)
        else:
            issues.add(f"unresolved_guard_exposure:{guard.event_id}")
    return known, issues


def _floor_cents(value: float) -> int:
    numerator, denominator = Decimal(str(value)).as_integer_ratio()
    return numerator * 100 // denominator


def _exposure(
    state: TaxExecutionState, context: CashPolicyContext,
    declarations: tuple[DividendDeclaration, ...], known_asof: datetime,
    guard_records: tuple[GuardRecordMapping, ...] = (), source_coverage_complete: bool | None = None,
    quantity_bindings: tuple[CAQuantityBinding, ...] = (),
) -> tuple[int, set[str], bool]:
    amounts: dict[tuple[str, str, str], int] = {}
    issues = set(receipt_entitlement_issues(state.ledger))
    unknown = bool(issues)
    accounts = {opening.account_id for opening in state.ledger.openings}
    codes = {opening.code for opening in state.ledger.openings}
    visible = tuple(item for item in declarations if item.known_asof <= known_asof)
    known_actions = {identifier for item in visible
                     for identifier in (item.record_operation_id, item.receivable_operation_id, item.payment_operation_id)
                     if identifier is not None}
    record_due = context.phase in (CashPhase.BEFORE_DECISION, CashPhase.AFTER_ALL_FILLS_AND_TERMINAL_ACTIONS)
    guard_actions, guard_issues = known_guard_actions(context.state, guard_records, context.trading_date, record_due=record_due)
    if guard_issues:
        raise ValueError("unknown corporate-action entitlement: " + ",".join(sorted(guard_issues)))
    known_actions.update(guard_actions)
    quantity_ids = quantity_actions(context.state, quantity_bindings, known_asof)
    known_actions.update(quantity_ids)
    issues.update(guard_issues)
    unknown |= bool(guard_issues)
    if source_coverage_complete is False:
        issues.add("caller_ca_source_coverage_unknown")
        unknown = True
    if set(context.state.unlisted_entitlements) - quantity_ids or set(context.state.processed_action_operations) - known_actions:
        issues.add("corporate_action_origin_or_coverage_unknown")
        unknown = True
    if any(code not in codes and shares for code, shares in context.state.positions.items()):
        raise ValueError("actual position outside explicitly bound opening scope")
    for opening in state.ledger.openings:
        if not opening.quantity_complete or opening.tax_history_clean is not True or opening.source_id is None:
            issues.add("opening_coverage_unknown")
            unknown = True
        if any(lot.acquired_settlement_date is None or lot.source_id is None for lot in opening.lots):
            issues.add("opening_lot_history_unknown")
            unknown = True
    for coverage in state.ledger.coverage:
        gaps = set(coverage.issues)
        if calendar_binding_for(state) is None:
            gaps.discard("special_calendar_unconfirmed")
        issues.update(gaps)
        unknown |= bool(gaps)
    allocated = set()
    for allocation in state.ledger.allocations:
        key = allocation.account_id, allocation.code, allocation.event_id
        allocated.add(key)
        if allocation.gross_per_share is None or allocation.source_id is None:
            issues.add("entitlement_amount_or_source_unknown")
            unknown = True
            continue
        if type(allocation) is DividendAllocationV2:
            cents = 0 if not allocation.remaining_shares else allocation.remaining_shares * rational_cents(
                rational(allocation) / allocation.remaining_shares / 5)
        else:
            cents = allocation.remaining_shares * ceil_cents(exact_tax(allocation.gross_per_share, 1, "0.2"))
        amounts[key] = amounts.get(key, 0) + cents
    registered: dict[tuple[str, str, str], DividendDeclaration] = {}
    for declaration in declarations:
        if declaration.known_asof > known_asof:
            continue
        event = declaration.event
        key = event.account_id, event.code, event.event_id
        previous = registered.get(key)
        if previous is not None and previous != declaration:
            raise ValueError("declaration payload/knowledge conflict")
        registered[key] = declaration
        if event.account_id not in accounts or event.code not in codes:
            raise ValueError("declaration requires an explicit allowed opening scope")
        prior = next((item for item in state.ledger.dividends
                      if (item.account_id, item.code, item.event_id) == key), None)
        if prior is not None and prior != event:
            raise ValueError("declaration conflicts with committed dividend fact")
        if event.record_date > context.trading_date or key in allocated:
            continue
        record_id = declaration.record_operation_id
        if record_id in context.state.record_positions:
            if record_id not in context.state.processed_action_operations:
                raise ValueError("record position lacks an applied core CA operation")
            shares = context.state.record_positions[record_id]
        elif event.record_date == context.trading_date:
            shares = context.state.positions.get(event.code, 0)
            preview = context.buy_preview
            if preview is not None and preview.order.instrument_id == event.code:
                shares += preview.shares
        else:
            issues.add("past_record_position_unknown")
            unknown = True
            continue
        if not float(shares).is_integer() or shares < 0:
            raise ValueError("ordinary A-share record quantity must be nonnegative integer shares")
        if event.gross_per_share is None or event.source_id is None:
            if shares:
                issues.add("declared_cash_dividend_amount_or_source_unknown")
                unknown = True
            continue
        basis = event.taxable_base_per_record_share if type(event) is DividendEventV2 else event.gross_per_share
        amounts[key] = int(shares) * ceil_cents(exact_tax(basis, 1, "0.2"))
    return sum(amounts.values()), issues, unknown


def plan_policy_cash(
    state: TaxExecutionState, context: CashPolicyContext, *,
    declarations: tuple[DividendDeclaration, ...] = (), known_asof: datetime,
    guard_records: tuple[GuardRecordMapping, ...] = (), source_coverage_complete: bool | None = None,
    quantity_bindings: tuple[CAQuantityBinding, ...] = (),
) -> PolicyCashPlan:
    """Plan without advancing facts or processed IDs; source availability is caller asserted.

    The caller binds known_asof to the actual T1_OPEN phase clock. Actual fills and
    actual CA cash receipts belong to post-execution feedback, never this registry.
    """
    calendar_binding_for(state)
    if context.trading_date < state.as_of:
        raise ValueError("unsupported profile or reverse cash planning date")
    preflight = context.phase in (CashPhase.BEFORE_OPEN_ORDERS, CashPhase.BEFORE_DECISION, CashPhase.BEFORE_BUY_COMMIT)
    if preflight and state.ledger.closes and state.ledger.closes[-1].settlement_date >= context.trading_date:
        raise ValueError("closed-day facts cannot be replayed into an earlier intraday phase")
    accounts = {opening.account_id for opening in state.ledger.openings}
    if len(accounts) != 1 or any(group.account_id not in accounts for group in state.groups):
        raise ValueError("cash planning requires one explicitly bound securities account")
    account_id = next(iter(accounts))
    if known_asof.tzinfo is None or known_asof.utcoffset() is None or known_asof.date() != context.trading_date:
        raise ValueError("explicit timezone-aware phase cutoff on trading date required")
    if context.phase == CashPhase.BEFORE_OPEN_ORDERS and known_asof.time().replace(tzinfo=None) > time(9, 30):
        raise ValueError("open phase cannot claim a later close cutoff")
    if context.phase == CashPhase.BEFORE_DECISION and known_asof.time().replace(tzinfo=None) > time(15):
        raise ValueError("decision phase cannot claim a later close cutoff")
    if context.phase == CashPhase.BEFORE_BUY_COMMIT and context.buy_preview is None:
        raise ValueError("buy commit planning requires the actual conditional preview")
    if context.buy_preview is not None and known_asof > context.buy_preview.execution_time:
        raise ValueError("knowledge cutoff cannot follow conditional buy execution")
    candidate = context.state
    for record in state.cash_records:
        if candidate.cash_book.ledger.get(cash_key(OWNER, record.operation.operation_id)) != record:
            raise ValueError("committed tax journal does not match actual core account")
    if calendar_binding_for(state) is not None:
        state = reconcile_tax_cash_journal(state, candidate, as_of=context.trading_date, reserve_upper_cents=None)
    if any(type(guard) is not GuardRecordMapping or guard.account_id != account_id for guard in guard_records):
        raise ValueError("guard record outside explicitly bound account")
    potential, issues, unknown = _exposure(state, context, declarations, known_asof, guard_records, source_coverage_complete, quantity_bindings)
    operations: list[CashOperation] = []
    failures: set[str] = set()
    attempt = sum(record.operation.owner == OWNER for record in candidate.cash_book.ledger.values())

    def emit(kind: CashOperationKind, amount: float, group: str | None = None) -> None:
        nonlocal candidate
        identifier = stable_id("tax_policy_cash", state.profile, account_id, group or RESERVATION, context.phase.value,
                               context.phase_event_id or context.trading_date.isoformat(), str(attempt + len(operations)))
        reservation = RESERVATION if kind in (CashOperationKind.RESERVE, CashOperationKind.RELEASE) or (
            kind == CashOperationKind.DEBIT and amount > 0
        ) else None
        source = tax_cash_source(state)
        operation = CashOperation(OWNER, identifier, kind, amount, "statutory tax model cash protection", source,
                                  reservation, group)
        candidate, record = apply_cash_operation(candidate, operation, owner=OWNER,
                                                  trading_date=context.trading_date, phase=context.phase)
        operations.append(operation)
        if not record.accepted:
            failures.add(record.reason)

    for group in state.groups:
        issues.update(group.issues)
        if group.payable_cents is None:
            unknown |= group.upper_cents is None
        elif group.status != "PAID" and cash_key(OWNER, group.group_id) not in candidate.cash_book.liabilities:
            emit(CashOperationKind.RECOGNIZE_LIABILITY, group.payable_cents / 100, group.group_id)

    def outstanding(group) -> int:
        paid = sum(ceil_cents(Decimal(str(record.operation.amount)))
                   for record in candidate.cash_book.ledger.values()
                   if record.accepted and record.operation.owner == OWNER
                   and record.operation.kind == CashOperationKind.DEBIT and record.operation.liability_id == group.group_id)
        return max(0, group.payable_cents - paid)

    def requirement() -> int:
        total = potential
        for group in state.groups:
            if group.payable_cents is None:
                total += group.upper_cents or 0
            elif group.status != "PAID":
                total += outstanding(group)
        return total

    def adjust_reserve() -> None:
        held = candidate.cash_book.reservations.get(cash_key(OWNER, RESERVATION), 0.0)
        if unknown:
            if context.phase == CashPhase.BEFORE_BUY_COMMIT:
                raise ValueError("unbounded tax coverage blocks conditional buy commit")
            if candidate.available_cash:
                emit(CashOperationKind.RESERVE, candidate.available_cash)
            return
        if any(type(item.event) is DividendEventV2 for item in declarations) or any(
            type(item) is DividendAllocationV2 for item in state.ledger.allocations
        ):
            # Tax requirements are integer cents. Credit only actual whole cents;
            # retain sub-cent reservation residue rather than emit a float tail.
            delta = requirement() - _floor_cents(held)
            if delta > 0:
                cents = delta if context.phase == CashPhase.BEFORE_BUY_COMMIT else min(delta, _floor_cents(candidate.available_cash))
                if cents:
                    emit(CashOperationKind.RESERVE, cents / 100)
            elif delta < 0:
                emit(CashOperationKind.RELEASE, -delta / 100)
            return
        target = requirement() / 100
        if target > held:
            amount = target - held
            if context.phase != CashPhase.BEFORE_BUY_COMMIT:
                amount = min(amount, candidate.available_cash)
            if amount:
                emit(CashOperationKind.RESERVE, amount)
        elif held > target:
            emit(CashOperationKind.RELEASE, held - target)

    adjust_reserve()
    if context.phase == CashPhase.BEFORE_OPEN_ORDERS:
        for group in state.groups:
            if group.payable_cents is None or group.status == "PAID" or context.trading_date < group.payment_day:
                continue
            owed = candidate.cash_book.liabilities.get(cash_key(OWNER, group.group_id))
            if owed == 0 and any(record.accepted and record.operation.kind == CashOperationKind.DEBIT
                                 and record.operation.liability_id == group.group_id
                                 for record in candidate.cash_book.ledger.values()):
                continue
            amount = outstanding(group) / 100
            held = candidate.cash_book.reservations.get(cash_key(OWNER, RESERVATION), 0.0)
            if amount <= candidate.available_cash + held:
                emit(CashOperationKind.DEBIT, amount, group.group_id)
            else:
                issues.add("payment_waiting_for_own_cash")
    if any(operation.kind == CashOperationKind.DEBIT for operation in operations):
        adjust_reserve()
    target = None if unknown else requirement()
    held = candidate.cash_book.reservations.get(cash_key(OWNER, RESERVATION), 0.0)
    missing = None if target is None else max(0, target - _floor_cents(held))
    return PolicyCashPlan(tuple(operations), target, missing, tuple(sorted(issues)), tuple(sorted(failures)))


class StatutoryTaxCashPolicy:
    """One securities account, T1_OPEN/final-mark; pass as both policy and observer.

    Phase clocks, settlement dates and declaration availability are explicit caller
    assertions. The policy does not attest source-data PIT or broker reconciliation.
    """

    preflight_pure = True
    owner = OWNER

    def __init__(
        self, state: TaxExecutionState, *, account_id: str,
        declarations: tuple[DividendDeclaration, ...],
        phase_clock: Callable[[CashPolicyContext], datetime],
        settlement_day: Callable[[TradeEvent], date], settlement_source: str,
        next_execution_day: Callable[[date], date],
        guard_records: tuple[GuardRecordMapping, ...] = (), source_coverage_id: str | None = None,
        ca_source_complete: bool | None = None, quantity_source_complete: bool | None = None,
        quantity_bindings: tuple[CAQuantityBinding, ...] = (),
    ) -> None:
        calendar_binding_for(state)
        if {opening.account_id for opening in state.ledger.openings} != {account_id}:
            raise ValueError("policy must bind exactly one declared securities account")
        text(account_id, "account_id")
        text(settlement_source, "settlement source caller assertion")
        if state.pending_facts:
            raise ValueError("policy cannot preload future actual facts or date-only CA; use clock-bound declarations")
        codes = {opening.code for opening in state.ledger.openings}
        identifiers: dict[str, tuple[str, str]] = {}
        facts = {}
        for declaration in declarations:
            event = declaration.event
            if event.account_id != account_id or event.code not in codes:
                raise ValueError("CA declaration outside bound account/code scope")
            key = event.code, event.event_id
            if key in facts and facts[key] != declaration:
                raise ValueError("CA declaration payload/knowledge conflict")
            facts[key] = declaration
            for identifier in (declaration.record_operation_id, declaration.receivable_operation_id,
                               declaration.payment_operation_id):
                if identifier is not None and identifier in identifiers and identifiers[identifier] != key:
                    raise ValueError("ambiguous core action mapping across tax facts")
                if identifier is not None:
                    identifiers[identifier] = key
        self._state = state
        self.account_id = account_id
        self.declarations = declarations
        self.phase_clock = phase_clock
        self.settlement_day = settlement_day
        self.settlement_source = settlement_source
        self.next_execution_day = next_execution_day
        if source_coverage_id is not None:
            text(source_coverage_id, "source coverage claim")
        guards = tuple(guard_records)
        if any(type(item) is not GuardRecordMapping or item.account_id != account_id or item.instrument_id not in codes for item in guards):
            raise ValueError("guard mapping must bind the actual policy account")
        guard_ids = [item.record.operation_id for item in guards if item.record is not None]
        if len(guard_ids) != len(set(guard_ids)) or set(guard_ids) & set(identifiers):
            raise ValueError("duplicate guard/declaration operation registration")
        self.guard_records = guards
        self.source_coverage_id = source_coverage_id
        self.ca_source_complete = ca_source_complete
        self.quantity_source_complete = quantity_source_complete
        self.quantity_bindings = tuple(quantity_bindings)
        if any(type(b) not in (CAQuantityBinding, CAQuantityBindingV2) for b in self.quantity_bindings):
            raise ValueError("explicit immutable quantity bindings required")
        ids = [identifier for b in self.quantity_bindings for identifier in (b.record_id, b.create_id, b.list_id)]
        shared = {b.record_id for b in self.quantity_bindings if type(b) is CAQuantityBindingV2
                  for d in declarations if type(d.event) is DividendEventV2
                  and (b.event_id, b.code, b.record_id) == (d.cash_event_id, d.event.code, d.record_operation_id)}
        if (any((b.account_id, b.code) not in {(account_id, code) for code in codes} for b in self.quantity_bindings)
                or len(ids) != len(set(ids)) or set(ids) & set(guard_ids) or set(ids) & set(identifiers) != shared):
            raise ValueError("quantity binding scope or operation identity conflict")
        self._receivables: dict[str, CashReceivable] = {}
        self._observer_active = False
        self._pending_close: date | None = None
        self._work_ledger: HoldingTaxLedger | None = None
        self._work_state: TaxExecutionState | None = None

    @property
    def tax_state(self) -> TaxExecutionState:
        return self._state

    def _begin_feedback(self):
        entry, owner = self._state, self._work_ledger
        owned = (owner is not None and entry is self._work_state and entry.ledger is owner.snapshot()
                 and {opening.account_id for opening in entry.ledger.openings} == {self.account_id})
        draft = owner._fork() if owned else None

        def ledger_for(state):
            nonlocal draft
            binding = calendar_binding_for(state)
            if {opening.account_id for opening in state.ledger.openings} != {self.account_id}:
                raise ValueError("policy must bind exactly one declared securities account")
            if draft is None or state.ledger is not draft.snapshot():
                draft = HoldingTaxLedger(state.ledger.as_of_date, calendar_binding=binding)
                if binding is None:
                    draft.restore(state.ledger)
                else:
                    draft.restore_v2(state.ledger, expected_calendar_binding=binding)
            return draft

        def commit(state, fact, **kwargs):
            return _commit_on_ledger(state, fact, ledger_for(state), **kwargs)

        def advance(state, fact, **kwargs):
            return _advance_tax(state, fact, commit=commit, **kwargs)

        def publish(state):
            if draft is not None and state.ledger is not draft.snapshot():
                raise ValueError("feedback state differs from its private working ledger")
            self._state, self._work_ledger = state, draft
            self._work_state = state if draft is not None else None

        return ledger_for, advance, publish

    def _capture_receivables(self, account: AccountState) -> None:
        for identifier, receivable in account.cash_receivables.items():
            previous = self._receivables.get(identifier)
            if previous is not None and previous != receivable:
                raise ValueError("authoritative receivable payload changed")
            self._receivables[identifier] = replace(receivable)

    def _phase_cutoff(self, context: CashPolicyContext) -> datetime:
        clock = self.phase_clock(context)
        if clock.tzinfo is None or clock.utcoffset() is None or clock.date() != context.trading_date:
            raise ValueError("phase cutoff must be an aware clock on the actual context day")
        if context.phase == CashPhase.BEFORE_OPEN_ORDERS and clock.time().replace(tzinfo=None) > time(9, 30):
            raise ValueError("open phase cannot claim a later close cutoff")
        if context.phase == CashPhase.BEFORE_DECISION and clock.time().replace(tzinfo=None) > time(15):
            raise ValueError("decision phase cannot claim a later close cutoff")
        if context.phase == CashPhase.AFTER_ORDER and context.trades:
            if clock != max(trade.execution_time for trade in context.trades):
                raise ValueError("actual order feedback cutoff must match its public execution clock")
        return clock

    def _local_view(self, state: TaxExecutionState, context: CashPolicyContext) -> tuple[TaxExecutionState, PolicyCashPlan]:
        clock = self._phase_cutoff(context)
        complete = None if self.source_coverage_id is None else (self.ca_source_complete is True and self.quantity_source_complete is True)
        options: dict[str, Any] = {"declarations": self.declarations, "known_asof": clock, "guard_records": self.guard_records,
                                   "source_coverage_complete": complete, "quantity_bindings": self.quantity_bindings}
        plan = plan_policy_cash(state, context, **options)
        view = reconcile_tax_cash_journal(state, context.state, as_of=context.trading_date,
                                          reserve_upper_cents=plan.reserve_upper_cents, issues=plan.issues)
        return view, plan_policy_cash(view, context, **options)

    def on_update(self, update: ExecutionUpdate) -> None:
        """Observe actual core snapshots; only the final close snapshot publishes journal state."""
        self._observer_active = True
        self._capture_receivables(update.pre_state)
        self._capture_receivables(update.post_state)
        ledger_for, _, publish = self._begin_feedback()
        publish(self._quantity_feedback(self._state, update.post_state, update.trading_date, ledger_for=ledger_for))
        if self._pending_close == update.trading_date and update.phase.value == "snapshot":
            context = CashPolicyContext(update.post_state, CashPhase.AFTER_ALL_FILLS_AND_TERMINAL_ACTIONS,
                                        update.trading_date, phase_event_id=update.event_id)
            view, _ = self._local_view(self._state, context)
            publish(view)
            self._pending_close = None

    def _quantity_feedback(self, state, account, on, *, ledger_for=None):
        if not self.quantity_bindings:
            return state
        if ledger_for is not None:
            ledger = ledger_for(state)
        else:
            binding = calendar_binding_for(state)
            ledger = HoldingTaxLedger(state.ledger.as_of_date, calendar_binding=binding)
            if binding is None:
                ledger.restore(state.ledger)
            else:
                ledger.restore_v2(state.ledger, expected_calendar_binding=binding)
        for b in self.quantity_bindings:
            facts = [f for f in ledger.snapshot().ca_facts if f.binding == b]
            for stage, identifier in (("record", b.record_id), ("create", b.create_id), ("list", b.list_id)):
                if identifier not in account.processed_action_operations or any(f.stage == stage for f in facts):
                    continue
                if stage == "record":
                    if not state.ledger.closes or state.ledger.closes[-1].settlement_date != on:
                        continue
                    raw = account.record_positions[identifier]
                    parents = tuple(lot for lot in ledger.snapshot().lots if lot.code == b.code and lot.remaining_shares)
                else:
                    record = next((f for f in facts if f.stage == "record"), None)
                    if record is None:
                        raise ValueError("core quantity preceded parent-lot capture")
                    parents = record.parent_lots
                    if stage == "create":
                        item = account.unlisted_entitlements.get(identifier)
                        if item is None or (item.event_id, item.instrument_id, item.listing_date) != (b.event_id, b.code, b.listing_date):
                            raise ValueError("event-keyed core entitlement observation missing")
                        raw = item.shares
                    else:
                        created = next((f for f in facts if f.stage == "create"), None)
                        if created is None or b.create_id in account.unlisted_entitlements:
                            raise ValueError("listing lacks observed entitlement consumption")
                        raw = created.shares
                if type(raw) not in (int, float) or raw != int(raw) or raw < 0:
                    raise ValueError("fractional or invalid authoritative quantity")
                fact = CAQuantityFact(b, stage, on, int(raw), parents)
                ledger.add_ca_fact(fact)
                facts.append(fact)
        return replace(state, ledger=ledger.snapshot())

    def _register_declarations(self, state: TaxExecutionState, context: CashPolicyContext, *, advance=advance_tax) -> TaxExecutionState:
        clock = self._phase_cutoff(context)
        for declaration in self.declarations:
            if declaration.known_asof > clock:
                continue
            state = advance(state, declaration.event, as_of=context.trading_date,
                            known_on=declaration.known_asof.date(), availability_source=declaration.availability_source)
        return state

    def _actual_receipts(self, state: TaxExecutionState, context: CashPolicyContext, *, advance=advance_tax) -> TaxExecutionState:
        clock = self._phase_cutoff(context)
        for declaration in self.declarations:
            payment_id = declaration.payment_operation_id
            if declaration.known_asof > clock or payment_id is None or payment_id not in context.state.processed_action_operations:
                continue
            event = declaration.event
            if any((item.account_id, item.code, item.event_id) == (self.account_id, event.code, event.event_id)
                   for item in state.ledger.receipts):
                continue
            receivable_id = declaration.receivable_operation_id
            receivable = self._receivables.get(receivable_id or "")
            if receivable is None or receivable_id not in context.state.processed_action_operations:
                raise ValueError("cash receipt requires prior authoritative receivable observation")
            if receivable_id in context.state.cash_receivables or payment_id not in context.state.pending_cash:
                raise ValueError("cash receipt lacks applied event-level payment/removal evidence")
            if receivable.event_id != declaration.cash_event_id or receivable.instrument_id != event.code:
                raise ValueError("cash receipt event/code mapping mismatch")
            if receivable.withheld_amount != 0 or receivable.amount != receivable.gross_amount:
                raise ValueError("full-cash profile cannot assume already-withheld receipts")
            shares = context.state.record_positions.get(declaration.record_operation_id)
            if (shares is None or not float(shares).is_integer() or event.gross_per_share is None
                    or declaration.record_operation_id not in context.state.processed_action_operations):
                raise ValueError("cash receipt entitlement/gross evidence incomplete")
            if (not receipt_amount_matches_entitlement(Decimal(str(receivable.amount)), Decimal(event.gross_per_share), int(shares))
                    or context.state.pending_cash[payment_id] != receivable.amount):
                raise ValueError("cash receipt amount conflicts with authoritative entitlement/payment")
            fact = DividendReceipt(self.account_id, event.code, payment_id, event.event_id, context.trading_date,
                                   str(receivable.gross_amount), f"core-payment:{payment_id};receivable:{receivable_id}")
            state = advance(state, fact, as_of=context.trading_date, known_on=context.trading_date,
                            availability_source=f"observed-core-{context.phase.value}")
        return state

    def operations_for(self, context: CashPolicyContext) -> tuple[CashOperation, ...]:
        if context.phase in (CashPhase.BEFORE_OPEN_ORDERS, CashPhase.BEFORE_DECISION, CashPhase.BEFORE_BUY_COMMIT):
            if self._state.ledger.closes and self._state.ledger.closes[-1].settlement_date >= context.trading_date:
                raise ValueError("closed-day facts cannot be replayed into an earlier intraday phase")
            _, plan = self._local_view(self._state, context)
            return plan.operations
        if not self._observer_active:
            raise ValueError("tax policy requires authoritative observer feedback; attach it as observer")
        self._capture_receivables(context.state)
        ledger_for, advance, publish = self._begin_feedback()
        candidate = self._register_declarations(
            self._quantity_feedback(self._state, context.state, context.trading_date, ledger_for=ledger_for),
            context, advance=advance)
        if context.phase == CashPhase.AFTER_ORDER:
            clock = self._phase_cutoff(context)
            for trade in context.trades:
                if trade.status not in (EventStatus.FILLED, EventStatus.FORCED_EXIT):
                    continue
                if trade.fill_id is None or trade.execution_time > clock:
                    raise ValueError("actual fill identity/phase clock evidence missing")
                settlement = self.settlement_day(trade)
                if settlement != context.trading_date or trade.execution_time.time().replace(tzinfo=None) != time(9, 30):
                    raise ValueError("supported fills require explicit same-day settlement mapping and T1_OPEN clock")
                fact = FillFact(self.account_id, trade.instrument_id, trade.fill_id, settlement,
                                trade.side.value, trade.shares, f"core-fill:{trade.fill_id};{self.settlement_source}")
                candidate = advance(candidate, fact, as_of=context.trading_date, known_on=context.trading_date,
                                    availability_source=f"observed-core-{context.phase.value}")
        elif context.phase == CashPhase.AFTER_ALL_FILLS_AND_TERMINAL_ACTIONS:
            candidate = self._actual_receipts(candidate, context, advance=advance)
            allowed = {opening.code for opening in candidate.ledger.openings}
            if any(code not in allowed and shares for code, shares in context.state.positions.items()):
                raise ValueError("actual close outside bound account/code scope")
            visible_actions = {identifier for item in self.declarations if item.known_asof <= self._phase_cutoff(context)
                               for identifier in (item.record_operation_id, item.receivable_operation_id, item.payment_operation_id)
                               if identifier is not None}
            guard_actions, guard_issues = known_guard_actions(context.state, self.guard_records, context.trading_date)
            visible_actions.update(guard_actions)
            quantity_ids = quantity_actions(context.state, self.quantity_bindings, self._phase_cutoff(context))
            visible_actions.update(quantity_ids)
            ca_complete = not (set(context.state.unlisted_entitlements) - quantity_ids) and not (
                set(context.state.processed_action_operations) - visible_actions
            ) and not guard_issues
            if self.source_coverage_id is not None:
                ca_complete = ca_complete and self.ca_source_complete is True
            coverage = []
            for opening in candidate.ledger.openings:
                shares = context.state.positions.get(opening.code, 0)
                if not float(shares).is_integer():
                    raise ValueError("fractional share close is outside ordinary A-share support")
                quantity_complete = self.source_coverage_id is None or self.quantity_source_complete is True
                coverage.append(PositionCoverage(self.account_id, opening.code, int(shares), ca_complete,
                                                  f"core-close:{context.trading_date.isoformat()}", quantity_complete))
            closing = DayClose(stable_id("tax_close", self.account_id, context.trading_date.isoformat()),
                               context.trading_date, tuple(coverage))
            candidate = advance(candidate, closing, as_of=context.trading_date,
                                next_execution_day=self.next_execution_day(context.trading_date))
            candidate = self._quantity_feedback(candidate, context.state, context.trading_date, ledger_for=ledger_for)
            self._pending_close = context.trading_date
        else:
            raise ValueError("unsupported cash feedback phase")
        view, plan = self._local_view(candidate, context)
        publish(view)
        return plan.operations


def run_tax_account_backtest(
    *, policy: StatutoryTaxCashPolicy, execution_config: ExecutionConfig,
    portfolio_config: PortfolioConfig, observer_fanout: object | None = None, **kwargs: Any,
):
    """Explicit opt-in wrapper binding one logical account to the supported core runner."""
    if execution_config.execution_mode != ExecutionMode.T1_OPEN or execution_config.final_liquidation != "mark":
        raise ValueError("tax execution supports only T1_OPEN/final mark")
    if portfolio_config.lot_size != 100:
        raise ValueError("tax execution supports ordinary 100-share buy lots only")
    if any(lot.remaining_shares for lot in policy.tax_state.ledger.lots):
        raise ValueError("core fresh-account runner cannot import nonempty opening holdings")
    if any(key in kwargs for key in ("cash_policy", "cash_policy_preflight", "observer")):
        raise ValueError("tax wrapper exclusively binds its cash policy and observer")
    dates = kwargs.get("dates") or kwargs.get("execution_calendar")
    boundary = max(policy.tax_state.as_of, policy.tax_state.ledger.as_of_date,
                   policy.tax_state.ledger.closes[-1].settlement_date if policy.tax_state.ledger.closes else policy.tax_state.as_of)
    if not dates or dates[0] <= boundary:
        raise ValueError("explicit execution calendar must start after the committed fact cutoff")
    if kwargs.get("signal_time_of_day", time(15)) != time(15):
        raise ValueError("supported close decision clock is explicitly 15:00")
    observer: Any = policy
    if observer_fanout is not None:
        from .execution_ledger import CompositeObserver
        if type(observer_fanout) is not CompositeObserver or not observer_fanout.observers or observer_fanout.observers[0] is not policy:
            raise ValueError("controlled fanout must start with the actual tax policy")
        members = observer_fanout.observers
        if len({id(item) for item in members}) != len(members) or any(
            isinstance(item, CompositeObserver) or getattr(item, "delegate", None) is not None for item in members
        ):
            raise ValueError("duplicate/nested observer or subdelegation")
        observer = observer_fanout
    result = run_account_backtest_from_orders(
        cash_policy=policy, cash_policy_preflight=True, observer=observer,
        execution_config=execution_config, portfolio_config=portfolio_config, **kwargs,
    )
    final = policy.tax_state
    binding = calendar_binding_for(final)
    verified = HoldingTaxLedger(final.ledger.as_of_date, calendar_binding=binding)
    if binding is None:
        verified.restore(final.ledger)
    else:
        verified.restore_v2(final.ledger, expected_calendar_binding=binding)
    if canonical(verified.snapshot()) != canonical(final.ledger):
        raise ValueError("final tax snapshot verification mismatch")
    issues = policy.tax_state.cash_issues
    shortfall = policy.tax_state.shortfall_cents
    unresolved = policy.tax_state.required_reserve_cents is None or any(
        group.status == "UNRESOLVED" for group in policy.tax_state.groups
    ) or "core_liability_precision_mismatch" in issues
    status = "UNRESOLVED" if unresolved else "UNDERFUNDED" if shortfall else "FUNDED"
    binding = calendar_binding_for(policy.tax_state)
    calendar_provenance = {} if binding is None else {"tax_calendar_binding": binding.digest}
    return replace(result, provenance={**result.provenance, **calendar_provenance, "tax_account_id": policy.account_id,
                                      "tax_execution_profile": policy.tax_state.profile, "source_pit": "caller_asserted",
                                      "tax_calendar_scope": "ordinary_days_1_28" if binding is None else binding.profile,
                                      "formal_actual": "false",
                                      "tax_cash_status": status, "tax_cash_issues": ",".join(issues) or "none"})
