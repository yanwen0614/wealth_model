"""Statutory personal A-share model: EOD facts and owner-scoped cash plans.

Grouping/ceiling and next-execution-day payment are explicit model conventions.
This module does not supply runner phases or promote FORMAL_ACTUAL.
"""

import json
import math
from collections.abc import Callable
from dataclasses import dataclass, replace
from datetime import date
from decimal import Decimal
from fractions import Fraction

from backtest_core.contracts.account import AccountState
from backtest_core.contracts.cash import CashOperation, CashOperationKind, CashOperationRecord, cash_key
from backtest_core.engine.cash import apply_cash_operation

from .tax_ledger.contracts import (
    CalendarBinding,
    DayClose,
    DividendAllocationV2,
    DividendEvent,
    DividendReceipt,
    FillFact,
    LedgerSnapshot,
    LedgerSnapshotV2,
    OpeningPosition,
    TaxObligation,
    TaxObligationV2,
    canonical,
    decimal_parts,
    decimal_value,
    exact_decimal,
    exact_tax,
    rational,
    rational_cents,
    stable_id,
    text,
)
from .tax_ledger.ledger import HoldingTaxLedger

PROFILE = "statutory_personal_a_full_cash_v1"
OWNER = PROFILE
RESERVATION = "confirmed_entitlement_tax"
MODEL_PHASE = "tax_model_explicit_payment_day"


def exact_sum(values: tuple[Decimal, ...] | list[Decimal]) -> Decimal:
    """Integer coefficient addition, independent of the ambient Decimal context."""
    parts = [decimal_parts(value) for value in values]
    exponent = min((power for _, power in parts), default=0)
    coefficient = sum(number * 10 ** (power - exponent) for number, power in parts)
    return decimal_value(f"{coefficient}e{exponent}")


def ceil_cents(value: Decimal) -> int:
    number, exponent = decimal_parts(value)
    if exponent >= -2:
        return number * 10 ** (exponent + 2)
    denominator = 10 ** (-exponent - 2)
    return (number + denominator - 1) // denominator


def _floor_cents(value: Decimal) -> int:
    number, exponent = decimal_parts(value)
    return number * 10 ** (exponent + 2) if exponent >= -2 else number // 10 ** (-exponent - 2)


def _known(value: Decimal | str | None) -> Decimal:
    if value is None:
        raise ValueError("known tax amount invariant violated")
    return decimal_value(value)


@dataclass(frozen=True)
class TaxGroup:
    group_id: str
    obligation_ids: tuple[str, ...]
    account_id: str
    code: str
    event_id: str
    disposal_day: date
    rate: Decimal | None
    unrounded_tax: Decimal | None
    payable_cents: int | None
    upper_cents: int | None
    possible_rates: tuple[Decimal, ...]
    issues: tuple[str, ...]
    payment_day: date
    status: str = "DETERMINED"


@dataclass(frozen=True)
class KnownTaxFact:
    fact: FillFact | DividendEvent | DividendReceipt
    known_on: date
    availability_source: str

    def __post_init__(self) -> None:
        if type(self.known_on) is not date:
            raise ValueError("explicit fact known date required")
        text(self.availability_source, "availability_source caller assertion")


@dataclass(frozen=True)
class TaxExecutionState:
    profile: str
    ledger: LedgerSnapshot
    as_of: date
    groups: tuple[TaxGroup, ...] = ()
    cash_records: tuple[CashOperationRecord, ...] = ()
    pending_cash_operations: tuple[CashOperation, ...] = ()
    required_reserve_cents: int | None = 0
    shortfall_cents: int | None = 0
    cash_issues: tuple[str, ...] = ()
    fact_inputs: tuple[KnownTaxFact, ...] = ()
    pending_facts: tuple[KnownTaxFact, ...] = ()

    @classmethod
    def open(cls, as_of: date, openings: tuple[OpeningPosition, ...], *,
             calendar_binding: CalendarBinding | None = None) -> "TaxExecutionState":
        if not openings:
            raise ValueError("declare the complete allowed code opening scope")
        if len({opening.account_id for opening in openings}) != 1:
            raise ValueError("one TaxExecutionState must bind one core cash account")
        ledger = HoldingTaxLedger(as_of, calendar_binding=calendar_binding)
        for opening in openings:
            ledger.seed_opening(opening)
        if calendar_binding is not None:
            return TaxExecutionStateV2(_snapshot_profile(ledger.snapshot()), ledger.snapshot(), as_of)
        return cls(PROFILE, ledger.snapshot(), as_of)

    def __post_init__(self) -> None:
        if type(self) is TaxExecutionState and (self.profile != PROFILE or type(self.ledger) is not LedgerSnapshot):
            raise ValueError("v1 tax state cannot carry a candidate calendar")

    @property
    def seen_fact_ids(self) -> tuple[str, ...]:
        return tuple(item.fact_id for item in (*self.ledger.fills, *self.ledger.receipts))

    @property
    def attempt_count(self) -> int:
        return len(self.cash_records)


def _snapshot_profile(snapshot: LedgerSnapshot) -> str:
    if type(snapshot) is LedgerSnapshotV2:
        return f"{PROFILE}:{snapshot.calendar_binding.digest}"
    return PROFILE


def calendar_binding_for(state: TaxExecutionState) -> CalendarBinding | None:
    if state.profile != _snapshot_profile(state.ledger):
        raise ValueError("tax profile/calendar mismatch")
    if type(state.ledger) is LedgerSnapshotV2:
        if type(state) is not TaxExecutionStateV2:
            raise ValueError("candidate calendar requires V2 execution state")
        return state.ledger.calendar_binding
    if type(state) is not TaxExecutionState or type(state.ledger) is not LedgerSnapshot:
        raise ValueError("unsupported tax state version")
    return None


@dataclass(frozen=True)
class TaxExecutionStateV2(TaxExecutionState):
    def __post_init__(self) -> None:
        from .tax_ledger.serialization import validated_snapshot_v2
        if type(self.ledger) is not LedgerSnapshotV2:
            raise ValueError("V2 execution state requires bound V2 ledger")
        binding = calendar_binding_for(self)
        assert binding is not None
        validated_snapshot_v2(self.ledger, expected_calendar_binding=binding)
        if len({group.group_id for group in self.groups}) != len(self.groups):
            raise ValueError("duplicate candidate tax group")
        for group in self.groups:
            if type(group.payment_day) is not date or group.payment_day <= group.disposal_day:
                raise ValueError("candidate payment day must strictly follow disposal day")
            derived = next((item for item in _groups(self.ledger, (), group.payment_day)
                            if item.group_id == group.group_id), None)
            if derived is None or replace(group, status=derived.status) != derived:
                raise ValueError("candidate tax group identity/derivation mismatch")
            if group.status == "PAID":
                accepted = {record.operation.operation_id: record.operation for record in self.cash_records
                            if record.accepted and record.operation.owner == OWNER
                            and record.operation.liability_id == group.group_id}
                debits = [operation for operation in accepted.values() if operation.kind == CashOperationKind.DEBIT]
                recognized = [operation for operation in accepted.values()
                              if operation.kind == CashOperationKind.RECOGNIZE_LIABILITY]
                if (group.payable_cents is None or not debits or len(recognized) != 1
                        or _payment_cents(recognized[0].amount) != group.payable_cents
                        or sum(_payment_cents(operation.amount) for operation in debits) != group.payable_cents):
                    raise ValueError("candidate PAID requires accepted complete debit and recognition journal")
        if {identifier for group in self.groups for identifier in group.obligation_ids} != {
                item.obligation_id for item in self.ledger.obligations}:
            raise ValueError("candidate tax groups must cover exactly ledger obligations")
        if any(record.operation.source not in (self.profile, tax_cash_source(self)) for record in self.cash_records):
            raise ValueError("candidate tax journal calendar source mismatch")
        if any(operation.source not in (self.profile, tax_cash_source(self)) for operation in self.pending_cash_operations):
            raise ValueError("candidate pending operation calendar source mismatch")


def tax_cash_source(state: TaxExecutionState) -> str:
    calendar_binding_for(state)
    accounts = {opening.account_id for opening in state.ledger.openings}
    if len(accounts) != 1:
        raise ValueError("tax cash source requires one account")
    return json.dumps([state.profile, next(iter(accounts))], ensure_ascii=True, separators=(",", ":"))


def _fact_identity(fact: FillFact | DividendEvent | DividendReceipt) -> tuple[str, str, str, str]:
    if isinstance(fact, DividendEvent):
        collection, identifier = "dividends", fact.event_id
    elif isinstance(fact, FillFact):
        collection, identifier = "fills", fact.fact_id
    else:
        collection, identifier = "receipts", fact.fact_id
    return collection, fact.account_id, fact.code, identifier


def _groups(snapshot: LedgerSnapshot, previous: tuple[TaxGroup, ...], payment_day: date) -> tuple[TaxGroup, ...]:
    allocations = {item.allocation_id: item for item in snapshot.allocations}
    buckets: dict[tuple, list[TaxObligation]] = {}
    for obligation in snapshot.obligations:
        allocation = allocations[obligation.allocation_id]
        key = (obligation.account_id, obligation.code, allocation.event_id,
               obligation.disposal_date, obligation.rate, obligation.issues)
        buckets.setdefault(key, []).append(obligation)
    old = {item.group_id: item for item in previous}
    result = []
    for (account, code, event, on, rate, issues), members in buckets.items():
        ids = tuple(sorted(item.obligation_id for item in members))
        identifier = stable_id("tax_group", _snapshot_profile(snapshot), account, code, event, on.isoformat(), str(rate), *ids)
        if identifier in old:
            result.append(old[identifier])
            continue
        if not issues and any(type(item) is TaxObligationV2 for item in members):
            exact = sum((rational(item, "tax") if type(item) is TaxObligationV2 else Fraction(_known(item.unrounded_tax))
                         for item in members), Fraction(0))
            amount, cents = exact_decimal(exact), rational_cents(exact)
        else:
            amount = None if issues else exact_sum([_known(item.unrounded_tax) for item in members])
            cents = None if amount is None else ceil_cents(amount)
        date_only = issues == ("special_calendar_unconfirmed",)
        upper = None
        if date_only:
            upper = rational_cents(sum((
                rational(item) * Fraction(1, 5) if type(item) is TaxObligationV2 else
                Fraction(exact_tax(_known(allocations[item.allocation_id].gross_per_share), item.shares, "0.2"))
                for item in members), Fraction(0)))
        result.append(TaxGroup(
            identifier, ids, account, code, event, on, rate, amount, cents,
            upper if date_only else cents,
            (Decimal("0"), Decimal("0.1"), Decimal("0.2")) if date_only else (),
            issues, payment_day, "UNRESOLVED" if issues else "DETERMINED",
        ))
    return tuple(sorted(result, key=lambda item: item.group_id))


def _advance_committed(
    state: TaxExecutionState, fact: FillFact | DividendEvent | DividendReceipt | DayClose,
    *, next_execution_day: date | None = None,
) -> TaxExecutionState:
    """Commit explicit facts on a private ledger; orders and cash deltas are not facts."""
    binding = calendar_binding_for(state)
    ledger = HoldingTaxLedger(state.ledger.as_of_date, calendar_binding=binding)
    if binding is None:
        ledger.restore(state.ledger)
    else:
        ledger.restore_v2(state.ledger, expected_calendar_binding=binding)
    return _commit_on_ledger(state, fact, ledger, next_execution_day=next_execution_day)


def _commit_on_ledger(
    state: TaxExecutionState, fact: FillFact | DividendEvent | DividendReceipt | DayClose,
    ledger: HoldingTaxLedger, *, next_execution_day: date | None = None,
) -> TaxExecutionState:
    if isinstance(fact, (FillFact, DividendReceipt)) and fact.source_id is None:
        raise ValueError("real fill/receipt requires an event-level source")
    if isinstance(fact, (FillFact, DividendReceipt)):
        for previous in (*state.ledger.fills, *state.ledger.receipts):
            if _fact_identity(previous) == _fact_identity(fact) and canonical(previous) != canonical(fact):
                raise ValueError("fact ID payload conflict")
    if isinstance(fact, FillFact):
        ledger.add_fill(fact)
    elif isinstance(fact, DividendEvent):
        ledger.add_dividend(fact)
    elif isinstance(fact, DividendReceipt):
        ledger.record_payment(fact)
    elif isinstance(fact, DayClose):
        if type(next_execution_day) is not date or next_execution_day <= fact.settlement_date:
            raise ValueError("explicit next execution day must follow disposal settlement day")
        ledger.close_day(fact)
    else:
        raise ValueError("only actual ledger facts or DayClose are accepted")  # noqa: TRY004
    snapshot = ledger.snapshot()
    groups = state.groups
    if isinstance(fact, DayClose):
        assert next_execution_day is not None
        groups = _groups(snapshot, groups, next_execution_day)
    return replace(state, ledger=snapshot, groups=groups)


def _occurred_on(fact: FillFact | DividendEvent | DividendReceipt) -> date:
    if isinstance(fact, FillFact):
        return fact.settlement_date
    if isinstance(fact, DividendReceipt):
        return fact.actual_date
    return fact.record_date


def advance_tax(
    state: TaxExecutionState, fact: FillFact | DividendEvent | DividendReceipt | DayClose,
    *, as_of: date, known_on: date | None = None, availability_source: str | None = None,
    next_execution_day: date | None = None,
) -> TaxExecutionState:
    """Bind caller-asserted knowledge time; queued future inputs never enter current lots.

    availability_source identifies the caller's evidence/fixture clock, not a verified
    publisher timestamp. This contract alone does not prove source-data PIT.
    """
    return _advance_tax(state, fact, as_of=as_of, known_on=known_on,
                        availability_source=availability_source, next_execution_day=next_execution_day,
                        commit=_advance_committed)


def _advance_tax(
    state: TaxExecutionState, fact: FillFact | DividendEvent | DividendReceipt | DayClose,
    *, as_of: date, known_on: date | None = None, availability_source: str | None = None,
    next_execution_day: date | None = None, commit: Callable[..., TaxExecutionState],
) -> TaxExecutionState:
    if type(as_of) is not date or as_of < state.as_of:
        raise ValueError("explicit monotonic actual fact cutoff required")
    inputs, pending = list(state.fact_inputs), list(state.pending_facts)
    if isinstance(fact, (FillFact, DividendEvent, DividendReceipt)):
        if known_on is None or availability_source is None:
            raise ValueError("fact requires known_on and availability_source caller assertion")
        envelope = KnownTaxFact(fact, known_on, availability_source)
        prior = next((item for item in inputs if _fact_identity(item.fact) == _fact_identity(fact)), None)
        if prior is not None and prior != envelope:
            raise ValueError("fact ID payload/knowledge conflict")
        if prior is None:
            inputs.append(envelope)
            pending.append(envelope)
    elif not isinstance(fact, DayClose):
        raise ValueError("only actual facts or DayClose are accepted")  # noqa: TRY004
    candidate = state
    remaining = []
    for envelope in sorted(pending, key=lambda item: (not isinstance(item.fact, DividendEvent), _occurred_on(item.fact))):
        occurred = isinstance(envelope.fact, DividendEvent) or _occurred_on(envelope.fact) <= as_of
        if envelope.known_on <= as_of and occurred:
            candidate = commit(candidate, envelope.fact)
        else:
            remaining.append(envelope)
    if isinstance(fact, DayClose):
        if fact.settlement_date > as_of:
            raise ValueError("cannot close a future settlement day")
        candidate = commit(candidate, fact, next_execution_day=next_execution_day)
    return replace(candidate, as_of=as_of, fact_inputs=tuple(inputs), pending_facts=tuple(remaining))


@dataclass(frozen=True)
class TaxCashPlan:
    base_tax: TaxExecutionState
    base_cash: AccountState
    execution_day: date
    operations: tuple[CashOperation, ...]
    required_reserve_cents: int
    shortfall_cents: int
    issues: tuple[str, ...]

    @property
    def cash_funded(self) -> bool:
        return self.shortfall_cents == 0 and not self.issues


def receipt_amount_matches_entitlement(actual: Decimal, gross: Decimal, shares: int) -> bool:
    """Exact source total or the single finite core binary64 product; never a tolerance band."""
    if (type(actual) is not Decimal or type(gross) is not Decimal or type(shares) is not int or shares < 0
            or not actual.is_finite() or not gross.is_finite() or actual < 0 or gross < 0):
        return False
    if actual == exact_tax(gross, shares, "1"):
        return True
    try:
        quantity, per_share = float(shares), float(gross)
    except (OverflowError, ValueError):
        return False
    if (not math.isfinite(quantity) or not math.isfinite(per_share) or int(quantity) != shares
            or Decimal(str(per_share)) != gross):
        return False
    mechanical = quantity * per_share
    return math.isfinite(mechanical) and actual == Decimal(str(mechanical))


def receipt_entitlement_issues(snapshot: LedgerSnapshot) -> tuple[str, ...]:
    """Reconcile actual receipt amounts with registered entitlement, including sold lots."""
    issues = set()
    for receipt in snapshot.receipts:
        allocations = [item for item in snapshot.allocations
                       if (item.account_id, item.code, item.event_id) ==
                       (receipt.account_id, receipt.code, receipt.event_id)]
        if any(item.gross_per_share is None for item in allocations) or not allocations:
            issues.add("receipt_entitlement_reconciliation_unknown")
        else:
            expected = exact_sum([exact_tax(_known(item.gross_per_share), item.registered_shares, "1")
                                  for item in allocations])
            if expected == receipt.actual_amount:
                continue
            events = [event for event in snapshot.dividends if (event.account_id, event.code, event.event_id) ==
                      (receipt.account_id, receipt.code, receipt.event_id)]
            event = events[0] if len(events) == 1 else None
            registered = sum(item.registered_shares for item in allocations)
            covers = [] if event is None else [item for close in snapshot.closes if close.settlement_date == event.record_date
                                               for item in close.coverage if (item.account_id, item.code) == (receipt.account_id, receipt.code)]
            coherent = (event is not None and event.gross_per_share is not None and event.source_id is not None
                        and receipt.source_id is not None and len(covers) == 1
                        and covers[0].source_id is not None and covers[0].observed_shares == registered
                        and covers[0].quantity_facts_complete is True and covers[0].dividend_events_complete is True
                        and all((item.record_date, item.gross_per_share, item.source_id, item.pay_date) ==
                                (event.record_date, event.gross_per_share, event.source_id, event.pay_date) for item in allocations))
            if coherent and event is not None and event.gross_per_share is not None:
                if receipt_amount_matches_entitlement(Decimal(receipt.actual_amount), _known(event.gross_per_share), registered):
                    continue
            else:
                issues.add("receipt_entitlement_reconciliation_unknown")
            issues.add("receipt_entitlement_amount_mismatch")
    return tuple(sorted(issues))


def _potential(state: TaxExecutionState) -> tuple[int, tuple[str, ...]]:
    upper_cents = 0
    issues = set()
    for allocation in state.ledger.allocations:
        if not allocation.remaining_shares:
            continue
        if allocation.gross_per_share is None or allocation.source_id is None:
            issues.add("unbounded_entitlement_input_unknown")
            continue
        # Any future disposal partition's group-ceil sum is bounded by share/event atomic ceils.
        if type(allocation) is DividendAllocationV2:
            if allocation.remaining_shares:
                upper_cents += allocation.remaining_shares * rational_cents(rational(allocation) / allocation.remaining_shares / 5)
        else:
            upper_cents += allocation.remaining_shares * ceil_cents(exact_tax(
                allocation.gross_per_share, 1, "0.2",
            ))
    # A day's date uncertainty is bounded only for its own identified obligations.
    for coverage in state.ledger.coverage:
        issues.update(issue for issue in coverage.issues
                      if issue != "special_calendar_unconfirmed" or calendar_binding_for(state) is not None)
    for opening in state.ledger.openings:
        if not opening.quantity_complete or opening.tax_history_clean is not True or opening.source_id is None:
            issues.add("opening_coverage_unknown")
        if any(lot.source_id is None or lot.acquired_settlement_date is None for lot in opening.lots):
            issues.add("opening_lot_history_unknown")
    for group in state.groups:
        if group.status == "UNRESOLVED" and group.upper_cents is None:
            issues.update(group.issues)
    issues.update(receipt_entitlement_issues(state.ledger))
    return upper_cents, tuple(sorted(issues))


def _operation(state: TaxExecutionState, kind: CashOperationKind, amount: float,
               on: date, group: str = "reserve", sequence: int = 0) -> CashOperation:
    prior = [record for record in state.cash_records
             if record.operation.kind == kind and record.operation.liability_id == (None if group == "reserve" else group)]
    identifier = stable_id("tax_cash", state.profile, group, kind.value, on.isoformat(), str(len(prior)), str(sequence))
    return CashOperation(
        OWNER, identifier, kind, amount, "statutory tax model", state.profile,
        RESERVATION if kind in (CashOperationKind.RESERVE, CashOperationKind.RELEASE) or (
            kind == CashOperationKind.DEBIT and amount > 0
        ) else None,
        None if group == "reserve" else group,
    )


def prepare_tax_plan(state: TaxExecutionState, account: AccountState, on: date) -> TaxCashPlan:
    """Pure simulation against public core cash primitives; publishes no tax state."""
    calendar_binding_for(state)
    if type(on) is not date:
        raise ValueError("unsupported profile or execution day")
    if on < state.as_of:
        raise ValueError("execution day precedes actual fact cutoff")
    if any(item.known_on <= on and (isinstance(item.fact, DividendEvent) or _occurred_on(item.fact) <= on)
           for item in state.pending_facts):
        raise ValueError("advance actual fact clock before planning due queued facts")
    if state.ledger.closes and on < state.ledger.closes[-1].settlement_date:
        raise ValueError("execution day precedes committed tax close")
    for record in state.cash_records:
        if account.cash_book.ledger.get(cash_key(OWNER, record.operation.operation_id)) != record:
            raise ValueError("cash account does not contain committed tax journal")
    committed_ids = {record.operation.operation_id for record in state.cash_records}
    if any(record.operation.owner == OWNER and record.operation.operation_id not in committed_ids
           for record in account.cash_book.ledger.values()):
        raise ValueError("cash account contains uncommitted tax owner operations")
    if calendar_binding_for(state) is not None:
        reconcile_tax_cash_journal(state, account, as_of=on, reserve_upper_cents=None)
    potential, gaps = _potential(state)
    candidate = account
    operations: list[CashOperation] = []

    def emit(kind: CashOperationKind, amount: float, group: str = "reserve") -> None:
        nonlocal candidate
        operation = _operation(state, kind, amount, on, group, len(operations))
        candidate, _ = apply_cash_operation(candidate, operation, owner=OWNER, trading_date=on, phase=MODEL_PHASE)
        operations.append(operation)

    for group in state.groups:
        key = cash_key(OWNER, group.group_id)
        if group.payable_cents is not None and key not in candidate.cash_book.liabilities:
            emit(CashOperationKind.RECOGNIZE_LIABILITY, group.payable_cents / 100, group.group_id)

    def required() -> int:
        total = potential
        for group in state.groups:
            if group.payable_cents is None:
                total += group.upper_cents or 0
            elif group.status != "PAID":
                owed = candidate.cash_book.liabilities.get(cash_key(OWNER, group.group_id))
                total += group.payable_cents if owed is None else ceil_cents(Decimal(str(owed)))
        return total

    def adjust_reserve() -> None:
        held = candidate.cash_book.reservations.get(cash_key(OWNER, RESERVATION), 0.0)
        target = required() / 100
        if target > held:
            emit(CashOperationKind.RESERVE, target - held)
        elif held > target:
            emit(CashOperationKind.RELEASE, held - target)

    adjust_reserve()
    for group in state.groups:
        if group.payable_cents is not None and group.status != "PAID" and on >= group.payment_day:
            emit(CashOperationKind.DEBIT, group.payable_cents / 100, group.group_id)
    # A successful debit consumes only its liability's reserve; release any remaining surplus.
    adjust_reserve()
    required_cents = required()
    held = candidate.cash_book.reservations.get(cash_key(OWNER, RESERVATION), 0.0)
    missing = max(0, required_cents - _floor_cents(Decimal(str(held))))
    failures = tuple(sorted({record.reason for operation in operations
                             if not (record := candidate.cash_book.ledger[cash_key(OWNER, operation.operation_id)]).accepted}))
    return TaxCashPlan(state, account, on, tuple(operations), required_cents, missing, tuple(sorted(set(gaps + failures))))


def apply_tax_plan(
    state: TaxExecutionState, account: AccountState, plan: TaxCashPlan,
) -> tuple[AccountState, TaxExecutionState]:
    """Apply a frozen plan through core and publish only actual core journal outcomes."""
    if state != plan.base_tax or account != plan.base_cash:
        try:
            replay = accept_tax_plan(plan.base_tax, plan, account)
        except ValueError as error:
            raise ValueError("stale tax/cash plan") from error
        if state == replay:
            return account, state
        raise ValueError("stale tax/cash plan")
    candidate = account
    for operation in plan.operations:
        candidate, _ = apply_cash_operation(
            candidate, operation, owner=OWNER, trading_date=plan.execution_day, phase=MODEL_PHASE,
        )
    return candidate, accept_tax_plan(state, plan, candidate)


def accept_tax_plan(state: TaxExecutionState, plan: TaxCashPlan, account: AccountState) -> TaxExecutionState:
    """Publish journaled core results after checking the frozen base and exact outcomes."""
    if state != plan.base_tax or plan != prepare_tax_plan(state, plan.base_cash, plan.execution_day):
        raise ValueError("stale or altered tax plan")
    expected = plan.base_cash
    records = list(state.cash_records)
    for operation in plan.operations:
        expected, wanted = apply_cash_operation(
            expected, operation, owner=OWNER, trading_date=plan.execution_day, phase=MODEL_PHASE,
        )
        record = account.cash_book.ledger.get(cash_key(OWNER, operation.operation_id))
        if record != wanted:
            raise ValueError("missing or conflicting actual core cash receipt")
        assert record is not None
        prior = next((item for item in records if item.operation.operation_id == operation.operation_id), None)
        if prior is not None:
            if prior != record:
                raise ValueError("cash receipt payload conflict")
        else:
            records.append(record)
    if account != expected:
        raise ValueError("cash account changed outside the frozen tax plan")
    groups = []
    for group in state.groups:
        paid = any(record.accepted and record.operation.kind == CashOperationKind.DEBIT
                   and record.operation.liability_id == group.group_id for record in records)
        status = "PAID" if paid else "UNRESOLVED" if group.payable_cents is None else (
            "UNDERFUNDED" if plan.shortfall_cents else "DETERMINED"
        )
        groups.append(replace(group, status=status))
    latest: dict[tuple, CashOperationRecord] = {}
    for record in records:
        operation = record.operation
        latest[(operation.kind, operation.reservation_id, operation.liability_id)] = record
    pending = tuple(record.operation for record in latest.values() if not record.accepted)
    return replace(state, groups=tuple(groups), cash_records=tuple(records), pending_cash_operations=pending,
                   required_reserve_cents=plan.required_reserve_cents, shortfall_cents=plan.shortfall_cents,
                   cash_issues=plan.issues)


def _payment_cents(amount: float) -> int:
    numerator, power = decimal_parts(decimal_value(str(amount)))
    if power >= -2:
        return numerator * 10 ** (power + 2)
    denominator = 10 ** (-power - 2)
    if numerator % denominator:
        raise ValueError("tax liability/payment amount must be integer cents")
    return numerator // denominator


def reconcile_tax_cash_journal(
    state: TaxExecutionState, account: AccountState, *, as_of: date,
    reserve_upper_cents: int | None, issues: tuple[str, ...] = (),
) -> TaxExecutionState:
    """Pure reconciliation of observed public cash records, including actual runner phases.

    Cash cutoff does not advance the fact clock. Source account provenance is caller
    asserted; no lots, facts, account balances or observed receipts are synthesized.
    """
    calendar_binding_for(state)
    if type(as_of) is not date or as_of < state.as_of:
        raise ValueError("invalid journal profile or reverse cutoff")
    if reserve_upper_cents is not None and (type(reserve_upper_cents) is not int or reserve_upper_cents < 0):
        raise ValueError("reserve upper must be nonnegative integer cents or unknown")
    groups = {group.group_id: group for group in state.groups}
    accounts = {opening.account_id for opening in state.ledger.openings}
    if len(accounts) != 1 or any(group.account_id not in accounts for group in state.groups):
        raise ValueError("tax journal requires one explicitly bound securities account")
    expected_source = tax_cash_source(state)
    owned: dict[str, CashOperationRecord] = {}
    paid: dict[str, int] = {}
    debited: set[str] = set()
    recognized: dict[str, int] = {}
    notes = set(issues)
    phases = {MODEL_PHASE, "before_open_orders", "before_decision", "before_buy_commit",
              "after_order", "after_all_fills_and_terminal_actions"}
    for key, record in account.cash_book.ledger.items():
        operation = record.operation
        if operation.owner != OWNER:
            continue
        legacy_source = operation.source == state.profile and record.phase == MODEL_PHASE
        if key != cash_key(OWNER, operation.operation_id) or (operation.source != expected_source and not legacy_source):
            raise ValueError("invalid tax cash journal identity/source")
        if date.fromisoformat(record.trading_date) > as_of or record.phase not in phases:
            raise ValueError("unobserved future or unsupported cash receipt phase")
        if operation.reservation_id not in (None, RESERVATION):
            raise ValueError("unknown tax reservation ID")
        if operation.kind in (CashOperationKind.RESERVE, CashOperationKind.RELEASE):
            if operation.reservation_id != RESERVATION or operation.liability_id is not None:
                raise ValueError("invalid owner reservation operation")
        elif operation.kind in (CashOperationKind.RECOGNIZE_LIABILITY, CashOperationKind.DEBIT):
            group = groups.get(operation.liability_id or "")
            if group is None or group.payable_cents is None:
                raise ValueError("unknown tax liability or unresolved obligation")
            cents = _payment_cents(operation.amount)
            if operation.kind == CashOperationKind.RECOGNIZE_LIABILITY:
                if operation.reservation_id is not None or cents != group.payable_cents:
                    raise ValueError("recognition differs from known integer-cent obligation")
                if record.accepted:
                    recognized[group.group_id] = recognized.get(group.group_id, 0) + 1
            elif cents > group.payable_cents:
                raise ValueError("payment exceeds known obligation")
            elif record.accepted:
                paid[group.group_id] = paid.get(group.group_id, 0) + cents
                debited.add(group.group_id)
        else:
            raise ValueError("unsupported tax cash journal operation")
        owned[operation.operation_id] = record
    for previous in state.cash_records:
        if owned.get(previous.operation.operation_id) != previous:
            raise ValueError("committed tax cash journal missing or payload conflict")
    for key in account.cash_book.reservations:
        if json.loads(key)[0] == OWNER and key != cash_key(OWNER, RESERVATION):
            raise ValueError("unknown tax reservation ID")
    for key in account.cash_book.liabilities:
        if json.loads(key)[0] == OWNER and key not in {cash_key(OWNER, identifier) for identifier in groups}:
            raise ValueError("unknown tax liability")
    held = account.cash_book.reservations.get(cash_key(OWNER, RESERVATION), 0.0)
    missing = None if reserve_upper_cents is None else max(0, reserve_upper_cents - _floor_cents(Decimal(str(held))))
    if reserve_upper_cents is None:
        notes.add("reserve_upper_unknown")
    updated = []
    for group in state.groups:
        complete = False
        if group.payable_cents is not None:
            total_paid = paid.get(group.group_id, 0)
            if total_paid > group.payable_cents or recognized.get(group.group_id, 0) > 1:
                raise ValueError("tax journal exceeds known obligation")
            balance = account.cash_book.liabilities.get(cash_key(OWNER, group.group_id))
            if (balance is not None) != (recognized.get(group.group_id) == 1):
                raise ValueError("liability balance lacks matching actual recognition journal")
            if balance is not None and not total_paid and group.group_id not in debited:
                if decimal_value(str(balance)) != decimal_value(f"{group.payable_cents}e-2"):
                    raise ValueError("recognition journal conflicts with actual liability balance")
            if total_paid or group.group_id in debited:
                if recognized.get(group.group_id) != 1 or balance is None:
                    raise ValueError("debit lacks real recognized liability")
                remaining = group.payable_cents - total_paid
                if decimal_value(str(balance)) != decimal_value(f"{remaining}e-2"):
                    if remaining == 0:
                        raise ValueError("paid journal conflicts with actual liability balance")
                    notes.add("core_liability_precision_mismatch")
                complete = remaining == 0 and balance == 0
            status = "PAID" if complete else "UNDERFUNDED" if missing else "DETERMINED"
        else:
            status = "UNRESOLVED"
        updated.append(replace(group, status=status))
    records = list(state.cash_records)
    previous_ids = {record.operation.operation_id for record in records}
    records.extend(sorted((record for identifier, record in owned.items() if identifier not in previous_ids),
                          key=lambda record: (record.trading_date, record.phase, record.operation.operation_id)))
    pending = []
    for record in records:
        if record.accepted:
            continue
        operation = record.operation
        key = cash_key(OWNER, operation.liability_id or "")
        resolved = (operation.kind == CashOperationKind.RESERVE and missing == 0) or (
            operation.kind == CashOperationKind.RELEASE and reserve_upper_cents is not None and held <= reserve_upper_cents / 100
        ) or (operation.kind == CashOperationKind.RECOGNIZE_LIABILITY and key in account.cash_book.liabilities) or (
            operation.kind == CashOperationKind.DEBIT and key in account.cash_book.liabilities and account.cash_book.liabilities[key] == 0
        )
        if not resolved:
            pending.append(operation)
            notes.add(record.reason)
    return replace(state, groups=tuple(updated), cash_records=tuple(records), pending_cash_operations=tuple(pending),
                   required_reserve_cents=reserve_upper_cents, shortfall_cents=missing, cash_issues=tuple(sorted(notes)))
