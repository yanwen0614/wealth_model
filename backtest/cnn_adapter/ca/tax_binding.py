"""Pure provenance/operation identity binding for the full-cash tax declaration domain."""

import json
from collections.abc import Sequence
from dataclasses import dataclass, replace
from datetime import date, datetime, time, timedelta
from decimal import Decimal
from zoneinfo import ZoneInfo

from backtest_core.contracts.account_actions import (
    CashPayment,
    CorporateActionOperation,
    CreateCashReceivable,
    RecordPosition,
)

from ..tax_cash_policy import DividendDeclaration
from ..tax_ledger.contracts import DividendEvent, DividendEventV2, mixed_basis, text, validate_mixed_basis
from .corporate_action_snapshot_loader import ActionDescriptor, descriptor_from_row
from .corporate_actions import CorporateActionProvider


@dataclass(frozen=True, slots=True)
class BindingScope:
    account_id: str
    period_id: str
    window_start: date
    window_end: date
    provenance_id: str

    def __post_init__(self) -> None:
        for value in (self.account_id, self.period_id, self.provenance_id):
            text(value, "binding scope identity")
        if type(self.window_start) is not date or type(self.window_end) is not date or self.window_end < self.window_start:
            raise ValueError("binding requires an explicit ordered date window")


@dataclass(frozen=True, slots=True)
class CashSourceFact:
    scope: BindingScope
    event_id: str
    instrument_id: str
    source_table: str
    file_sha256: str
    row_sha256: str
    original_gross: Decimal | None
    gross_source: str | None
    implementation_confirmed: bool | None
    implementation_source: str | None
    known_asof: datetime | None
    availability_source: str | None
    taxable_base_per_record_share: Decimal | None = None
    taxable_base_source: str | None = None
    taxable_base_rule: str | None = None
    taxable_base_unit: str | None = None
    tax_allocation_rule: str | None = None
    tax_allocation_source: str | None = None
    tax_allocation_stage: str | None = None
    test_only: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.scope, BindingScope):
            raise TypeError("source fact requires frozen binding scope")
        if self.original_gross is not None:
            if type(self.original_gross) is not Decimal:
                raise ValueError("original gross must be caller-supplied Decimal, never reconstructed from float")
            if not self.original_gross.is_finite() or self.original_gross < 0:
                raise ValueError("original gross must be finite and nonnegative")
        if self.implementation_confirmed is not None and type(self.implementation_confirmed) is not bool:
            raise ValueError("implementation evidence must be explicit bool or unknown")
        if self.known_asof is not None and (type(self.known_asof) is not datetime or self.known_asof.tzinfo is None
                                           or self.known_asof.utcoffset() is None):
            raise ValueError("known_asof must be aware datetime or unknown")
        for value in (self.gross_source, self.implementation_source, self.availability_source):
            if value is not None:
                text(value, "source evidence reference")
        if self.taxable_base_per_record_share is not None and (
            type(self.taxable_base_per_record_share) is not Decimal or not self.taxable_base_per_record_share.is_finite()
            or self.taxable_base_per_record_share < 0
        ):
            raise ValueError("explicit income basis must be a finite nonnegative original Decimal")
        if type(self.test_only) is not bool:
            raise ValueError("TEST_ONLY assertion requires explicit bool")


@dataclass(frozen=True, slots=True)
class ActionStream:
    scope: BindingScope
    operations: Sequence[CorporateActionOperation]

    def __post_init__(self) -> None:
        if not isinstance(self.scope, BindingScope):
            raise TypeError("operation stream requires frozen binding scope")
        incoming = tuple(self.operations)
        if any(not isinstance(operation, CorporateActionOperation) for operation in incoming):
            raise ValueError("stream requires public core corporate-action operations")
        object.__setattr__(self, "operations", tuple(replace(operation) for operation in incoming))


@dataclass(frozen=True, slots=True)
class BoundCashEvent:
    event_id: str
    instrument_id: str
    source_table: str
    file_sha256: str
    row_sha256: str
    raw_row_json: str
    original_gross: Decimal | None
    declaration: DividendDeclaration | None
    status: str
    issues: tuple[str, ...]
    source_unknown: tuple[str, ...]
    operation_ids: tuple[str, ...]
    availability_kind: str | None

    @property
    def full_event_covered(self) -> bool:
        """Whole-event full-cash identity scope, without tax/completeness certification."""
        return self.status in ("BOUND_FULL_CASH", "ZERO_CASH", "BOUND_MIXED_TEST_ONLY")


@dataclass(frozen=True, slots=True)
class TaxBindingResult:
    scope: BindingScope
    events: tuple[BoundCashEvent, ...]

    @property
    def declarations(self) -> tuple[DividendDeclaration, ...]:
        return tuple(item.declaration for item in self.events if item.declaration is not None)

    @property
    def covered_event_ids(self) -> tuple[str, ...]:
        """Identity coverage of supplied full-cash events; not input completeness or paid tax."""
        return tuple(item.event_id for item in self.events if item.full_event_covered)

    @property
    def unresolved(self) -> tuple[BoundCashEvent, ...]:
        return tuple(item for item in self.events if not item.full_event_covered)

    @property
    def formal_actual(self) -> bool:
        return False


def _hash(value: str) -> None:
    if not isinstance(value, str) or len(value) != 64 or any(char not in "0123456789abcdef" for char in value):
        raise ValueError("source identities require lowercase SHA256")


def _comparison_amount(value) -> Decimal:
    """Mechanical payload comparison only; this value never supplies original provenance."""
    if value is None or isinstance(value, bool):
        raise ValueError("amount payload is missing or invalid")
    result = value if isinstance(value, Decimal) else Decimal(str(value))
    if not result.is_finite() or result < 0:
        raise ValueError("invalid nonnegative amount payload")
    return result


def _descriptor(item: ActionDescriptor) -> tuple[ActionDescriptor, str]:
    _hash(item.file_sha256)
    frozen_json = json.dumps(dict(item.raw_row), sort_keys=True, ensure_ascii=False, allow_nan=False)
    row = json.loads(frozen_json)
    rebuilt = descriptor_from_row(row, table=item.source_table, file_sha256=item.file_sha256)
    if (item.event_id, item.instrument_id, item.record_date, item.progress) != (
        rebuilt.event_id, rebuilt.instrument_id, rebuilt.record_date, rebuilt.progress
    ):
        raise ValueError("descriptor identity/date/progress conflicts with hashed source row")
    if (item.event is None) != (rebuilt.event is None):
        raise ValueError("descriptor event conflicts with hashed source row")
    if item.event is not None and rebuilt.event is not None:
        fields = ("event_id", "instrument_id", "kind", "source_table", "source_row_id", "source_snapshot_hash",
                  "source_version", "record_date", "ex_date", "pay_date", "listing_date",
                  "gross_cash_per_share", "share_ratio", "announced_date")
        if any(getattr(item.event, name) != getattr(rebuilt.event, name) for name in fields):
            raise ValueError("normalized event identity/economics conflicts with source row")
    # Return a detached row; only immutable JSON/scalars leave this module.
    return replace(item, raw_row=row, event=None if item.event is None else replace(item.event),
                   unknown=tuple(sorted(set(item.unknown) | set(rebuilt.unknown)))), frozen_json


def _availability(item: ActionDescriptor, fact: CashSourceFact) -> tuple[str | None, tuple[str, ...]]:
    event = item.event
    if event is None or fact.known_asof is None or fact.availability_source is None:
        return None, ("availability_evidence_missing",)
    if event.known_at_quality == "verified_timestamp":
        expected, kind = event.known_at, "verified_timestamp"
    else:
        known_day = event.known_at if event.known_at_quality == "date_only" else event.announced_date
        if type(known_day) is not date:
            return None, ("availability_evidence_missing",)
        expected = datetime.combine(known_day + timedelta(days=1), time(), ZoneInfo("Asia/Shanghai"))
        kind = "date_only_conservative_gate"
    if fact.known_asof != expected:
        raise ValueError("known_asof conflicts with evidenced timestamp/date-only availability convention")
    return kind, ()


def _mixed_complete(fact: CashSourceFact | None, allowed: bool) -> bool:
    if not allowed or fact is None:
        return False
    try:
        validate_mixed_basis(replace(fact))
    except ValueError:
        return False
    return True


def _full_cash_issues(item: ActionDescriptor, *, mixed: bool = False) -> set[str]:
    issues = set(item.unknown) - {"implementation_not_certified", "known_at_unknown", "cash_tax_unknown", "cash_amount_unknown"}
    if item.source_table != "dividend" or item.event is None:
        issues.add("unsupported_or_missing_cash_event")
    elif item.event.kind != "cash_dividend" and not mixed:
        issues.add("mixed_or_non_cash_event")
    aggregate_zero = (item.raw_row.get("_consumer_namespace") in ("cached_dividend_view_v1", "source_native_dividend_view_v1")
                      and item.raw_row.get("share_action_rule") == "aggregate_total_zero_no_share_action")
    for name in ("每股送转", "每股送股比例", "每股转增比例"):
        value = item.raw_row.get(name)
        if value is None:
            if not aggregate_zero:
                issues.add("share_components_unknown")
        elif _comparison_amount(value) != 0 and not mixed:
            issues.add("mixed_or_non_cash_event")
    if mixed:
        issues.difference_update(("share_tax_unknown", "fractional_rule_unknown"))
    return issues


def _bind_event(
    item: ActionDescriptor, raw_json: str, fact: CashSourceFact | None,
    operations: tuple[CorporateActionOperation, ...], scope: BindingScope,
    *, allow_mixed: bool = False,
    allow_future_cash_stages: bool = False,
) -> BoundCashEvent:
    mixed = _mixed_complete(fact, allow_mixed)
    issues = _full_cash_issues(item, mixed=mixed)
    row_hash = item.raw_row["_row_hash"]
    original, kind, declaration = None, None, None
    if fact is None:
        issues.add("source_fact_missing")
    else:
        if fact.scope != scope or (fact.event_id, fact.instrument_id, fact.source_table, fact.file_sha256, fact.row_sha256) != (
            item.event_id, item.instrument_id, item.source_table, item.file_sha256, row_hash
        ):
            raise ValueError("source fact scope/row/event/code identity mismatch")
        original = fact.original_gross
        if original is None or fact.gross_source is None:
            issues.add("original_decimal_evidence_missing")
        if fact.implementation_confirmed is not True or fact.implementation_source is None:
            issues.add("implementation_evidence_missing_or_not_confirmed")
        kind, availability_issues = _availability(item, fact)
        issues.update(availability_issues)
    event = item.event
    if event is not None:
        if event.gross_cash_per_share is None:
            issues.add("normalized_cash_amount_unknown")
        elif original is not None:
            if original != _comparison_amount(event.gross_cash_per_share) or original != _comparison_amount(item.raw_row.get("每股派息税前")):
                raise ValueError("original decimal differs from source/normalized cash payload")
        stages = (event.record_date, event.ex_date, event.pay_date)
        if mixed:
            stages = (event.record_date, event.ex_date, event.listing_date, *((event.pay_date,) if original else ()))
        if event.record_date == event.ex_date:
            issues.add("same_day_record_ex_unsupported")
        if any(day is None for day in stages):
            issues.add("cash_stage_date_missing")
        elif any(day < scope.window_start or (day > scope.window_end and not (
                allow_future_cash_stages and event.record_date is not None
                and scope.window_start <= event.record_date <= scope.window_end)) for day in stages if day is not None):
            issues.add("event_stages_outside_window")
        if fact is not None and fact.known_asof is not None and fact.known_asof.astimezone(ZoneInfo("Asia/Shanghai")).date() > scope.window_end:
            issues.add("availability_after_window")
        if (fact is not None and fact.known_asof is not None and event.record_date is not None
                and fact.known_asof.astimezone(ZoneInfo("Asia/Shanghai")).date() > event.record_date):
            issues.add("availability_after_record_day")
        # Validate actual identities through the existing public generator, never duplicate its ID formula.
        if not _full_cash_issues(item, mixed=mixed) and all(day is not None for day in stages):
            operational = replace(event, ratio_denominator=1, rounding_rule="reject_noninteger") if mixed else event
            provider = CorporateActionProvider((operational,))
            expected = {operation.operation_id: operation for day in sorted({day for day in stages if day is not None})
                        for operation in provider.account_operations_for_day(day, period_id=scope.period_id, tax_policy="pretax")}
            for operation in operations:
                if operation.operation_id not in expected or operation != expected[operation.operation_id]:
                    raise ValueError("operation identity/payload/period/date/policy mismatch")
            if set(expected) - {operation.operation_id for operation in operations}:
                issues.add("public_cash_operations_missing")
            if not issues and original is not None and fact is not None:
                if original != 0 or mixed:
                    record = next(operation for operation in operations if isinstance(operation, RecordPosition))
                    receivable = next((operation for operation in operations if isinstance(operation, CreateCashReceivable)), None)
                    payment = next((operation for operation in operations if isinstance(operation, CashPayment)), None)
                    source = json.dumps({"file_sha256": item.file_sha256, "row_sha256": row_hash, "account_id": scope.account_id,
                                         "period_id": scope.period_id, "window": [str(scope.window_start), str(scope.window_end)],
                                         "provenance_id": scope.provenance_id, "gross_source": fact.gross_source,
                                         "original_gross": str(original),
                                         "implementation_source": fact.implementation_source,
                                          "availability_source": fact.availability_source, "availability_kind": kind}, sort_keys=True)
                    if mixed:
                        source = json.dumps({"event_source": source, "income": mixed_basis(fact)}, sort_keys=True, default=str)
                    assert event.record_date is not None and fact.known_asof is not None
                    kind_event = DividendEventV2 if mixed else DividendEvent
                    income = mixed_basis(fact) if mixed else {}
                    declaration = DividendDeclaration(
                        kind_event(scope.account_id, item.instrument_id, item.event_id, event.record_date,
                                   original, event.pay_date, source, **income), record.operation_id,
                        fact.known_asof.astimezone(ZoneInfo("Asia/Shanghai")), source,
                        None if receivable is None else receivable.operation_id,
                        None if payment is None else payment.operation_id, event.event_id,
                    )
    status = "UNRESOLVED" if issues else "BOUND_MIXED_TEST_ONLY" if mixed else "ZERO_CASH" if original == 0 else "BOUND_FULL_CASH"
    return BoundCashEvent(item.event_id, item.instrument_id, item.source_table, item.file_sha256, row_hash, raw_json,
                          original, declaration, status, tuple(sorted(issues)), tuple(item.unknown),
                          tuple(sorted(operation.operation_id for operation in operations)), kind)


def bind_tax_declarations(
    descriptors: Sequence[ActionDescriptor], *, scope: BindingScope,
    facts: Sequence[CashSourceFact], stream: ActionStream,
    allow_test_only_mixed: bool = False, mixed_event_ids: tuple[str, ...] = (),
    allow_future_cash_stages: bool = False,
) -> TaxBindingResult:
    """Bind supplied snapshots only; no source IO, account effects or completeness attestation.

    Original Decimal and implementation/availability references are caller-supplied
    source assertions. ZERO_CASH has no fabricated operation IDs or tax exemption.
    """
    if not isinstance(scope, BindingScope) or not isinstance(stream, ActionStream) or stream.scope != scope:
        raise ValueError("operation stream owner/window/period/provenance scope mismatch")
    items: dict[str, tuple[ActionDescriptor, str]] = {}
    rows = set()
    for incoming in tuple(descriptors):
        item, raw_json = _descriptor(incoming)
        row_key = item.source_table, str(item.raw_row["id"])
        if item.event_id in items or row_key in rows:
            raise ValueError("duplicate/conflicting event or source row")
        items[item.event_id] = item, raw_json
        rows.add(row_key)
    supplied: dict[str, CashSourceFact] = {}
    for fact in tuple(facts):
        if fact.event_id in supplied:
            raise ValueError("duplicate/conflicting source fact")
        if fact.event_id not in items:
            raise ValueError("source fact references an event outside the supplied snapshot")
        supplied[fact.event_id] = fact
    operation_ids = set()
    by_event: dict[str, list[CorporateActionOperation]] = {}
    for operation in stream.operations:
        if operation.operation_id in operation_ids:
            raise ValueError("duplicate/conflicting public operation identity")
        operation_ids.add(operation.operation_id)
        if operation.event_id not in items:
            raise ValueError("operation references an event outside the supplied snapshot")
        terminal = (allow_future_cash_stages and items[operation.event_id][0].record_date is not None
                    and scope.window_start <= items[operation.event_id][0].record_date <= scope.window_end)
        if operation.effective_date < scope.window_start or (operation.effective_date > scope.window_end and not terminal):
            raise ValueError("operation outside binding window")
        item = items[operation.event_id][0]
        if getattr(operation, "instrument_id", item.instrument_id) != item.instrument_id:
            raise ValueError("operation code conflicts with source event")
        by_event.setdefault(operation.event_id, []).append(operation)
    if type(allow_test_only_mixed) is not bool:
        raise ValueError("explicit TEST_ONLY mixed opt-in must be bool")
    if type(allow_future_cash_stages) is not bool:
        raise ValueError("terminal cash stage binding requires explicit bool")
    outcomes = tuple(_bind_event(item, raw_json, supplied.get(event_id), tuple(by_event.get(event_id, ())), scope,
                                allow_mixed=allow_test_only_mixed and event_id in mixed_event_ids,
                                allow_future_cash_stages=allow_future_cash_stages)
                     for event_id, (item, raw_json) in sorted(items.items()))
    return TaxBindingResult(scope, outcomes)
