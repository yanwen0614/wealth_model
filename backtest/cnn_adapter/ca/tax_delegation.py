"""Frozen CA identity plan and bounded per-event cash-tax delegation."""
import hashlib
import json
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from datetime import date, datetime, time
from decimal import Decimal
from fractions import Fraction
from types import MappingProxyType
from zoneinfo import ZoneInfo

from backtest_core.contracts.account import AccountState
from backtest_core.contracts.account_actions import (
    CashPayment,
    CorporateActionOperation,
    CreateCashReceivable,
    CreateShareEntitlement,
    ListShareEntitlement,
    RecordPosition,
)
from backtest_core.contracts.execution_feedback import ExecutionUpdate

from ..tax_cash_policy import GuardRecordMapping, StatutoryTaxCashPolicy
from ..tax_execution import receipt_amount_matches_entitlement
from ..tax_ledger.contracts import CAQuantityBinding, CAQuantityBindingV2, DividendEventV2, mixed_basis, text
from .corporate_action_context import CorporateActionContext
from .corporate_action_snapshot_loader import CorporateActionSnapshot, descriptor_from_row
from .corporate_actions import CorporateActionEvent, CorporateActionProvider
from .tax_binding import BindingScope, CashSourceFact, TaxBindingResult, bind_tax_declarations


def execution_calendar_sha256(days: Sequence[date]) -> str:
    return hashlib.sha256(json.dumps([day.isoformat() for day in days], separators=(",", ":")).encode()).hexdigest()


@dataclass(frozen=True, slots=True)
class SourceCoverage:
    scope: BindingScope
    source_id: str
    ca_events_complete: bool | None
    quantity_facts_complete: bool | None

    def __post_init__(self) -> None:
        if type(self.scope) is not BindingScope:
            raise TypeError("coverage requires exact frozen binding scope")
        text(self.source_id, "source coverage assertion")
        if any(value is not None and type(value) is not bool for value in (self.ca_events_complete, self.quantity_facts_complete)):
            raise ValueError("coverage declarations are explicit bool/unknown caller claims")


@dataclass(frozen=True, slots=True)
class FreshAccountReset:
    account_id: str
    period_id: str
    opening_as_of: date
    reset_anchor: date
    initial_cash: Decimal
    declaration_ref: str

    def __post_init__(self):
        for name in ("account_id", "period_id", "declaration_ref"):
            text(getattr(self, name), name)
        if (type(self.opening_as_of) is not date or type(self.reset_anchor) is not date
                or self.opening_as_of > self.reset_anchor):
            raise ValueError("fresh reset requires explicit ordered opening/reset dates")
        if type(self.initial_cash) is not Decimal or not self.initial_cash.is_finite() or self.initial_cash <= 0:
            raise ValueError("fresh reset cash must be an explicit finite positive Decimal")

    def validate_scope(self, scope):
        self.__post_init__()
        if (self.account_id, self.period_id, self.reset_anchor) != (scope.account_id, scope.period_id, scope.window_start):
            raise ValueError("fresh reset account/period/anchor conflicts with source scope")


@dataclass(frozen=True, slots=True)
class TaxDelegationPlan:
    scope: BindingScope
    binding: TaxBindingResult
    operations: tuple[CorporateActionOperation, ...]
    guard_records: tuple[GuardRecordMapping, ...]
    facts: tuple[CashSourceFact, ...]
    rows: tuple[tuple[str, str, str, tuple[str, ...]], ...]
    events: tuple[CorporateActionEvent | None, ...]
    files: tuple[tuple[str, str], ...]
    manifest_sha256: str
    metadata_json: str
    quantity_bindings: tuple[CAQuantityBinding, ...] = ()
    opening_reset: FreshAccountReset | None = None
    prior_record_event_ids: tuple[str, ...] = ()

    @property
    def snapshot(self) -> CorporateActionSnapshot:
        descriptors = []
        for (table, file_hash, row_json, unknown), event in zip(self.rows, self.events, strict=True):
            item = descriptor_from_row(json.loads(row_json), table=table, file_sha256=file_hash)
            descriptors.append(replace(item, event=None if event is None else replace(event), unknown=unknown))
        return CorporateActionSnapshot(tuple(descriptors), MappingProxyType(dict(self.files)), self.manifest_sha256,
                                       MappingProxyType(json.loads(self.metadata_json)))


def build_tax_delegation_plan(
    snapshot: CorporateActionSnapshot, *, scope: BindingScope, source_facts: Sequence[CashSourceFact],
    quantity_bindings: Sequence[CAQuantityBinding] = (),
    allow_test_only_mixed: bool = False,
    opening_reset: FreshAccountReset | None = None,
) -> TaxDelegationPlan:
    if type(snapshot) is not CorporateActionSnapshot or type(scope) is not BindingScope:
        raise TypeError("exact public snapshot and binding scope required")
    source_facts = tuple(source_facts)
    if opening_reset is not None:
        if type(opening_reset) is not FreshAccountReset:
            raise ValueError("exact frozen FreshAccountReset required")
        opening_reset.validate_scope(scope)
    prior_ids = tuple(item.event_id for item in snapshot.descriptors if opening_reset is not None
                      and item.record_date is not None and item.record_date < opening_reset.reset_anchor)
    quantities = tuple(quantity_bindings)
    if type(allow_test_only_mixed) is not bool:
        raise ValueError("explicit TEST_ONLY mixed opt-in must be bool")
    if any(type(q) is CAQuantityBindingV2 for q in quantities) and not allow_test_only_mixed:
        raise ValueError("TEST_ONLY income allocation requires explicit opt-in; no real rule is certified")
    mixed_ids = tuple(q.event_id for q in quantities if type(q) is CAQuantityBindingV2)
    candidates = []
    for item in snapshot.descriptors:
        if item.event_id in prior_ids:
            continue
        event = item.event
        mixed = item.event_id in mixed_ids
        if event is None or (event.kind != "cash_dividend" and not mixed) or event.record_date is None or (event.pay_date is None and event.gross_cash_per_share):
            continue
        operational = replace(event, ratio_denominator=1, rounding_rule="reject_noninteger") if mixed else event
        provider = CorporateActionProvider((operational,))
        stages = (event.record_date, event.ex_date, event.pay_date, *((event.listing_date,) if mixed else ()))
        for day in sorted({day for day in stages if day is not None}):
            terminal = opening_reset is not None and scope.window_start <= event.record_date <= scope.window_end
            if scope.window_start <= day <= scope.window_end or (terminal and day > scope.window_end):
                candidates.extend(provider.account_operations_for_day(day, period_id=scope.period_id, tax_policy="pretax"))
    from .tax_binding import ActionStream
    binding = bind_tax_declarations(snapshot.descriptors, scope=scope, facts=source_facts,
                                    stream=ActionStream(scope, tuple(candidates)),
                                    allow_test_only_mixed=allow_test_only_mixed, mixed_event_ids=mixed_ids,
                                    allow_future_cash_stages=opening_reset is not None)
    binding = replace(binding, events=tuple(event for event in binding.events if event.event_id not in prior_ids))
    prototype = CorporateActionContext(snapshot, period_id=scope.period_id, reset_anchor=scope.window_start, empty_reset=True)
    operations = [op for op in candidates if op.event_id in binding.covered_event_ids]
    if len({q.event_id for q in quantities}) != len(quantities):
        raise ValueError("duplicate quantity event binding")
    for q in quantities:
        if type(q) not in (CAQuantityBinding, CAQuantityBindingV2):
            raise ValueError("explicit immutable quantity source binding required")
        q.__post_init__()
        if q.event_id in prior_ids:
            raise ValueError("prior-record event cannot carry an active quantity binding in the reset account")
        item = next((item for item in snapshot.descriptors if item.event_id == q.event_id), None)
        e = None if item is None else item.event
        mixed = type(q) is CAQuantityBindingV2
        if (item is None or e is None or e.kind != "capitalization" or (e.gross_cash_per_share != 0 and not mixed) or not e.share_ratio
                or (q.account_id, q.code, q.file_sha256, q.row_sha256) != (scope.account_id, item.instrument_id, item.file_sha256, item.raw_row.get("_row_hash"))
                or (q.record_date, q.effect_date, q.listing_date) != (e.record_date, e.ex_date, e.listing_date)
                or not scope.window_start <= q.record_date < q.effect_date <= q.listing_date <= scope.window_end):
            raise ValueError("quantity source/event/window binding mismatch")
        if mixed:
            declaration = next((d for d in binding.declarations if d.event.event_id == q.event_id), None)
            if (declaration is None or type(declaration.event) is not DividendEventV2
                    or mixed_basis(declaration.event) != mixed_basis(q) or declaration.known_asof != q.known_asof
                    or Fraction(q.bonus_ratio) != Fraction(str(item.raw_row.get("每股送股比例")))
                    or Fraction(q.capitalization_ratio) != Fraction(str(item.raw_row.get("每股转增比例")))
                    or Fraction(q.bonus_ratio) + Fraction(q.capitalization_ratio) != Fraction(str(item.raw_row.get("每股送转")))):
                raise ValueError("whole mixed event income/component/knowledge evidence incomplete or mismatched")
        record = prototype.guard_record_operation(item)
        created = prototype._ex_actions(item, q.effect_date)
        listed = ListShareEntitlement(f"{scope.period_id}:{q.event_id}:share-list:{q.listing_date}", q.event_id, q.listing_date)
        shares = [op for op in created if type(op) is CreateShareEntitlement]
        if record is None or len(shares) != 1 or (not mixed and len(created) != 1) or (record.operation_id, shares[0].operation_id, listed.operation_id) != (q.record_id, q.create_id, q.list_id):
            raise ValueError("quantity operation identities differ from the unique CA context")
        for operation in (record, *created, listed):
            previous = next((op for op in operations if op.operation_id == operation.operation_id), None)
            if previous is None:
                operations.append(operation)
            elif previous != operation:
                raise ValueError("mixed event stage identity/payload conflict")
    guards = []
    for item in snapshot.descriptors:
        if item.event_id in prior_ids:
            continue
        if item.event_id in binding.covered_event_ids or item.event_id in {q.event_id for q in quantities}:
            continue
        record = prototype.guard_record_operation(item)
        if record is not None and record.effective_date < scope.window_start:
            record = None
        source = json.dumps({"file": item.file_sha256, "row": item.raw_row.get("_row_hash"), "period": scope.period_id}, sort_keys=True)
        guards.append(GuardRecordMapping(scope.account_id, item.event_id, item.instrument_id, source, record))
        if record is not None and scope.window_start <= record.effective_date <= scope.window_end:
            operations.append(record)
    rows = tuple((item.source_table, item.file_sha256, json.dumps(dict(item.raw_row), sort_keys=True, ensure_ascii=False), tuple(item.unknown))
                 for item in snapshot.descriptors)
    return TaxDelegationPlan(scope, binding, tuple(operations), tuple(guards), tuple(source_facts), rows,
                             tuple(None if item.event is None else replace(item.event) for item in snapshot.descriptors),
                             tuple(sorted(snapshot.file_sha256.items())), snapshot.manifest_sha256,
                             json.dumps(dict(snapshot.metadata), sort_keys=True), quantities, opening_reset, prior_ids)


@dataclass(frozen=True, slots=True)
class DelegationDecision:
    status: str
    reasons: tuple[str, ...] = ()


class CashTaxDelegation:
    """Binds one immutable plan to one attached policy and one execution context."""

    def __init__(self, plan: TaxDelegationPlan, *, observer_cutoff: Callable[[ExecutionUpdate], datetime], clock_source: str):
        if type(plan) is not TaxDelegationPlan:
            raise TypeError("exact frozen delegation plan required")
        text(clock_source, "observer phase clock source assertion")
        self.plan, self.observer_cutoff, self.clock_source = plan, observer_cutoff, clock_source
        self._policy: StatutoryTaxCashPolicy | None = None
        self._context: CorporateActionContext | None = None
        self._last_update: ExecutionUpdate | None = None
        self._cutoff: datetime | None = None
        self._prior_prefixes = tuple(f"{plan.scope.period_id}:{event_id}:" for event_id in plan.prior_record_event_ids)

    def _check_prior_rights(self, account):
        if not self.plan.prior_record_event_ids:
            return
        if self.plan.opening_reset is None:
            raise ValueError("prior-record exclusion lacks its frozen reset declaration")
        ids = set(self.plan.prior_record_event_ids)
        if (any(identifier.startswith(self._prior_prefixes) for identifier in account.record_positions)
                or any(identifier.startswith(self._prior_prefixes) for identifier in account.record_costs)
                or any(identifier.startswith(self._prior_prefixes) for identifier in account.processed_action_operations)
                or any(entry.event_id in ids for entry in account.cash_receivables.values())
                or any(entry.event_id in ids for entry in account.unlisted_entitlements.values())):
            raise ValueError("actual prior-record rights/history contradict fresh account reset")

    def observe_update(self, update: ExecutionUpdate) -> None:
        self._check_prior_rights(update.pre_state)
        self._check_prior_rights(update.post_state)
        cutoff = self.observer_cutoff(update)
        if type(cutoff) is not datetime or cutoff.tzinfo is None or cutoff.utcoffset() is None or cutoff.date() != update.trading_date:
            raise ValueError("explicit actual observer cutoff required")
        if update.trade is not None and cutoff != update.trade.execution_time:
            raise ValueError("observer fill cutoff differs from actual public execution time")
        self._last_update, self._cutoff = update, cutoff

    def attach_policy(self, policy: StatutoryTaxCashPolicy) -> None:
        if self._policy is not None or type(policy) is not StatutoryTaxCashPolicy:
            raise ValueError("policy attachment is exact and single-use")
        if policy.account_id != self.plan.scope.account_id or policy.declarations != self.plan.binding.declarations:
            raise ValueError("attached policy declarations/account do not match binder")
        if policy.guard_records != self.plan.guard_records or policy.quantity_bindings != self.plan.quantity_bindings:
            raise ValueError("attached policy guard record/source mapping mismatch")
        self._policy = policy

    def validate_context(self, context: CorporateActionContext) -> None:
        scope = self.plan.scope
        if self._policy is None:
            raise ValueError("attach the actual tax policy before its CA context")
        if (self._policy.declarations != self.plan.binding.declarations or self._policy.guard_records != self.plan.guard_records
                or self._policy.quantity_bindings != self.plan.quantity_bindings):
            raise ValueError("attached actual policy identity/source plan changed")
        if self._context is not None and self._context is not context:
            raise ValueError("CA execution context already registered")
        if (context.period_id, context.reset_anchor, context.window_end) != (scope.period_id, scope.window_start, scope.window_end):
            raise ValueError("context window/period/reset does not match frozen plan")
        if not context.empty_reset or not context.strict_tax or context.tax_policy != "pretax" or context.delegate is not None:
            raise ValueError("delegation requires strict full-cash reset context without subdelegate")
        if context.snapshot != self.plan.snapshot:
            raise ValueError("context snapshot/row/source identity mismatch")
        self._context = context

    def record_operation(self, item) -> RecordPosition | None:
        if item.event_id in self.plan.prior_record_event_ids:
            return None
        return next((operation for operation in self.plan.operations
                     if isinstance(operation, RecordPosition) and operation.event_id == item.event_id),
                    next((guard.record for guard in self.plan.guard_records if guard.event_id == item.event_id), None))

    def decision(self, item, account: AccountState, update: ExecutionUpdate) -> DelegationDecision:
        if item.event_id in self.plan.prior_record_event_ids:
            self._check_prior_rights(account)
            return DelegationDecision("OUTSIDE_FRESH_ACCOUNT_RIGHTS")
        q = next((q for q in self.plan.quantity_bindings if q.event_id == item.event_id), None)
        if q is not None:
            if (self._policy is None or self._policy.quantity_bindings != self.plan.quantity_bindings
                    or self._last_update is not update or self._cutoff is None or q.known_asof > self._cutoff
                    or (item.instrument_id, item.file_sha256, item.raw_row.get("_row_hash")) != (q.code, q.file_sha256, q.row_sha256)):
                return DelegationDecision("UNRESOLVED", ("quantity_attachment_source_or_clock_mismatch",))
            return DelegationDecision("DELEGATED_FULL_CASH")
        if self._policy is None or self._policy.declarations != self.plan.binding.declarations or self._policy.guard_records != self.plan.guard_records:
            return DelegationDecision("UNRESOLVED", ("policy_attachment_missing_or_changed",))
        bound = next((event for event in self.plan.binding.events if event.event_id == item.event_id), None)
        if bound is None or (item.instrument_id, item.file_sha256, item.raw_row.get("_row_hash")) != (
            bound.instrument_id, bound.file_sha256, bound.row_sha256
        ):
            return DelegationDecision("UNRESOLVED", ("binding_source_identity_mismatch",))
        if self._last_update is not update or self._cutoff is None:
            return DelegationDecision("UNRESOLVED", ("actual_observer_cutoff_not_observed",))
        cutoff = self._cutoff
        fact = next((fact for fact in self.plan.facts if fact.event_id == item.event_id), None)
        if fact is None or fact.known_asof is None or fact.known_asof > cutoff:
            return DelegationDecision("UNRESOLVED", ("knowledge_not_available",))
        if bound.status == "ZERO_CASH":
            return DelegationDecision("ZERO_CASH")
        operation = self.record_operation(item)
        if not bound.full_event_covered or operation is None or account.record_positions.get(operation.operation_id) is None or operation.operation_id not in account.processed_action_operations:
            return DelegationDecision("UNRESOLVED", bound.issues or ("actual_record_missing",))
        return DelegationDecision("DELEGATED_FULL_CASH")

    def unresolved_position_exposure(self, item, update: ExecutionUpdate) -> bool:
        if item.event_id in self.plan.prior_record_event_ids:
            self._check_prior_rights(update.post_state)
            return False
        if any(q.event_id == item.event_id for q in self.plan.quantity_bindings):
            return False
        bound = next(event for event in self.plan.binding.events if event.event_id == item.event_id)
        if bound.full_event_covered:
            return False
        guard = next(guard for guard in self.plan.guard_records if guard.event_id == item.event_id)
        record_due = (self._last_update is not update or self._cutoff is None
                      or self._cutoff.astimezone(ZoneInfo("Asia/Shanghai")).time() >= time(15))
        return guard.exposure_status(update.post_state, update.trading_date, record_due=record_due) == "UNKNOWN"

    def _payment_has_receivable(self, context, item, payment: CashPayment, preceding, quantity: float) -> bool:
        declaration = next((entry for entry in self.plan.binding.declarations
                            if entry.cash_event_id == payment.event_id and entry.payment_operation_id == payment.operation_id), None)
        account, event = context.post_state, item.event
        if declaration is None or account is None or event is None or declaration.event.gross_per_share is None:
            return False
        record = self.record_operation(item)
        if (record is None or record.operation_id != declaration.record_operation_id
                or record.operation_id not in account.processed_action_operations
                or account.record_positions.get(record.operation_id) != quantity or not float(quantity).is_integer()):
            return False
        if payment.effective_date != event.pay_date or declaration.event.code != item.instrument_id:
            return False
        if payment.operation_id in account.processed_action_operations:
            return True
        identifier = declaration.receivable_operation_id
        if identifier is None:
            return False
        actual = account.cash_receivables.get(identifier)
        if actual is not None and identifier in account.processed_action_operations:
            if (actual.event_id == payment.event_id and actual.instrument_id == declaration.event.code
                    and actual.pay_date == payment.effective_date and actual.withheld_amount == 0
                    and actual.amount == actual.gross_amount
                    and receipt_amount_matches_entitlement(Decimal(str(actual.amount)), Decimal(declaration.event.gross_per_share), int(quantity))):
                return True
        # A planned stage is not a receipt: core still executes and validates both operations.
        return any(type(stage) is CreateCashReceivable
                   and stage.operation_id == identifier and stage.event_id == payment.event_id
                   and stage.instrument_id == declaration.event.code
                   and stage.record_operation_id == declaration.record_operation_id
                   and stage.effective_date == event.ex_date == payment.effective_date == stage.pay_date
                   and stage.withheld_cash_per_share == 0
                   and Decimal(str(stage.cash_per_share)) == declaration.event.gross_per_share
                   for stage in preceding)

    def operations_for_day(self, context: CorporateActionContext, day: date) -> tuple[CorporateActionOperation, ...]:
        self.validate_context(context)
        if self._policy is None or day > self.plan.scope.window_end:
            raise ValueError("policy attachment or operation window missing")
        operations = []
        if context.post_state is not None:
            self._check_prior_rights(context.post_state)
        guard_ids = {guard.record.operation_id for guard in self.plan.guard_records if guard.record is not None}
        for guard in self.plan.guard_records:
            if guard.record is not None and guard.record.effective_date >= day:
                continue
            if context.post_state is None or guard.exposure_status(context.post_state, day, record_due=False) == "UNKNOWN":
                raise ValueError(f"{guard.event_id}: unknown corporate-action entitlement")
        for operation in self.plan.operations:
            if operation.effective_date != day:
                continue
            if isinstance(operation, RecordPosition):
                operations.append(operation)
                continue
            item = next(item for item in context.snapshot.descriptors if item.event_id == operation.event_id)
            record = self.record_operation(item)
            if record is None or record.operation_id in guard_ids:
                raise ValueError("unsupported event has no executable cash stage")
            quantity = context._quantity(item)
            if quantity is None:
                context._issue(item, "missing_actual_record_for_delegation")
            assert quantity is not None
            if type(quantity) not in (int, float) or not math.isfinite(quantity) or quantity < 0:
                context._issue(item, "invalid_actual_record_for_delegation")
            if quantity == 0:
                proof = GuardRecordMapping(self.plan.scope.account_id, item.event_id, item.instrument_id,
                                           "frozen_delegation_zero_check", record)
                if context.post_state is None or not proof.zero_proven(context.post_state):
                    context._issue(item, "zero_record_conflicts_with_existing_rights")
                continue
            context._validate_positive(item, quantity)
            if isinstance(operation, (CreateShareEntitlement, ListShareEntitlement)):
                if not any(q.event_id == item.event_id for q in self.plan.quantity_bindings):
                    raise ValueError("quantity operation lacks explicit frozen binding")
            if isinstance(operation, CashPayment) and not self._payment_has_receivable(context, item, operation, operations, quantity):
                context._issue(item, "missing_cash_ex")
            operations.append(operation)
        return tuple(operations)
