"""Single-owner, in-memory EOD quantity ledger. No runner or account cash integration."""

from dataclasses import replace
from datetime import date
from fractions import Fraction

from .calendar import POLICY_RECORD_START, classify_holding, classify_holding_for
from .contracts import (
    CalendarBinding,
    CAQuantityBindingV2,
    CAQuantityFact,
    CoverageResult,
    DayClose,
    Disposal,
    DividendAllocation,
    DividendAllocationV2,
    DividendEvent,
    DividendEventV2,
    DividendReceipt,
    FillFact,
    LedgerSnapshot,
    LedgerSnapshotV2,
    OpeningPosition,
    TaxLot,
    TaxObligation,
    TaxObligationV2,
    canonical,
    exact_decimal,
    exact_tax,
    key,
    mixed_basis,
    rational,
    rational_fields,
    stable_id,
)


class HoldingTaxLedger:
    def __init__(self, as_of_date: date, *, calendar_binding: CalendarBinding | None = None):
        if calendar_binding is not None and type(calendar_binding) is not CalendarBinding:
            raise ValueError("explicit CalendarBinding required")
        self._state = LedgerSnapshot(as_of_date) if calendar_binding is None else LedgerSnapshotV2(
            as_of_date, calendar_binding=calendar_binding, calendar_digest=calendar_binding.digest)

    def snapshot(self) -> LedgerSnapshot:
        return self._state

    def _fork(self) -> "HoldingTaxLedger":
        binding = self._state.calendar_binding if type(self._state) is LedgerSnapshotV2 else None
        fork = HoldingTaxLedger(self._state.as_of_date, calendar_binding=binding)
        fork._state = self._state
        return fork

    def restore(self, payload: object) -> None:
        from .serialization import validated_snapshot
        if type(self._state) is LedgerSnapshotV2:
            raise ValueError("candidate ledger requires restore_v2 with expected_calendar_binding")
        candidate = validated_snapshot(payload)
        self._state = candidate

    def restore_v2(self, payload: object, *, expected_calendar_binding: CalendarBinding) -> None:
        from .serialization import validated_snapshot_v2
        if type(self._state) is not LedgerSnapshotV2 or self._state.calendar_binding != expected_calendar_binding:
            raise ValueError("restore cannot change ledger calendar binding")
        self._state = validated_snapshot_v2(payload, expected_calendar_binding=expected_calendar_binding)

    def seed_opening(self, opening: OpeningPosition) -> None:
        if type(opening) is not OpeningPosition:
            raise ValueError("expected OpeningPosition")
        s = self._state
        prior = next((item for item in s.openings if key(item) == key(opening)), None)
        if prior is not None:
            if canonical(prior) != canonical(opening):
                raise ValueError("conflicting opening position")
            return
        if s.fills or s.dividends or s.receipts or s.closes or s.ca_facts:
            raise ValueError("opening scope is frozen after the first fact")
        if any(lot.lot_id in {old.lot_id for old in s.lots} for lot in opening.lots):
            raise ValueError("opening lot IDs must be globally unique")
        if any(lot.acquired_settlement_date is not None and lot.acquired_settlement_date > s.as_of_date
               for lot in opening.lots):
            raise ValueError("opening acquisition follows initial date")
        self._state = replace(s, openings=tuple(sorted((*s.openings, opening), key=key)),
                              lots=tuple(sorted((*s.lots, *opening.lots), key=lambda item: item.lot_id)))

    def _duplicate(self, collection: str, record: object, id_field: str) -> bool:
        for old in getattr(self._state, collection):
            if key(old) == key(record) and getattr(old, id_field) == getattr(record, id_field):
                if canonical(old) != canonical(record):
                    raise ValueError("fact ID payload conflict")
                return True
        return False

    def _scope(self, record: object) -> None:
        if key(record) not in {key(item) for item in self._state.openings}:
            raise ValueError("explicit opening position required, including empty positions")

    def _check_date(self, value: date) -> None:
        s = self._state
        boundary = s.closes[-1].settlement_date if s.closes else s.as_of_date
        if value <= boundary:
            raise ValueError("late new fact or reverse date")
        pending = {item.settlement_date for item in s.fills if item.settlement_date > boundary}
        pending.update(item.actual_date for item in s.receipts if item.actual_date > boundary)
        pending.update(item.settlement_date for item in s.ca_facts if item.settlement_date > boundary)
        if pending and pending != {value}:
            raise ValueError("close the open settlement day before another day")

    def _append(self, name: str, record: object) -> None:
        values = (*getattr(self._state, name), record)
        self._state = replace(self._state, **{name: tuple(sorted(values, key=canonical))})

    def add_fill(self, fact: FillFact) -> None:
        if type(fact) is not FillFact:
            raise ValueError("expected FillFact")
        if self._duplicate("fills", fact, "fact_id"):
            return
        self._scope(fact)
        self._check_date(fact.settlement_date)
        self._append("fills", fact)

    def add_ca_fact(self, fact: CAQuantityFact) -> None:
        if type(fact) is not CAQuantityFact:
            raise ValueError("expected explicit CAQuantityFact")
        fact.__post_init__()
        if self._duplicate("ca_facts", fact, "fact_id"):
            return
        self._scope(fact)
        s, b = self._state, fact.binding
        prior = [item for item in s.ca_facts if item.binding.event_id == b.event_id and key(item) == key(fact)]
        if any(item.binding != b for item in prior):
            raise ValueError("quantity event binding changed")
        if fact.stage == "record":
            parents = tuple(item for item in s.lots if key(item) == key(fact) and item.remaining_shares)
            if not s.closes or s.closes[-1].settlement_date != fact.settlement_date or parents != fact.parent_lots:
                raise ValueError("record requires the closed day's exact parent lots")
            if sum(item.remaining_shares for item in parents) != fact.shares or (
                type(b) is not CAQuantityBindingV2 and fact.shares and len(parents) != 1
            ):
                raise ValueError("record quantity or single-parent attribution unsupported")
            if type(b) is CAQuantityBindingV2:
                _component_shares(b, parents)
                event = next((e for e in s.dividends if key(e) == key(fact) and e.event_id == b.event_id), None)
                if type(event) is not DividendEventV2 or mixed_basis(event) != mixed_basis(b):
                    raise ValueError("quantity record lacks the complete matching income declaration")
            if not any(key(item) == key(fact) and item.settlement_date == fact.settlement_date
                       and item.tax_detail_complete for item in s.coverage):
                raise ValueError("record tax/quantity coverage unknown")
            if any(item.acquired_settlement_date is None or item.source_id is None for item in parents):
                raise ValueError("parent age/source unknown")
        else:
            self._check_date(fact.settlement_date)
            record = next((item for item in prior if item.stage == "record"), None)
            if record is None or record.parent_lots != fact.parent_lots or not record.shares or not fact.shares:
                raise ValueError("quantity requires positive authoritative record and parent attribution")
            amounts = _component_shares(b, record.parent_lots) if type(b) is CAQuantityBindingV2 else (fact.shares,)
            if sum(amounts) != fact.shares:
                raise ValueError("component quantities differ from authoritative core total")
            candidate = s
            if type(b) is CAQuantityBindingV2 and fact.stage == "create":
                candidate = _split_income(s, b, record.parent_lots, amounts)
            if fact.stage == "list":
                created = next((item for item in prior if item.stage == "create"), None)
                if created is None or created.shares != fact.shares:
                    raise ValueError("listed quantity differs from captured core entitlement")
                children = []
                for parent, shares in zip(record.parent_lots, amounts, strict=True):
                    identifier = stable_id("ca_lot", b.digest, parent.lot_id)
                    if any(item.lot_id == identifier for item in s.lots):
                        raise ValueError("CA child lot identity conflict")
                    children.append(TaxLot(*key(fact), identifier, parent.acquired_settlement_date, shares, shares, b.digest))
                candidate = replace(s, lots=tuple(sorted((*s.lots, *children), key=lambda item: item.lot_id)))
            _assert_income(candidate)
            self._state = candidate
        self._append("ca_facts", fact)

    def add_dividend(self, event: DividendEvent) -> None:
        if type(event) not in (DividendEvent, DividendEventV2):
            raise ValueError("expected DividendEvent")
        if self._duplicate("dividends", event, "event_id"):
            return
        self._scope(event)
        s = self._state
        boundary = s.closes[-1].settlement_date if s.closes else s.as_of_date
        if event.record_date <= boundary:
            raise ValueError("new historical dividend cannot be added after record-day close")
        self._append("dividends", event)

    def record_payment(self, fact: DividendReceipt) -> None:
        if type(fact) is not DividendReceipt:
            raise ValueError("expected actual DividendReceipt")
        if self._duplicate("receipts", fact, "fact_id"):
            return
        self._scope(fact)
        self._check_date(fact.actual_date)
        event = next((item for item in self._state.dividends
                      if key(item) == key(fact) and item.event_id == fact.event_id), None)
        if event is None or fact.actual_date < event.record_date:
            raise ValueError("receipt requires known event and actual date on/after record date")
        if any(key(item) == key(fact) and item.event_id == fact.event_id for item in self._state.receipts):
            raise ValueError("multiple actual receipt facts for one event are unsupported")
        self._append("receipts", fact)

    def close_day(self, closing: DayClose) -> tuple[CoverageResult, ...]:
        if type(closing) is not DayClose:
            raise ValueError("expected DayClose")
        s = self._state
        for old in s.closes:
            if old.close_id == closing.close_id or old.settlement_date == closing.settlement_date:
                if canonical(old) != canonical(closing):
                    raise ValueError("closed day ID/date payload conflict")
                return tuple(item for item in s.coverage if item.settlement_date == closing.settlement_date)
        self._check_date(closing.settlement_date)
        boundary = s.closes[-1].settlement_date if s.closes else s.as_of_date
        skipped = sorted({event.record_date for event in s.dividends
                          if boundary < event.record_date < closing.settlement_date})
        if skipped:
            raise ValueError(f"close known dividend record day first: {skipped[0].isoformat()}")
        if not s.openings or {key(item) for item in closing.coverage} != {key(item) for item in s.openings}:
            raise ValueError("close requires explicit coverage for exactly the opening scope")
        candidate = _close(s, closing)
        self._state = candidate
        return tuple(item for item in candidate.coverage if item.settlement_date == closing.settlement_date)


def _component_shares(binding: CAQuantityBindingV2, parents: tuple[TaxLot, ...]) -> tuple[int, ...]:
    amounts = []
    for parent in parents:
        if parent.remaining_shares % 100:
            raise ValueError("record parent is not a 100-share multiple")
        pieces = [Fraction(ratio) * parent.remaining_shares for ratio in (binding.bonus_ratio, binding.capitalization_ratio)]
        if any(piece.denominator != 1 for piece in pieces):
            raise ValueError("fractional component per record parent unsupported")
        amounts.append(sum(piece.numerator for piece in pieces))
    return tuple(amounts)


def _split_income(s, binding, parents, amounts):
    allocations = {a.allocation_id: a for a in s.allocations}
    for parent, shares in zip(parents, amounts, strict=True):
        identifier = stable_id("allocation", binding.event_id, parent.lot_id)
        original = allocations.get(identifier)
        if type(original) is not DividendAllocationV2 or mixed_basis(original) != mixed_basis(binding):
            raise ValueError("income split requires matching record-parent allocation")
        child_id = stable_id("ca_lot", binding.digest, parent.lot_id)
        allocation_id = stable_id("allocation", binding.event_id, child_id)
        if allocation_id in allocations:
            raise ValueError("income already split for this parent/stage")
        outstanding = rational(original)
        child_income = outstanding * Fraction(shares, original.remaining_shares + shares)
        allocations[identifier] = replace(original, **rational_fields(outstanding - child_income))
        allocations[allocation_id] = DividendAllocationV2(
            *key(original), allocation_id, original.event_id, child_id, original.record_date,
            0, 0, shares, original.gross_per_share, original.pay_date, original.source_id,
            **mixed_basis(original), record_parent_id=parent.lot_id, record_parent_shares=parent.remaining_shares,
            admitted_shares=shares, **rational_fields(child_income), **rational_fields(Fraction(0), "released_income"))
    return replace(s, allocations=tuple(sorted(allocations.values(), key=lambda a: a.allocation_id)))


def _assert_income(s) -> None:
    groups = {}
    for allocation in s.allocations:
        if type(allocation) is DividendAllocationV2:
            groups.setdefault((*key(allocation), allocation.event_id, allocation.record_parent_id), []).append(allocation)
    for group, allocations in groups.items():
        parent = next((a for a in allocations if a.lot_id == group[-1]), None)
        if parent is None or any(mixed_basis(a) != mixed_basis(parent) or a.record_parent_shares != parent.record_parent_shares for a in allocations):
            raise ValueError("income attribution identity/source mismatch")
        total = Fraction(parent.taxable_base_per_record_share) * parent.record_parent_shares
        released = sum((rational(a, "released_income") for a in allocations), Fraction(0))
        outstanding = sum((rational(a) for a in allocations), Fraction(0))
        ids = {a.allocation_id for a in allocations}
        obligations = sum((rational(o) for o in s.obligations if type(o) is TaxObligationV2 and o.allocation_id in ids), Fraction(0))
        if total != released + outstanding or released != obligations:
            raise ValueError("record-parent income does not conserve released plus outstanding")


def _initial_coverage(opening: OpeningPosition, on: date) -> CoverageResult:
    issues = set()
    if not opening.quantity_complete or opening.source_id is None:
        issues.add("opening_quantity_coverage_unknown")
    if opening.tax_history_clean is not True or opening.source_id is None:
        issues.add("historical_tax_coverage_unknown")
    for lot in opening.lots:
        if lot.source_id is None:
            issues.add("acquisition_source_unknown")
        if lot.acquired_settlement_date is None:
            issues.add("acquisition_date_unknown")
    q = opening.quantity_complete and opening.source_id is not None
    return CoverageResult(*key(opening), on, q, q and not issues, tuple(sorted(issues)))


def _obligation(lot: TaxLot, allocation: DividendAllocation, disposal: Disposal,
                coverage: CoverageResult, binding: CalendarBinding | None = None,
                income: Fraction | None = None) -> TaxObligation:
    dates = allocation.record_date, lot.acquired_settlement_date, disposal.settlement_date
    rate, problems = classify_holding(*dates) if binding is None else classify_holding_for(binding, *dates)
    issues = set(problems)
    if not coverage.tax_detail_complete:
        issues.add("tax_history_or_event_coverage_incomplete")
    if allocation.gross_per_share is None:
        issues.add("dividend_amount_unknown")
    if allocation.source_id is None:
        issues.add("dividend_source_unknown")
    amount = None
    if type(allocation) is not DividendAllocationV2 and not issues and allocation.gross_per_share is not None and rate is not None:
        amount = exact_tax(allocation.gross_per_share, disposal.shares, rate)
    parts = (disposal.disposal_id, allocation.allocation_id)
    if binding is not None:
        parts = (binding.digest, *parts)
    if type(allocation) is DividendAllocationV2:
        if income is None:
            raise ValueError("V2 disposal requires explicitly released income")
        tax = None if issues or rate is None else income * Fraction(rate)
        return TaxObligationV2(*key(lot), stable_id("tax", *parts), disposal.disposal_id, allocation.allocation_id,
            disposal.shares, lot.acquired_settlement_date, disposal.settlement_date, rate,
            None if tax is None else exact_decimal(tax), "UNRESOLVED" if issues else "DETAIL", tuple(sorted(issues)),
            **rational_fields(income), tax_numerator=None if tax is None else tax.numerator,
            tax_denominator=None if tax is None else tax.denominator)
    return TaxObligation(*key(lot), stable_id("tax", *parts),
                         disposal.disposal_id, allocation.allocation_id, disposal.shares,
                         lot.acquired_settlement_date, disposal.settlement_date, rate, amount,
                         "UNRESOLVED" if issues else "DETAIL", tuple(sorted(issues)))


def _dispose(lots: dict[str, TaxLot], allocations: dict[str, DividendAllocation],
             scope: tuple[str, str], amount: int, on: date, coverage: CoverageResult,
              disposals: list[Disposal], obligations: list[TaxObligation],
              binding: CalendarBinding | None = None, excluded_lots: tuple[str, ...] = ()) -> None:
    ordered = sorted((lot for lot in lots.values() if key(lot) == scope and lot.remaining_shares and lot.lot_id not in excluded_lots),
                     key=lambda lot: (lot.acquired_settlement_date or date.min, lot.lot_id))
    # Unknown acquisition dates make FIFO attribution itself unverifiable, not just the tax rate.
    if any(lot.acquired_settlement_date is None for lot in ordered):
        return
    remaining = amount
    for lot in ordered:
        take = min(remaining, lot.remaining_shares)
        if not take:
            break
        disposal = Disposal(*scope, stable_id("disposal", *scope, on.isoformat(), lot.lot_id),
                            lot.lot_id, on, take)
        disposals.append(disposal)
        lots[lot.lot_id] = replace(lot, remaining_shares=lot.remaining_shares - take)
        for allocation in tuple(allocations.values()):
            if allocation.lot_id != lot.lot_id:
                continue
            if take > allocation.remaining_shares:
                raise ValueError("allocation disposition would violate conservation")
            income, extra = None, {}
            if type(allocation) is DividendAllocationV2:
                income = rational(allocation) * Fraction(take, allocation.remaining_shares)
                extra = {**rational_fields(rational(allocation) - income),
                         **rational_fields(rational(allocation, "released_income") + income, "released_income")}
            allocations[allocation.allocation_id] = replace(
                allocation, disposed_shares=allocation.disposed_shares + take,
                remaining_shares=allocation.remaining_shares - take, **extra,
            )
            obligations.append(_obligation(lot, allocation, disposal, coverage, binding, income))
        remaining -= take
    if remaining:
        raise ValueError("insufficient verified tax lots")


def _close(s: LedgerSnapshot, closing: DayClose) -> LedgerSnapshot:
    on = closing.settlement_date
    lots = {item.lot_id: item for item in s.lots}
    allocations = {item.allocation_id: item for item in s.allocations}
    disposals, obligations, coverage_results = list(s.disposals), list(s.obligations), list(s.coverage)
    opening_by_scope = {}
    for item in s.openings:
        opening_by_scope.setdefault(key(item), item)
    remaining_scopes = {key(item) for item in closing.coverage}
    latest_by_scope = {}
    for item in reversed(s.coverage):
        scope = key(item)
        if scope in remaining_scopes:
            latest_by_scope[scope] = item
            remaining_scopes.remove(scope)
            if not remaining_scopes:
                break
    for current in closing.coverage:
        scope = key(current)
        opening = opening_by_scope.get(scope)
        if opening is None:
            opening = next(item for item in s.openings if key(item) == scope)
        prior = latest_by_scope.get(scope, _initial_coverage(opening, on))
        issues = set(prior.issues)
        quantity_ok = prior.quantity_complete
        if current.quantity_facts_complete is not True:
            issues.add("daily_quantity_fact_coverage_unknown")
            quantity_ok = False
        if current.source_id is None:
            issues.add("daily_position_source_unknown")
            quantity_ok = False
        if current.dividend_events_complete is not True or current.source_id is None:
            issues.add("daily_dividend_event_coverage_unknown")
        fills = [item for item in s.fills if key(item) == scope and item.settlement_date == on]
        if any(item.source_id is None or item.origin != "ordinary_market_trade" for item in fills):
            issues.add("nonordinary_or_unknown_fill_source")
            quantity_ok = False
        net = sum(item.shares if item.side == "buy" else -item.shares for item in fills)
        held = sum(item.remaining_shares for item in lots.values() if key(item) == scope)
        if current.observed_shares is None or held + net != current.observed_shares or held + net < 0:
            issues.add("eod_position_not_reconciled")
            quantity_ok = False
        if net < 0 and any(item.acquired_settlement_date is None and item.remaining_shares
                           for item in lots.values() if key(item) == scope):
            issues.add("fifo_order_unknown")
            quantity_ok = False
        events = [item for item in s.dividends if key(item) == scope and item.record_date == on]
        for event in events:
            if event.record_date < POLICY_RECORD_START:
                issues.add("policy_record_date_unsupported")
            if event.source_id is None:
                issues.add("dividend_source_unknown")
            if event.gross_per_share is None:
                issues.add("dividend_amount_unknown")
        if any(key(item) == scope and item.actual_date == on and item.source_id is None for item in s.receipts):
            issues.add("receipt_source_unknown")
        result = CoverageResult(*scope, on, quantity_ok,
                                quantity_ok and prior.tax_detail_complete and not issues, tuple(sorted(issues)))
        if quantity_ok and net > 0:
            identifier = stable_id("lot", *scope, on.isoformat())
            if identifier in lots:
                raise ValueError("derived lot ID conflicts with an existing lot")
            source = stable_id("net_sources", *(canonical(item) for item in sorted(fills, key=canonical)))
            lots[identifier] = TaxLot(*scope, identifier, on, net, net, source)
        elif quantity_ok and net < 0:
            start = len(obligations)
            binding = s.calendar_binding if type(s) is LedgerSnapshotV2 else None
            close_listed = tuple(stable_id("ca_lot", fact.binding.digest, parent.lot_id)
                                 for fact in s.ca_facts if fact.stage == "list" and fact.settlement_date == on
                                 for parent in fact.parent_lots)
            _dispose(lots, allocations, scope, -net, on, result, disposals, obligations, binding, close_listed)
            for item in obligations[start:]:
                issues.update(item.issues)
        if quantity_ok:
            for event in sorted(events, key=lambda item: item.event_id):
                for lot in sorted(lots.values(), key=lambda item: item.lot_id):
                    if key(lot) != scope or not lot.remaining_shares:
                        continue
                    identifier = stable_id("allocation", event.event_id, lot.lot_id)
                    kind, extra = DividendAllocation, {}
                    if type(event) is DividendEventV2:
                        kind = DividendAllocationV2
                        extra = {**mixed_basis(event), "record_parent_id": lot.lot_id,
                                 "record_parent_shares": lot.remaining_shares, "admitted_shares": lot.remaining_shares,
                                 **rational_fields(Fraction(event.taxable_base_per_record_share) * lot.remaining_shares),
                                 **rational_fields(Fraction(0), "released_income")}
                    allocations[identifier] = kind(
                        *scope, identifier, event.event_id, lot.lot_id, on, lot.remaining_shares,
                        0, lot.remaining_shares, event.gross_per_share, event.pay_date, event.source_id, **extra,
                    )
        coverage_results.append(replace(result, tax_detail_complete=result.tax_detail_complete and not issues,
                                        issues=tuple(sorted(issues))))
    candidate = replace(s, closes=(*s.closes, closing), lots=tuple(sorted(lots.values(), key=lambda item: item.lot_id)),
                   allocations=tuple(sorted(allocations.values(), key=lambda item: item.allocation_id)),
                   disposals=tuple(sorted(disposals, key=lambda item: item.disposal_id)),
                   obligations=tuple(sorted(obligations, key=lambda item: item.obligation_id)),
                   coverage=tuple(coverage_results))
    _assert_income(candidate)
    return candidate
