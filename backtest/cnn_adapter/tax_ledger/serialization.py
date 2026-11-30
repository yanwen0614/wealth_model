"""Strict JSON-compatible checkpoints with candidate-only consistency validation."""

from dataclasses import fields, replace
from datetime import date, datetime
from typing import TYPE_CHECKING, Protocol, cast

from .contracts import (
    RECORD_TYPES,
    CalendarBinding,
    LedgerRecord,
    LedgerSnapshot,
    LedgerSnapshotV2,
    OpeningPosition,
    canonical,
    decimal_value,
    key,
    wire,
)

if TYPE_CHECKING:
    from .ledger import HoldingTaxLedger


class _RecordConstructor(Protocol):
    def __call__(self, **values: object) -> LedgerRecord: ...


def checkpoint(snapshot: LedgerSnapshot) -> dict:
    if type(snapshot) is not LedgerSnapshot:
        raise ValueError("expected LedgerSnapshot")
    encoded = wire(snapshot)
    if type(encoded) is not dict:
        raise ValueError("checkpoint encoder must produce a record mapping")
    return encoded


def _decode(value: object) -> object:
    if value is None or type(value) in (str, bool, int):
        return value
    if type(value) is list:
        return tuple(_decode(item) for item in value)
    if type(value) is not dict:
        raise ValueError("checkpoint contains unsupported value type")
    if set(value) == {"date"} and type(value["date"]) is str:
        parsed = date.fromisoformat(value["date"])
        if parsed.isoformat() != value["date"]:
            raise ValueError("noncanonical checkpoint date")
        return parsed
    if set(value) == {"decimal"} and type(value["decimal"]) is str:
        return decimal_value(value["decimal"])
    if set(value) == {"datetime"} and type(value["datetime"]) is str:
        return datetime.fromisoformat(value["datetime"])
    tag = value.get("type")
    if not isinstance(tag, str) or tag not in RECORD_TYPES:
        raise ValueError("unknown checkpoint record type")
    kind = RECORD_TYPES[tag]
    names = {field.name for field in fields(kind)}
    optional = {"ca_facts"} if issubclass(kind, LedgerSnapshot) else set()
    if set(value) not in (names | {"type"}, (names - optional) | {"type"}):
        raise ValueError("checkpoint record has missing or extra fields")
    # Field names are checked above; each whitelisted dataclass validates decoded values.
    constructor = cast(_RecordConstructor, kind)
    return constructor(**{name: _decode(value[name]) for name in names if name in value})


def validated_snapshot(payload: object) -> LedgerSnapshot:
    """Re-derive this checkpoint's own transitions; never publish unvalidated derived records."""
    from .ledger import HoldingTaxLedger
    candidate = _decode(wire(payload) if type(payload) is LedgerSnapshot else payload)
    if type(candidate) is not LedgerSnapshot:
        raise ValueError("checkpoint root must be LedgerSnapshot")
    rebuilt = HoldingTaxLedger(candidate.as_of_date)
    return _replay(candidate, rebuilt)


def _replay(candidate: LedgerSnapshot, rebuilt: "HoldingTaxLedger") -> LedgerSnapshot:
    initial = rebuilt.snapshot()
    collections = ("openings", "fills", "dividends", "receipts", "closes", "lots",
                   "disposals", "allocations", "obligations", "coverage", "ca_facts")
    if any(getattr(initial, name) for name in collections):
        for opening in candidate.openings:
            rebuilt.seed_opening(opening)
    else:
        openings, lots = {}, {}
        for opening in candidate.openings:
            if type(opening) is not OpeningPosition:
                raise ValueError("expected OpeningPosition")
            scope = key(opening)
            prior = openings.get(scope)
            if prior is not None:
                if canonical(prior) != canonical(opening):
                    raise ValueError("conflicting opening position")
                continue
            if any(lot.lot_id in lots for lot in opening.lots):
                raise ValueError("opening lot IDs must be globally unique")
            if any(lot.acquired_settlement_date is not None and lot.acquired_settlement_date > initial.as_of_date
                   for lot in opening.lots):
                raise ValueError("opening acquisition follows initial date")
            openings[scope] = opening
            lots.update((lot.lot_id, lot) for lot in opening.lots)
        rebuilt._state = replace(initial, openings=tuple(sorted(openings.values(), key=key)),
                                 lots=tuple(sorted(lots.values(), key=lambda item: item.lot_id)))
    for event in candidate.dividends:
        rebuilt.add_dividend(event)
    def replay_ca(on: date, stages: tuple[str, ...]) -> None:
        for stage in stages:
            for fact in candidate.ca_facts:
                if fact.settlement_date == on and fact.stage == stage:
                    rebuilt.add_ca_fact(fact)
    closed_days = set()
    for closing in candidate.closes:
        on = closing.settlement_date
        if on in closed_days:
            raise ValueError("duplicate closed day")
        for fact in candidate.fills:
            if fact.settlement_date == on:
                rebuilt.add_fill(fact)
        for fact in candidate.receipts:
            if fact.actual_date == on:
                rebuilt.record_payment(fact)
        replay_ca(on, ("create", "list"))
        rebuilt.close_day(closing)
        replay_ca(on, ("record",))
        closed_days.add(on)
    for fact in candidate.fills:
        if fact.settlement_date not in closed_days:
            rebuilt.add_fill(fact)
    for fact in candidate.receipts:
        if fact.actual_date not in closed_days:
            rebuilt.record_payment(fact)
    for on in sorted({fact.settlement_date for fact in candidate.ca_facts} - closed_days):
        replay_ca(on, ("create", "list", "record"))
    actual = rebuilt.snapshot()
    if canonical(actual) != canonical(candidate):
        raise ValueError("checkpoint references, conservation, coverage or derived state is inconsistent")
    return actual


def validated_snapshot_v2(payload: object, *, expected_calendar_binding: CalendarBinding) -> LedgerSnapshotV2:
    """Restore only this explicitly expected candidate, re-deriving all facts and coverage."""
    from .ledger import HoldingTaxLedger
    if type(expected_calendar_binding) is not CalendarBinding:
        raise ValueError("explicit expected_calendar_binding required")
    expected_calendar_binding.__post_init__()
    candidate = _decode(wire(payload) if type(payload) is LedgerSnapshotV2 else payload)
    if type(candidate) is not LedgerSnapshotV2 or candidate.calendar_binding != expected_calendar_binding:
        raise ValueError("V2 root or expected calendar binding mismatch")
    rebuilt = HoldingTaxLedger(candidate.as_of_date, calendar_binding=expected_calendar_binding)
    actual = _replay(candidate, rebuilt)
    assert type(actual) is LedgerSnapshotV2
    return actual


def checkpoint_v2(snapshot: LedgerSnapshot, *, expected_calendar_binding: CalendarBinding) -> dict:
    candidate = validated_snapshot_v2(snapshot, expected_calendar_binding=expected_calendar_binding)
    encoded = wire(candidate)
    assert type(encoded) is dict
    return encoded
