"""Strict JSON-compatible checkpoints with candidate-only consistency validation."""

from dataclasses import fields
from datetime import date
from typing import Protocol, cast

from .contracts import RECORD_TYPES, LedgerRecord, LedgerSnapshot, canonical, decimal_value, wire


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
    tag = value.get("type")
    if not isinstance(tag, str) or tag not in RECORD_TYPES:
        raise ValueError("unknown checkpoint record type")
    kind = RECORD_TYPES[tag]
    names = {field.name for field in fields(kind)}
    if set(value) != names | {"type"}:
        raise ValueError("checkpoint record has missing or extra fields")
    # Field names are checked above; each whitelisted dataclass validates decoded values.
    constructor = cast(_RecordConstructor, kind)
    return constructor(**{name: _decode(value[name]) for name in names})


def validated_snapshot(payload: object) -> LedgerSnapshot:
    """Re-derive this checkpoint's own transitions; never publish unvalidated derived records."""
    from .ledger import HoldingTaxLedger
    candidate = _decode(wire(payload) if type(payload) is LedgerSnapshot else payload)
    if type(candidate) is not LedgerSnapshot:
        raise ValueError("checkpoint root must be LedgerSnapshot")
    rebuilt = HoldingTaxLedger(candidate.as_of_date)
    for opening in candidate.openings:
        rebuilt.seed_opening(opening)
    for event in candidate.dividends:
        rebuilt.add_dividend(event)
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
        rebuilt.close_day(closing)
        closed_days.add(on)
    for fact in candidate.fills:
        if fact.settlement_date not in closed_days:
            rebuilt.add_fill(fact)
    for fact in candidate.receipts:
        if fact.actual_date not in closed_days:
            rebuilt.record_payment(fact)
    actual = rebuilt.snapshot()
    if canonical(actual) != canonical(candidate):
        raise ValueError("checkpoint references, conservation, coverage or derived state is inconsistent")
    return actual
