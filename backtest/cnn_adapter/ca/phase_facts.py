"""Immutable, IO-free CA source bindings; identity never certifies economic coverage."""

from __future__ import annotations

import hashlib
import json
import math
import re
import struct
from dataclasses import asdict, dataclass
from datetime import date, datetime
from decimal import Decimal, InvalidOperation
from pathlib import PurePosixPath, PureWindowsPath
from typing import Any, cast

SCHEMA = "ca_phase_facts_v1"
FORMAT = "walkforward_events_v2"
PRODUCER = "walkforward_raw_validated_v2"
EVENT_FIELDS = frozenset((
    "event_id", "instrument_id", "kind", "source_table", "source_row_id", "source_snapshot_hash",
    "source_version", "record_date", "ex_date", "pay_date", "listing_date", "announced_date",
    "known_at", "known_at_quality", "gross_cash_per_share", "share_ratio", "bonus_tax_rule",
    "fractional_cash_rule", "rounding_rule", "ratio_denominator", "reference_price",
    "reference_source", "reference_version",
))
STAGES = ("record_date", "ex_date", "pay_date", "listing_date")


def _text(value: object) -> None:
    if type(value) is not str or not value.strip():
        raise ValueError("nonempty source/scope text required")


def _sha(value: object) -> None:
    if type(value) is not str or re.fullmatch("[0-9a-f]{64}", value) is None:
        raise ValueError("canonical lower-case SHA256 required")


def _day(value: object) -> date:
    if type(value) is not str:
        raise ValueError("ISO calendar date text required")
    result = date.fromisoformat(value)
    if result.isoformat() != value:
        raise ValueError("noncanonical calendar date")
    return result


def _freeze(value: Any) -> tuple:
    if value is None:
        return ("null",)
    if type(value) in (str, bool, int):
        return (type(value).__name__, value)
    if type(value) is float and math.isfinite(value):
        return ("float64", struct.pack(">d", value).hex())
    if type(value) in (tuple, list):
        items = cast(tuple[Any, ...] | list[Any], value)
        return ("list", tuple(_freeze(item) for item in items))
    if type(value) is dict and all(type(key) is str for key in value):
        return ("object", tuple((key, _freeze(value[key])) for key in sorted(value)))
    raise ValueError("unsupported/nonfinite JSON value")


def _thaw(value: tuple) -> Any:
    kind = value[0]
    if kind == "null":
        return None
    if kind == "float64":
        return struct.unpack(">d", bytes.fromhex(value[1]))[0]
    if kind == "list":
        return [_thaw(item) for item in value[1]]
    if kind == "object":
        return {key: _thaw(item) for key, item in value[1]}
    return value[1]


def _digest(value: Any) -> str:
    encoded = json.dumps(_freeze(value), ensure_ascii=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def _keys(value: object, names: set[str] | frozenset[str]) -> None:
    if type(value) is not dict or set(value) != names:
        raise ValueError("record has missing/extra fields or wrong container type")


@dataclass(frozen=True, slots=True)
class ArtifactRef:
    source_id: str
    path: str
    size: int
    sha256: str
    role: str
    format_version: str = FORMAT
    source_hash_role: str = "unknown"

    def __post_init__(self) -> None:
        _text(self.source_id)
        _text(self.path)
        for value in (self.role, self.format_version, self.source_hash_role):
            _text(value)
        if not (PureWindowsPath(self.path).is_absolute() or PurePosixPath(self.path).is_absolute()):
            raise ValueError("source path must be an absolute evidence identifier")
        if ".." in PureWindowsPath(self.path).parts or "\x00" in self.path:
            raise ValueError("source path cannot contain parent traversal or NUL")
        _sha(self.sha256)
        if type(self.size) is not int or self.size < 0:
            raise ValueError("source size must be a nonnegative integer")
        if self.role not in ("actions", "history") or self.format_version != FORMAT:
            raise ValueError("unsupported artifact role/format")
        if self.source_hash_role not in ("unknown", "producer_row_hash", "source_file_sha256"):
            raise ValueError("source_snapshot_hash role must be explicit")


@dataclass(frozen=True, slots=True)
class ArtifactPayload:
    ref: ArtifactRef
    content: bytes

    def __post_init__(self) -> None:
        if type(self.ref) is not ArtifactRef or type(self.content) is not bytes:
            raise ValueError("exact ArtifactRef and immutable bytes required")


@dataclass(frozen=True, slots=True)
class CoverageClaims:
    source_id: str | None = None
    events_complete: bool | None = None
    quantity_complete: bool | None = None

    def __post_init__(self) -> None:
        if self.source_id is not None:
            _text(self.source_id)
        for value in (self.events_complete, self.quantity_complete):
            if type(value) not in (bool, type(None)):
                raise ValueError("coverage is a bool declaration or explicit unknown")


@dataclass(frozen=True, slots=True)
class PhaseScope:
    phase_id: str
    period_id: str
    signal_start: date
    signal_end: date
    anchor: date
    history_start: date
    main_dates: tuple[date, ...]
    buffer_dates: tuple[date, ...]
    economic_roster: tuple[str, ...]
    eligibility_source: str | None
    eligibility_status: str
    opening_mode: str
    opening_source: str

    def __post_init__(self) -> None:
        for value in (self.phase_id, self.period_id, self.opening_source, self.opening_mode, self.eligibility_status):
            _text(value)
        if self.phase_id not in ("train", "validation", "test"):
            raise ValueError("explicit phase identity required")
        for value in (self.signal_start, self.signal_end, self.anchor, self.history_start):
            if type(value) is not date:
                raise ValueError("scope boundaries require calendar dates")
        for name in ("main_dates", "buffer_dates", "economic_roster"):
            value = getattr(self, name)
            if type(value) not in (list, tuple):
                raise ValueError("scope sequences require list/tuple inputs")
            object.__setattr__(self, name, tuple(value))
        if not self.history_start <= self.anchor < self.signal_start <= self.signal_end:
            raise ValueError("invalid phase history/anchor/signal boundaries")
        for values in (self.main_dates, self.buffer_dates):
            if any(type(item) is not date for item in values) or tuple(sorted(set(values))) != values:
                raise ValueError("calendar dates must be unique and strictly increasing")
        if not self.main_dates or any(not self.signal_start <= d <= self.signal_end for d in self.main_dates):
            raise ValueError("main calendar must be inside signal window")
        if any(d <= self.signal_end for d in self.buffer_dates):
            raise ValueError("execution buffer must follow signal window")
        for code in self.economic_roster:
            _text(code)
        if len(set(self.economic_roster)) != len(self.economic_roster):
            raise ValueError("economic roster contains duplicates")
        if self.eligibility_source is not None:
            _text(self.eligibility_source)
        if self.eligibility_status not in ("unknown", "declared"):
            raise ValueError("eligibility is unknown or a caller declaration, never verified")
        if self.eligibility_status == "declared" and self.eligibility_source is None:
            raise ValueError("declared eligibility needs its own source")
        if self.opening_mode not in ("empty_reset", "carry"):
            raise ValueError("explicit opening/reset mode required")


def _scope_wire(scope: PhaseScope) -> dict[str, Any]:
    values = asdict(scope)
    for name in ("signal_start", "signal_end", "anchor", "history_start"):
        values[name] = values[name].isoformat()
    for name in ("main_dates", "buffer_dates"):
        values[name] = [item.isoformat() for item in values[name]]
    values["economic_roster"] = list(scope.economic_roster)
    return values


def _amount(value: Any) -> None:
    if value is None:
        return
    if type(value) in (int, float) and (type(value) is int or math.isfinite(value)) and value >= 0:
        return
    if type(value) is str and len(value) <= 300 and re.fullmatch(r"\+?\d+(?:\.\d*)?(?:[eE][+-]?\d+)?", value):
        try:
            number = Decimal(value)
            if number.is_finite() and number >= 0:
                return
        except InvalidOperation:
            raise ValueError("invalid decimal source spelling") from None
    raise ValueError("amount requires finite nonnegative source number/text or NULL, never bool")


def _event(row: Any) -> tuple:
    _keys(row, EVENT_FIELDS)
    for name in ("event_id", "instrument_id", "source_row_id"):
        _text(row[name])
    if row["source_table"] not in ("dividend", "right_issue") or row["source_version"] != PRODUCER:
        raise ValueError("unsupported event producer/table")
    if row["kind"] not in ("cash_dividend", "capitalization", "bonus", "rights"):
        raise ValueError("unsupported event kind")
    _sha(row["source_snapshot_hash"])
    for name in (*STAGES, "announced_date"):
        if row[name] is not None:
            _day(row[name])
    quality, known = row["known_at_quality"], row["known_at"]
    if quality == "unknown":
        if known is not None:
            raise ValueError("unknown known_at cannot be populated from announcement")
    elif quality == "date_only":
        _day(known)
    elif quality == "verified_timestamp":
        if type(known) is not str or re.fullmatch(
            r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d{1,6})?(?:Z|[+-]\d{2}:\d{2})", known
        ) is None:
            raise ValueError("aware known timestamp required")
        timestamp = datetime.fromisoformat(known)
        if timestamp.utcoffset() is None:
            raise ValueError("known timestamp must carry an offset")
    else:
        raise ValueError("unknown knowledge quality")
    for name in ("gross_cash_per_share", "share_ratio", "reference_price"):
        _amount(row[name])
    denominator = row["ratio_denominator"]
    if denominator is not None and (type(denominator) is not int or denominator <= 0):
        raise ValueError("ratio denominator requires positive integer or NULL")
    for name in ("bonus_tax_rule", "fractional_cash_rule", "rounding_rule", "reference_source", "reference_version"):
        if row[name] is not None:
            _text(row[name])
    return _freeze(row)


def _stage(value: str | None, scope: PhaseScope) -> str:
    if value is None:
        return "missing"
    on = _day(value)
    if on < scope.history_start:
        return "before_history"
    if on < scope.anchor:
        return "history"
    if on == scope.anchor:
        return "anchor"
    if on in scope.main_dates:
        return "main"
    if on in scope.buffer_dates:
        return "buffer"
    return "after_execution" if on > (scope.buffer_dates or scope.main_dates)[-1] else "outside_calendar"


@dataclass(frozen=True, slots=True)
class FrozenEventFact:
    payload: tuple
    references: tuple[tuple[str, int], ...]
    stages: tuple[tuple[str, str], ...]

    def __post_init__(self) -> None:
        if type(self.payload) is not tuple or _event(_thaw(self.payload)) != self.payload:
            raise ValueError("event payload must be an immutable typed canonical tree")
        if type(self.references) is not tuple or not self.references:
            raise ValueError("event requires immutable nonempty source-row references")
        for pair in self.references:
            if type(pair) is not tuple or len(pair) != 2:
                raise ValueError("source reference must be a source/row pair")
            _text(pair[0])
            if type(pair[1]) is not int or pair[1] < 0:
                raise ValueError("source row offset must be a nonnegative integer")
        if tuple(sorted(set(self.references))) != self.references:
            raise ValueError("source references must be ordered and unique")
        if (type(self.stages) is not tuple
                or any(type(pair) is not tuple or len(pair) != 2 for pair in self.stages)
                or tuple(pair[0] for pair in self.stages) != STAGES):
            raise ValueError("all immutable stage classifications required")
        for pair in self.stages:
            if type(pair) is not tuple or pair[1] not in (
                "missing", "before_history", "history", "anchor", "main", "buffer", "after_execution", "outside_calendar"
            ):
                raise ValueError("invalid immutable stage classification")

    @property
    def source_ids(self) -> tuple[str, ...]:
        return tuple(sorted({source for source, _ in self.references}))

    def to_row(self) -> dict[str, Any]:
        return _thaw(self.payload)


@dataclass(frozen=True, slots=True)
class PhaseFactsBinding:
    scope: PhaseScope
    scope_digest: str
    sources: tuple[ArtifactRef, ...]
    claims: CoverageClaims
    facts: tuple[FrozenEventFact, ...]
    source_codes: tuple[str, ...]
    unknown: tuple[str, ...]
    digest: str

    def __post_init__(self) -> None:
        if type(self.scope) is not PhaseScope or type(self.claims) is not CoverageClaims:
            raise ValueError("phase binding requires exact scope and claims")
        _sha(self.scope_digest)
        for name, kind in (("sources", ArtifactRef), ("facts", FrozenEventFact), ("source_codes", str), ("unknown", str)):
            values = getattr(self, name)
            if type(values) is not tuple or any(type(item) is not kind for item in values):
                raise ValueError("phase binding sequences must be deeply immutable")
        if self.digest:
            _sha(self.digest)


def _wire(binding: PhaseFactsBinding) -> dict[str, Any]:
    return {
        "schema": SCHEMA, "scope": _scope_wire(binding.scope), "scope_digest": binding.scope_digest,
        "sources": [asdict(ref) for ref in binding.sources], "claims": asdict(binding.claims),
        "facts": [{"row": fact.to_row(), "source_ids": list(fact.source_ids),
                   "source_rows": [list(pair) for pair in fact.references], "stages": [list(pair) for pair in fact.stages]}
                  for fact in binding.facts],
        "source_codes": list(binding.source_codes), "unknown": list(binding.unknown),
    }


def binding_digest(payload: dict[str, Any]) -> str:
    """Typed identity only; a digest computed by an untrusted sender is not a source proof."""
    return _digest({key: value for key, value in payload.items() if key != "digest"})


def _assemble(scope: PhaseScope, sources: tuple[ArtifactRef, ...], claims: CoverageClaims,
              records: dict[str, tuple[tuple, set[tuple[str, int]]]]) -> PhaseFactsBinding:
    unknown = {"source_completeness_unverified", "quantity_completeness_unverified",
               "economic_eligibility_unverified", "execution_terms_not_verified"}
    for label, claim in (("source_events", claims.events_complete), ("quantity", claims.quantity_complete)):
        status = "claim_only" if claim is True else "incomplete" if claim is False else "unknown"
        unknown.add(f"{label}_coverage_{status}")
    if scope.eligibility_status == "unknown":
        unknown.add("economic_roster_origin_unknown")
    if claims.source_id is None:
        unknown.add("coverage_claim_source_unknown")
    for ref in sources:
        if ref.source_hash_role == "unknown":
            unknown.add("source_snapshot_hash_role_unknown:" + ref.source_id)
    facts, codes = [], set()
    for identity in sorted(records):
        payload, references = records[identity]
        row = _thaw(payload)
        codes.add(row["instrument_id"])
        if row["known_at_quality"] == "unknown":
            unknown.add("known_at_unknown:" + identity)
        stages = tuple((key, _stage(row[key], scope)) for key in STAGES)
        for key in STAGES:
            if row[key] is None:
                unknown.add(f"date_missing:{key}:{identity}")
        facts.append(FrozenEventFact(payload, tuple(sorted(references)), stages))
    values = (scope, _digest(_scope_wire(scope)), sources, claims, tuple(facts), tuple(sorted(codes)),
              tuple(sorted(unknown)))
    provisional = PhaseFactsBinding(*values, "")
    return PhaseFactsBinding(*values, binding_digest(_wire(provisional)))


def _pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON object key")
        result[key] = value
    return result


def _constant(value: str) -> None:
    raise ValueError("nonfinite JSON constant: " + value)


def _sources(values: Any) -> tuple[ArtifactRef, ...]:
    if type(values) not in (list, tuple) or any(type(ref) is not ArtifactRef for ref in values):
        raise ValueError("exact artifact references required")
    result = tuple(sorted(values, key=lambda item: item.source_id))
    if len({item.source_id for item in result}) != len(result):
        raise ValueError("duplicate source identity")
    return result


def build_phase_facts(scope: PhaseScope, payloads: tuple[ArtifactPayload, ...],
                      claims: CoverageClaims) -> PhaseFactsBinding:
    """Bind authorized bytes without IO or promotion of caller coverage/eligibility claims."""
    if type(scope) is not PhaseScope or type(claims) is not CoverageClaims:
        raise ValueError("explicit independent phase scope and coverage declarations required")
    if type(payloads) not in (tuple, list) or any(type(item) is not ArtifactPayload for item in payloads):
        raise ValueError("authorized immutable artifact payloads required")
    sources = _sources(tuple(item.ref for item in payloads))
    records: dict[str, tuple[tuple, set[tuple[str, int]]]] = {}
    for item in payloads:
        if len(item.content) != item.ref.size or hashlib.sha256(item.content).hexdigest() != item.ref.sha256:
            raise ValueError("actual artifact bytes differ from declared size/SHA256")
        rows = json.loads(item.content, object_pairs_hook=_pairs, parse_constant=_constant)
        if type(rows) is not list:
            raise ValueError("event artifact root must be an array")
        for index, row in enumerate(rows):
            frozen = _event(row)
            if item.ref.source_hash_role == "source_file_sha256" and row["source_snapshot_hash"] != item.ref.sha256:
                raise ValueError("declared source-file hash role differs from actual file pin")
            identity = row["event_id"]
            if identity not in records:
                records[identity] = (frozen, set())
            previous, references = records[identity]
            if previous != frozen:
                raise ValueError("same event identity has conflicting typed content")
            references.add((item.ref.source_id, index))
    return _assemble(scope, sources, claims, records)


def to_payload(binding: PhaseFactsBinding) -> dict[str, Any]:
    """Return detached JSON primitives; float64 bits remain part of the typed digest."""
    if type(binding) is not PhaseFactsBinding:
        raise ValueError("exact phase binding required")
    payload = _wire(binding)
    if binding_digest(payload) != binding.digest:
        raise ValueError("binding content/digest mismatch")
    return {**payload, "digest": binding.digest}


def _scope_from_wire(payload: Any) -> PhaseScope:
    _keys(payload, set(PhaseScope.__dataclass_fields__))
    values = dict(payload)
    for key in ("signal_start", "signal_end", "anchor", "history_start"):
        values[key] = _day(values[key])
    for key in ("main_dates", "buffer_dates"):
        if type(values[key]) is not list:
            raise ValueError("wire calendar must be an array")
        values[key] = tuple(_day(item) for item in values[key])
    if type(values["economic_roster"]) is not list:
        raise ValueError("wire economic roster must be an array")
    return PhaseScope(**values)


def _refs_from_wire(payload: Any) -> tuple[ArtifactRef, ...]:
    if type(payload) is not list:
        raise ValueError("wire sources must be an array")
    values = []
    for item in payload:
        _keys(item, set(ArtifactRef.__dataclass_fields__))
        values.append(ArtifactRef(**item))
    return _sources(values)


def from_payload(payload: dict[str, Any], *, expected_scope_digest: str,
                 expected_sources: tuple[ArtifactRef, ...], expected_binding_digest: str) -> PhaseFactsBinding:
    """Restore only an externally pinned projection; source strings/self-hashes are insufficient.

    The external binding digest must come from a trusted byte-checked build or equivalent
    trusted record, never from this payload. Identity checks do not certify facts or PIT.
    """
    _keys(payload, {"schema", "scope", "scope_digest", "sources", "claims", "facts", "source_codes", "unknown", "digest"})
    for digest in (expected_scope_digest, expected_binding_digest, payload["scope_digest"], payload["digest"]):
        _sha(digest)
    if payload["schema"] != SCHEMA or payload["digest"] != expected_binding_digest:
        raise ValueError("schema or externally expected binding digest mismatch")
    if binding_digest(payload) != expected_binding_digest or payload["scope_digest"] != expected_scope_digest:
        raise ValueError("typed projection or expected scope digest mismatch")
    scope = _scope_from_wire(payload["scope"])
    if _digest(_scope_wire(scope)) != expected_scope_digest:
        raise ValueError("scope content differs from external expected identity")
    sources = _refs_from_wire(payload["sources"])
    if sources != _sources(expected_sources):
        raise ValueError("source reference pins differ from external expected references")
    _keys(payload["claims"], set(CoverageClaims.__dataclass_fields__))
    claims = CoverageClaims(**payload["claims"])
    if type(payload["facts"]) is not list:
        raise ValueError("wire facts must be an array")
    by_source = {ref.source_id: ref for ref in sources}
    records: dict[str, tuple[tuple, set[tuple[str, int]]]] = {}
    for fact in payload["facts"]:
        _keys(fact, {"row", "source_ids", "source_rows", "stages"})
        frozen = _event(fact["row"])
        identity = fact["row"]["event_id"]
        if identity in records or type(fact["source_rows"]) is not list or not fact["source_rows"]:
            raise ValueError("duplicate fact identity or missing source-row references")
        references = []
        for pair in fact["source_rows"]:
            if type(pair) is not list or len(pair) != 2 or type(pair[0]) is not str:
                raise ValueError("invalid source-row wire reference")
            if pair[0] not in by_source or type(pair[1]) is not int or pair[1] < 0:
                raise ValueError("foreign source or invalid source-row offset")
            ref = by_source[pair[0]]
            if ref.source_hash_role == "source_file_sha256" and fact["row"]["source_snapshot_hash"] != ref.sha256:
                raise ValueError("source-file hash role conflicts with row provenance")
            references.append((pair[0], pair[1]))
        if tuple(sorted(set(references))) != tuple(references):
            raise ValueError("wire source-row references must be sorted and unique")
        records[identity] = (frozen, set(references))
    restored = _assemble(scope, sources, claims, records)
    if _freeze(to_payload(restored)) != _freeze(payload):
        raise ValueError("wire derived stages/unknowns/references are inconsistent")
    return restored
