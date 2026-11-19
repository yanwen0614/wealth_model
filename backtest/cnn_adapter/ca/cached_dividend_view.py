"""Pinned normalized-cache views with consumer identities; no source IO or SQL claims."""
import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields
from datetime import date, datetime
from decimal import Decimal, InvalidOperation
from types import MappingProxyType

from ..tax_ledger.contracts import text
from .corporate_action_snapshot_loader import ActionDescriptor, CorporateActionSnapshot
from .corporate_actions import CorporateActionEvent
from .tax_binding import BindingScope, CashSourceFact

NAMESPACE = "cached_dividend_view_v1"
NATIVE_NAMESPACE = "source_native_dividend_view_v1"
IDENTITY = ("event_id", "source_row_id", "source_table", "source_version", "source_snapshot_hash", "instrument_id")
COMPONENTS = ("每股送股比例", "每股转增比例")
EXTRAS = (*COMPONENTS, "每股送转", "方案进度")


def _hash(value):
    if type(value) is not str or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
        raise ValueError("explicit lowercase SHA256 required")


@dataclass(frozen=True, slots=True)
class CachedDividendReference:
    file_sha256: str
    pointer: str
    event_id: str
    source_row_id: str
    source_table: str
    source_version: str
    source_snapshot_hash: str
    instrument_id: str
    payload_id: str | None = None
    role: str | None = None
    raw26_ref: "CachedRawEvidence | None" = None

    def __post_init__(self):
        _hash(self.file_sha256)
        _hash(self.source_snapshot_hash)
        if type(self.pointer) is not str or (self.pointer and not self.pointer.startswith("/")):
            raise ValueError("JSON pointer required")
        for name in IDENTITY:
            text(getattr(self, name), name)


@dataclass(frozen=True, slots=True)
class CachedCashEvidence:
    event_id: str
    implementation_confirmed: bool | None
    implementation_source: str | None
    known_asof: datetime | None
    availability_source: str | None


@dataclass(frozen=True, slots=True)
class CachedRawEvidence:
    file_sha256: str
    pointer: str
    source_row_id: str
    instrument_id: str
    columns_pointer: str | None = None
    columns_file_sha256: str | None = None
    source_namespace: str = "raw_dividend_json"
    payload_id: str | None = None
    role_pointer: str | None = None
    flags_pointer: str | None = None
    binary64_hex_pointer: str | None = None
    closed_eof_pointer: str | None = None


@dataclass(frozen=True, slots=True)
class CachedDividendView:
    snapshot: CorporateActionSnapshot
    facts: tuple[CashSourceFact, ...]
    view_bytes: bytes


@dataclass(frozen=True, slots=True)
class SourceNativeDividendReference:
    source_authority_uri: str
    raw26_ref: CachedRawEvidence

    def __post_init__(self):
        text(self.source_authority_uri, "source authority URI")
        if type(self.raw26_ref) is not CachedRawEvidence:
            raise ValueError("native source requires an explicit raw26 reference, not cached identities")


def _canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()


def _pairs(items):
    result = {}
    for key, value in items:
        if key in result:
            raise ValueError("duplicate JSON object key")
        result[key] = value
    return result


def _invalid_constant(_):
    raise ValueError("nonfinite JSON number")


def _select(document, pointer):
    if type(pointer) is not str or (pointer and not pointer.startswith("/")):
        raise ValueError("JSON pointer required")
    current = document
    for token in pointer.split("/")[1:] if pointer else ():
        key = token.replace("~1", "/").replace("~0", "~")
        if key.replace("~", "~0").replace("/", "~1") != token:
            raise ValueError("invalid JSON pointer escape")
        if isinstance(current, dict) and key in current:
            current = current[key]
        elif isinstance(current, list) and key.isascii() and key.isdecimal() and str(int(key)) == key and int(key) < len(current):
            current = current[int(key)]
        else:
            raise ValueError("JSON pointer does not identify a cached event")
    return current


def _pointer(document, pointer):
    result = _select(document, pointer)
    if type(result) is not dict:
        raise ValueError("cached event pointer must select an object")
    return result


def _number(value):
    if value is None:
        return None
    if type(value) not in (int, Decimal):
        raise ValueError("original JSON numeric token required; bool/string/float is not evidence")
    amount = Decimal(value)
    if not amount.is_finite() or amount < 0 or not math.isfinite(float(amount)):
        raise ValueError("invalid nonnegative cached amount")
    return amount


def _date(value):
    if value is None:
        return None
    if type(value) is not str:
        raise ValueError("ISO source date required")
    parsed = date.fromisoformat(value)
    if parsed.isoformat() != value:
        raise ValueError("noncanonical source date")
    return parsed


def _event(origin):
    names = {f.name for f in fields(CorporateActionEvent)}
    if set(origin) - names - set(EXTRAS) or any(type(origin.get(k)) is not str or not origin[k] for k in IDENTITY):
        raise ValueError("unknown cached schema or incomplete original identity")
    _hash(origin["source_snapshot_hash"])
    if origin.get("known_at_quality", "unknown") not in ("unknown", "date_only", "verified_timestamp"):
        raise ValueError("invalid original availability quality")
    if origin["source_table"] not in ("dividend", "right_issue"):
        raise ValueError("unsupported cached source table")
    values = {name: value for name, value in origin.items() if name in names}
    for name in ("record_date", "ex_date", "pay_date", "listing_date", "announced_date"):
        values[name] = _date(origin.get(name))
    for name in ("gross_cash_per_share", "share_ratio", "reference_price"):
        value = _number(origin.get(name))
        values[name] = None if value is None else float(value)
    known = origin.get("known_at")
    if known is not None:
        values["known_at"] = datetime.fromisoformat(known) if origin.get("known_at_quality") == "verified_timestamp" else _date(known)
    denominator = origin.get("ratio_denominator")
    if denominator is not None and (type(denominator) is not int or denominator <= 0):
        raise ValueError("invalid original share ratio denominator")
    return None if values["ex_date"] is None else CorporateActionEvent(**values)


def _encode(value):
    if type(value) is Decimal:
        return {"decimal": str(value)}
    if value is None or type(value) in (str, int, bool):
        return value
    raise ValueError("cached event fields must be scalar JSON values")


def _decode(value):
    if type(value) is dict and set(value) == {"decimal"} and type(value["decimal"]) is str:
        try:
            number = Decimal(value["decimal"])
        except InvalidOperation as error:
            raise ValueError("invalid encoded cached Decimal") from error
        if str(number) != value["decimal"]:
            raise ValueError("noncanonical cached Decimal")
        return number
    if value is None or type(value) in (str, int, bool):
        return value
    raise ValueError("invalid encoded cached scalar")


def _raw_key(row):
    identifier, code = row.get("id"), row.get("证券代码")
    if type(identifier) not in (int, str) or type(code) is not str or not code or not str(identifier):
        raise ValueError("raw evidence requires literal nonbool id and code")
    return str(identifier), code


def _raw_date(value):
    if value is None:
        return None
    text_value = str(value) if type(value) in (str, int) else ""
    if len(text_value) != 8 or not text_value.isascii() or not text_value.isdecimal():
        raise ValueError("raw source YYYYMMDD required")
    return date(int(text_value[:4]), int(text_value[4:6]), int(text_value[6:])).isoformat()


def _raw_rows(evidence):
    rows = []
    for item in evidence:
        required = {"file_sha256", "pointer", "bytes", "columns_pointer", "row", "source_table", "columns_file_sha256", "source_columns",
                    "source_namespace", "payload_id", "role_pointer", "flags_pointer", "binary64_hex_pointer",
                    "closed_eof_pointer", "role", "flags", "binary64_hex", "closed_eof", "raw_vendor_version"}
        if type(item) is not dict or set(item) != required or item["source_table"] != "dividend":
            raise ValueError("complete independent raw evidence identity required")
        _hash(item["file_sha256"])
        _hash(item["columns_file_sha256"])
        text(item["source_namespace"], "independent raw container namespace")
        if item["raw_vendor_version"] != "UNKNOWN_NOT_A_DB_COLUMN":
            raise ValueError("raw container metadata cannot invent a source vendor version")
        if (type(item["bytes"]) is not int or item["bytes"] <= 0 or type(item["pointer"]) is not str
                or type(item["row"]) is not dict or (item["columns_pointer"] is not None and type(item["columns_pointer"]) is not str)):
            raise ValueError("invalid raw byte/pointer evidence")
        row = {key: _decode(value) for key, value in item["row"].items()}
        if item["pointer"].startswith("/records/") and item["pointer"].endswith("/v") and item["closed_eof"] is not True:
            raise ValueError("raw chunk EOF evidence is not closed")
        if item["binary64_hex"] is not None:
            columns = item["source_columns"]
            if type(columns) is not list or any(type(c) is not str for c in columns) or len(set(columns)) != len(columns) or any(c not in row for c in columns):
                raise ValueError("binary64 evidence lacks its original source column positions")
            _verify_hex([row[c] for c in columns], item["binary64_hex"])
        rows.append(row)
    return rows


def _joined(origin, raw_evidence):
    effective, complete = dict(origin), False
    for name in (*COMPONENTS, "每股送转"):
        _number(origin.get(name))
    raw_rows = _raw_rows(raw_evidence)
    date_fields = (("股权登记日", "record_date"), ("除权除息日", "ex_date"), ("派息日", "pay_date"),
                   ("红股上市日", "listing_date"), ("公告日期", "announced_date"))
    raw_known = {}
    for row in raw_rows:
        if origin["source_table"] != "dividend" or _raw_key(row) != (origin["source_row_id"], origin["instrument_id"]):
            raise ValueError("raw/cached id-code join mismatch")
        for source, target in date_fields:
            value = _raw_date(row.get(source))
            if value is not None and effective.get(target) is not None and value != effective[target]:
                raise ValueError("raw/cached stage or announcement date conflict")
            if value is not None:
                effective[target] = value
        for source, target in (("每股派息税前", "gross_cash_per_share"), ("每股送转", "share_ratio"),
                               *((name, name) for name in COMPONENTS)):
            value, prior = _number(row.get(source)), _number(effective.get(target))
            if value is not None and source in raw_known and raw_known[source] != value:
                raise ValueError("independent raw economics conflict")
            if value is not None:
                raw_known[source] = value
            if value is not None and prior is not None and value != prior:
                if target != "share_ratio" or not _normalized_ratio_matches(origin, value, prior):
                    raise ValueError("raw/cached or duplicate raw economics conflict")
            if prior is None and value is not None:
                effective[target] = value
            if source == "每股送转" and value is not None:
                original_total = _number(effective.get("每股送转"))
                if original_total is not None and original_total != value:
                    raise ValueError("raw total conflicts with cached total evidence")
                effective["每股送转"] = value
        progress = row.get("方案进度")
        if progress is not None:
            if effective.get("方案进度") is not None and effective["方案进度"] != progress:
                raise ValueError("raw implementation progress conflict")
            effective["方案进度"] = progress
        complete |= ("每股送转" in row and _number(row["每股送转"]) == 0 and all(
            name in row and (_number(row[name]) is None or _number(row[name]) == 0) for name in COMPONENTS))
    return effective, complete


def _raw_amount(evidence, field):
    values = [_number(row.get(field)) for row in _raw_rows(evidence)]
    known = [value for value in values if value is not None]
    if known and any(value != known[0] for value in known):
        raise ValueError("independent raw amount conflict")
    return known[0] if known else None


def _normalized_ratio_matches(origin, raw, normalized):
    if raw == normalized:
        return True
    if (origin["source_version"] == "walkforward_raw_validated_v2" and origin.get("rounding_rule") == "round_0.01"
            and origin.get("ratio_denominator") == 1 and raw > 0):
        # Mechanical comparison to this producer's _quantize_ratio; never replace raw T.
        steps = int(float(raw) / .01 + .5)
        expected = None if steps <= 0 else Decimal(str(round(steps * .01, 2)))
        return normalized == expected
    return False


def _row(origin, references, raw_evidence=()):
    _event(origin)
    effective, raw_complete = _joined(origin, raw_evidence)
    total = _raw_amount(raw_evidence, "每股送转")
    normalized = _number(effective.get("share_ratio"))
    if total is not None and normalized is not None and not _normalized_ratio_matches(origin, total, normalized):
        raise ValueError("original total and normalized share ratio conflict")
    parts = {name: _raw_amount(raw_evidence, name) for name in COMPONENTS}
    if any(_number(effective.get(name)) for name in COMPONENTS):
        raw_complete = False
    zero_rule = raw_complete and total == 0 and all(value is None or value == 0 for value in parts.values())
    refs = []
    for ref in references:
        if type(ref) is not dict or set(ref) != {"file_sha256", "pointer", "bytes", "payload_id", "role"}:
            raise ValueError("complete original file/pointer evidence required")
        _hash(ref["file_sha256"])
        if type(ref["bytes"]) is not int or ref["bytes"] <= 0 or type(ref["pointer"]) is not str or (ref["pointer"] and not ref["pointer"].startswith("/")):
            raise ValueError("invalid original byte count or pointer")
        refs.append(dict(ref))
    refs.sort(key=_citation_key)
    if not refs or len({_citation_key(r) for r in refs}) != len(refs):
        raise ValueError("nonempty unique canonical references required")
    def amount(value):
        return None if value is None else 0 if value == 0 else str(value)
    row = {"_consumer_namespace": NAMESPACE, "row_identity_kind": "consumer_canonical_row_sha256",
           "origin": {key: _encode(value) for key, value in origin.items()}, "references": refs,
           "raw_evidence": list(raw_evidence),
           "id": origin["source_row_id"], "证券代码": origin["instrument_id"],
           "每股派息税前": amount(_raw_amount(raw_evidence, "每股派息税前")), "每股送转": amount(total),
           "方案进度": _encode(effective.get("方案进度")),
           "share_action_rule": "aggregate_total_zero_no_share_action" if zero_rule else None}
    row.update({key: amount(value) for key, value in parts.items()})
    for source, target in (("record_date", "股权登记日"), ("ex_date", "除权除息日"), ("pay_date", "派息日"),
                           ("listing_date", "红股上市日"), ("announced_date", "公告日期")):
        value = _date(effective.get(source))
        row[target] = None if value is None else int(value.strftime("%Y%m%d"))
    return {**row, "_row_hash": hashlib.sha256(_canonical(row)).hexdigest()}


def _citation_key(ref):
    for name in ("payload_id", "role"):
        if ref[name] is not None:
            text(ref[name], name)
    return ref["file_sha256"], ref["pointer"], ref["payload_id"] or "", ref["role"] or ""


def _metadata(value):
    if type(value) is list:
        return [_metadata(item) for item in value]
    if type(value) is dict:
        return {key: _metadata(item) for key, item in value.items()}
    return _encode(value)


def _verify_hex(values, hex_values):
    if type(hex_values) is not dict or values is None:
        raise ValueError("binary64 evidence requires a vector-relative index mapping")
    for index, original_hex in hex_values.items():
        if type(index) is not str or not index.isascii() or not index.isdecimal() or str(int(index)) != index or int(index) >= len(values):
            raise ValueError("binary64 index is not relative to the raw vector")
        value = values[int(index)]
        if type(value) is not Decimal or not value.is_finite() or not math.isfinite(float(value)) or float(value).hex() != original_hex:
            raise ValueError("binary64 source annotation conflicts or annotates a non-REAL JSON value")


def _raw_detail(documents, sizes, evidence):
    _hash(evidence.file_sha256)
    text(evidence.source_namespace, "independent raw container namespace")
    if evidence.file_sha256 not in documents:
        raise ValueError("raw evidence lacks pinned JSON bytes")
    document = documents[evidence.file_sha256]
    selected = _select(document, evidence.pointer)
    tokens = evidence.pointer.split("/")
    is_chunk = len(tokens) == 4 and tokens[1] == "records" and tokens[3] == "v"
    is_old = len(tokens) == 5 and tokens[1:4] == ["results", "CA_exact_rows", "rows"]
    if not (is_chunk or is_old):
        raise ValueError("raw evidence must use an accepted SQL_PARTIAL or closed chunk vector shape")
    if is_old and (evidence.columns_pointer != "/results/CA_exact_rows/columns" or any(
        getattr(evidence, label + "_pointer") is not None for label in ("role", "flags", "binary64_hex", "closed_eof"))):
        raise ValueError("old SQL_PARTIAL keeps its original columns and has no fabricated per-row metadata")
    if is_chunk and evidence.columns_pointer not in ("/source_columns", "/columns"):
        raise ValueError("raw26 requires COLUMNS.source_columns or REQUEST.columns")
    columns_sha = evidence.columns_file_sha256 or evidence.file_sha256
    _hash(columns_sha)
    if is_old and columns_sha != evidence.file_sha256:
        raise ValueError("old SQL_PARTIAL uses its own actual column header")
    if type(selected) is list:
        if evidence.columns_pointer is None or columns_sha not in documents:
            raise ValueError("raw array requires its independently pinned column header")
        columns = _select(documents[columns_sha], evidence.columns_pointer)
        if type(columns) is not list or any(type(c) is not str for c in columns) or len(set(columns)) != len(columns) or len(columns) != len(selected):
            raise ValueError("raw row/header schema mismatch")
        if is_chunk and (len(columns) != 26 or any(columns[i] != name for i, name in {
            0: "id", 1: "证券代码", 2: "方案进度", 3: "每股送转", 4: "每股派息税前", 6: "股权登记日", 7: "除权除息日",
            8: "派息日", 14: "公告日期", 19: "红股上市日", 20: "每股转增比例", 22: "每股送股比例", 25: "记录类型"}.items())):
            raise ValueError("new raw26 must use source columns, not protocol columns")
        values, row = selected, dict(zip(columns, selected, strict=True))
    else:
        raise ValueError("raw evidence must identify the actual source vector")
    extras = {}
    for label in ("role", "flags", "binary64_hex", "closed_eof"):
        pointer = getattr(evidence, label + "_pointer")
        extras[label] = None if pointer is None else _select(document, pointer)
    if is_chunk and (extras["closed_eof"] is not True or any(getattr(evidence, name + "_pointer") is None for name in ("role", "flags", "binary64_hex"))):
        raise ValueError("raw chunk requires closed EOF and original role/flags/hex pointers")
    if is_chunk and any(getattr(evidence, name + "_pointer") != evidence.pointer[:-1] + name for name in ("role", "flags", "binary64_hex")):
        raise ValueError("raw26 role/flags/hex pointers must belong to the same vector record")
    if evidence.binary64_hex_pointer is not None:
        _verify_hex(values, extras["binary64_hex"])
    key = _raw_key(row)
    if key != (evidence.source_row_id, evidence.instrument_id):
        raise ValueError("raw reference id/code differs from selected source row")
    record = {"file_sha256": evidence.file_sha256, "pointer": evidence.pointer, "bytes": sizes[evidence.file_sha256],
        "columns_pointer": evidence.columns_pointer, "columns_file_sha256": columns_sha, "source_table": "dividend",
        "source_columns": columns if values is not None else None,
        "source_namespace": evidence.source_namespace, "payload_id": evidence.payload_id,
        "raw_vendor_version": "UNKNOWN_NOT_A_DB_COLUMN", "row": {key: _encode(value) for key, value in row.items()},
        **{label + "_pointer": getattr(evidence, label + "_pointer") for label in extras},
        **{label: _metadata(value) for label, value in extras.items()}}
    return key, record


def descriptor_from_cached_row(row, *, table, file_sha256):
    """Rebuild only this namespace; original payload authenticity is checked at construction."""
    _hash(file_sha256)
    if row.get("_consumer_namespace") != NAMESPACE or type(row.get("origin")) is not dict:
        raise ValueError("explicit cached dividend view namespace required")
    origin = {key: _decode(value) for key, value in row["origin"].items()}
    raw_evidence = row.get("raw_evidence", ())
    expected = _row(origin, row.get("references", ()), raw_evidence)
    if _canonical(dict(row)) != _canonical(expected) or table != origin["source_table"]:
        raise ValueError("cached consumer row identity/economics mismatch")
    effective, _ = _joined(origin, raw_evidence)
    event, unknown = _event(effective), ["implementation_not_certified", "known_at_unknown"]
    if any(row.get("记录类型") == "touch" for row in _raw_rows(raw_evidence)):
        unknown.append("raw_touch_not_dividend")
    if event is None:
        unknown.append("ex_date_missing")
    if effective.get("gross_cash_per_share") is None:
        unknown.append("cash_amount_unknown")
    if _number(effective.get("gross_cash_per_share")):
        unknown.append("cash_tax_unknown")
        raw_rows = _raw_rows(raw_evidence)
        required_dates = ("股权登记日", "除权除息日", "派息日")
        if effective.get("known_at_quality", "unknown") != "verified_timestamp":
            required_dates = (*required_dates, "公告日期")
        if any(not any(row.get(name) is not None for row in raw_rows) for name in required_dates):
            unknown.append("raw_cash_stage_evidence_missing")
    if any(_number(effective.get(k)) for k in ("share_ratio", "每股送转", *COMPONENTS)):
        unknown.extend(("share_tax_unknown", "fractional_rule_unknown"))
    if table == "right_issue":
        unknown.append("rights_no_subscription_coverage_unknown")
    if effective.get("方案进度") is not None and str(effective["方案进度"]) != "3":
        unknown.append("raw_implementation_not_confirmed")
    return ActionDescriptor(origin["event_id"], origin["instrument_id"], table, file_sha256, MappingProxyType(expected),
                            expected["方案进度"], _date(effective.get("record_date")), event, tuple(unknown))


def build_cached_dividend_view(
    pinned_payloads: Mapping[str, bytes], references: Sequence[CachedDividendReference], *,
    scope: BindingScope, source_evidence: Sequence[CachedCashEvidence] = (),
    raw_evidence: Sequence[CachedRawEvidence] = (),
) -> CachedDividendView:
    """Construct a derived view from exact pinned JSON bytes; never open any source."""
    if type(scope) is not BindingScope:
        raise ValueError("exact frozen scope required")
    documents, sizes = {}, {}
    for sha, raw in pinned_payloads.items():
        _hash(sha)
        if type(raw) is not bytes or hashlib.sha256(raw).hexdigest() != sha:
            raise ValueError("cached original file SHA256 mismatch")
        documents[sha] = json.loads(raw, parse_float=Decimal, parse_constant=_invalid_constant, object_pairs_hook=_pairs)
        sizes[sha] = len(raw)
    refs = tuple(references)
    if any(type(ref) is not CachedDividendReference for ref in refs):
        raise ValueError("explicit original identity references required")
    grouped, row_keys = {}, {}
    for ref in sorted(refs, key=lambda r: (r.file_sha256, r.pointer, r.payload_id or "", r.role or "")):
        ref.__post_init__()
        if ref.file_sha256 not in documents:
            raise ValueError("reference lacks its pinned original payload")
        origin = _pointer(documents[ref.file_sha256], ref.pointer)
        if tuple(origin.get(name) for name in IDENTITY) != tuple(getattr(ref, name) for name in IDENTITY):
            raise ValueError("cached original event/row/table/version/snapshot/code identity mismatch")
        citation = {"file_sha256": ref.file_sha256, "pointer": ref.pointer, "bytes": sizes[ref.file_sha256],
                    "payload_id": ref.payload_id, "role": ref.role}
        _row(origin, (citation,))
        row_key = (ref.source_table, ref.source_row_id, ref.instrument_id)
        if row_key in row_keys and row_keys[row_key] != ref.event_id:
            raise ValueError("same original row cannot produce two executable event identities")
        row_keys[row_key] = ref.event_id
        previous = grouped.get(ref.event_id)
        if previous is None:
            grouped[ref.event_id] = origin, {_citation_key(citation): citation}
        else:
            if previous[0] != origin:
                raise ValueError("conflicting original event version, identity or economics; cannot choose a duplicate")
            previous[1][_citation_key(citation)] = citation
    raw_by_event = {key: {} for key in grouped}
    raw_evidence = (*raw_evidence, *(ref.raw26_ref for ref in refs if ref.raw26_ref is not None))
    for evidence in raw_evidence:
        if type(evidence) is not CachedRawEvidence:
            raise ValueError("explicit independent raw evidence reference required")
        key, record = _raw_detail(documents, sizes, evidence)
        event_id = row_keys.get(("dividend", *key))
        if event_id is None:
            raise ValueError("raw evidence does not match a cached original row")
        key = (evidence.file_sha256, evidence.pointer, record["columns_file_sha256"], evidence.columns_pointer or "")
        prior = raw_by_event[event_id].get(key)
        if prior is not None and prior != record:
            raise ValueError("same raw reference cannot choose conflicting metadata")
        raw_by_event[event_id][key] = record
    claims = {}
    for evidence in source_evidence:
        if type(evidence) is not CachedCashEvidence or evidence.event_id in claims or evidence.event_id not in grouped:
            raise ValueError("duplicate, invalid or unmatched source evidence")
        claims[evidence.event_id] = evidence
    rows = [_row(origin, tuple(citations.values()), tuple(value for _, value in sorted(raw_by_event[key].items())))
            for key, (origin, citations) in sorted(grouped.items())]
    encoded = _canonical(rows)
    view_sha = hashlib.sha256(encoded).hexdigest()
    descriptors = tuple(descriptor_from_cached_row(row, table=row["origin"]["source_table"], file_sha256=view_sha) for row in rows)
    facts = []
    for item in descriptors:
        origin, citations = grouped[item.event_id]
        cash = _raw_amount(item.raw_row["raw_evidence"], "每股派息税前")
        evidence = claims.get(item.event_id)
        gross_source = None if cash is None else json.dumps({
            "kind": "cached_json_numeric_lexeme", "namespace": NAMESPACE, "field": "每股派息税前",
            "references": sorted(citations.values(), key=_citation_key),
            "source_snapshot_hash": origin["source_snapshot_hash"], "claim": "original pinned JSON number, not SQL pre-storage Decimal",
            "raw_evidence": item.raw_row["raw_evidence"],
        }, sort_keys=True)
        facts.append(CashSourceFact(scope, item.event_id, item.instrument_id, item.source_table, view_sha, item.raw_row["_row_hash"],
            cash, gross_source, None if evidence is None else evidence.implementation_confirmed,
            None if evidence is None else evidence.implementation_source, None if evidence is None else evidence.known_asof,
            None if evidence is None else evidence.availability_source))
    metadata = {"source_namespace": NAMESPACE, "view_file_sha256": view_sha, "row_identity_kind": "consumer_canonical_row_sha256",
                "original_payloads": [{"sha256": sha, "bytes": sizes[sha]} for sha in sorted(
                    {r.file_sha256 for r in refs} | {r.file_sha256 for r in raw_evidence}
                    | {r.columns_file_sha256 for r in raw_evidence if r.columns_file_sha256 is not None})],
                "source_completeness": "not_asserted_by_view"}
    snapshot = CorporateActionSnapshot(descriptors, MappingProxyType({NAMESPACE + ".json": view_sha}),
        hashlib.sha256(_canonical(metadata)).hexdigest(), MappingProxyType(metadata))
    return CachedDividendView(snapshot, tuple(facts), encoded)


def _native_row(authority, evidence):
    text(authority, "source authority URI")
    records = _raw_rows(evidence)
    if not records or len({_raw_key(row) for row in records}) != 1:
        raise ValueError("native evidence must identify one original id/code")
    for name in set().union(*(set(raw) for raw in records)):
        known = [raw[name] for raw in records if raw.get(name) is not None]
        if known and any(type(value) is not type(known[0]) or value != known[0] for value in known):
            raise ValueError("conflicting native raw26 typed source data")
    identifier, code = _raw_key(records[0])
    event_id = f"source-native-dividend-v1:{identifier}:{code}"
    row = {"_consumer_namespace": NATIVE_NAMESPACE, "row_identity_kind": "consumer_canonical_row_sha256",
           "source_snapshot_hash_kind": "consumer_view_sha256", "source_authority_uri": authority,
           "source_table": "dividend", "source_version": NATIVE_NAMESPACE, "id": identifier, "证券代码": code,
           "event_id": event_id, "raw_evidence": list(evidence)}
    for name in ("每股派息税前", "每股送转", *COMPONENTS):
        amount = _raw_amount(evidence, name)
        row[name] = None if amount is None else 0 if amount == 0 else str(amount)
    for name in ("股权登记日", "除权除息日", "派息日", "红股上市日", "公告日期"):
        dates = {_raw_date(raw.get(name)) for raw in records if raw.get(name) is not None}
        if len(dates) > 1:
            raise ValueError("native raw date conflict")
        value = next(iter(dates), None)
        row[name] = None if value is None else int(value.replace("-", ""))
    progress = [raw["方案进度"] for raw in records if raw.get("方案进度") is not None]
    if progress and any(value != progress[0] for value in progress):
        raise ValueError("native implementation progress conflict")
    row["方案进度"] = None if not progress else _encode(progress[0])
    total, cash = _raw_amount(evidence, "每股送转"), _raw_amount(evidence, "每股派息税前")
    complete = any(raw.get("每股送转") is not None and _number(raw["每股送转"]) == 0 and all(
        name in raw and (_number(raw[name]) is None or _number(raw[name]) == 0) for name in COMPONENTS) for raw in records)
    zero = complete and total == 0 and all(_raw_amount(evidence, name) in (None, 0) for name in COMPONENTS)
    row["share_action_rule"] = "aggregate_total_zero_no_share_action" if zero else None
    unknown = ["implementation_not_certified", "known_at_unknown"]
    if cash is None:
        unknown.append("cash_amount_unknown")
    elif cash:
        unknown.append("cash_tax_unknown")
        if any(row[name] is None for name in ("股权登记日", "除权除息日", "派息日", "公告日期")):
            unknown.append("raw_cash_stage_evidence_missing")
    if total or any(_raw_amount(evidence, name) for name in COMPONENTS):
        unknown.extend(("share_tax_unknown", "fractional_rule_unknown"))
    if progress and str(progress[0]) != "3":
        unknown.append("raw_implementation_not_confirmed")
    if any(raw.get("记录类型") == "touch" for raw in records):
        unknown.append("raw_touch_not_dividend")
    if row["除权除息日"] is None:
        unknown.append("ex_date_missing")
    row["unknown"] = sorted(unknown)
    return {**row, "_row_hash": hashlib.sha256(_canonical(row)).hexdigest()}


def descriptor_from_source_native_row(row, *, table, file_sha256):
    _hash(file_sha256)
    if row.get("_consumer_namespace") != NATIVE_NAMESPACE or table != "dividend":
        raise ValueError("explicit source-native dividend namespace required")
    expected = _native_row(row.get("source_authority_uri"), row.get("raw_evidence", ()))
    if _canonical(dict(row)) != _canonical(expected):
        raise ValueError("native canonical row identity/economics mismatch")
    def on(name):
        value = expected[name]
        return None if value is None else _raw_date(value)
    ex = on("除权除息日")
    cash = _raw_amount(row["raw_evidence"], "每股派息税前")
    total = _raw_amount(row["raw_evidence"], "每股送转")
    event = None if ex is None else CorporateActionEvent(
        expected["event_id"], expected["证券代码"], "capitalization" if total else "cash_dividend",
        "dividend", expected["id"], file_sha256, NATIVE_NAMESPACE, ex_date=date.fromisoformat(ex),
        record_date=None if on("股权登记日") is None else date.fromisoformat(on("股权登记日")),
        pay_date=None if on("派息日") is None else date.fromisoformat(on("派息日")),
        listing_date=None if on("红股上市日") is None else date.fromisoformat(on("红股上市日")),
        announced_date=None if on("公告日期") is None else date.fromisoformat(on("公告日期")),
        gross_cash_per_share=None if cash is None else float(cash), share_ratio=None if total is None else float(total))
    return ActionDescriptor(expected["event_id"], expected["证券代码"], "dividend", file_sha256, MappingProxyType(expected),
        expected["方案进度"], None if on("股权登记日") is None else date.fromisoformat(on("股权登记日")), event, tuple(expected["unknown"]))


def build_source_native_dividend_view(
    pinned_payloads: Mapping[str, bytes], references: Sequence[SourceNativeDividendReference], *,
    scope: BindingScope, source_evidence: Sequence[CachedCashEvidence] = (),
) -> CachedDividendView:
    """Raw-only consumer identities; no cached or exporter identity is manufactured."""
    if type(scope) is not BindingScope:
        raise ValueError("exact frozen scope required")
    documents, sizes = {}, {}
    for sha, raw in pinned_payloads.items():
        _hash(sha)
        if type(raw) is not bytes or hashlib.sha256(raw).hexdigest() != sha:
            raise ValueError("native raw payload SHA256 mismatch")
        documents[sha] = json.loads(raw, parse_float=Decimal, parse_constant=_invalid_constant, object_pairs_hook=_pairs)
        sizes[sha] = len(raw)
    grouped = {}
    for ref in references:
        if type(ref) is not SourceNativeDividendReference:
            raise ValueError("exact source-native reference required")
        ref.__post_init__()
        raw_ref = ref.raw26_ref
        if not (raw_ref.pointer.startswith("/records/") and raw_ref.pointer.endswith("/v")):
            raise ValueError("native source requires the closed raw26 chunk shape")
        if any(getattr(raw_ref, name) is None for name in ("columns_pointer", "columns_file_sha256", "role_pointer",
                "flags_pointer", "binary64_hex_pointer", "closed_eof_pointer")):
            raise ValueError("native source requires every explicit raw26 evidence reference")
        key, record = _raw_detail(documents, sizes, raw_ref)
        event_id = f"source-native-dividend-v1:{key[0]}:{key[1]}"
        previous = grouped.get(event_id)
        if previous is None:
            previous = (ref.source_authority_uri, {})
            grouped[event_id] = previous
        if previous[0] != ref.source_authority_uri:
            raise ValueError("conflicting authorities for the same native event identity")
        identity = (raw_ref.file_sha256, raw_ref.pointer, record["columns_file_sha256"], raw_ref.columns_pointer or "")
        if identity in previous[1] and previous[1][identity] != record:
            raise ValueError("conflicting native raw reference metadata")
        previous[1][identity] = record
    rows = [_native_row(authority, tuple(record for _, record in sorted(records.items())))
            for _, (authority, records) in sorted(grouped.items())]
    encoded = _canonical(rows)
    view_sha = hashlib.sha256(encoded).hexdigest()
    descriptors = tuple(descriptor_from_source_native_row(row, table="dividend", file_sha256=view_sha) for row in rows)
    claims = {}
    for evidence in source_evidence:
        if type(evidence) is not CachedCashEvidence or evidence.event_id in claims or evidence.event_id not in grouped:
            raise ValueError("duplicate, invalid or unmatched native source evidence")
        claims[evidence.event_id] = evidence
    facts = []
    for item in descriptors:
        cash = _raw_amount(item.raw_row["raw_evidence"], "每股派息税前")
        evidence = claims.get(item.event_id)
        source = None if cash is None else json.dumps({"kind": "cached_json_numeric_lexeme", "namespace": NATIVE_NAMESPACE,
            "source_authority_uri": item.raw_row["source_authority_uri"], "field": "每股派息税前",
            "raw_evidence": item.raw_row["raw_evidence"], "source_snapshot_hash_kind": "consumer_view_sha256",
            "claim": "pinned raw JSON tokens; raw vendor version UNKNOWN_NOT_A_DB_COLUMN"}, sort_keys=True)
        facts.append(CashSourceFact(scope, item.event_id, item.instrument_id, "dividend", view_sha, item.raw_row["_row_hash"],
            cash, source, None if evidence is None else evidence.implementation_confirmed,
            None if evidence is None else evidence.implementation_source, None if evidence is None else evidence.known_asof,
            None if evidence is None else evidence.availability_source))
    metadata = {"source_namespace": NATIVE_NAMESPACE, "source_snapshot_hash_kind": "consumer_view_sha256",
                "view_file_sha256": view_sha, "source_completeness": "not_asserted_by_view",
                "original_payloads": [{"sha256": sha, "bytes": sizes[sha]} for sha in sorted(documents)]}
    snapshot = CorporateActionSnapshot(descriptors, MappingProxyType({NATIVE_NAMESPACE + ".json": view_sha}),
        hashlib.sha256(_canonical(metadata)).hexdigest(), MappingProxyType(metadata))
    return CachedDividendView(snapshot, tuple(facts), encoded)
