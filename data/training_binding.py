"""Synthetic, in-memory sample metadata binding; never real training readiness.

Only normal same-process supported API use is covered. No source/PIT certificate,
filesystem protection, feature tensor lock, trainer consumption or resume claim.

Index metadata: codes is a unique tuple of strings. offsets (length C+1) and
n_per_code partition flat dates/source_rows/context/eligible arrays by code.
window_code_ids/window_starts contain code ids and code-local input starts.
Integer arrays require little-endian int64, dates datetime64[D], masks bool;
all arrays require one-dimensional C layout. No implicit dtype conversion occurs.
mapping_source and eligibility_source are EvidenceRef or missing/None.

Contributor metadata independently enumerates candidate_code_ids and local
candidate_label_positions, with a valid mask, universe_source and validity_source.
Every source-calendar code/day at a sample label date must occur exactly once
in that candidate domain, including codes with no training windows. The valid
subset must equal declared_code_ids/declared_label_dates. References describe
only supplied synthetic evidence; verified is a caller assertion, never a source
verification performed here. Only cap_policy='all', sort_policy='code,date' apply.
Missing evidence produces UNKNOWN, contradictions FAIL, complete metadata PASS.
Examples in attestations are capped at 16 per category; counts retain totals.

BindingSpec/sample_binding_v1 remains training-only. BindingSpecV2 requires
sample_binding_v2 plus immutable SplitBounds and an explicit consumer expected_role.
train_start/end always identify the supervised training protocol; v2 label/endpoint
audit uses split_bounds. Training bounds stay within that protocol, validation
labels start after train_end, and endpoint_cutoff cannot exceed label_end. Context
may precede the split as input but never supplies a sample label. label_end is an
allowed upper bound, not a promise of tail-label coverage or future-row borrowing.
"""
from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from datetime import date
from typing import Any

import numpy as np
from numpy.typing import NDArray

Array = NDArray[Any]


@dataclass(frozen=True)
class EvidenceRef:
    name: str
    path: str
    digest: str
    verification: str


@dataclass(frozen=True)
class BindingSpec:
    schema: str
    run_id: str
    role: str
    source: EvidenceRef | None
    dependencies: tuple[EvidenceRef, ...]
    config_digest: str
    generation_ref: str
    generation_digest: str
    seq_len: int
    horizon: int
    label_mode: str
    train_start: str
    train_end: str
    feature_cols: tuple[str, ...]
    filter_ref: EvidenceRef | None
    sort_policy: str
    cap_policy: str


@dataclass(frozen=True)
class SplitBounds:
    label_start: str
    label_end: str
    endpoint_cutoff: str


@dataclass(frozen=True, kw_only=True)
class BindingSpecV2(BindingSpec):
    """Explicit split scope; train_start/end retain supervised-protocol meaning."""
    split_bounds: SplitBounds


@dataclass(frozen=True)
class FrozenArray:
    """Owned bytes; returned numpy views cannot enable writing."""
    dtype: str
    shape: tuple[int, ...]
    data: bytes

    def view(self) -> Array:
        return np.frombuffer(self.data, dtype=self.dtype).reshape(self.shape)


@dataclass(frozen=True)
class FrozenMetadata:
    codes: tuple[str, ...] = ()
    arrays: tuple[tuple[str, FrozenArray], ...] = ()
    refs: tuple[tuple[str, EvidenceRef | None], ...] = ()

    def get(self, name: str) -> Array | None:
        for key, array in self.arrays:
            if key == name:
                return array.view()
        return None


@dataclass(frozen=True, eq=False)
class FrozenSampleBundle:
    spec: BindingSpec
    index: FrozenMetadata
    contributors: FrozenMetadata
    digest: str


def _digest(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=True, allow_nan=False).encode()).hexdigest()


@dataclass(frozen=True)
class Attestation:
    sample_count: int
    label_min: str | None
    label_max: str | None
    max_endpoint: str | None
    failures: tuple[str, ...]
    missing: tuple[str, ...]
    checked_contributors: int
    failure_count: int
    missing_count: int


@dataclass(frozen=True)
class Manifest:
    bundle_digest: str
    spec_digest: str
    generation_digest: str
    index_order_digest: str
    index_set_digest: str
    contributor_digest: str


@dataclass(frozen=True, kw_only=True)
class ManifestV2(Manifest):
    schema: str
    role: str
    split_bounds: SplitBounds


@dataclass(frozen=True)
class _ProducerAssociation:
    """Private capture retained across public product-field replacements.

    This is an in-process association, not a credential or anti-forgery system.
    Public dataclass fields remain untrusted; only prepare_binding creates captures.
    """
    bundle: FrozenSampleBundle


@dataclass(frozen=True)
class ProductionResult:
    manifest: Manifest
    attestation: Attestation
    status: str
    reasons: tuple[str, ...]
    producer_bundle: FrozenSampleBundle = field(repr=False)
    _association: _ProducerAssociation = field(repr=False, compare=False)


@dataclass(frozen=True)
class Sample:
    code: str
    start: int
    label_position: int
    base_position: int
    end_position: int
    label_date: str
    base_date: str
    end_date: str
    source_rows: tuple[int, ...]


@dataclass(frozen=True)
class BoundConsumer:
    bundle: FrozenSampleBundle

    def sample(self, i: int) -> Sample:
        if type(i) is not int:
            raise TypeError("sample index must be a Python int")
        starts = self.bundle.index.get("window_starts")
        assert starts is not None
        if i < 0 or i >= len(starts):
            raise IndexError("sample index out of range")
        return _sample_record(self.bundle, i)


@dataclass(frozen=True)
class Receipt:
    bundle_digest: str
    generation_digest: str
    meaning: str = "binding_established"


@dataclass(frozen=True, kw_only=True)
class ReceiptV2(Receipt):
    schema: str
    role: str
    split_bounds: SplitBounds


@dataclass(frozen=True)
class BindingResult:
    bound: BoundConsumer | None
    receipt: Receipt | None
    status: str
    reasons: tuple[str, ...]


_INDEX_DTYPES = {
    "offsets": "<i8", "n_per_code": "<i8", "dates": "<M8[D]", "source_rows": "<i8",
    "context": "|b1", "eligible": "|b1", "window_code_ids": "<i8", "window_starts": "<i8",
}
_CONTRIB_DTYPES = {
    "candidate_code_ids": "<i8", "candidate_label_positions": "<i8", "valid": "|b1",
    "declared_code_ids": "<i8", "declared_label_dates": "<M8[D]",
}


def _ref(ref: object) -> EvidenceRef | None:
    if ref is None:
        return None
    if type(ref) is not EvidenceRef:
        raise TypeError("evidence must be EvidenceRef or None")
    if any(type(v) is not str for v in (ref.name, ref.path, ref.digest, ref.verification)):
        raise TypeError("evidence fields must be strings")
    if not ref.name or not ref.path or _implicit(ref.path):
        raise ValueError("evidence must name an explicit reference")
    if not re.fullmatch(r"[0-9a-f]{64}", ref.digest):
        raise ValueError("evidence digest must be lowercase SHA256")
    if ref.verification not in ("verified", "declared", "unknown", "conflict"):
        raise ValueError("unknown verification level")
    return ref


def _implicit(value: str) -> bool:
    return bool(re.search(r"[*?\[\]]|(?:^|[^a-z0-9])latest(?:$|[^a-z0-9])", value, re.IGNORECASE))


def _validate_spec(spec: BindingSpec) -> None:
    if type(spec) not in (BindingSpec, BindingSpecV2):
        raise TypeError("spec must be BindingSpec or BindingSpecV2")
    string_fields = ("schema", "run_id", "role", "config_digest", "generation_ref",
                     "generation_digest", "label_mode", "train_start", "train_end",
                     "sort_policy", "cap_policy")
    for name in string_fields:
        if type(getattr(spec, name)) is not str or not getattr(spec, name):
            raise TypeError(f"{name} must be a nonempty string")
    expected_schema = "sample_binding_v2" if type(spec) is BindingSpecV2 else "sample_binding_v1"
    if spec.schema != expected_schema:
        raise ValueError("unsupported binding schema")
    if type(spec.seq_len) is not int or type(spec.horizon) is not int:
        raise TypeError("sequence length and horizon must be Python integers")
    if spec.seq_len != 60 or spec.horizon != 10 or spec.label_mode != "excess":
        raise ValueError("only seq60/horizon10/excess is supported")
    if _implicit(spec.generation_ref):
        raise ValueError("generation must be explicit; latest and glob are forbidden")
    for value in (spec.config_digest, spec.generation_digest):
        if not re.fullmatch(r"[0-9a-f]{64}", value):
            raise ValueError("config and generation require SHA256")
    for value in (spec.train_start, spec.train_end):
        if date.fromisoformat(value).isoformat() != value:
            raise ValueError("dates must use YYYY-MM-DD")
    if spec.train_start > spec.train_end:
        raise ValueError("inverted training window")
    if type(spec.feature_cols) is not tuple or not spec.feature_cols:
        raise TypeError("feature_cols must be a nonempty tuple")
    if any(type(x) is not str or not x for x in spec.feature_cols):
        raise TypeError("feature columns must be nonempty strings")
    if len(set(spec.feature_cols)) != len(spec.feature_cols):
        raise ValueError("duplicate feature columns")
    if type(spec.dependencies) is not tuple:
        raise TypeError("dependencies must be a tuple")
    _ref(spec.source)
    _ref(spec.filter_ref)
    for ref in spec.dependencies:
        _ref(ref)
    if type(spec) is BindingSpecV2:
        if type(spec.split_bounds) is not SplitBounds:
            raise TypeError("v2 split_bounds must be immutable SplitBounds")
        for value in (spec.split_bounds.label_start, spec.split_bounds.label_end, spec.split_bounds.endpoint_cutoff):
            if type(value) is not str:
                raise TypeError("split bounds must be YYYY-MM-DD strings")
            if date.fromisoformat(value).isoformat() != value:
                raise ValueError("split bounds must use YYYY-MM-DD")


def _bounds_for(spec: BindingSpec) -> SplitBounds:
    if type(spec) is BindingSpecV2:
        return spec.split_bounds
    return SplitBounds(spec.train_start, spec.train_end, spec.train_end)


def _freeze_metadata(metadata: Mapping[str, object], index: bool) -> FrozenMetadata:
    dtypes = _INDEX_DTYPES if index else _CONTRIB_DTYPES
    ref_names = ("mapping_source", "eligibility_source") if index else ("universe_source", "validity_source")
    allowed = set(dtypes) | set(ref_names) | ({"codes"} if index else set())
    if set(metadata) - allowed:
        raise ValueError("unknown metadata fields")
    codes = metadata.get("codes", ())
    if type(codes) is not tuple or any(type(c) is not str or not c for c in codes):
        raise TypeError("codes must be a tuple of nonempty strings")
    arrays = []
    for name, dtype in dtypes.items():
        value = metadata.get(name)
        if value is None:
            continue
        if not isinstance(value, np.ndarray):
            raise TypeError(f"{name} must be ndarray, not an implicitly converted value")
        if value.dtype.str != dtype or value.ndim != 1 or not value.flags.c_contiguous:
            raise ValueError(f"{name} requires one-dimensional C layout and exact dtype {dtype}")
        arrays.append((name, FrozenArray(value.dtype.str, value.shape, value.tobytes(order="C"))))
    refs = tuple((name, _ref(metadata.get(name))) for name in ref_names)
    return FrozenMetadata(codes, tuple(arrays), refs)


def _metadata_payload(metadata: FrozenMetadata) -> dict[str, object]:
    return {
        "codes": metadata.codes,
        "arrays": [(name, array.dtype, array.shape, "C", array.data.hex()) for name, array in metadata.arrays],
        "refs": [(name, asdict(ref) if ref else None) for name, ref in metadata.refs],
    }


def _bundle_digest(spec: BindingSpec, index: FrozenMetadata, contributors: FrozenMetadata) -> str:
    return _digest({"spec": asdict(spec), "index": _metadata_payload(index),
                    "contributors": _metadata_payload(contributors)})


def freeze_bundle(spec: BindingSpec, index_metadata: Mapping[str, object],
                  contributor_metadata: Mapping[str, object]) -> FrozenSampleBundle:
    """Validate schema and own immutable copies; no IO, dtype coercion or qualification."""
    _validate_spec(spec)
    index = _freeze_metadata(index_metadata, True)
    contributors = _freeze_metadata(contributor_metadata, False)
    return FrozenSampleBundle(spec, index, contributors, _bundle_digest(spec, index, contributors))


def _sample_record(bundle: FrozenSampleBundle, i: int) -> Sample:
    meta = bundle.index
    codes, starts = meta.get("window_code_ids"), meta.get("window_starts")
    offsets, dates, source = meta.get("offsets"), meta.get("dates"), meta.get("source_rows")
    assert codes is not None and starts is not None and offsets is not None
    assert dates is not None and source is not None
    c, s = int(codes[i]), int(starts[i])
    u, base, end = s + 59, s + 60, s + 70
    offset = int(offsets[c])
    return Sample(meta.codes[c], s, u, base, end, str(dates[offset+u]),
                  str(dates[offset+base]), str(dates[offset+end]),
                  tuple(int(x) for x in source[offset+s:offset+end+1]))


@dataclass
class _Audit:
    failures: list[str] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)
    labels: list[str] = field(default_factory=list)
    endpoints: list[str] = field(default_factory=list)
    checked: int = 0
    count: int = 0

    def evidence(self, name: str, ref: EvidenceRef | None) -> None:
        if ref is None or ref.verification in ("declared", "unknown"):
            self.missing.append(f"{name}: evidence unavailable or unverified")
        elif ref.verification == "conflict":
            self.failures.append(f"{name}: conflicting evidence")


def _aligned_lengths(*arrays: Array | None) -> bool:
    """Missing vectors supply no length; any two observed lengths must agree."""
    return len({len(value) for value in arrays if value is not None}) <= 1


def _audit_spec_scope(spec: BindingSpec, audit: _Audit) -> None:
    if type(spec) is BindingSpec:
        if spec.role != "training":
            audit.failures.append("role is not training")
        return
    bounds = _bounds_for(spec)
    if spec.role not in ("training", "validation"):
        audit.failures.append("v2 role must be training or validation")
    if not bounds.label_start <= bounds.endpoint_cutoff <= bounds.label_end:
        audit.failures.append("split label range/cutoff is inconsistent")
    if spec.role == "training":
        if not spec.train_start <= bounds.label_start <= bounds.label_end <= spec.train_end:
            audit.failures.append("training split outside supervised training protocol")
        if bounds.endpoint_cutoff > spec.train_end:
            audit.failures.append("training endpoint cutoff beyond train_end")
    elif spec.role == "validation" and bounds.label_start <= spec.train_end:
        audit.failures.append("validation label range overlaps supervised training protocol")


def _audit_index(bundle: FrozenSampleBundle, audit: _Audit) -> bool:
    meta = bundle.index
    arrays = {key: meta.get(key) for key in _INDEX_DTYPES}
    for key, value in arrays.items():
        if value is None:
            audit.missing.append(f"index.{key}: missing")
    row_arrays = [arrays[key] for key in ("dates", "source_rows", "context", "eligible")]
    if not _aligned_lengths(*row_arrays):
        audit.failures.append("row metadata lengths differ")
    if not meta.codes:
        audit.missing.append("index.codes: missing")
    if len(set(meta.codes)) != len(meta.codes):
        audit.failures.append("duplicate code dictionary")
    codes, starts = arrays["window_code_ids"], arrays["window_starts"]
    audit.count = len(codes) if codes is not None else 0
    if codes is not None and starts is not None and len(codes) != len(starts):
        audit.failures.append("window code/start lengths differ")
    if codes is not None and ((codes < 0).any() or (meta.codes and (codes >= len(meta.codes)).any())):
        audit.failures.append("window code id out of bounds")
    if starts is not None and ((starts < 0).any() or (starts > np.iinfo(np.int64).max-70).any()):
        audit.failures.append("window start negative or overflowing endpoint")
    if audit.count == 0:
        audit.missing.append("zero samples: no qualification")
    dates, rows = arrays["dates"], arrays["source_rows"]
    if dates is not None and np.isnat(dates).any():
        audit.failures.append("NaT in dates")
    if rows is not None:
        if (rows < 0).any():
            audit.missing.append("source row mapping unavailable")
        known_rows = rows[rows >= 0]
        if len({int(x) for x in known_rows}) != len(known_rows):
            audit.failures.append("duplicate source rows")
    offsets, counts = arrays["offsets"], arrays["n_per_code"]
    if offsets is not None:
        parts = [int(x) for x in offsets]
        if (not parts or parts[0] != 0 or any(a >= b for a, b in zip(parts, parts[1:]))
                or (meta.codes and len(parts) != len(meta.codes)+1)
                or (dates is not None and parts[-1] != len(dates))):
            audit.failures.append("invalid independent offsets")
        if len(offsets) and any(value is not None and int(offsets[-1]) != len(value) for value in row_arrays):
            audit.failures.append("offset total differs from provided row metadata length")
    if counts is not None and ((counts <= 0).any() or (meta.codes and len(counts) != len(meta.codes))):
        audit.failures.append("invalid independent n_per_code")
    if counts is not None:
        count_total = sum(int(n) for n in counts)
        if any(value is not None and count_total != len(value) for value in row_arrays):
            audit.failures.append("per-code count total differs from provided row metadata length")
        if offsets is not None and len(offsets) != len(counts)+1:
            audit.failures.append("offset/count vector lengths differ")
    if offsets is None or counts is None or dates is None or not meta.codes:
        return False
    valid = (len(offsets) == len(meta.codes)+1 and len(counts) == len(meta.codes)
             and int(offsets[0]) == 0 and int(offsets[-1]) == len(dates))
    if valid:
        valid = all(int(counts[c]) > 0 and int(offsets[c+1])-int(offsets[c]) == int(counts[c])
                    for c in range(len(counts)))
    if not valid:
        audit.failures.append("offsets/counts do not form contiguous code partitions")
        return False
    row_arrays = [arrays[key] for key in ("source_rows", "context", "eligible")]
    if any(value is not None and len(value) != len(dates) for value in row_arrays):
        audit.failures.append("row metadata lengths differ")
        return False
    if codes is None or starts is None:
        return False
    if len(codes) != len(starts):
        return False
    for c in range(len(meta.codes)):
        lo, hi = int(offsets[c]), int(offsets[c+1])
        if (dates[lo+1:hi] <= dates[lo:hi-1]).any():
            audit.failures.append(f"code {c}: dates not strictly increasing")
    return True


def _audit_windows(bundle: FrozenSampleBundle, audit: _Audit) -> bool:
    meta, spec = bundle.index, bundle.spec
    bounds = _bounds_for(spec)
    codes, starts = meta.get("window_code_ids"), meta.get("window_starts")
    counts, offsets, dates = meta.get("n_per_code"), meta.get("offsets"), meta.get("dates")
    context, eligible = meta.get("context"), meta.get("eligible")
    assert codes is not None and starts is not None and counts is not None and offsets is not None
    assert dates is not None
    seen: set[tuple[int, int]] = set()
    valid = True
    for raw_c, raw_s in zip(codes, starts, strict=True):
        c, s = int(raw_c), int(raw_s)
        # Python arithmetic prevents int64 wraparound at s+70.
        if c < 0 or c >= len(meta.codes) or s < 0 or s+70 >= int(counts[c]):
            audit.failures.append(f"window ({c},{s}): endpoint/index out of bounds")
            valid = False
            continue
        if (c, s) in seen:
            audit.failures.append(f"window ({c},{s}): duplicate")
        seen.add((c, s))
        offset = int(offsets[c])
        u, base, end = offset+s+59, offset+s+60, offset+s+70
        label, endpoint = str(dates[u]), str(dates[end])
        audit.labels.append(label)
        audit.endpoints.append(endpoint)
        if not bounds.label_start <= label <= bounds.label_end:
            scope = "training window" if type(spec) is BindingSpec else f"{spec.role} split window"
            audit.failures.append(f"window ({c},{s}): label outside {scope}")
        if context is not None and bool(context[u]):
            audit.failures.append(f"window ({c},{s}): context label")
        if eligible is not None and not bool(eligible[u]):
            audit.failures.append(f"window ({c},{s}): ineligible label")
        if str(dates[base]) > bounds.endpoint_cutoff or endpoint > bounds.endpoint_cutoff:
            audit.failures.append(f"window ({c},{s}): endpoint beyond cutoff")
    return valid


def _audit_refs(bundle: FrozenSampleBundle, audit: _Audit) -> None:
    spec = bundle.spec
    refs = [("source", spec.source), ("filter", spec.filter_ref)]
    refs.extend((f"dependency.{i}", r) for i, r in enumerate(spec.dependencies))
    refs.extend(bundle.index.refs)
    refs.extend(bundle.contributors.refs)
    for name, ref in refs:
        audit.evidence(name, ref)
    if not spec.dependencies:
        audit.missing.append("dependency references missing")
    declared = {_ref_identity(ref) for ref in (spec.source, spec.filter_ref, *spec.dependencies)}
    for name, ref in (*bundle.index.refs, *bundle.contributors.refs):
        if ref is not None and _ref_identity(ref) not in declared:
            audit.failures.append(f"{name}: wrong parent identity")
    mapping = dict(bundle.index.refs).get("mapping_source")
    if mapping is not None and spec.source is not None and _ref_identity(mapping) != _ref_identity(spec.source):
        audit.failures.append("source mapping does not reference source identity")
    identities: dict[tuple[str, str], str] = {}
    for name, ref in refs:
        if ref is not None:
            key = (ref.name, ref.path)
            if key in identities and identities[key] != ref.digest:
                audit.failures.append(f"{name}: conflicting reference digest")
            identities[key] = ref.digest


def _ref_identity(ref: EvidenceRef | None) -> tuple[str, str, str] | None:
    return (ref.name, ref.path, ref.digest) if ref is not None else None


def _audit_available_candidate_bounds(bundle: FrozenSampleBundle, audit: _Audit) -> None:
    """Audit each provable constraint without requiring the set-proof fields."""
    meta, index = bundle.contributors, bundle.index
    bounds = _bounds_for(bundle.spec)
    ids, positions, valid = meta.get("candidate_code_ids"), meta.get("candidate_label_positions"), meta.get("valid")
    declared_ids, declared_dates = meta.get("declared_code_ids"), meta.get("declared_label_dates")
    for name, values in (("candidate", ids), ("declared", declared_ids)):
        if values is not None and index.codes and (values >= len(index.codes)).any():
            audit.failures.append(f"{name}: code id beyond dictionary")
    if declared_dates is not None and np.isnat(declared_dates).any():
        audit.failures.append("NaT in declared contributor dates")
    if ids is None or positions is None or len(ids) != len(positions):
        return
    counts, offsets, dates = index.get("n_per_code"), index.get("offsets"), index.get("dates")
    if not index.codes:
        return
    sizes = tuple(int(n) for n in counts) if counts is not None else None
    partition = tuple(int(n) for n in offsets) if offsets is not None else None
    # A missing redundant layout field remains UNKNOWN, but cannot hide bounds
    # already established by the other explicit contiguous-partition field.
    if sizes is None and partition is not None and len(partition) == len(index.codes)+1:
        if partition[0] == 0 and all(a < b for a, b in zip(partition, partition[1:])):
            sizes = tuple(b-a for a, b in zip(partition, partition[1:]))
    if partition is None and sizes is not None and len(sizes) == len(index.codes) and min(sizes) > 0:
        parts = [0]
        for size in sizes:
            parts.append(parts[-1]+size)
        partition = tuple(parts)
    if sizes is None or len(sizes) != len(index.codes):
        return
    # The row calendar is independent of window/eligibility/declaration presence.
    calendar_ready = (partition is not None and dates is not None
                      and len(partition) == len(index.codes)+1 and partition[0] == 0
                      and partition[-1] == len(dates)
                      and all(sizes[c] > 0 and partition[c+1]-partition[c] == sizes[c]
                              for c in range(len(index.codes))))
    for i, (raw_c, raw_u) in enumerate(zip(ids, positions, strict=True)):
        c, u = int(raw_c), int(raw_u)
        if c < 0 or c >= len(index.codes):
            continue
        if u < 0 or u >= sizes[c]:
            audit.failures.append(f"candidate ({c},{u}): invalid mapping")
            continue
        # An absent validity mask says nothing about activity. Only known true
        # rows support a contributor-endpoint contradiction.
        if valid is None or len(valid) != len(ids) or not bool(valid[i]):
            continue
        audit.checked += 1
        if u+11 >= sizes[c]:
            audit.failures.append(f"candidate ({c},{u}): endpoint out of bounds")
        elif calendar_ready:
            assert partition is not None and dates is not None
            offset = partition[c]
            label = str(dates[offset+u])
            endpoint = str(dates[offset+u+11])
            audit.endpoints.append(endpoint)
            if type(bundle.spec) is BindingSpecV2 and not bounds.label_start <= label <= bounds.label_end:
                audit.failures.append(f"candidate ({c},{u}): label outside {bundle.spec.role} split window")
            if str(dates[offset+u+1]) > bounds.endpoint_cutoff or endpoint > bounds.endpoint_cutoff:
                audit.failures.append(f"candidate ({c},{u}): endpoint beyond cutoff")


def _audit_contributors(bundle: FrozenSampleBundle, audit: _Audit, index_ready: bool) -> None:
    meta = bundle.contributors
    arrays = {key: meta.get(key) for key in _CONTRIB_DTYPES}
    for name, value in arrays.items():
        if value is None:
            audit.missing.append(f"contributors.{name}: missing")
    ids, positions, valid = arrays["candidate_code_ids"], arrays["candidate_label_positions"], arrays["valid"]
    declared_ids, declared_dates = arrays["declared_code_ids"], arrays["declared_label_dates"]
    _audit_available_candidate_bounds(bundle, audit)
    for name in ("candidate_code_ids", "candidate_label_positions", "declared_code_ids"):
        values = arrays[name]
        if values is not None and (values < 0).any():
            audit.failures.append(f"{name}: negative identity/position")
    if ids is not None and positions is not None and len(ids) == len(positions):
        coordinates = [(int(c), int(u)) for c, u in zip(ids, positions, strict=True)]
        if len(set(coordinates)) != len(coordinates):
            audit.failures.append("duplicate candidate coordinates")
    candidate_aligned = _aligned_lengths(ids, positions, valid)
    declared_aligned = _aligned_lengths(declared_ids, declared_dates)
    if not candidate_aligned:
        audit.failures.append("candidate metadata lengths differ")
    if not declared_aligned:
        audit.failures.append("declared contributor lengths differ")
    if declared_ids is not None and declared_dates is not None and declared_aligned:
        if np.isnat(declared_dates).any():
            audit.failures.append("NaT in declared contributor dates")
        declarations = [(int(c), str(day)) for c, day in zip(declared_ids, declared_dates, strict=True)]
        if len(set(declarations)) != len(declarations):
            audit.failures.append("duplicate declared contributors")
    if not candidate_aligned or not declared_aligned or not index_ready or any(v is None for v in arrays.values()):
        return
    assert ids is not None and positions is not None and valid is not None
    assert declared_ids is not None and declared_dates is not None
    index = bundle.index
    offsets, counts, dates = index.get("offsets"), index.get("n_per_code"), index.get("dates")
    assert offsets is not None and counts is not None and dates is not None
    expected: set[tuple[int, str]] = set()
    candidates: set[tuple[int, str]] = set()
    observed_days: set[str] = set()
    for raw_c, raw_u, included in zip(ids, positions, valid, strict=True):
        c, u = int(raw_c), int(raw_u)
        if c < 0 or c >= len(index.codes) or u < 0 or u >= int(counts[c]):
            audit.failures.append(f"candidate ({c},{u}): invalid mapping")
            continue
        offset = int(offsets[c])
        label = str(dates[offset+u])
        key = (c, label)
        if key in candidates:
            audit.failures.append(f"candidate {key}: duplicate")
        candidates.add(key)
        observed_days.add(label)
        if not bool(included):
            continue
        expected.add(key)
    # The source-row calendar, including codes without training windows, is the
    # independent candidate domain. Validity selects contributors within it.
    required_days = set(audit.labels)
    domain: set[tuple[int, str]] = set()
    for c in range(len(index.codes)):
        lo, hi = int(offsets[c]), int(offsets[c+1])
        domain.update((c, str(day)) for day in dates[lo:hi] if str(day) in required_days)
    supplied = {(c, day) for c, day in candidates if day in required_days}
    if domain != supplied:
        audit.failures.append("candidate universe differs from independent source-row calendar")
    declared: set[tuple[int, str]] = set()
    for raw_c, day in zip(declared_ids, declared_dates, strict=True):
        c, label = int(raw_c), str(day)
        key = (c, label)
        if c < 0 or c >= len(index.codes):
            audit.failures.append(f"declared {key}: unknown code")
        if key in declared:
            audit.failures.append(f"declared {key}: duplicate")
        declared.add(key)
    if expected != declared:
        audit.failures.append("excess contributor set differs from independently valid candidates")
    if set(audit.labels) - observed_days:
        audit.missing.append("candidate universe missing required label dates")
    codes, starts = index.get("window_code_ids"), index.get("window_starts")
    assert codes is not None and starts is not None
    for raw_c, raw_s in zip(codes, starts, strict=True):
        c, u = int(raw_c), int(raw_s)+59
        if 0 <= c < len(index.codes) and 0 <= u < int(counts[c]):
            if (c, str(dates[int(offsets[c])+u])) not in expected:
                audit.failures.append("training label absent from valid contributor universe")


def _manifest(bundle: FrozenSampleBundle, actual_digest: str) -> Manifest:
    meta = bundle.index
    codes, starts = meta.get("window_code_ids"), meta.get("window_starts")
    pairs = sorted((int(c), int(s)) for c, s in zip(codes, starts, strict=False)) if (
        codes is not None and starts is not None) else None
    rows = FrozenMetadata(meta.codes, tuple((k, v) for k, v in meta.arrays
                                          if k not in ("window_code_ids", "window_starts")), meta.refs)
    manifest = Manifest(actual_digest, _digest(asdict(bundle.spec)), bundle.spec.generation_digest,
                        _digest(_metadata_payload(meta)),
                        _digest({"rows": _metadata_payload(rows), "window_set": pairs}),
                        _digest(_metadata_payload(bundle.contributors)))
    if type(bundle.spec) is BindingSpecV2:
        return ManifestV2(**asdict(manifest), schema=bundle.spec.schema, role=bundle.spec.role,
                          split_bounds=bundle.spec.split_bounds)
    return manifest


def prepare_binding(bundle: FrozenSampleBundle) -> ProductionResult:
    """Attest only the provided synthetic metadata, with FAIL preceding UNKNOWN."""
    if type(bundle) is not FrozenSampleBundle:
        raise TypeError("bundle must be FrozenSampleBundle")
    _validate_spec(bundle.spec)
    audit = _Audit()
    actual_digest = _bundle_digest(bundle.spec, bundle.index, bundle.contributors)
    if bundle.digest != actual_digest:
        audit.failures.append("bundle digest mismatch")
    else:
        _audit_spec_scope(bundle.spec, audit)
        if bundle.spec.sort_policy != "code,date":
            audit.failures.append("unsupported sort policy")
        if bundle.spec.cap_policy != "all":
            audit.failures.append("unsupported cap policy")
        _audit_refs(bundle, audit)
        ready = _audit_index(bundle, audit)
        if ready:
            _audit_windows(bundle, audit)
        _audit_contributors(bundle, audit, ready)
    failures = tuple(sorted(set(audit.failures))[:16])
    missing = tuple(sorted(set(audit.missing))[:16])
    status = "FAIL" if failures else "UNKNOWN" if missing else "PASS"
    attestation = Attestation(audit.count, min(audit.labels, default=None),
                              max(audit.labels, default=None), max(audit.endpoints, default=None),
                              failures, missing, audit.checked, len(audit.failures), len(audit.missing))
    return ProductionResult(_manifest(bundle, actual_digest), attestation, status,
                            failures + missing, bundle, _ProducerAssociation(bundle))


def bind_consumer(bundle: FrozenSampleBundle, production: ProductionResult,
                  expected_spec: BindingSpec, expected_generation_digest: str, *,
                  expected_role: str | None = None) -> BindingResult:
    """Recompute producer evidence and bind exactly that in-process bundle object."""
    if type(production) is not ProductionResult:
        raise TypeError("production must be ProductionResult")
    fresh = prepare_binding(bundle)
    reasons = []
    if type(bundle.spec) is BindingSpecV2 and expected_role is None:
        reasons.append("v2 consumer requires explicit expected_role")
    if expected_role is not None and expected_role != bundle.spec.role:
        reasons.append("expected role differs")
    if production.producer_bundle is not bundle:
        reasons.append("producer bundle object identity differs")
    if production._association.bundle is not bundle:
        reasons.append("original producer association differs")
    if bundle.spec != expected_spec:
        reasons.append("expected spec differs")
    if bundle.spec.generation_digest != expected_generation_digest:
        reasons.append("expected generation digest differs")
    if production != fresh:
        reasons.append("producer manifest/attestation/status/reasons differ from recomputation")
    if reasons:
        return BindingResult(None, None, "FAIL", tuple(reasons))
    if fresh.status != "PASS":
        return BindingResult(None, None, fresh.status, fresh.reasons)
    receipt = Receipt(bundle.digest, expected_generation_digest)
    if type(bundle.spec) is BindingSpecV2:
        receipt = ReceiptV2(bundle.digest, expected_generation_digest, schema=bundle.spec.schema,
                            role=bundle.spec.role, split_bounds=bundle.spec.split_bounds)
    return BindingResult(BoundConsumer(bundle), receipt, "PASS", ())
