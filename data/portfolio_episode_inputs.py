"""Owned label-free F80 rows from an explicitly supplied complete projection.

No source producer, supervised role, return/label computation or rollout is implied.
Projection completeness is a caller declaration, not a market/source/PIT certificate.
Only normal public API use is covered, not reflection/native writes/monkeypatching.
gather returns independent NumPy tensors, not torch objects or encoder graphs.
"""
from __future__ import annotations

import hashlib
import json
import re
import uuid
from dataclasses import asdict, dataclass, field
from datetime import date
from typing import Any, cast

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from data.cs_mkt import CS_RANK_FILL, compute_cross_sectional_rank, compute_market_factors
from data.reader import filter_is_trading, transform_relative_group
from data.scaler import RelativeScaler
from data.schema import APPROVED_RAW_FEATURES, DEFAULT_CS_RANK_FEATURES, DEFAULT_MKT_FACTOR_FEATURES, MKT_FACTOR_NEUTRAL


def _text(value: object) -> bool:
    return type(value) is str and bool(value)


def _day(value: str) -> np.datetime64:
    if not _text(value) or date.fromisoformat(value).isoformat() != value:
        raise ValueError("date must be YYYY-MM-DD")
    return np.datetime64(value, "D")


@dataclass(frozen=True)
class ProjectionIdentity:
    reference: str
    digest: str
    source_row_count: int
    domain: str

    def __post_init__(self) -> None:
        if not _text(self.reference) or re.search(r"[*?]|(?:^|[/\\])latest(?:$|[/\\.])", self.reference, re.I):
            raise ValueError("projection reference must be explicit")
        if type(self.digest) is not str or not re.fullmatch(r"[0-9a-f]{64}", self.digest):
            raise ValueError("projection digest must be SHA256")
        if type(self.source_row_count) is not int or self.source_row_count <= 0:
            raise ValueError("source_row_count must be a positive Python int")
        if self.domain != "complete_trading_cross_section" or type(self.domain) is not str:
            raise ValueError("explicit complete cross-section declaration required")


@dataclass(frozen=True)
class EpisodeSpec:
    episode_id: str
    start_date: str
    end_date: str
    seq_len: int = 60
    normalize: str = "relative"

    def __post_init__(self) -> None:
        if not _text(self.episode_id):
            raise ValueError("explicit episode_id required")
        if _day(self.start_date) > _day(self.end_date):
            raise ValueError("inverted episode interval")
        if (type(self.seq_len) is not int or self.seq_len != 60
                or type(self.normalize) is not str or self.normalize != "relative"):
            raise ValueError("only relative F80/seq60 is supported")


@dataclass(frozen=True)
class WindowIssue:
    code: str
    reason: str
    history_rows: int


@dataclass(frozen=True)
class _Rows:
    codes: tuple[str, ...]
    offsets: tuple[int, ...]
    dates: bytes
    source_rows: bytes
    context: bytes
    features: bytes

    def __post_init__(self) -> None:
        if any(type(value) is not bytes for value in (self.dates, self.source_rows, self.context, self.features)):
            raise TypeError("row backing must be owned immutable bytes")
        if type(self.codes) is not tuple or any(type(c) is not str for c in self.codes):
            raise TypeError("immutable code tuple required")
        if type(self.offsets) is not tuple or any(type(n) is not int for n in self.offsets):
            raise TypeError("immutable offset tuple required")
        n = len(self.dates)//8
        if len(self.dates) != 8*n or len(self.source_rows) != 8*n or len(self.context) != n or len(self.features) != n*80*4:
            raise ValueError("row backing lengths differ")


@dataclass(frozen=True, init=False)
class DayRef:
    generation: str
    code: str
    start: int
    end: int
    cutoff: str
    _store: EpisodeRowStore = field(repr=False, compare=False)

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        raise TypeError("use EpisodeRowStore.day_refs")


@dataclass(frozen=True)
class DayRefs:
    refs: tuple[DayRef, ...]
    issues: tuple[WindowIssue, ...]
    candidates: tuple[str, ...]
    cutoff: str


@dataclass(frozen=True, init=False)
class EpisodeRowStore:
    projection: ProjectionIdentity
    spec: EpisodeSpec
    identity: str
    generation: str
    schema_digest: str
    preprocessing_digest: str
    feature_columns: tuple[str, ...]
    _rows: _Rows = field(repr=False)

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        raise TypeError("use freeze_episode_rows")

    @property
    def codes(self) -> tuple[str, ...]:
        return self._rows.codes

    @property
    def offsets(self) -> tuple[int, ...]:
        return self._rows.offsets

    @property
    def dates(self) -> NDArray[np.datetime64]:
        return np.frombuffer(self._rows.dates, dtype="<M8[D]")

    @property
    def source_rows(self) -> NDArray[np.int64]:
        return np.frombuffer(self._rows.source_rows, dtype="<i8")

    @property
    def context(self) -> NDArray[np.bool_]:
        return np.frombuffer(self._rows.context, dtype="bool")

    @property
    def features(self) -> NDArray[np.float32]:
        return np.frombuffer(self._rows.features, dtype="<f4").reshape(-1, 80)

    def day_refs(self, cutoff: str, codes: tuple[str, ...] | list[str]) -> DayRefs:
        """Latest historical windows; candidates separately require a trading row on cutoff."""
        day = _day(cutoff)
        if not self.spec.start_date <= cutoff <= self.spec.end_date:
            raise ValueError("cutoff outside episode")
        if type(codes) not in (tuple, list):
            raise TypeError("explicit code sequence required")
        codes = tuple(codes)
        if any(not _text(c) for c in codes):
            raise TypeError("nonempty string codes required")
        if len(set(codes)) != len(codes):
            raise ValueError("duplicate requested code")
        refs, issues, candidates = [], [], []
        dates, context = self.dates, self.context
        for code in codes:
            if code not in self.codes:
                issues.append(WindowIssue(code, "unknown_code", 0))
                continue
            ci = self.codes.index(code)
            lo, hi = self.offsets[ci:ci+2]
            count = int(np.searchsorted(dates[lo:hi], day, side="right"))
            if count and bool(context[lo+count-1]):
                issues.append(WindowIssue(code, "context_only", count))
                continue
            if count < 60:
                issues.append(WindowIssue(code, "insufficient_history", count))
                continue
            ref = object.__new__(DayRef)
            for name, value in (("generation", self.generation), ("code", code), ("start", count-60),
                                ("end", count-1), ("cutoff", cutoff), ("_store", self)):
                object.__setattr__(ref, name, value)
            refs.append(ref)
            if dates[lo+count-1] == day:
                candidates.append(code)
            else:
                issues.append(WindowIssue(code, "no_current_trading_row", count))
        return DayRefs(tuple(refs), tuple(issues), tuple(candidates), cutoff)

    def gather(self, refs: tuple[DayRef, ...] | list[DayRef], max_windows: int) -> NDArray[np.float32]:
        """Bounded independent [B,80,60] copy. Identical code windows cannot repeat."""
        if type(max_windows) is not int or max_windows < 1:
            raise ValueError("positive Python max_windows required")
        if type(refs) not in (tuple, list) or len(refs) > max_windows:
            raise ValueError("explicit refs exceed gather bound")
        refs = tuple(refs)
        if len(refs) > max_windows:
            raise ValueError("ref snapshot exceeds gather bound")
        slices, seen = [], set()
        dates, context = self.dates, self.context
        for ref in refs:
            if type(ref) is not DayRef or ref._store is not self or ref.generation != self.generation:
                raise ValueError("foreign or forged ref")
            if ref.code not in self.codes or type(ref.start) is not int or type(ref.end) is not int:
                raise ValueError("invalid code/index")
            if not self.spec.start_date <= ref.cutoff <= self.spec.end_date:
                raise ValueError("ref cutoff outside episode")
            ci = self.codes.index(ref.code)
            lo, hi = self.offsets[ci:ci+2]
            expected_end = int(np.searchsorted(dates[lo:hi], _day(ref.cutoff), side="right"))-1
            if ref.start < 0 or ref.end != expected_end or ref.end-ref.start != 59 or ref.end >= hi-lo:
                raise ValueError("ref window outside code/cutoff")
            if bool(context[lo+ref.end]):
                raise ValueError("context cannot produce a decision")
            key = (ref.code, ref.start, ref.end)
            if key in seen:
                raise ValueError("duplicate code window")
            seen.add(key)
            slices.append((lo+ref.start, lo+ref.end+1))
        result = np.empty((len(slices), 80, 60), dtype="float32")
        features = self.features
        for i, (lo, hi) in enumerate(slices):
            result[i] = features[lo:hi].T
        return result


def _validated_frame(frame: pd.DataFrame, projection: ProjectionIdentity, spec: EpisodeSpec) -> pd.DataFrame:
    if type(projection) is not ProjectionIdentity or type(spec) is not EpisodeSpec:
        raise TypeError("explicit immutable projection identity and episode spec required")
    if not isinstance(frame, pd.DataFrame) or frame.empty or not frame.columns.is_unique:
        raise ValueError("nonempty unique-column frame required")
    required = ["code", "kline_time", "is_trading", "_source_row", "_transform_context", *APPROVED_RAW_FEATURES]
    missing = set(required)-set(frame.columns)
    if missing:
        raise ValueError(f"missing frame columns: {sorted(missing)}")
    if any(not _text(code) for code in frame["code"].tolist()):
        raise ValueError("nonempty string codes required")
    dates = cast(pd.Series, frame["kline_time"])
    if not pd.api.types.is_datetime64_any_dtype(dates.dtype) or getattr(dates.dt, "tz", None) is not None:
        raise ValueError("naive midnight datetime dates required")
    if dates.isna().any() or (dates != dates.dt.normalize()).any():
        raise ValueError("NaT/intraday dates are not supported")
    if frame.duplicated(["code", "kline_time"]).any():
        raise ValueError("duplicate code/date")
    if frame["_source_row"].dtype != np.dtype("int64"):
        raise ValueError("source rows require int64 physical ids")
    rows = frame["_source_row"].to_numpy()
    if (rows < 0).any() or (rows >= projection.source_row_count).any() or len(np.unique(rows)) != len(rows):
        raise ValueError("physical source ids must be unique and within source bounds")
    for column in ("is_trading", "_transform_context"):
        if frame[column].dtype != np.dtype("bool"):
            raise ValueError(f"{column} requires non-null bool")
    if (dates > pd.Timestamp(spec.end_date)).any():
        raise ValueError("frame extends beyond episode end")
    if not np.array_equal(frame["_transform_context"].to_numpy(), (dates < pd.Timestamp(spec.start_date)).to_numpy()):
        raise ValueError("context must identify only pre-episode rows")
    optional = [c for c in ("volume", "TOT_SHARE") if c in frame]
    for column in (*APPROVED_RAW_FEATURES, *optional):
        if frame[column].dtype.kind not in "fiu":
            raise ValueError(f"{column} must be numeric")
    keep = list(dict.fromkeys([*required, *optional]))
    result = filter_is_trading(cast(pd.DataFrame, frame[keep]).copy(deep=True))
    if result.empty:
        raise ValueError("no real trading rows")
    context_counts = np.asarray(result.groupby("code")["_transform_context"].sum(), dtype="int64")
    if (context_counts > 59).any():
        raise ValueError("at most 59 context rows per code")
    return result.sort_values(["code", "kline_time"], kind="mergesort").reset_index(drop=True)


def _hash_identity(value: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def freeze_episode_rows(frame: pd.DataFrame, projection_identity: ProjectionIdentity,
                        episode_spec: EpisodeSpec) -> EpisodeRowStore:
    """Own all real rows, including short codes, without computing future labels."""
    cooked = _validated_frame(frame, projection_identity, episode_spec)
    raw, cs = list(APPROVED_RAW_FEATURES), list(DEFAULT_CS_RANK_FEATURES)
    mkt = list(DEFAULT_MKT_FACTOR_FEATURES)
    compute_cross_sectional_rank(cooked, cs)
    compute_market_factors(cooked, mkt)
    scaler = RelativeScaler(raw, add_mask=True)
    cs_cols = ["cs_"+column for column in cs]
    columns = tuple([*scaler.feature_cols_out, *cs_cols, *mkt])
    codes, offsets = [], [0]
    features = np.empty((len(cooked), 80), dtype="<f4")
    for code, group in cooked.groupby("code", sort=True):
        values = transform_relative_group(str(code), group, raw, scaler, cs_cols, mkt)
        if values.dtype != np.dtype("float32") or values.shape != (len(group), 80) or not np.isfinite(values).all():
            raise ValueError("relative F80 transform must be finite float32")
        codes.append(str(code))
        offsets.append(offsets[-1]+len(group))
        features[offsets[-2]:offsets[-1]] = values
    if offsets[-1] != len(cooked):
        raise ValueError("relative F80 groups must cover cooked rows")
    rows = _Rows(tuple(codes), tuple(offsets),
                 cooked["kline_time"].to_numpy(dtype="datetime64[D]").astype("<M8[D]").tobytes(),
                 cooked["_source_row"].to_numpy(dtype="int64").astype("<i8").tobytes(),
                 cooked["_transform_context"].to_numpy(dtype="bool").tobytes(),
                 features.tobytes())
    schema_digest = _hash_identity({"columns": columns, "dtype": "<f4", "seq_len": 60})
    preprocessing_digest = _hash_identity({
        "contract": "relative_f80_episode_rows_v1", "relative": scaler.transform_config_digest(),
        "cs": cs, "cs_neutral": CS_RANK_FILL, "mkt": mkt, "mkt_neutral": MKT_FACTOR_NEUTRAL,
    })
    content = hashlib.sha256()
    for payload in (rows.dates, rows.source_rows, rows.context, rows.features):
        content.update(len(payload).to_bytes(8, "little"))
        content.update(payload)
    identity = _hash_identity({"projection": asdict(projection_identity), "episode": asdict(episode_spec),
                               "schema": schema_digest, "preprocessing": preprocessing_digest,
                               "codes": rows.codes, "offsets": rows.offsets, "rows": content.hexdigest()})
    store = object.__new__(EpisodeRowStore)
    for name, value in (("projection", projection_identity), ("spec", episode_spec), ("identity", identity),
                        ("generation", uuid.uuid4().hex), ("schema_digest", schema_digest),
                        ("preprocessing_digest", preprocessing_digest), ("feature_columns", columns), ("_rows", rows)):
        object.__setattr__(store, name, value)
    return store
