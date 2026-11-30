"""Explicit private training generations, using canonical reader/label kernels.

Only relative/F80/seq60/H10/excess without caps is supported. v1 is training-only;
v2 requires explicit supervised training dates and training/validation SplitBounds. Excess
universe is all_filtered_source_codes, including codes without model windows.
Absolute returns use the canonical float64 kernel, round to float32, then use
the canonical float64 cross-sectional mean. Excess storage is float32; classes
digitize the float64 excess with config bins. Returned y_ret clips to +/-0.5.
Source evidence covers metadata/inventory and selected decoded projection; full
file SHA is optional, and no mode verifies upstream PIT.
Snapshots cannot resume a process; owned bytes are the in-process authority.
Every public consumer construction validates association and retains only immutable
store schemas and payloads; supported caller byte buffers are copied into bytes.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass, field, fields, replace
from datetime import date
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from data import reader
from data.bound_loader import LoaderSpec
from data.labels import _cross_sectional_excess
from data.scaler import RelativeScaler
from data.schema import APPROVED_RAW_FEATURES, DEFAULT_CS_RANK_FEATURES, DEFAULT_MKT_FACTOR_FEATURES
from data.source_inventory import (
    InventoryLimits,
    InventoryPlan,
    PastOnlySourceInventory,
    SourceInventory,
    build_source_inventory,
    config_snapshot,
    current_rss,
    open_source,
    own_array,
    peak_rss,
    plan_source_inventory,
    projection_budget,
    read_inventory_projection,
    validate_inventory,
)
from data.training_binding import (
    BindingSpec,
    BindingSpecV2,
    BoundConsumer,
    EvidenceRef,
    FrozenArray,
    FrozenMetadata,
    FrozenSampleBundle,
    ProductionResult,
    Receipt,
    SplitBounds,
    bind_consumer,
    freeze_bundle,
    prepare_binding,
)


def _digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def _explicit(path: str | Path) -> Path:
    text = str(path)
    if not text or re.search(r"[*?\[\]]|(?:^|[^a-z0-9])latest(?:$|[^a-z0-9])", text, re.I):
        raise ValueError("explicit path required; no latest or glob")
    return Path(path).resolve()


@dataclass(frozen=True)
class BuildLimits:
    max_compressed_bytes: int = 64 * 1024**2
    max_peak_bytes: int = 1024**3
    max_artifact_bytes: int = 64 * 1024**2
    max_batch: int = 1024


@dataclass(frozen=True)
class BuildPass:
    name: str
    columns: tuple[str, ...]
    row_groups: tuple[int, ...]
    compressed_bytes: int


@dataclass(frozen=True)
class BuildPlan:
    source_ref: EvidenceRef
    source_stat: tuple[int, int]
    config_json: str
    config_digest: str
    feature_cols: tuple[str, ...]
    output_cols: tuple[str, ...]
    passes: tuple[BuildPass, ...]
    estimated_peak_bytes: int
    estimated_artifact_bytes: int | None
    limits: BuildLimits
    generation_ref: None = None
    inventory: SourceInventory | None = None
    source_identity_json: str = ""
    inventory_plan: InventoryPlan | None = None
    narrow_pass: BuildPass | None = None
    memory_components: tuple[tuple[str, int], ...] = ()
    full_source_sha256: bool = False
    prior_io_bytes: int = 0
    metadata_planning_bytes: int = 0
    metadata_io_limit: int | None = None
    supervised_train_bounds: tuple[str, str] | None = None
    split_bounds: SplitBounds | None = None
    loader_spec: LoaderSpec | None = None

    @property
    def cfg(self) -> SimpleNamespace:
        return SimpleNamespace(**json.loads(self.config_json))


def _freeze(array: np.ndarray) -> FrozenArray:
    arr = np.ascontiguousarray(array)
    return FrozenArray(arr.dtype.str, arr.shape, arr.tobytes())


def _validate_cfg(cfg: Any, limits: BuildLimits, *, v2: bool = False) -> None:
    reader.context_membership_for(cfg)
    if cfg.role != "training" and not (v2 and cfg.role == "validation"):
        raise ValueError("unsupported role without explicit v2 supervision bounds")
    required = {"normalize": "relative", "seq_len": 60,
                "horizon": 10, "label_mode": "excess", "require_labels": True,
                "filter_is_trading": True, "cs_rank": True, "mkt_factors": True,
                "per_code_add_mask": True, "num_workers": 0, "gate_head": False,
                "sample_weight": False, "cache_enabled": False, "rebuild_cache": False,
                "max_codes": None, "max_windows_per_code": None, "scaler_path": None,
                "cache_dir": None, "split_date": None, "prefetch_factor": None}
    for key, expected in required.items():
        if getattr(cfg, key, object()) != expected:
            raise ValueError(f"unsupported {key}; requires {expected!r}")
    for name in ("start_date", "end_date"):
        value = getattr(cfg, name)
        if not isinstance(value, str) or pd.Timestamp(value).strftime("%Y-%m-%d") != value:
            raise ValueError(f"explicit YYYY-MM-DD {name} required")
    if cfg.start_date > cfg.end_date:
        raise ValueError("inverted training dates")
    bins = np.asarray(cfg.bins, dtype=np.float64)
    if bins.shape != (51,) or not np.isfinite(bins).all() or not (np.diff(bins) > 0).all():
        raise ValueError("51 finite strictly increasing bins required")
    if type(cfg.batch_size) is not int or not 0 < cfg.batch_size <= limits.max_batch:
        raise ValueError("batch_size exceeds limits")
    if any(type(v) is not int or v <= 0 for v in asdict(limits).values()):
        raise ValueError("positive integer build limits required")


def _validate_split(cfg: Any, training: tuple[str, str] | None, split: SplitBounds | None) -> bool:
    if training is None and split is None:
        return False
    if type(training) is not tuple or len(training) != 2 or type(split) is not SplitBounds:
        raise ValueError("v2 requires immutable training protocol and SplitBounds")
    for value in (*training, split.label_start, split.label_end, split.endpoint_cutoff):
        if type(value) is not str or date.fromisoformat(value).isoformat() != value:
            raise ValueError("explicit canonical ISO supervision dates required")
    if training[0] > training[1] or not split.label_start <= split.endpoint_cutoff <= split.label_end:
        raise ValueError("invalid supervision date bounds")
    if cfg.start_date != split.label_start or cfg.end_date != split.endpoint_cutoff:
        raise ValueError("source filtering must use split label_start and endpoint_cutoff")
    if cfg.role == "training":
        if not training[0] <= split.label_start <= split.label_end <= training[1]:
            raise ValueError("training split outside supervised protocol")
    elif cfg.role != "validation" or split.label_start <= training[1]:
        raise ValueError("validation must follow supervised training protocol")
    return True


def plan_source_build(explicit_source: str | Path, cfg: Any, limits: BuildLimits, *,
                       inventory: SourceInventory | None = None, full_source_sha256: bool = False,
                       metadata_io_limit: int | None = None,
                       supervised_train_bounds: tuple[str, str] | None = None,
                       split_bounds: SplitBounds | None = None, loader_spec: LoaderSpec | None = None) -> BuildPlan:
    """Metadata-only proposal; exact wide budget requires an owned inventory.

    Without inventory, only the narrow phase is executable; artifact/retained-row
    estimates stay pending. Explicit build refines them before any wide decoding.
    Full-source SHA256 is optional and charged separately from projection IO.
    """
    source = _explicit(explicit_source)
    if _explicit(cfg.parquet_path) != source:
        raise ValueError("explicit source differs from configuration")
    v2 = _validate_split(cfg, supervised_train_bounds, split_bounds)
    _validate_cfg(cfg, limits, v2=v2)
    if loader_spec is not None and (not v2 or type(loader_spec) is not LoaderSpec):
        raise ValueError("explicit LoaderSpec requires v2 supervision")
    if v2:
        loader_spec = loader_spec or LoaderSpec(batch_size=cfg.batch_size)
        if loader_spec.batch_size != cfg.batch_size:
            raise ValueError("LoaderSpec batch_size differs from source configuration")
    if type(full_source_sha256) is not bool:
        raise TypeError("full_source_sha256 must be bool")
    narrow_limits = InventoryLimits(limits.max_compressed_bytes, limits.max_peak_bytes, limits.max_artifact_bytes)
    if metadata_io_limit is not None and (type(metadata_io_limit) is not int or metadata_io_limit <= 0):
        raise ValueError("positive metadata IO allowance required")
    allowance = 64*1024**2 if metadata_io_limit is None else metadata_io_limit
    narrow = plan_source_inventory(source, cfg, narrow_limits, metadata_io_limit=allowance)
    if inventory is not None:
        expected_type = (PastOnlySourceInventory if reader.context_membership_for(cfg) == reader.PAST_ONLY_CONTEXT_MEMBERSHIP
                         else SourceInventory)
        if type(inventory) is not expected_type:
            raise ValueError("supervised inventory type/context membership differs")
        validate_inventory(inventory, source, cfg)
        if inventory.source_identity_json != narrow.source_identity_json:
            raise ValueError("inventory source identity/footer differs")
    remaining_metadata = allowance if metadata_io_limit is None else allowance-narrow.metadata_read_bytes
    if remaining_metadata <= 0:
        raise ValueError("metadata IO allowance exhausted")
    with open_source(source, narrow.source_identity_json,
                     logical_limit=remaining_metadata) as (pf, metadata_stream, identity):
        features, all_cols = reader.resolve_feature_cols(pf, cfg)
        if tuple(features) != tuple(APPROVED_RAW_FEATURES):
            raise ValueError("only ordered F80 raw schema supported")
        cs = reader.resolve_cs_rank_features(features, cfg.cs_rank_features)
        mkt = reader.resolve_mkt_factor_list(cfg.mkt_factor_list)
        if cs != list(DEFAULT_CS_RANK_FEATURES) or mkt != list(DEFAULT_MKT_FACTOR_FEATURES):
            raise ValueError("only full F80 cs/mkt schema supported")
        if not str(pf.schema_arrow.field("kline_time").type).startswith("timestamp["):
            raise ValueError("timestamp source calendar required")
        if pf.schema_arrow.field("kline_time").type.tz is not None:
            raise ValueError("timezone source calendar unsupported")
        narrow_pass = BuildPass("positions", narrow.columns, narrow.row_groups, narrow.compressed_bytes)
        columns = tuple(reader.build_read_cols(cfg, features, all_cols))
        components: tuple[tuple[str, int], ...] = ()
        if inventory is None:
            passes = [narrow_pass]
            peak = max(512*1024**2, _rss_bytes()) + narrow.decoded_peak_estimate_bytes
            artifact = None
        else:
            if inventory.source_identity_json != identity:
                raise ValueError("inventory source identity/footer differs")
            groups, cost, peak, artifact, components = projection_budget(inventory, pf, columns, _rss_bytes())
            passes = [BuildPass("features", columns, groups, cost)]
        passes.append(BuildPass("metadata", (), (), narrow.metadata_reserve_bytes))
        stat = source.stat()
        if full_source_sha256:
            passes.append(BuildPass("source_sha256_optional", (), (), stat.st_size))
    planning_bytes = narrow.metadata_read_bytes + metadata_stream.logical_bytes
    passes = [replace(p, compressed_bytes=p.compressed_bytes+planning_bytes) if p.name == "metadata" else p for p in passes]
    config = json.loads(config_snapshot(cfg)[0])
    if reader.context_membership_for(cfg) == reader.PAST_ONLY_CONTEXT_MEMBERSHIP:
        config["source_inventory_schema"] = "source_inventory_past_only_v1"
    config["parquet_path"] = str(source)
    config.update(excess_universe="all_filtered_source_codes", y_ret_clip=[-0.5, 0.5],
                  loader={"sampler": "sequential", "shuffle": False, "seed": 0, "seed_digest": _digest(0),
                          "batch_size": cfg.batch_size, "drop_last": False,
                          "num_workers": 0, "pin_memory": False})
    if v2:
        assert loader_spec is not None and split_bounds is not None
        config.update(binding_schema="sample_binding_v2", supervised_train_bounds=supervised_train_bounds,
                      split_bounds=asdict(split_bounds), loader=loader_spec.to_config())
    if cfg.exclude_codes:
        path = reader.resolve_excluded_codes_path(cfg.excluded_codes_path)
        config["excluded_codes_path"] = str(Path(path).resolve())
        config["excluded_codes_digest"] = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    digest = _digest(config)
    ref = EvidenceRef("source-footer", str(source), _digest([str(source), stat.st_size, stat.st_mtime_ns]), "declared")
    return BuildPlan(ref, (stat.st_size, stat.st_mtime_ns), json.dumps(config, sort_keys=True),
                     digest, tuple(features), tuple(features)+("g9_observed_mask",)+tuple("cs_"+c for c in cs)+tuple(mkt),
                     tuple(passes), peak, artifact, limits, inventory=inventory, source_identity_json=identity,
                     inventory_plan=narrow, narrow_pass=narrow_pass, memory_components=components,
                     full_source_sha256=full_source_sha256, metadata_planning_bytes=planning_bytes,
                     metadata_io_limit=metadata_io_limit, supervised_train_bounds=supervised_train_bounds,
                     split_bounds=split_bounds, loader_spec=loader_spec)


@dataclass(frozen=True)
class PreparedGeneration:
    spec: BindingSpec
    bundle: FrozenSampleBundle
    production: ProductionResult
    store: tuple[tuple[str, FrozenArray], ...]
    store_digest: str
    generation_digest: str
    report_json: str
    config_json: str


def _store_digest(store: tuple[tuple[str, FrozenArray], ...]) -> str:
    return _digest([(name, arr.dtype, arr.shape, hashlib.sha256(arr.data).hexdigest())
                    for name, arr in store])


def _immutable_binding(value: Any) -> None:
    """Require immutable runtime fields in the retained foundation bundle/spec."""
    if type(value) in (str, int, bool, bytes, type(None)):
        return
    if type(value) is tuple:
        for item in value:
            _immutable_binding(item)
        return
    if type(value) in (BindingSpec, BindingSpecV2, SplitBounds, EvidenceRef, FrozenArray, FrozenMetadata, FrozenSampleBundle):
        for item in fields(value):
            _immutable_binding(getattr(value, item.name))
        return
    raise TypeError("binding metadata must retain immutable runtime fields")


def _owned_store(prepared: PreparedGeneration) -> PreparedGeneration:
    """Validate exact layout; copy supported caller buffers into owned bytes."""
    store = prepared.store
    if type(store) is not tuple or any(type(entry) is not tuple or len(entry) != 2 for entry in store):
        raise TypeError("store and store entries must be tuples")
    dates = prepared.bundle.index.get("dates")
    if dates is None:
        raise ValueError("store requires bound source dates")
    n, c = len(dates), len(prepared.bundle.index.codes)
    layout = (("features", "<f4", (n, 80)), ("feature_rows", "<i8", (n,)),
              ("y_ret", "<f4", (n,)), ("y_cls", "<i8", (n,)), ("bins", "<f8", (51,)),
              ("dates", "<M8[D]", (n,)), ("source_rows", "<i8", (n,)),
              ("context", "|b1", (n,)), ("offsets", "<i8", (c+1,)), ("n_per_code", "<i8", (c,)))
    if len(store) != len(layout):
        raise ValueError("store layout differs")
    owned, copied = [], False
    for (name, arr), (expected, dtype, shape) in zip(store, layout, strict=True):
        if type(name) is not str or name != expected or type(arr) is not FrozenArray:
            raise ValueError("store entry schema differs")
        original = arr
        arr = own_array(arr, dtype, shape)
        copied |= arr is not original
        owned.append((name, arr))
    return replace(prepared, store=tuple(owned)) if copied else prepared


def _rss_bytes() -> int:
    """Current resident working set for projecting the next stage."""
    return current_rss()


def _budget(plan: BuildPlan) -> int:
    if sum(p.compressed_bytes for p in plan.passes) > plan.limits.max_compressed_bytes:
        raise ValueError("predicted IO exceeds build limits")
    if plan.estimated_peak_bytes > plan.limits.max_peak_bytes:
        raise ValueError("predicted RSS exceeds build limits")
    if plan.estimated_artifact_bytes is not None and plan.estimated_artifact_bytes > plan.limits.max_artifact_bytes:
        raise ValueError("predicted artifacts exceed build limits")
    peak = peak_rss()
    if peak > plan.limits.max_peak_bytes:
        raise ValueError("actual RSS exceeds build limits")
    return peak


def _source_digest(plan: BuildPlan) -> EvidenceRef:
    source = Path(plan.source_ref.path)
    before = source.stat()
    if (before.st_size, before.st_mtime_ns) != plan.source_stat:
        raise ValueError("source changed since plan")
    evidence = {"source_metadata": json.loads(plan.source_identity_json),
                "inventory_digest": plan.inventory.digest if plan.inventory is not None else None}
    if plan.full_source_sha256:
        hasher, read_bytes = hashlib.sha256(), 0
        with source.open("rb") as stream:
            while read_bytes < before.st_size:
                chunk = stream.read(min(1024**2, before.st_size-read_bytes))
                if not chunk:
                    raise ValueError("source truncated during optional hash")
                hasher.update(chunk)
                read_bytes += len(chunk)
        after_hash = source.stat()
        if (after_hash.st_size, after_hash.st_mtime_ns) != (before.st_size, before.st_mtime_ns):
            raise ValueError("source size changed during optional hash")
        evidence["optional_full_source_sha256"] = hasher.hexdigest()
    return EvidenceRef("source-metadata-inventory", str(source), _digest(evidence), "verified")


def _dependencies() -> tuple[EvidenceRef, ...]:
    root = Path(__file__).resolve().parent
    return tuple(EvidenceRef(name, str(root / name), hashlib.sha256((root / name).read_bytes()).hexdigest(),
                             "verified") for name in (
                                 "reader.py", "labels.py", "scaler.py", "transform_kernel.py",
                                 "schema.py", "cs_mkt.py", "training_binding.py", "training_preflight.py",
                                 "source_inventory.py", "bound_loader.py"))


def _assemble(plan: BuildPlan) -> tuple[Any, dict[str, dict[str, np.ndarray]]]:
    cfg = plan.cfg
    if plan.inventory is None:
        raise ValueError("wide projection requires exact inventory")
    columns = next(p.columns for p in plan.passes if p.name == "features")
    prepaid = (plan.prior_io_bytes + plan.metadata_planning_bytes
               + (plan.source_stat[0] if plan.full_source_sha256 else 0))
    remaining = plan.limits.max_compressed_bytes - prepaid
    if remaining <= 0:
        raise ValueError("no remaining logical projection IO budget")
    projection_limits = replace(plan.limits, max_compressed_bytes=remaining)
    frame, projection_digest, io_report = read_inventory_projection(plan.inventory, cfg, columns, projection_limits)
    io_report["logical_bytes_before_projection"] = prepaid
    if frame.duplicated(["code", "kline_time"]).any():
        raise ValueError("duplicate code/date in source calendar")
    times = frame["kline_time"].to_numpy()
    if np.isnat(times).any() or not (times.astype("datetime64[D]").astype(times.dtype) == times).all():
        raise ValueError("NaT or non-midnight daily source calendar")
    cs = list(DEFAULT_CS_RANK_FEATURES)
    mkt = list(DEFAULT_MKT_FACTOR_FEATURES)
    reader.compute_cross_sectional_rank(frame, cs)
    reader.compute_market_factors(frame, mkt)
    scaler = RelativeScaler(feature_cols=list(plan.feature_cols), add_mask=True)
    assembly = SimpleNamespace(bins=np.asarray(cfg.bins, dtype=np.float64), scaler_stats=scaler,
                               cs_rank_cols=["cs_"+col for col in cs], mkt_factor_cols=mkt,
                               projection_digest=projection_digest, io_report=io_report)
    captured: dict[str, dict[str, np.ndarray]] = {}

    def capture(code: str, group: pd.DataFrame, ret: np.ndarray) -> None:
        opens = group["open"].to_numpy(dtype=np.float64)
        with np.errstate(over="ignore", invalid="ignore"):
            rounded = ret.astype(np.float32)
        valid = np.zeros(len(group), dtype=bool)
        if len(group) > 11:
            valid[:-11] = (np.isfinite(opens[1:-10]) & (opens[1:-10] > 0)
                           & np.isfinite(opens[11:]) & (opens[11:] >= 0)
                           & np.isfinite(rounded[:-11]))
        captured[code] = {"dates": group["kline_time"].to_numpy(dtype="datetime64[D]").copy(),
                          "source_rows": group["_source_row"].to_numpy(dtype=np.int64).copy(),
                          "context": group["_transform_context"].to_numpy(dtype=bool).copy(),
                          "absolute": np.where(valid, rounded, np.nan), "valid": valid}

    reader.build_groups(assembly, frame, cfg, list(plan.feature_cols), capture_contributor=capture)
    for code, start in assembly.index:
        if not captured[code]["valid"][start+59]:
            raise ValueError("canonical sample fails complete label validity; refusing silent sample removal")
    return assembly, captured


def _freeze_generation(plan: BuildPlan, generation: Path, source: EvidenceRef,
                       assembly: Any, captured: dict[str, dict[str, np.ndarray]]) -> PreparedGeneration:
    codes = tuple(captured)
    ids = {code: c for c, code in enumerate(codes)}
    counts = np.asarray([len(captured[c]["dates"]) for c in codes], dtype=np.int64)
    offsets = np.concatenate([np.zeros(1, dtype=np.int64), np.cumsum(counts)])
    dates = np.concatenate([captured[c]["dates"] for c in codes])
    absolute = np.concatenate([captured[c]["absolute"] for c in codes]).astype(np.float64)
    excess = _cross_sectional_excess(dates, absolute)
    features = np.zeros((len(dates), 80), dtype=np.float32)
    feature_rows = np.full(len(dates), -1, dtype=np.int64)
    for c, code in enumerate(codes):
        if code in assembly.groups:
            lo, hi = int(offsets[c]), int(offsets[c+1])
            features[lo:hi] = assembly.groups[code]["features"]
            feature_rows[lo:hi] = np.arange(lo, hi, dtype=np.int64)
    assembly.groups.clear()
    index: dict[str, Any] = {name: np.concatenate([captured[c][name] for c in codes])
             for name in ("dates", "source_rows", "context")}
    valid = np.concatenate([captured[c]["valid"] for c in codes])
    index.update(codes=codes, offsets=offsets, n_per_code=counts,
                 eligible=valid & ~index["context"],
                 window_code_ids=np.asarray([ids[c] for c, _ in assembly.index], dtype=np.int64),
                 window_starts=np.asarray([s for _, s in assembly.index], dtype=np.int64))
    store = tuple((name, _freeze(arr)) for name, arr in {
        "features": features, "feature_rows": feature_rows, "y_ret": excess.astype(np.float32),
        "y_cls": np.digitize(excess, plan.cfg.bins).astype(np.int64),
        "bins": np.asarray(plan.cfg.bins, dtype=np.float64),
        **{k: index[k] for k in ("dates", "source_rows", "context", "offsets", "n_per_code")},
    }.items())
    del features
    content_digest = _store_digest(store)
    dependencies = _dependencies()
    generation_digest = _digest({"store": content_digest, "config": plan.config_digest,
                                 "source": asdict(source), "dependencies": [asdict(d) for d in dependencies],
                                 "generation_ref": str(generation), "columns": plan.output_cols})
    filter_ref = EvidenceRef("all_filtered_source_codes:finite_open_open_u11", str(generation / "report.json"),
                              plan.config_digest, "verified")
    spec = BindingSpec("sample_binding_v1", generation.name, "training", source, dependencies,
                       plan.config_digest, str(generation), generation_digest, 60, 10, "excess",
                       plan.cfg.start_date, plan.cfg.end_date, plan.output_cols, filter_ref, "code,date", "all")
    if plan.split_bounds is not None:
        assert plan.supervised_train_bounds is not None
        values = {f.name: getattr(spec, f.name) for f in fields(BindingSpec)}
        values.update(schema="sample_binding_v2", role=plan.cfg.role,
                      train_start=plan.supervised_train_bounds[0], train_end=plan.supervised_train_bounds[1])
        spec = BindingSpecV2(**values, split_bounds=plan.split_bounds)
    index.update(mapping_source=source, eligibility_source=filter_ref)
    label_days = {str(dates[int(offsets[ids[c]])+s+59]) for c, s in assembly.index}
    candidate_ids, candidate_positions, included = [], [], []
    declared_ids, declared_dates = [], []
    for c, code in enumerate(codes):
        part = captured[code]
        for u, day in enumerate(part["dates"]):
            if str(day) not in label_days:
                continue
            candidate_ids.append(c)
            candidate_positions.append(u)
            included.append(bool(part["valid"][u]))
            if included[-1]:
                declared_ids.append(c)
                declared_dates.append(day)
    contributors = {
        "candidate_code_ids": np.asarray(candidate_ids, dtype=np.int64),
        "candidate_label_positions": np.asarray(candidate_positions, dtype=np.int64),
        "valid": np.asarray(included, dtype=bool),
        "declared_code_ids": np.asarray(declared_ids, dtype=np.int64),
        "declared_label_dates": np.asarray(declared_dates, dtype="datetime64[D]"),
        "universe_source": source, "validity_source": filter_ref,
    }
    bundle = freeze_bundle(spec, index, contributors)
    production = prepare_binding(bundle)
    report = {"status": production.status, "reasons": production.reasons,
              "source_credit": ("optional full-file SHA and selected projection; PIT unverified"
                                if plan.full_source_sha256 else
                                "source metadata/inventory/selected decoded projection only; full source/PIT unverified"),
              "excess_universe": "all_filtered_source_codes", "store_digest": content_digest,
              "generation_digest": generation_digest, "bundle_digest": bundle.digest,
              "loader": plan.cfg.loader, "os_io": "UNKNOWN", "import_io": "UNKNOWN",
              "peak_rss_bytes": _budget(plan), "sample_count": len(assembly.index),
              "projection_io": assembly.io_report, "projection_digest": assembly.projection_digest,
              "inventory_digest": plan.inventory.digest if plan.inventory is not None else None,
              "inventory_ref": plan.inventory.inventory_ref if plan.inventory is not None else None,
              "narrow_io": json.loads(plan.inventory.report_json) if plan.inventory is not None else None,
              "memory_estimates": dict(plan.memory_components),
              "optional_full_source_hash_bytes": plan.source_stat[0] if plan.full_source_sha256 else 0,
               "resume": "unsupported", "meaning": "prepared metadata; no training consumption"}
    if getattr(plan.cfg, "context_membership", reader.LEGACY_CONTEXT_MEMBERSHIP) == reader.PAST_ONLY_CONTEXT_MEMBERSHIP:
        report.update(context_membership=reader.PAST_ONLY_CONTEXT_MEMBERSHIP,
                      source_inventory_schema="source_inventory_past_only_v1")
    return PreparedGeneration(spec, bundle, production, store, content_digest,
                               generation_digest, json.dumps(report, sort_keys=True), plan.config_json)


def build_private_training_generation(plan: BuildPlan, *, generation_ref: str | Path) -> PreparedGeneration:
    """Build into a new exclusive directory; failures never publish completion."""
    _budget(plan)
    if _digest(json.loads(plan.config_json)) != plan.config_digest:
        raise ValueError("plan configuration digest differs")
    generation = _explicit(generation_ref)
    if not generation.parent.is_dir():
        raise ValueError("generation parent must already exist")
    if generation == Path(plan.source_ref.path) or generation in Path(plan.source_ref.path).parents:
        raise ValueError("generation overlaps source")
    generation.mkdir(exist_ok=False)
    prior_artifact_bytes = 0
    try:
        cfg = plan.cfg
        actual_stat = Path(plan.source_ref.path).stat()
        if (actual_stat.st_size, actual_stat.st_mtime_ns) != plan.source_stat:
            raise ValueError("source changed since plan")
        if cfg.exclude_codes:
            actual = hashlib.sha256(Path(cfg.excluded_codes_path).read_bytes()).hexdigest()
            if actual != cfg.excluded_codes_digest:
                raise ValueError("excluded-code filter changed since plan")
        if plan.inventory is None:
            if plan.inventory_plan is None:
                raise ValueError("pending cardinality requires inventory plan")
            narrow_paid = sum(p.compressed_bytes for p in plan.passes if p.name in ("positions", "metadata"))
            prior_actual = plan.metadata_planning_bytes
            inventory = build_source_inventory(plan.inventory_plan, inventory_ref=generation / "source_inventory")
            prior_actual += json.loads(inventory.report_json)["logical_read_bytes"]
            prior_artifact_bytes = sum(p.stat().st_size for p in Path(inventory.inventory_ref).iterdir() if p.is_file())
            plan = plan_source_build(plan.source_ref.path, cfg, plan.limits, inventory=inventory,
                                      full_source_sha256=plan.full_source_sha256,
                                      supervised_train_bounds=plan.supervised_train_bounds,
                                      split_bounds=plan.split_bounds, loader_spec=plan.loader_spec)
            if narrow_paid + sum(p.compressed_bytes for p in plan.passes) > plan.limits.max_compressed_bytes:
                raise ValueError("combined narrow/wide IO exceeds build limits")
            plan = replace(plan, prior_io_bytes=prior_actual)
            assert plan.estimated_artifact_bytes is not None
            plan = replace(plan, estimated_artifact_bytes=plan.estimated_artifact_bytes+prior_artifact_bytes)
        _budget(plan)
        source = _source_digest(plan)
        assembly, captured = _assemble(plan)
        _budget(plan)
        source = replace(source, name="source-inventory-selected-projection",
                         digest=_digest({"source": asdict(source), "projection": assembly.projection_digest}))
        after = Path(source.path).stat()
        if (after.st_size, after.st_mtime_ns) != plan.source_stat:
            raise ValueError("source changed during build")
        if cfg.exclude_codes:
            actual = hashlib.sha256(Path(cfg.excluded_codes_path).read_bytes()).hexdigest()
            if actual != cfg.excluded_codes_digest:
                raise ValueError("excluded-code filter changed during build")
        prepared = _freeze_generation(plan, generation, source, assembly, captured)
        layout = {name: {"dtype": arr.dtype, "shape": arr.shape} for name, arr in prepared.store}
        layout_json = json.dumps(layout, sort_keys=True)
        complete_json = json.dumps({"generation_digest": prepared.generation_digest})
        artifact_bytes = (sum(len(arr.data) for _, arr in prepared.store) + len(prepared.report_json.encode())
                          + len(layout_json.encode()) + len(complete_json.encode()) + prior_artifact_bytes)
        if artifact_bytes > plan.limits.max_artifact_bytes:
            raise ValueError("actual artifacts exceed build limits")
        for name, arr in prepared.store:
            (generation / (name + ".bytes")).write_bytes(arr.data)
        (generation / "layout.json").write_text(layout_json, encoding="utf-8")
        (generation / "report.json").write_text(prepared.report_json, encoding="utf-8")
        _budget(plan)
        if prepared.production.status == "PASS":
            pending = generation / "complete.pending"
            pending.write_text(complete_json, encoding="utf-8")
            pending.replace(generation / "complete.json")
        return prepared
    except Exception as exc:
        (generation / "report.json").write_text(json.dumps({"status": "FAIL", "reason": str(exc)}), encoding="utf-8")
        raise


@dataclass(frozen=True)
class BoundDataset(Dataset):
    """Windows are materialized only per item/bounded batch, from this binding."""
    bound: BoundConsumer
    prepared: PreparedGeneration
    batch_size: int
    expected_role: str | None = None
    _receipt: Receipt = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if type(self.prepared) is not PreparedGeneration or type(self.bound) is not BoundConsumer:
            raise TypeError("consumer requires PreparedGeneration and BoundConsumer")
        if self.bound.bundle is not self.prepared.bundle:
            raise ValueError("consumer and prepared bundle object differ")
        prepared, _, receipt = _validated_prepared(self.prepared, self.expected_role)
        config = json.loads(prepared.config_json)
        if type(self.batch_size) is not int or self.batch_size != config["loader"]["batch_size"]:
            raise ValueError("batch size differs from frozen policy")
        object.__setattr__(self, "prepared", prepared)
        object.__setattr__(self, "_receipt", receipt)

    def __len__(self) -> int:
        starts = self.bound.bundle.index.get("window_starts")
        assert starts is not None
        return len(starts)

    @property
    def num_features(self) -> int:
        return len(self.bound.bundle.spec.feature_cols)

    @property
    def preprocessing_metadata(self) -> dict[str, Any]:
        spec = self.bound.bundle.spec
        cfg = json.loads(self.prepared.config_json)
        kernels = tuple((ref.name, ref.digest) for ref in spec.dependencies if ref.name in (
            "scaler.py", "transform_kernel.py", "schema.py", "cs_mkt.py", "labels.py", "reader.py",
            "training_preflight.py", "source_inventory.py"))
        metadata = {"normalize": cfg["normalize"], "normalizer_class": RelativeScaler.__name__,
                "feature_cols": spec.feature_cols, "seq_len": spec.seq_len, "horizon": spec.horizon,
                "label_mode": spec.label_mode, "excess_universe": cfg["excess_universe"],
                "bins": tuple(float(x) for x in dict(self.prepared.store)["bins"].view()),
                "y_ret_clip": (-.5, .5), "kernels": kernels,
                "filter_is_trading": cfg["filter_is_trading"], "exclude_codes": cfg["exclude_codes"],
                "excluded_codes_digest": cfg.get("excluded_codes_digest"),
                 "cs_rank": cfg["cs_rank"], "mkt_factors": cfg["mkt_factors"]}
        if cfg.get("context_membership", reader.LEGACY_CONTEXT_MEMBERSHIP) == reader.PAST_ONLY_CONTEXT_MEMBERSHIP:
            metadata.update(context_membership=reader.PAST_ONLY_CONTEXT_MEMBERSHIP,
                            source_inventory_schema="source_inventory_past_only_v1")
        return metadata

    @property
    def preprocessing_id(self) -> str:
        return _digest(self.preprocessing_metadata)

    def _label_rows(self, sample_ids: tuple[str, ...] | None) -> np.ndarray:
        if sample_ids is None:
            indices = np.arange(len(self), dtype=np.int64)
        else:
            if type(sample_ids) is not tuple:
                raise TypeError("sample ids must be a canonical decimal string tuple")
            values = []
            for value in sample_ids:
                if type(value) is not str:
                    raise ValueError("sample id must be canonical decimal string")
                index = int(value)
                if value != str(index) or not 0 <= index < len(self):
                    raise ValueError("sample id is noncanonical or outside bound dataset")
                values.append(index)
            indices = np.asarray(values, dtype=np.int64)
        meta = self.bound.bundle.index
        ids, offsets, starts = (meta.get(k) for k in ("window_code_ids", "offsets", "window_starts"))
        assert ids is not None and offsets is not None and starts is not None
        return offsets[ids[indices]] + starts[indices] + self.bound.bundle.spec.seq_len-1

    def label_dates(self, sample_ids: tuple[str, ...] | None = None) -> tuple[str, ...]:
        dates = self.bound.bundle.index.get("dates")
        assert dates is not None
        return tuple(str(day) for day in dates[self._label_rows(sample_ids)])

    def label_returns(self, sample_ids: tuple[str, ...] | None = None) -> np.ndarray:
        values = dict(self.prepared.store)["y_ret"].view()[self._label_rows(sample_ids)]
        return np.clip(values, -.5, .5).astype(np.float32, copy=True)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        sample = self.bound.sample(i)
        index = self.bound.bundle.index
        offsets = index.get("offsets")
        ids = index.get("window_code_ids")
        assert offsets is not None and ids is not None
        offset = int(offsets[int(ids[i])])
        arrays = dict(self.prepared.store)
        rows = arrays["feature_rows"].view()[offset+sample.start:offset+sample.start+60]
        if (rows < 0).any():
            raise ValueError("sample feature-row mapping unavailable")
        window = arrays["features"].view()[rows].T.copy()
        u = offset + sample.label_position
        return (torch.from_numpy(window),
                torch.tensor(int(arrays["y_cls"].view()[u]), dtype=torch.int64),
                torch.tensor(float(np.clip(arrays["y_ret"].view()[u], -.5, .5)), dtype=torch.float32))

    def __getitems__(self, indices: list[int]) -> list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        if len(indices) > self.batch_size:
            raise ValueError("requested batch exceeds frozen batch bound")
        return [self[i] for i in indices]

    def dataloader(self) -> DataLoader:
        """v1 fixed sequential loader; v2 uses the generation's frozen LoaderSpec."""
        if type(self.prepared.spec) is BindingSpecV2:
            from data.bound_loader import make_bound_loader

            return make_bound_loader(self)
        generator = torch.Generator(device="cpu").manual_seed(0)
        return DataLoader(self, batch_size=self.batch_size, shuffle=False, drop_last=False,
                          num_workers=0, pin_memory=False, generator=generator)


def _validated_prepared(prepared: PreparedGeneration, expected_role: str | None = None
                         ) -> tuple[PreparedGeneration, BoundConsumer, Receipt]:
    """One construction-time association check for every public consumer path."""
    if type(prepared) is not PreparedGeneration:
        raise TypeError("prepared must be PreparedGeneration")
    for name in ("config_json", "report_json", "store_digest", "generation_digest"):
        if type(getattr(prepared, name)) is not str:
            raise TypeError("prepared scalar metadata must be immutable strings")
    _immutable_binding(prepared.bundle)
    _immutable_binding(prepared.spec)
    prepared = _owned_store(prepared)
    if _store_digest(prepared.store) != prepared.store_digest:
        raise ValueError("store content digest differs")
    if _digest(json.loads(prepared.config_json)) != prepared.spec.config_digest:
        raise ValueError("config digest differs")
    config = json.loads(prepared.config_json)
    membership = reader.context_membership_for(SimpleNamespace(**config))
    expected_schema = "source_inventory_past_only_v1" if membership == reader.PAST_ONLY_CONTEXT_MEMBERSHIP else None
    if config.get("source_inventory_schema") != expected_schema:
        raise ValueError("prepared inventory schema/context membership differs")
    if type(prepared.spec) is BindingSpecV2:
        config = json.loads(prepared.config_json)
        spec = prepared.spec
        if (expected_role is None or expected_role != spec.role or config.get("binding_schema") != spec.schema
                or config.get("role") != spec.role or config.get("split_bounds") != asdict(spec.split_bounds)
                or config.get("supervised_train_bounds") != [spec.train_start, spec.train_end]):
            raise ValueError("v2 expected role/split/config differs")
        LoaderSpec.from_config(config["loader"])
    if prepared.spec.source is None:
        raise ValueError("generation source missing")
    generation_digest = _digest({"store": prepared.store_digest, "config": prepared.spec.config_digest,
                                 "source": asdict(prepared.spec.source),
                                 "dependencies": [asdict(d) for d in prepared.spec.dependencies],
                                 "generation_ref": prepared.spec.generation_ref,
                                 "columns": prepared.spec.feature_cols})
    if (generation_digest != prepared.generation_digest
            or prepared.generation_digest != prepared.spec.generation_digest
            or prepared.spec != prepared.bundle.spec):
        raise ValueError("generation/spec/store association differs")
    result = bind_consumer(prepared.bundle, prepared.production, prepared.spec, prepared.generation_digest,
                           expected_role=expected_role)
    if result.status != "PASS" or result.bound is None or result.receipt is None:
        raise ValueError(f"{result.status}: {'; '.join(result.reasons)}")
    return prepared, result.bound, result.receipt


def bind_prepared_dataset(prepared: PreparedGeneration, expected_spec: BindingSpec,
                          expected_generation_digest: str, *, expected_role: str | None = None
                          ) -> tuple[BoundDataset, Receipt]:
    """Return a dataset and binding-only receipt iff the same frozen bundle passes."""
    if type(prepared) is not PreparedGeneration:
        raise TypeError("prepared must be PreparedGeneration")
    if prepared.spec != expected_spec:
        raise ValueError("expected spec differs")
    if prepared.generation_digest != expected_generation_digest:
        raise ValueError("expected generation digest differs")
    try:
        config = json.loads(prepared.config_json)
        batch_size = config["loader"]["batch_size"]
    except (TypeError, ValueError, KeyError) as exc:
        raise ValueError("invalid prepared loader configuration") from exc
    dataset = BoundDataset(BoundConsumer(prepared.bundle), prepared, batch_size, expected_role=expected_role)
    return dataset, dataset._receipt
