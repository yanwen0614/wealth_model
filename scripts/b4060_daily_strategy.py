"""Read-only daily strategy inference and append-only ledger for ``B4060_robust_v2``.

Production entry point for the CNN side of the B4060 daily workflow. Feature
computation and export live in ``quant-dev`` (``scripts/export_b4060_panel.py``);
this script only verifies the sealed baseline bundle and consumes the exported
feature files (``<export-root>/panel`` + ``p_style_idx.parquet`` or
``<export-root>/daily/<YYYY-MM-DD>``). No future rows or labels are read.

One-click verification of all 29 SHA-256 tracked files in
``artifacts/baseline/b4060_robust_v2/`` is followed by single-day inference
using only the target date's feature slice and the target date's ``tier2e_panel``
row.

Daily input contract
--------------------
``--export-root`` defaults to ``<QUANT_DATA_ROOT or ~/code/quant-data>/<env>/train_data_b4060``
(``--env`` defaults to ``QUANT_DB_ENV`` or ``prd``). The layout is produced by
``quant-dev/scripts/export_b4060_panel.py``::

    <export-root>/panel/{meta.json,dates.npy,codes.npy,X_f71.npy,X_extra.npy,X_pitfin.npy}
    <export-root>/p_style_idx.parquet          # 46 P_style_idx columns, keyed by date
    <export-root>/daily/<YYYY-MM-DD>/X_day.npy # float32 [n_stocks, 170], columns == feature_cols
    <export-root>/daily/<YYYY-MM-DD>/codes.npy # unicode [n_stocks]
    <export-root>/daily/<YYYY-MM-DD>/day_meta.json
        # {"date", "feature_cols": [...170...], "tier2e": {...46 P_style_idx...}}

The panel slice is used when no daily snapshot exists for the target date.
Snapshot ``feature_cols`` must exactly equal ``f71_cols + extra_cols + pit_cols``
from the reference panel ``meta.json``; ``tier2e`` must contain every
``P_style_idx`` feature. A snapshot directory takes precedence over the panel
cache when present; malformed snapshots fail closed instead of falling back.
Individual paths can still be overridden with ``--panel-dir`` /
``--tier2e-panel`` / ``--daily-snapshot-root`` (``--no-daily-snapshot`` forces
the panel path).

Outputs
-------
Writes an idempotent day-keyed ledger under ``--out-dir`` (default
``<cnn-repo>/logs/b4060_daily_strategy``): ``ledger.jsonl`` (one deterministic
JSON record per date) and ``ledger.json`` (sorted record array); the record
contains ``candidates_top10`` and ``target_exposure``. Re-running the same date
with identical output is a no-op; a conflicting record for the same date fails
closed. ``gru_l60_2l_h64`` is recorded as a shadow control only: cached fold
predictions are attached when the date exists in
``logs/research_cache_20261227/cash_deep_gpu/preds.json``; new dates are marked
unavailable because no checkpoint is saved in the cache.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
from datetime import date as _date
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import torch
import xgboost as xgb

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from config.paths import join_z, resolve_z_root
from scripts.research.eval_cash_joint_rank import CrossSectionalCashTransformer, _apply_norm
from scripts.research.walkforward_b4060_robust import _daily_centered_rank

DEFAULT_BUNDLE_DIR = str(REPO_ROOT / "artifacts" / "baseline" / "b4060_robust_v2")
DEFAULT_GRU_PREDS = str(REPO_ROOT / "logs" / "research_cache_20261227" / "cash_deep_gpu" / "preds.json")
DEFAULT_OUT_DIR = str(REPO_ROOT / "logs" / "b4060_daily_strategy")
DEFAULT_EXPORT_ENV = "prd"
GRU_SHADOW_KEY = "P_style_idx__gru_l60_2l_h64"
LEDGER_SCHEMA_VERSION = "p1_shadow_ledger_v1"

SECTIONS: tuple[str, ...] = (
    "exp_fix100",
    "hy_fix60",
    "cash_rank_r1_def_es",
    "cash_radar_c_attn",
)
QUANTILE_KEYS: tuple[str, ...] = ("20", "40", "60", "80", "90")
PRESET_SPECS: dict[str, tuple[str, str, float]] = {
    "q20_q90_f00": ("20", "90", 0.0),
    "q60_q90_f00": ("60", "90", 0.0),
    "q20_q90_f50": ("20", "90", 0.5),
}
REQUIRED_OPEN_GATES: tuple[str, ...] = (
    "st_verification=unverifiable",
    "holding_period_dividend_tax_ledger_pending (static 20% stress only)",
    "criterion_8_spearman_below_0.50",
    "F12_adjusted_fallback",
    "no_post_2026-12-18_forward_data",
    "c_attn_quantiles_from_oos_test_folds_not_train_oof",
)
ACCEPTANCE_2026_12_18: dict[str, float] = {
    "q20_to_0pct": 0.9684,
    "q60_to_0pct": 1.0,
    "soft_floor_50": 0.9842,
}


class ShadowError(RuntimeError):
    """Fail-closed contract violation for shadow inference / ledger."""


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _sha256_json(obj: Any) -> str:
    payload = json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _sha256_array_bytes(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def parse_date(value: str) -> str:
    try:
        parsed = _date.fromisoformat(value)
    except ValueError as exc:
        raise ShadowError(f"invalid date {value!r}; expected YYYY-MM-DD") from exc
    if parsed.isoformat() != value:
        raise ShadowError(f"non-canonical date {value!r}; expected YYYY-MM-DD")
    return value


def resolve_env(cli_env: str | None, environ: dict[str, str] | None = None) -> str:
    """Resolve export environment: CLI > QUANT_DB_ENV > prd; normalize/validate dev/prd."""
    source = os.environ if environ is None else environ
    raw = cli_env if cli_env is not None and str(cli_env).strip() else source.get("QUANT_DB_ENV", "")
    env = str(raw).strip().lower() or DEFAULT_EXPORT_ENV
    if env not in {"dev", "prd"}:
        raise ShadowError(f"invalid env {env!r}; expected dev or prd")
    return env


def default_export_root(env: str, *, env_root: str | None = None) -> Path:
    """Resolve quant-dev export root ``<data-root>/<env>/train_data_b4060``."""
    z_root = resolve_z_root(env_root=env_root)
    return Path(join_z(z_root, env, "train_data_b4060"))


def _require(cond: bool, message: str) -> None:
    if not cond:
        raise ShadowError(message)


def _check_quantiles(q: Any, label: str) -> None:
    _require(isinstance(q, dict), f"manifest {label} must be a dict")
    for key in QUANTILE_KEYS:
        _require(key in q, f"manifest {label} missing quantile {key}")
        _require(isinstance(q[key], (int, float)) and math.isfinite(float(q[key])), f"manifest {label}[{key}] non-finite")
    vals = [float(q[k]) for k in QUANTILE_KEYS]
    _require(all(vals[i] <= vals[i + 1] for i in range(len(vals) - 1)), f"manifest {label} quantiles not monotonic")


def _check_manifest_fields(manifest: dict[str, Any]) -> None:
    for key in ("bundle_name", "cutoff_date", "total_model_files", "strategy", "open_gates", *SECTIONS, "smoke_check"):
        _require(key in manifest, f"manifest missing required field {key!r}")
    _require(manifest["bundle_name"] == "B4060_robust_v2", f"unexpected bundle_name {manifest['bundle_name']!r}")
    _require(manifest["total_model_files"] == 28, f"unexpected total_model_files {manifest['total_model_files']!r}")
    parse_date(str(manifest["cutoff_date"]))
    _require(manifest.get("guard_days") == 11, f"unexpected guard_days {manifest.get('guard_days')!r}")

    strategy = manifest["strategy"]
    _require(isinstance(strategy, dict), "manifest strategy must be a dict")
    _require(abs(float(strategy.get("w_exp", -1.0)) - 0.40) < 1e-12, "manifest strategy.w_exp must be 0.40")
    _require(float(strategy.get("min_amt_pct", -1.0)) == 0.10, "manifest strategy.min_amt_pct must be 0.10")
    _require(float(strategy.get("min_price", -1.0)) == 2.0, "manifest strategy.min_price must be 2.0")
    _require(int(strategy.get("max_holdings", -1)) == 10, "manifest strategy.max_holdings must be 10")
    policy = strategy.get("exposure_policy", {})
    _require(policy.get("mode") == "cautious_min", "manifest exposure_policy.mode must be cautious_min")
    _require(policy.get("preset") in PRESET_SPECS, f"unknown default preset {policy.get('preset')!r}")
    _require(policy.get("lo_q") == "20" and policy.get("hi_q") == "90" and float(policy.get("floor", -1)) == 0.0,
             "manifest default policy must be q20->q90 floor 0%")
    alt = policy.get("alternate_presets", {})
    _require(isinstance(alt, dict) and set(alt) == {"balanced", "soft_floor_50"}, "manifest alternate_presets mismatch")
    _require(alt["balanced"].get("lo_q") == "60" and alt["balanced"].get("hi_q") == "90"
             and float(alt["balanced"].get("floor", -1)) == 0.0, "manifest balanced preset mismatch")
    _require(alt["soft_floor_50"].get("lo_q") == "20" and alt["soft_floor_50"].get("hi_q") == "90"
             and float(alt["soft_floor_50"].get("floor", -1)) == 0.5, "manifest soft_floor_50 preset mismatch")

    expected: dict[str, tuple[int, str]] = {
        "exp_fix100": (10, ".ubj"),
        "hy_fix60": (10, ".ubj"),
        "cash_rank_r1_def_es": (5, ".ubj"),
        "cash_radar_c_attn": (3, ".pt"),
    }
    total_files = 0
    for sec, (n_seeds, ext) in expected.items():
        info = manifest[sec]
        _require(isinstance(info, dict), f"manifest section {sec} must be a dict")
        seeds = info.get("seeds")
        _require(isinstance(seeds, list) and len(seeds) == n_seeds, f"manifest {sec}.seeds length mismatch")
        _require(len(set(seeds)) == len(seeds), f"manifest {sec}.seeds duplicates")
        files = info.get("files_sha256")
        _require(isinstance(files, dict), f"manifest {sec}.files_sha256 missing")
        want = {f"{sec}/s{s}{ext}" for s in seeds}
        if sec == "cash_radar_c_attn":
            want.add(f"{sec}/norm_stats.npz")
        _require(set(files) == want, f"manifest {sec}.files_sha256 keys mismatch")
        for rel, sha in files.items():
            _require(isinstance(sha, str) and len(sha) == 64 and all(c in "0123456789abcdef" for c in sha),
                     f"manifest {sec} invalid sha for {rel}")
        total_files += len(files)
    _require(total_files == 29, f"expected 29 SHA-256 entries, found {total_files}")
    _require(total_files - 1 == 28, "expected 28 model files plus norm_stats")

    r1 = manifest["cash_rank_r1_def_es"]
    r2 = manifest["cash_radar_c_attn"]
    feat_r1 = r1.get("feature_cols")
    feat_r2 = r2.get("cash_feature_cols")
    _require(isinstance(feat_r1, list) and len(feat_r1) == 46 and len(set(feat_r1)) == 46,
             "manifest r1 feature_cols must have 46 unique columns")
    _require(feat_r2 == feat_r1, "manifest r2 cash_feature_cols must equal r1 feature_cols")
    _require(int(r2.get("n_stock_cols", -1)) == 170, "manifest r2 n_stock_cols must be 170")
    medians = r1.get("medians_per_block")
    _require(isinstance(medians, list) and len(medians) == len(r1["seeds"]),
             "manifest r1 medians_per_block block count mismatch")
    for i, row in enumerate(medians):
        _require(isinstance(row, list) and len(row) == len(feat_r1), f"manifest r1 medians block {i} wrong length")
    _check_quantiles(r1.get("purged_oof_quantiles"), "cash_rank_r1_def_es.purged_oof_quantiles")
    _check_quantiles(r2.get("causal_c_z_top100_quantiles"), "cash_radar_c_attn.causal_c_z_top100_quantiles")
    _require(int(r2.get("quantile_history_days", 0)) > 0, "manifest r2 quantile_history_days must be positive")
    qsource = str(r2.get("quantile_source", ""))
    _require("test folds" in qsource and "train-OOF" in qsource,
             "manifest r2 quantile_source must disclose test-fold source and train-OOF expansion")

    gates = manifest.get("open_gates")
    _require(isinstance(gates, list), "manifest open_gates must be a list")
    for gate in REQUIRED_OPEN_GATES:
        _require(gate in gates, f"manifest open_gates missing {gate!r}")

    smoke = manifest["smoke_check"]
    _require(isinstance(smoke, dict), "manifest smoke_check must be a dict")
    _require(smoke.get("smoke_date") == manifest["cutoff_date"], "manifest smoke_check.smoke_date != cutoff_date")
    _require(smoke.get("sha256_files_verified") == 29, "manifest smoke_check.sha256_files_verified != 29")
    _require(smoke.get("model_files_loaded") == 28, "manifest smoke_check.model_files_loaded != 28")


def verify_bundle(bundle_dir: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """Verify manifest sanity plus all 29 SHA-256 entries; raise ShadowError on any mismatch."""
    bundle_dir = Path(bundle_dir)
    manifest_path = bundle_dir / "manifest.json"
    _require(manifest_path.is_file(), f"bundle manifest not found: {manifest_path}")
    manifest_bytes = manifest_path.read_bytes()
    try:
        manifest = json.loads(manifest_bytes.decode("utf-8"))
    except Exception as exc:
        raise ShadowError(f"manifest is not valid JSON: {manifest_path}: {exc}") from exc
    _require(isinstance(manifest, dict), "manifest root must be an object")
    _check_manifest_fields(manifest)

    tracked: set[str] = set()
    section_counts: dict[str, int] = {}
    for sec in SECTIONS:
        files = manifest[sec]["files_sha256"]
        section_counts[sec] = len(files)
        for rel, expected_sha in files.items():
            tracked.add(rel)
            path = bundle_dir / rel
            _require(path.is_file(), f"tracked bundle file missing: {rel}")
            got = _sha256_file(path)
            _require(got == expected_sha, f"SHA-256 mismatch for {rel}: got {got} != expected {expected_sha}")

    on_disk = {
        p.relative_to(bundle_dir).as_posix()
        for p in bundle_dir.rglob("*")
        if p.is_file() and p.relative_to(bundle_dir).as_posix() != "manifest.json"
    }
    extra = sorted(on_disk - tracked)
    missing = sorted(tracked - on_disk)
    _require(not extra, f"unexpected untracked files in bundle: {extra}")
    _require(not missing, f"tracked files missing from bundle: {missing}")

    report = {
        "passed": True,
        "bundle_dir": bundle_dir.as_posix(),
        "bundle_name": manifest["bundle_name"],
        "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
        "manifest_fields_ok": True,
        "sha256_files_verified": len(tracked),
        "expected_sha256_entries": 29,
        "model_files": len(tracked) - 1,
        "expected_model_files": 28,
        "section_files": section_counts,
        "unexpected_files": extra,
        "missing_files": missing,
        "cutoff_date": manifest["cutoff_date"],
    }
    return manifest, report


def load_reference_schema(panel_dir: Path, manifest: dict[str, Any]) -> dict[str, Any]:
    panel_dir = Path(panel_dir)
    meta_path = panel_dir / "meta.json"
    _require(meta_path.is_file(), f"reference panel meta not found: {meta_path}")
    meta_bytes = meta_path.read_bytes()
    try:
        meta = json.loads(meta_bytes.decode("utf-8"))
    except Exception as exc:
        raise ShadowError(f"invalid panel meta JSON: {meta_path}: {exc}") from exc
    for key in ("f71_cols", "extra_cols", "pit_cols"):
        _require(isinstance(meta.get(key), list) and meta[key], f"panel meta missing {key}")
    f71 = list(meta["f71_cols"])
    extra = list(meta["extra_cols"])
    pit = list(meta["pit_cols"])
    cols = [*f71, *extra, *pit]
    _require(len(cols) == len(set(cols)), "reference schema has duplicate columns")
    n_expected = int(manifest["cash_radar_c_attn"]["n_stock_cols"])
    _require(len(cols) == n_expected, f"reference schema has {len(cols)} cols != {n_expected}")
    r1_cols = list(manifest["cash_rank_r1_def_es"]["feature_cols"])
    _require(r1_cols == list(manifest["cash_radar_c_attn"]["cash_feature_cols"]), "manifest r1/r2 feature cols differ")
    for col in ("cs_log_amt_20d", "log_raw_price"):
        _require(col in cols, f"reference schema missing required eligibility column {col!r}")
    return {
        "meta": meta,
        "feature_cols": cols,
        "feature_cols_count": len(cols),
        "feature_cols_sha256": _sha256_json(cols),
        "panel_meta_sha256": hashlib.sha256(meta_bytes).hexdigest(),
        "r1_feature_cols": r1_cols,
        "amt_idx": cols.index("cs_log_amt_20d"),
        "price_idx": cols.index("log_raw_price"),
        "f71_count": len(f71),
        "extra_count": len(extra),
        "pit_count": len(pit),
    }


def _load_panel_day_slice(panel_dir: Path, date_str: str, schema: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    dates_path = panel_dir / "dates.npy"
    codes_path = panel_dir / "codes.npy"
    _require(dates_path.is_file() and codes_path.is_file(), f"panel cache incomplete under {panel_dir}")
    dates = np.load(dates_path, mmap_mode="r")
    target = np.datetime64(date_str, "D")
    a = int(np.searchsorted(dates, target, side="left"))
    b = int(np.searchsorted(dates, target, side="right"))
    if b <= a:
        raise ShadowError(
            f"fail closed: date {date_str} not found in panel cache {panel_dir}; "
            "provide --daily-snapshot-root/<YYYY-MM-DD> per the daily snapshot contract"
        )
    _require(str(dates[a])[:10] == date_str and str(dates[b - 1])[:10] == date_str,
             f"panel date slice mismatch for {date_str}")
    x1 = np.load(panel_dir / "X_f71.npy", mmap_mode="r")[a:b]
    x2 = np.load(panel_dir / "X_extra.npy", mmap_mode="r")[a:b]
    x3 = np.load(panel_dir / "X_pitfin.npy", mmap_mode="r")[a:b]
    _require(x1.shape[1] == schema["f71_count"], f"X_f71 columns {x1.shape[1]} != {schema['f71_count']}")
    _require(x2.shape[1] == schema["extra_count"], f"X_extra columns {x2.shape[1]} != {schema['extra_count']}")
    _require(x3.shape[1] == schema["pit_count"], f"X_pitfin columns {x3.shape[1]} != {schema['pit_count']}")
    n = b - a
    x_day = np.empty((n, schema["feature_cols_count"]), dtype=np.float32)
    c1 = schema["f71_count"]
    c2 = c1 + schema["extra_count"]
    x_day[:, :c1] = np.asarray(x1, dtype=np.float32)
    x_day[:, c1:c2] = np.asarray(x2, dtype=np.float32)
    x_day[:, c2:] = np.asarray(x3, dtype=np.float32)
    codes = np.asarray(np.load(codes_path, mmap_mode="r")[a:b]).astype(str)
    return x_day, codes


def _load_tier2e_row(tier2e_panel: Path, date_str: str, r1_cols: list[str]) -> np.ndarray:
    _require(tier2e_panel.is_file(), f"tier2e_panel not found: {tier2e_panel}")
    try:
        table = pq.read_table(
            tier2e_panel,
            columns=["date", *r1_cols],
            filters=[("date", "==", date_str)],
        )
    except Exception as exc:
        raise ShadowError(f"failed reading tier2e_panel row for {date_str}: {tier2e_panel}: {exc}") from exc
    df = table.to_pandas()
    _require(len(df) == 1, f"tier2e_panel expected exactly 1 row for {date_str}, got {len(df)}")
    _require(str(df["date"].iloc[0])[:10] == date_str, f"tier2e_panel returned wrong date for {date_str}")
    vals = df[r1_cols].to_numpy(dtype=np.float64)[0]
    _require(len(vals) == len(r1_cols), "tier2e row feature length mismatch")
    return vals


def _load_snapshot(date_str: str, snapshot_root: Path, schema: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    snap_dir = snapshot_root / date_str
    required = ("X_day.npy", "codes.npy", "day_meta.json")
    missing = [f for f in required if not (snap_dir / f).is_file()]
    _require(not missing, f"daily snapshot {snap_dir} missing files: {missing}")
    try:
        meta = json.loads((snap_dir / "day_meta.json").read_text(encoding="utf-8"))
    except Exception as exc:
        raise ShadowError(f"invalid snapshot day_meta.json under {snap_dir}: {exc}") from exc
    _require(isinstance(meta, dict), f"snapshot day_meta.json must be an object: {snap_dir}")
    _require(meta.get("date") == date_str, f"snapshot date mismatch: {meta.get('date')!r} != {date_str!r}")
    feature_cols = meta.get("feature_cols")
    _require(feature_cols == schema["feature_cols"], "snapshot feature_cols do not exactly match reference panel schema")
    x_day = np.load(snap_dir / "X_day.npy", allow_pickle=False)
    _require(x_day.ndim == 2 and x_day.shape[1] == schema["feature_cols_count"],
             f"snapshot X_day.npy shape {x_day.shape} incompatible with schema")
    _require(x_day.dtype == np.float32, f"snapshot X_day.npy dtype must be float32, got {x_day.dtype}")
    codes = np.load(snap_dir / "codes.npy", allow_pickle=False).astype(str)
    _require(codes.ndim == 1 and len(codes) == x_day.shape[0], "snapshot codes length mismatch")
    _require(len(codes) > 0, "snapshot has zero stocks")
    _require(len(np.unique(codes)) == len(codes), "snapshot codes not unique")
    tier = meta.get("tier2e")
    _require(isinstance(tier, dict), "snapshot day_meta.json missing object field 'tier2e'")
    r1_cols = schema["r1_feature_cols"]
    missing_cols = [c for c in r1_cols if c not in tier]
    _require(not missing_cols, f"snapshot tier2e missing columns: {missing_cols}")
    try:
        vals = np.array([float(tier[c]) for c in r1_cols], dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ShadowError(f"snapshot tier2e has non-numeric value: {exc}") from exc
    _require(len(vals) == len(r1_cols), "snapshot tier2e length mismatch")
    return x_day, codes, vals, meta


def _tier2e_identity(date_str: str, r1_cols: list[str], vals: np.ndarray) -> str:
    payload = {
        "date": date_str,
        "feature_cols": r1_cols,
        "values": [None if not math.isfinite(float(v)) else float(v) for v in vals],
    }
    return _sha256_json(payload)


def load_day_inputs(
    date_str: str,
    panel_dir: Path,
    tier2e_panel: Path,
    snapshot_root: Path | None,
    schema: dict[str, Any],
    manifest: dict[str, Any],
) -> dict[str, Any]:
    """Load only the target date's feature slice and tier2e row (fail closed if absent/incomplete)."""
    date_str = parse_date(date_str)
    panel_dir = Path(panel_dir)
    tier2e_panel = Path(tier2e_panel)
    r1_cols = list(schema["r1_feature_cols"])
    if snapshot_root is not None and (Path(snapshot_root) / date_str).exists():
        x_day, codes, t2e_vals, snap_meta = _load_snapshot(date_str, Path(snapshot_root), schema)
        source = "daily_snapshot"
        source_paths = {"snapshot_dir": (Path(snapshot_root) / date_str).as_posix()}
        extra_source: dict[str, Any] = {
            "snapshot_meta_schema_extra": {
                k: snap_meta[k]
                for k in ("as_of", "sources", "producer")
                if k in snap_meta
            }
        }
    else:
        x_day, codes = _load_panel_day_slice(panel_dir, date_str, schema)
        t2e_vals = _load_tier2e_row(tier2e_panel, date_str, r1_cols)
        source = "panel_cache+tier2e_panel"
        source_paths = {
            "panel_dir": panel_dir.as_posix(),
            "tier2e_panel": tier2e_panel.as_posix(),
        }
        extra_source = {}
    _require(len(codes) > 0, f"no stocks for {date_str}")
    _require(len(np.unique(codes)) == len(codes), f"duplicate stock codes for {date_str}")
    _require(np.all(np.isfinite(t2e_vals) | np.isnan(t2e_vals)), f"non-finite non-NaN tier2e values for {date_str}")
    is_post_cutoff = date_str > str(manifest["cutoff_date"])
    return {
        "date": date_str,
        "x_day": x_day,
        "codes": codes,
        "tier2e_values": t2e_vals,
        "source": source,
        "source_paths": source_paths,
        "extra_source": extra_source,
        "identity": {
            "date": date_str,
            "source": source,
            **source_paths,
            "n_stocks": int(len(codes)),
            "feature_cols_count": int(schema["feature_cols_count"]),
            "feature_cols_sha256": schema["feature_cols_sha256"],
            "r1_feature_cols_count": len(r1_cols),
            "x_day_sha256": _sha256_array_bytes(x_day),
            "codes_sha256": _sha256_array_bytes(codes),
            "tier2e_row_sha256": _tier2e_identity(date_str, r1_cols, t2e_vals),
            "causal_input_scope": "target_date_slice_only_no_future_fields",
            "manifest_cutoff_date": str(manifest["cutoff_date"]),
            "post_manifest_cutoff_date": bool(is_post_cutoff),
            "exploratory_in_sample": bool(not is_post_cutoff),
            **extra_source,
        },
    }


def _ramp(val: float, lo: float, hi: float, floor: float) -> float:
    if hi <= lo:
        return floor if val >= hi else 1.0
    if val <= lo:
        return 1.0
    if val >= hi:
        return floor
    return float(1.0 - (1.0 - floor) * ((val - lo) / (hi - lo)))


def _presets_from_signals(
    r1_pred: float,
    r2_z: float,
    q1: dict[str, Any],
    q2: dict[str, Any],
) -> dict[str, dict[str, float]]:
    presets: dict[str, dict[str, float]] = {}
    for pname, (lo_k, hi_k, fl) in PRESET_SPECS.items():
        e1 = _ramp(r1_pred, float(q1[lo_k]), float(q1[hi_k]), fl)
        e2 = _ramp(r2_z, float(q2[lo_k]), float(q2[hi_k]), fl)
        presets[pname] = {
            "r1_exp": round(e1, 4),
            "r2_exp": round(e2, 4),
            "cautious_min_exp": round(min(e1, e2), 4),
        }
    return presets


def _load_gru_shadow(date_str: str, gru_preds_path: Path) -> dict[str, Any]:
    base: dict[str, Any] = {
        "role": "shadow_control_only_not_baseline",
        "model_key": GRU_SHADOW_KEY,
        "source": Path(gru_preds_path).as_posix(),
        "modifies_baseline": False,
        "limitations": [
            "Cached predictions are fold-specific OOF/test outputs, not live model reruns.",
            "No gru_l60_2l_h64 checkpoint is stored in logs/research_cache_20261227/cash_deep_gpu/.",
            "Daily live shadow inference for new dates needs a saved GRU checkpoint or retraining plus a 60-day P_style_idx sequence.",
        ],
    }
    path = Path(gru_preds_path)
    if not path.is_file():
        return {
            **base,
            "status": "unavailable",
            "reason": f"cached gru predictions not found: {path.as_posix()}",
        }
    try:
        preds = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return {
            **base,
            "status": "unavailable",
            "reason": f"failed to parse cached gru predictions: {exc}",
        }
    entry = preds.get(GRU_SHADOW_KEY)
    if not isinstance(entry, dict) or not isinstance(entry.get("folds"), dict):
        return {
            **base,
            "status": "unavailable",
            "reason": f"key {GRU_SHADOW_KEY} missing or malformed in {path.as_posix()}",
        }
    folds = entry["folds"]
    matches: list[dict[str, Any]] = []
    cached_max_date: str | None = None
    for fn, fp in folds.items():
        if not isinstance(fp, dict):
            continue
        dates = [str(x)[:10] for x in fp.get("dates", [])]
        if dates:
            dmax = max(dates)
            cached_max_date = dmax if cached_max_date is None else max(cached_max_date, dmax)
        hit_idxs = [i for i, d in enumerate(dates) if d == date_str]
        if not hit_idxs:
            continue
        preds_list = fp.get("pred", [])
        if len(preds_list) != len(dates):
            continue
        for i in hit_idxs:
            pred = float(preds_list[i])
            q20 = float(fp.get("q20", float("nan")))
            q40 = float(fp.get("q40", float("nan")))
            q80 = float(fp.get("q80", float("nan")))
            q60 = float(fp["q60"]) if "q60" in fp else 0.5 * (q40 + q80)
            q90 = float(fp.get("q90", float("nan")))
            if not all(math.isfinite(v) for v in (pred, q20, q60, q90)):
                continue
            presets = {}
            for pname, (lo_k, hi_k, fl) in PRESET_SPECS.items():
                qmap = {"20": q20, "60": q60, "90": q90}
                exp = _ramp(pred, qmap[lo_k], qmap[hi_k], fl)
                presets[pname] = round(exp, 4)
            matches.append(
                {
                    "fold": fn,
                    "pred": round(pred, 6),
                    "quantiles": {"20": round(q20, 6), "60": round(q60, 6), "90": round(q90, 6)},
                    "exposures": presets,
                    "quantile_source": "preds.json fold entry (per-fold <= val_end purged OOF quantiles)",
                }
            )
    if not matches:
        return {
            **base,
            "status": "unavailable_for_new_date",
            "date": date_str,
            "reason": (
                "No cached gru_l60_2l_h64 prediction for this date and no saved checkpoint for daily inference. "
                "Requires daily 60-day P_style_idx sequence plus saved weights/retrain; baseline unchanged."
            ),
            "required_daily_input": (
                "60 trading days of P_style_idx (46 cols) with a saved fold-matched gru_l60_2l_h64 state_dict"
            ),
            "latest_cached_prediction_date": cached_max_date,
        }
    priority = {"OOD_1M": 0, "F13_POST": 1}
    matches_sorted = sorted(matches, key=lambda m: (priority.get(str(m["fold"]), 9), str(m["fold"])))
    primary = matches_sorted[0]
    return {
        **base,
        "status": "available_cached_fold_prediction",
        "date": date_str,
        "primary_fold": primary["fold"],
        "pred": primary["pred"],
        "quantiles": primary["quantiles"],
        "exposures": primary["exposures"],
        "matches": matches_sorted,
        "quantile_source": primary["quantile_source"],
        "latest_cached_prediction_date": cached_max_date,
    }


def _self_check_2026_12_18(
    date_str: str,
    manifest: dict[str, Any],
    candidates: list[dict[str, Any]],
    identity: dict[str, Any],
    r1_pred: float,
    r2_z: float,
    presets: dict[str, dict[str, float]],
) -> dict[str, Any]:
    if date_str != str(manifest["cutoff_date"]):
        return {"applicable": False, "reason": f"date {date_str} is not manifest cutoff {manifest['cutoff_date']}"}
    ref = manifest["smoke_check"]
    checks: dict[str, bool] = {}
    checks["n_stocks"] = int(identity["n_stocks"]) == int(ref["n_stocks"])
    checks["n_eligible"] = int(identity["n_eligible"]) == int(ref["n_eligible"])
    top10_codes = [c["code"] for c in candidates]
    checks["top10_eligible_codes"] = top10_codes == list(ref["top10_eligible_codes"])
    checks["r1_pred_cash_rank"] = abs(r1_pred - float(ref["r1_pred_cash_rank"])) <= 1e-4
    checks["r2_c_z_top100"] = abs(r2_z - float(ref["r2_c_z_top100"])) <= 1e-4
    for pname, ref_p in ref["presets"].items():
        got_p = presets[pname]
        checks[f"preset_{pname}"] = all(
            abs(float(got_p[k]) - float(ref_p[k])) <= 1e-4
            for k in ("r1_exp", "r2_exp", "cautious_min_exp")
        )
    checks["acceptance_q20_to_0pct"] = abs(presets["q20_q90_f00"]["cautious_min_exp"] - ACCEPTANCE_2026_12_18["q20_to_0pct"]) <= 5e-5
    checks["acceptance_q60_to_0pct"] = abs(presets["q60_q90_f00"]["cautious_min_exp"] - ACCEPTANCE_2026_12_18["q60_to_0pct"]) <= 5e-5
    checks["acceptance_soft_floor_50"] = abs(presets["q20_q90_f50"]["cautious_min_exp"] - ACCEPTANCE_2026_12_18["soft_floor_50"]) <= 5e-5
    failed = [k for k, ok in checks.items() if not ok]
    if failed:
        raise ShadowError(
            f"2026-12-18 self-check failed for {failed}: "
            f"r1={r1_pred:.6f} r2={r2_z:.6f} presets={presets}"
        )
    return {
        "applicable": True,
        "passed": True,
        "reference": "manifest.smoke_check + P1 acceptance numbers",
        "reference_date": str(manifest["cutoff_date"]),
        "observed": {
            "n_stocks": int(identity["n_stocks"]),
            "n_eligible": int(identity["n_eligible"]),
            "top10_eligible_codes": top10_codes,
            "r1_pred_cash_rank": round(r1_pred, 5),
            "r2_c_z_top100": round(r2_z, 5),
            "presets": presets,
        },
        "acceptance_target": ACCEPTANCE_2026_12_18,
        "checks": checks,
    }


def run_shadow_inference(
    date_str: str,
    bundle_dir: Path,
    manifest: dict[str, Any],
    bundle_report: dict[str, Any],
    schema: dict[str, Any],
    day: dict[str, Any],
    gru_preds_path: Path,
) -> dict[str, Any]:
    """Run read-only baseline inference on a loaded target-day input and build ledger record."""
    bundle_dir = Path(bundle_dir)
    date_str = parse_date(date_str)
    _require(day["date"] == date_str, "day input date mismatch")
    x_day = day["x_day"]
    codes = day["codes"]
    n_stocks = len(codes)
    _require(n_stocks > 0, "empty stock day")

    # 1) Stock picker: 10 exp_fix100 + 10 hy_fix60 boosters, 40/60 rank blend.
    dmat = xgb.DMatrix(x_day)
    model_files_loaded = 0

    def _pred_group(sec: str) -> np.ndarray:
        nonlocal model_files_loaded
        seeds = manifest[sec]["seeds"]
        acc = np.zeros(n_stocks, dtype=np.float64)
        for seed in seeds:
            path = bundle_dir / sec / f"s{seed}.ubj"
            bst = xgb.Booster()
            bst.load_model(str(path))
            acc += bst.predict(dmat).astype(np.float64)
            model_files_loaded += 1
        return acc / len(seeds)

    pe = _pred_group("exp_fix100")
    ph = _pred_group("hy_fix60")
    _require(np.all(np.isfinite(pe)) and np.all(np.isfinite(ph)), "non-finite stock picker predictions")
    d_arr = np.full(n_stocks, np.datetime64(date_str, "D"))
    w_exp = float(manifest["strategy"]["w_exp"])
    blend = w_exp * _daily_centered_rank(pe, d_arr) + (1.0 - w_exp) * _daily_centered_rank(ph, d_arr)
    score = _daily_centered_rank(blend, d_arr).astype(np.float64) * 0.05
    _require(np.all(np.isfinite(score)), "non-finite blended stock score")

    amt_pct = x_day[:, schema["amt_idx"]].astype(np.float64)
    pr_val = np.exp(x_day[:, schema["price_idx"]].astype(np.float64))
    eligible = (amt_pct >= float(manifest["strategy"]["min_amt_pct"])) & (
        pr_val >= float(manifest["strategy"]["min_price"])
    )
    n_eligible = int(np.count_nonzero(eligible))
    _require(n_eligible >= int(manifest["strategy"]["max_holdings"]),
             f"fail closed: only {n_eligible} eligible stocks on {date_str}, need >=10")
    order = np.argsort(-score, kind="mergesort")
    top_idx: list[int] = []
    for i in order:
        if eligible[i]:
            top_idx.append(int(i))
            if len(top_idx) == int(manifest["strategy"]["max_holdings"]):
                break
    candidates = [
        {"rank": r + 1, "code": str(codes[i]), "blend_score": round(float(score[i]), 6)}
        for r, i in enumerate(top_idx)
    ]
    top10_codes = [c["code"] for c in candidates]

    # 2) Radar 1: 5 xgb_d2_def_es boosters with per-block median imputation.
    r1_info = manifest["cash_rank_r1_def_es"]
    r1_cols = list(r1_info["feature_cols"])
    xv_raw = np.asarray(day["tier2e_values"], dtype=np.float64)
    _require(len(xv_raw) == len(r1_cols), "tier2e feature length mismatch")
    r1_preds: list[float] = []
    for seed, med in zip(r1_info["seeds"], r1_info["medians_per_block"], strict=True):
        m_arr = np.asarray(med, dtype=np.float64)
        _require(len(m_arr) == len(r1_cols), "r1 median block length mismatch")
        xv = np.where(np.isfinite(xv_raw), xv_raw, m_arr).astype(np.float32).reshape(1, -1)
        bst = xgb.Booster()
        bst.load_model(str(bundle_dir / "cash_rank_r1_def_es" / f"s{seed}.ubj"))
        model_files_loaded += 1
        r1_preds.append(float(np.clip(bst.predict(xgb.DMatrix(xv))[0], 0.0, 1.0)))
    r1_pred = float(np.mean(r1_preds))
    _require(math.isfinite(r1_pred), "non-finite r1_pred_cash_rank")

    # 3) Radar 2: 3 C_attn_lam050 checkpoints + norm_stats.npz.
    r2_info = manifest["cash_radar_c_attn"]
    r2_cols = list(r2_info["cash_feature_cols"])
    _require(r2_cols == r1_cols, "r2 cash_feature_cols != r1 feature_cols")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ns = np.load(bundle_dir / "cash_radar_c_attn" / "norm_stats.npz")
    xs_n = _apply_norm(x_day, ns["q01_s"], ns["q99_s"], ns["mu_s"], ns["sd_s"])
    xc_raw = np.asarray([[float(v) for v in xv_raw]], dtype=np.float32)
    xc_n = _apply_norm(xc_raw, ns["q01_c"], ns["q99_c"], ns["mu_c"], ns["sd_c"])
    tx = torch.from_numpy(xs_n).unsqueeze(0).to(device)
    tc = torch.from_numpy(xc_n).to(device)
    acc_s = np.zeros(n_stocks, dtype=np.float64)
    acc_c = 0.0
    r2_seeds = r2_info["seeds"]
    for seed in r2_seeds:
        model = CrossSectionalCashTransformer(
            n_stock=int(r2_info["n_stock_cols"]),
            n_cash=len(r2_cols),
            d_model=int(r2_info["d_model"]),
            nhead=int(r2_info["nhead"]),
            n_layers=int(r2_info["n_layers"]),
            dropout=0.2,
        ).to(device)
        state = torch.load(bundle_dir / "cash_radar_c_attn" / f"s{seed}.pt", map_location=device, weights_only=True)
        model.load_state_dict(state)
        model.eval()
        with torch.no_grad():
            s_sc, c_sc = model(tx, tc)
        acc_s += s_sc.float().squeeze(0).cpu().numpy() / len(r2_seeds)
        acc_c += float(c_sc.float().item()) / len(r2_seeds)
        model_files_loaded += 1
    _require(np.all(np.isfinite(acc_s)) and math.isfinite(acc_c), "non-finite r2 scores")
    if len(acc_s) == 0:
        raise ShadowError("empty r2 stock scores")
    top_k = min(100, len(acc_s))
    top_med = float(np.median(np.partition(acc_s, -top_k)[-top_k:]))
    std_s = float(np.std(acc_s))
    _require(math.isfinite(std_s) and std_s >= 1e-12, f"degenerate cross-sectional std on {date_str}: {std_s}")
    r2_z = float((acc_c - top_med) / (std_s + 1e-12))
    _require(math.isfinite(r2_z), "non-finite r2_c_z_top100")
    _require(model_files_loaded == int(manifest["total_model_files"]),
             f"loaded {model_files_loaded} model files != {manifest['total_model_files']}")

    # 4) Exposure presets from manifest quantiles.
    q1 = r1_info["purged_oof_quantiles"]
    q2 = r2_info["causal_c_z_top100_quantiles"]
    presets = _presets_from_signals(r1_pred, r2_z, q1, q2)
    default_preset = str(manifest["strategy"]["exposure_policy"]["preset"])
    target_exposure = {
        "q20_to_0pct": presets["q20_q90_f00"]["cautious_min_exp"],
        "q60_to_0pct": presets["q60_q90_f00"]["cautious_min_exp"],
        "soft_floor_50": presets["q20_q90_f50"]["cautious_min_exp"],
        "default_preset": default_preset,
        "default_recommended_exposure": presets[default_preset]["cautious_min_exp"],
    }

    identity = dict(day["identity"])
    identity["n_eligible"] = n_eligible
    self_check = _self_check_2026_12_18(
        date_str, manifest, candidates, identity, r1_pred, r2_z, presets
    )
    shadow = _load_gru_shadow(date_str, Path(gru_preds_path))

    disclosures = [
        "No post-2026-12-18 real forward market panel is present in this environment.",
        "Dates <= manifest.cutoff_date (including 2026-12-18) were seen during exploration, not true forward OOD.",
        "c_attn quantiles are sourced from non-overlapping test folds F1..F13_POST, not train-time OOF.",
        "gru_l60_2l_h64 is a shadow control record only and never alters baseline outputs.",
        "open gates remain: st_verification=unverifiable, static 20% dividend-tax stress, #8 < 0.50, F12 adjusted_fallback.",
    ]
    return {
        "schema_version": LEDGER_SCHEMA_VERSION,
        "date": date_str,
        "bundle": {
            "dir": bundle_dir.as_posix(),
            "bundle_name": manifest["bundle_name"],
            "manifest_sha256": bundle_report["manifest_sha256"],
            "cutoff_date": manifest["cutoff_date"],
            "sha256_check": {
                "passed": bundle_report["passed"],
                "manifest_fields_ok": bundle_report["manifest_fields_ok"],
                "sha256_files_verified": bundle_report["sha256_files_verified"],
                "model_files": bundle_report["model_files"],
                "section_files": bundle_report["section_files"],
            },
            "model_files_loaded": model_files_loaded,
            "model_files_expected": int(manifest["total_model_files"]),
        },
        "data_identity": identity,
        "candidates_top10": candidates,
        "top10_codes": top10_codes,
        "radar": {
            "r1_pred_cash_rank": round(r1_pred, 5),
            "r2_c_z_top100": round(r2_z, 5),
            "r1_quantiles": {k: float(q1[k]) for k in ("20", "60", "90")},
            "r2_quantiles": {k: float(q2[k]) for k in ("20", "60", "90")},
            "fusion": "cautious_min = min(exp_r1_def_es, exp_r2_c_attn)",
        },
        "presets": presets,
        "target_exposure": target_exposure,
        "shadow_gru_l60_2l_h64": shadow,
        "self_check": self_check,
        "open_gates": list(manifest["open_gates"]),
        "disclosures": disclosures,
    }


def _read_ledger_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    records: list[dict[str, Any]] = []
    seen: set[str] = set()
    with path.open("r", encoding="utf-8") as f:
        for lineno, raw in enumerate(f, 1):
            line = raw.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except Exception as exc:
                raise ShadowError(f"corrupt ledger line {lineno} in {path}: {exc}") from exc
            _require(isinstance(obj, dict) and isinstance(obj.get("date"), str),
                     f"invalid ledger record at line {lineno} in {path}")
            d = obj["date"]
            _require(d not in seen, f"duplicate date {d} already in ledger {path}")
            seen.add(d)
            records.append(obj)
    return records


def upsert_records(out_dir: Path, records: list[dict[str, Any]]) -> tuple[list[dict[str, str]], list[dict[str, Any]]]:
    """Idempotently append day-keyed records; identical reruns no-op, conflicting records fail closed."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / "ledger.jsonl"
    json_path = out_dir / "ledger.json"
    existing = _read_ledger_jsonl(jsonl_path)
    by_date: dict[str, dict[str, Any]] = {r["date"]: r for r in existing}
    statuses: list[dict[str, str]] = []
    to_append: list[dict[str, Any]] = []
    for rec in records:
        _require(isinstance(rec, dict) and isinstance(rec.get("date"), str), "record missing date")
        d = rec["date"]
        # Normalize through JSON to compare exactly what would be persisted.
        normalized = json.loads(json.dumps(rec, ensure_ascii=False, allow_nan=False))
        if d in by_date:
            if by_date[d] == normalized:
                statuses.append({"date": d, "status": "unchanged_idempotent"})
                continue
            raise ShadowError(f"ledger conflict for date {d}: existing record differs; refusing overwrite")
        by_date[d] = normalized
        to_append.append(normalized)
        statuses.append({"date": d, "status": "appended"})
    if to_append:
        with jsonl_path.open("a", encoding="utf-8", newline="\n") as f:
            for rec in to_append:
                f.write(json.dumps(rec, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n")
    all_records = [by_date[d] for d in sorted(by_date)]
    payload = {
        "schema_version": LEDGER_SCHEMA_VERSION,
        "n_records": len(all_records),
        "dates": [r["date"] for r in all_records],
        "records": all_records,
    }
    tmp_json = json_path.with_suffix(".json.tmp")
    tmp_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp_json.replace(json_path)
    return statuses, all_records


def _parse_date_args(raw_dates: list[str] | None) -> list[str]:
    if not raw_dates:
        return ["2026-12-18"]
    out: list[str] = []
    for item in raw_dates:
        for part in item.split(","):
            part = part.strip()
            if part:
                out.append(parse_date(part))
    _require(bool(out), "no dates provided")
    # Preserve first-seen order while removing duplicates.
    ordered = list(dict.fromkeys(out))
    return ordered


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Read-only daily strategy inference + SHA-256 ledger for B4060_robust_v2"
    )
    parser.add_argument("--date", action="append", default=None, help="YYYY-MM-DD (repeatable or comma-separated); default 2026-12-18")
    parser.add_argument("--env", choices=["dev", "prd"], default=None, help="quant-dev export env (default: QUANT_DB_ENV or prd)")
    parser.add_argument("--export-root", default=None, help="quant-dev B4060 export root (default: <data-root>/<env>/train_data_b4060)")
    parser.add_argument("--bundle-dir", default=DEFAULT_BUNDLE_DIR)
    parser.add_argument("--panel-dir", default=None, help="override <export-root>/panel")
    parser.add_argument("--tier2e-panel", default=None, help="override <export-root>/p_style_idx.parquet")
    parser.add_argument("--daily-snapshot-root", default=None, help="override <export-root>/daily")
    parser.add_argument("--no-daily-snapshot", action="store_true", help="ignore daily snapshots and read the panel slice")
    parser.add_argument("--gru-preds", default=DEFAULT_GRU_PREDS)
    parser.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    parser.add_argument("--verify-bundle-only", action="store_true", help="only run manifest sanity + 29-file SHA-256 check")
    args = parser.parse_args(argv)

    try:
        bundle_dir = Path(args.bundle_dir)
        manifest, bundle_report = verify_bundle(bundle_dir)
        if args.verify_bundle_only:
            print(json.dumps({"mode": "verify_bundle_only", "bundle": bundle_report}, ensure_ascii=False, indent=2))
            return 0
        env = resolve_env(args.env)
        export_root = Path(args.export_root) if args.export_root else default_export_root(env)
        panel_dir = Path(args.panel_dir) if args.panel_dir else export_root / "panel"
        tier2e_panel = Path(args.tier2e_panel) if args.tier2e_panel else export_root / "p_style_idx.parquet"
        if args.no_daily_snapshot:
            snapshot_root = None
        elif args.daily_snapshot_root:
            snapshot_root = Path(args.daily_snapshot_root)
        else:
            snapshot_root = export_root / "daily"
        schema = load_reference_schema(panel_dir, manifest)
        dates = _parse_date_args(args.date)
        records: list[dict[str, Any]] = []
        for date_str in dates:
            day = load_day_inputs(
                date_str,
                panel_dir,
                tier2e_panel,
                snapshot_root,
                schema,
                manifest,
            )
            records.append(
                run_shadow_inference(
                    date_str,
                    bundle_dir,
                    manifest,
                    bundle_report,
                    schema,
                    day,
                    Path(args.gru_preds),
                )
            )
        statuses, _ = upsert_records(Path(args.out_dir), records)
        summary = {
            "mode": "shadow_inference",
            "dates": dates,
            "ledger_dir": Path(args.out_dir).as_posix(),
            "ledger_jsonl": (Path(args.out_dir) / "ledger.jsonl").as_posix(),
            "ledger_json": (Path(args.out_dir) / "ledger.json").as_posix(),
            "statuses": statuses,
            "records": [
                {
                    "date": r["date"],
                    "bundle_sha256_verified": r["bundle"]["sha256_check"]["sha256_files_verified"],
                    "model_files_loaded": r["bundle"]["model_files_loaded"],
                    "n_stocks": r["data_identity"]["n_stocks"],
                    "n_eligible": r["data_identity"]["n_eligible"],
                    "top10_codes": r["top10_codes"],
                    "radar": {
                        "r1_pred_cash_rank": r["radar"]["r1_pred_cash_rank"],
                        "r2_c_z_top100": r["radar"]["r2_c_z_top100"],
                    },
                    "target_exposure": r["target_exposure"],
                    "shadow_status": r["shadow_gru_l60_2l_h64"]["status"],
                    "self_check_passed": r["self_check"].get("passed") if r["self_check"].get("applicable") else None,
                }
                for r in records
            ],
        }
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0
    except ShadowError as exc:
        print(f"[p1-shadow] FAIL CLOSED: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
