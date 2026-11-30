"""Bounded half-year seed study preparation; never launches external processes."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import stat
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from config.defaults import DEFAULT_BINS, DEFAULT_CENTERS
from data.schema import (
    APPROVED_RAW_FEATURES,
    DEFAULT_CS_RANK_FEATURES,
    DEFAULT_MKT_FACTOR_FEATURES,
    G9_MASK_COLUMNS,
    validate_prediction_cache_arrays,
)
from scripts.research.protocol_identity import assert_preds_meta_protocol
from scripts.research.walkforward_folds_v2 import folds_v2_for_protocol

SEEDS = (42, 123, 2024)
ROOT = Path(__file__).resolve().parents[2]
STUDY_ROOT = ROOT / "tmp" / "halfyear_seed_study"
TRAIN_CONFIG = {
    "BATCH_SIZE": 1024, "LEARNING_RATE": 0.0012, "NUM_WORKERS": 2,
    "EPOCHS": 50, "PATIENCE": 5, "WEIGHT_DECAY": 1e-5,
    "scheduler": "CosineWarmup", "WARMUP_EPOCHS": 3,
    "NORMALIZE": "relative", "SEQ_LEN": 60, "HORIZON": 10,
    "LABEL_MODE": "excess", "MAX_WINDOWS_PER_CODE": 250,
    "PREFETCH_FACTOR": None, "CS_RANK": True, "MKT_FACTORS": True,
}
RUN_CONFIG = {"early_stop_metric": "rank_ic", "loss_on_device": False,
              "cudnn_benchmark": False, "prefetch_factor": None}
ENSEMBLE_BLOCK = "multiple_parent_consumer_and_equivalence_gate_not_implemented"
FEATURES = [*APPROVED_RAW_FEATURES, *G9_MASK_COLUMNS,
            *(f"cs_{c}" for c in DEFAULT_CS_RANK_FEATURES), *DEFAULT_MKT_FACTOR_FEATURES]
SCIENCE_SCHEMA = "halfyear_seed_science_v1"
# Config/defaults.py + factory.py branches, pinned to the half_year ten-fold configs.
# ModelConfig's constructor defaults are placeholders and are not this contract.
SCIENCE_CONFIG = {
    **TRAIN_CONFIG, "SCALER_PATH": None, "ROLLING_SCOPE": "e5", "CS_RANK_FEATURES": None,
    "MKT_FACTOR_LIST": None, "MAX_CODES": None, "FEATURE_COLS": None,
    "BINS": list(DEFAULT_BINS), "CENTERS": list(DEFAULT_CENTERS), "num_classes": 52,
    "model": "CNNTransformer", "MODEL": "cnn_transformer", "criterion": "EMDLoss",
    "EMLossConfig": {"p": 2, "label_smoothing": True, "smooth_eps": 0.1},
    "CNNTransformerConfig": {"featurenum": 80, "seq_len": 60, "num_classes": 52,
        "cnn_out_channels": 128, "d_model": 256, "nhead": 8,
        "cnn_kernel_sizes": [1, 3, 5, 7, 10], "num_encoder_layers": 4,
        "dropout_rate": 0.3, "gate_head": False},
    "DUAL_HEAD": False, "PURE_REG": False, "LAMBDA_REG": 0.2, "HUBER_DELTA": 1.0,
    "SAMPLE_WEIGHT": False, "SAMPLE_WEIGHT_THRESHOLD": -0.02, "SAMPLE_WEIGHT_FACTOR": 2.0,
    "GATE_HEAD": False, "GATE_LOSS_LAMBDA": 0.3, "GATE_POS_WEIGHT": 0.5,
    "RETAIL_POS_WEIGHT": 2.0, "RETAIL_GAMMA_NEG": 4.0, "RETAIL_LAMBDA_REG": 0.2,
    "RETAIL_DEFAULT_THRESHOLD": 0.5, "RETAIL_TARGET_PRECISION": 0.75,
}
# These keys are operational or independently validated per seed/fold/input.
# Every other config key belongs to the exact science comparison, including unknown keys.
NON_SCIENCE_CONFIG_KEYS = frozenset({
    "DEVICE", "PARQUET_PATH", "SEED", "TRAIN_START", "TRAIN_END", "VAL_START", "VAL_END",
    "TEST_START", "TEST_END", "LOG_DIR", "CACHE_ENABLED", "CACHE_DIR", "REBUILD_CACHE",
    "run_log_dir", "preprocessing",
})


def _canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def science_contract() -> dict:
    payload = {"schema": SCIENCE_SCHEMA, "config": SCIENCE_CONFIG,
               "run_config": RUN_CONFIG, "optimizer": "AdamW", "feature_cols_out": FEATURES}
    serialized = _canonical_json(payload)
    return {"payload": json.loads(serialized),
            "sha256": hashlib.sha256(serialized.encode("utf-8")).hexdigest()}


def _assert_science_config(cfg: dict) -> None:
    actual = {key: value for key, value in cfg.items() if key not in NON_SCIENCE_CONFIG_KEYS}
    if _canonical_json(actual) != _canonical_json(SCIENCE_CONFIG):
        different = sorted(key for key in set(actual) | set(SCIENCE_CONFIG)
            if key not in actual or key not in SCIENCE_CONFIG
            or _canonical_json(actual[key]) != _canonical_json(SCIENCE_CONFIG[key]))
        raise ValueError(f"frozen science config mismatch ({SCIENCE_SCHEMA}): {different}")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"{path}: expected JSON object")
    return value


def _dump(path: Path, value: dict) -> None:
    with path.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False, allow_nan=False)


def _new_destination(root: Path, generation: str) -> Path:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", generation):
        raise ValueError("generation must be a simple new directory name")
    root = root.resolve()
    if not root.is_relative_to(STUDY_ROOT.resolve()):
        raise ValueError(f"output must be inside {STUDY_ROOT}")
    destination = root / generation
    if destination.exists():
        raise FileExistsError(destination)
    return destination


def _snapshot(value: str) -> str:
    if not re.fullmatch(r"[0-9a-f]{40}", value):
        raise ValueError("snapshot must be a full lowercase Git commit SHA")
    return value


def build_plan(*, snapshot: str, generation: str, input_manifest: dict,
               root: Path = STUDY_ROOT) -> dict:
    """Return deterministic jobs; readiness describes interfaces, never authorization."""
    snapshot = _snapshot(snapshot)
    destination = _new_destination(root, generation)
    parquet = input_manifest.get("parquet")
    if not isinstance(parquet, str) or not parquet:
        raise ValueError("input manifest requires parquet path")
    jobs = []
    folds = folds_v2_for_protocol("half_year")
    common = ["--fold-set", "v2", "--train_protocol", "half_year"]
    for seed in SEEDS:
        train_root = destination / f"seed{seed}" / "train"
        infer_root = destination / f"seed{seed}" / "infer"
        eval_root = destination / f"seed{seed}" / "eval"
        for fold in folds:
            identity = {"snapshot": snapshot, "fold": fold.as_dict(), "seed": seed,
                        "science": science_contract(),
                        "input_manifest": input_manifest, "verify_mode": "full_required",
                        "output_cache_root": str(destination / "cache" / f"seed{seed}")}
            prefix = ["python", "-m"]
            train = prefix + ["scripts.research.walkforward_train", *common,
                "--fold", fold.name, "--seed", str(seed), "--parquet", parquet,
                "--out-root", str(train_root), "--batch_size", "1024", "--lr", "0.0012",
                "--num_workers", "2", "--epochs", "50", "--patience", "5",
                "--early_stop_metric", "rank_ic", "--label_mode", "excess",
                "--max_windows_per_code", "250", "--dropout_rate", "0.3",
                "--cache_dir", identity["output_cache_root"]]
            infer = prefix + ["scripts.research.walkforward_fullcalendar", *common,
                "--folds", fold.name, "--old-root", str(train_root),
                "--out-root", str(infer_root), "--run-dir", f"run_s{seed}",
                "--parquet", parquet, "--batch_size", "256", "--num_workers", "0",
                "--device", "cuda", "--max_codes", "0"]
            evaluate = prefix + ["scripts.research.walkforward_eval", *common,
                "--fold", fold.name, "--backtest", "--target-only", "--write-ledger",
                "--preds", str(infer_root / fold.name / "preds.npz"),
                "--out-root", str(eval_root), "--parquet", parquet,
                "--price-basis", "raw", "--fee-mode", "historical",
                "--dividend-tax-policy", "pretax"]
            for stage, argv, dependencies, output in (
                ("train", train, [], train_root / fold.name / f"run_s{seed}"),
                ("infer", infer, [f"train:s{seed}:{fold.name}"], infer_root / fold.name),
                ("eval", evaluate, [f"infer:s{seed}:{fold.name}"], eval_root / fold.name),
            ):
                jobs.append({"id": f"{stage}:s{seed}:{fold.name}", "stage": stage,
                    **identity, "config": {**TRAIN_CONFIG, **RUN_CONFIG, "dropout": 0.3,
                        "optimizer": "AdamW", "featurenum": 80,
                        "bins": list(DEFAULT_BINS), "centers": list(DEFAULT_CENTERS),
                        "feature_cols_out": FEATURES},
                    "argv": argv, "depends_on": dependencies, "output": str(output),
                    "status": "planned", "stage_ready": True, "blocked": False,
                    "execution_ready": False,
                    "pending_gates": ["fresh_input_hashes", "snapshot_freeze",
                                      "global_owner_guard", "dependency_completion"]})
    for fold in folds:
        jobs.append({"id": f"eval:ensemble:{fold.name}", "stage": "eval",
            "science": science_contract(),
            "snapshot": snapshot, "fold": fold.as_dict(), "seed": list(SEEDS),
            "config": {"weights": [1 / 3] * 3, "aggregation": "float64_mean_exp_ret"},
            "input_manifest": input_manifest, "verify_mode": "full_required",
            "output_cache_root": str(destination / "cache" / "ensemble"),
            "depends_on": [f"infer:s{s}:{fold.name}" for s in SEEDS],
            "output": str(destination / "ensemble" / "eval" / fold.name), "argv": [],
            "status": "blocked", "stage_ready": False, "blocked": True,
            "execution_ready": False, "reason": ENSEMBLE_BLOCK,
            "preparation": "ensemble subcommand required before consumer gate"})
    order = {"train": 0, "infer": 1, "eval": 2}
    jobs.sort(key=lambda j: (order[j["stage"]],
              3 if isinstance(j["seed"], list) else SEEDS.index(j["seed"]),
              int(j["fold"]["name"][1:])))
    return {"kind": "halfyear_seed_study_plan", "snapshot": snapshot,
        "science": science_contract(),
        "generation": generation, "output_root": str(destination), "jobs": jobs,
        "stage_ready": 90, "blocked": 10, "execution_ready": False,
        "inference_proposal": {"batch_size": 256, "workers": 0, "device": "cuda",
                               "accepted_evidence": False},
        "input_verification": "not_fresh_full_validated",
        "training_budget_hours": 40, "budget_is_duration_guarantee": False,
        "evaluation_scope": "development_historical_validation",
        "missing_coverage": ["grid", "stability", "formal_tax_budget", "causal_proof"],
        "launcher_contract": ["real_child_exit_code", "global_owner_guard",
                              "unknown_probe_means_WAIT", "no_legacy_tmp_driver"]}


def write_plan(plan: dict) -> Path:
    destination = Path(plan["output_root"])
    # Resolve again at publication time, including symlinks introduced after planning.
    _new_destination(destination.parent, destination.name)
    destination.mkdir(parents=True, exist_ok=False)
    try:
        _dump(destination / "plan.json", plan)
        _dump(destination / "COMPLETE.json", {"kind": plan["kind"],
              "plan_sha256": sha256(destination / "plan.json")})
    except BaseException:
        shutil.rmtree(destination)
        raise
    return destination


def canonical_arrays(arrays: dict) -> tuple[dict, list[tuple[str, str]]]:
    """Use loader's four-array contract and adapter's calendar-date/string codes."""
    validate_prediction_cache_arrays(arrays, "ensemble parent")
    if any(np.asarray(value).ndim != 1 for value in arrays.values()):
        raise ValueError("prediction arrays must be one-dimensional")
    codes = np.asarray(arrays["codes"])
    if not all(isinstance(c, str) and c.strip() for c in codes.tolist()):
        raise ValueError("codes must be nonempty strings (adapter contract)")
    dates = [pd.Timestamp(day) for day in np.asarray(arrays["dates"]).tolist()]
    if any(pd.isna(day) or day.tzinfo is not None for day in dates):
        raise ValueError("invalid or timezone-aware prediction dates")
    keys = [(day.date().isoformat(), code) for day, code in zip(dates, codes)]
    if not keys or len(keys) != len(set(keys)):
        raise ValueError("empty or duplicate date/code keys")
    scores = np.asarray(arrays["exp_ret"], dtype=np.float64)
    labels = np.asarray(arrays["true_ret"], dtype=np.float64)
    if not np.isfinite(scores).all() or np.isinf(labels).any():
        raise ValueError("nonfinite scores or infinite labels")
    order = sorted(range(len(keys)), key=keys.__getitem__)
    ordered = [keys[i] for i in order]
    return {"exp_ret": scores[order], "true_ret": labels[order],
            "dates": np.asarray([k[0] for k in ordered], dtype="datetime64[D]"),
            "codes": np.asarray([k[1] for k in ordered])}, ordered


def mean_predictions(parents: dict[int, dict]) -> tuple[dict, str]:
    if set(parents) != set(SEEDS):
        raise ValueError(f"exactly seeds {SEEDS} required")
    values = [canonical_arrays(parents[s]) for s in SEEDS]
    base, keys = values[0]
    for arrays, other_keys in values[1:]:
        if keys != other_keys:
            raise ValueError("parent key sets differ; intersection forbidden")
        if not np.array_equal(base["true_ret"], arrays["true_ret"], equal_nan=True):
            raise ValueError("parent excess labels or NaN masks differ")
    with np.errstate(over="ignore", invalid="ignore"):
        scores = np.mean(np.stack([a["exp_ret"] for a, _ in values]), axis=0,
                         dtype=np.float64)
    if not np.isfinite(scores).all():
        raise ValueError("ensemble mean is nonfinite")
    key_hash = hashlib.sha256(json.dumps(keys, separators=(",", ":")).encode()).hexdigest()
    return {**base, "exp_ret": scores}, key_hash


def _equal(actual: Any, expected: Any, label: str) -> None:
    if actual != expected:
        raise ValueError(f"{label}: {actual!r} != {expected!r}")


def _npz_sources(parents: list[dict]) -> dict[int, dict]:
    """Establish distinct physical sources, without conflating equal content with identity."""
    result: dict[int, dict] = {}
    previous: list[tuple[Path, tuple[int, int]]] = []
    try:
        for parent in parents:
            path = Path(parent["npz"]).resolve(strict=True)
            info = path.stat()
            if not stat.S_ISREG(info.st_mode) or info.st_ino <= 0:
                raise ValueError(f"physical NPZ identity unavailable: {path}")
            identity = (info.st_dev, info.st_ino)
            for other, other_identity in previous:
                if path == other or identity == other_identity or path.samefile(other):
                    raise ValueError(f"duplicate physical NPZ source: {path} / {other}")
            previous.append((path, identity))
            result[parent["seed"]] = {"canonical_path": str(path),
                                      "device": info.st_dev, "file_id": info.st_ino}
    except OSError as exc:
        raise ValueError(f"cannot establish physical NPZ identity: {exc}") from exc
    return result


def _source_path(value: Any) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("parquet access path must be a nonempty string")
    path = Path(value)
    # This normalizes mapped/UNC and relative access paths; it does not read source contents.
    return (path if path.is_absolute() else ROOT / path).resolve()


def _parquet_identity_view(declared: dict) -> dict:
    """Normalize only the path; preserve every other declared field and its type."""
    try:
        canonical = os.path.normcase(str(_source_path(declared.get("path"))))
    except (OSError, RuntimeError) as exc:
        raise ValueError(f"cannot normalize parquet identity path: {exc}") from exc
    return {**declared, "path": canonical}


def _inference_source(cfg: dict, rid: dict, meta: dict) -> dict:
    declared = rid.get("parquet")
    if not isinstance(declared, dict):
        raise TypeError("run identity parquet must be an object")
    size = declared.get("size")
    if type(size) is not int or size < 0:
        raise ValueError("run identity parquet size must be a nonnegative integer")
    canonical = _source_path(declared.get("path"))
    _equal(_source_path(cfg.get("PARQUET_PATH")), canonical, "config parquet identity")
    _equal(_source_path(meta.get("parquet")), canonical, "inference parquet identity")
    if type(meta.get("parquet_size")) is not int:
        raise ValueError("inference parquet_size must be an integer")
    _equal(meta["parquet_size"], size, "inference parquet_size")
    return {"training_declaration": declared, "inference_access": meta["parquet"],
            "config_access": cfg["PARQUET_PATH"], "canonical_path": str(canonical),
            "verification": "declaration_binding_only_not_fresh_full_validated"}


def _assert_meta_summary(meta: dict, canonical: dict, keys: list[tuple[str, str]]) -> None:
    from collections import Counter

    counts = dict(sorted(Counter(day for day, _ in keys).items()))
    labeled = int(np.isfinite(canonical["true_ret"]).sum())
    unlabeled = len(keys) - labeled
    expected = {"n_samples": len(keys), "n_labeled": labeled, "n_unlabeled": unlabeled,
        "labels_present": "partial" if unlabeled else "complete",
        "first_signal_date": keys[0][0], "last_signal_date": keys[-1][0],
        "per_day_counts": counts}
    for key, value in expected.items():
        if key not in meta or _canonical_json(meta[key]) != _canonical_json(value):
            raise ValueError(f"meta.{key} conflicts with actual prediction arrays")
    days = meta.get("declared_window", {}).get("trading_days")
    if type(days) is not int or days != len(counts):
        raise ValueError("meta.declared_window.trading_days conflicts with actual unique signal days")


def validate_parent(parent: dict, *, snapshot: str, fold: dict) -> tuple[dict, dict]:
    """Hash actual files; study-only declarations are kept outside legacy meta."""
    paths = {key: Path(parent[key]).resolve() for key in
             ("npz", "meta", "checkpoint", "config", "run_identity")}
    hashes = {key: sha256(path) for key, path in paths.items()}
    _equal(hashes, parent["hashes"], "study parent hashes")
    cfg, rid, meta = (read_json(paths[k]) for k in ("config", "run_identity", "meta"))
    _assert_science_config(cfg)
    inference_source = _inference_source(cfg, rid, meta)
    _equal(paths["checkpoint"].parent / "config.json", paths["config"], "config path")
    _equal(paths["checkpoint"].parent / "run_identity.json", paths["run_identity"], "identity path")
    assert_preds_meta_protocol(paths["meta"], "half_year", fold_set="v2")
    for key, value in TRAIN_CONFIG.items():
        _equal(cfg.get(key), value, f"config.{key}")
    for key, value in RUN_CONFIG.items():
        _equal(rid.get(key), value, f"run_identity.{key}")
    for key, value in {"train_protocol": "half_year", "fold_set": "v2", "fold": fold,
                       "git_head": snapshot, "seed": parent["seed"],
                       "predicted_horizon": 10, "label_mode": "excess",
                       "featurenum": 80, "seq_len": 60, "normalize": "relative"}.items():
        _equal(rid.get(key), value, f"run_identity.{key}")
    _equal(cfg.get("SEED"), parent["seed"], "config seed")
    _equal(rid.get("train_script_sha256"), sha256(ROOT / "scripts/research/walkforward_train.py"),
           "training script source hash")
    for role in ("train", "val"):
        for edge in ("start", "end"):
            _equal(cfg.get(f"{role}_{edge}".upper()), fold[f"{role}_{edge}"], "config window")
            _equal(rid.get(f"{role}_window", {}).get(edge), fold[f"{role}_{edge}"], "identity window")
    for edge in ("start", "end"):
        _equal(rid.get("test_window", {}).get(edge), fold[f"test_{edge}"], "test window")
    _equal(cfg.get("BINS"), list(DEFAULT_BINS), "config bins")
    _equal(cfg.get("CENTERS"), list(DEFAULT_CENTERS), "config centers")
    for key, value in {"fold": fold["name"], "horizon": 10, "label_mode": "excess",
                       "completed": True, "require_labels": False,
                       "coverage": "full_calendar", "sampling": "none",
                       "coverage_verified_against_calendar": True,
                       "preds_sha256": hashes["npz"], "checkpoint_sha256": hashes["checkpoint"],
                       "train_identity_sha256": hashes["run_identity"],
                       "bins": list(DEFAULT_BINS)}.items():
        _equal(meta.get(key), value, f"meta.{key}")
    declared_ckpt = Path(meta["checkpoint"])
    candidates = ([declared_ckpt] if declared_ckpt.is_absolute() else
                  [p / declared_ckpt for p in (paths["meta"].parent, *paths["meta"].parents)])
    if paths["checkpoint"] not in [p.resolve() for p in candidates if p.is_file()]:
        raise ValueError("meta checkpoint does not resolve to declared parent")
    nested = meta.get("train_identity", {})
    _equal(nested.get("fold"), fold, "meta train_identity fold")
    _equal(nested.get("source_run_identity_sha256"), hashes["run_identity"], "nested identity SHA")
    window = meta.get("declared_window", {})
    for edge in ("start", "end"):
        _equal(window.get(edge), fold[f"test_{edge}"], "meta declared window")
    with np.load(paths["npz"], allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in ("exp_ret", "true_ret", "dates", "codes")}
    canonical, keys = canonical_arrays(arrays)
    if any(day < fold["test_start"] or day > fold["test_end"] for day, _ in keys):
        raise ValueError("parent prediction dates outside test window")
    _assert_meta_summary(meta, canonical, keys)
    _equal(meta.get("inference_script_sha256"),
           sha256(ROOT / "scripts/research/walkforward_fullcalendar.py"), "inference source hash")
    record = {"seed": parent["seed"], "weight": 1 / 3, "hashes": hashes,
              "science_sha256": science_contract()["sha256"],
              "inference_source_binding": inference_source,
              "paths": {k: str(p) for k, p in paths.items()}}
    preprocessing = dict(cfg.get("preprocessing", {}))
    _equal(preprocessing.pop("seed", None), parent["seed"], "preprocessing seed")
    _equal(preprocessing.get("feature_cols_out"), FEATURES, "ordered F80 columns")
    _equal(preprocessing.get("feature_cols"), list(APPROVED_RAW_FEATURES), "raw columns")
    for key, value in {"mode": "relative", "featurenum": 80, "seq_len": 60,
                       "num_classes": 52}.items():
        _equal(preprocessing.get(key), value, f"preprocessing.{key}")
    if not isinstance(rid.get("parquet"), dict) or not rid["parquet"].get("path"):
        raise ValueError("run identity must declare source parquet identity")
    record["shared_identity"] = {"preprocessing": preprocessing,
                                  "parquet": _parquet_identity_view(rid["parquet"])}
    _equal({key: sha256(path) for key, path in paths.items()}, hashes,
           "parent files changed during validation")
    return canonical, record


def ensemble(manifest: dict, *, root: Path, generation: str) -> Path:
    destination = _new_destination(root, generation)
    snapshot = _snapshot(manifest["snapshot"])
    if "science" in manifest:
        _equal(manifest["science"], science_contract(), "study frozen science contract")
    folds = {f.name: f.as_dict() for f in folds_v2_for_protocol("half_year")}
    fold = folds[manifest["fold"]]
    source = manifest.get("input_manifest")
    if not isinstance(source, dict) or not isinstance(source.get("parquet_identity"), dict):
        raise TypeError("study input_manifest requires declared parquet_identity")
    study_input_identity = _parquet_identity_view(source["parquet_identity"])
    parents = manifest["parents"]
    if len(parents) != 3 or {p["seed"] for p in parents} != set(SEEDS):
        raise ValueError("exactly three unique fixed seed parents required")
    physical_sources = _npz_sources(parents)
    arrays, records = {}, []
    for parent in sorted(parents, key=lambda p: SEEDS.index(p["seed"])):
        array, record = validate_parent(parent, snapshot=snapshot, fold=fold)
        record["npz_physical_identity"] = physical_sources[parent["seed"]]
        arrays[parent["seed"]] = array
        _equal(_canonical_json(record["shared_identity"]["parquet"]), _canonical_json(study_input_identity),
               "study input parquet identity")
        records.append(record)
    for record in records[1:]:
        _equal(_canonical_json(record["shared_identity"]), _canonical_json(records[0]["shared_identity"]),
               "parent shared identity")
    _equal(_npz_sources(parents), physical_sources, "physical NPZ sources changed during validation")
    result, key_hash = mean_predictions(arrays)
    meta = {"kind": "seed_ensemble", "parents": records, "snapshot": snapshot,
            "science": science_contract(),
            "fold": fold, "aggregation": "float64_mean_exp_ret", "seed_order": list(SEEDS),
            "keyset_sha256": key_hash, "label_mode": "excess", "horizon": 10,
            "true_ret_usage": "diagnostic_excess_only_not_trading", "n_samples": len(result["codes"]),
            "consumer_ready": False, "blocked": ENSEMBLE_BLOCK,
            "study_manifest": manifest, "input_verification": "parent_files_fresh_sha256_only",
            "source_input_verification": "not_fresh_full_validated"}
    destination.mkdir(parents=True, exist_ok=False)
    try:
        np.savez(destination / "preds.npz", **result)
        meta["preds_sha256"] = sha256(destination / "preds.npz")
        _dump(destination / "preds_meta.json", meta)
        _dump(destination / "COMPLETE.json", {"meta_sha256": sha256(destination / "preds_meta.json")})
    except BaseException:
        shutil.rmtree(destination)
        raise
    return destination


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    plan_parser = sub.add_parser("plan")
    plan_parser.add_argument("--snapshot", required=True)
    plan_parser.add_argument("--input-manifest", type=Path, required=True)
    ensemble_parser = sub.add_parser("ensemble")
    ensemble_parser.add_argument("--parents-manifest", type=Path, required=True)
    for command in (plan_parser, ensemble_parser):
        command.add_argument("--generation", required=True)
        command.add_argument("--root", type=Path, default=STUDY_ROOT)
    args = parser.parse_args(argv)
    if args.command == "plan":
        source = read_json(args.input_manifest)
        source["source_manifest_sha256"] = sha256(args.input_manifest)
        destination = write_plan(build_plan(snapshot=args.snapshot, generation=args.generation,
                                           input_manifest=source, root=args.root))
        print(json.dumps({"output": str(destination), "stage_ready": 90, "blocked": 10,
                          "execution_ready": False}))
    else:
        destination = ensemble(read_json(args.parents_manifest), root=args.root,
                               generation=args.generation)
        print(json.dumps({"output": str(destination), "stage_ready": False,
                          "blocked": ENSEMBLE_BLOCK, "execution_ready": False}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
