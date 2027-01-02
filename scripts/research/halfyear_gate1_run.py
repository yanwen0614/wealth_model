"""Single-fold v2/half_year degeneration gate; defaults to F1 and dry-run."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import ntpath
import os
import re
import subprocess
from collections import Counter
from contextlib import ExitStack, contextmanager
from datetime import date
from pathlib import Path
from typing import Any

from scripts.research import gate1_run as gate
from scripts.research.c3_union_from_ledger import summarize_ledger
from scripts.research.gate1_compare import load_jsonl, occupied_codes_at_decision
from scripts.research.halfyear_cpu_contract import CONTRACT, CpuReplayGuard, active_guard
from scripts.research.walkforward_folds_v2 import FOLD_NAMES_V2, get_fold_v2_for_protocol

REPO_ROOT = Path(__file__).resolve().parents[2]
ARMS = ("A", "A_deg")
CODE_FILES = (
    "scripts/research/halfyear_gate1_run.py", "scripts/research/gate1_run.py",
    "scripts/research/halfyear_cpu_contract.py",
    "scripts/research/halfyear_gate1_launch.ps1", "scripts/research/halfyear_gate1_launch.py",
    "scripts/research/gate1_compare.py", "scripts/research/c3_union_from_ledger.py",
    "scripts/research/walkforward_eval.py", "backtest/cnn_adapter/runner.py",
    "backtest/cnn_adapter/target_strategy.py", "backtest/cnn_adapter/batched_v2.py",
    "backtest/cnn_adapter/occupancy.py", "backtest/cnn_adapter/execution_ledger.py",
    "scripts/research/four_arm_run.py", "scripts/research/four_arm_evidence.py",
    "scripts/research/four_arm_launch.ps1", "scripts/research/four_arm_study.py",
    "scripts/research/four_arm_reference.py", "scripts/research/four_arm_scenarios.py",
    "scripts/research/four_arm_reports.py", "scripts/research/walkforward_folds_v2.py",
    "scripts/research/four_arm_proof.py",
    "scripts/research/four_arm_benchmark.py", "backtest/engine.py",
    "scripts/research/walkforward_folds.py", "scripts/research/neighborhood_validation.py",
)
SCOPES = ("scope_row_post_state", "scope_all_states_pre_post", "scope_daily_decision")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fold", choices=FOLD_NAMES_V2, default="F1")
    parser.add_argument("--fold-set", choices=("v2",), default="v2")
    parser.add_argument("--train-protocol", choices=("half_year",), default="half_year")
    for key in ("preds", "source-repo", "generation"):
        parser.add_argument("--" + key, required=True)
    parser.add_argument("--parquet")
    parser.add_argument("--study-plan")
    parser.add_argument("--gate1-reference")
    parser.add_argument("--gate1-manifest-sha256")
    parser.add_argument("--replay-a", action="store_true")
    parser.add_argument("--raw-market-dir", default="Z:/dev/kline/day")
    parser.add_argument("--status-db", default="Z:/dev/quant_data_dev.db")
    parser.add_argument("--index-dir", default="Z:/prd/kline_index/day")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--dry-run", action="store_true")
    modes.add_argument("--execute", action="store_true")
    return parser.parse_args(argv)


class EvidenceError(ValueError):
    """A named missing/contradictory evidence condition, preserved in verdicts."""

    def __init__(self, code, detail):
        self.code = code
        super().__init__(f"{code}: {detail}")


def require(condition, message, *, code="invalid_evidence"):
    if not condition:
        raise EvidenceError(code, message)


def path_key(path):
    text = str(path)
    if os.name == "nt":
        if text.lower().startswith("\\\\?\\unc\\"):
            text = "\\\\" + text[8:]
        elif text.startswith("\\\\?\\"):
            text = text[4:]
        return ntpath.normcase(ntpath.normpath(text))
    return os.path.normpath(text)


def claim_generation(name):
    require(bool(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,95}", name)),
            "generation must be a single safe segment")
    root = Path(path_key(REPO_ROOT.resolve(strict=True)))
    base = root / "tmp" / "halfyear_gate1"
    # resolve follows Windows junctions too; check before creating any ancestor.
    for candidate in (root / "tmp", base, base / name):
        require(path_key(candidate.resolve()) == path_key(candidate),
                "generation ancestor escaped fixed output path", code="unsafe_generation_path")
    base.mkdir(parents=True, exist_ok=True)
    require(path_key(base.resolve()) == path_key(base), "generation base escaped tree")
    out = base / name
    out.mkdir(exist_ok=False)
    require(path_key(out.resolve().parent) == path_key(base.resolve()), "generation escaped base")
    return out


def sha(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, payload):
    with Path(path).open("x", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")


def source_path(root, declaration):
    require(isinstance(declaration, str) and bool(declaration), "missing source path")
    path = Path(declaration)
    resolved = (path if path.is_absolute() else root / path).resolve(strict=True)
    require(resolved.is_relative_to(root), "source artifact outside --source-repo")
    require(resolved.is_file(), "source artifact is not a file")
    return resolved


def validate_windows(identity, fold):
    require(identity["fold_set"] == "v2", "fold_set mismatch")
    require(identity["train_protocol"] == "half_year", "train_protocol mismatch")
    require(identity["fold"] == fold.as_dict(), "complete fold mismatch")
    for window in ("train", "val", "test"):
        declared = identity[window + "_window"]
        for side in ("start", "end"):
            require(declared[side] == getattr(fold, window + "_" + side), "window mismatch")


def execution_path_bindings(args):
    bindings = {}
    for key, directory in (("raw_market_dir", True), ("index_dir", True), ("status_db", False)):
        declared = getattr(args, key)
        require(isinstance(declared, str) and bool(declared), "missing execution locator: " + key)
        access = Path(os.path.abspath(declared))
        if key == "status_db":
            require((os.name != "nt" or re.match(r"^[A-Za-z]:[\\/]", str(access)) is not None)
                    and not any(char in str(access) for char in ("?", "#", "%")),
                    "legacy SQLite consumer requires an absolute drive locator without URI metacharacters",
                    code="status_db_access_unsupported")
        resolved = access.resolve(strict=True)
        require(resolved.is_dir() if directory else resolved.is_file(), "invalid execution input: " + key)
        bindings[key] = {"declared": declared, "access": str(access), "resolved": str(resolved)}
    return bindings


def assert_access_bindings(bindings):
    for name, binding in bindings.items():
        current = Path(binding["access"]).resolve(strict=True)
        require(path_key(current) == path_key(binding["resolved"]),
                f"execution access remapped: {name}: {binding['access']}", code="execution_access_drift")


def validate_inputs(args):
    fold_name = getattr(args, "fold", "F1")
    fold = get_fold_v2_for_protocol(fold_name, "half_year")
    root = Path(args.source_repo).resolve(strict=True)
    require(root.is_dir(), "source-repo must be a directory")
    preds = Path(args.preds).resolve(strict=True)
    meta_path = preds.with_name("preds_meta.json")
    meta = read_json(meta_path)
    expected = {"fold": fold_name, "train_protocol": "half_year", "completed": True,
                "purpose": "trading_inference", "require_labels": False, "sampling": "none",
                "coverage": "full_calendar", "coverage_verified_against_calendar": True,
                "horizon": 10, "label_mode": "excess", "y_ret_type": "open_open",
                "max_codes": 0,
                "preds_format": "exp_ret/true_ret/dates/codes"}
    for key, value in expected.items():
        require(key in meta and type(meta[key]) is type(value) and meta[key] == value,
                "metadata mismatch: " + key)
    nested = meta["train_identity"]
    validate_windows(nested, fold)
    window = meta["declared_window"]
    require(window["start"] == fold.test_start and window["end"] == fold.test_end,
            "declared_window mismatch")
    counts = meta["per_day_counts"]
    require(bool(counts) and all(type(n) is int and n > 0 for n in counts.values()), "day counts")
    days = sorted(counts)
    require(all(fold.test_start <= date.fromisoformat(d).isoformat() <= fold.test_end
                for d in days), "metadata dates outside fold")
    require(window["trading_days"] == len(days) and sum(counts.values()) == meta["n_samples"],
            "sample/calendar counts mismatch")
    require(meta["first_signal_date"] == days[0] and meta["last_signal_date"] == days[-1],
            "signal bounds mismatch")
    require(meta["n_labeled"] + meta["n_unlabeled"] == meta["n_samples"], "label counts")
    require(all(type(meta[k]) is int and meta[k] >= 0 for k in ("n_samples", "n_labeled", "n_unlabeled"))
            and meta["n_samples"] > 0, "invalid label counts", code="metadata_label_counts")
    label_kind = "partial" if meta["n_unlabeled"] else "complete"
    require(meta["labels_present"] == label_kind, "labels_present/counts conflict", code="metadata_labels_present")
    checkpoint = source_path(root, meta["checkpoint"])
    identity_path = source_path(root, nested["source_run_identity"])
    require(identity_path.parent == checkpoint.parent, "checkpoint/identity roots mismatch")
    identity = read_json(identity_path)
    validate_windows(identity, fold)
    require(identity["test_window"]["read"] is False, "training declared test read", code="training_test_read")
    require(identity["predicted_horizon"] == 10 and identity["label_mode"] == "excess",
            "training data/label mismatch")
    require(identity["git_head"] == nested["source_train_git_head"], "training git mismatch")
    require(identity["best_epoch"] == nested["source_best_epoch"] and
            identity["n_train"] == nested["source_n_train"], "training identity mismatch")
    parquet = Path(meta["parquet"]).resolve(strict=True)
    training_parquet = Path(identity["parquet"]["path"]).resolve(strict=True)
    require(parquet == training_parquet, "training parquet path mismatch")
    if args.parquet:
        require(Path(args.parquet).resolve(strict=True) == parquet, "CLI parquet path mismatch")
    require(parquet.is_file() and parquet.stat().st_size == meta["parquet_size"] ==
            identity["parquet"]["size"], "parquet size mismatch")
    hashes = {str(path): sha(path) for path in (preds, meta_path, checkpoint, identity_path)}
    require(hashes[str(preds)] == meta["preds_sha256"], "preds SHA mismatch")
    require(hashes[str(checkpoint)] == meta["checkpoint_sha256"], "checkpoint SHA mismatch")
    require(hashes[str(identity_path)] == meta["train_identity_sha256"] ==
            nested["source_run_identity_sha256"], "run identity SHA mismatch")
    bindings = execution_path_bindings(args)
    return {"declarations": vars(args), "metadata": meta, "run_identity": identity,
            "source_repo": str(root), "preds": str(preds), "hashes": hashes,
            "execution_paths": {name: binding["resolved"] for name, binding in bindings.items()},
            "execution_access_paths": {name: binding["access"] for name, binding in bindings.items()},
            "execution_path_bindings": bindings,
            "parquet": {"resolved": str(parquet), "size": parquet.stat().st_size,
                        "verification": "resolved_path_and_size_only_not_content_hash"}}


def code_identity():
    from importlib.metadata import distribution, version

    head = subprocess.run(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"],
                          capture_output=True, text=True, check=True).stdout.strip()
    status = subprocess.run(["git", "-C", str(REPO_ROOT), "status", "--porcelain"],
                            capture_output=True, text=True, check=True).stdout
    package = Path(str(distribution("backtest-core").locate_file("backtest_core"))).resolve(strict=True)
    sources = {str(p.relative_to(package)): sha(p) for p in sorted(package.rglob("*.py"))}
    wheels = {p.name: sha(p) for p in sorted((REPO_ROOT / "wheels").glob("backtest_core-*.whl"))}
    require(bool(sources) and bool(wheels), "backtest-core source/wheel identity unavailable",
            code="execution_dependency_identity_unknown")
    return {"execution_git_head": head, "execution_git_dirty": bool(status),
            "files": {name: sha(REPO_ROOT / name) for name in CODE_FILES},
            "core_installed_sources": sources, "core_wheels": wheels,
            "core_loaded_origin": loaded_core_identity(package, sources),
            "dependency_versions": {name: version(name) for name in
                                    ("backtest-core", "numpy", "pandas", "pyarrow", "pydantic", "torch")}}


def loaded_core_identity(package, sources):
    import sys

    required = ("backtest_core", "backtest_core.contracts.config", "backtest_core.contracts.execution_feedback",
                "backtest_core.engine.account_runner", "backtest_core.engine.account",
                "backtest_core.policies.cost", "backtest_core.policies.execution",
                "backtest_core.policies.tradability", "backtest_core.io.store")
    root = path_key(Path(package).resolve(strict=True))
    allowed = {path_key((Path(package) / name).resolve(strict=True)) for name in sources}
    loaded, package_paths = {}, {}
    for name, module in list(sys.modules.items()):
        if name != "backtest_core" and not name.startswith("backtest_core."):
            continue
        file = getattr(module, "__file__", None)
        if not isinstance(file, (str, os.PathLike)):
            raise EvidenceError("core_origin_mismatch", f"loaded core module has no source: {name}")
        actual = path_key(Path(file).resolve())
        require(actual in allowed, f"loaded {name} outside hashed core sources: {actual}",
                code="core_origin_mismatch")
        loaded[name] = actual
        if hasattr(module, "__path__"):
            paths = [path_key(Path(p).resolve()) for p in module.__path__]
            require(paths == [path_key(Path(actual).parent)], f"unexpected loaded package paths: {name}",
                    code="core_origin_mismatch")
            package_paths[name] = paths
    require(set(required) <= set(loaded), "required core modules not loaded", code="core_origin_mismatch")
    require(loaded["backtest_core"] == path_key(Path(package) / "__init__.py") and
            package_paths.get("backtest_core") == [root], "loaded package differs from distribution",
            code="core_origin_mismatch")
    # Validate every loaded core module; record fixed critical modules so safe lazy imports do not drift identity.
    return {"distribution_package": root, "package_file": loaded["backtest_core"],
            "package_paths": package_paths["backtest_core"],
            "critical_modules": {name: loaded[name] for name in required}}


def ensure_frozen_code(code):
    require(code.get("execution_git_dirty") is False, "dirty or undeclared execution tree",
            code="execution_tree_not_frozen")


def assert_unchanged(inputs, code):
    assert_access_bindings(inputs.get("execution_path_bindings", {}))
    require(all(sha(path) == digest for path, digest in inputs["hashes"].items()), "input drift")
    require(Path(inputs["parquet"]["resolved"]).stat().st_size == inputs["parquet"]["size"],
            "parquet size drift")
    require(code_identity() == code, "execution code drift")
    assert_access_bindings(inputs.get("execution_path_bindings", {}))


def execution_file_identity(path, *, required):
    path = Path(path)
    if not path.exists():
        require(not required, f"missing execution input: {path}", code="execution_input_missing")
        return {"path": str(path), "exists": False, "resolved": path_key(path.resolve())}
    require(path.is_file(), f"execution input is not a file: {path}", code="execution_input_unknown")
    before = path.stat()
    resolved = path_key(path.resolve(strict=True))
    digest = sha(path)
    after = path.stat()
    require((before.st_size, before.st_mtime_ns, before.st_ino) ==
            (after.st_size, after.st_mtime_ns, after.st_ino) and resolved == path_key(path.resolve()),
            f"changed while hashing: {path}", code="execution_input_unstable")
    return {"path": str(path), "exists": True, "resolved": resolved, "sha256": digest}


def execution_input_identity(args, codes, *, access_bindings=None):
    assert_access_bindings(access_bindings or {})
    codes = sorted({str(code) for code in codes})
    require(bool(codes) and all(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", c) and ".." not in c
                                for c in codes), "unsafe/unknown raw workset", code="execution_workset_unknown")
    db = Path(args.status_db)
    required = [db, Path(args.index_dir) / "000300.SH.parquet"]
    required += [Path(args.raw_market_dir) / f"{code}.parquet" for code in codes]
    optional = [Path(str(db) + suffix) for suffix in ("-wal", "-journal")]
    files = {str(p): {"required": True, **execution_file_identity(p, required=True)} for p in required}
    files.update({str(p): {"required": False, **execution_file_identity(p, required=False)} for p in optional})
    snapshot = {"state": "CONTENT_IDENTIFIED", "codes": codes, "files": files,
                "access_bindings": access_bindings or {},
                "scope": "all prediction codes; fresh empty accounts; index HS300; SQLite DB/WAL/journal",
                "sqlite_shm": "coordination only; logical content resides in DB/WAL"}
    assert_execution_inputs(snapshot)
    return snapshot


def assert_execution_inputs(snapshot):
    assert_access_bindings(snapshot.get("access_bindings", {}))
    for name, original in snapshot["files"].items():
        current = execution_file_identity(name, required=False)
        expected = {key: value for key, value in original.items() if key != "required"}
        require(current == expected, f"changed/missing/new execution input: {name}", code="execution_input_drift")
    assert_access_bindings(snapshot.get("access_bindings", {}))


def content_lock_description():
    if os.name == "nt":
        return "Windows GENERIC_READ / FILE_SHARE_READ; existing source files only"
    return "POSIX flock(LOCK_SH); existing source files only; content re-verified around consumption"


@contextmanager
def lock_execution_inputs(snapshot):
    """Hold existing input files for the consumption interval on Windows and POSIX.

    Windows opens read handles with FILE_SHARE_READ so concurrent writers/replacements fail.
    POSIX uses advisory shared flock; cooperative writers fail, while non-cooperating writes
    are still rejected by the digest checks before and after consumption.
    """
    if os.name != "nt":
        import fcntl

        with ExitStack() as stack:
            for path, item in sorted(snapshot["files"].items()):
                if not item["exists"]:
                    continue
                try:
                    handle = stack.enter_context(Path(path).open("rb"))
                except OSError as exc:
                    raise EvidenceError("execution_input_not_frozen",
                                        f"cannot open execution input: {path}; {exc}") from exc
                try:
                    fcntl.flock(handle.fileno(), fcntl.LOCK_SH | fcntl.LOCK_NB)
                except OSError as exc:
                    raise EvidenceError("execution_input_not_frozen",
                                        f"cannot lock execution input: {path}; {exc}") from exc
            assert_execution_inputs(snapshot)
            yield
            assert_execution_inputs(snapshot)
        return

    import ctypes
    from ctypes import wintypes

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    open_file = kernel.CreateFileW
    open_file.argtypes = (wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p,
                          wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p)
    open_file.restype = ctypes.c_void_p
    close = kernel.CloseHandle
    close.argtypes, close.restype = (ctypes.c_void_p,), wintypes.BOOL
    handles = []
    try:
        for path, item in sorted(snapshot["files"].items()):
            if not item["exists"]:
                continue
            handle = open_file(path, 0x80000000, 0x1, None, 3, 0x80, None)
            require(handle not in (None, ctypes.c_void_p(-1).value),
                    f"cannot deny concurrent writes: {path}; winerror={ctypes.get_last_error()}",
                    code="execution_input_not_frozen")
            handles.append(handle)
        assert_execution_inputs(snapshot)
        yield
        assert_execution_inputs(snapshot)
    finally:
        for handle in reversed(handles):
            close(handle)


def gpu_diagnostic():
    command = ["nvidia-smi", "--query-compute-apps=pid,process_name", "--format=csv,noheader,nounits"]
    result: dict[str, Any] = {"role": "diagnostic_only", "command": command, "returncode": None,
              "raw_stdout": "", "raw_stderr": "", "error": None, "records": [],
              "raw_stdout_bytes_hex": None, "raw_stderr_bytes_hex": None,
              "parse_status": "unknown", "parse_error": None, "idle_assessment": "NOT_ASSESSED"}
    def retain_stream(target, value):
        if isinstance(value, bytes):
            result[target + "_bytes_hex"] = value.hex()
            value = value.decode("utf-8", errors="replace")
        result[target] = value
    try:
        query = subprocess.run(command, capture_output=True, text=False, timeout=20, check=False)
        result["returncode"] = query.returncode
        retain_stream("raw_stdout", query.stdout)
        retain_stream("raw_stderr", query.stderr)
        if query.returncode != 0:
            result["error"] = {"type": "QueryReturnCode", "message": f"nvidia-smi exited {query.returncode}"}
    except (OSError, subprocess.SubprocessError) as exc:
        result["error"] = {"type": type(exc).__name__, "message": str(exc)}
        for source, target in (("stdout", "raw_stdout"), ("stderr", "raw_stderr")):
            partial = getattr(exc, source, None)
            if partial is not None:
                retain_stream(target, partial)
        return result
    lines = [line.strip() for line in result["raw_stdout"].splitlines() if line.strip()]
    for line in lines:
        pair = line.split(",", 1)
        if len(pair) != 2 or not pair[0].strip().isascii() or not pair[0].strip().isdigit() or not pair[1].strip():
            result["parse_error"] = f"unrecognized record: {line}"
            return result
        result["records"].append({"pid": int(pair[0]), "process_name": pair[1].strip(),
                                  "name_permission_restricted": "insufficient permissions" in pair[1].lower()})
    if query.returncode == 0:
        result["parse_status"] = "parsed"
    return result


def resource_snapshot():
    guard = active_guard()
    memory = gate._sample_free_memory()
    minimum = memory.get("minimum_gb")
    memory_ok = (memory.get("valid") is True and isinstance(minimum, (int, float))
                 and not isinstance(minimum, bool) and math.isfinite(minimum) and minimum >= gate.MIN_FREE_GB)
    memory = {key: ([str(v) if isinstance(v, float) and not math.isfinite(v) else v for v in value]
                    if key == "readings_gb" else value) for key, value in memory.items()}
    gpu = gpu_diagnostic()
    guard.gpu_diagnostic = gpu
    import psutil

    excluded = gate._self_and_ancestors()
    competitors = []
    markers = ("walkforward_eval", "walkforward_continuous", "gate1_run", "run_backtest",
               "halfyear_gate1_run", "fullcalendar", "staged_policy_sweep", "train.py",
               "walkforward_train")
    for process in psutil.process_iter(["pid", "name"]):
        if process.pid in excluded:
            continue
        try:
            if "python" not in str(process.info["name"]).lower():
                continue
            argv = process.cmdline()
        except psutil.NoSuchProcess:
            continue
        except (psutil.AccessDenied, psutil.ZombieProcess) as exc:
            raise ValueError("process enumeration unknown") from exc
        require(bool(argv), "python command line unknown")
        command = " ".join(argv).replace("\\", "/")
        if any(marker in command for marker in markers):
            competitors.append({"pid": process.pid, "argv": argv})
    guard.assert_clean()
    return {**CONTRACT, "cpu_guard_established": guard.established, "memory": memory,
            "gpu_diagnostic": gpu, "competitors": competitors,
            "satisfied": bool(memory_ok and not competitors)}


def load_preds(path):
    # Excess labels cannot be checked using raw absolute-return horizon reconstruction.
    from scripts.run_backtest import load_preds as load
    return load(path)


def validate_arrays(cache, meta, index_dates):
    import numpy as np

    require(set(cache) >= {"dates", "codes", "exp_ret", "true_ret"}, "array keys missing")
    arrays = {key: np.asarray(cache[key]) for key in ("dates", "codes", "exp_ret", "true_ret")}
    require(all(a.ndim == 1 and len(a) == meta["n_samples"] for a in arrays.values()),
            "array shape/length mismatch")
    days = arrays["dates"].astype("datetime64[D]")
    require(not np.isnat(days).any(), "invalid prediction date")
    codes = arrays["codes"].astype(str)
    require(all(bool(c.strip()) for c in codes), "empty prediction code")
    pairs = list(zip(days.astype(str), codes, strict=True))
    require(len(set(pairs)) == len(pairs), "duplicate date/code")
    counts = dict(sorted(Counter(days.astype(str)).items()))
    require(counts == meta["per_day_counts"], "array day counts mismatch")
    calendar = np.asarray(index_dates).astype("datetime64[D]")
    require(not np.isnat(calendar).any() and len(set(calendar)) == len(calendar), "index calendar")
    window = meta["declared_window"]
    expected = tuple(str(d) for d in sorted(calendar)
                     if np.datetime64(window["start"]) <= d <= np.datetime64(window["end"]))
    require(tuple(counts) == expected and bool(expected), "independent calendar coverage mismatch")
    require(int(np.isfinite(arrays["true_ret"]).sum()) == meta["n_labeled"], "label count mismatch")
    finite = np.isfinite(arrays["exp_ret"])
    require(all(np.any(finite[days == np.datetime64(d)]) for d in expected), "no finite prediction day")
    return expected, {"nonfinite_predictions": int((~finite).sum()),
                      "nan_predictions": int(np.isnan(arrays["exp_ret"]).sum()),
                      "positive_inf_predictions": int(np.isposinf(arrays["exp_ret"]).sum()),
                      "negative_inf_predictions": int(np.isneginf(arrays["exp_ret"]).sum()),
                      "nonfinite_by_day": {d: int((~finite[days == np.datetime64(d)]).sum())
                                           for d in expected},
                      "nonfinite_labels": int((~np.isfinite(arrays["true_ret"])).sum()),
                      "prediction_rule": "nonfinite predictions omitted by existing adapter/ranking; labels do not filter rows"}


def captured_factory(evidence):
    def constructor(delegate) -> Any:
        base = gate._batched_factory(delegate, entry_band=10, exit_rank=600, portfolio_top_n=100)
        evidence["on_update_count"] = 0
        callback = delegate.on_update

        def on_update(update):
            evidence["on_update_count"] += 1
            callback(update)

        delegate.on_update = on_update

        def factory(request):
            require(request.occupancy is not None, "missing runtime occupancy")
            built = base(request)
            strategy = built.strategy
            require(type(strategy) is gate.BatchedOrdersStrategy, "unexpected runtime strategy")
            require(delegate.strategy is strategy, "delegate instance mismatch")
            require(strategy._occupancy is request.occupancy, "occupancy instance mismatch")
            require(strategy.policy is base.policy, "runtime policy instance mismatch")
            require(type(strategy.policy) is gate.BatchedPolicyV2, "runtime policy type mismatch",
                    code="runtime_policy_type")
            require((type(strategy.policy).__module__, type(strategy.policy).__qualname__) ==
                    ("backtest.cnn_adapter.batched_v2", "BatchedPolicyV2"),
                    "runtime policy module/qualname mismatch", code="runtime_policy_type")
            require(built.portfolio_top_n == 100, "portfolio top_n mismatch")
            evidence.update({"module": type(strategy).__module__, "qualname": type(strategy).__qualname__,
                             "policy_module": type(strategy.policy).__module__,
                             "policy_qualname": type(strategy.policy).__qualname__,
                             "policy": base.policy.as_dict(), "strategy_id": id(strategy),
                             "occupancy_id": id(request.occupancy), "delegate_same_instance": True,
                             "occupancy_same_instance": True, "portfolio_top_n": built.portfolio_top_n})
            return built

        setattr(factory, "policy", base.policy)
        return factory
    return constructor


def union_ok(report):
    if report.get("validity") != "ok" or not report.get("event_count", 0):
        return False
    for name in SCOPES:
        scope = report.get(name, {})
        if not (scope.get("valid") is True and scope.get("n_states", 0) > 0
                and isinstance(scope.get("peak_union"), int) and 0 <= scope["peak_union"] <= 10
                and scope.get("n_union_gt_max_holdings") == 0):
            return False
    return True


def intent_coverage(rows, orders, trades, execution_days):
    """Within-arm provenance; IDs never compare across arms, dates need not be signal dates."""
    from backtest.cnn_adapter.execution_ledger import _derive_run_id, _is_whitelisted_liquidation

    problems, submitted, terminals, fills = [], {}, {}, {}
    for row in rows:
        phase, oid = row.get("phase"), row.get("order_id")
        if phase in ("submitted", "terminal", "fill"):
            if not isinstance(oid, str) or not oid:
                problems.append({"code": "event_without_order_id", "phase": phase})
                continue
            bucket = {"submitted": submitted, "terminal": terminals, "fill": fills}[phase]
            bucket.setdefault(oid, []).append(row)
    saved = {o.get("order_id"): o for o in orders if o.get("order_id")}
    if len(saved) != len(orders):
        problems.append({"code": "missing_or_duplicate_saved_order_id"})
    if not submitted:
        problems.append({"code": "no_submitted_intent_evidence"})
    linked, anonymous = set(), []
    for oid, order in saved.items():
        own, terminal = submitted.get(oid, []), terminals.get(oid, [])
        if len(own) != 1 or len(terminal) != 1:
            problems.append({"code": "order_missing_unique_submitted_or_terminal", "order_id": oid})
            continue
        sub, end = own[0], terminal[0]
        active = sub.get("active_orders", {}).get(oid, {})
        identity = (order.get("instrument_id"), order.get("side"))
        if ((active.get("instrument_id"), active.get("side")) != identity or
                sub["sequence_no"] >= end["sequence_no"] or sub["trading_date"] > end["trading_date"]):
            problems.append({"code": "submitted_identity_or_ordering_mismatch", "order_id": oid})
            continue
        linked.add(oid)
        signature = (*identity, end["trading_date"], end.get("reason"))
        if order.get("filled_shares") == 0 and end.get("status") == "rejected" and not fills.get(oid):
            anonymous.append((oid, signature, ("skipped", "locked")))
        elif end.get("status") == "partial" and end.get("reason") == "capacity_exceeded":
            quantity = sum(f.get("trade", {}).get("shares", 0) for f in fills.get(oid, []))
            if quantity > 0 and quantity == order.get("filled_shares"):
                anonymous.append((oid, signature, ("skipped",)))
            else:
                problems.append({"code": "partial_fill_quantity_mismatch", "order_id": oid})
    for oid in set(submitted) - set(saved):
        problems.append({"code": "submitted_without_saved_order", "order_id": oid})
    system = set()
    run_id = _derive_run_id(rows)
    for oid in (set(terminals) | set(fills)) - set(saved):
        terminal = terminals.get(oid, [])
        if len(terminal) == 1 and _is_whitelisted_liquidation(terminal[0], fills, run_id):
            system.add(oid)
            if terminal[0].get("status") == "partial" and terminal[0].get("reason") == "capacity_exceeded":
                trade = fills[oid][0]["trade"]
                anonymous.append((oid, (trade["instrument_id"], trade["side"], terminal[0]["trading_date"],
                                        "capacity_exceeded"), ("skipped",)))
        else:
            problems.append({"code": "unproven_system_order", "order_id": oid})
    matched, consumed_locked = 0, set()
    remaining_fills = [(oid, row) for oid, items in fills.items() for row in items]
    fill_ids = [row.get("fill_id") for _, row in remaining_fills]
    if any(not isinstance(fid, str) or not fid for fid in fill_ids) or len(set(fill_ids)) != len(fill_ids):
        problems.append({"code": "missing_or_duplicate_fill_identity"})
    for trade in trades:
        oid = trade.get("order_id")
        if oid in linked | system:
            day = str(trade.get("execution_time"))[:10]
            if oid in linked and (trade.get("instrument_id"), trade.get("side")) != (
                    saved[oid].get("instrument_id"), saved[oid].get("side")):
                problems.append({"code": "trade_submitted_identity_mismatch", "order_id": oid})
                continue
            locked = (trade.get("status") == "locked" and oid in system and trade.get("shares") == 0
                      and trade.get("reason") == "locked_position" and trade.get("side") == "sell"
                      and trade.get("instrument_id") == oid.split(":")[-2]
                      and day == terminals[oid][0]["trading_date"])
            match = next((i for i, (fill_oid, f) in enumerate(remaining_fills) if fill_oid == oid
                          and f.get("trade") == trade and f.get("fill_id") == trade.get("fill_id")
                          and f["trading_date"] == day
                          and submitted.get(oid, [{"sequence_no": -1}])[0]["sequence_no"] < f["sequence_no"]
                          < terminals[oid][0]["sequence_no"]), None)
            if locked and oid not in consumed_locked:
                matched += 1
                consumed_locked.add(oid)
            elif match is not None:
                remaining_fills.pop(match)
                matched += 1
            else:
                problems.append({"code": "trade_missing_matching_fill", "order_id": oid})
        elif (oid is None and trade.get("status") in ("skipped", "locked") and trade.get("shares") == 0
              and trade.get("fill_id") is None and trade.get("sequence_no") is None):
            key = (trade.get("instrument_id"), trade.get("side"), str(trade.get("execution_time"))[:10], trade.get("reason"))
            source = next((i for i, (_, signature, statuses) in enumerate(anonymous)
                           if signature == key and trade["status"] in statuses), None)
            if source is not None:
                anonymous.pop(source)
                matched += 1
            else:
                problems.append({"code": "unidentified_trade_without_submitted_source"})
        else:
            problems.append({"code": "trade_without_submitted_source", "order_id": oid})
    for oid, fill in remaining_fills:
        problems.append({"code": "unconsumed_fill", "order_id": oid, "fill_id": fill.get("fill_id")})
    for oid, _, _ in anonymous:
        problems.append({"code": "unconsumed_anonymous_source", "order_id": oid})
    for oid in system - consumed_locked:
        if terminals[oid][0].get("status") == "locked":
            problems.append({"code": "unconsumed_system_locked", "order_id": oid})
    event_days = {r["trading_date"] for r in rows if r.get("phase") != "snapshot"}
    snapshot_days = {r["trading_date"] for r in rows if r.get("phase") == "snapshot"}
    return {"ok": not problems, "problems": problems, "submitted_rows": sum(map(len, submitted.values())),
            "orders_required": len(orders), "orders_linked": len(linked), "system_orders_verified": len(system),
            "trades_required": len(trades), "trades_linked": matched,
            "fills_required": len(fill_ids), "fills_unconsumed": len(remaining_fills),
            "anonymous_sources_unconsumed": len(anonymous),
            "explicit_no_order_days": sorted(set(execution_days) & snapshot_days - event_days)}


def check_outputs(out, comparison, signal_days, execution_days, ranking):
    checks = {"comparison": comparison.get("ok") is True}
    unions, intent_reports = {}, {}
    for arm in ARMS:
        folder = out / arm
        nav = load_jsonl(folder / "nav.jsonl")
        checks[arm + "_nav_coverage"] = tuple(row["date"] for row in nav) == tuple(signal_days)
        checks[arm + "_trades_nonempty"] = bool(load_jsonl(folder / "trades_raw.jsonl"))
        ledger = load_jsonl(folder / "ledger.jsonl")
        intent_reports[arm] = intent_coverage(ledger, load_jsonl(folder / "orders.jsonl"),
                                            load_jsonl(folder / "trades_raw.jsonl"), execution_days)
        checks[arm + "_intent_provenance"] = intent_reports[arm]["ok"]
        checks[arm + "_ledger_coverage"] = tuple(sorted({r["trading_date"] for r in ledger})) == tuple(execution_days)
        unions[arm] = summarize_ledger(folder / "ledger.jsonl")
        write_json(out / (arm + "_union.json"), unions[arm])
        checks[arm + "_union"] = union_ok(unions[arm])
    occupied = occupied_codes_at_decision(out / "A" / "ledger.jsonl")
    active = []
    for day in signal_days:
        held = occupied.get(day)
        if held is None:
            continue
        slots = max(10 - len(held), 0)
        candidates = [c for c in ranking(day)[:10] if c not in held][:slots]
        if slots > 0 and candidates:
            active.append({"date": day, "slots": slots, "candidates": candidates})
    band = comparison.get("band_equivalence") or {}
    checks["candidate_coverage"] = (band.get("status") == "pass" and
                                    band.get("n_days_checked") == len(signal_days) > 0 and
                                    band.get("n_days_required") == len(signal_days))
    checks["nonvacuous_candidates"] = bool(active)
    coverage_ok = all(value for key, value in checks.items()
                      if key.endswith(("coverage", "_intent_provenance")))
    return {"ok": all(checks.values()), "checks": checks,
            "completion": "COMPLETE" if coverage_ok else "INCOMPLETE",
            "intent_coverage": intent_reports,
            "candidate_active_days": len(active), "candidate_active_examples": active[:10]}


def build_context(cache, args, index_dates):
    from scripts.research.walkforward_eval import build_fold_execution_context
    return build_fold_execution_context(
        cache, fold_name=getattr(args, "fold", "F1"), index_dates=index_dates, raw_market_dir=args.raw_market_dir,
        status_db=args.status_db, st_policy="roster", corporate_actions=True,
        dividend_tax_policy="pretax")


def execute(args, out, inputs, code):
    ensure_frozen_code(code)
    guard = CpuReplayGuard()
    try:
        with guard:
            result = execute_cpu(args, out, inputs, code)
            guard.assert_clean()
            return {**result, "cpu_contract_state": "ENFORCED"}
    finally:
        write_json(out / "cpu_contract.json", guard.report())


def execute_cpu(args, out, inputs, code):
    active_guard()
    resource = resource_snapshot()
    write_json(out / "resource.json", resource)
    require(resource["satisfied"], "resource gate rejected/unknown")
    active_guard()
    assert_unchanged(inputs, code)
    runtime_args = argparse.Namespace(**{**vars(args), **inputs["execution_access_paths"]})
    identity_args = argparse.Namespace(**{**vars(args), **inputs["execution_paths"]})
    bindings = inputs["execution_path_bindings"]
    assert_access_bindings(bindings)
    cache = load_preds(inputs["preds"])
    active_guard()
    execution_inputs = execution_input_identity(identity_args, cache["codes"], access_bindings=bindings)
    execution_inputs["content_lock"] = content_lock_description()
    write_json(out / "execution_inputs.json", execution_inputs)
    with lock_execution_inputs(execution_inputs):
        write_json(out / "execution_inputs_locked.json", {
            "state": "CONTENT_LOCKED", "manifest_sha256": sha(out / "execution_inputs.json"),
            "existing_files_held": sum(item["exists"] for item in execution_inputs["files"].values())})
        return execute_frozen(args, out, inputs, code, cache, runtime_args, execution_inputs)


def execute_frozen(args, out, inputs, code, cache, runtime_args, execution_inputs):
    from scripts.research.neighborhood_validation import fee_kwargs, load_index

    assert_access_bindings(execution_inputs["access_bindings"])
    index_dates, _ = load_index(runtime_args.index_dir, "000300.SH")
    assert_access_bindings(execution_inputs["access_bindings"])
    signal_days, array_report = validate_arrays(cache, inputs["metadata"], index_dates)
    trusted_value = None
    if getattr(args, "study_plan", None):
        from scripts.research.four_arm_benchmark import trusted_benchmark
        from scripts.research.four_arm_reference import bind_sources
        runtime_plan = read_json(args.study_plan)
        bind_sources(runtime_plan, args.fold, execution_inputs)
        trusted_value = trusted_benchmark(runtime_plan, args.fold)
        write_json(out / 'benchmark_preflight.json', trusted_value)
    write_json(out / "arrays.json", array_report)
    evidence: dict[str, Any] = {}
    payloads, contexts = {}, {}
    for arm in (gate.ArmSpec("A"), gate.ArmSpec("A_deg", captured_factory(evidence))):
        active_guard()
        assert_unchanged(inputs, code)
        assert_execution_inputs(execution_inputs)
        # Rebuild: providers and states may contain lazy caches. No cross-arm state reuse.
        assert_access_bindings(execution_inputs["access_bindings"])
        context = build_context(cache, runtime_args, index_dates)
        assert_access_bindings(execution_inputs["access_bindings"])
        active_guard()
        assert_execution_inputs(execution_inputs)
        calendar = tuple(d.isoformat() for d in context.calendar)
        require(tuple(d for d in calendar if signal_days[0] <= d <= signal_days[-1]) == signal_days,
                "context main calendar mismatch")
        require(context.evaluation_end.isoformat() == signal_days[-1] and
                len([d for d in calendar if d > signal_days[-1]]) == 3 and
                len([d for d in calendar if d < signal_days[0]]) == 1, "terminal calendar mismatch")
        require(context.actions is not None, "corporate actions provider missing")
        contexts[arm.name] = {"calendar": calendar, "evaluation_end": str(context.evaluation_end),
                              "diagnostics": dict(context.diagnostics), "period_id": context.period_id,
                              "execution_config": context.execution_config.model_dump(mode="json"),
                              "actions_fingerprint": context.actions.fingerprint}
        if arm.name == "A_deg":
            require(contexts["A"] == contexts["A_deg"], "arm context drift")
        common = dict(pred_cache=cache, parquet_path=inputs["parquet"]["resolved"], mode="target",
                      target_size=100, sell_buffer=500, initial_capital=1_000_000.0,
                      execution_calendar=context.calendar, evaluation_end=context.evaluation_end,
                      raw_market_path=runtime_args.raw_market_dir, verified_execution_states=context.states,
                      corporate_action_provider=context.actions, execution_config=context.execution_config,
                      corporate_action_tax_policy="pretax", period_id=context.period_id,
                      exit_on_nonpositive=False, strong_buy_threshold=0.0, min_edge=0.0,
                      stop_half=None, stop_full=None, board_cap=None,
                      ic_gate_window=None, ic_gate_min_ic=None, buy_budget_denominator="actual",
                      rank_universe_lookup=None, buy_eligible_lookup=None, **fee_kwargs("historical"))
        assert_access_bindings(execution_inputs["access_bindings"])
        capture = {}
        if getattr(args, "study_plan", None):
            from scripts.research.four_arm_reports import capture_outcome
            capture["outcome_capture"] = capture_outcome
        payloads[arm.name] = gate._run_arm(
            arm=arm, common=common, out_dir=out, start_exclusive=context.calendar[0],
            end_inclusive=context.evaluation_end, **capture)
        assert_access_bindings(execution_inputs["access_bindings"])
        active_guard()
        assert_execution_inputs(execution_inputs)
    write_json(out / "execution_context.json", contexts)
    counters = ((payloads["A_deg"].get("policy_counters") or {}).get("strategy_counters") or {})
    identity_ok = (evidence.get("on_update_count", 0) > 0 and
                   counters.get("duplicate_event_count") == 0 and counters.get("stale_snapshot_count") == 0
                   and payloads["A"]["strategy_factory"] is None)
    write_json(out / "runtime_identity.json", {"A": {"path": "default target factory=None",
               "runtime_class_captured": False}, "A_deg": evidence, "identity_ok": identity_ok,
               "observer_order": "occupancy -> single delegate -> ledger (runner contract)",
               "config_hashes": {a: p["config_hash"] for a, p in payloads.items()},
               "config_hash_equality_is_not_a_gate": True})
    ranking = gate._ranking_closure(cache)
    comparison = gate._compare(out, arm_a="A", arm_b="A_deg", ranking=ranking, days=signal_days)
    checks = check_outputs(out, comparison, signal_days, contexts["A"]["calendar"], ranking)
    if getattr(args, "study_plan", None):
        from scripts.research.four_arm_run import arm_report
        benchmark = trusted_value
        report = arm_report("A", out, payloads["A"], signal_days, contexts["A"]["calendar"], benchmark)
        write_json(out / "A_report.json", report)
        from scripts.research.four_arm_proof import write_candidates
        write_candidates(out / 'candidate_evidence.jsonl', out / 'A/ledger.jsonl', signal_days, ranking)
    assert_execution_inputs(execution_inputs)
    assert_unchanged(inputs, code)
    return {"verdict": "PASS" if checks["ok"] and identity_ok else "FAIL", "checks": checks,
            "completion": checks.get("completion", "INCOMPLETE"),
            "runtime_identity_ok": identity_ok, "comparison_ok": comparison["ok"]}


def main(argv=None):
    args = parse_args(argv)
    out = claim_generation(args.generation)
    try:
        study_plan = None
        if args.fold != "F1" or args.study_plan:
            from scripts.research.four_arm_study import read_json, validate_plan
            require(bool(args.study_plan), "non-F1 execution requires study plan")
            study_plan = validate_plan(read_json(args.study_plan))
        write_json(out / "plan.json", {"arguments": vars(args), "fold": get_fold_v2_for_protocol(
            args.fold, "half_year").as_dict(), "arms": list(ARMS), "completion": "INCOMPLETE",
            "stage": "gate1",
            "study_plan_sha256": None if study_plan is None else study_plan['plan_sha256'],
            "mode": "execute" if args.execute else "dry-run", "execution_contract": CONTRACT,
            "common": {"price_basis": "raw", "fee_mode": "historical", "corporate_actions": True,
                       "tax_policy": "pretax", "initial_capital": 1_000_000, "terminal_buffer_days": 3,
                       "terminal_strategy": "ExitOnlyStrategy", "target_size": 100, "sell_buffer": 500},
            "A_deg_policy": gate._batched_factory(gate._DelegateObserver()).policy.as_dict()})
        if study_plan is not None:
            write_json(out / 'study_plan.json', study_plan)
        inputs = validate_inputs(args)
        code = code_identity()
        write_json(out / "code_identity.json", code)
        if study_plan is not None:
            from scripts.research.four_arm_reference import request_plan
            request_plan(args, inputs, code, "gate1")
            inputs['hashes'][str(Path(args.study_plan).resolve())] = sha(args.study_plan)
            from scripts.research.four_arm_proof import capture_sources
            capture_sources(out, code)
            from scripts.research.four_arm_benchmark import capture_benchmark
            capture_benchmark(study_plan, out)
            benchmark_path = Path(study_plan['descriptor']['benchmark']['snapshot_path']).resolve()
            inputs['hashes'][str(benchmark_path)] = study_plan['descriptor']['benchmark']['source_sha256']
        write_json(out / "input_identity.json", inputs)
        result = execute(args, out, inputs, code) if args.execute else {
            "verdict": "DRY_RUN_VALIDATED", "execution_input_state": "NOT_FROZEN_WORKSET_NOT_LOADED",
            "cpu_contract_state": "NOT_ESTABLISHED_DRY_RUN"}
        assert_unchanged(inputs, code)
    except Exception as exc:  # noqa: BLE001 -- preserve partial evidence; never synthesize PASS
        result = {"verdict": "ERROR", "completion": "INCOMPLETE", "error_type": type(exc).__name__,
                  "error_code": getattr(exc, "code", "execution_error"), "error": str(exc)}
    result = {**CONTRACT, **result}
    write_json(out / "verdict.json", result)
    write_json(out / "manifest.json", {"files": {str(p.relative_to(out)): sha(p)
               for p in sorted(out.rglob("*")) if p.is_file()}})
    return 0 if result["verdict"] in ("PASS", "DRY_RUN_VALIDATED") else 1


if __name__ == "__main__":
    raise SystemExit(main())
