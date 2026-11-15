"""Bounded current-source sample comparison. Real execution requires explicit opt-in."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import time
from contextlib import ExitStack
from pathlib import Path
from typing import Any

from .real_cache import cache_arrays, canonical, decode_actual, key_payload, literals
from .real_resources import (
    Artifacts,
    Budget,
    check_deadline,
    direct_python,
    environment_identity,
    held_worker,
    startup,
    verify_environment,
)
from .real_source import SPANS, Metered, collect, current_seal, discover, forecast, scan
from .row_oracle import compare_actual, enumerate_dependencies, select_rows
from .windows_read_lock import LockedRead

ROOT = Path(__file__).resolve().parents[3]
RAW = "Z:/dev/train_data_t1_v2/train_data_v1_F60-0f3a9834_20130101-20260930_990e3d03e1f9.parquet"
LOG = "D:/code/cnn_full_20260905/cnn/logs/walkforward_v2_halfyear/F1/run_s42"
CLAIMS = {"historical_training_source_binding": False, "source_PIT_verified": False,
          "bitwise_retraining_verified": False, "historical_tenfold_causality_verified": False}
PRODUCTION_BASELINE_PATHS = (
    "data/reader.py", "data/labels.py", "data/dataset.py", "data/cached_dataset.py",
    "data/feature_cache.py", "data/schema.py", "data/scaler.py", "data/excluded_codes.json",
)
SOURCE_BINDING_PATHS = (
    "scripts/__init__.py", "scripts/research/__init__.py",
) + tuple("scripts/research/causal_probe/" + name for name in (
    "__init__.py", "announcements.py", "cases.py", "compare.py", "contracts.py", "datasets.py",
    "fixtures.py", "observe.py", "oracle.py", "owner.py", "provenance.py", "quant_source.py",
    "real_cache.py", "real_resources.py", "real_selection.py", "real_source.py", "row_oracle.py", "windows_read_lock.py",
)) + tuple("data/" + name for name in (
    "schema.py", "scaler.py", "cached_dataset.py", "feature_cache.py", "reader.py", "labels.py", "dataset.py",
))


def mode_status(mode):
    if mode == "strict_historical":
        return "BLOCKED_HISTORICAL_SOURCE_BINDING"
    if mode != "current":
        raise ValueError("BLOCKED_INPUT: mode")
    return None


def safe_json(value):
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, dict):
        return {k: safe_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [safe_json(v) for v in value]
    return value


def source_paths():
    return [ROOT / relative for relative in SOURCE_BINDING_PATHS]


def source_snapshot():
    return {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in source_paths()}


def verify_source(expected):
    if canonical(source_snapshot()) != expected:
        raise ValueError("BLOCKED_INPUT: review-frozen source digest mismatch")


def validate_production_source():
    # The restricted key builder was reviewed against this immutable production code.
    diff = subprocess.run(["git", "-C", str(ROOT), "diff", "59f0abf0dce2da8a9268a6328dccf7627459117d",
                           "--", *PRODUCTION_BASELINE_PATHS], check=True, capture_output=True).stdout
    if diff:
        raise ValueError("BLOCKED_INPUT: production source differs from reviewed key/label contract")


def audit(request, artifacts):
    """Worker body; fixtures call this directly, CLI validates fixed production paths."""
    budget = Budget(8 * 1024**3, request["deadline"] - 15)
    artifacts.deadline = budget.deadline
    try:
        # Cover repeated owner/worker checks and the final small-artifact manifest reads.
        provenance_bytes = sum(path.stat().st_size for path in source_paths())
        budget.charge(8 * provenance_bytes + 2 * 1024**2, "provenance_conservative")
        budget.charge(32 * 1024**2, "artifact_manifest_conservative")
        return _audit_body(request, artifacts, budget)
    finally:
        artifacts.write("io_receipt.json", {"charged_bytes": budget.used, "limit": budget.limit,
                        "categories": budget.events, "deadline": budget.deadline}, final=True)


def _audit_body(request, artifacts, budget):
    import pyarrow.parquet as pq

    report: dict[str, Any] = dict(status="ERROR", **CLAIMS)
    metadata_identity = {}
    with ExitStack() as stack:
        def small(path):
            held = stack.enter_context(LockedRead(path))
            if held.before["size"] > 1024**2:
                raise ValueError("BLOCKED_INPUT: small metadata too large")
            budget.charge(held.before["size"], "metadata")
            payload = held.file.read()
            metadata_identity[str(held.path)] = dict(held.before, sha256=hashlib.sha256(payload).hexdigest())
            return json.loads(payload)

        cfg, identity = small(Path(request["log"]) / "config.json"), small(Path(request["log"]) / "run_identity.json")
        for role, (start, end) in SPANS.items():
            prefix = "TRAIN" if role == "training" else "VAL"
            if (cfg.get(prefix + "_START"), cfg.get(prefix + "_END")) != (start, end):
                raise ValueError("BLOCKED_INPUT: original config does not declare fixed F1 spans")
        manifest = small(Path(request["raw"]).with_suffix(".manifest.json"))
        excluded = small(ROOT / "data/excluded_codes.json")
        if excluded["excluded"]:
            raise ValueError("BLOCKED_INPUT: nonempty exclusion snapshot unsupported")
        raw = stack.enter_context(LockedRead(request["raw"]))
        stream = Metered(raw.file, budget)
        parquet = pq.ParquetFile(stream, pre_buffer=False)
        predicted = forecast(parquet, raw.before["size"])
        budget.reserve(predicted)
        artifacts.write("forecast.json", {"predicted_read": predicted, "raw_identity": raw.before,
                                           "historical_declaration": identity["parquet"]})
        seal = current_seal(stream)
        raw.verify()
        artifacts.write("current_source_seal.json", dict(current_sha256=seal, held_identity=raw.before,
                         verified_after_seal=raw.identity(), **CLAIMS))
        selections = discover(scan(parquet, ("code", "kline_time", "is_trading"), budget))
        budget.check()
        artifacts.write("sample_selection.json", selections)
        retained = collect(scan(parquet, ("code", "kline_time", "is_trading", "open"), budget), selections, seal)
        budget.check()
        artifacts.write("raw_rows.json", safe_json(retained))
        source = dict(raw.before, row_count=parquet.metadata.num_rows)
        schemas = literals(ROOT / "data/schema.py", budget=budget, stack=stack)
        scalers = literals(ROOT / "data/scaler.py", budget=budget, stack=stack)
        results, windows = {}, {}
        for role, span in SPANS.items():
            budget.check()
            selected_codes = [entry["code"] for entry in selections[role]["samples"].values() if entry]
            rows = [row for row in retained if row["code"] in selected_codes]
            expected = select_rows(rows, *span)
            budget.check()
            dependencies = enumerate_dependencies(expected)
            budget.check()
            payload = key_payload(cfg, role, span, source, str(parquet.schema_arrow), schemas, scalers)
            key = canonical(payload)[:16]
            with cache_arrays(Path(request["cache"]), key, budget) as (meta, arrays, held_ids):
                actual = decode_actual(meta, arrays, selected_codes, span[0], check=budget.check)
                budget.check()
                result = compare_actual(expected, dependencies, actual)
                budget.check()
                result.update(cache_key=key, cache_identity=held_ids, key_payload=payload,
                              absent_codes=actual["absent_codes"])
            per_code = {code: sum(w["code"] == code for w in dependencies["windows"]) for code in selected_codes}
            complete = (len(selected_codes) == 3 and all(per_code.values()) and dependencies["covered"]
                        and result["dependency_existence"])
            result["coverage_complete"] = complete
            results[role], windows[role] = result, dependencies
        raw.verify()
        budget.check()
        report["status"] = ("DIFFERENCE" if any(r["status"] == "DIFFERENCE" for r in results.values())
                            else "PASS_CURRENT_SOURCE_SAMPLE_COMPARISON" if all(
                                r["coverage_complete"] for r in results.values()) else "NOT_COVERED")
        artifacts.write("oracle_windows.json", safe_json(windows))
        artifacts.write("comparison.json", safe_json(results))
        artifacts.write("input_identity.json", dict(current_sha256=seal, held_identity=raw.before,
                         verified_final_identity=raw.identity(),
                         metadata_identity=metadata_identity, manifest_declaration=manifest,
                         manifest_is_content_seal=False, **CLAIMS))
        parquet.close()
        budget.check()
    report.update(read_bytes=budget.used, read_categories=budget.events)
    budget.check()
    return report


def validate_request(request):
    if set(request) != {"mode", "raw", "log", "cache", "deadline"}:
        raise ValueError("BLOCKED_INPUT: unknown request fields")
    if (request["raw"], request["log"], request["cache"]) != (RAW, LOG, "E:/cnn_cache"):
        raise ValueError("BLOCKED_INPUT: only fixed F1 production paths supported by CLI")
    if not math.isfinite(float(request["deadline"])):
        raise ValueError("BLOCKED_INPUT: deadline")
    mode_status(request["mode"])


def finalize(artifacts, report, code, worker=False):
    """Publish success only within the stop deadline; retain any late partial receipt."""
    if (report.get("status") == "PASS_CURRENT_SOURCE_SAMPLE_COMPARISON") != (code == 0):
        report = dict(report, observed_status=report.get("status"), observed_exit_code=code)
        report["status"] = "ERROR_EXIT_STATUS_INCONSISTENT"
        if code == 0:
            code = 1
    receipt = "worker_receipt.json" if worker else "receipt.json"

    def manifest(final):
        files = {}
        for path in sorted(artifacts.root.iterdir()):
            if not final and artifacts.deadline is not None:
                check_deadline(artifacts.deadline)
            if path.is_file():
                files[path.name] = {"size": path.stat().st_size,
                                    "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        artifacts.write("MANIFEST.json", {"excludes_self": True, "files": files}, final=final)

    try:
        if code == 0:
            check_deadline(artifacts.deadline)
        artifacts.write(receipt, dict(report, exit_code=code), final=code != 0)
        if not worker:
            manifest(code != 0)
        if code == 0:
            check_deadline(artifacts.deadline)
    except ValueError as exc:
        if str(exc) != "RESOURCE_DEADLINE":
            raise
        for name in (receipt, "MANIFEST.json"):
            path = artifacts.root / name
            if path.exists():
                path.rename(artifacts.root / (name + ".late"))
        code = 1
        artifacts.write(receipt, dict(status="RESOURCE_DEADLINE", exit_code=code, **CLAIMS), final=True)
        if not worker:
            manifest(True)
    return code


def main(argv=None):
    entered_at = time.time()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--expected-head", required=True)
    parser.add_argument("--expected-source-sha256", required=True,
                        help="Review-frozen canonical source SHA, including uncommitted new modules")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--worker", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if not args.execute:
        parser.error("--execute requires a separately authorized real execution window")
    out = Path(args.out).absolute()
    if not out.resolve().is_relative_to((ROOT / "tmp").resolve()) or not out.name.startswith("causal_probe_real_"):
        parser.error("output must be a dedicated local tmp/causal_probe_real_<generation>")
    if not args.worker:
        out.mkdir(parents=True, exist_ok=False)
    artifacts = Artifacts(out)
    locks = ExitStack()
    request = None
    report = dict(status="ERROR", **CLAIMS)
    code = 1
    try:
        preflight_stop = entered_at + 20 * 60 - 15
        check_deadline(preflight_stop)
        head = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"],
                              check=True, capture_output=True, text=True).stdout.strip()
        check_deadline(preflight_stop)
        if head != args.expected_head:
            raise ValueError("BLOCKED_INPUT: frozen HEAD mismatch")
        verify_source(args.expected_source_sha256)
        check_deadline(preflight_stop)
        validate_production_source()
        check_deadline(preflight_stop)
        held_request = locks.enter_context(LockedRead(args.request))
        if held_request.before["size"] > 16384:
            raise ValueError("BLOCKED_INPUT: request size")
        request = json.load(held_request.file)
        validate_request(request)
        request["deadline"] = min(float(request["deadline"]), entered_at + 20 * 60)
        artifacts.deadline = request["deadline"] - 15
        check_deadline(artifacts.deadline)
        if args.worker:
            if os.getppid() != args.worker:
                raise ValueError("BLOCKED_INPUT: worker must be held by its owner")
            saved = json.load(locks.enter_context(LockedRead(out / "source_identity.json")).file)
            if saved != source_snapshot():
                raise ValueError("BLOCKED_INPUT: frozen source mismatch")
            owner_environment = json.load(locks.enter_context(LockedRead(out / "environment_owner.json")).file)
            actual_environment = environment_identity()
            check_deadline(artifacts.deadline)
            artifacts.write("environment_worker.json", actual_environment)
            verify_environment(owner_environment, actual_environment)
            report = audit(request, artifacts)
            if saved != source_snapshot():
                raise ValueError("BLOCKED_INPUT: source changed during audit")
        else:
            artifacts.write("request.json", request)
            artifacts.write("source_identity.json", source_snapshot())
            locks.enter_context(LockedRead(out / "request.json"))
            locks.enter_context(LockedRead(out / "source_identity.json"))
            blocked = mode_status(request["mode"])
            if blocked:
                report["status"] = blocked
            else:
                artifacts.write("environment_owner.json", environment_identity())
                check_deadline(artifacts.deadline)
                locks.enter_context(LockedRead(out / "environment_owner.json"))
                observations = startup(request["deadline"] - 15)
                check_deadline(artifacts.deadline)
                artifacts.write("startup.json", observations)
                child_args = direct_python(["-m", "scripts.research.causal_probe.real_selection",
                              "--request", str(out / "request.json"), "--out", str(out),
                              "--expected-head", args.expected_head, "--expected-source-sha256", args.expected_source_sha256,
                              "--execute", "--worker", str(os.getpid())])
                held = held_worker(child_args, out, request["deadline"] - 15)
                artifacts.write("held_worker.json", held, final=True)
                if held["failure"] or held["exit_code"] not in (0, 2):
                    raise ValueError(f"RESOURCE_WORKER_FAILURE:{held['failure']}:{held['exit_code']}")
                report = json.loads((out / "worker_receipt.json").read_text())
                declared_exit = report.get("exit_code")
                if (type(declared_exit) is not int or declared_exit != held["exit_code"]
                        or (report.get("status") == "PASS_CURRENT_SOURCE_SAMPLE_COMPARISON") != (held["exit_code"] == 0)):
                    raise ValueError("BLOCKED_WORKER_RECEIPT_EXIT_MISMATCH: "
                                     f"actual={held['exit_code']!r} declared={declared_exit!r} status={report.get('status')!r}")
                check_deadline(artifacts.deadline)
        code = 0 if report["status"] == "PASS_CURRENT_SOURCE_SAMPLE_COMPARISON" else 2
        for lock in (held_request,):
            lock.verify()
        verify_source(args.expected_source_sha256)
        check_deadline(artifacts.deadline)
    except Exception as exc:  # noqa: BLE001 - preserve failures without success claims
        code = 1
        reason = str(exc).split(":", 1)[0]
        status = reason if reason.startswith(("RESOURCE_", "BLOCKED_")) else "ERROR"
        if isinstance(exc, OSError):
            status = "BLOCKED_INPUT_LOCK_OR_IO"
        report = dict(status=status, error=type(exc).__name__, detail=str(exc), **CLAIMS)
    finally:
        try:
            locks.close()
        except (OSError, ValueError) as exc:
            report, code = dict(status="BLOCKED_INPUT_FINAL_IDENTITY", detail=str(exc), **CLAIMS), 1
    return finalize(artifacts, report, code, worker=bool(args.worker))


if __name__ == "__main__":
    raise SystemExit(main())
