"""Serial owner with truthful Popen exits; no implicit execution on import."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from datetime import UTC, datetime

from .contracts import CASES, ROOT, digest, output_path, require, write_json
from .provenance import frozen_head, manifest, snapshot, verify_sources


def run_owner(args) -> int:
    frozen_head(args.expected_head)
    out = output_path(args.out)
    require(not out.exists(), "generation_exists", str(out))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.mkdir()
    report = {"status": "INCOMPLETE", "receipts": [], "source_PIT_verified": False,
              "all_declared_stages_passed": False,
              "historical_tenfold_causality_verified": False, "bitwise_retraining_verified": False,
              "memory_limit_enforced": False, "allocation_estimate": "one CPU child, <=2GiB RAM, 90s per child",
              "trace_boundary": "application-level row-group decode and logical dependencies; no OS syscall claim"}
    exit_code = 1
    try:
        report["source"] = snapshot(out, args.expected_head)
        env = {**os.environ, "PYTHONPATH": str(ROOT), "PYTHONDONTWRITEBYTECODE": "1",
               "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
               "OPENBLAS_NUM_THREADS": "1", "NUMEXPR_NUM_THREADS": "1"}
        stages = ["prepare", *CASES, "announcements", "unit"]
        for stage in stages:
            command = [sys.executable, "-B", "-m", "scripts.research.causal_boundary_probe",
                       "--execute", "--case", stage, "--out", str(out), "--expected-head", args.expected_head]
            if stage == "prepare":
                if args.quant_repo:
                    command += ["--quant-repo", args.quant_repo]
                if args.quant_commit:
                    command += ["--quant-commit", args.quant_commit]
            if stage == "unit":
                command = [sys.executable, "-B", "-m", "unittest", "tests.unit.scripts.test_causal_boundary_probe"]
            start = datetime.now(UTC).isoformat()
            with (out / (stage + "_stdout.log")).open("w", encoding="utf-8") as stdout, (
                    out / (stage + "_stderr.log")).open("w", encoding="utf-8") as stderr:
                child = subprocess.Popen(command, cwd=ROOT, env=env, stdout=stdout, stderr=stderr)
                receipt = {"stage": stage, "owner_pid": os.getpid(), "child_pid": child.pid,
                           "start_utc": start, "argv": command, "true_child_exit": None,
                           "exit_authority": "owner-held subprocess.Popen.wait"}
                write_json(out / (stage + "_started.json"), receipt)
                elapsed = time.monotonic()
                try:
                    actual = child.wait(timeout=90)
                    receipt["timed_out"] = False
                except subprocess.TimeoutExpired:
                    child.kill()
                    actual = child.wait()
                    receipt["timed_out"] = True
                receipt.update(true_child_exit=actual, end_utc=datetime.now(UTC).isoformat(),
                               duration_seconds=time.monotonic() - elapsed)
            write_json(out / (stage + "_exit.json"), receipt)
            report["receipts"].append(receipt)
            expected = 10 if stage in {"context58", "end_extra", "feature_shift"} else 0
            require(actual == expected and not receipt["timed_out"], "child_exit", stage)
            if stage not in {"prepare", "unit"}:
                result = json.loads((out / ("report_" + stage + ".json")).read_text(encoding="utf-8"))
                accepted = {"DETECTED_FAULT"} if expected == 10 else {"PASS"}
                if stage == "announcements":
                    accepted.add("BLOCKED")
                require(result["status"] in accepted, "child_report", stage)
            verify_sources(out, args.expected_head)
        inputs = json.loads((out / "inputs.json").read_text(encoding="utf-8"))
        for item in inputs.values():
            require(digest(out / item["file"]) == item["sha256"], "input_changed", item["file"])
        optional = json.loads((out / "report_announcements.json").read_text(encoding="utf-8"))["announcements"]
        report["announcement_status"] = optional["status"]
        report["all_declared_stages_passed"] = optional.get("probe_passed", False)
        report["status"] = "PASS_SYNTHETIC_DATASET_AND_SENSITIVITY_ONLY"
        exit_code = 0
    except Exception as exc:  # noqa: BLE001 - always preserve incomplete owner receipts
        report.update(status="FAIL_OR_INCOMPLETE", error=type(exc).__name__, detail=str(exc))
    finally:
        write_json(out / "OWNER_REPORT.json", report)
        manifest(out)
    return exit_code
