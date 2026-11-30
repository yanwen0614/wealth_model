"""Merge setup facts with independent held actual/launcher closure; never infer UNKNOWN."""
import json
import time
from pathlib import Path

from .admission import THRESHOLDS
from .entry_contract import BASE_EXE, ROOT, VENV_SITE, same_binding
from .limits import JOB_FLAGS, WS_FLAGS, WS_MIN
from .policy import CANDIDATE as C
from .wire import check, integer, need, write


def zero_exit(record):
    need(record["held_wait"] is True, "held native wait missing")
    integer(record["native_exit"], "native exit", 0)


def validate(facts, worker, outer, expected, *, material, deadline, clock=time.monotonic):
    check(deadline, clock=clock)
    for record in (facts, worker, outer):
        same_binding(record, expected)
    need(outer["status"] == "OUTER_HELD_CLOSED" and outer["errors"] == [], "outer closure failed/UNKNOWN")
    check(deadline, clock=lambda: outer["observed_end_monotonic"])
    need(check(deadline, clock=clock) >= outer["observed_end_monotonic"], "outer closure clock regressed")
    ready = worker["readiness"]
    need(ready["status"] == "READY" and ready["absolute_deadline"] == deadline, "readiness incomplete/reset")
    need(ready["started_monotonic"] <= ready["ready_monotonic"] < ready["wait_deadline"]
         <= min(deadline, ready["started_monotonic"] + 600), "readiness wait/deadline differs")
    need(5 <= len(ready["samples"]) <= 120, "readiness sample count differs")
    for row in ready["samples"][-5:]:
        integer(row["cpu_available"], "readiness CPU", 2**64 - 1, C.readiness_bytes)
        need(row["readiness_check"] is True and row["error"] is None and row["threshold_bytes"] == C.readiness_bytes,
             "last readiness samples unready/UNKNOWN")
    need(ready["samples"][-1]["consecutive_ready"] == 5, "readiness consecutive gate incomplete")
    admission = worker["admission"]
    need(len(admission) == 3, "one fresh3x5 admission required")
    previous = ready["ready_monotonic"]
    for index, row in enumerate(admission):
        integer(row["index"], "admission index", index, index)
        need(row["passed"] is True and row["error"] is None and row["thresholds"] == THRESHOLDS,
             "fresh admission failed/UNKNOWN")
        stamp = check(deadline, clock=lambda row=row: row["observed_monotonic"])
        need(stamp >= previous + (5 if index else 0), "fresh admission time sequence invalid")
        previous = stamp
        for field, minimum in THRESHOLDS.items():
            integer(row["values"][field], field, 2**64 - 1, minimum)
            need(row["checks"][field] is True, "fresh admission field failed/UNKNOWN")
    need(facts["status"] == "SETUP_FACTS_ONLY_NOT_WHOLE_SUCCESS", "complete finite setup facts missing")
    for name in ("setup_completed", "both_generations_live", "optimizer_state_empty"):
        need(facts[name] is True, "setup fact missing: " + name)
    need(facts["shape"] == [1024, 80, 60] and facts["dtype"] == "float32"
         and facts["normalization"] == "relative", "original batch/schema differs")
    for name in ("internal_training_reserve_effective_bytes", "training_updates", "forward_backward_calls"):
        integer(facts[name], name, 0)
    need(facts["weights_published"] is False, "weight publication forbidden")
    integer(facts["logical_source_io_bytes"], "sourceIO", C.logical_io_bytes)
    stages = facts["stages"]
    required_stages = {"before_import_torch", "before_import_numpy", "before_import_pyarrow",
        "before_public_prepare", "before_batch_collation", "before_cuda_batch_transfer", "before_model_setup",
        "before_optimizer_scheduler_setup", "both_generations_batch_model_still_live"}
    need(required_stages.issubset({row["stage"] for row in stages}), "stage checks incomplete")
    previous = 0.0
    for row in stages:
        stamp = check(deadline, clock=lambda row=row: row["monotonic"])
        need(stamp >= previous, "stage clock regressed")
        previous = stamp
        integer(row["usage"]["peak"], "stage RSS", C.actual_peak_bytes, 1)
        integer(row["usage"]["commit_peak_bytes"], "stage private", C.private_commit_limit_bytes, 1)
        integer(row["owned"]["artifact_bytes"], "stage artifacts", C.artifact_bytes)
        integer(row["owned"]["log_bytes"], "stage logs", 32 * 1024**2)
    need(all(name in facts["runtime"] for name in ("actual_python", "torch", "numpy", "pyarrow", "backtest-core")),
         "required runtime origins/version facts missing")
    runtime = facts["runtime"]
    for name, version in material["module_versions"].items():
        row = runtime[name]
        need(Path(row["origin"]).resolve() == VENV_SITE.resolve() / name / "__init__.py"
             and row["version"] == row["distribution_version"] == version
             and Path(row["distribution_root"]).resolve() == VENV_SITE.resolve(), "runtime module facts differ: " + name)
    python = runtime["actual_python"]
    need(Path(python["executable"]).resolve() == BASE_EXE.resolve()
         and python["prefix"] == python["base_prefix"], "actual executable/prefix facts differ")
    need(runtime["backtest-core"]["version"] == material["backtest_core_version"]
         and Path(runtime["backtest-core"]["distribution_root"]).resolve() == VENV_SITE.resolve(), "core distribution differs")
    for name in ("training.bound_initialization", "training.factory", "data.training_preflight", "data.bound_loader",
                 "data.dataset", "data.reader", "data.schema", "data.scaler", "models.cnn_transformer.model", "criterion.emd_loss"):
        need(Path(runtime[name]["origin"]).resolve() == ROOT.joinpath(*name.split(".")).with_suffix(".py"),
             "project runtime origin differs: " + name)
    phases = facts["public_phases"]
    required = {"device", "bind"} | {prefix + role for role in ("training", "validation")
        for prefix in ("source_", "narrow_", "wide_plan_")} | {"training_wide", "validation_wide"}
    need(required.issubset({p["name"] for p in phases}) and all(p["status"] == "succeeded" for p in phases),
         "public preparation phases incomplete")
    need(set(facts["generations"]) == {"training", "validation"}, "dual split facts missing")
    for generation in facts["generations"].values():
        integer(generation["windows"], "split windows", 2**63 - 1, 1)
        need(generation["features"] == 80 and len(generation["generation_digest"]) == 64
             and len(generation["bundle_digest"]) == 64, "generation identity/schema incomplete")
    need(facts["generations"]["training"]["generation_digest"] !=
         facts["generations"]["validation"]["generation_digest"], "same generation used twice")
    need(facts["gpu"], "GPU facts UNKNOWN")
    for gpu in facts["gpu"]:
        need(gpu["status"] == "succeeded", "partial GPU facts")
        integer(gpu["peak_reserved_bytes"], "GPU reserved peak", C.gpu_reserved_peak_bytes)
        integer(gpu["free_bytes"], "GPU free", 2**64 - 1, C.gpu_free_bytes)
    monitor = worker["actual_measurement"]
    need(worker["status"] == "ACTUAL_SETUP_CLOSED" and monitor["measurement_gate_passed"] is True,
         "actual measurement not closed")
    need(monitor["released"] is True and monitor["errors"] == [], "actual lease/measurement failed")
    zero_exit(monitor)
    integer(monitor["final_peak_bytes"], "actual final RSS", C.actual_peak_bytes, 1)
    layers = monitor["layered_constraints"]
    need(layers["ready"] is True and layers["closed_after_held_final_queries"] is True,
         "private constraints/closure unknown")
    cfg = layers["configuration"]
    for field, value in (("flags", JOB_FLAGS), ("active_limit", 1), ("process_limit", C.private_commit_limit_bytes)):
        integer(cfg["job_before_assign"][field], "configured job " + field, value, value)
    need(cfg["job_before_assign"]["flags"] == JOB_FLAGS and cfg["job_before_assign"]["active_limit"] == 1
         and cfg["job_before_assign"]["process_limit"] == C.private_commit_limit_bytes,
         "K/job flags configuration differs")
    need(cfg["ws"] == {"minimum": WS_MIN, "maximum": C.ws_target_bytes, "flags": WS_FLAGS}, "T/WS differs")
    final = layers["final"]
    for field, value in (("flags", JOB_FLAGS), ("active_limit", 1), ("process_limit", C.private_commit_limit_bytes)):
        integer(final["job"][field], "final job " + field, value, value)
    for name, limit in (("total", 1), ("active", 0), ("terminated", 0)):
        integer(final["counts"][name], "job " + name, limit, limit)
    need(final["counts"] == {"total": 1, "active": 0, "terminated": 0}, "final job counts unknown/violated")
    for source, name in (("process_peak", "job_process_commit_peak_bytes"), ("job_commit_peak", "job_commit_peak_bytes")):
        value = integer(final["job"][source], source, C.private_commit_limit_bytes)
        need(type(layers[name]) is int and value == layers[name], "commit domain/history differs: " + source)
    private = integer(final["private"]["private_peak_bytes"], "private lifetime peak", C.private_commit_limit_bytes, 1)
    integer(layers["private_peak_bytes"], "recorded private peak", C.private_commit_limit_bytes, 1)
    need(private == layers["private_peak_bytes"], "private peak changed/fallback")
    zero_exit(outer["launcher"])
    zero_exit(outer["actual"])
    integer(outer["actual"]["final_usage"]["peak"], "outer actual RSS", C.actual_peak_bytes, 1)
    integer(outer["actual"]["final_usage"]["commit_peak_bytes"], "outer actual private", C.private_commit_limit_bytes, 1)
    need(outer["actual"]["final_usage"]["peak"] == monitor["final_peak_bytes"]
         and outer["actual"]["final_usage"]["commit_peak_bytes"] == private,
         "independent held actual counters disagree")
    need(outer["actual_identity"] == worker["actual_identity"] == facts["actual_identity"], "actual identity chain differs")
    need(facts["absolute_deadline"] == worker["absolute_deadline"] == outer["absolute_deadline"] == deadline,
         "deadline reset detected")
    integer(outer["owned"]["artifact_bytes"], "whole owned artifacts", C.artifact_bytes)
    integer(outer["owned"]["log_bytes"], "whole owned logs", 32 * 1024**2)
    check(deadline, clock=clock)
    return {"status": "SETUP_CAPACITY_OBSERVED_UNDER_SPECIFIED_T_K", "binding": expected,
        "scope": "setup only; not natural RSS needs/full training/formal admission authority",
        "R": C.actual_peak_bytes, "T": C.ws_target_bytes, "K": C.private_commit_limit_bytes,
        "source_io_bytes": facts["logical_source_io_bytes"], "actual_peak_RSS_bytes": monitor["final_peak_bytes"],
        "private_peak_bytes": private, "job_process_commit_peak_bytes": layers["job_process_commit_peak_bytes"],
        "job_commit_peak_bytes": layers["job_commit_peak_bytes"], "deadline": deadline}


def publish(root, seal, outer, *, deadline, clock=time.monotonic, writer=write):
    root = Path(root)
    try:
        check(deadline, clock=clock)
        future_bytes = sum(len(json.dumps(value, sort_keys=True, ensure_ascii=True).encode()) + 1
                           for value in (outer, seal))
        need(outer["owned"]["artifact_bytes"] + 2 * future_bytes <= C.artifact_bytes,
             "protocol publication would exceed artifact budget")
        writer(root / "OUTER_HELD.json", outer, deadline=deadline, clock=clock)
        writer(root / "SEAL.json", seal, deadline=deadline, clock=clock)
        check(deadline, clock=clock)
        return 0
    except BaseException as exc:  # noqa: BLE001
        try:
            writer(root / "ENTRY_FAILURE.json", {"status": "FAILED_OR_UNKNOWN", "binding": seal["binding"],
                "error": repr(exc), "late_success_forbidden": True})
        except BaseException:  # noqa: BLE001
            return 2
        return 1


def consumer_acceptance(root, entry_native, expected):
    """A seal alone cannot promote an UNKNOWN/late/nonzero entry-process exit."""
    from .wire import read
    root = Path(root)
    need(not (root / "ENTRY_FAILURE.json").exists() and not (root / "ENTRY_FAILURE.json.pending").exists(),
         "entry failure invalidates seal")
    seal = read(root / "SEAL.json")
    same_binding(seal, expected)
    same_binding(entry_native, expected)
    outer = read(root / "OUTER_HELD.json")
    need(entry_native["identity"] == outer["entry_identity"], "consumer held a different entry process")
    zero_exit(entry_native)
    check(seal["deadline"], clock=lambda: entry_native["exit_monotonic"])
    return seal
