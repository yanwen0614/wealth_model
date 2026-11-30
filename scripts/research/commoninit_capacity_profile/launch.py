"""ENTRY0002 outer owner, private launcher and direct-actual composition."""
import time

ENTRY_STARTED = time.monotonic()  # Before argument, GO, material or resource validation.

import argparse
import json
import os
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from scripts.research.commoninit_capacity_profile import admission, closure, readiness
from scripts.research.commoninit_capacity_profile.entry_contract import (
    BASE_EXE,
    VENV_SITE,
    binding,
    claim_go,
    same_binding,
    verify_materials,
)
from scripts.research.commoninit_capacity_profile.limits import Layered, WindowsJob
from scripts.research.commoninit_capacity_profile.native import Held
from scripts.research.commoninit_capacity_profile.owned_scan import scan
from scripts.research.commoninit_capacity_profile.ownership import adopt_offer, transfer_to_outer
from scripts.research.commoninit_capacity_profile.policy import CANDIDATE as C
from scripts.research.commoninit_capacity_profile.supervisor import monitor
from scripts.research.commoninit_capacity_profile.wire import check, digest, need, raw_read, read, wait_record, write


def authorize(raw, sha, *, deadline, parent, clock=time.monotonic, writer=write, verifier=verify_materials):
    go, root, claim = claim_go(raw, sha, parent=parent, deadline=deadline, clock=clock, writer=writer)
    try:
        material = verifier(go, deadline=deadline, clock=clock)
        check(deadline, clock=clock)
        return {"go": go, "root": str(root), "claim": claim, "binding": binding(go, sha),
                "material": material, "deadline": deadline}
    except BaseException as exc:
        setattr(exc, "claim_root", root)
        raise


def admit_and_start(ctx, *, ready, fresh, start, clock=time.monotonic):
    check(ctx["deadline"], clock=clock)
    ctx["readiness"] = ready(ctx)
    check(ctx["deadline"], clock=clock)
    ctx["admission"] = fresh(ctx)
    check(ctx["deadline"], clock=clock)
    return start(ctx)


def watch_launcher(native, root, expected, *, deadline, clock=time.monotonic, sleep=time.sleep,
                   writer=write, loader=read, exists=lambda path: path.exists(), adopter=adopt_offer,
                   owned_scan=scan):
    root, actual = Path(root), None
    result: dict[str, Any] = {"status": "FAILED_OR_UNKNOWN", "binding": expected, "errors": [], "actual_identity": None,
        "launcher": {"held_wait": False, "native_exit": None, "final_usage": None, "identity": native.identity()},
        "actual": {"held_wait": False, "native_exit": None, "final_usage": None}, "absolute_deadline": deadline}
    last_scan = clock() - 1
    try:
        while True:
            check(deadline, clock=clock)
            if actual is None and exists(root / "ACTUAL_OFFER.json"):
                offer = loader(root / "ACTUAL_OFFER.json")
                actual = adopter(offer, expected, result["launcher"]["identity"])
                result["actual_identity"] = offer["actual_identity"]
                writer(root / "OUTER_ACCEPTED.json", {"binding": expected,
                    "actual_identity": result["actual_identity"]}, deadline=deadline, clock=clock)
            if actual is not None:
                usage = actual.memory()
                from scripts.research.commoninit_capacity_profile.wire import integer
                integer(usage["peak"], "outer held actual RSS", C.actual_peak_bytes, 1)
                integer(usage["commit_peak_bytes"], "outer held actual private peak", C.private_commit_limit_bytes, 1)
            if clock() - last_scan >= 1:
                result["owned"] = owned_scan(root, deadline, clock=clock)
                last_scan = clock()
            code = native.exit_code()
            check(deadline, clock=clock)
            if code is not None:
                result["launcher"].update(held_wait=True, native_exit=code)
                need(type(code) is int and code == 0, "launcher native exit nonzero/UNKNOWN")
                if actual is None:
                    raise RuntimeError("launcher exited without independent actual handle")
                actual_code = actual.exit_code()
                need(type(actual_code) is int and actual_code == 0, "actual native closure UNKNOWN/nonzero")
                result["actual"].update(held_wait=True, native_exit=actual_code)
                result["actual"]["final_usage"] = actual.memory()
                result["launcher"]["final_usage"] = native.memory()
                result["owned"] = owned_scan(root, deadline, clock=clock)
                check(deadline, clock=clock)
                result["status"] = "OUTER_HELD_CLOSED"
                break
            sleep(min(.02, max(0, deadline - clock())))
    except BaseException as exc:  # noqa: BLE001
        result["errors"].append(repr(exc))
        for held, record in ((actual, result["actual"]), (native, result["launcher"])):
            if held is not None:
                try:
                    code = held.stop_wait(2)
                    need(type(code) is int, "stop/wait UNKNOWN")
                    record.update(held_wait=True, native_exit=code)
                    record["final_usage"] = held.memory()
                except BaseException as failure:  # noqa: BLE001
                    result["errors"].append(repr(failure))
    finally:
        for held, record in ((actual, result["actual"]), (native, result["launcher"])):
            if held is not None and record["held_wait"]:
                try:
                    held.close()
                except BaseException as exc:  # noqa: BLE001
                    result["errors"].append(repr(exc))
                    result["status"] = "FAILED_OR_UNKNOWN"
        result["observed_end_monotonic"] = clock()
    return result


def start_actual(ctx):
    root, material = Path(ctx["root"]), ctx["material"]
    actual_context = {"mode": "CAPACITY_SETUP", "go_status": ctx["go"]["status"], "root": str(root),
        "binding": ctx["binding"], "deadline": ctx["deadline"], "launcher_pid": os.getpid(),
        "base_python": str(BASE_EXE.resolve(strict=True)), "venv_site": str(VENV_SITE),
        "execution_root": str(ROOT), "material": material,
        "prefix_pins": {name: material["controller_files"]["scripts/research/commoninit_capacity_profile/" + name + ".py"]
                        for name in ("wire", "native")}}
    context_path = root / "ACTUAL_CONTEXT.json"
    write(context_path, actual_context, deadline=ctx["deadline"])
    process, native = None, None
    last_scan = time.monotonic()
    try:
        with (root / "actual.log").open("xb") as log:
            check(ctx["deadline"])
            process = subprocess.Popen([str(BASE_EXE), "-I", "-S", "-B", str(Path(__file__).with_name("actual.py")),
                "--context", str(context_path), "--context-sha", digest(raw_read(context_path))],
                cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
            native = Held(int(getattr(process, "_handle")))
            claim = wait_record(root / "ACTUAL_IDENTITY.json", ctx["deadline"], alive=lambda: native.exit_code() is None)
            same_binding(claim, ctx["binding"])
            constraints = Layered(WindowsJob(native), owner_pid=os.getpid())

            def acknowledge(identity):
                check(ctx["deadline"])
                handle = transfer_to_outer(native, ctx["outer_identity"])
                offer = {"binding": ctx["binding"], "actual_identity": identity, "outer_handle": handle,
                         "constraints_before_release": constraints.record}
                write(root / "ACTUAL_OFFER.json", offer, deadline=ctx["deadline"])
                accepted = wait_record(root / "OUTER_ACCEPTED.json", ctx["deadline"])
                same_binding(accepted, ctx["binding"])
                need(accepted["actual_identity"] == identity, "outer did not attest the same held actual")
                write(root / "ACTUAL_ACK.json", identity, deadline=ctx["deadline"])

            def pause(seconds):
                nonlocal last_scan
                if time.monotonic() - last_scan >= 1:
                    scan(root, ctx["deadline"])
                    last_scan = time.monotonic()
                time.sleep(min(seconds, max(0, ctx["deadline"] - time.monotonic())))

            measured = monitor(native, claim, cap=C.actual_peak_bytes, deadline=ctx["deadline"],
                acknowledge=acknowledge, clock=time.monotonic, pause=pause, limits=constraints)
            ack_present = (root / "ACTUAL_ACK.json").exists()
            measured["ack_publication_file_observed"] = ack_present
            measured["heavy_release_scope"] = ("ACK_CALLBACK_COMPLETED" if measured["acknowledged"]
                else "ACK_PUBLISHED_RELEASE_UNCERTAIN" if ack_present else "NO_PUBLISHED_ACK_OBSERVED")
            write(root / "ACTUAL_MEASUREMENT.json", {"binding": ctx["binding"], "measurement": measured})
            check(ctx["deadline"])
            need(measured["measurement_gate_passed"] is True, "actual held setup failed: " + repr(measured))
            need(process.wait(timeout=2) == 0, "actual Popen closure differs from held native")
        facts = read(root / "SETUP_FACTS.json")
        same_binding(facts, ctx["binding"])
        need(facts["actual_identity"] == claim and facts["setup_completed"] is True, "setup facts absent/misbound")
        check(ctx["deadline"])
        result = {"status": "ACTUAL_SETUP_CLOSED", "binding": ctx["binding"], "actual_identity": claim,
            "actual_measurement": measured, "owned": scan(root, ctx["deadline"]),
            "readiness": ctx["readiness"], "admission": ctx["admission"], "absolute_deadline": ctx["deadline"]}
        write(root / "WORKER_RESULT.json", result, deadline=ctx["deadline"])
        check(ctx["deadline"])
        return result
    finally:
        if native is not None and not native.closed:
            waited = False
            try:
                code = native.stop_wait(2)
                need(type(code) is int, "actual cleanup native UNKNOWN")
                waited = True
                native.memory()  # Query after held exit even on pre-monitor startup failure.
            finally:
                if waited:
                    native.close()
        if process is not None and process.poll() is None:
            process.kill()  # Only the directly-created basePython Popen handle; no PID lookup.
            process.wait(timeout=2)


def worker(context_path, context_sha):
    raw = raw_read(context_path)
    need(digest(raw) == context_sha, "launcher context SHA differs")
    ctx = json.loads(raw)
    root, go = Path(ctx["root"]), ctx["go"]
    check(ctx["deadline"])
    need(ctx["deadline"] == ctx["started"] + C.total_seconds, "whole deadline was reset")
    need(os.getppid() == ctx["outer_identity"]["pid"], "launcher is not the known outer's child")
    go_raw = raw_read(ctx["go_path"])
    need(digest(go_raw) == ctx["binding"]["go_sha256"] and json.loads(go_raw) == go,
         "trusted GO changed before launcher")
    need(read(root / "GO_CONSUMED.json") == ctx["claim"], "early durable GO claim missing")
    write(root / "LAUNCHER_CONSUMED.json", {"binding": ctx["binding"], "pid": os.getpid()}, deadline=ctx["deadline"])
    ctx["material"] = verify_materials(go, deadline=ctx["deadline"])

    def ready(value):
        receipt = readiness.wait_for_cpu_readiness(absolute_deadline=value["deadline"],
            emit=lambda row: write(root / ("readiness_" + str(row.index) + ".json"), asdict(row)))
        result = asdict(receipt)
        write(root / "READINESS.json", result, deadline=value["deadline"])
        return result

    def fresh(value):
        rows = admission.fresh(provider=admission.Probe(root.anchor), deadline=value["deadline"],
            emit=lambda row: write(root / ("admission_" + str(row["index"]) + ".json"), row))
        write(root / "ADMISSION.json", {"binding": value["binding"], "samples": rows}, deadline=value["deadline"])
        return rows

    return admit_and_start(ctx, ready=ready, fresh=fresh, start=start_actual)


def run_outer(go_path, go_sha, *, started=ENTRY_STARTED):
    from scripts.research.commoninit_capacity_profile.entry_contract import EVIDENCE_PARENT
    deadline = started + C.total_seconds
    check(deadline)
    root, native, process = None, None, None
    try:
        ctx = authorize(raw_read(go_path), go_sha, deadline=deadline, parent=EVIDENCE_PARENT)
        root = Path(ctx["root"])
        own = Held(-1)
        try:
            identity = own.identity()
        finally:
            own.close()
        ctx.update(outer_identity=identity, started=started, go_path=str(Path(go_path).resolve(strict=True)))
        context_path = root / "LAUNCHER_CONTEXT.json"
        write(context_path, ctx, deadline=deadline)
        with (root / "launcher.log").open("xb") as log:
            check(deadline)
            process = subprocess.Popen([str(BASE_EXE), "-I", "-S", "-B", str(Path(__file__).resolve()),
                "--worker", "--context", str(context_path), "--context-sha", digest(raw_read(context_path))],
                cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
            native = Held(int(getattr(process, "_handle")))
            outer = watch_launcher(native, root, ctx["binding"], deadline=deadline)
            if outer["status"] != "OUTER_HELD_CLOSED":
                write(root / "OUTER_HELD_FAILED.json", outer)
            need(outer["status"] == "OUTER_HELD_CLOSED", "outer actual/launcher closure failed: " + repr(outer))
            need(process.wait(timeout=2) == 0, "launcher Popen exit differs")
        worker_result, facts = read(root / "WORKER_RESULT.json"), read(root / "SETUP_FACTS.json")
        outer["entry_identity"] = identity
        seal = closure.validate(facts, worker_result, outer, ctx["binding"], material=ctx["material"], deadline=deadline)
        seal["facts_sha256"], seal["worker_sha256"] = digest(raw_read(root / "SETUP_FACTS.json")), digest(raw_read(root / "WORKER_RESULT.json"))
        return closure.publish(root, seal, outer, deadline=deadline)
    except BaseException as exc:  # noqa: BLE001
        root = root or getattr(exc, "claim_root", None)
        if root is not None:
            try:
                write(root / "ENTRY_FAILURE.json", {"status": "FAILED_OR_UNKNOWN", "error": repr(exc),
                    "late_success_forbidden": True, "absolute_deadline": deadline})
            except BaseException:  # noqa: BLE001
                return 2
        return 1
    finally:
        if native is not None and not native.closed:
            native.stop_wait(2)
            native.memory()
            native.close()
        if process is not None and process.poll() is None:
            process.kill()
            process.wait(timeout=2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--go-file")
    parser.add_argument("--go-sha256")
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--context")
    parser.add_argument("--context-sha")
    args = parser.parse_args()
    if args.worker:
        need(args.context and args.context_sha and not args.go_file, "private launcher context required")
        worker(args.context, args.context_sha)
        return 0
    need(args.go_file and args.go_sha256 and not args.context, "explicit separately authorized GO required")
    return run_outer(args.go_file, args.go_sha256, started=ENTRY_STARTED)


if __name__ == "__main__":
    raise SystemExit(main())
