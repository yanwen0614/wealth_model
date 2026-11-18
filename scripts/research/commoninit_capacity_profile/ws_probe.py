"""One fixed own-child WS mechanism experiment, never a Torch capacity run."""
import ctypes as c
import hashlib
import json
import os
import secrets
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from scripts.research.commoninit_capacity_profile.handshake import exclusive_json, read_record
from scripts.research.commoninit_capacity_profile.native import Held
from scripts.research.commoninit_capacity_profile.policy import need

WS_MAX, TOUCH, MINIMUM = 32 * 1024**2, 64 * 1024**2, 1024**2


def get_ws(held):
    api = held.k.GetProcessWorkingSetSizeEx
    api.argtypes = [c.c_void_p, c.c_void_p, c.c_void_p, c.c_void_p]
    minimum, maximum, flags = c.c_size_t(), c.c_size_t(), c.c_ulong()
    c.set_last_error(0)
    ok = api(held.handle, c.byref(minimum), c.byref(maximum), c.byref(flags))
    return {"ok": int(ok), "winerror": c.get_last_error(), "minimum": int(minimum.value),
            "maximum": int(maximum.value), "flags": int(flags.value)}


def set_ws(held, flags):
    api = held.k.SetProcessWorkingSetSizeEx
    api.argtypes = [c.c_void_p, c.c_size_t, c.c_size_t, c.c_ulong]
    c.set_last_error(0)
    ok = api(held.handle, MINIMUM, WS_MAX, flags)
    return {"ok": int(ok), "winerror": c.get_last_error(), "requested_minimum": MINIMUM,
            "requested_maximum": WS_MAX, "requested_flags": flags}


def child(job, nonce, deadline):
    from scripts.research.commoninit_capacity_profile.handshake import publish_and_wait
    publish_and_wait(job, "own_ws_mechanism_0001", nonce, deadline)
    k = c.WinDLL("kernel32", use_last_error=True)
    k.VirtualAlloc.argtypes = [c.c_void_p, c.c_size_t, c.c_ulong, c.c_ulong]
    k.VirtualAlloc.restype = c.c_void_p
    address = k.VirtualAlloc(None, TOUCH, 0x3000, 4)
    need(bool(address), "own bounded allocation failed: " + str(c.get_last_error()))
    began = time.monotonic()
    c.memset(address, 1, TOUCH)
    held = Held(-1)
    try:
        exclusive_json(Path(job) / "touched.json", {"touched_bytes": TOUCH,
            "elapsed_touch_seconds": time.monotonic() - began, "memory": held.memory()})
    finally:
        held.close()
    time.sleep(.1)
    need(time.monotonic() < deadline, "small child late exit")


def case(destination, name, own, absolute_deadline):
    job = destination / name
    job.mkdir()
    nonce = secrets.token_hex(32)
    deadline = min(absolute_deadline, time.monotonic() + 20)
    program = ("import sys; sys.path.insert(0," + repr(str(ROOT)) + "); "
        "from scripts.research.commoninit_capacity_profile.ws_probe import child; "
        "child(" + repr(str(job)) + "," + repr(nonce) + "," + repr(deadline) + ")")
    record: dict[str, Any] = {"name": name, "nonce": nonce, "status": "STARTED", "errors": [], "released": False,
              "final_memory": None, "native_exit": None, "max_combined_peak_bytes": 0}
    started = time.monotonic()
    with (job / "child.log").open("xb") as log:
        process = subprocess.Popen([sys.executable, "-I", "-S", "-B", "-c", program],
            cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        native = Held(int(getattr(process, "_handle")))
        try:
            ident = native.identity()
            need(ident["pid"] == process.pid and ident["parent_pid"] == os.getpid(), "direct child")
            need(Path(ident["image"]).resolve() == Path(sys.executable).resolve(), "basePython image")
            record["held_identity"] = ident
            while not (job / "identity.json").exists():
                need(time.monotonic() < deadline, "identity deadline")
                need(native.exit_code() is None, "child exited before identity")
                time.sleep(.02)
            claim = read_record(job / "identity.json")
            need(claim == dict(ident, nonce=nonce, job_id="own_ws_mechanism_0001"), "nonce/full identity")
            record.update(child_identity=claim, before_memory=native.memory(), before_ws=get_ws(native))
            need(record["before_ws"]["ok"] != 0, "initial getter failed")
            if name != "baseline":
                record["setter"] = set_ws(native, 14 if name == "negative_flags" else 6)
                record["readback"] = get_ws(native)
                need(record["readback"]["ok"] != 0, "readback getter failed")
                if name == "negative_flags":
                    need(record["setter"]["ok"] == 0 and record["setter"]["winerror"] == 87,
                         "contradictory flag negative differs")
                    need(record["readback"] == record["before_ws"], "failed setter altered limits")
                    record["expected_negative"] = True
                else:
                    need(record["setter"]["ok"] != 0, "hard WS setter failed")
                    got = record["readback"]
                    need(got["minimum"] == MINIMUM and got["maximum"] == WS_MAX
                         and got["flags"] & 4 and not got["flags"] & 8, "hard WS readback differs")
                    need(record["before_memory"]["peak"] <= WS_MAX, "startup already above fixed WS cap")
            if name != "negative_flags":
                exclusive_json(job / "ack.json", claim)
                record["released"] = True
                while True:
                    need(time.monotonic() < deadline, "own experiment deadline")
                    measured = native.memory()
                    combined = own.memory()["peak"] + measured["peak"]
                    record["max_combined_peak_bytes"] = max(combined, record["max_combined_peak_bytes"])
                    need(combined <= 256 * 1024**2, "combined own RSS exceeded")
                    if native.exit_code() is not None:
                        break
                    time.sleep(.02)
                touched = read_record(job / "touched.json")
                record["touch_receipt"] = touched
                need(touched["touched_bytes"] == TOUCH, "bounded touch receipt differs")
        except BaseException as exc:  # noqa: BLE001
            record["errors"].append(repr(exc))
        finally:
            try:
                record["native_exit"] = native.stop_wait(2)
                record["held_wait"] = True
                record["popen_exit"] = process.wait(timeout=2)
                record["final_memory"] = native.memory()
                combined = own.memory()["peak"] + record["final_memory"]["peak"]
                record["max_combined_peak_bytes"] = max(combined, record["max_combined_peak_bytes"])
                need(combined <= 256 * 1024**2, "final combined RSS exceeded")
                need(time.monotonic() < deadline, "late own closure")
                need(record["native_exit"] == (97 if name == "negative_flags" else 0), "native exit differs")
                peak = record["final_memory"]["peak"]
                need(peak > 0, "unknown final peak")
                if name == "bounded_ws":
                    need(peak <= WS_MAX, "hard WS observed lifetime peak exceeds 32MiB")
                if name == "baseline":
                    need(WS_MAX < peak <= 128 * 1024**2, "baseline did not establish bounded contrast")
            except BaseException as exc:  # noqa: BLE001
                record["errors"].append(repr(exc))
            finally:
                if record.get("held_wait"):
                    native.close()
                    record["handle_closed_after_final_query"] = True
    record["elapsed_seconds"] = time.monotonic() - started
    record["status"] = "OBSERVED_CASE_PASS" if not record["errors"] else "FAILED_OR_UNKNOWN"
    exclusive_json(job / "CASE_RESULT.json", record)
    return record


def main():
    destination = ROOT / "tmp/own_ws_mechanism_0001"
    destination.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    files = list(Path(__file__).resolve().parent.glob("*.py"))
    files.append(ROOT / "tests/unit/research/test_commoninit_capacity_profile.py")
    raw = {str(p.relative_to(ROOT)): p.read_bytes() for p in files}
    need(sum(map(len, raw.values())) <= 8 * 1024**2, "input budget")
    plan: dict[str, Any] = {"status": "OWN_SMALL_MECHANISM_AUTHORIZED_NOT_REAL_PROFILE", "max_children": 3,
        "ws_max_bytes": WS_MAX, "minimum_bytes": MINIMUM, "distinct_touched_bytes_per_child": TOUCH,
        "cases": ["baseline", "bounded_ws", "negative_flags"], "flags": 6, "negative_flags": 14,
        "child_seconds": 20, "whole_seconds": 65, "own_combined_RSS_bytes": 256 * 1024**2,
        "remaining_dynamic_budget_basis": "RED0.297s consumed; all fake/mechanism chains share180s",
        "output_bytes": 16 * 1024**2, "source_input_bytes": sum(map(len, raw.values())),
        "source_pins": {n: hashlib.sha256(b).hexdigest() for n, b in raw.items()},
        "no_adaptive_retry": True, "no_real_capacity_authority": True}
    exclusive_json(destination / "FROZEN_PLAN.json", plan)
    own = Held(-1)
    cases = []
    try:
        for name in plan["cases"]:
            result = case(destination, name, own, started + 65)
            cases.append(result)
            if result["status"] != "OBSERVED_CASE_PASS":
                break
    finally:
        own.close()
    record = {"status": "MECHANISM_SMALL_CHILD_OBSERVED" if len(cases) == 3 and
        all(r["status"] == "OBSERVED_CASE_PASS" for r in cases) else "FAILED_OR_UNKNOWN",
        "cases": cases, "elapsed_seconds": time.monotonic() - started,
        "scope": "Own basePython pages only; paging may enforce WS while commit stays larger. "
              "Not natural source RSS reduction, full training bound or Torch/CUDA/locked-memory proof.",
        "capacity_RUN_authorized": False, "no_new_training_math": True}
    exclusive_json(destination / "RESULT.json", record)
    print(json.dumps(record))
    return 0 if record["status"] == "MECHANISM_SMALL_CHILD_OBSERVED" else 1


if __name__ == "__main__":
    raise SystemExit(main())
