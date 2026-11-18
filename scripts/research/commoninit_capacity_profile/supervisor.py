"""Private, detection-only held-handle monitor; never an allocation hard limit."""
import math
from typing import Any

from .policy import need


def monitor(native, expected, *, cap, deadline, acknowledge, clock, pause, limits=None):
    """Caller must supply an already-owned handle, never an arbitrary PID lookup."""
    result: dict[str, Any] = {"status": "FAILED", "success_seal_allowed": False, "measurement_gate_passed": False, "errors": [],
        "held_wait": False, "native_exit": None, "final_peak_bytes": None, "peak_bytes": None,
        "overshoot_bytes": None, "samples": 0, "acknowledged": False, "released": False,
        "first_observed_monotonic": None, "last_observed_monotonic": None,
        "max_observed_gap_seconds": 0.0, "absolute_deadline": deadline}

    def fail(exc):
        result["errors"].append(type(exc).__name__ + ": " + str(exc))

    def in_time():
        now = clock()
        need(type(now) in (int, float) and math.isfinite(now), "unknown clock")
        previous = result["last_observed_monotonic"]
        if previous is not None:
            need(now >= previous, "monotonic clock regressed")
            result["max_observed_gap_seconds"] = max(result["max_observed_gap_seconds"], now - previous)
        else:
            result["first_observed_monotonic"] = now
        result["last_observed_monotonic"] = now
        need(now < deadline, "absolute deadline")

    def sample(final=False):
        usage = native.memory()
        peak, working = usage["peak"], usage["working"]
        need(type(peak) is int and type(working) is int and peak >= working >= 0
             and peak > 0, "UNKNOWN/invalid RSS")
        prior = result["peak_bytes"]
        result["peak_bytes"] = max(prior or 0, peak)
        result["samples"] += 1
        if final:
            result["final_peak_bytes"] = peak
        need(prior is None or peak >= prior, "historical peak regressed")
        need(peak <= cap, "historical peak exceeds candidate cap")

    try:
        need(type(cap) is int and cap > 0 and type(deadline) in (int, float)
             and math.isfinite(deadline), "invalid monitor bounds")
        observed = native.identity()
        need(all(observed.get(k) == expected[k] and type(observed.get(k)) is type(expected[k])
                 for k in ("pid", "parent_pid", "creation_filetime", "image")),
             "held PID/creation/image/direct-parent identity mismatch")
        need(type(expected["nonce"]) is str and len(expected["nonce"]) == 64
             and all(char in "0123456789abcdef" for char in expected["nonce"])
             and bool(expected["job_id"]), "identity nonce/job missing")
        in_time()
        sample()
        if limits is not None:
            limits.configure(native, expected)
            limits.observe()
            sample()
        in_time()
        acknowledge(dict(expected))
        result["acknowledged"] = True
        while True:
            in_time()
            code = native.exit_code()
            if code is not None:
                need(type(code) is int, "UNKNOWN native exit")
                result.update(native_exit=code, held_wait=True)
                break
            sample()
            if limits is not None:
                limits.observe()
            in_time()
            pause(.02)
    except BaseException as exc:  # noqa: BLE001
        fail(exc)
    finally:
        if not result["held_wait"]:
            try:
                code = native.stop_wait(2)
                need(type(code) is int, "UNKNOWN closure exit")
                result.update(native_exit=code, held_wait=True)
            except BaseException as exc:  # noqa: BLE001
                fail(exc)
        if result["held_wait"]:
            try:
                sample(final=True)
                in_time()
            except BaseException as exc:  # noqa: BLE001
                fail(exc)
            if limits is not None:
                try:
                    limits.observe(final=True)
                    in_time()
                except BaseException as exc:  # noqa: BLE001
                    fail(exc)
                try:
                    limits.close_after_wait(True)
                except BaseException as exc:  # noqa: BLE001
                    fail(exc)
                result["layered_constraints"] = limits.record
            try:
                native.close()
                result["released"] = True
            except BaseException as exc:  # noqa: BLE001
                fail(exc)
        try:
            in_time()
        except BaseException as exc:  # noqa: BLE001
            fail(exc)
        peak = result["peak_bytes"]
        if peak is not None and type(cap) is int:
            result["overshoot_bytes"] = max(0, peak - cap)
        if (not result["errors"] and result["native_exit"] == 0
                and result["held_wait"] and result["released"] and result["acknowledged"]
                and (limits is None or (limits.ready and limits.record["final"] is not None))
                and result["final_peak_bytes"] is not None):
            result.update(status="PROCESS_MEASUREMENT_CLOSED", measurement_gate_passed=True)
    return result
