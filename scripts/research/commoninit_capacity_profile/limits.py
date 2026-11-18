"""Draft R/T/K constraints. Import/layout tests make no real Win32 calls."""
import ctypes as c
import os
from typing import Any

from .native import PM
from .policy import CANDIDATE, need

JOB_FLAGS = 0x2000 | 0x100 | 0x8  # kill-on-close, process commit, active-process1
WS_FLAGS = 0x2 | 0x4  # soft minimum, hard maximum
WS_MIN = 1024**2


class Basic(c.Structure):
    _fields_ = [("user_time", c.c_int64), ("job_time", c.c_int64), ("flags", c.c_uint32),
        ("minimum", c.c_size_t), ("maximum", c.c_size_t), ("active_limit", c.c_uint32),
        ("affinity", c.c_size_t), ("priority", c.c_uint32), ("scheduling", c.c_uint32)]


class IO(c.Structure):
    _fields_ = [(name, c.c_uint64) for name in ("read_ops", "write_ops", "other_ops",
                                               "read_bytes", "write_bytes", "other_bytes")]


class Extended(c.Structure):
    _fields_ = [("basic", Basic), ("io", IO), ("process_limit", c.c_size_t),
        ("job_limit", c.c_size_t), ("process_peak", c.c_size_t), ("job_peak", c.c_size_t)]


class Accounting(c.Structure):
    _fields_ = [(name, c.c_int64) for name in ("user", "kernel", "period_user", "period_kernel")] + [
        (name, c.c_uint32) for name in ("faults", "total", "active", "terminated")]


class PMEX(PM):
    _fields_ = [("private", c.c_size_t)]


def validate_layout():
    need(c.sizeof(c.c_void_p) == 8 and c.sizeof(Basic) == 64
         and c.sizeof(Extended) == 144 and c.sizeof(Accounting) == 48
         and getattr(Extended, "process_limit").offset == 112 and getattr(Basic, "active_limit").offset == 40
         and getattr(PMEX, "private").offset == 72 and c.sizeof(PMEX) == 80, "unsupported Windows x64 ABI")


class WindowsJob:
    """Operations use only a freshly-created unnamed job and the supplied owned handle."""
    def __init__(self, held):
        validate_layout()
        identity = held.identity()
        need(identity["pid"] != os.getpid() and identity["parent_pid"] == os.getpid(),
             "real OS constraints require a direct held child of this supervisor")
        self.held, self.k, self.job = held, held.k, None
        signatures = {
            "CreateJobObjectW": [c.c_void_p, c.c_wchar_p],
            "IsProcessInJob": [c.c_void_p, c.c_void_p, c.c_void_p],
            "SetInformationJobObject": [c.c_void_p, c.c_int, c.c_void_p, c.c_uint32],
            "QueryInformationJobObject": [c.c_void_p, c.c_int, c.c_void_p, c.c_uint32, c.c_void_p],
            "AssignProcessToJobObject": [c.c_void_p, c.c_void_p],
            "SetProcessWorkingSetSizeEx": [c.c_void_p, c.c_size_t, c.c_size_t, c.c_uint32],
            "GetProcessWorkingSetSizeEx": [c.c_void_p, c.c_void_p, c.c_void_p, c.c_void_p]}
        for name, types in signatures.items():
            getattr(self.k, name).argtypes = types
        self.k.CreateJobObjectW.restype = c.c_void_p

    def in_job(self, job):
        result = c.c_int()
        self.held.require(self.k.IsProcessInJob(self.held.handle, job, c.byref(result)), "own membership")
        return bool(result.value)

    def create(self):
        self.job = self.k.CreateJobObjectW(None, None)
        self.held.require(bool(self.job), "create private unnamed job")

    def set_job(self):
        need(bool(self.job), "no private job; never use current external job")
        data: Any = Extended()
        data.basic.flags, data.basic.active_limit = JOB_FLAGS, 1
        data.process_limit = CANDIDATE.private_commit_limit_bytes
        self.held.require(self.k.SetInformationJobObject(self.job, 9, c.byref(data), c.sizeof(data)), "set private job")

    def query_job(self):
        need(bool(self.job), "no private job; never query current external job")
        data: Any = Extended()
        self.held.require(self.k.QueryInformationJobObject(self.job, 9, c.byref(data), c.sizeof(data), None), "job getter")
        return {"flags": int(data.basic.flags), "active_limit": int(data.basic.active_limit),
            "process_limit": int(data.process_limit), "process_peak": int(data.process_peak),
            "job_commit_peak": int(data.job_peak)}

    def assign(self):
        need(bool(self.job), "no private job")
        self.held.require(self.k.AssignProcessToJobObject(self.job, self.held.handle), "assign only owned actual")

    def accounting(self):
        need(bool(self.job), "no private job; never query current external job")
        data: Any = Accounting()
        self.held.require(self.k.QueryInformationJobObject(self.job, 1, c.byref(data), c.sizeof(data), None), "job counts")
        return {"total": int(data.total), "active": int(data.active), "terminated": int(data.terminated)}

    def set_ws(self):
        self.held.require(self.k.SetProcessWorkingSetSizeEx(self.held.handle,
            WS_MIN, CANDIDATE.ws_target_bytes, WS_FLAGS), "own WS target")

    def query_ws(self):
        minimum, maximum, flags = c.c_size_t(), c.c_size_t(), c.c_uint32()
        self.held.require(self.k.GetProcessWorkingSetSizeEx(self.held.handle,
            c.byref(minimum), c.byref(maximum), c.byref(flags)), "own WS getter")
        return {"minimum": int(minimum.value), "maximum": int(maximum.value), "flags": int(flags.value)}

    def private_memory(self):
        data: Any = PMEX()
        data.cb = c.sizeof(data)
        api = c.WinDLL("psapi", use_last_error=True).GetProcessMemoryInfo
        api.argtypes = [c.c_void_p, c.c_void_p, c.c_uint32]
        self.held.require(api(self.held.handle, c.byref(data), data.cb), "own private commit query")
        return {"private_bytes": int(data.private), "private_peak_bytes": int(data.pagefile_peak)}

    def close(self):
        if self.job is not None:
            need(self.held.exit_code() is not None, "private job close requires held actual exit")
            self.held.require(self.k.CloseHandle(self.job), "close private job after held exit/final queries")
            self.job = None


class Layered:
    """Pure orchestration; adapter is real only under a separately authorized GO."""
    def __init__(self, adapter, *, owner_pid):
        self.api, self.owner_pid = adapter, owner_pid
        self.created, self.ready = False, False
        self.record: dict[str, Any] = {"ready": False, "samples": 0, "private_peak_bytes": None,
            "job_process_commit_peak_bytes": None, "job_commit_peak_bytes": None,
            "configuration": {}, "final": None}

    def configure(self, native, expected):
        need(not self.created and not self.ready, "private constraint instance is single-use")
        need(expected["pid"] != self.owner_pid and expected["parent_pid"] == self.owner_pid,
             "only direct owned child may receive constraints")
        need(not self.api.in_job(None), "owned child already belongs to an external job; no nesting/fallback")
        before = self.api.private_memory()
        self.record["pre_assignment_private"] = before
        self._private(before)
        self.api.create()
        self.created = True
        self.api.set_job()
        self.record["configuration"]["job_before_assign"] = self.api.query_job()
        self._job(self.record["configuration"]["job_before_assign"])
        self.api.assign()
        need(self.api.in_job(self.api.job), "new private job membership unproven")
        self.record["configuration"]["counts_before_release"] = self.api.accounting()
        self._counts(self.record["configuration"]["counts_before_release"], active=1)
        self.api.set_ws()
        ws = self.api.query_ws()
        self.record["configuration"]["ws"] = ws
        need(all(type(ws[k]) is int for k in ("minimum", "maximum", "flags"))
             and ws == {"minimum": WS_MIN, "maximum": CANDIDATE.ws_target_bytes,
                    "flags": WS_FLAGS}, "WS flags/bounds readback differs")
        need(native.exit_code() is None, "child exited during configuration")
        self.ready = self.record["ready"] = True

    def _private(self, usage):
        current, peak = usage["private_bytes"], usage["private_peak_bytes"]
        need(type(current) is int and type(peak) is int and 0 <= current <= peak and peak > 0,
             "UNKNOWN private commit")
        need(self.record["private_peak_bytes"] is None or peak >= self.record["private_peak_bytes"],
             "private historical peak regressed")
        self.record["private_peak_bytes"] = max(peak, self.record["private_peak_bytes"] or 0)
        self.record["private_overshoot_bytes"] = max(0, peak - CANDIDATE.private_commit_limit_bytes)
        need(peak <= CANDIDATE.private_commit_limit_bytes, "private commit peak exceeds K")

    def _job(self, value):
        need(all(type(value[k]) is int for k in ("flags", "active_limit", "process_limit"))
             and value["flags"] == JOB_FLAGS and value["active_limit"] == 1
             and value["process_limit"] == CANDIDATE.private_commit_limit_bytes,
             "private job K/flags/active limit readback differs")
        for source, target in (("process_peak", "job_process_commit_peak_bytes"),
                               ("job_commit_peak", "job_commit_peak_bytes")):
            peak = value[source]
            need(type(peak) is int and peak >= 0, "UNKNOWN/invalid " + source)
            previous = self.record[target]
            need(previous is None or peak >= previous, source + " historical peak regressed")
            self.record[target] = peak
            need(peak <= CANDIDATE.private_commit_limit_bytes, source + " exceeds K")

    @staticmethod
    def _counts(value, *, active):
        need(all(type(value[k]) is int for k in ("total", "active", "terminated"))
             and value == {"total": 1, "active": active, "terminated": 0},
             "private job count/limit violation prevents success")

    def observe(self, *, final=False):
        if not self.created:
            return
        usage, job = self.api.private_memory(), self.api.query_job()
        self.record["last_private"] = usage
        self.record["last_job"] = job
        self.record["samples"] += 1
        if final:
            self.record["final"] = {"private": usage, "job": job, "counts": self.api.accounting()}
        self._private(usage)
        self._job(job)
        if final:
            self._counts(self.record["final"]["counts"], active=0)
        else:
            need(self.api.query_ws() == self.record["configuration"]["ws"], "WS constraint changed")

    def close_after_wait(self, waited):
        need(waited, "private job retained until held actual exit is known")
        if self.created:
            self.api.close()
            self.record["closed_after_held_final_queries"] = True
