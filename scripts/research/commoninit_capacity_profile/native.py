"""Windows own-handle primitives only. Import performs no OS queries."""
import ctypes as c
import os
from typing import Any


class PM(c.Structure):
    _fields_ = [("cb", c.c_ulong), ("faults", c.c_ulong)] + [
        (x, c.c_size_t) for x in ("peak", "working", "paged_peak", "paged",
        "nonpaged_peak", "nonpaged", "pagefile", "pagefile_peak")]


class PBI(c.Structure):
    _fields_ = [("reserved1", c.c_void_p), ("peb", c.c_void_p),
        ("reserved2", c.c_void_p * 2), ("pid", c.c_size_t), ("parent", c.c_size_t)]


class Held:
    """Duplicate only a caller-owned Popen handle (or current-process pseudo handle)."""
    def __init__(self, handle):
        if os.name != "nt":
            raise RuntimeError("Windows held-process implementation required")
        self.k = k = c.WinDLL("kernel32", use_last_error=True)
        for name, args in {
            "DuplicateHandle": [c.c_void_p, c.c_void_p, c.c_void_p, c.c_void_p,
                                c.c_ulong, c.c_int, c.c_ulong],
            "GetProcessTimes": [c.c_void_p] + [c.c_void_p] * 4,
            "QueryFullProcessImageNameW": [c.c_void_p, c.c_ulong, c.c_void_p, c.c_void_p],
            "WaitForSingleObject": [c.c_void_p, c.c_ulong],
            "GetExitCodeProcess": [c.c_void_p, c.c_void_p],
            "TerminateProcess": [c.c_void_p, c.c_uint], "CloseHandle": [c.c_void_p],
        }.items():
            getattr(k, name).argtypes = args
        k.GetCurrentProcess.restype = c.c_void_p
        current = k.GetCurrentProcess()
        duplicate = c.c_void_p()
        self.require(k.DuplicateHandle(current, c.c_void_p(int(handle)), current,
            c.byref(duplicate), 0, False, 2), "duplicate own handle")
        self.handle, self.closed = duplicate, False

    @staticmethod
    def require(ok, operation):
        if not ok:
            raise OSError(c.get_last_error(), operation)

    def identity(self):
        times = [c.c_ulonglong() for _ in range(4)]
        self.require(self.k.GetProcessTimes(self.handle, *[c.byref(x) for x in times]), "times")
        api = c.WinDLL("ntdll").NtQueryInformationProcess
        api.argtypes = [c.c_void_p, c.c_ulong, c.c_void_p, c.c_ulong, c.c_void_p]
        p: Any = PBI()
        self.require(api(self.handle, 0, c.byref(p), c.sizeof(p), None) == 0, "parent")
        size, text = c.c_ulong(32768), c.create_unicode_buffer(32768)
        self.require(self.k.QueryFullProcessImageNameW(self.handle, 0, text, c.byref(size)), "image")
        return {"pid": int(p.pid), "parent_pid": int(p.parent),
                "creation_filetime": int(times[0].value), "image": text.value}

    def memory(self):
        p: Any = PM()
        p.cb = c.sizeof(p)
        api = c.WinDLL("psapi", use_last_error=True).GetProcessMemoryInfo
        api.argtypes = [c.c_void_p, c.c_void_p, c.c_ulong]
        self.require(api(self.handle, c.byref(p), p.cb), "historical peak RSS")
        return {"peak": int(p.peak), "working": int(p.working), "page_fault_count": int(p.faults),
                "commit_bytes": int(p.pagefile), "commit_peak_bytes": int(p.pagefile_peak)}

    def exit_code(self):
        result = self.k.WaitForSingleObject(self.handle, 0)
        if result == 258:
            return None
        self.require(result == 0, "held wait")
        code = c.c_ulong()
        self.require(self.k.GetExitCodeProcess(self.handle, c.byref(code)), "native exit")
        return int(code.value)

    def stop_wait(self, seconds):
        if self.exit_code() is None:
            self.require(self.k.TerminateProcess(self.handle, 97), "terminate owned handle")
        self.require(self.k.WaitForSingleObject(self.handle, int(seconds * 1000)) == 0, "stop wait")
        return self.exit_code()

    def close(self):
        if not self.closed:
            self.require(self.k.CloseHandle(self.handle), "close held handle")
            self.closed = True
