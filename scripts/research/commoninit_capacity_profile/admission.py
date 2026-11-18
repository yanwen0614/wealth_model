"""One candidate fresh3x5 admission; providers are lazy and injectable."""
import ctypes as c
import shutil
import time
from typing import Any

from . import readiness as reviewed
from .wire import check, integer, need

THRESHOLDS = {"cpu_available": 4026531840, "gpu_free": 1073741824, "disk_free": 8589934592}


class NV(c.Structure):
    _fields_ = [(key, c.c_uint64) for key in ("total", "free", "used")]


class Probe:
    def __init__(self, disk_path):
        self.disk_path, self.api = disk_path, None
        self.initialized = False
        self.values: dict[str, Any] = {key: None for key in THRESHOLDS}
        self.handle = c.c_void_p()

    def __call__(self):
        self.values = {key: None for key in THRESHOLDS}
        if self.api is None:
            self.api = c.WinDLL("nvml.dll")
            self.api.nvmlDeviceGetHandleByIndex_v2.argtypes = [c.c_uint, c.c_void_p]
            self.api.nvmlDeviceGetMemoryInfo.argtypes = [c.c_void_p, c.c_void_p]
            need(self.api.nvmlInit_v2() == 0, "NVML initialization failed")
            self.initialized = True
            self.handle = c.c_void_p()
            need(self.api.nvmlDeviceGetHandleByIndex_v2(0, c.byref(self.handle)) == 0, "GPU0 unavailable")
        memory: Any = NV()
        need(self.api.nvmlDeviceGetMemoryInfo(self.handle, c.byref(memory)) == 0, "GPU memory query failed")
        self.values["gpu_free"] = int(memory.free)
        self.values["cpu_available"] = reviewed.windows_cpu_available_bytes()
        self.values["disk_free"] = shutil.disk_usage(self.disk_path).free
        return dict(self.values)

    def close(self):
        if self.api is not None and self.initialized:
            need(self.api.nvmlShutdown() == 0, "NVML shutdown failed")


def fresh(*, provider, deadline, emit, clock=time.monotonic, sleep=time.sleep):
    rows = []
    try:
        for index in range(3):
            check(deadline, clock=clock)
            values: dict[str, Any] = {key: None for key in THRESHOLDS}
            error = None
            try:
                observed = provider()
                for key in THRESHOLDS:
                    values[key] = integer(observed[key], key, 2**64 - 1)
            except Exception as exc:  # noqa: BLE001
                for key, value in getattr(provider, "values", {}).items():
                    if key in values and type(value) is int and 0 <= value <= 2**64 - 1:
                        values[key] = value
                error = type(exc).__name__ + ": " + str(exc)
            checks = {key: value >= THRESHOLDS[key] if value is not None else None for key, value in values.items()}
            row = {"index": index, "values": values, "thresholds": THRESHOLDS, "checks": checks,
                "observed_monotonic": clock(), "error": error,
                "passed": error is None and all(value is True for value in checks.values())}
            rows.append(row)
            emit(row)
            check(deadline, clock=clock)
            need(row["passed"], "fresh candidate admission failed")
            if index < 2:
                before = check(deadline, clock=clock)
                sleep(min(5, deadline - before))
                need(check(deadline, clock=clock) >= before + 5, "admission early sleep")
    finally:
        if hasattr(provider, "close"):
            provider.close()
    check(deadline, clock=clock)
    return rows
