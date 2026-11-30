"""Bounded CPU readiness observations under a caller-owned absolute deadline."""
from __future__ import annotations

import ctypes
import json
import math
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from typing import Literal, cast

ORIGINAL_CPU_MIN_BYTES = 4_026_531_840
READY_THRESHOLD_BYTES = ORIGINAL_CPU_MIN_BYTES + 128 * 1024**2


def _integer(value: object, name: str, minimum: int, maximum: int) -> int:
    if type(value) is not int:
        raise TypeError(f"{name} must be an int, excluding bool")
    result = cast(int, value)
    if not minimum <= result <= maximum:
        raise ValueError(f"{name} must be in [{minimum}, {maximum}]")
    return result


def _number(value: object, name: str) -> float:
    if type(value) not in (int, float):
        raise TypeError(f"{name} must be a finite number, excluding bool")
    result = float(cast(int | float, value))
    if not math.isfinite(result) or result < 0:
        raise ValueError(f"{name} must be finite and non-negative")
    return result


@dataclass(frozen=True, slots=True)
class ReadinessPolicy:
    threshold_bytes: int = READY_THRESHOLD_BYTES
    consecutive_samples: int = 5
    interval_seconds: float = 5.0
    max_wait_seconds: float = 600.0
    max_samples: int = 120

    def __post_init__(self) -> None:
        _integer(self.threshold_bytes, "threshold_bytes", READY_THRESHOLD_BYTES, READY_THRESHOLD_BYTES)
        _integer(self.consecutive_samples, "consecutive_samples", 5, 5)
        _integer(self.max_samples, "max_samples", 1, 120)
        if _number(self.interval_seconds, "interval_seconds") != 5:
            raise ValueError("interval_seconds must equal 5")
        if not 0 < _number(self.max_wait_seconds, "max_wait_seconds") <= 600:
            raise ValueError("max_wait_seconds must be positive and at most 600")


@dataclass(frozen=True, slots=True)
class ReadinessSample:
    index: int
    cpu_available: int | None
    timestamp: str
    elapsed_seconds: float
    consecutive_ready: int
    threshold_bytes: int
    readiness_check: bool | None
    error: str | None


@dataclass(frozen=True, slots=True)
class ReadinessReceipt:
    samples: tuple[ReadinessSample, ...]
    started_monotonic: float
    ready_monotonic: float
    wait_deadline: float
    absolute_deadline: float
    status: Literal["READY"] = "READY"


class ReadinessError(RuntimeError):
    def __init__(self, message: str, samples: Sequence[ReadinessSample] = ()) -> None:
        super().__init__(message)
        self.samples = tuple(samples)


class ReadinessTimeout(ReadinessError):
    """No readiness receipt was accepted within the caller's bounds."""


def emit_stdout(sample: ReadinessSample) -> None:
    print(json.dumps({"cpu_readiness_sample": asdict(sample)}, sort_keys=True,
                     allow_nan=False), flush=True)


def _timestamp() -> str:
    return datetime.now(UTC).isoformat()


def windows_cpu_available_bytes() -> int:
    """Query GlobalMemoryStatusEx only when this function is explicitly called."""
    class MemoryStatus(ctypes.Structure):
        _fields_ = [("length", ctypes.c_uint32), ("load", ctypes.c_uint32)] + [
            (name, ctypes.c_uint64) for name in ("total_phys", "avail_phys",
                "total_page", "avail_page", "total_virtual", "avail_virtual", "avail_extended")]

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.GlobalMemoryStatusEx.argtypes = [ctypes.POINTER(MemoryStatus)]
    kernel.GlobalMemoryStatusEx.restype = ctypes.c_int
    memory = MemoryStatus()
    memory.length = ctypes.sizeof(memory)
    if not kernel.GlobalMemoryStatusEx(ctypes.byref(memory)):
        raise ctypes.WinError(ctypes.get_last_error())
    return int(memory.avail_phys)


def wait_for_cpu_readiness(
    *, absolute_deadline: float, policy: ReadinessPolicy = ReadinessPolicy(),
    cpu_provider: Callable[[], object] = windows_cpu_available_bytes,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
    emit: Callable[[ReadinessSample], None] = emit_stdout,
    timestamp: Callable[[], str] = _timestamp,
) -> ReadinessReceipt:
    """Return one readiness observation receipt, or fail without admission/launch."""
    if type(policy) is not ReadinessPolicy:
        raise TypeError("policy must be a ReadinessPolicy")
    policy.__post_init__()
    absolute_deadline = _number(absolute_deadline, "absolute_deadline")
    rows: list[ReadinessSample] = []
    previous_time: float | None = None

    def now() -> float:
        nonlocal previous_time
        observed = _number(clock(), "monotonic clock")
        if previous_time is not None and observed < previous_time:
            raise ReadinessError("monotonic clock moved backwards", rows)
        previous_time = observed
        return observed

    started = now()
    deadline = min(absolute_deadline, started + policy.max_wait_seconds)

    def check_time(stage: str) -> float:
        observed = now()
        if observed >= deadline:
            raise ReadinessTimeout(f"readiness deadline exceeded at {stage}", rows)
        return observed

    consecutive = 0
    for index in range(policy.max_samples):
        check_time("before_poll")
        error, provider_error, available = None, None, None
        try:
            available = _integer(cpu_provider(), "cpu_available", 0, 2**64 - 1)
        except Exception as exc:  # noqa: BLE001 - provider errors retain unknown values and stop.
            provider_error = exc
            error = f"{type(exc).__name__}: {exc}"
        observed = now()
        if observed >= deadline:
            error = f"{error + '; ' if error else ''}deadline exceeded after CPU query"
        passed = available >= policy.threshold_bytes if error is None and available is not None else None
        consecutive = consecutive + 1 if passed is True else 0
        stamp = timestamp()
        if type(stamp) is not str or not stamp:
            raise ReadinessError("timestamp must be a nonempty string", rows)
        row = ReadinessSample(index, available, stamp, observed - started,
            consecutive, policy.threshold_bytes, passed, error)
        rows.append(row)
        try:
            emit(row)
        except Exception as exc:  # noqa: BLE001 - no fallback or readiness credit after output failure.
            raise ReadinessError(f"readiness telemetry failed: {exc}", rows) from exc
        finished = check_time("after_emit")
        if error is not None:
            raise ReadinessError(error, rows) from provider_error
        if consecutive >= policy.consecutive_samples:
            receipt = ReadinessReceipt(tuple(rows), started, finished, deadline, absolute_deadline)
            check_time("before_return")
            return receipt
        if index + 1 < policy.max_samples:
            before_sleep = check_time("before_sleep")
            sleep(min(policy.interval_seconds, deadline - before_sleep))
            woke = check_time("after_sleep")
            if woke < before_sleep + policy.interval_seconds:
                raise ReadinessError("sleep returned before the next sampling interval", rows)
    raise ReadinessTimeout("readiness sample cap exhausted", rows)
