"""CPU readiness behavior with injected time and providers; no resource sampling."""
from __future__ import annotations

import importlib.util
import json
import os
import sys
import unittest
from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import Mock, patch

from scripts.research import resource_readiness as rr


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0
        self.sleeps: list[float] = []

    def clock(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


class ReadinessTests(unittest.TestCase):
    def setUp(self) -> None:
        self.clock = FakeClock()
        self.rows: list[rr.ReadinessSample] = []
        self.calls = 0

    def run_values(self, values: Sequence[object], *, policy: rr.ReadinessPolicy | None = None,
                   deadline: float = 14400.0, provider_cost: float = 0,
                   emit_cost: float = 0) -> rr.ReadinessReceipt:
        values_iterator = iter(values)

        def provide() -> object:
            self.calls += 1
            self.clock.now += provider_cost
            return next(values_iterator)

        def emit(row: rr.ReadinessSample) -> None:
            self.rows.append(row)
            self.clock.now += emit_cost

        return rr.wait_for_cpu_readiness(absolute_deadline=deadline,
            policy=policy if policy is not None else rr.ReadinessPolicy(),
            cpu_provider=provide, clock=self.clock.clock, sleep=self.clock.sleep,
            emit=emit, timestamp=lambda: f"fake-{self.clock.now}")

    def test_five_exact_threshold_samples_span_twenty_seconds(self) -> None:
        result = self.run_values([rr.READY_THRESHOLD_BYTES] * 5)
        self.assertEqual(result.status, "READY")
        self.assertEqual(len(result.samples), 5)
        self.assertEqual(self.clock.now, 20)
        self.assertEqual(self.clock.sleeps, [5] * 4)
        self.assertEqual(self.rows[-1].consecutive_ready, 5)

    def test_one_low_sample_resets_consecutive_count(self) -> None:
        self.run_values([rr.READY_THRESHOLD_BYTES] * 4 + [0] + [rr.READY_THRESHOLD_BYTES] * 5)
        self.assertEqual(self.calls, 10)
        self.assertEqual(self.rows[4].cpu_available, 0)
        self.assertIsNone(self.rows[4].error)
        self.assertEqual(self.rows[4].consecutive_ready, 0)

    def test_provider_dragging_last_sample_to_absolute_deadline_is_rejected(self) -> None:
        with self.assertRaises(rr.ReadinessTimeout):
            self.run_values([rr.READY_THRESHOLD_BYTES] * 5, provider_cost=1, deadline=25)
        self.assertEqual(self.calls, 5)

    def test_emit_dragging_last_sample_to_absolute_deadline_is_rejected(self) -> None:
        with self.assertRaises(rr.ReadinessTimeout):
            self.run_values([rr.READY_THRESHOLD_BYTES] * 5, emit_cost=1, deadline=25)
        self.assertEqual(self.calls, 5)

    def test_invalid_cpu_values_are_unknown_and_stop_without_sleep(self) -> None:
        for value in (None, True, False, -1, float("nan"), float("inf"), 1.5, "5100273664", 2**64):
            with self.subTest(value=value):
                self.setUp()
                with self.assertRaises(rr.ReadinessError):
                    self.run_values([value])
                self.assertEqual(self.calls, 1)
                self.assertIsNone(self.rows[0].cpu_available)
                self.assertIsNone(self.rows[0].readiness_check)
                self.assertTrue(self.rows[0].error)
                self.assertEqual(self.clock.sleeps, [])

    def test_strict_policy_types_and_caps(self) -> None:
        invalid = [
            {"threshold_bytes": value} for value in (True, None, -1, float("nan"), rr.ORIGINAL_CPU_MIN_BYTES)
        ] + [{"consecutive_samples": value} for value in (True, None, 0, 4, 6)] + [
            {"max_samples": value} for value in (True, None, -1, 0, 121, 120.0)
        ] + [{"max_wait_seconds": value} for value in (True, None, -1, 0, 601, float("nan"))] + [
            {"interval_seconds": value} for value in (True, None, -1, 0, 4, 6, float("inf"))
        ]
        for values in invalid:
            with self.subTest(values=values):
                with self.assertRaises((TypeError, ValueError)):
                    cast(Any, rr.ReadinessPolicy)(**values)
        self.assertEqual(self.calls, 0)

    def test_policy_object_must_have_exact_policy_type(self) -> None:
        for value in (None, True, {}, "policy"):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    rr.wait_for_cpu_readiness(absolute_deadline=100, policy=cast(Any, value),
                        cpu_provider=lambda: self.fail("CPU provider must not run"))

    def test_invalid_absolute_deadline_never_queries_cpu(self) -> None:
        for deadline in (True, None, -1, float("nan"), float("inf")):
            with self.subTest(deadline=deadline):
                with self.assertRaises((TypeError, ValueError)):
                    self.run_values([rr.READY_THRESHOLD_BYTES], deadline=cast(Any, deadline))
        self.assertEqual(self.calls, 0)

    def test_four_samples_do_not_establish_readiness(self) -> None:
        with self.assertRaises(rr.ReadinessTimeout) as caught:
            self.run_values([rr.READY_THRESHOLD_BYTES] * 5, policy=rr.ReadinessPolicy(max_samples=4))
        self.assertEqual(len(caught.exception.samples), 4)
        self.assertEqual(self.calls, 4)
        self.assertEqual(self.clock.now, 15)

    def test_default_sample_cap_includes_time_zero_and_stops_at595(self) -> None:
        with self.assertRaises(rr.ReadinessTimeout) as caught:
            self.run_values([0] * 121)
        self.assertEqual(self.calls, 120)
        self.assertEqual(len(caught.exception.samples), 120)
        self.assertEqual(self.clock.now, 595)

    def test_slow_provider_cannot_extend_six_hundred_second_wait_cap(self) -> None:
        with self.assertRaises(rr.ReadinessTimeout):
            self.run_values([0] * 120, provider_cost=6)
        self.assertEqual(self.clock.now, 600)
        self.assertEqual(self.calls, 55)

    def test_absolute_deadline_is_not_reset_to_wait_budget(self) -> None:
        self.clock.now = 100
        with self.assertRaises(rr.ReadinessTimeout):
            self.run_values([0] * 5, deadline=112)
        self.assertEqual(self.calls, 3)
        self.assertEqual(self.clock.now, 112)
        self.assertEqual(self.clock.sleeps, [5, 5, 2])

    def test_wait_deadline_also_checks_provider_and_emit_completion(self) -> None:
        for costs in ({"provider_cost": 1}, {"emit_cost": 1}):
            with self.subTest(costs=costs):
                self.setUp()
                with self.assertRaises(rr.ReadinessTimeout):
                    self.run_values([rr.READY_THRESHOLD_BYTES] * 5,
                        policy=rr.ReadinessPolicy(max_wait_seconds=25), **costs)
                self.assertEqual(self.calls, 5)

    def test_deadline_at_fifth_poll_does_not_take_extra_sample(self) -> None:
        with self.assertRaises(rr.ReadinessTimeout):
            self.run_values([rr.READY_THRESHOLD_BYTES] * 5, deadline=20)
        self.assertEqual(self.calls, 4)

    def test_receipt_construction_cannot_bypass_final_deadline_check(self) -> None:
        constructor = rr.ReadinessReceipt

        def delayed_receipt(*values: Any) -> rr.ReadinessReceipt:
            receipt = constructor(*values)
            self.clock.now = 21
            return receipt

        with patch.object(rr, "ReadinessReceipt", side_effect=delayed_receipt):
            with self.assertRaises(rr.ReadinessTimeout):
                self.run_values([rr.READY_THRESHOLD_BYTES] * 5, deadline=21)

    def test_provider_api_failure_emits_unknown_and_exits(self) -> None:
        def unavailable() -> object:
            raise OSError("CPU API failed")

        with self.assertRaisesRegex(rr.ReadinessError, "CPU API failed") as caught:
            rr.wait_for_cpu_readiness(absolute_deadline=100, cpu_provider=unavailable,
                clock=self.clock.clock, sleep=self.clock.sleep,
                emit=self.rows.append, timestamp=lambda: "fake-time")
        self.assertEqual(caught.exception.samples, tuple(self.rows))
        self.assertIsNone(self.rows[0].cpu_available)
        self.assertEqual(self.clock.sleeps, [])

    def test_output_failure_never_returns_ready(self) -> None:
        def emit(_row: rr.ReadinessSample) -> None:
            raise OSError("stdout flush failed")

        with self.assertRaisesRegex(rr.ReadinessError, "stdout flush failed"):
            rr.wait_for_cpu_readiness(absolute_deadline=100,
                cpu_provider=lambda: rr.READY_THRESHOLD_BYTES, clock=self.clock.clock,
                sleep=self.clock.sleep, emit=emit, timestamp=lambda: "fake-time")
        self.assertEqual(self.clock.sleeps, [])

    def test_invalid_clock_and_backwards_clock_fail_closed(self) -> None:
        for value in (True, None, -1, float("nan"), float("inf")):
            with self.subTest(value=value):
                with self.assertRaises((TypeError, ValueError)):
                    rr.wait_for_cpu_readiness(absolute_deadline=100,
                        cpu_provider=lambda: self.fail("provider must not run"), clock=lambda value=value: cast(Any, value))
        times = iter([1.0, 0.0])
        with self.assertRaisesRegex(rr.ReadinessError, "backwards"):
            rr.wait_for_cpu_readiness(absolute_deadline=100, clock=lambda: next(times),
                cpu_provider=lambda: self.fail("provider must not run"))

    def test_sleep_must_advance_to_the_next_five_second_interval(self) -> None:
        with self.assertRaisesRegex(rr.ReadinessError, "sleep returned before"):
            rr.wait_for_cpu_readiness(absolute_deadline=100,
                cpu_provider=lambda: rr.READY_THRESHOLD_BYTES, clock=self.clock.clock,
                sleep=lambda _: None, emit=self.rows.append, timestamp=lambda: "fake-time")
        self.assertEqual(len(self.rows), 1)

    def test_stdout_emits_null_unknown_and_flushes(self) -> None:
        sample = rr.ReadinessSample(0, None, "fake-time", 0, 0,
            rr.READY_THRESHOLD_BYTES, None, "CPU API failed")
        with patch("builtins.print") as printed:
            rr.emit_stdout(sample)
        printed.assert_called_once()
        self.assertTrue(printed.call_args.kwargs["flush"])
        value = json.loads(printed.call_args.args[0])["cpu_readiness_sample"]
        self.assertIsNone(value["cpu_available"])
        self.assertEqual(value["error"], "CPU API failed")

    def test_windows_thin_wrapper_uses_only_mocked_memory_api(self) -> None:
        def fill(pointer: Any) -> int:
            self.assertEqual(pointer._obj.length, 64)
            pointer._obj.avail_phys = rr.READY_THRESHOLD_BYTES
            return 1

        query = Mock(side_effect=fill)
        with patch.object(rr.ctypes, "WinDLL", create=True,
                          return_value=SimpleNamespace(GlobalMemoryStatusEx=query)) as loader:
            self.assertEqual(rr.windows_cpu_available_bytes(), rr.READY_THRESHOLD_BYTES)
        loader.assert_called_once_with("kernel32", use_last_error=True)
        query.assert_called_once()

    def test_windows_api_failure_is_not_zero_memory(self) -> None:
        kernel = SimpleNamespace(GlobalMemoryStatusEx=Mock(return_value=0))
        with patch.object(rr.ctypes, "WinDLL", return_value=kernel, create=True):
            with patch.object(rr.ctypes, "get_last_error", return_value=5, create=True):
                with patch.object(rr.ctypes, "WinError", return_value=OSError("mock memory API failure"), create=True):
                    with self.assertRaisesRegex(OSError, "memory API failure"):
                        rr.windows_cpu_available_bytes()

    def test_import_has_no_resource_call_or_heavy_dependency(self) -> None:
        name = "_resource_readiness_import_probe"
        origin = Path(rr.__file__).resolve()
        spec = importlib.util.spec_from_file_location(name, origin)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        try:
            with patch.object(rr.ctypes, "WinDLL", side_effect=AssertionError("resource API during import"), create=True):
                spec.loader.exec_module(module)
            assert module.__file__ is not None
            self.assertEqual(Path(module.__file__).resolve(), origin)
            for prefix in ("torch", "numpy", "pyarrow", "pynvml"):
                self.assertFalse(any(key == prefix or key.startswith(prefix + ".") for key in sys.modules))
        finally:
            sys.modules.pop(name, None)


class HolderCompositionContractTests(unittest.TestCase):
    """Mock caller contract only; frozen real holders are not imported or wired."""

    def setUp(self) -> None:
        self.clock = FakeClock()
        self.pid = os.getpid()
        self.rows: list[rr.ReadinessSample] = []
        self.events: list[str] = []

        def read_cpu() -> int:
            self.assertEqual(os.getpid(), self.pid)
            self.events.append("readiness_cpu")
            return rr.READY_THRESHOLD_BYTES

        def fresh_admission(disk_path: str) -> list[str]:
            self.assertEqual(os.getpid(), self.pid)
            self.assertEqual(disk_path, "D:/")
            self.assertEqual(len(self.rows), 5)
            self.events.append("admission")
            for index in range(3):
                self.events.extend(("gpu", "cpu", "disk"))
                if index < 2:
                    self.clock.sleep(5)
            return ["sample0", "sample1", "sample2"]

        self.provider = Mock(side_effect=read_cpu)
        self.admission = Mock(side_effect=fresh_admission)
        self.launch = Mock()

    def holder_stage(self, *, deadline: float = 100,
                     policy: rr.ReadinessPolicy = rr.ReadinessPolicy(),
                     emit: Any = None) -> rr.ReadinessReceipt:
        receipt = rr.wait_for_cpu_readiness(absolute_deadline=deadline, policy=policy,
            cpu_provider=self.provider, clock=self.clock.clock, sleep=self.clock.sleep,
            emit=self.rows.append if emit is None else emit, timestamp=lambda: "mock-holder-time")
        if self.clock.now >= deadline:
            raise rr.ReadinessTimeout("holder pre-admission deadline")
        samples = self.admission("D:/")
        if self.clock.now >= deadline:
            raise rr.ReadinessTimeout("holder post-admission deadline")
        self.launch(samples)
        return receipt

    def test_ready_calls_original_admission_once_in_same_process_without_budget_reset(self) -> None:
        receipt = self.holder_stage()
        self.assertEqual(receipt.absolute_deadline, 100)
        self.assertEqual(receipt.ready_monotonic, 20)
        self.assertEqual(self.clock.now, 30)
        self.admission.assert_called_once_with("D:/")
        self.launch.assert_called_once_with(["sample0", "sample1", "sample2"])
        self.assertEqual(self.events, ["readiness_cpu"] * 5 + ["admission"] + ["gpu", "cpu", "disk"] * 3)

    def test_incomplete_readiness_never_enters_admission_or_launch(self) -> None:
        with self.assertRaises(rr.ReadinessTimeout):
            self.holder_stage(policy=rr.ReadinessPolicy(max_samples=4))
        self.admission.assert_not_called()
        self.launch.assert_not_called()

    def test_cpu_unknown_never_enters_admission_or_launch(self) -> None:
        self.provider.side_effect = OSError("mock CPU query failed")
        with self.assertRaises(rr.ReadinessError):
            self.holder_stage()
        self.admission.assert_not_called()
        self.launch.assert_not_called()

    def test_emit_failure_never_enters_admission_or_launch(self) -> None:
        def failed_emit(_row: rr.ReadinessSample) -> None:
            raise OSError("mock output failed")

        with self.assertRaises(rr.ReadinessError):
            self.holder_stage(emit=failed_emit)
        self.admission.assert_not_called()
        self.launch.assert_not_called()

    def test_original_admission_failure_is_not_retried_or_returned_to_readiness(self) -> None:
        self.admission.side_effect = RuntimeError("original fresh gate failed")
        with self.assertRaisesRegex(RuntimeError, "original fresh gate failed"):
            self.holder_stage()
        self.assertEqual(self.provider.call_count, 5)
        self.admission.assert_called_once_with("D:/")
        self.launch.assert_not_called()

    def test_admission_consumes_remaining_holder_time_without_new_four_hour_clock(self) -> None:
        with self.assertRaisesRegex(rr.ReadinessTimeout, "post-admission"):
            self.holder_stage(deadline=25)
        self.assertEqual(self.provider.call_count, 5)
        self.admission.assert_called_once_with("D:/")
        self.launch.assert_not_called()
        self.assertEqual(self.clock.now, 30)

    def test_emit_dragging_ready_past_deadline_prevents_admission(self) -> None:
        def slow_emit(row: rr.ReadinessSample) -> None:
            self.rows.append(row)
            self.clock.now += 1

        with self.assertRaises(rr.ReadinessTimeout):
            self.holder_stage(deadline=25, emit=slow_emit)
        self.admission.assert_not_called()
        self.launch.assert_not_called()

    def test_existing_absolute_deadline_stops_wait_without_admission(self) -> None:
        self.clock.now = 100
        with self.assertRaises(rr.ReadinessTimeout):
            self.holder_stage(deadline=112)
        self.assertEqual(self.clock.now, 112)
        self.assertEqual(self.provider.call_count, 3)
        self.admission.assert_not_called()
        self.launch.assert_not_called()


if __name__ == "__main__":
    unittest.main()
