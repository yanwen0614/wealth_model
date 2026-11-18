"""ENTRY0002 stdlib contracts; no real admission, T/K, source or Torch workload."""
import copy
import ctypes
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from typing import Any
from unittest.mock import patch

from scripts.research.commoninit_capacity_profile import admission, closure, driver, launch, ownership, readiness, wire
from tests.unit.research.capacity_limit_fakes import Job
from tests.unit.research.test_commoninit_capacity_profile import Fake, draft_spec, fake_api

OWN_TMP = launch.ROOT / "tmp"
EVIDENCE_DIR = None


class Clock:
    def __init__(self):
        self.now = 0.0
    def __call__(self):
        return self.now
    def sleep(self, seconds):
        self.now += seconds


def go_for(parent):
    return {"schema": "capacity-profile-entry-0002-runtime-go-v1",
        "status": "CAPACITY_PROFILE_RUN_GO", "maximum_attempts": 1, "nonce": "a" * 64,
        "job_id": "capacity_profile_entry_0002_fake", "evidence_root": str(parent / "capacity_profile_entry_0002_fake"),
        "execution_commit": "1" * 40, "execution_tree": "2" * 40, "materials_sha256": "3" * 64}


class AuthorityTests(unittest.TestCase):
    def test_bad_GO_never_consumes_or_calls_materials(self):
        with tempfile.TemporaryDirectory(dir=OWN_TMP) as tmp:
            parent = Path(tmp)
            go = go_for(parent)
            go["status"] = "DRAFT_NOT_AUTHORIZED"
            raw = json.dumps(go).encode()
            with self.assertRaisesRegex(RuntimeError, "GO required"):
                launch.authorize(raw, wire.digest(raw), deadline=100, parent=parent,
                    clock=Clock(), verifier=lambda *_args, **_kwargs: self.fail("badGO reached materials"))
            self.assertFalse(Path(go["evidence_root"]).exists())

    def test_early_consumption_survives_material_failure_and_replay(self):
        with tempfile.TemporaryDirectory(dir=OWN_TMP) as tmp:
            parent = Path(tmp)
            go = go_for(parent)
            raw = json.dumps(go).encode()
            calls = []
            def fail(*_args, **_kwargs):
                calls.append("materials")
                self.assertTrue((Path(go["evidence_root"]) / "GO_CONSUMED.json").exists())
                raise ValueError("material pin mismatch")
            with self.assertRaises(ValueError):
                launch.authorize(raw, wire.digest(raw), deadline=100, parent=parent, clock=Clock(), verifier=fail)
            with self.assertRaises(FileExistsError):
                launch.authorize(raw, wire.digest(raw), deadline=100, parent=parent, clock=Clock(), verifier=fail)
            self.assertEqual(calls, ["materials"])

    def test_admission_failure_does_not_spawn_actual(self):
        events = []
        def fail(_ctx):
            events.append("admission")
            raise RuntimeError("CPU insufficient")
        with self.assertRaisesRegex(RuntimeError, "CPU insufficient"):
            launch.admit_and_start({"deadline": 100}, ready=lambda _: events.append("ready"),
                fresh=fail, start=lambda _: self.fail("spawn after failed admission"), clock=Clock())
        self.assertEqual(events, ["ready", "admission"])

    def test_shared_deadline_after_admission_is_not_reset(self):
        clock = Clock()
        def late(_ctx):
            clock.now = 101
        with self.assertRaisesRegex(RuntimeError, "deadline"):
            launch.admit_and_start({"deadline": 100}, ready=lambda _: None, fresh=late,
                start=lambda _: self.fail("late spawn"), clock=clock)

    def test_fsync_failure_never_publishes_ACK(self):
        with tempfile.TemporaryDirectory(dir=OWN_TMP) as tmp:
            path = Path(tmp) / "ACTUAL_ACK.json"
            def fail(_fd):
                raise OSError("fsync failure")
            with self.assertRaises(OSError):
                wire.write(path, {"nonce": "a" * 64}, fsync=fail)
            self.assertFalse(path.exists())
            self.assertTrue(path.with_name(path.name + ".pending").exists())


class ReadinessTests(unittest.TestCase):
    def test_candidate_threshold_under_shared_deadline(self):
        clock = Clock()
        receipt = readiness.wait_for_cpu_readiness(absolute_deadline=100,
            cpu_provider=lambda: 4200000000, clock=clock, sleep=clock.sleep, emit=lambda _: None)
        self.assertEqual(receipt.status, "READY")
        self.assertEqual(receipt.absolute_deadline, 100)
        self.assertEqual(len(receipt.samples), 5)
        self.assertEqual(receipt.samples[-1].threshold_bytes, 4160749568)

    def test_after_emit_deadline_has_no_READY(self):
        clock = Clock()
        def emit(row):
            if row.index == 4:
                clock.now = 101
        with self.assertRaises(readiness.ReadinessTimeout):
            readiness.wait_for_cpu_readiness(absolute_deadline=100, cpu_provider=lambda: 4200000000,
                clock=clock, sleep=clock.sleep, emit=emit)

    def test_shared_deadline_shorter_than_wait_does_not_extend(self):
        clock = Clock()
        with self.assertRaises(readiness.ReadinessTimeout):
            readiness.wait_for_cpu_readiness(absolute_deadline=19, cpu_provider=lambda: 4200000000,
                clock=clock, sleep=clock.sleep, emit=lambda _: None)


class Native:
    def __init__(self, name, events, *, code=None):
        self.name, self.events, self.code = name, events, code
    def identity(self):
        return {"pid": 100 if self.name == "launcher" else 200, "parent_pid": 50 if self.name == "launcher" else 100,
                "creation_filetime": 10, "image": "own-base"}
    def memory(self):
        return {"peak": 10, "working": 5, "commit_peak_bytes": 13}
    def exit_code(self):
        return self.code
    def stop_wait(self, _seconds):
        self.events.append("stop:" + self.name)
        if self.code is None:
            self.code = 97
        return self.code
    def close(self):
        self.events.append("close:" + self.name)


class OuterTests(unittest.TestCase):
    def test_timeout_stops_held_actual_before_launcher(self):
        events, clock = [], Clock()
        actual, launcher = Native("actual", events), Native("launcher", events)
        def ack(*_args, **_kwargs):
            clock.now = 101
        result = launch.watch_launcher(launcher, Path("fake-owned"), {"nonce": "a" * 64}, deadline=100,
            clock=clock, sleep=clock.sleep, writer=ack,
            loader=lambda _: {"actual_identity": actual.identity()}, exists=lambda _: True,
            adopter=lambda *_args: actual, owned_scan=lambda *_args, **_kwargs: {"artifact_bytes": 0, "log_bytes": 0})
        self.assertEqual(result["status"], "FAILED_OR_UNKNOWN")
        self.assertLess(events.index("stop:actual"), events.index("stop:launcher"))
        self.assertEqual(result["actual"]["native_exit"], 97)


def complete_records():
    bind = {"go_sha256": "a" * 64, "job_id": "capacity_profile_entry_0002_fake", "nonce": "b" * 64,
        "execution_commit": "c" * 40, "execution_tree": "d" * 40, "materials_sha256": "e" * 64}
    identity = {"pid": 200, "parent_pid": 100, "creation_filetime": 10, "image": "own-base"}
    phases = ["device", "bind", "source_training", "source_validation", "narrow_training", "narrow_validation",
              "wide_plan_training", "wide_plan_validation", "training_wide", "validation_wide"]
    facts: dict[str, Any] = {"binding": bind, "status": "SETUP_FACTS_ONLY_NOT_WHOLE_SUCCESS", "setup_completed": True,
        "both_generations_live": True, "optimizer_state_empty": True, "shape": [1024, 80, 60],
        "dtype": "float32", "normalization": "relative", "internal_training_reserve_effective_bytes": 0,
        "training_updates": 0, "forward_backward_calls": 0, "weights_published": False,
        "logical_source_io_bytes": 100, "public_phases": [{"name": name, "status": "succeeded"} for name in phases],
        "gpu": [{"status": "succeeded", "peak_reserved_bytes": 100, "free_bytes": 1073741824}],
        "generations": {role: {"generation_digest": digit * 64, "bundle_digest": digit * 64, "features": 80, "windows": 1024}
                        for role, digit in (("training", "1"), ("validation", "2"))},
        "actual_identity": identity, "absolute_deadline": 100}
    facts["stages"] = [{"stage": name, "monotonic": 40, "usage": {"peak": 10, "commit_peak_bytes": 13},
                        "owned": {"artifact_bytes": 100, "log_bytes": 0}} for name in (
        "before_import_torch", "before_import_numpy", "before_import_pyarrow", "before_public_prepare",
        "before_batch_collation", "before_cuda_batch_transfer", "before_model_setup",
        "before_optimizer_scheduler_setup", "both_generations_batch_model_still_live")]
    facts["runtime"] = {name: {"origin": str(closure.VENV_SITE / name / "__init__.py"), "version": "fake",
        "distribution_version": "fake", "distribution_root": str(closure.VENV_SITE)} for name in ("torch", "numpy", "pyarrow")}
    facts["runtime"]["actual_python"] = {"executable": str(closure.BASE_EXE), "prefix": "base", "base_prefix": "base"}
    facts["runtime"]["backtest-core"] = {"version": "fakeCore", "distribution_root": str(closure.VENV_SITE)}
    for name in ("training.bound_initialization", "training.factory", "data.training_preflight", "data.bound_loader",
                 "data.dataset", "data.reader", "data.schema", "data.scaler", "models.cnn_transformer.model", "criterion.emd_loss"):
        facts["runtime"][name] = {"origin": str(closure.ROOT.joinpath(*name.split(".")).with_suffix(".py"))}
    cfg = {"job_before_assign": {"flags": 8456, "active_limit": 1, "process_limit": 2952790016},
        "ws": {"minimum": 1048576, "maximum": 2684354560, "flags": 6}}
    layers = {"ready": True, "closed_after_held_final_queries": True, "configuration": cfg,
        "private_peak_bytes": 13, "job_process_commit_peak_bytes": 11, "job_commit_peak_bytes": 17,
        "final": {"counts": {"total": 1, "active": 0, "terminated": 0},
                  "private": {"private_peak_bytes": 13}, "job": {"process_peak": 11, "job_commit_peak": 17,
                      "flags": 8456, "active_limit": 1, "process_limit": 2952790016}}}
    worker = {"binding": bind, "status": "ACTUAL_SETUP_CLOSED", "actual_identity": identity,
        "absolute_deadline": 100,
        "actual_measurement": {"measurement_gate_passed": True, "held_wait": True, "native_exit": 0,
                               "errors": [], "released": True,
                               "final_peak_bytes": 10, "layered_constraints": layers}}
    worker["readiness"] = {"status": "READY", "absolute_deadline": 100, "started_monotonic": 0,
        "ready_monotonic": 20, "wait_deadline": 100, "samples": [
            {"cpu_available": 4200000000, "readiness_check": True, "error": None,
             "threshold_bytes": 4160749568, "consecutive_ready": i + 1} for i in range(5)]}
    worker["admission"] = [{"index": i, "observed_monotonic": 20 + i * 5, "passed": True, "error": None,
        "thresholds": dict(admission.THRESHOLDS), "values": dict(admission.THRESHOLDS),
        "checks": {key: True for key in admission.THRESHOLDS}} for i in range(3)]
    outer = {"binding": bind, "actual_identity": identity, "absolute_deadline": 100,
        "status": "OUTER_HELD_CLOSED", "errors": [], "observed_end_monotonic": 50,
        "launcher": {"held_wait": True, "native_exit": 0},
        "actual": {"held_wait": True, "native_exit": 0, "final_usage": {"peak": 10, "commit_peak_bytes": 13}},
        "owned": {"artifact_bytes": 100, "log_bytes": 0}}
    return facts, worker, outer, bind, {"module_versions": {name: "fake" for name in ("torch", "numpy", "pyarrow")},
                                       "backtest_core_version": "fakeCore"}


class ClosureTests(unittest.TestCase):
    def test_complete_asymmetric_domains_form_only_setup_observation(self):
        facts, worker, outer, bind, material = complete_records()
        result = closure.validate(facts, worker, outer, bind, material=material, deadline=100, clock=lambda: 80)
        self.assertEqual(result["job_process_commit_peak_bytes"], 11)
        self.assertEqual(result["job_commit_peak_bytes"], 17)
        self.assertEqual(result["private_peak_bytes"], 13)

    def test_missing_setup_IO_GPU_native_and_job_unknown_never_validate(self):
        for target, path, bad in ((0, ("setup_completed",), False), (0, ("logical_source_io_bytes",), 12884901889),
            (0, ("gpu",), []), (0, ("gpu", 0, "peak_reserved_bytes"), 5905580033),
            (2, ("actual", "native_exit"), None), (2, ("launcher", "native_exit"), True),
            (1, ("actual_measurement", "layered_constraints", "final", "job", "job_commit_peak"), None),
            (1, ("actual_measurement", "layered_constraints", "final", "job", "job_commit_peak"), 11),
            (1, ("actual_measurement", "layered_constraints", "final", "counts", "total"), True)):
            values = copy.deepcopy(complete_records())
            selected: Any = values[target]
            for key in path[:-1]:
                selected = selected[key]
            selected[path[-1]] = bad
            with self.subTest(path=path, bad=bad), self.assertRaises((RuntimeError, KeyError, TypeError)):
                closure.validate(*values[:3], values[3], material=values[4], deadline=100, clock=lambda: 80)

    def test_late_publisher_marks_failure_and_never_returns_success(self):
        clock = Clock()
        clock.now = 80
        facts, worker, outer, bind, material = complete_records()
        seal = closure.validate(facts, worker, outer, bind, material=material, deadline=100, clock=clock)
        writes = []
        def writer(path, value, **_kwargs):
            writes.append(path.name)
            if path.name == "SEAL.json":
                clock.now = 101
        result = closure.publish(Path("fake-owned"), seal, outer, deadline=100, clock=clock, writer=writer)
        self.assertNotEqual(result, 0)
        self.assertIn("ENTRY_FAILURE.json", writes)


class PrefixTests(unittest.TestCase):
    def exercise(self, attempt):
        from scripts.research.commoninit_capacity_profile.native import Held
        with tempfile.TemporaryDirectory(dir=OWN_TMP) as tmp:
            root = Path(tmp)
            deadline = time.monotonic() + 5
            ctx = {"mode": "STD_PREFIX_PROBE", "root": str(root), "deadline": deadline,
                "base_python": sys.executable, "launcher_pid": os.getpid(), "probe_attempt_heavy": attempt,
                "binding": {"nonce": "a" * 64, "job_id": "prefix_probe"},
                "prefix_pins": {name: wire.digest((Path(launch.__file__).parent / (name + ".py")).read_bytes())
                                for name in ("wire", "native")}}
            context = root / "context.json"
            wire.write(context, ctx)
            with (root / "child.log").open("x+b") as log:
                child = subprocess.Popen([sys.executable, "-I", "-S", "-B",
                    str(Path(launch.__file__).with_name("actual.py")), "--context", str(context),
                    "--context-sha", wire.digest(context.read_bytes())], cwd=launch.ROOT,
                    stdout=log, stderr=subprocess.STDOUT)
                held = Held(int(getattr(child, "_handle")))
                record: dict[str, Any] = {"expected_native_exit": 1 if attempt else 0, "held_wait": False,
                          "native_exit": None, "final_usage": None, "errors": []}
                began = time.monotonic()
                try:
                    expected = held.identity()
                    claim = wire.wait_record(root / "ACTUAL_IDENTITY.json", deadline,
                                             alive=lambda: held.exit_code() is None)
                    self.assertEqual({key: claim[key] for key in expected}, expected)
                    self.assertEqual(claim["parent_pid"], os.getpid())
                    self.assertFalse((root / "PREFIX_PROBE_RESULT.json").exists())
                    if not attempt:
                        wire.write(root / "ACTUAL_ACK.json", claim, deadline=deadline)
                    while held.exit_code() is None:
                        self.assertLess(time.monotonic(), deadline)
                        self.assertLessEqual(held.memory()["peak"], 64 * 1024**2)
                        time.sleep(.02)
                    code = held.exit_code()
                    usage = held.memory()
                    self.assertEqual(code, 1 if attempt else 0)
                    self.assertEqual(child.wait(timeout=2), code)
                    self.assertGreater(usage["peak"], 0)
                    self.assertLessEqual(usage["peak"], 64 * 1024**2)
                    result = wire.read(root / ("AUDIT_BLOCKED.json" if attempt else "PREFIX_PROBE_RESULT.json"))
                    if attempt:
                        self.assertEqual(result["blocked_imports"], ["torch"])
                        self.assertFalse(result["released"])
                    else:
                        self.assertFalse(result["heavy_imports_executed"])
                        self.assertEqual(result["audit"]["blocked_api_lookups"], [])
                    record.update(identity=expected, claim=claim, held_wait=True,
                                  native_exit=code, final_usage=usage, result=result)
                finally:
                    failure = sys.exc_info()[1]
                    if failure is not None:
                        record["errors"].append(repr(failure))
                    if held.exit_code() is None:
                        held.stop_wait(2)
                        child.wait(timeout=2)
                    record.update(held_wait=True, native_exit=held.exit_code(),
                                  final_usage=held.memory(), elapsed_seconds=time.monotonic() - began)
                    held.close()
                    if EVIDENCE_DIR is not None:
                        name = "prefix_negative" if attempt else "prefix_positive"
                        log.flush()
                        log.seek(0)
                        raw_log = log.read(2 * 1024**2 + 1)
                        with (Path(EVIDENCE_DIR) / (name + ".log")).open("xb") as saved:
                            saved.write(raw_log)
                        record["stdout_sha256"] = wire.digest(raw_log)
                        wire.write(Path(EVIDENCE_DIR) / (name + ".json"), record)

    def test_actual_prefix_waits_for_ACK_and_does_not_activate_site(self):
        self.exercise(False)

    def test_heavy_import_before_ACK_is_blocked_by_audit(self):
        self.exercise(True)


class WorkerWiringTests(unittest.TestCase):
    def exercise(self, *, config_failure=False, ack_fsync_failure=False):
        with tempfile.TemporaryDirectory(dir=OWN_TMP) as tmp:
            root = Path(tmp)
            bind = complete_records()[3]
            identity = {"pid": 42, "parent_pid": os.getpid(), "creation_filetime": 5, "image": str(launch.BASE_EXE)}
            native = Fake(code=None, identity=identity)
            api = Job(native, fail="set_job" if config_failure else None)
            claim = {**identity, "binding": bind, "nonce": bind["nonce"], "job_id": bind["job_id"]}
            ctx = {"root": str(root), "binding": bind, "deadline": time.monotonic() + 10,
                "readiness": complete_records()[1]["readiness"], "admission": complete_records()[1]["admission"],
                "outer_identity": {"pid": 1}, "go": {"status": "CAPACITY_PROFILE_RUN_GO"},
                "material": {"controller_files": {"scripts/research/commoninit_capacity_profile/" + name + ".py": "0" * 64
                             for name in ("wire", "native")}}}
            events = []

            class Popen:
                _handle = 123
                def wait(self, timeout):
                    return native.code
                def poll(self):
                    return native.code
                def kill(self):
                    native.stop_wait(2)

            def protocol(path, *_args, **_kwargs):
                if path.name == "ACTUAL_IDENTITY.json":
                    return claim
                self.assertTrue((root / "ACTUAL_OFFER.json").exists())
                self.assertTrue(api.assigned)
                events.append("outer_held_accept")
                return {"binding": bind, "actual_identity": claim}

            def writer(path, value, **kwargs):
                if path.name == "ACTUAL_ACK.json":
                    self.assertIn("outer_held_accept", events)
                    if ack_fsync_failure:
                        def fail(_fd):
                            raise OSError("ACK fsync failed")
                        return wire.write(path, value, fsync=fail, **kwargs)
                    wire.write(path, value, **kwargs)
                    native.code = 0
                    events.append("actual_release")
                    return None
                return wire.write(path, value, **kwargs)

            wire.write(root / "SETUP_FACTS.json", {"binding": bind, "actual_identity": claim, "setup_completed": True})
            with patch.object(launch.subprocess, "Popen", return_value=Popen()), patch.object(launch, "Held", return_value=native), \
                 patch.object(launch, "WindowsJob", return_value=api), patch.object(launch, "transfer_to_outer", return_value=999), \
                 patch.object(launch, "wait_record", side_effect=protocol), patch.object(launch, "write", side_effect=writer):
                if config_failure or ack_fsync_failure:
                    with self.assertRaises(RuntimeError):
                        launch.start_actual(ctx)
                    self.assertNotIn("actual_release", events)
                    self.assertFalse((root / "ACTUAL_ACK.json").exists())
                    measured = wire.read(root / "ACTUAL_MEASUREMENT.json")["measurement"]
                    self.assertFalse(measured["measurement_gate_passed"])
                else:
                    result = launch.start_actual(ctx)
                    self.assertEqual(result["status"], "ACTUAL_SETUP_CLOSED")
                    self.assertLess(events.index("outer_held_accept"), events.index("actual_release"))
            self.assertTrue(native.closed)

    def test_worker_releases_only_after_outer_held_acceptance(self):
        self.exercise()

    def test_configuration_failure_never_releases_actual(self):
        self.exercise(config_failure=True)

    def test_ACK_fsync_failure_never_releases_actual(self):
        self.exercise(ack_fsync_failure=True)


class DirectedIntegrationTests(unittest.TestCase):
    def test_three_fresh_samples_are_once_after_shared_wait(self):
        clock, rows, calls = Clock(), [], []
        def provider():
            calls.append(clock.now)
            return dict(admission.THRESHOLDS)
        result = admission.fresh(provider=provider, deadline=100, emit=rows.append, clock=clock, sleep=clock.sleep)
        self.assertEqual(calls, [0.0, 5.0, 10.0])
        self.assertEqual(len(result), 3)
        self.assertTrue(all(row["passed"] for row in rows))

    def test_partial_admission_preserves_known_GPU_and_UNKNOWN_CPU(self):
        class Provider:
            values = {"gpu_free": 1073741824, "cpu_available": None, "disk_free": None}
            closed = False
            def __call__(self):
                raise OSError("CPU query failed")
            def close(self):
                self.closed = True
        provider, rows = Provider(), []
        with self.assertRaises(RuntimeError):
            admission.fresh(provider=provider, deadline=100, emit=rows.append, clock=Clock(), sleep=lambda _: None)
        self.assertEqual(rows[0]["values"]["gpu_free"], 1073741824)
        self.assertIsNone(rows[0]["values"]["cpu_available"])
        self.assertFalse(rows[0]["passed"])
        self.assertTrue(provider.closed)

    def test_setup_stage_callback_receives_live_public_ledger(self):
        class Recorder:
            ledger = None
            stages = []
            def bind_ledger(self, ledger):
                self.ledger = ledger
            def __call__(self, stage):
                self.stages.append(stage)
        recorder = Recorder()
        retained = driver.setup_capacity(fake_api([]), draft_spec(), recorder)
        self.assertIs(recorder.ledger, retained["held"].ledger)
        self.assertIn("before_model_setup", recorder.stages)
        self.assertIn("both_generations_batch_model_still_live", recorder.stages)

    def test_entry_material_rejection_is_already_consumed(self):
        with tempfile.TemporaryDirectory(dir=OWN_TMP) as tmp:
            parent = Path(tmp)
            go = go_for(parent)
            raw = json.dumps(go).encode()
            def fail(*_args, **_kwargs):
                raise ValueError("wrong execution leaf")
            with self.assertRaises(ValueError) as caught:
                launch.authorize(raw, wire.digest(raw), deadline=100, parent=parent, clock=Clock(), verifier=fail)
            self.assertEqual(getattr(caught.exception, "claim_root"), Path(go["evidence_root"]))
            self.assertEqual(wire.read(getattr(caught.exception, "claim_root") / "GO_CONSUMED.json")["status"], "CONSUMED")


class TransferTests(unittest.TestCase):
    def test_only_known_outer_gets_duplicate_and_parent_reference_is_closed(self):
        from unittest.mock import Mock
        outer = {"pid": os.getppid(), "parent_pid": 1, "creation_filetime": 5, "image": "base"}
        parent = NS(handle=ctypes.c_void_p(666), identity=lambda: outer, close=Mock())
        def duplicate(_current, actual, target, output, _access, inherit, flags):
            self.assertEqual(actual.value, 444)
            self.assertEqual(target.value, 666)
            self.assertFalse(inherit)
            self.assertEqual(flags, 2)
            ctypes.cast(output, ctypes.POINTER(ctypes.c_void_p))[0] = ctypes.c_void_p(333)
            return 1
        kernel = NS(OpenProcess=Mock(return_value=222), GetCurrentProcess=lambda: 111,
            DuplicateHandle=duplicate, CloseHandle=Mock(return_value=1))
        def require(ok, _operation):
            self.assertTrue(ok)
        actual = NS(k=kernel, handle=ctypes.c_void_p(444), require=require,
            identity=lambda: {"pid": os.getpid() + 1, "parent_pid": os.getpid()})
        with patch.object(ownership, "Held", return_value=parent):
            self.assertEqual(ownership.transfer_to_outer(actual, outer), 333)
        self.assertEqual(kernel.OpenProcess.call_args.args, (0x100440, False, os.getppid()))
        parent.close.assert_called_once()
        kernel.CloseHandle.assert_called_once()

    def test_unrelated_destination_is_rejected_without_opening_any_process(self):
        from unittest.mock import Mock
        opened = Mock()
        actual = NS(k=NS(OpenProcess=opened), identity=lambda: {"pid": os.getpid() + 1, "parent_pid": os.getpid()})
        with self.assertRaisesRegex(RuntimeError, "parent"):
            ownership.transfer_to_outer(actual, {"pid": os.getppid() + 1})
        opened.assert_not_called()


if __name__ == "__main__":
    unittest.main()
