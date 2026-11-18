"""Stdlib-only failure contracts. No production modules/Torch/resource probes."""
import json
import unittest
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace as NS
from typing import Any

from scripts.research.commoninit_capacity_profile import driver, limits, supervisor
from scripts.research.commoninit_capacity_profile.policy import refuse_real_run
from tests.unit.research.capacity_limit_fakes import MISSING, Job


def draft_spec():
    path = Path(driver.__file__).with_name("control_draft.json")
    value = json.loads(path.read_bytes())["run_spec"]
    value["budget"] = NS(**value["budget"])
    value["model"] = tuple((k, tuple(v) if isinstance(v, list) else v)
                           for k, v in value["model"].items())
    return NS(**value)


def fake_api(events, *, prohibited=None):
    class Module:
        def __call__(self):
            events.append("FORWARD")

    class Tensor:
        shape, dtype = (1024, 80, 60), "float32"
        def backward(self):
            events.append("BACKWARD")
        def to(self, _):
            return self

    class AdamW:
        state = {}
        def step(self):
            events.append("STEP")

    class Trainer:
        def train(self):
            events.append("TRAIN")

    class Ledger:
        def __init__(self):
            self.report = {}
            self.device_observer = NS(observe=lambda _: events.append("observe"))
        @contextmanager
        def phase(self, _):
            yield {}
        def check(self):
            events.append("check")
        def save(self):
            events.append("save")

    loader = NS(epoch_plan=lambda *_: events.append("order"))
    class Loader:
        epoch_plan = staticmethod(loader.epoch_plan)
        def __iter__(self):
            return iter([NS(payload=(Tensor(), Tensor(), Tensor()))])

    ledger = Ledger()
    held = NS(training_generation=object(), validation_generation=object(),
        train_dataset=NS(num_features=80, preprocessing_id="same"),
        val_dataset=NS(num_features=80, preprocessing_id="same"),
        train_loader=Loader(), ledger=ledger)
    generator = NS(manual_seed=lambda _: NS(get_state=lambda: "state"))
    torch = NS(nn=NS(Module=Module), Tensor=Tensor, optim=NS(AdamW=AdamW),
        autograd=NS(backward=lambda: None, grad=lambda: None), save=lambda: None,
        Generator=lambda **_: generator, set_rng_state=lambda _: None,
        set_num_threads=lambda _: None, float32="float32")

    def model_factory(*_, **__):
        if prohibited == "forward":
            Module()()
        if prohibited == "train":
            Trainer().train()
        return NS(parameters=lambda: [Tensor()]), "model-config"

    def optimizer_factory(*_):
        optimizer = AdamW()
        if prohibited == "step":
            optimizer.step()
        return optimizer, "scheduler"

    return NS(torch=torch, Trainer=Trainer, PhaseLedger=Ledger,
        random=NS(seed=lambda _: None), np=NS(random=NS(seed=lambda _: None)),
        prepare_bound_initialization=lambda _: held, make_default_config=lambda: {},
        build_model=model_factory, build_criterion=lambda _: Tensor(),
        build_optimizer_scheduler=optimizer_factory)


IDENTITY = {"pid": 123, "parent_pid": 100, "creation_filetime": 7, "image": "own-python",
            "nonce": "a" * 64, "job_id": "capacity_fake_0001"}


class Fake:
    def __init__(self, *, code: int | None = 0, peak=25, final: Any = 25, identity=None):
        self.code, self.peak, self.final = code, peak, final
        self.ident = identity or dict(IDENTITY)
        self.exited = False
        self.terminated = self.closed = False
        self.memory_queries = self.final_queries = 0

    def identity(self):
        return self.ident

    def memory(self):
        self.memory_queries += 1
        if self.exited:
            self.final_queries += 1
            if isinstance(self.final, Exception):
                raise self.final
            return {"peak": self.final, "working": 1}
        return {"peak": self.peak, "working": 1}

    def exit_code(self):
        if self.code is not None:
            self.exited = True
        return self.code

    def stop_wait(self, _seconds):
        self.terminated = True
        self.exited = True
        self.code = 97
        return self.code

    def close(self):
        self.closed = True


def run(fake, *, clock=lambda: 1.0, ack=lambda _: None):
    return supervisor.monitor(fake, IDENTITY, cap=100, deadline=10.0,
                              acknowledge=ack, clock=clock, pause=lambda _: None)


class ClosureTests(unittest.TestCase):
    def test_success_measures_final_peak_but_never_authorizes_capacity_seal(self):
        result = run(Fake(final=30))
        self.assertEqual(result["status"], "PROCESS_MEASUREMENT_CLOSED")
        self.assertTrue(result["measurement_gate_passed"])
        self.assertFalse(result["success_seal_allowed"])
        self.assertEqual(result["final_peak_bytes"], 30)

    def test_nonzero_exit_never_passes(self):
        self.assertFalse(run(Fake(code=1))["measurement_gate_passed"])

    def test_initial_overcap_stops_owned_handle_before_ack(self):
        child = Fake(code=None, peak=120, final=130)
        result = run(child, ack=lambda _: self.fail("no ACK on initial excess"))
        self.assertTrue(child.terminated)
        self.assertEqual(result["native_exit"], 97)
        self.assertEqual(result["overshoot_bytes"], 30)
        self.assertFalse(result["success_seal_allowed"])

    def test_identity_mismatches_never_ack(self):
        for key, value in {"pid": 999, "parent_pid": 999, "creation_filetime": 8, "image": "foreign"}.items():
            with self.subTest(key=key):
                child = Fake(identity={**IDENTITY, key: value})
                result = run(child, ack=lambda _: self.fail("identity mismatch ACK"))
                self.assertFalse(result["acknowledged"])
                self.assertFalse(result["measurement_gate_passed"])

    def test_deadline_and_late_closure_fail(self):
        result = run(Fake(code=None), clock=lambda: 11.0)
        self.assertTrue(result["held_wait"])
        self.assertEqual(result["native_exit"], 97)
        self.assertFalse(result["success_seal_allowed"])

    def test_clock_becomes_late_during_final_query(self):
        now = [1.0]
        child = Fake()
        original = child.memory

        def memory():
            if child.exited:
                now[0] = 11.0
            return original()

        child.memory = memory
        result = run(child, clock=lambda: now[0])
        self.assertEqual(result["final_peak_bytes"], 25)
        self.assertFalse(result["measurement_gate_passed"])

    def test_ack_failure_no_success(self):
        def ack(_):
            raise OSError("fsync denied")
        result = run(Fake(), ack=ack)
        self.assertFalse(result["acknowledged"])
        self.assertFalse(result["success_seal_allowed"])

    def test_unknown_or_regressing_peak_fails(self):
        for final in (None, True, -1, 20):
            with self.subTest(final=final):
                result = run(Fake(final=final))
                self.assertFalse(result["measurement_gate_passed"])
                self.assertFalse(result["success_seal_allowed"])

    def test_exit_before_next_poll_final_peak_is_mandatory(self):
        child = Fake(final=150)
        result = run(child)
        self.assertEqual(result["final_peak_bytes"], 150)
        self.assertEqual(result["overshoot_bytes"], 50)
        self.assertEqual(result["status"], "FAILED")
        self.assertFalse(result["success_seal_allowed"])
        self.assertTrue(child.closed)
        self.assertGreaterEqual(child.final_queries, 1)

    def test_final_peak_unknown_never_passes(self):
        result = run(Fake(final=OSError("post-exit memory query unavailable")))
        self.assertEqual(result["status"], "FAILED")
        self.assertIsNone(result["final_peak_bytes"])
        self.assertTrue(result["held_wait"])
        self.assertFalse(result["success_seal_allowed"])

    def test_draft_real_run_always_rejected(self):
        with self.assertRaisesRegex(RuntimeError, "DRAFT_NOT_AUTHORIZED"):
            refuse_real_run()


class SetupTests(unittest.TestCase):
    def test_public_windows_source_canonicalization_is_accepted(self):
        spec = draft_spec()
        spec.source = spec.source.replace("/", "\\")
        retained = driver.setup_capacity(fake_api([]), spec, lambda _: None)
        self.assertIn("held", retained)

    def test_setup_keeps_dual_generations_batch_and_empty_optimizer(self):
        events = []
        api = fake_api(events)
        original = api.Trainer.train
        retained = driver.setup_capacity(api, draft_spec(), events.append)
        self.assertIsNot(retained["held"].training_generation, retained["held"].validation_generation)
        self.assertEqual(len(retained["device_batch"]), 3)
        self.assertFalse(retained["optimizer"].state)
        self.assertEqual(retained["held"].ledger.report["profile_internal_training_reserve_effective_bytes"], 0)
        self.assertIs(api.Trainer.train, original)
        self.assertFalse({"TRAIN", "STEP", "FORWARD", "BACKWARD"}.intersection(events))
        stages = ["before_public_prepare", "before_batch_collation", "before_cuda_batch_transfer",
                  "before_model_setup", "before_optimizer_scheduler_setup", "both_generations_batch_model_still_live"]
        self.assertEqual(sorted(stages, key=events.index), stages)

    def test_prohibited_setup_paths_fail_and_restore_targets(self):
        for prohibited in ("train", "forward", "step"):
            with self.subTest(prohibited=prohibited):
                api = fake_api([], prohibited=prohibited)
                original = api.Trainer.train
                with self.assertRaisesRegex(RuntimeError, "capacity setup forbids"):
                    driver.setup_capacity(api, draft_spec(), lambda _: None)
                self.assertIs(api.Trainer.train, original)

    def test_backward_grad_and_weight_publication_denied(self):
        api = fake_api([])
        with driver.no_training(api):
            for call in (api.torch.Tensor().backward, api.torch.autograd.backward,
                         api.torch.autograd.grad, api.torch.save):
                with self.assertRaisesRegex(RuntimeError, "capacity setup forbids"):
                    call()

    def test_setup_failure_at_check_does_not_return_retained_objects(self):
        def check(stage):
            if stage == "before_model_setup":
                raise TimeoutError("late setup")
        with self.assertRaises(TimeoutError):
            driver.setup_capacity(fake_api([]), draft_spec(), check)

    def test_invalid_profile_contract_rejected(self):
        for key, value in {"build_only": False, "batch_size": 32, "device": "cpu", "source": "foreign.parquet"}.items():
            spec = draft_spec()
            setattr(spec, key, value)
            with self.subTest(key=key), self.assertRaises(RuntimeError):
                driver.setup_capacity(fake_api([]), spec, lambda _: None)

    def test_candidate_cannot_be_changed_after_failure(self):
        spec = draft_spec()
        spec.budget.max_peak_bytes += 8192
        with self.assertRaisesRegex(RuntimeError, "profile budget"):
            driver.setup_capacity(fake_api([]), spec, lambda _: None)

    def test_non_fp32_or_partial_batch_rejected(self):
        for attribute, value in (("dtype", "float16"), ("shape", (32, 80, 60))):
            api = fake_api([])
            setattr(api.torch.Tensor, attribute, value)
            with self.subTest(attribute=attribute), self.assertRaises(RuntimeError):
                driver.setup_capacity(api, draft_spec(), lambda _: None)


class LayeredTests(unittest.TestCase):
    def execute(self, *, native=None, **kwargs):
        native = native or Fake(code=None)
        api = Job(native, **kwargs)
        constraint = limits.Layered(api, owner_pid=100)
        result = supervisor.monitor(native, IDENTITY, cap=100, deadline=10,
            acknowledge=lambda _: setattr(native, "code", 0), clock=lambda: 1,
            pause=lambda _: None, limits=constraint)
        return result, api, native

    def test_windows_x64_layout_and_payload_offsets(self):
        limits.validate_layout()
        data: Any = limits.Extended()
        data.basic.flags = limits.JOB_FLAGS
        data.process_limit = limits.CANDIDATE.private_commit_limit_bytes
        raw = bytes(data)
        self.assertEqual(int.from_bytes(raw[16:20], "little"), limits.JOB_FLAGS)
        self.assertEqual(int.from_bytes(raw[112:120], "little"), 2952790016)

    def test_readback_before_ack_and_final_counts_before_close(self):
        result, api, native = self.execute()
        self.assertTrue(result["measurement_gate_passed"])
        self.assertTrue(api.closed and native.closed)
        self.assertLess(api.calls.index("query_job"), api.calls.index("assign"))
        self.assertLess(api.calls.index("query_ws"), api.calls.index("close_job"))
        record = result["layered_constraints"]
        self.assertEqual(record["final"]["counts"], {"total": 1, "active": 0, "terminated": 0})
        self.assertEqual(record["private_peak_bytes"], 50)
        self.assertEqual(record["job_process_commit_peak_bytes"], 40)
        self.assertEqual(record["job_commit_peak_bytes"], 60)
        self.assertFalse(result["success_seal_allowed"])

    def test_external_job_never_modified_or_released(self):
        result, api, _ = self.execute(external=True)
        self.assertFalse(result["acknowledged"])
        self.assertNotIn("create", api.calls)
        self.assertFalse(result["measurement_gate_passed"])

    def test_each_configuration_api_failure_prevents_ack(self):
        for operation in ("in_job", "private_memory", "create", "set_job", "query_job",
                          "assign", "accounting", "set_ws", "query_ws"):
            with self.subTest(operation=operation):
                result, _, native = self.execute(fail=operation)
                self.assertFalse(result["acknowledged"])
                self.assertFalse(result["measurement_gate_passed"])
                self.assertTrue(native.closed)

    def test_wrong_k_ws_or_breakaway_readback_prevents_ack(self):
        for overrides in ({"job": {"process_limit": 2952790017}}, {"job": {"flags": 0x800}},
                          {"job": {"active_limit": 2}}, {"ws": {"maximum": 2684354561}},
                          {"ws": {"flags": 10}}, {"ws": {"maximum": 2684354560.0}}):
            with self.subTest(overrides=overrides):
                result, _, _ = self.execute(overrides=overrides)
                self.assertFalse(result["acknowledged"])

    def test_final_private_or_job_commit_excess_is_separate_from_rss(self):
        for overrides in ({"final_private": 2952790017}, {"job_commit_peak": 2952790017}):
            result, _, _ = self.execute(overrides=overrides)
            self.assertEqual(result["overshoot_bytes"], 0)
            self.assertFalse(result["measurement_gate_passed"])

    def test_final_commit_unknown_and_count_violation_reject_measurement(self):
        for overrides in ({"final_private": None}, {"final_private": 20},
                          {"terminated": 1}, {"total": 2}, {"total": True}):
            result, _, _ = self.execute(overrides=overrides)
            self.assertFalse(result["measurement_gate_passed"])
            self.assertFalse(result["success_seal_allowed"])


    def test_each_domain_invalid_at_initial_assigned_and_final(self):
        for domain in ("process_peak", "job_commit_peak"):
            for stage in ("initial", "assigned", "final"):
                for bad in (MISSING, None, True, -1, 2952790017, 1.0):
                    with self.subTest(domain=domain, stage=stage, bad=bad):
                        result, _, native = self.execute(overrides={"job_" + stage: {domain: bad}})
                        if stage == "final":
                            self.assertTrue(result["acknowledged"])
                        else:
                            self.assertFalse(result["acknowledged"])
                        self.assertFalse(result["measurement_gate_passed"])
                        self.assertFalse(result["success_seal_allowed"])
                        self.assertTrue(native.closed)

    def test_independent_history_regression_before_ack_and_after_exit(self):
        for domain in ("process_peak", "job_commit_peak"):
            for sequence, should_ack in (([9, 8, 8], False), ([0, 40, 39], True)):
                with self.subTest(domain=domain, sequence=sequence):
                    result, _, _ = self.execute(overrides={domain + "_sequence": sequence})
                    self.assertEqual(result["acknowledged"], should_ack)
                    self.assertFalse(result["measurement_gate_passed"])

    def test_asymmetric_sequences_record_exact_independent_values(self):
        result, _, _ = self.execute(overrides={
            "process_peak_sequence": [0, 40, 41], "job_commit_peak_sequence": [0, 60, 63]})
        self.assertTrue(result["measurement_gate_passed"])
        record = result["layered_constraints"]
        self.assertEqual(record["configuration"]["job_before_assign"]["process_peak"], 0)
        self.assertEqual(record["configuration"]["job_before_assign"]["job_commit_peak"], 0)
        self.assertEqual(record["job_process_commit_peak_bytes"], 41)
        self.assertEqual(record["job_commit_peak_bytes"], 63)
        self.assertEqual(record["private_peak_bytes"], 50)
        self.assertEqual(record["final"]["job"]["process_peak"], 41)
        self.assertEqual(record["final"]["job"]["job_commit_peak"], 63)

    def test_zero_and_exact_K_are_legal_per_domain(self):
        for peaks in ((0, 0), (2952790016, 60), (40, 2952790016)):
            with self.subTest(peaks=peaks):
                result, _, _ = self.execute(overrides={"process_peak": peaks[0], "job_commit_peak": peaks[1]})
                self.assertTrue(result["measurement_gate_passed"])


if __name__ == "__main__":
    unittest.main()
