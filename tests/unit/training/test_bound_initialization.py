"""Explicit fresh initialization owns both live roles through actual training."""
from __future__ import annotations

import hashlib
import json
import logging
import os
import tempfile
import unittest
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from data.bound_loader import MetadataSamples
from data.schema import APPROVED_RAW_FEATURES
from training.bound_initialization import (
    BoundRunSpec,
    DeviceObserver,
    InitializationBudget,
    PhaseLedger,
    execute_bound_initialization,
    validate_execution_device,
)


def mini_spec(root: Path, *, build_only=False) -> BoundRunSpec:
    source = root/"fixture.parquet"
    days = pd.bdate_range("2019-10-10","2020-12-31")
    frames = []
    for c,rate in enumerate((.001,-.0005,.002)):
        selected = days if c < 2 else days[((days >= "2020-05-14") & (days <= "2020-06-30"))
                                         | (days >= "2020-11-16")]
        t = np.arange(len(selected))
        raw: dict[str,Any] = {name:.2+c*.2+.02*np.sin(t/5) for name in APPROVED_RAW_FEATURES}
        raw.update(code=[f"C{c}"]*len(t),kline_time=selected,is_trading=[True]*len(t))
        raw["open"] = 10*np.exp(rate*t+.001*np.sin(t/7))
        raw["close"] = raw["open"]
        frames.append(pd.DataFrame(raw))
    pq.write_table(pa.Table.from_pandas(pd.concat(frames,ignore_index=True),preserve_index=False),
                   source,row_group_size=73)
    return BoundRunSpec(str(source),str(root/"output"),"2020-01-01","2020-06-30","2020-07-01","2020-12-31",
        InitializationBudget(64*1024**2,1024**3,64*1024**2,training_reserve_bytes=64*1024**2),
        batch_size=32,epochs=2,build_only=build_only,
        model=(("d_model",8),("nhead",2),("cnn_out_channels",8),("cnn_kernel_sizes",(1,)),
               ("num_encoder_layers",1),("dropout_rate",0.)))


class BoundInitializationContractTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.temp = tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[3]/"tmp")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.addCleanup(self.close_logs)

    def close_logs(self):
        for handler in logging.root.handlers[:]:
            logging.root.removeHandler(handler)
            handler.close()

    def cuda_spec(self):
        spec = mini_spec(self.root)
        return replace(spec,device="cuda:1",cublas_workspace_config=":4096:8",
            budget=replace(spec.budget,gpu_max_reserved_peak_bytes=4096,gpu_min_free_bytes=1024))

    def test_unavailable_cuda_fails_before_any_build_without_fallback(self):
        spec = self.cuda_spec()
        with patch.dict(os.environ,{"CUBLAS_WORKSPACE_CONFIG":":4096:8"}), \
                patch("torch.cuda.is_initialized",return_value=False), \
                patch("torch.cuda.is_available",return_value=False), \
                patch("training.bound_initialization._build_role") as build:
            with self.assertRaisesRegex(ValueError,"unavailable"):
                execute_bound_initialization(spec)
        build.assert_not_called()
        self.assertEqual(self.failure_report(spec)["logical_io_bytes"],0)

    def test_bad_ordinal_or_existing_context_never_selects_another_device(self):
        spec = self.cuda_spec()
        with patch.dict(os.environ,{"CUBLAS_WORKSPACE_CONFIG":":4096:8"}), \
                patch("torch.cuda.is_initialized",return_value=False), \
                patch("torch.cuda.is_available",return_value=True), \
                patch("torch.cuda.device_count",return_value=1), \
                patch("torch.cuda.set_device") as select:
            with self.assertRaisesRegex(ValueError,"ordinal"):
                validate_execution_device(spec)
            select.assert_not_called()
        with patch("torch.cuda.is_initialized",return_value=True),patch("torch.cuda.is_available") as available:
            with self.assertRaisesRegex(ValueError,"fresh CUDA"):
                validate_execution_device(spec)
            available.assert_not_called()

    def test_workspace_conflict_rejects_before_context_or_availability(self):
        spec = self.cuda_spec()
        with patch.dict(os.environ,{"CUBLAS_WORKSPACE_CONFIG":":16:8"}), \
                patch("torch.cuda.is_initialized",return_value=False), \
                patch("torch.cuda.is_available") as available:
            with self.assertRaisesRegex(ValueError,"CUBLAS"):
                validate_execution_device(spec)
            available.assert_not_called()

    def test_mocked_cuda_observation_records_distinct_metrics_and_enforces_limits(self):
        spec = self.cuda_spec()
        ledger = PhaseLedger(spec,str(self.root))
        observer = DeviceObserver(ledger,{"device":"cuda:1","ordinal":1})
        with patch("torch.cuda.synchronize") as sync,patch("torch.cuda.mem_get_info",return_value=(2048,8192)), \
                patch("torch.cuda.memory_allocated",return_value=100),patch("torch.cuda.memory_reserved",return_value=300), \
                patch("torch.cuda.max_memory_allocated",return_value=200),patch("torch.cuda.max_memory_reserved",return_value=400):
            observer.observe("mock_boundary")
            record = ledger.report["device_observations"][-1]
            self.assertEqual([record[k] for k in ("allocated_bytes","reserved_bytes","peak_allocated_bytes","peak_reserved_bytes")],
                             [100,300,200,400])
            sync.assert_called_once_with(1)
            with patch("torch.cuda.max_memory_reserved",return_value=5000):
                with self.assertRaisesRegex(ValueError,"GPU reserved"):
                    observer.observe("mock_budget_exceeded")
            with patch("torch.cuda.mem_get_info",return_value=(512,8192)):
                with self.assertRaisesRegex(ValueError,"GPU reserved"):
                    observer.observe("mock_free_below_minimum")
        self.assertFalse(ledger.report["completed"])
        self.assertEqual(ledger.report["device_observations"][-1]["status"],"partial")

    def test_mocked_sync_failure_retains_unknown_metrics_and_partial_phase(self):
        spec = self.cuda_spec()
        ledger = PhaseLedger(spec,str(self.root))
        ledger.device_observer = DeviceObserver(ledger,{"device":"cuda:1","ordinal":1})
        with patch("torch.cuda.synchronize",side_effect=RuntimeError("injected sync error")):
            with self.assertRaisesRegex(RuntimeError,"injected sync error"),ledger.phase("closure"):
                pass
        observation = ledger.report["device_observations"][-1]
        self.assertEqual(observation["status"],"partial")
        self.assertEqual(observation["allocated_bytes"],"UNKNOWN")
        self.assertEqual(ledger.report["phases"][-1]["status"],"partial")
        self.assertFalse(ledger.report["completed"])

    def test_mocked_cuda_initialization_sets_strict_policy_before_context(self):
        spec = self.cuda_spec()
        ledger = PhaseLedger(spec,str(self.root))
        with ExitStack() as stack:
            stack.enter_context(patch.dict(os.environ,{"CUBLAS_WORKSPACE_CONFIG":":4096:8"}))
            for backend,key in ((torch.backends.cudnn,"benchmark"),(torch.backends.cudnn,"deterministic"),
                                (torch.backends.cudnn,"allow_tf32"),(torch.backends.cuda.matmul,"allow_tf32")):
                stack.callback(setattr,backend,key,getattr(backend,key))
            algorithms = stack.enter_context(patch("torch.use_deterministic_algorithms"))
            stack.enter_context(patch("torch.cuda.is_initialized",return_value=False))
            stack.enter_context(patch("torch.cuda.is_available",return_value=True))
            stack.enter_context(patch("torch.cuda.device_count",return_value=2))
            def context(index):
                self.assertEqual(index,1)
                self.assertEqual(os.environ["CUBLAS_WORKSPACE_CONFIG"],":4096:8")
                self.assertFalse(torch.backends.cudnn.benchmark)
                self.assertTrue(torch.backends.cudnn.deterministic)
                self.assertFalse(torch.backends.cuda.matmul.allow_tf32)
                algorithms.assert_called_once_with(True,warn_only=False)
            selected = stack.enter_context(patch("torch.cuda.set_device",side_effect=context))
            stack.enter_context(patch("torch.cuda.get_device_properties",return_value=SimpleNamespace(name="MOCK",total_memory=8192)))
            seed = stack.enter_context(patch("torch.cuda.manual_seed"))
            stack.enter_context(patch("torch.cuda.reset_peak_memory_stats"))
            stack.enter_context(patch("torch.cuda.get_rng_state",return_value=torch.tensor([1,2],dtype=torch.uint8)))
            observer = DeviceObserver(ledger,validate_execution_device(spec))
            with patch.object(observer,"observe"):
                observer.initialize()
            selected.assert_called_once_with(1)
            seed.assert_called_once_with(42)
            self.assertEqual(set(observer.metadata["rng_at_context"]),{"cpu","cuda:1"})

    def test_directory_restore_and_unknown_role_input_rejected(self):
        budget = InitializationBudget(64*1024**2,1024**3,64*1024**2)
        with self.assertRaisesRegex(ValueError,"source file"):
            BoundRunSpec(str(self.root),str(self.root/"out"),"2020-01-01","2020-06-30",
                         "2020-07-01","2020-12-31",budget)
        with self.assertRaises(ValueError):
            BoundRunSpec.from_mapping({"resume_generation":str(self.root)})

    def test_actual_two_epoch_execution_and_one_public_config_save(self):
        from log_manager import LoggerManager
        spec = mini_spec(self.root)
        save = LoggerManager.save_config
        calls = []
        def observed(manager,config=None):
            calls.append(config)
            return save(manager,config)
        with patch.object(LoggerManager,"save_config",observed):
            result = execute_bound_initialization(spec)
        self.assertEqual(len(calls),1)
        self.assertEqual(result.status,"completed")
        assert result.trainer is not None
        self.assertEqual(len(result.trainer.bound_receipts),4)
        self.assertTrue(all(r["status"]=="completed" for r in result.trainer.bound_receipts))
        self.assertGreaterEqual(result.trainer.global_step,2)
        adapter = result.held.train_loader.dataset
        assert isinstance(adapter,MetadataSamples)
        self.assertIs(adapter.bound_dataset,result.held.train_dataset)
        report = json.loads((Path(result.held.logger_manager.run_log_dir)/"bound_initialization.json").read_text())
        self.assertTrue(report["completed"])
        self.assertEqual(report["native_exit"],"UNKNOWN: external held supervisor only")
        self.assertTrue(all(p["native_exit"]=="UNKNOWN" for p in report["phases"]))
        self.assertEqual(calls[0]["DEVICE"],"cpu")
        self.assertEqual(report["device"],{"device":"cpu","cuda_initialized_by_entry":False})
        self.assertEqual(report["device_observations"],[])
        model_phase, = (p for p in report["phases"] if p["name"] == "model")
        reference = torch.Generator(device="cpu").manual_seed(42).get_state().numpy().tobytes()
        self.assertEqual(model_phase["rng_before_model"]["cpu"],hashlib.sha256(reference).hexdigest())

    def test_build_only_never_initializes_model_or_optimizer(self):
        with patch("training.bound_initialization.build_model",side_effect=AssertionError("model forbidden")):
            result = execute_bound_initialization(mini_spec(self.root,build_only=True))
        self.assertEqual(result.status,"build_only")
        self.assertIsNone(result.trainer)
        self.assertFalse(result.held.ledger.report["completed"])
        self.assertTrue((Path(result.held.logger_manager.run_log_dir)/"config.json").is_file())

    def test_source_budget_failure_precedes_wide_decode_and_stays_partial(self):
        spec = mini_spec(self.root)
        spec = replace(spec,budget=replace(spec.budget,max_logical_io_bytes=1))
        with patch("training.bound_initialization.build_private_training_generation",
                   side_effect=AssertionError("wide decode forbidden")) as build:
            with self.assertRaises(ValueError):
                execute_bound_initialization(spec)
        build.assert_not_called()
        report = self.failure_report(spec)
        self.assertEqual(report["phases"][-1]["status"],"partial")

    def failure_report(self,spec):
        path, = Path(spec.output_root).glob("run_*/bound_initialization.json")
        report = json.loads(path.read_text())
        self.assertEqual(report["status"],"partial")
        self.assertFalse(report["completed"])
        return report

    def test_training_interrupt_propagates_and_cannot_publish_completion(self):
        spec = mini_spec(self.root)
        with patch("training.bound_initialization.Trainer.train",side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                execute_bound_initialization(spec)
        report = self.failure_report(spec)
        phase = report["phases"][-1]
        self.assertEqual(phase["name"],"training")
        self.assertEqual(phase["error"],"KeyboardInterrupt")
        self.assertFalse(phase["bound_completed"])

    def test_checkpoint_reservation_failure_never_starts_trainer(self):
        spec = mini_spec(self.root)
        spec = replace(spec,budget=replace(spec.budget,checkpoint_reserve_bytes=1))
        with patch("training.bound_initialization.Trainer") as trainer:
            with self.assertRaisesRegex(ValueError,"checkpoint reservation"):
                execute_bound_initialization(spec)
        trainer.assert_not_called()
        self.assertEqual(self.failure_report(spec)["phases"][-1]["name"],"model")

    def test_memory_artifact_and_deadline_guards_mark_phase_partial(self):
        spec = mini_spec(self.root)
        for field in ("max_peak_bytes","max_artifact_bytes","max_seconds"):
            with self.subTest(field=field):
                folder = self.root/field
                folder.mkdir()
                limited = replace(spec,budget=replace(spec.budget,**{field:1}))
                ledger = PhaseLedger(limited,str(folder))
                if field == "max_seconds":
                    ledger.started -= 2
                with self.assertRaises((ValueError,TimeoutError)),ledger.phase("guard"):
                    self.fail("budget failed to reject before body")
                self.assertFalse(ledger.report["completed"])
                self.assertEqual(ledger.report["phases"][-1]["status"],"partial")

    def test_explicit_device_syntax_and_cuda_budget_are_required_without_probe(self):
        spec = mini_spec(self.root)
        self.assertEqual(spec.device,"cpu")
        with patch("torch.cuda.is_available",side_effect=AssertionError("probe forbidden")):
            for device in ("auto","cuda","cuda:-1","cuda:00","CPU",None):
                with self.subTest(device=device),self.assertRaises(ValueError):
                    replace(spec,device=device)
            with self.assertRaisesRegex(ValueError,"GPU budgets"):
                replace(spec,device="cuda:0",cublas_workspace_config=":4096:8")

    def test_cpu_device_validation_does_not_touch_cuda(self):
        from training.bound_initialization import validate_execution_device
        spec = mini_spec(self.root)
        with patch("torch.cuda.is_available",side_effect=AssertionError("CUDA availability forbidden")), \
                patch("torch.cuda.is_initialized",side_effect=AssertionError("CUDA state forbidden")), \
                patch("torch.cuda.init",side_effect=AssertionError("CUDA init forbidden")):
            self.assertEqual(validate_execution_device(spec),{"device":"cpu","cuda_initialized_by_entry":False})


if __name__ == "__main__":
    unittest.main()
