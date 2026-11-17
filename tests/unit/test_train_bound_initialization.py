"""The default train CLI remains outside the explicit bound initialization path."""
import unittest
from typing import Any, cast
from unittest.mock import patch

import torch

import train
from criterion.emd_loss import EMDLoss
from tests.unit.training import test_bound_trainer as bound_fixture
from training.trainer import Trainer


class TrainBoundInitializationTests(unittest.TestCase):
    def test_default_does_not_enter_bound_helper(self):
        args = train.parse_args([])
        self.assertFalse(args.bound_supervised_init)
        with patch("train.parse_args",return_value=args), \
                patch("train.set_all_seeds",side_effect=RuntimeError("legacy entry reached")):
            with self.assertRaisesRegex(RuntimeError,"legacy entry reached"):
                train.main()

    def test_explicit_bound_mode_needs_run_spec_and_rejects_legacy_overrides(self):
        for argv in (["--bound_supervised_init"],
                     ["--bound_supervised_init","--bound_run_spec","local.json","--epochs","2"],
                     ["--bound_run_spec","local.json"]):
            with self.subTest(argv=argv),self.assertRaises(SystemExit):
                train.parse_args(argv)
        with self.assertRaises(SystemExit):
            train.parse_args(["--bound_supervised_init","--bound_run_spec","local.json"],retail=True)

    def test_bound_failure_and_interrupt_escape_main_without_legacy_fallback(self):
        args = train.parse_args(["--bound_supervised_init","--bound_run_spec","local.json"])
        for failure in (RuntimeError("injected failure"),KeyboardInterrupt()):
            with self.subTest(failure=type(failure).__name__), \
                    patch("train.parse_args",return_value=args), \
                    patch("training.bound_initialization.read_run_spec",return_value=object()), \
                    patch("training.bound_initialization.execute_bound_initialization",side_effect=failure), \
                    patch("train.set_all_seeds") as legacy:
                with self.assertRaises(type(failure)):
                    train.main()
                legacy.assert_not_called()


class BoundDeviceConsumptionTests(unittest.TestCase):
    def trainer(self,observer):
        case = bound_fixture.BoundTrainerTests()
        case.setUp()
        self.addCleanup(case.doCleanups)
        model = bound_fixture.TinyModel()
        optimizer = torch.optim.AdamW(model.parameters(),lr=.0012)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer,lambda epoch:min((epoch+1)/3,1.))
        return Trainer(model,case.config,cast(Any,case.train_batches),cast(Any,case.val_batches),
                       EMDLoss(num_classes=52),optimizer,scheduler,
                       bound_supervision=case.bound,bound_device_observer=observer)

    def test_sync_failure_precedes_training_or_validation_receipt_confirmation(self):
        for boundary in ("backward","adam_step","validation"):
            with self.subTest(boundary=boundary):
                def observe(name,expected=boundary):
                    if name == expected:
                        torch.cuda.synchronize(0)
                trainer = self.trainer(observe)
                with patch("torch.cuda.synchronize",side_effect=RuntimeError("mock sync failed")):
                    with self.assertRaisesRegex(RuntimeError,"mock sync failed"):
                        trainer.train()
                self.assertFalse(trainer.bound_completed)
                receipt = trainer.bound_receipts[-1]
                self.assertEqual(receipt["status"],"partial")
                self.assertEqual(receipt["count"],0)
                self.assertEqual(trainer.global_step,1 if boundary == "validation" else 0)

    def test_explicit_bound_gpu_reload_maps_complete_payload_to_cpu(self):
        from training.checkpoint import load_model_state
        def observe(name):
            # CPU execution only: inject the GPU selector after all epoch work.
            if name == "before_best_reload":
                trainer.device = "cuda:0"
        trainer = self.trainer(observe)
        with patch("training.trainer.load_model_state",wraps=load_model_state) as load:
            trainer.train()
        self.assertTrue(trainer.bound_completed)
        self.assertEqual(load.call_args.kwargs["map_location"],"cpu")
        self.assertTrue(all(p.device.type == "cpu" for p in trainer.model.parameters()))

    def test_reload_or_save_observation_failure_never_completes_training(self):
        for boundary in ("after_checkpoint_save","after_best_reload"):
            with self.subTest(boundary=boundary):
                def observe(name,expected=boundary):
                    if name == expected:
                        raise RuntimeError("mock device boundary failed")
                trainer = self.trainer(observe)
                with self.assertRaisesRegex(RuntimeError,"mock device boundary failed"):
                    trainer.train()
                self.assertFalse(trainer.bound_completed)


if __name__ == "__main__":
    unittest.main()
