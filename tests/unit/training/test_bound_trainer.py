"""Synthetic CPU epochs: actual Trainer paths, no active data or real weights."""
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from typing import Any, cast
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from criterion.emd_loss import EMDLoss
from training.bound_supervision import BindingIdentity, BoundBatch, BoundSupervision, EpochPlan
from training.trainer import Trainer


class TinyModel(nn.Module):
    calls: torch.Tensor

    def __init__(self):
        super().__init__()
        self.bias = nn.Parameter(torch.tensor(0.))
        self.register_buffer("calls", torch.tensor(0))

    def forward(self, x):
        if self.training:
            self.calls += 1
        classes = [[35, 30, 25, 20], [5, 10, 15, 20], [20, 30, 25, 35]][int(self.calls) - 1]
        out = torch.full((len(x), 52), -4.) + self.bias
        return out.scatter(1, torch.tensor(classes[:len(x)]).view(-1, 1), 4.)


def make_identity(role):
    return BindingIdentity(role, role + "-spec", role + "-bundle", role + "-generation", "relative-F80")


def make_batch(role):
    return BoundBatch((torch.zeros(4, 80, 2), torch.tensor([20, 25, 30, 35]),
                       torch.tensor([-.1, 0., .1, .2])), ("0", "1", "2", "3"),
                      ("2020-01-01",) * 4, make_identity(role))


class BoundTrainerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[3] / "tmp")
        self.addCleanup(self.temp.cleanup)
        self.config = {"run_log_dir": self.temp.name, "DEVICE": "cpu", "EPOCHS": 3,
                       "num_classes": 52, "BINS": np.linspace(-.38, .38, 51).tolist(),
                       "EARLY_STOP_METRIC": "rank_ic", "EARLY_STOP_MODE": "max", "SEED": 42,
                       "LEARNING_RATE": .0012, "scheduler": "CosineWarmup",
                       "CNNTransformerConfig": {"featurenum": 80, "seq_len": 2}}
        self.train_batches = [make_batch("training")]
        self.val_batches = [make_batch("validation")]
        self.bound = BoundSupervision(make_identity("training"), make_identity("validation"),
                                      self.plan, lambda role, epoch: f"end-{role}-{epoch}")

    def plan(self, role, epoch):
        b = make_batch(role)
        return EpochPlan(b.identity, epoch, b.sample_ids, b.label_dates,
                         f"start-{role}-{epoch}", f"end-{role}-{epoch}")

    def trainer(self, **kwargs):
        torch.manual_seed(42)
        model = TinyModel()
        optimizer = torch.optim.AdamW(model.parameters(), lr=.0012)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda epoch: min((epoch + 1) / 3, 1.))
        with patch("torch.cuda.is_available", side_effect=AssertionError("GPU probe forbidden")):
            return Trainer(model, self.config, cast(Any, self.train_batches), cast(Any, self.val_batches),
                           EMDLoss(num_classes=52), optimizer, scheduler,
                           bound_supervision=kwargs.get("bound", self.bound))

    def test_saves_maximum_rankic_not_minimum_loss_or_last_epoch(self):
        trainer = self.trainer()
        trainer.train()
        saved = torch.load(Path(self.temp.name) / "best_model.pth", weights_only=True)
        self.assertEqual(saved["epoch"], 1)
        self.assertEqual(trainer.best_selected_epoch, 1)
        self.assertEqual(int(cast(TinyModel, trainer.model).calls), 2)
        self.assertEqual(int(np.argmin(trainer.val_losses)), 2)
        self.assertTrue(trainer.bound_completed)
        meta = saved["config"]["bound_supervision"]
        self.assertEqual(meta["global_step"], 2)
        self.assertEqual(meta["train_receipt"]["count"], 4)
        self.assertEqual(meta["val_receipt"]["status"], "completed")
        self.assertEqual(meta["val_receipt"]["identity"]["role"], "validation")
        self.assertEqual(meta["rank_ic"]["rank_ic"], 1.)
        assert trainer.scheduler is not None and trainer.optimizer is not None
        self.assertEqual(trainer.scheduler.last_epoch, 3)
        self.assertAlmostEqual(trainer.optimizer.param_groups[0]["lr"], .0012)

    def test_all_negative_epochs_can_select_the_largest_rankic(self):
        trainer = self.trainer()
        forward = trainer.model.forward

        def negative_rank_logits(x):
            if trainer.model.training:
                return forward(x)
            classes = [[35, 30, 25, 20], [30, 35, 20, 25], [35, 25, 30, 20]][int(cast(TinyModel, trainer.model).calls) - 1]
            return torch.full((len(x), 52), -4.).scatter(1, torch.tensor(classes).view(-1, 1), 4.)

        with patch.object(trainer.model, "forward", side_effect=negative_rank_logits):
            trainer.train()
        self.assertTrue(all(r["rank_ic"] < 0 for r in trainer.bound_rank_ics))
        self.assertEqual(trainer.best_selected_epoch, 1)
        self.assertAlmostEqual(trainer.bound_rank_ics[1]["rank_ic"], -.6)

    def test_optimizer_failure_and_keyboardinterrupt_never_confirm_batch(self):
        for error in (RuntimeError("step failed"), KeyboardInterrupt()):
            trainer = self.trainer()
            with patch.object(trainer.optimizer, "step", side_effect=error):
                with self.assertRaises(type(error)):
                    trainer.train()
            self.assertFalse(trainer.bound_completed)
            self.assertEqual(trainer.global_step, 0)
            receipt = trainer.bound_receipts[-1]
            self.assertEqual(receipt["status"], "partial")
            self.assertEqual(receipt["count"], 0)
            self.assertEqual(receipt["missing_count"], 4)
            self.assertFalse((Path(self.temp.name) / "best_model.pth").exists())

    def test_validation_forward_failure_keeps_training_receipt_only_completed(self):
        trainer = self.trainer()
        forward = trainer.model.forward

        def fail_validation(x):
            if not trainer.model.training:
                raise KeyboardInterrupt()
            return forward(x)

        with patch.object(trainer.model, "forward", side_effect=fail_validation):
            with self.assertRaises(KeyboardInterrupt):
                trainer.train()
        self.assertEqual([r["status"] for r in trainer.bound_receipts], ["completed", "partial"])
        self.assertEqual([r["count"] for r in trainer.bound_receipts], [4, 0])
        self.assertFalse(trainer.bound_completed)

    def test_validation_metric_failure_unknown_rng_and_omission_never_select(self):
        for problem in ("constant", "rng", "missing", "wrong_identity", "wrong_dates"):
            with self.subTest(problem=problem):
                trainer = self.trainer()
                b = self.val_batches[0]
                if problem == "constant":
                    trainer.val_loader = cast(Any, [replace(b, payload=(*b.payload[:2], torch.zeros(4)))])
                elif problem == "rng":
                    trainer.bound_supervision = replace(self.bound, rng_end_provider=lambda role, epoch: None)
                elif problem == "missing":
                    trainer.val_loader = cast(Any, [])
                elif problem == "wrong_identity":
                    trainer.val_loader = cast(Any, [make_batch("training")])
                else:
                    trainer.val_loader = cast(Any, [replace(b, label_dates=("2020-01-02",) * 4)])
                with self.assertRaises(ValueError):
                    trainer.train()
                self.assertFalse(trainer.bound_completed)
                self.assertNotEqual(trainer.bound_receipts[-1]["status"], "completed")
                self.assertFalse((Path(self.temp.name) / "best_model.pth").exists())

    def test_bound_rejects_wrong_modes_centers_and_flags(self):
        for key, value in (("EARLY_STOP_MODE", "min"), ("SEED", 43), ("DUAL_HEAD", True),
                           ("PURE_REG", True), ("GATE_HEAD", True), ("SAMPLE_WEIGHT", True),
                           ("CENTERS", [0.] * 52), ("num_classes", 51)):
            old = self.config.copy()
            self.config[key] = value
            with self.assertRaises(ValueError):
                self.trainer()
            self.config = old

    def test_configured_feature_and_sequence_shape_checked_before_step(self):
        for shape in ((4, 79, 2), (4, 80, 3)):
            trainer = self.trainer()
            b = self.train_batches[0]
            trainer.train_loader = cast(Any, [replace(b, payload=(torch.zeros(shape), *b.payload[1:]))])
            with self.assertRaisesRegex(ValueError, "feature/sequence shape"):
                trainer.train()
            self.assertEqual(trainer.global_step, 0)
            self.assertEqual(trainer.bound_receipts[-1]["count"], 0)

    def test_default_legacy_still_selects_minimum_loss(self):
        config = {k: v for k, v in self.config.items() if not k.startswith("EARLY_STOP_")}
        model = TinyModel()
        optimizer = torch.optim.AdamW(model.parameters(), lr=.0012)
        payload = make_batch("training").payload
        loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(*payload), batch_size=4)
        with patch("torch.cuda.is_available", return_value=False):
            trainer = Trainer(model, config, loader, loader, EMDLoss(num_classes=52), optimizer)
        with patch.object(trainer, "print_confusion_matrix"):
            trainer.train()
        saved = torch.load(Path(self.temp.name) / "best_model.pth", weights_only=True)
        self.assertEqual(saved["epoch"], 2)
        self.assertEqual(len(trainer.get_training_history()), 4)
        self.assertEqual(trainer.bound_receipts, [])
        self.assertNotIn("bound_supervision", saved["config"])

    def test_actual_loader_order_and_cross_batch_daily_rankic(self):
        class OnePassLoader:
            def __init__(self, batches):
                self.batches = batches
                self.iterations = 0

            def __iter__(self):
                self.iterations += 1
                if self.iterations > 1:
                    raise AssertionError("a second sampler/iterator was used")
                yield from self.batches

        b = make_batch("validation")
        parts = [replace(b, payload=tuple(t[sl] for t in b.payload),
                         sample_ids=b.sample_ids[sl], label_dates=b.label_dates[sl])
                 for sl in (slice(2, 4), slice(0, 2))]
        trainer = self.trainer()
        trainer.train_epoch(0)
        loader = OnePassLoader(parts)
        trainer.val_loader = cast(Any, loader)
        calls = 0

        def logits_for_ids(x):
            nonlocal calls
            # Deliberately cross batch values to prove one daily section, not batch IC averaging.
            values = [30, 35] if calls == 0 else [20, 25]
            calls += 1
            return torch.full((len(x), 52), -4.).scatter(1, torch.tensor(values).view(-1, 1), 4.)

        with patch.object(trainer.model, "forward", side_effect=logits_for_ids):
            result = trainer.validate_epoch()
        self.assertEqual(loader.iterations, 1)
        self.assertEqual(result["rank_ic"]["rank_ic"], 1.)
        self.assertEqual(result["rank_ic"]["valid_dates"], 1)
        self.assertEqual([b["count"] for b in trainer.bound_receipts[-1]["batches"]], [2, 2])

    def test_real_random_cnn_tuple_classification_step_receipts_checkpoint(self):
        from models.cnn_transformer.config import ModelConfig
        from models.cnn_transformer.model import CNNTransformer

        torch.manual_seed(42)
        cfg = ModelConfig(featurenum=80, seq_len=60, num_classes=52, d_model=8, nhead=2,
                          cnn_out_channels=8, cnn_kernel_sizes=[1], num_encoder_layers=1,
                          dropout_rate=0., gate_head=False)
        model = CNNTransformer(cfg)
        regression_before = {k: v.detach().clone() for k, v in model.fc_reg.named_parameters()}
        config = dict(self.config, EPOCHS=1, DUAL_HEAD=False, PURE_REG=False,
                      GATE_HEAD=False, SAMPLE_WEIGHT=False,
                      CNNTransformerConfig={"featurenum": 80, "seq_len": 60})
        batches = [replace(make_batch(role), payload=(torch.randn(4, 80, 60),
                   *make_batch(role).payload[1:])) for role in ("training", "validation")]
        loaders = [torch.utils.data.DataLoader(cast(Any, [b]), batch_size=None, num_workers=0) for b in batches]
        optimizer = torch.optim.AdamW(model.parameters(), lr=.0012)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda epoch: min((epoch + 1) / 3, 1.))
        observed = []
        steps = []
        model.register_forward_hook(lambda _m, _args, output: observed.append(
            (type(output), tuple(tuple(t.shape) for t in output))))
        optimizer.register_step_post_hook(lambda *_args: steps.append(1))
        with patch("torch.cuda.is_available", side_effect=AssertionError("GPU probe forbidden")):
            trainer = Trainer(model, config, loaders[0], loaders[1], EMDLoss(num_classes=52),
                              optimizer, scheduler, bound_supervision=self.bound)
        trainer.train()
        self.assertEqual(observed, [(tuple, ((4, 52), (4,)))] * 2)
        self.assertEqual(len(steps), 1)
        self.assertEqual(trainer.global_step, 1)
        self.assertTrue(trainer.bound_completed)
        self.assertEqual([r["count"] for r in trainer.bound_receipts], [4, 4])
        self.assertEqual([r["status"] for r in trainer.bound_receipts], ["completed", "completed"])
        saved = torch.load(Path(self.temp.name) / "best_model.pth", weights_only=True)
        self.assertEqual(saved["epoch"], 0)
        self.assertEqual(saved["config"]["bound_supervision"]["global_step"], 1)
        for name, parameter in model.fc_reg.named_parameters():
            self.assertIsNone(parameter.grad)
            self.assertTrue(torch.equal(parameter, regression_before[name]))

    def test_three_tuple_ignores_auxiliary_outputs_for_classification(self):
        self.config["EPOCHS"] = 1
        trainer = self.trainer()
        forward = trainer.model.forward

        def triple_output(x):
            return forward(x), torch.full((len(x),), float("nan")), torch.full((len(x),), float("nan"))

        with patch.object(trainer.model, "forward", side_effect=triple_output):
            trainer.train()
        self.assertTrue(trainer.bound_completed)
        self.assertEqual(trainer.global_step, 1)
        self.assertTrue((Path(self.temp.name) / "best_model.pth").exists())

    def test_malformed_classification_logits_rejected_before_step(self):
        for output in (torch.zeros(4, 51), (torch.zeros(4, 51), torch.zeros(4)),
                       (torch.zeros(3, 52), torch.zeros(4), torch.zeros(4)),
                       ("invalid", torch.zeros(4))):
            trainer = self.trainer()
            with patch.object(trainer.model, "forward", return_value=output):
                with self.assertRaisesRegex(ValueError, "logits tensor"):
                    trainer.train()
            self.assertEqual(trainer.global_step, 0)
            self.assertEqual(trainer.bound_receipts[-1]["count"], 0)
            self.assertEqual(trainer.bound_receipts[-1]["status"], "partial")
            self.assertFalse((Path(self.temp.name) / "best_model.pth").exists())
