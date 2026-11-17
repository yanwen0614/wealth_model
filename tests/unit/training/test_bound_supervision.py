"""CPU tensor checks for bound metadata, RankIC and consumption evidence."""
import unittest
from dataclasses import replace

import numpy as np
import torch

from training.bound_supervision import (
    BindingIdentity,
    BoundBatch,
    BoundSupervision,
    ConsumptionReceipt,
    EpochPlan,
    class_centers,
    daily_rank_ic,
    expected_return,
)


def identity(role="training"):
    return BindingIdentity(role, role + "-spec", role + "-bundle", role + "-generation", "relative-F80")


def batch(role="training", ids=("a", "b"), dates=("2020-01-01", "2020-01-01")):
    return BoundBatch((torch.zeros(len(ids), 80, 2), torch.zeros(len(ids), dtype=torch.long),
                       torch.linspace(-.1, .1, len(ids))), ids, dates, identity(role))


def plan(role="training", epoch=0):
    return EpochPlan(identity(role), epoch, ("a", "b"),
                     ("2020-01-01", "2020-01-01"), "start", "end")


class RankICTests(unittest.TestCase):
    def test_centers_and_expected_softmax_not_argmax(self):
        centers = class_centers(np.linspace(-.38, .38, 51), 52)
        self.assertEqual(len(centers), 52)
        self.assertAlmostEqual(centers[0], -.3876)
        logits = torch.zeros(2, 52)
        logits[1, -1] = 1
        result = expected_return(logits, centers)
        self.assertGreater(result[1], result[0])
        self.assertAlmostEqual(result[1], float(logits[1].double().softmax(0) @ torch.tensor(centers, dtype=torch.float64)), places=10)
        for bad in ([0, 0], [0, float("inf")], [0, float("nan")]):
            with self.assertRaises(ValueError):
                class_centers(bad, 52)

    def test_daily_equal_weight_ties_exclusions_and_negative(self):
        result = daily_rank_ic([1, 1, 3, 4, 3, 2, 1, 8, 5, 5, 1, 2],
                               [2, 2, 3, 1, 2, 3, 4, 1, 1, 2, 1, 1],
                               tuple(["2020-01-01"] * 3 + ["2020-01-02"] * 4
                                     + ["2020-01-03"] + ["2020-01-04"] * 2
                                     + ["2020-01-05"] * 2))
        self.assertAlmostEqual(result["rank_ic"], 0.)
        self.assertEqual(result["valid_dates"], 2)
        self.assertEqual(result["too_small"], 1)
        self.assertEqual(result["constant_score"], 1)
        self.assertEqual(result["constant_target"], 1)
        self.assertEqual(daily_rank_ic([1, 2], [2, 1], ("2020-01-01",) * 2)["rank_ic"], -1.)

    def test_all_invalid_and_nonfinite_rejected(self):
        with self.assertRaises(ValueError):
            daily_rank_ic([1, 1], [1, 2], ("2020-01-01",) * 2)
        for bad in (float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                daily_rank_ic([1, bad], [1, 2], ("2020-01-01",) * 2)
            with self.assertRaises(ValueError):
                expected_return(torch.full((2, 52), bad), class_centers(np.linspace(-.38, .38, 51), 52))


class ReceiptTests(unittest.TestCase):
    def test_only_confirmed_batches_and_order_are_recorded(self):
        receipt = ConsumptionReceipt(plan())
        receipt.validate(batch())
        self.assertEqual(receipt.summary()["count"], 0)
        receipt.confirm(batch(), batch_index=0, global_step=7)
        receipt.finish("end")
        report = receipt.summary()
        self.assertEqual(report["status"], "completed")
        self.assertEqual(report["count"], 2)
        self.assertEqual(report["missing_count"], 0)
        self.assertEqual(report["batches"][0]["global_step"], 7)
        reverse = ConsumptionReceipt(plan())
        reverse.confirm(replace(batch(), sample_ids=("b", "a")), 0, 7)
        reverse.finish("end")
        self.assertNotEqual(report["order_sha256"], reverse.summary()["order_sha256"])

    def test_wrong_bindings_dates_shapes_and_clipped_returns_rejected(self):
        receipt = ConsumptionReceipt(plan())
        for bad in (batch("validation"), replace(batch(), label_dates=("2020-01-02",) * 2),
                    replace(batch(), sample_ids=("a", "unknown")),
                    replace(batch(), payload=(torch.zeros(2, 80), *batch().payload[1:])),
                    replace(batch(), payload=(*batch().payload[:2], torch.tensor([.6, .1])))):
            with self.assertRaises(ValueError):
                receipt.validate(bad)
        receipt.confirm(batch(), 0, 1)
        with self.assertRaises(ValueError):
            receipt.validate(batch())
        self.assertGreater(receipt.summary()["duplicate_attempts"], 0)

    def test_missing_or_unknown_rng_never_completed(self):
        receipt = ConsumptionReceipt(plan())
        with self.assertRaises(ValueError):
            receipt.finish("end")
        self.assertEqual(receipt.summary()["status"], "partial")
        receipt = ConsumptionReceipt(replace(plan(), loader_rng_start=None))
        receipt.confirm(batch(), 0, 1)
        with self.assertRaises(ValueError):
            receipt.finish("end")
        self.assertEqual(receipt.summary()["status"], "unknown")
        receipt = ConsumptionReceipt(plan())
        receipt.confirm(batch(), 0, 1)
        with self.assertRaises(ValueError):
            receipt.finish("wrong-end")
        self.assertNotEqual(receipt.summary()["status"], "completed")

    def test_immutable_protocol_and_role_separation(self):
        with self.assertRaises(ValueError):
            BoundSupervision(identity(), identity(), lambda role, epoch: plan(role, epoch), lambda role, epoch: "end")
        with self.assertRaises(ValueError):
            replace(plan(), sample_ids=("a", "a"))
        with self.assertRaises(ValueError):
            replace(batch(), label_dates=("not-date", "2020-01-01"))
        for field in ("spec_id", "bundle_id", "generation_id"):
            with self.assertRaises(ValueError):
                BoundSupervision(identity(), replace(identity("validation"), **{field: getattr(identity(), field)}),
                                 lambda role, epoch: plan(role, epoch), lambda role, epoch: "end")

    def test_nonfinite_payload_and_class_or_length_mismatch_rejected(self):
        receipt = ConsumptionReceipt(plan())
        b = batch()
        for payload in ((torch.full_like(b.payload[0], float("nan")), *b.payload[1:]),
                        (b.payload[0], torch.tensor([0, 52]), b.payload[2]),
                        (b.payload[0], torch.tensor([0., 1.]), b.payload[2]),
                        (b.payload[0], b.payload[1], torch.tensor([0., float("inf")])),
                        (b.payload[0], b.payload[1], torch.zeros(2, 1))):
            with self.assertRaises(ValueError):
                receipt.validate(replace(b, payload=payload))
