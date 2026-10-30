"""TDD: GateLoss — BCE loss for trading gate with pos_weight."""
import unittest

import torch

from criterion.gate_loss import GateLoss


class TestGateLoss(unittest.TestCase):
    def test_gate_loss_forward_returns_scalar(self):
        loss_fn = GateLoss(pos_weight=0.5)
        gate_pred = torch.sigmoid(torch.randn(8))
        gate_target = torch.randint(0, 2, (8,)).float()
        loss = loss_fn(gate_pred, gate_target)
        self.assertEqual(loss.dim(), 0)
        self.assertGreater(loss.item(), 0.0)

    def test_gate_loss_perfect_prediction_near_zero_loss(self):
        loss_fn = GateLoss(pos_weight=1.0)
        gate_pred = torch.tensor([0.999, 0.001, 0.999, 0.001])
        gate_target = torch.tensor([1.0, 0.0, 1.0, 0.0])
        loss = loss_fn(gate_pred, gate_target)
        self.assertLess(loss.item(), 0.01)

    def test_gate_loss_wrong_prediction_high_loss(self):
        loss_fn = GateLoss(pos_weight=1.0)
        gate_pred = torch.tensor([0.01, 0.99])  # confidently wrong
        gate_target = torch.tensor([1.0, 0.0])
        loss = loss_fn(gate_pred, gate_target)
        self.assertGreater(loss.item(), 2.0)

    def test_gate_loss_pos_weight_less_than_one_biases_toward_zero(self):
        """pos_weight < 1 assigns lower weight to positive class -> model learns to predict 0."""
        loss_fn = GateLoss(pos_weight=0.5)
        # pred=0.9 (confidently 1) with target=0 -> FP: BCE*1.0 (neg class full weight)
        # pred=0.1 (confidently 0) with target=1 -> FN: BCE*0.5 (pos class half weight)
        # With pos_weight=0.5, FN penalty < FP penalty
        # BCE for FP: -(1-0)*log(1-0.9) = -log(0.1) = 2.3026
        # BCE for FN: -(1)*log(0.1)*0.5 = -0.5*log(0.1) = 1.1513
        fp = loss_fn(torch.tensor([0.9]), torch.tensor([0.0]))  # false positive
        fn = loss_fn(torch.tensor([0.1]), torch.tensor([1.0]))  # false negative
        self.assertGreater(fp, fn, "pos_weight=0.5: FP penalty > FN penalty")

    def test_gate_loss_gradient_flows(self):
        loss_fn = GateLoss(pos_weight=0.5)
        x = torch.randn(4, requires_grad=True)
        gate_pred = torch.sigmoid(x)
        gate_target = torch.randint(0, 2, (4,)).float()
        loss = loss_fn(gate_pred, gate_target)
        loss.backward()
        self.assertIsNotNone(x.grad)
        self.assertTrue(torch.isfinite(x.grad).all().item())

    def test_gate_loss_default_pos_weight(self):
        loss_fn = GateLoss()
        self.assertEqual(loss_fn.pos_weight, 0.5)

    def test_gate_loss_with_float_target(self):
        loss_fn = GateLoss(pos_weight=0.5)
        gate_pred = torch.tensor([0.5, 0.5, 0.5])
        gate_target = torch.tensor([1.0, 0.0, 0.0])
        loss = loss_fn(gate_pred, gate_target)
        self.assertTrue(torch.isfinite(loss).item())


if __name__ == "__main__":
    unittest.main()
