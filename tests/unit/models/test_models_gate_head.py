"""TDD: CNNTransformer gate_head forward -> 3-tuple (logits, ret_pred, gate)."""
import unittest

import torch

from models.cnn_transformer.config import ModelConfig
from models.cnn_transformer.model import CNNTransformer


class TestGateHead(unittest.TestCase):
    def test_forward_returns_3tuple_when_gate_head(self):
        cfg = ModelConfig(
            featurenum=45, seq_len=60, num_classes=52,
            d_model=32, nhead=4, num_encoder_layers=1,
            cnn_out_channels=16, cnn_kernel_sizes=[1, 3, 5],
            gate_head=True,
        )
        model = CNNTransformer(cfg).eval()
        x = torch.randn(2, 45, 60)
        with torch.no_grad():
            out = model(x)
        self.assertIsInstance(out, tuple)
        self.assertEqual(len(out), 3, "gate_head=True should return 3-tuple")
        logits, ret_pred, gate = out
        self.assertEqual(tuple(logits.shape), (2, 52))
        self.assertEqual(tuple(ret_pred.shape), (2,))
        self.assertEqual(tuple(gate.shape), (2,))
        # gate must be in [0, 1] (sigmoid output)
        self.assertTrue(torch.all(gate >= 0.0).item())
        self.assertTrue(torch.all(gate <= 1.0).item())
        # Old contract: out[0] is still [B, 52] logits
        self.assertEqual(tuple(out[0].shape), (2, 52))

    def test_forward_returns_2tuple_when_no_gate_head(self):
        cfg = ModelConfig(
            featurenum=45, seq_len=60, num_classes=52,
            d_model=32, nhead=4, num_encoder_layers=1,
            cnn_out_channels=16, cnn_kernel_sizes=[1, 3, 5],
            gate_head=False,
        )
        model = CNNTransformer(cfg).eval()
        x = torch.randn(2, 45, 60)
        with torch.no_grad():
            out = model(x)
        self.assertIsInstance(out, tuple)
        self.assertEqual(len(out), 2, "gate_head=False should return 2-tuple")
        logits, ret_pred = out
        self.assertEqual(tuple(logits.shape), (2, 52))
        self.assertEqual(tuple(ret_pred.shape), (2,))

    def test_gate_head_default_false(self):
        cfg = ModelConfig(
            featurenum=45, seq_len=60, num_classes=52,
            d_model=32, nhead=4, num_encoder_layers=1,
            cnn_out_channels=16, cnn_kernel_sizes=[1, 3, 5],
        )
        self.assertFalse(cfg.gate_head)

    def test_gate_head_has_fc_gate_module(self):
        cfg = ModelConfig(
            featurenum=45, seq_len=60, num_classes=52,
            d_model=32, nhead=4, num_encoder_layers=1,
            cnn_out_channels=16, cnn_kernel_sizes=[1, 3, 5],
            gate_head=True,
        )
        model = CNNTransformer(cfg)
        self.assertTrue(hasattr(model, "fc_gate"), "gate_head=True should have fc_gate")

    def test_gate_head_no_fc_gate_when_false(self):
        cfg = ModelConfig(
            featurenum=45, seq_len=60, num_classes=52,
            d_model=32, nhead=4, num_encoder_layers=1,
            cnn_out_channels=16, cnn_kernel_sizes=[1, 3, 5],
            gate_head=False,
        )
        model = CNNTransformer(cfg)
        self.assertFalse(hasattr(model, "fc_gate"), "gate_head=False should NOT have fc_gate")


if __name__ == "__main__":
    unittest.main()
