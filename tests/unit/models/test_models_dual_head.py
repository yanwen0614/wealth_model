"""T02 RED: CNNTransformer dual-head forward -> (logits[B,52], ret_pred[B])."""
import unittest

import torch

from models.cnn_transformer.config import ModelConfig
from models.cnn_transformer.model import CNNTransformer


class TestDualHead(unittest.TestCase):
    def test_encode_exact_legacy_forward_and_state(self):
        for gate in (False, True):
            cfg = ModelConfig(featurenum=80, seq_len=60, num_classes=52,
                              d_model=16, nhead=4, num_encoder_layers=1,
                              cnn_out_channels=16, cnn_kernel_sizes=[1, 3, 5], gate_head=gate)
            model = CNNTransformer(cfg)
            state = {k: v.clone() for k, v in model.state_dict().items()}
            x = torch.randn(2, 80, 60)
            for training in (False, True):
                with self.subTest(gate=gate, training=training):
                    model.train(training)
                    torch.manual_seed(123)
                    cnn = model.multi_window_cnn(x).permute(0, 2, 1)
                    trans = model.proj(cnn).permute(1, 0, 2)
                    pooled = model.transformer_encoder(trans).mean(dim=0)
                    expected = (model.fc_cls(pooled), model.fc_reg(pooled).squeeze(-1))
                    if gate:
                        expected += (torch.sigmoid(model.fc_gate(pooled)).squeeze(-1),)
                    torch.manual_seed(123)
                    encoded = model.encode(x)
                    actual = (model.fc_cls(encoded), model.fc_reg(encoded).squeeze(-1))
                    if gate:
                        actual += (torch.sigmoid(model.fc_gate(encoded)).squeeze(-1),)
                    torch.manual_seed(123)
                    forward = model(x)
                    for old, new, delegated in zip(expected, actual, forward, strict=True):
                        self.assertTrue(torch.equal(old, new))
                        self.assertTrue(torch.equal(old, delegated))
                    self.assertEqual(tuple(encoded.shape), (2, 16))
            self.assertEqual(set(state), set(model.state_dict()))
            for key, value in model.state_dict().items():
                self.assertEqual(value.shape, state[key].shape)

    def test_forward_tuple_shapes(self):
        cfg = ModelConfig(featurenum=45, seq_len=60, num_classes=52,
                          d_model=32, nhead=4, num_encoder_layers=1,
                          cnn_out_channels=16, cnn_kernel_sizes=[1, 3, 5])
        model = CNNTransformer(cfg).eval()
        x = torch.randn(2, 45, 60)
        with torch.no_grad():
            out = model(x)
        self.assertIsInstance(out, tuple, "forward must return tuple")
        self.assertEqual(len(out), 2)
        logits, ret_pred = out
        self.assertEqual(tuple(logits.shape), (2, 52))
        self.assertEqual(tuple(ret_pred.shape), (2,))
        # 旧契约: out[0] 即 [B,52] logits
        self.assertEqual(tuple(out[0].shape), (2, 52))

    def test_heads_share_and_differ(self):
        cfg = ModelConfig(featurenum=45, seq_len=60, num_classes=52,
                          d_model=32, nhead=4, num_encoder_layers=1,
                          cnn_out_channels=16, cnn_kernel_sizes=[1, 3, 5])
        model = CNNTransformer(cfg)
        self.assertTrue(hasattr(model, "fc_cls"))
        self.assertTrue(hasattr(model, "fc_reg"))


if __name__ == "__main__":
    unittest.main()
