"""grid1 模型层参单点扰动 CLI（纯函数，不读数据、不训练、不要求 GPU）。"""

from __future__ import annotations

import unittest

from config.defaults import make_default_config
from scripts.research.walkforward_train import _build_parser, apply_model_overrides


class ModelOverrideCliTest(unittest.TestCase):
    def test_defaults_are_none(self):
        opts, _rest = _build_parser().parse_known_args(["--fold", "F10"])
        self.assertIsNone(opts.d_model)
        self.assertIsNone(opts.num_encoder_layers)
        self.assertIsNone(opts.dropout_rate)

    def test_flags_parse(self):
        opts, _rest = _build_parser().parse_known_args(
            ["--fold", "F10", "--dropout_rate", "0.5",
             "--num_encoder_layers", "3", "--d_model", "128"])
        self.assertEqual(opts.dropout_rate, 0.5)
        self.assertEqual(opts.num_encoder_layers, 3)
        self.assertEqual(opts.d_model, 128)


class ApplyModelOverridesTest(unittest.TestCase):
    def test_no_override_keeps_defaults(self):
        cfg = make_default_config()
        before = dict(cfg["CNNTransformerConfig"])
        self.assertEqual(apply_model_overrides(cfg), {})
        self.assertEqual(cfg["CNNTransformerConfig"], before)

    def test_dropout_only(self):
        cfg = make_default_config()
        out = apply_model_overrides(cfg, dropout_rate=0.5)
        self.assertEqual(out, {"dropout_rate": 0.5})
        self.assertEqual(cfg["CNNTransformerConfig"]["dropout_rate"], 0.5)
        # 未指定项保持默认，避免隐式改动
        self.assertEqual(cfg["CNNTransformerConfig"]["d_model"], 256)
        self.assertEqual(cfg["CNNTransformerConfig"]["num_encoder_layers"], 4)

    def test_layers_override(self):
        cfg = make_default_config()
        out = apply_model_overrides(cfg, num_encoder_layers=3)
        self.assertEqual(out, {"num_encoder_layers": 3})
        self.assertEqual(cfg["CNNTransformerConfig"]["num_encoder_layers"], 3)

    def test_multiple_overrides_reported(self):
        cfg = make_default_config()
        out = apply_model_overrides(cfg, d_model=128, dropout_rate=0.1)
        self.assertEqual(out, {"d_model": 128, "dropout_rate": 0.1})


if __name__ == "__main__":
    unittest.main()
