"""walkforward_train 性能开关单测（纯函数，不读数据、不训练、不要求 GPU）。"""

from __future__ import annotations

import unittest

from scripts.research.walkforward_train import _build_parser, apply_loss_device


class _StubCriterion:
    def __init__(self):
        self.to_calls: list[str] = []

    def to(self, device):
        self.to_calls.append(str(device))
        return self


class ApplyLossDeviceTest(unittest.TestCase):
    def test_disabled_returns_same_object(self):
        crit = _StubCriterion()
        self.assertIs(apply_loss_device(crit, "cuda", False), crit)
        self.assertEqual(crit.to_calls, [])

    def test_enabled_moves_to_device(self):
        crit = _StubCriterion()
        out = apply_loss_device(crit, "cuda", True)
        self.assertIs(out, crit)
        self.assertEqual(crit.to_calls, ["cuda"])

    def test_enabled_on_cpu_is_noop(self):
        crit = _StubCriterion()
        self.assertIs(apply_loss_device(crit, "cpu", True), crit)
        self.assertEqual(crit.to_calls, [])


class LossOnDeviceCliTest(unittest.TestCase):
    def test_default_off(self):
        opts, _rest = _build_parser().parse_known_args(["--fold", "F5"])
        self.assertFalse(opts.loss_on_device)

    def test_flag_on(self):
        opts, _rest = _build_parser().parse_known_args(["--fold", "F5", "--loss_on_device"])
        self.assertTrue(opts.loss_on_device)


class ThroughputCliTest(unittest.TestCase):
    """吞吐相关 CLI 默认必须保持现状（不改默认值），只允许显式 opt-in。"""

    def test_batch_size_and_workers_defaults_unchanged(self):
        opts, _rest = _build_parser().parse_known_args(["--fold", "F5"])
        self.assertEqual(opts.batch_size, 256)
        self.assertEqual(opts.num_workers, 4)

    def test_batch_size_flag(self):
        opts, _rest = _build_parser().parse_known_args(["--fold", "F5", "--batch_size", "1024"])
        self.assertEqual(opts.batch_size, 1024)

    def test_prefetch_factor_default_none_and_flag(self):
        opts, _rest = _build_parser().parse_known_args(["--fold", "F5"])
        self.assertIsNone(opts.prefetch_factor)
        opts, _rest = _build_parser().parse_known_args(
            ["--fold", "F5", "--prefetch_factor", "1"])
        self.assertEqual(opts.prefetch_factor, 1)

    def test_cudnn_benchmark_default_off_and_flag(self):
        opts, _rest = _build_parser().parse_known_args(["--fold", "F5"])
        self.assertFalse(opts.cudnn_benchmark)
        opts, _rest = _build_parser().parse_known_args(
            ["--fold", "F5", "--cudnn_benchmark"])
        self.assertTrue(opts.cudnn_benchmark)


if __name__ == "__main__":
    unittest.main()
