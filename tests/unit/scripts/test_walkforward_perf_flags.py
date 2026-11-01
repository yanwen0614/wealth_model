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


if __name__ == "__main__":
    unittest.main()
