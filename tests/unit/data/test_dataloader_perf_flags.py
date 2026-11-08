"""DataLoader 性能开关单测：prefetch_factor 透传语义 + cudnn 开关（不读数据/不需 GPU）。"""

from __future__ import annotations

import unittest
from unittest.mock import patch

from data.dataset import ParquetDataConfig, ParquetDataset


class _StubDataset:
    """最小可构造替身：_make_loader 只读取 config，不触碰 dataset 内容。"""

    def __len__(self) -> int:
        return 0


class PrefetchFactorTest(unittest.TestCase):
    def test_none_not_passed_to_dataloader(self):
        """默认 None 必须不下传（num_workers=0 时 PyTorch 会因该参数报错）。"""
        cfg = ParquetDataConfig(num_workers=0, prefetch_factor=None)
        with patch("data.dataset.DataLoader") as loader:
            ParquetDataset._make_loader(_StubDataset(), cfg, shuffle=True)
        kwargs = loader.call_args.kwargs
        self.assertNotIn("prefetch_factor", kwargs)
        self.assertFalse(kwargs["persistent_workers"])

    def test_explicit_value_passed_when_workers_positive(self):
        cfg = ParquetDataConfig(num_workers=2, prefetch_factor=1)
        with patch("data.dataset.DataLoader") as loader:
            ParquetDataset._make_loader(_StubDataset(), cfg, shuffle=False)
        kwargs = loader.call_args.kwargs
        self.assertEqual(kwargs["prefetch_factor"], 1)
        self.assertEqual(kwargs["num_workers"], 2)
        self.assertTrue(kwargs["persistent_workers"])
        self.assertFalse(kwargs["shuffle"])

    def test_explicit_value_dropped_when_workers_zero(self):
        """workers=0 时即使给了 prefetch 也不能下传，否则 DataLoader 直接抛 ValueError。"""
        cfg = ParquetDataConfig(num_workers=0, prefetch_factor=1)
        with patch("data.dataset.DataLoader") as loader:
            ParquetDataset._make_loader(_StubDataset(), cfg, shuffle=True)
        self.assertNotIn("prefetch_factor", loader.call_args.kwargs)

    def test_default_config_has_prefetch_none(self):
        from config.defaults import make_default_config

        cfg = make_default_config()
        self.assertIsNone(cfg["PREFETCH_FACTOR"])
        self.assertEqual(cfg["BATCH_SIZE"], 256)
        self.assertEqual(cfg["NUM_WORKERS"], 4)


class _StubBackend:
    def __init__(self) -> None:
        self.deterministic = True
        self.benchmark = False


class CudnnSettingsTest(unittest.TestCase):
    def test_off_keeps_deterministic(self):
        import train as train_entry

        stub = _StubBackend()
        with patch.object(train_entry.torch.backends, "cudnn", stub):
            train_entry.apply_cudnn_settings(False)
        self.assertTrue(stub.deterministic)
        self.assertFalse(stub.benchmark)

    def test_on_enables_benchmark_and_drops_deterministic(self):
        import train as train_entry

        stub = _StubBackend()
        with patch.object(train_entry.torch.backends, "cudnn", stub):
            train_entry.apply_cudnn_settings(True)
        self.assertFalse(stub.deterministic)
        self.assertTrue(stub.benchmark)


if __name__ == "__main__":
    unittest.main()
