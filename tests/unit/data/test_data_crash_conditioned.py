"""崩盘日标签归零（crash_conditioned）契约测试（TDD Red-Green）。

覆盖：
1. 纯函数 `crash_conditioned_labels`：每日中位数 < 阈值时标签归零；
   阈值未触发时与原始 digitize 一致。
2. `ParquetDataset` 默认 `label_mode="absolute"` 完全不变。
3. `label_mode="crash_conditioned"` 时崩盘日 discrete 全为 0。
4. 非崩盘日 discrete 不受影响。
5. future_ret（连续收益）始终保持不变。
"""
import gc
import os
import shutil
import tempfile
import unittest

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from data.dataset import ParquetDataConfig, ParquetDataset
from data.labels import crash_conditioned_labels

BINS = (np.linspace(-25, 25, 51) / 100).tolist()
CODES = {"A": 10.0, "B": 20.0, "C": 30.0}


def _row(code, day, price, trading=True):
    return {
        "code": code, "kline_time": day,
        "open": price, "high": price + 1.0, "low": price - 1.0, "close": price + 0.5,
        "is_trading": trading,
    }


def _multi_code_frame(n_rows: int = 10) -> pd.DataFrame:
    """A/B/C 三股逐日正常数据。"""
    dates = pd.date_range("2024-01-01", periods=n_rows, freq="D")
    rows = []
    for code, base in CODES.items():
        for t, day in enumerate(dates):
            rows.append(_row(code, day, base + t, True))
    return pd.DataFrame(rows)


def _config(path: str, **over) -> ParquetDataConfig:
    base: dict = {
        "parquet_path": path,
        "seq_len": 2,
        "horizon": 1,
        "bins": BINS,
        "feature_cols": ["open", "high", "low"],
        "normalize": "none",
        "num_workers": 0,
    }
    base.update(over)
    return ParquetDataConfig(**base)


class _parquet:
    def __init__(self, frame):
        self.frame = frame

    def __enter__(self):
        self.dir = tempfile.mkdtemp(prefix="crash_")
        self.path = os.path.join(self.dir, "mini.parquet")
        pq.write_table(pa.Table.from_pandas(self.frame, preserve_index=False), self.path)
        return self.path

    def __exit__(self, *args):
        shutil.rmtree(self.dir, ignore_errors=True)


class TestCrashConditionedLabels(unittest.TestCase):
    """纯函数测试"""

    def test_no_crash_normal_labels_unchanged(self):
        """阈值未触发时，标签与原始 np.digitize 一致。"""
        rng = np.random.default_rng(42)
        n = 100
        future_ret = rng.normal(0, 0.01, size=n)  # 大部分在 0 附近，中位数~0
        dates = np.array([1] * 50 + [2] * 50)
        labels = crash_conditioned_labels(future_ret, dates, BINS, crash_threshold=-0.02)
        expected = np.digitize(future_ret, BINS, right=True).astype(np.int64)
        np.testing.assert_array_equal(labels, expected)

    def test_crash_day_all_labels_zero(self):
        """当日中位数 < 阈值时，该日所有标签为 0。"""
        future_ret = np.array(
            # 第0天：-3%, -4%, -5% → median=-4% < -2% → 崩盘
            [-0.03, -0.04, -0.05,
             # 第1天：+1%, +2%, -1% → median=+1% >= -2% → 正常
             0.01, 0.02, -0.01]
        )
        dates = np.array([0, 0, 0, 1, 1, 1])
        labels = crash_conditioned_labels(future_ret, dates, BINS, crash_threshold=-0.02)
        # 第0天全归0
        self.assertEqual(labels[0], 0)
        self.assertEqual(labels[1], 0)
        self.assertEqual(labels[2], 0)
        # 第1天正常
        expected_day1 = np.digitize(future_ret[3:], BINS, right=True).astype(np.int64)
        np.testing.assert_array_equal(labels[3:], expected_day1)

    def test_all_crash_days_all_zero(self):
        """所有日都崩盘时，全部标签为 0。"""
        future_ret = np.array([-0.05, -0.06, -0.07, -0.04, -0.08, -0.09])
        dates = np.array([0, 0, 0, 1, 1, 1])
        labels = crash_conditioned_labels(future_ret, dates, BINS, crash_threshold=-0.02)
        self.assertTrue((labels == 0).all())

    def test_nan_handled_in_median(self):
        """NaN 被 np.nanmedian 忽略，不影响崩盘判定。"""
        future_ret = np.array([-0.05, np.nan, -0.03, 0.01, 0.02, -0.01])
        dates = np.array([0, 0, 0, 1, 1, 1])
        # 第0天：nanmedian(-0.05, -0.03) = -0.04 < -0.02 → 崩盘
        labels = crash_conditioned_labels(future_ret, dates, BINS, crash_threshold=-0.02)
        self.assertEqual(labels[0], 0)
        self.assertEqual(labels[1], 0)  # NaN 位置标签无所谓
        self.assertEqual(labels[2], 0)
        # 第1天正常
        expected_day1 = np.digitize(future_ret[3:], BINS, right=True).astype(np.int64)
        np.testing.assert_array_equal(labels[3:], expected_day1)

    def test_custom_threshold(self):
        """自定义阈值正常工作。"""
        future_ret = np.array([-0.015, -0.016, -0.014, 0.01, 0.02, -0.01])
        dates = np.array([0, 0, 0, 1, 1, 1])
        # 第0天 median=-0.015 < -0.01 → 崩盘
        labels = crash_conditioned_labels(future_ret, dates, BINS, crash_threshold=-0.01)
        self.assertEqual(labels[0], 0)
        self.assertEqual(labels[1], 0)
        self.assertEqual(labels[2], 0)


class TestLabelModeCrashConditioned(unittest.TestCase):
    """Dataset 集成测试"""

    def test_default_label_mode_is_absolute_and_unchanged(self):
        """默认 label_mode 仍为 absolute，crash_conditioned 不影响已有行为。"""
        self.assertEqual(ParquetDataConfig().label_mode, "absolute")

    def test_crash_conditioned_labels_match_pure_function(self):
        """Dataset 模式产生的 discrete 与纯函数计算结果一致。"""
        with _parquet(_multi_code_frame(10)) as path:
            ds = ParquetDataset(_config(path, label_mode="crash_conditioned"))
        # 帧中收益都很小（步长 1），中位数约 0.015 >> -0.02，所以无崩盘日
        codes_list = list(ds.groups)
        for code in codes_list:
            g = ds.groups[code]
            future_ret = g["future_ret"]
            # 用 crash_conditioned_labels 计算预期
            expected_disc = crash_conditioned_labels(future_ret, g["kline_time"], BINS)
            np.testing.assert_array_equal(
                g["discrete"],
                expected_disc,
                err_msg=f"Code {code} discrete 不匹配",
            )

    def test_future_ret_unchanged(self):
        """crash_conditioned 只改 discrete，不改 future_ret。"""
        with _parquet(_multi_code_frame(10)) as path:
            abs_ds = ParquetDataset(_config(path, label_mode="absolute"))
            crash_ds = ParquetDataset(_config(path, label_mode="crash_conditioned"))
        for code in abs_ds.groups:
            np.testing.assert_array_equal(
                abs_ds.groups[code]["future_ret"],
                crash_ds.groups[code]["future_ret"],
                err_msg=f"Code {code} future_ret 应不受影响",
            )

    def test_cache_round_trip(self):
        """crash_conditioned 标签可经缓存往返一致。"""
        with _parquet(_multi_code_frame(10)) as path:
            cache_dir = tempfile.mkdtemp(prefix="crash_cache_")
            try:
                cfg = _config(path, label_mode="crash_conditioned",
                              cache_enabled=True, cache_dir=cache_dir)
                first = ParquetDataset(cfg)
                second = ParquetDataset(cfg)  # 二次构造命中缓存
                self.assertEqual(len(first), len(second))
                for code in first.groups:
                    np.testing.assert_array_equal(
                        first.groups[code]["discrete"], second.groups[code]["discrete"]
                    )
            finally:
                del first, second
                gc.collect()
                shutil.rmtree(cache_dir, ignore_errors=True)

    def test_context_rows_never_labels_in_crash_mode(self):
        """context warmup 行绝不作为标签日（crash_conditioned 模式同样成立）。"""
        with _parquet(_multi_code_frame(10)) as path:
            ds = ParquetDataset(_config(path, label_mode="crash_conditioned",
                                        start_date="2024-01-05"))
        start = np.datetime64("2024-01-05")
        self.assertGreater(len(ds), 0)
        for code, s in ds.index:
            self.assertGreaterEqual(ds.groups[code]["kline_time"][s + 1], start)


if __name__ == "__main__":
    unittest.main()
