"""因果性回归测试：锁定「无未来函数」这一验收红线。

三条不变量（任一条被破坏即说明特征/标签偷看了未来数据）：
1. 截断不变性：end_date 前移后，``[0, cut)`` 的特征矩阵必须逐位一致
   （任何 cs/mkt/relative/rolling 特征偷看未来都会失败）。
2. 全 10 折的标签日不越界（train/val/test 三段互不交叠）。
3. amihud / volume_ratio 是纯后视滚动均值：只改 t 之后的行，``[0..t]`` 不变。
"""
from __future__ import annotations

import unittest

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from data.dataset import ParquetDataConfig, ParquetDataset
from data.schema import APPROVED_RAW_FEATURES
from scripts.research.walkforward_folds import FOLDS


def _frame(n_days: int = 400, codes=("A", "B", "C")) -> pd.DataFrame:
    """合成 OHLCV + 全部批准特征（含 amihud / volume_ratio 的真实定义）。"""
    rng = np.random.default_rng(11)
    days = pd.bdate_range("2020-01-01", periods=n_days)
    rows = []
    for ci, code in enumerate(codes):
        close = 10.0 * np.cumprod(1.0 + rng.normal(0, 0.01, n_days)) + ci
        open_ = close * (1.0 + rng.normal(0, 0.004, n_days))
        high = np.maximum(open_, close) * 1.01
        low = np.minimum(open_, close) * 0.99
        volume = rng.integers(1_000_000, 5_000_000, n_days).astype(float)
        amount = close * volume
        ret1 = pd.Series(close).pct_change().to_numpy()
        row = {
            "code": code, "kline_time": days, "is_trading": True,
            "open": open_, "high": high, "low": low, "close": close,
            "volume": volume, "amount": amount, "TOT_SHARE": 5000.0,
            "ma_5": pd.Series(close).rolling(5).mean().to_numpy(),
            "ma_10": pd.Series(close).rolling(10).mean().to_numpy(),
            "ma_20": pd.Series(close).rolling(20).mean().to_numpy(),
            "ma_60": pd.Series(close).rolling(60).mean().to_numpy(),
            "ema_12": pd.Series(close).ewm(span=12, adjust=False).mean().to_numpy(),
            "ema_26": pd.Series(close).ewm(span=26, adjust=False).mean().to_numpy(),
            "std_5": pd.Series(close).rolling(5).std(ddof=0).to_numpy(),
            "std_10": pd.Series(close).rolling(10).std(ddof=0).to_numpy(),
            "std_20": pd.Series(close).rolling(20).std(ddof=0).to_numpy(),
            # 真实定义：只用 <= t
            "amihud": pd.Series(np.abs(ret1) / (close * volume + 1.0))
                      .rolling(20, min_periods=20).mean().to_numpy(),
            "volume_ratio_5d": (volume / pd.Series(volume).shift(1)
                                .rolling(5, min_periods=5).mean().to_numpy()),
            "volume_ratio_10d": (volume / pd.Series(volume).shift(1)
                                 .rolling(10, min_periods=10).mean().to_numpy()),
            "dmi": rng.normal(size=n_days), "adx": rng.normal(size=n_days),
            "boll": rng.normal(size=n_days), "kelch": rng.normal(size=n_days),
            "trend_duokong_dev": rng.normal(size=n_days),
            "volatility_5d": pd.Series(ret1).rolling(5).std().to_numpy(),
            "volatility_10d": pd.Series(ret1).rolling(10).std().to_numpy(),
            "volatility_20d": pd.Series(ret1).rolling(20).std().to_numpy(),
        }
        for col in APPROVED_RAW_FEATURES:
            row.setdefault(col, close / 10.0)
        rows.append(pd.DataFrame(row))
    return pd.concat(rows, ignore_index=True)


def _cfg(path: str, **over) -> ParquetDataConfig:
    base = {"parquet_path": path, "seq_len": 20, "horizon": 5, "normalize": "relative",
                "label_mode": "excess", "feature_cols": list(APPROVED_RAW_FEATURES),
                "num_workers": 0, "cs_rank": True, "mkt_factors": True}
    base.update(over)
    return ParquetDataConfig(**base)


class TestTruncationInvariance(unittest.TestCase):
    """end_date 前移不得改变区间内的任何特征值（未来依赖的直接否证）。"""

    def test_prefix_features_bitwise_identical(self):
        import os
        import shutil
        import tempfile

        frame = _frame()
        tmp = tempfile.mkdtemp(prefix="trunc_")
        path = os.path.join(tmp, "m.parquet")
        pq.write_table(pa.Table.from_pandas(frame, preserve_index=False), path)
        try:
            full = ParquetDataset(_cfg(path))
            cut_day = frame["kline_time"].sort_values().unique()[-120]
            cut = ParquetDataset(_cfg(path, end_date=str(pd.Timestamp(cut_day).date())))
            self.assertEqual(full.feature_cols_out, cut.feature_cols_out)
            for code in cut.groups:
                a = np.asarray(full.groups[code]["features"])
                b = np.asarray(cut.groups[code]["features"])
                ta = np.asarray(full.groups[code]["kline_time"])
                tb = np.asarray(cut.groups[code]["kline_time"])
                n = len(tb)
                np.testing.assert_array_equal(ta[:n], tb)
                np.testing.assert_allclose(
                    a[:n], b, rtol=0, atol=1e-9,
                    err_msg=f"{code} 前缀特征受未来行影响 → 存在未来函数")
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


class TestFoldLabelDisjointness(unittest.TestCase):
    """全 10 折：train/val/test 三段的标签日互不交叠且不越界。"""

    def test_all_folds_label_days_disjoint_and_in_range(self):
        import os
        import shutil
        import tempfile

        frame = _frame(n_days=3700)          # ≈13 年交易日
        frame["kline_time"] = pd.bdate_range("2013-01-01", periods=3700).repeat(3)
        tmp = tempfile.mkdtemp(prefix="folds_")
        path = os.path.join(tmp, "m.parquet")
        pq.write_table(pa.Table.from_pandas(frame, preserve_index=False), path)
        try:
            for fold in FOLDS:
                spans = {}
                for name, start, end, role in (
                        ("train", fold.train_start, fold.train_end, "training"),
                        ("val", fold.val_start, fold.val_end, "validation"),
                        ("test", fold.test_start, fold.test_end, "evaluation")):
                    ds = ParquetDataset(_cfg(path, start_date=start, end_date=end,
                                             role=role))
                    seq = ds.config.seq_len
                    days = {pd.Timestamp(np.asarray(ds.groups[c]["kline_time"])[s + seq - 1])
                            for c, s in ds.index}
                    if days:
                        self.assertLessEqual(max(days), pd.Timestamp(end), f"{fold.name}/{name}")
                        self.assertGreaterEqual(min(days), pd.Timestamp(start), f"{fold.name}/{name}")
                    spans[name] = days
                self.assertFalse(spans["train"] & spans["val"], fold.name)
                self.assertFalse(spans["val"] & spans["test"], fold.name)
                self.assertFalse(spans["train"] & spans["test"], fold.name)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


class TestBackwardRollingOnly(unittest.TestCase):
    """amihud / volume_ratio：扰动 t 之后的行不得改变 [0..t] 的值。"""

    def test_future_rows_do_not_change_past_features(self):
        import os
        import shutil
        import tempfile

        frame = _frame(n_days=300, codes=("A",))
        tmp = tempfile.mkdtemp(prefix="bwd_")
        path = os.path.join(tmp, "m.parquet")
        pq.write_table(pa.Table.from_pandas(frame, preserve_index=False), path)
        try:
            perturbed = frame.copy()
            cut = 200
            mask = perturbed["kline_time"] > frame["kline_time"].iloc[cut]
            perturbed.loc[mask, "close"] *= 3.0
            perturbed.loc[mask, "volume"] *= 7.0
            path2 = os.path.join(tmp, "m2.parquet")
            pq.write_table(pa.Table.from_pandas(perturbed, preserve_index=False), path2)
            base = ParquetDataset(_cfg(path, end_date=None))
            alt = ParquetDataset(_cfg(path2, end_date=None))
            for col in ("amihud", "volume_ratio_5d", "volume_ratio_10d",
                        "ma_5", "ma_20", "std_5", "volatility_20d"):
                idx = base.feature_cols_out.index(col)
                a = np.asarray(base.groups["A"]["features"])[:cut, idx]
                b = np.asarray(alt.groups["A"]["features"])[:cut, idx]
                np.testing.assert_allclose(a, b, rtol=0, atol=1e-9,
                                           err_msg=f"{col} 受未来行影响")
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
