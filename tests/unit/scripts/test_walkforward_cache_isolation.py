"""跨折缓存隔离单测：不同 fold 的 train 窗必须产出不同 cache_key。

背景：相对归一化（生产默认）本身无状态，但 feature memmap 缓存的内容是「某段时间
窗内的窗口索引 + 特征矩阵」，因此 ``data.cached_dataset.scaler_identity`` 必须把
``fit_start_date``/``fit_end_date`` 写进 identity，进而让 ``cache_key`` 随折变化。

本测试走引擎真实路径（``ParquetDataset._scaler_identity`` + ``_cache_key``，都是
``data.cached_dataset`` 的薄包装），只用几十行的 mini parquet，不读 Z 盘、不训练。
"""

from __future__ import annotations

import os
import shutil
import tempfile
import unittest

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from data.cached_dataset import cache_key, scaler_identity
from data.dataset import ParquetDataConfig, ParquetDataset
from scripts.research.walkforward_folds import FOLDS, get_fold

FEATURE_COLS = ["open", "high", "low", "close", "ma_5"]
N_DAYS = 90


def _make_frame() -> pd.DataFrame:
    rows = []
    days = pd.bdate_range("2020-01-01", periods=N_DAYS)
    for code, base in (("000001.SZ", 10.0), ("000002.SZ", 20.0)):
        for i, day in enumerate(days):
            price = base * (1.0 + 0.01 * i)
            rows.append({
                "code": code,
                "kline_time": day,
                "open": price,
                "high": price * 1.02,
                "low": price * 0.98,
                "close": price * 1.01,
                "ma_5": price * 0.99,
                "is_trading": True,
            })
    return pd.DataFrame(rows)


class TestWalkforwardCacheIsolation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmpdir = tempfile.mkdtemp(prefix="wf_cache_")
        cls.parquet_path = os.path.join(cls.tmpdir, "mini.parquet")
        pq.write_table(pa.Table.from_pandas(_make_frame(), preserve_index=False),
                       cls.parquet_path)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmpdir, ignore_errors=True)

    def _config(self, *, start: str, end: str) -> ParquetDataConfig:
        return ParquetDataConfig(
            parquet_path=self.parquet_path,
            seq_len=5,
            horizon=2,
            bins=(np.linspace(-0.38, 0.38, 51)).tolist(),
            batch_size=8,
            num_workers=0,
            feature_cols=list(FEATURE_COLS),
            normalize="relative",
            role="training",
            start_date=start,
            end_date=end,
        )

    def _keys(self, *, start: str, end: str) -> tuple[str, dict]:
        cfg = self._config(start=start, end=end)
        pf = pq.ParquetFile(self.parquet_path)
        identity = ParquetDataset._scaler_identity(cfg, pf, FEATURE_COLS)
        key = ParquetDataset._cache_key(cfg, np.array(cfg.bins, dtype=np.float64),
                                        identity, FEATURE_COLS)
        return key, identity

    def test_identity_carries_fit_window(self):
        _, identity = self._keys(start="2020-01-01", end="2020-02-15")
        self.assertEqual(identity["fit_start_date"], "2020-01-01")
        self.assertEqual(identity["fit_end_date"], "2020-02-15")

    def test_different_folds_have_different_keys(self):
        """生产 fold 的 train 窗两两不同 → cache_key 必须互异（不串缓存）。"""
        folds = [get_fold(name) for name in ("F1", "F5", "F10")]
        keys = []
        for fold in folds:
            key, _ = self._keys(start=fold.train_start, end=fold.train_end)
            keys.append(key)
        self.assertEqual(len(set(keys)), len(keys), f"跨折缓存串了: {keys}")

    def test_all_ten_folds_unique(self):
        keys = {fold.name: self._keys(start=fold.train_start, end=fold.train_end)[0]
                for fold in FOLDS}
        self.assertEqual(len(set(keys.values())), 10, keys)

    def test_same_window_same_key(self):
        a, _ = self._keys(start="2020-01-01", end="2020-02-15")
        b, _ = self._keys(start="2020-01-01", end="2020-02-15")
        self.assertEqual(a, b)

    def test_module_level_functions_agree(self):
        """薄包装与 data.cached_dataset 直接调用结果一致（防包装层漂移）。"""
        cfg = self._config(start="2020-01-01", end="2020-02-15")
        pf = pq.ParquetFile(self.parquet_path)
        identity = scaler_identity(cfg, pf, FEATURE_COLS)
        direct = cache_key(cfg, np.array(cfg.bins, dtype=np.float64), identity, FEATURE_COLS)
        wrapped, _ = self._keys(start="2020-01-01", end="2020-02-15")
        self.assertEqual(direct, wrapped)


if __name__ == "__main__":
    unittest.main()
