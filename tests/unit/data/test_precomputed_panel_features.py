"""上游预计算面板列（cs_* / mkt_* / g9 mask / cs mask）消费与回退契约。

覆盖：
1. schema 白名单识别 29 个面板列（含 cs_observed_mask），不再告警为未知列，且不改变 52 列 raw 特征；cs_observed_mask 不进入模型输入。
2. parquet 已含整组面板列时直接复用，跳过本地 cs/mkt 重算与 g9 mask 重算。
3. parquet 缺面板列时回退到原重算路径。
4. past_only_v1 默认也消费预计算 cs/mkt（use_precomputed_panel=True）；
   置 False 时可回退按本窗口成员重算 cs/mkt，g9 mask 始终复用预计算列。
"""
import os
import shutil
import tempfile
import unittest
import warnings
from unittest import mock

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from data.cs_mkt import compute_cross_sectional_rank, compute_market_factors
from data.dataset import ParquetDataConfig, ParquetDataset
from data.schema import (
    APPROVED_RAW_FEATURES,
    CS_OBSERVED_MASK_COLUMNS,
    DEFAULT_CS_RANK_FEATURES,
    DEFAULT_MKT_FACTOR_FEATURES,
    FEATURE_GROUPS,
    G9_MASK_COLUMNS,
    PANEL_FEATURE_COLUMNS,
    _default_feature_cols,
)

BINS = (np.linspace(-25, 25, 51) / 100).tolist()
CODES = {"A": 1.0, "B": 2.0, "C": 3.0}

# 上游 manifest v1.5 的 61 raw = 52 批准特征 + 这些显式排除列；vwap 是最新新增列。
EXTRA_RAW_61 = [
    "return_1d", "return_5d", "return_10d", "return_20d",
    "pe", "pb", "pcf", "ps", "vwap",
]


def _frame(n_days: int = 4, *, panel: bool = False, mask_by_code: dict | None = None) -> pd.DataFrame:
    dates = pd.date_range("2024-01-01", periods=n_days, freq="D")
    mask_by_code = mask_by_code or {}
    rows = []
    for code, base in CODES.items():
        for t, day in enumerate(dates):
            price = 10.0 + t
            row = {
                "code": code, "kline_time": day,
                "open": price, "high": price + 1.0, "low": price - 1.0, "close": price + 0.5,
                "is_trading": True, "dmi": base + t * 0.1,
                # 全部 finite：本地重算的 g9 mask 恒为 1，便于验证预计算列确实覆盖。
                "margin_balance_ratio": 0.1 + base,
            }
            if panel:
                # 故意使用与真实截面不同的常量，证明输出来自 parquet 而非重算。
                row["cs_dmi"] = 0.111
                row["mkt_breadth_up"] = 0.777
                row["g9_observed_mask"] = float(mask_by_code.get(code, 0.0))
                # v1.5 第 29 列：仅质量/掩码诊断，不应进入模型输入。
                row["cs_observed_mask"] = 0.875
            rows.append(row)
    return pd.DataFrame(rows)


def _config(path: str, **over) -> ParquetDataConfig:
    base: dict = {
        "parquet_path": path,
        "seq_len": 2,
        "horizon": 1,
        "bins": BINS,
        "feature_cols": ["dmi", "margin_balance_ratio"],
        "normalize": "relative",
        "cs_rank": True,
        "cs_rank_features": ["dmi"],
        "mkt_factors": True,
        "mkt_factor_list": ["mkt_breadth_up"],
        "num_workers": 0,
    }
    base.update(over)
    return ParquetDataConfig(**base)


class _parquet:
    def __init__(self, frame):
        self.frame = frame

    def __enter__(self):
        self.dir = tempfile.mkdtemp(prefix="panel_")
        self.path = os.path.join(self.dir, "mini.parquet")
        pq.write_table(pa.Table.from_pandas(self.frame, preserve_index=False), self.path)
        return self.path

    def __exit__(self, *args):
        shutil.rmtree(self.dir, ignore_errors=True)


class TestPanelSchemaWhitelist(unittest.TestCase):
    def test_panel_columns_are_known_and_raw_set_unchanged(self):
        self.assertEqual(len(PANEL_FEATURE_COLUMNS), 29)
        self.assertEqual(
            PANEL_FEATURE_COLUMNS[:16],
            tuple(f"cs_{column}" for column in DEFAULT_CS_RANK_FEATURES),
        )
        self.assertEqual(PANEL_FEATURE_COLUMNS[16:27], DEFAULT_MKT_FACTOR_FEATURES)
        self.assertEqual(PANEL_FEATURE_COLUMNS[27:], ("g9_observed_mask", "cs_observed_mask"))
        self.assertIn("g9_observed_mask", PANEL_FEATURE_COLUMNS)
        self.assertIn("cs_observed_mask", PANEL_FEATURE_COLUMNS)
        raw_61 = [*APPROVED_RAW_FEATURES, *EXTRA_RAW_61]
        self.assertEqual(len(raw_61), 61)
        all_columns = [*raw_61, *PANEL_FEATURE_COLUMNS]
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            cols = _default_feature_cols(all_columns)
        self.assertEqual(cols, list(APPROVED_RAW_FEATURES))
        self.assertFalse(
            [w for w in caught if "未知 parquet 列" in str(w.message)],
            msg=f"面板列/61 raw 不应触发未知列告警: {[str(w.message) for w in caught]}",
        )

    def test_mask_columns_stay_out_of_model_features(self):
        grouped = {column for columns in FEATURE_GROUPS.values() for column in columns}
        for mask_column in ("g9_observed_mask", "cs_observed_mask"):
            self.assertNotIn(mask_column, APPROVED_RAW_FEATURES)
            self.assertNotIn(mask_column, grouped)
        self.assertEqual(CS_OBSERVED_MASK_COLUMNS, ("cs_observed_mask",))
        self.assertEqual(G9_MASK_COLUMNS, ("g9_observed_mask",))


class TestPrecomputedPanelConsumption(unittest.TestCase):
    def test_precomputed_columns_used_without_recompute(self):
        frame = _frame(panel=True, mask_by_code={"A": 0.0, "B": 1.0, "C": 1.0})
        with _parquet(frame) as path:
            with mock.patch(
                "data.reader.compute_cross_sectional_rank",
                side_effect=AssertionError("预计算 cs 存在时不应重算"),
            ), mock.patch(
                "data.reader.compute_market_factors",
                side_effect=AssertionError("预计算 mkt 存在时不应重算"),
            ):
                ds = ParquetDataset(_config(path))
        self.assertEqual(
            ds.feature_cols_out,
            ["dmi", "margin_balance_ratio", "g9_observed_mask", "cs_dmi", "mkt_breadth_up"],
        )
        self.assertEqual(ds.precomputed_cs_cols, ["cs_dmi"])
        self.assertEqual(ds.precomputed_mkt_cols, ["mkt_breadth_up"])
        self.assertTrue(ds.precomputed_g9_mask)
        self.assertNotIn("cs_observed_mask", ds.feature_cols_out)
        for code in ("A", "B", "C"):
            feat = ds.groups[code]["features"]
            cs_col = ds.feature_cols_out.index("cs_dmi")
            mkt_col = ds.feature_cols_out.index("mkt_breadth_up")
            mask_col = ds.feature_cols_out.index("g9_observed_mask")
            np.testing.assert_allclose(feat[:, cs_col], 0.111, rtol=0, atol=1e-6)
            np.testing.assert_allclose(feat[:, mkt_col], 0.777, rtol=0, atol=1e-6)
            expected_mask = 1.0 if code in ("B", "C") else 0.0
            np.testing.assert_allclose(feat[:, mask_col], expected_mask, rtol=0, atol=0)

    def test_missing_panel_columns_fall_back_to_recompute(self):
        with _parquet(_frame(panel=False)) as path:
            with mock.patch(
                "data.reader.compute_cross_sectional_rank", wraps=compute_cross_sectional_rank
            ) as cs_call, mock.patch(
                "data.reader.compute_market_factors", wraps=compute_market_factors
            ) as mkt_call:
                ds = ParquetDataset(_config(path))
        self.assertTrue(cs_call.called)
        self.assertTrue(mkt_call.called)
        self.assertEqual(ds.precomputed_cs_cols, [])
        self.assertEqual(ds.precomputed_mkt_cols, [])
        cs_col = ds.feature_cols_out.index("cs_dmi")
        mkt_col = ds.feature_cols_out.index("mkt_breadth_up")
        # 每日 dmi A<B<C -> A 的真实 rank=1/3；旧路径为全 finite margin -> mask=1。
        np.testing.assert_allclose(ds.groups["A"]["features"][:, cs_col], 1.0 / 3.0, rtol=0, atol=1e-6)
        np.testing.assert_allclose(ds.groups["A"]["features"][:, mkt_col], 1.0, rtol=0, atol=1e-6)


class TestPastOnlyPrecomputedPanelSwitch(unittest.TestCase):
    def test_past_only_uses_precomputed_cs_mkt_by_default(self):
        n_days = 70
        frame = _frame(n_days, panel=True, mask_by_code={"A": 0.0, "B": 1.0, "C": 1.0})
        with _parquet(frame) as path:
            cfg = _config(
                path,
                seq_len=60,
                start_date="2024-01-06",
                end_date="2024-12-31",
                context_membership="past_only_v1",
                cs_rank_features=["dmi"],
            )
            with mock.patch(
                "data.reader.compute_cross_sectional_rank",
                side_effect=AssertionError("past_only 默认消费预计算 cs，不应重算"),
            ), mock.patch(
                "data.reader.compute_market_factors",
                side_effect=AssertionError("past_only 默认消费预计算 mkt，不应重算"),
            ):
                ds = ParquetDataset(cfg)
        self.assertEqual(ds.precomputed_cs_cols, ["cs_dmi"])
        self.assertEqual(ds.precomputed_mkt_cols, ["mkt_breadth_up"])
        self.assertTrue(ds.precomputed_g9_mask)
        feat = ds.groups["A"]["features"]
        cs_col = ds.feature_cols_out.index("cs_dmi")
        mkt_col = ds.feature_cols_out.index("mkt_breadth_up")
        mask_col = ds.feature_cols_out.index("g9_observed_mask")
        np.testing.assert_allclose(feat[:, cs_col], 0.111, rtol=0, atol=1e-6)
        np.testing.assert_allclose(feat[:, mkt_col], 0.777, rtol=0, atol=1e-6)
        np.testing.assert_allclose(feat[:, mask_col], 0.0, rtol=0, atol=0)

    def test_past_only_can_opt_out_and_recompute_cs_mkt(self):
        n_days = 70
        frame = _frame(n_days, panel=True, mask_by_code={"A": 0.0, "B": 1.0, "C": 1.0})
        with _parquet(frame) as path:
            cfg = _config(
                path,
                seq_len=60,
                start_date="2024-01-06",
                end_date="2024-12-31",
                context_membership="past_only_v1",
                cs_rank_features=["dmi"],
                use_precomputed_panel=False,
            )
            with mock.patch(
                "data.reader.compute_cross_sectional_rank", wraps=compute_cross_sectional_rank
            ) as cs_call, mock.patch(
                "data.reader.compute_market_factors", wraps=compute_market_factors
            ) as mkt_call:
                ds = ParquetDataset(cfg)
        self.assertTrue(cs_call.called)
        self.assertTrue(mkt_call.called)
        self.assertEqual(ds.precomputed_cs_cols, [])
        self.assertEqual(ds.precomputed_mkt_cols, [])
        feat = ds.groups["A"]["features"]
        cs_col = ds.feature_cols_out.index("cs_dmi")
        mkt_col = ds.feature_cols_out.index("mkt_breadth_up")
        mask_col = ds.feature_cols_out.index("g9_observed_mask")
        # 退出预计算后按本窗口成员重算：A 的真实 rank=1/3；预计算常量 0.111 未被使用。
        np.testing.assert_allclose(feat[:, cs_col], 1.0 / 3.0, rtol=0, atol=1e-6)
        np.testing.assert_allclose(feat[:, mkt_col], 1.0, rtol=0, atol=1e-6)
        np.testing.assert_allclose(feat[:, mask_col], 0.0, rtol=0, atol=0)

if __name__ == "__main__":
    unittest.main()
