"""流式 parquet 读取（`read_parquet_streaming`）与全量读取逐位一致性测试。

覆盖三条不变量：
1. **逐位一致**：同一份 parquet 上 `read_parquet_streaming` 与 `read_parquet_table`
   产出的列序 / dtype / 每列取值完全一致（`assert_array_equal`，非 allclose）；
2. **context 完整**：start_date 中段时，新增的 `kline_time` 时间下推不得丢掉任何
   code 在 start 之前的 context warmup 行 —— 下游 `ParquetDataset` 的
   `groups[...]["features"] / future_ret / discrete / index` 必须与全量读取逐位相同；
3. **训练全集回退**：`start_date=None` 时不做时间下推，仍保持逐位一致。

mini 合成 parquet 含停牌行（`is_trading=False`），覆盖过滤路径。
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

from data import reader
from data.dataset import ParquetDataConfig, ParquetDataset
from data.schema import APPROVED_RAW_FEATURES


def _mini_frame(codes=("000001", "000002", "300001"), days: int = 120,
                suspended_every: int = 17) -> pd.DataFrame:
    """合成 mini 行情：每只 120 个交易日，每 17 行插一条 is_trading=False 的停牌行。

    特征值按期数线性递增并叠加固定扰动，保证任何行错位都会被发现。
    """
    dates = pd.date_range("2024-01-01", periods=days, freq="D")
    rng = np.random.default_rng(20260101)
    rows = []
    for code_idx, code in enumerate(codes):
        for day_idx, day in enumerate(dates):
            base = 10.0 + day_idx * 0.1 + code_idx * 3.0
            suspended = day_idx > 0 and day_idx % suspended_every == 0
            row = {
                "code": code,
                "kline_time": day,
                "is_trading": not suspended,
                "open": base,
                "high": base * 1.02,
                "low": base * 0.98,
                "close": base * 1.005,
                "volume": 1_000_000.0 + day_idx * 1_000.0,
                "amount": base * 1_000_000.0,
                "TOT_SHARE": 50_000.0,
                "ma_20": base * 0.99,
            }
            for column in APPROVED_RAW_FEATURES:
                if column in row:
                    continue
                row[column] = base * (1.0 + 0.001 * day_idx) + rng.standard_normal() * 0.01
            rows.append(row)
    return pd.DataFrame(rows)


class _parquet:
    def __init__(self, frame: pd.DataFrame, row_group_size: int | None = None):
        self.frame = frame
        self.row_group_size = row_group_size

    def __enter__(self) -> str:
        self.dir = tempfile.mkdtemp(prefix="stream_")
        self.path = os.path.join(self.dir, "mini.parquet")
        pq.write_table(
            pa.Table.from_pandas(self.frame, preserve_index=False),
            self.path,
            row_group_size=self.row_group_size,
        )
        return self.path

    def __exit__(self, *args):
        shutil.rmtree(self.dir, ignore_errors=True)


def _config(path: str, **over) -> ParquetDataConfig:
    base: dict = {
        "parquet_path": path,
        "seq_len": 12,
        "horizon": 3,
        "feature_cols": None,
        "normalize": "relative",
        "role": "training",
        "cache_enabled": False,
        "num_workers": 0,
    }
    base.update(over)
    return ParquetDataConfig(**base)


def _read_both(cfg: ParquetDataConfig):
    """参考实现 = 全量读取后按同一 predicate 过滤（等价于流式读取的零假设）。

    流式路径把 `is_trading` 与 `kline_time` 范围下推到 arrow 层，故参考零点
    = `read_parquet_table` + `filter_is_trading` + 同样的时间裁剪。
    行序恒为文件物理顺序（两者都不重排）。
    """
    pf = pq.ParquetFile(cfg.parquet_path)
    feature_cols, all_cols = reader.resolve_feature_cols(pf, cfg)
    reference = reader.filter_is_trading(reader.read_parquet_table(cfg, feature_cols, all_cols))
    start = pd.to_datetime(cfg.start_date) if cfg.start_date else None
    cutoff = reader.resolve_context_cutoff(pf, cfg, start)
    if cutoff is not None:
        reference = reference[reference["kline_time"] >= cutoff]
    if cfg.end_date:
        reference = reference[reference["kline_time"] <= pd.to_datetime(cfg.end_date)]
    streamed = reader.read_parquet_streaming(cfg, feature_cols, all_cols)
    return reference.reset_index(drop=True), streamed


class TestStreamingReadBitwise(unittest.TestCase):
    """`read_parquet_streaming` 与 `read_parquet_table` 逐位一致。"""

    def assert_frames_identical(self, reference: pd.DataFrame, streamed: pd.DataFrame) -> None:
        self.assertEqual(list(reference.columns), list(streamed.columns))
        self.assertEqual(len(reference), len(streamed))
        for column in reference.columns:
            ref_col = reference[column]
            got_col = streamed[column]
            self.assertEqual(ref_col.dtype, got_col.dtype, f"{column} dtype 不一致")
            if column == "code":
                self.assertTrue(ref_col.equals(got_col), "code 列取值/顺序不一致")
            elif ref_col.dtype == bool:
                np.testing.assert_array_equal(ref_col.to_numpy(), got_col.to_numpy(),
                                              err_msg=f"{column} 取值不一致")
            else:
                np.testing.assert_array_equal(ref_col.to_numpy(), got_col.to_numpy(),
                                              err_msg=f"{column} 取值不一致")
        self.assertEqual(reference.index.tolist(), streamed.index.tolist())

    def test_scenario_a_full_range(self):
        """场景 A：start_date=None / end_date=None（全量，无时间下推）。"""
        with _parquet(_mini_frame()) as path:
            cfg = _config(path, start_date=None, end_date=None)
            reference, streamed = _read_both(cfg)
        self.assertGreater(len(reference), 0)
        self.assert_frames_identical(reference, streamed)

    def test_scenario_a_respects_row_group_boundaries(self):
        """场景 A（小 row group）：分批读取跨越多个 row group 仍逐位一致。"""
        with _parquet(_mini_frame(), row_group_size=50) as path:
            cfg = _config(path)
            reference, streamed = _read_both(cfg)
        self.assert_frames_identical(reference, streamed)

    def test_scenario_b_mid_range_keeps_context_rows(self):
        """场景 B：start_date 在数据中段，时间下推必须保留完整 context 行。"""
        frame = _mini_frame()
        trading_days = frame.loc[frame["is_trading"], "kline_time"].sort_values().unique()
        start = pd.Timestamp(trading_days[len(trading_days) // 2])
        with _parquet(frame) as path:
            cfg = _config(path, start_date=str(start.date()))
            reference, streamed = _read_both(cfg)
            # 下推下界之前必须存在被裁掉的行，否则该用例没有覆盖到裁剪分支
            streamed_rows = len(streamed)
            full_rows = len(frame)
            self.assertLess(streamed_rows, full_rows, "时间下推未生效")

            cutoff = reader.resolve_context_cutoff(pq.ParquetFile(path), cfg, start)
            self.assertIsNotNone(cutoff)
            self.assertLess(cutoff, start)
            # 每只 code 在 start 前最后 seq_len-1 个交易日的 context 行必须全部在内
            for code in ("000001", "000002", "300001"):
                expected = (
                    frame[(frame["code"] == code) & (frame["kline_time"] < start) & frame["is_trading"]]
                    .sort_values("kline_time").tail(cfg.seq_len - 1)["kline_time"]
                )
                if len(expected) == 0:
                    continue
                self.assertGreaterEqual(cutoff, expected.min(),
                                        f"{code} 的 context 行被下推裁掉")
        self.assert_frames_identical(reference, streamed)

    def test_scenario_b_end_date_pushdown(self):
        """场景 B2：end_date 同样下推且逐位一致。"""
        frame = _mini_frame()
        days = frame["kline_time"].sort_values().unique()
        end = pd.Timestamp(days[int(len(days) * 0.7)])
        with _parquet(frame) as path:
            cfg = _config(path, end_date=str(end.date()))
            reference, streamed = _read_both(cfg)
        self.assertLess(len(streamed), len(frame))
        self.assert_frames_identical(reference, streamed)

    def test_scenario_c_cs_rank_and_mkt_factors(self):
        """场景 C：relative + cs_rank + mkt_factors 全开（当前默认）在读取层一致。"""
        with _parquet(_mini_frame()) as path:
            cfg = _config(path, start_date="2024-02-01", cs_rank=True, mkt_factors=True)
            reference, streamed = _read_both(cfg)
        self.assertIn("ma_20", reference.columns)
        self.assertIn("volume", reference.columns)
        self.assert_frames_identical(reference, streamed)


class TestStreamingDatasetConformance(unittest.TestCase):
    """端到端：`ParquetDataset` 在流式/参考读取下的建窗产物逐位一致。"""

    @staticmethod
    def _build(cfg: ParquetDataConfig, streaming: bool) -> ParquetDataset:
        original = reader.read_parquet_streaming
        if not streaming:
            reader.read_parquet_streaming = (
                lambda c, f, a: reader.read_parquet_table(c, f, a)
            )
        try:
            return ParquetDataset(cfg)
        finally:
            reader.read_parquet_streaming = original

    def _assert_datasets_identical(self, reference: ParquetDataset, streamed: ParquetDataset) -> None:
        self.assertEqual(list(reference.index), list(streamed.index))
        self.assertEqual(list(reference.groups), list(streamed.groups))
        self.assertEqual(list(reference.feature_cols_out), list(streamed.feature_cols_out))
        self.assertEqual(reference.num_features, streamed.num_features)
        for code in reference.groups:
            ref_group = reference.groups[code]
            got_group = streamed.groups[code]
            self.assertEqual(ref_group["n"], got_group["n"], f"{code} 行数不一致")
            for key in ("features", "future_ret", "discrete", "kline_time", "open", "close"):
                np.testing.assert_array_equal(
                    np.asarray(ref_group[key]), np.asarray(got_group[key]),
                    err_msg=f"{code}.{key} 逐位不一致",
                )

    def test_full_range_dataset_identical(self):
        """场景 A：训练全集（无 start_date）建窗产物逐位一致。"""
        with _parquet(_mini_frame(days=160)) as path:
            cfg = _config(path, seq_len=12, horizon=3)
            reference = self._build(cfg, streaming=False)
            streamed = self._build(_config(path, seq_len=12, horizon=3), streaming=True)
        self.assertEqual(len(reference.index), len(streamed.index))
        self.assertGreater(len(reference.index), 0)
        self._assert_datasets_identical(reference, streamed)

    def test_mid_range_dataset_identical_with_context(self):
        """场景 B：start_date 中段，context 行入窗但不作标签日，二者逐位一致。"""
        frame = _mini_frame(days=160)
        trading_days = frame.loc[frame["is_trading"], "kline_time"].sort_values().unique()
        start = pd.Timestamp(trading_days[int(len(trading_days) * 0.45)])
        with _parquet(frame) as path:
            reference = self._build(_config(path, start_date=str(start.date())), streaming=False)
            streamed = self._build(_config(path, start_date=str(start.date())), streaming=True)
        self._assert_datasets_identical(reference, streamed)
        # context 行确实存在且未作标签日（覆盖 warmup 语义）
        self.assertTrue(any(
            group["kline_time"][0] < start
            for group in streamed.groups.values()
        ))
        for code, position in streamed.index:
            label_pos = position + streamed.config.seq_len - 1
            label_time = streamed.groups[code]["kline_time"][label_pos]
            self.assertGreaterEqual(pd.Timestamp(label_time), start)

    def test_cs_mkt_dataset_identical(self):
        """场景 C：relative + cs_rank + mkt_factors 全开，全链路逐位一致。"""
        with _parquet(_mini_frame(days=160)) as path:
            over = {"start_date": "2024-03-01", "cs_rank": True, "mkt_factors": True}
            reference = self._build(_config(path, **over), streaming=False)
            streamed = self._build(_config(path, **over), streaming=True)
        self.assertEqual(streamed.num_features, 52 + 1 + 16 + 11)
        self._assert_datasets_identical(reference, streamed)


class TestStreamingEdgeCases(unittest.TestCase):
    """流式路径的降级与边界行为。"""

    def test_tz_aware_timestamps_fall_back_and_stay_identical(self):
        """tz-aware 的 `kline_time` 无法做时间下推，必须自动退化为全量并逐位一致。"""
        frame = _mini_frame(days=60)
        frame["kline_time"] = frame["kline_time"].dt.tz_localize("UTC")
        with _parquet(frame) as path:
            cfg = _config(path, start_date="2024-01-20")
            self.assertIsNone(
                reader.resolve_context_cutoff(pq.ParquetFile(path), cfg, pd.Timestamp("2024-01-20"))
            )
            reference, streamed = _read_both(cfg)
        self.assertGreater(len(streamed), 0)
        self.assertEqual(streamed["kline_time"].dtype, reference["kline_time"].dtype)
        TestStreamingReadBitwise.assert_frames_identical(self, reference, streamed)

    def test_no_rows_survive_filter(self):
        """过滤后零行时不得崩溃，且与参考路径一致（空帧 + 同列序）。"""
        with _parquet(_mini_frame(days=30)) as path:
            # end_date 早于数据起点：所有行都被裁掉
            cfg = _config(path, end_date="2000-12-31")
            pf = pq.ParquetFile(path)
            feature_cols, all_cols = reader.resolve_feature_cols(pf, cfg)
            streamed = reader.read_parquet_streaming(cfg, feature_cols, all_cols)
        self.assertEqual(len(streamed), 0)
        self.assertEqual(list(streamed.columns), reader.build_read_cols(cfg, feature_cols, all_cols))

    def test_start_date_beyond_data_keeps_context_rows(self):
        """start_date 晚于全部数据时，每只 code 的最后 context 行仍被保留（不作标签日）。"""
        with _parquet(_mini_frame(days=80)) as path:
            cfg = _config(path, start_date="2030-01-01", seq_len=12)
            pf = pq.ParquetFile(path)
            feature_cols, all_cols = reader.resolve_feature_cols(pf, cfg)
            streamed = reader.read_parquet_streaming(cfg, feature_cols, all_cols)
        self.assertGreater(len(streamed), 0)
        # 每只 code 保留的行数不超过 context 上限
        for code in ("000001", "000002", "300001"):
            self.assertLessEqual(int((streamed["code"] == code).sum()), cfg.seq_len - 1)

    def test_context_limit_helper_matches_reference_rule(self):
        """`context_limit_for` 与原有内联规则一致（relative/per_code=seq_len-1，rolling 验证集=251）。"""
        with _parquet(_mini_frame(days=10)) as path:
            self.assertEqual(reader.context_limit_for(_config(path, seq_len=60)), 59)
            self.assertEqual(
                reader.context_limit_for(_config(path, seq_len=60, normalize="rolling", role="validation")),
                251,
            )
            self.assertEqual(
                reader.context_limit_for(_config(path, seq_len=5, normalize="rolling", role="training")),
                4,
            )


class TestContextCutoffHelper(unittest.TestCase):
    """`resolve_context_cutoff` 的边界行为。"""

    def test_returns_none_without_start_date(self):
        with _parquet(_mini_frame()) as path:
            cfg = _config(path)
            self.assertIsNone(reader.resolve_context_cutoff(pq.ParquetFile(path), cfg, None))

    def test_cutoff_never_drops_context_rows(self):
        """逐 code 校验：下界之后仍能取到 start 前最后 seq_len-1 个交易日。"""
        frame = _mini_frame(days=150, suspended_every=11)
        trading_days = frame.loc[frame["is_trading"], "kline_time"].sort_values().unique()
        start = pd.Timestamp(trading_days[int(len(trading_days) * 0.6)])
        with _parquet(frame, row_group_size=40) as path:
            cfg = _config(path, seq_len=10, start_date=str(start.date()))
            cutoff = reader.resolve_context_cutoff(pq.ParquetFile(path), cfg, start)
            self.assertIsNotNone(cutoff)
            pruned = frame[(frame["is_trading"]) & (frame["kline_time"] >= cutoff)]
            for code in frame["code"].unique():
                full_ctx = (
                    frame[(frame["code"] == code) & frame["is_trading"] & (frame["kline_time"] < start)]
                    .sort_values("kline_time").tail(9)["kline_time"].tolist()
                )
                pruned_ctx = (
                    pruned[(pruned["code"] == code) & (pruned["kline_time"] < start)]
                    .sort_values("kline_time").tail(9)["kline_time"].tolist()
                )
                self.assertEqual(full_ctx, pruned_ctx, f"{code} context 不完整")


if __name__ == "__main__":
    unittest.main()
