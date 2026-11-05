"""训练样本量实测单测：口径必须与 ``data/reader.py`` 建窗一致（mini parquet，不读 Z 盘）。"""

from __future__ import annotations

import os
import tempfile
import unittest

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from scripts.research.walkforward_sample_counts import count_windows


def _make_frame(start: str = "2020-01-01", days: int = 12) -> pd.DataFrame:
    dates = pd.date_range(start, periods=days, freq="D")
    rows = []
    for code, base in (("000001.SZ", 10.0), ("000002.SZ", 20.0)):
        for i, day in enumerate(dates):
            rows.append({
                "code": code,
                "kline_time": day,
                "open": base + i,
                "is_trading": True,
            })
    return pd.DataFrame(rows)


class TestCountWindows(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmpdir = tempfile.mkdtemp(prefix="wf_samples_")
        cls.parquet_path = os.path.join(cls.tmpdir, "mini.parquet")
        pq.write_table(pa.Table.from_pandas(_make_frame(), preserve_index=False),
                       cls.parquet_path)

    def test_context_rows_never_come_from_label_day(self):
        """start 前的 context 行可入窗，但标签位落在 context 上的窗口必须被剔除。

        构造：12 日、start=第 5 日（索引 4）、seq_len=3、horizon=1。
        context 上限 = max(seq_len-1, 1) = 2 → 保留索引 2、3（01-03/01-04）两行在窗口前。
        组内 n=10，max_s = 10-3-1 = 6，s=0..5，label_pos = s+2 ∈ 索引 2..7，
        全部不在 context 中 → 每只股票 6 个有效窗口（共 12）。
        """
        result = count_windows(self.parquet_path, train_start="2020-01-05",
                               train_end="2020-01-12", seq_len=3, horizon=1,
                               max_windows_per_code=None)
        self.assertEqual(result["n_codes"], 2)
        self.assertEqual(result["windows_before_downsample"], 12)  # 2 只 × 6
        self.assertEqual(result["windows_after_downsample"], 12)
        self.assertEqual(result["windows_per_code_mean_before"], 6.0)
        self.assertFalse(result["downsample_triggered"])

    def test_first_label_day_never_before_train_start(self):
        """warmup context 只作窗口输入：最早就位标签日必须 ≥ train_start。

        relative 下列 context 上限 = ``seq_len-1``，而最早标签位偏移恰为 ``seq_len-1``，
        因此标签位结构上不可能落在 context 行；本测试把这个不变式钉死在实测脚本上
        （若将来 context 上限或标签对齐被改动，样本量统计会立刻暴露）。
        """
        for seq_len, start in ((3, "2020-01-05"), (6, "2020-01-07"), (5, "2020-01-04")):
            result = count_windows(self.parquet_path, train_start=start,
                                   train_end="2020-01-12", seq_len=seq_len, horizon=1,
                                   max_windows_per_code=None)
            self.assertGreaterEqual(result["first_label_day"], start,
                                    f"seq_len={seq_len} start={start}")
            self.assertLessEqual(result["last_label_day"], "2020-01-12")

    def test_downsample_cap_applies_per_code(self):
        result = count_windows(self.parquet_path, train_start="2020-01-05",
                               train_end="2020-01-12", seq_len=3, horizon=1,
                               max_windows_per_code=2)
        self.assertEqual(result["windows_before_downsample"], 12)
        self.assertEqual(result["windows_after_downsample"], 4)
        self.assertTrue(result["downsample_triggered"])
        self.assertEqual(result["codes_at_cap"], 2)

    def test_end_date_truncates_label(self):
        """train_end 之外的标签不可见：窗口必须止于 end_date 之前 horizon+1 天。"""
        short = count_windows(self.parquet_path, train_start="2020-01-05",
                              train_end="2020-01-09", seq_len=3, horizon=1,
                              max_windows_per_code=None)
        # 行 01-03..01-09 共 7 行；max_s = 7-3-1 = 3；s=0..2 全部有效 → 3 窗口/股 = 6。
        self.assertEqual(short["windows_before_downsample"], 6)


if __name__ == "__main__":
    unittest.main()
