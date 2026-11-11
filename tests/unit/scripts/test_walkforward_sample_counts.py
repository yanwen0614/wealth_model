"""训练样本量实测单测：口径必须与 ``data/reader.py`` 建窗一致（mini parquet，不读 Z 盘）。"""

from __future__ import annotations

import os
import tempfile
import unittest

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from scripts.research.walkforward_fullcalendar import resolve_folds as fc_resolve_folds
from scripts.research.walkforward_fullcalendar import resolve_roots
from scripts.research.walkforward_sample_counts import _build_parser, count_windows, resolve_folds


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


class TestReportProtocolLabel(unittest.TestCase):
    """``main`` 报告必须如实写实际派生协议，不得对 v2 写死 expanding（不扫大 parquet）。"""

    def _run(self, argv: list[str]) -> tuple[dict, str]:
        import io
        from contextlib import redirect_stdout
        from unittest import mock

        from scripts.research import walkforward_sample_counts as sc

        def _fake_report(path, folds, *, seq_len, horizon, max_windows_per_code,
                         comparisons=None):
            return {"folds": {}, "parquet": path, "seq_len": seq_len,
                    "horizon": horizon}

        buffer = io.StringIO()
        out_path = os.path.join(tempfile.mkdtemp(prefix="wf_label_"), "r.json")
        with mock.patch.object(sc, "sample_report", side_effect=_fake_report), \
                redirect_stdout(buffer):
            rc = sc.main(["--parquet", "x.parquet", "--out", out_path, *argv])
        self.assertEqual(rc, 0)
        import json

        with open(out_path, encoding="utf-8") as handle:
            report = json.load(handle)
        return report, buffer.getvalue()

    def test_v2_half_year_reports_half_year(self):
        report, output = self._run(["--fold-set", "v2", "--protocol", "half_year"])
        self.assertEqual(report["train_protocol"], "half_year")
        self.assertEqual(report["fold_set"], "v2")
        self.assertIn("v2-half_year", output)

    def test_v2_expanding_reports_expanding(self):
        report, output = self._run(["--fold-set", "v2", "--protocol", "expanding"])
        self.assertEqual(report["train_protocol"], "expanding")
        self.assertIn("v2-expanding", output)

    def test_d0_reports_actual_protocol(self):
        report, _ = self._run(["--fold-set", "d0", "--protocol", "half_year"])
        self.assertEqual(report["train_protocol"], "half_year")
        report, _ = self._run(["--fold-set", "d0", "--protocol", "expanding"])
        self.assertEqual(report["train_protocol"], "expanding")


class TestFoldSetSelection(unittest.TestCase):
    """折集选择：v2 折表解析与 fullcalendar 默认目录（不读 parquet、不跑推理）。"""

    def test_parser_exposes_fold_set(self):
        parser = _build_parser()
        args = parser.parse_args(["--parquet", "x.parquet"])
        self.assertEqual(args.fold_set, "d0")
        args = parser.parse_args(["--parquet", "x.parquet", "--fold-set", "v2"])
        self.assertEqual(args.fold_set, "v2")

    def test_v2_expanding_folds_start_2015_07_01(self):
        folds = resolve_folds("v2", protocol="expanding")
        self.assertEqual([fold.name for fold in folds], [f"F{i}" for i in range(1, 11)])
        for fold in folds:
            self.assertEqual(fold.train_start, "2015-07-01", fold.name)

    def test_v2_half_year_folds_follow_protocol(self):
        """v2 折表按协议派生：half_year 下 train_start = train_end 前 6 个日历月。"""
        from scripts.research.walkforward_folds import half_year_train_start

        folds = resolve_folds("v2", protocol="half_year")
        self.assertEqual([fold.name for fold in folds], [f"F{i}" for i in range(1, 11)])
        for fold in folds:
            self.assertEqual(fold.train_start, half_year_train_start(fold.train_end),
                             fold.name)

    def test_d0_folds_resolve_still_uses_protocol(self):
        folds = resolve_folds("d0", protocol="expanding")
        self.assertEqual([fold.name for fold in folds], [f"F{i}" for i in range(1, 11)])
        for fold in folds:
            self.assertEqual(fold.train_start, "2013-01-01", fold.name)

    def test_fullcalendar_v2_defaults_do_not_touch_d0(self):
        self.assertEqual(resolve_roots("d0", None, None),
                         ("logs/walkforward_d0_fullcalendar", "logs/walkforward_d0"))
        out_root, old_root = resolve_roots("v2", None, None)
        self.assertEqual((out_root, old_root),
                         ("logs/walkforward_v2_fullcalendar", "logs/walkforward_v2"))
        self.assertNotIn("d0", out_root)
        self.assertNotIn("d0", old_root)
        # 显式传入的值优先，不被折集默认覆盖。
        self.assertEqual(resolve_roots("d0", "a", "b"), ("a", "b"))

    def test_fullcalendar_v2_default_folds_are_ten(self):
        folds = fc_resolve_folds("v2", None)
        self.assertEqual(folds, [f"F{i}" for i in range(1, 11)])
        self.assertEqual(fc_resolve_folds("d0", None), [f"F{i}" for i in range(1, 9)])

    def test_fullcalendar_parser_fold_set_default(self):
        from scripts.research.walkforward_fullcalendar import _build_parser

        parser = _build_parser()
        args = parser.parse_args([])
        self.assertEqual(args.fold_set, "d0")
        self.assertIsNone(args.out_root)
        self.assertIsNone(args.old_root)
        self.assertEqual(args.fold_set, "d0")
        # 默认（None）经 resolve_roots 后为折集对应目录，v2 不含 d0。
        out_root, old_root = resolve_roots("v2", args.out_root, args.old_root)
        self.assertNotIn("d0", out_root)
        self.assertNotIn("d0", old_root)
        self.assertTrue(out_root.endswith("walkforward_v2_fullcalendar"))


if __name__ == "__main__":
    unittest.main()

