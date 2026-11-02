"""滚动验证基准口径单测：声明窗 vs 实际窗、期数口径、matched/continuous 聚合。

全部用合成指数与合成折行，不读 Z 盘、不跑回测（walkforward_period 纯函数）。
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from scripts.research.walkforward_eval import (
    STRATEGY_DAYS_PER_YEAR,
    annualized_from_nav,
    annualized_from_total_return,
    benchmark_window,
)
from scripts.research.walkforward_period import fold_rows, summarize_period


def _index(n: int = 260, start: str = "2024-01-01", base: float = 1000.0,
           daily: float = 0.001):
    dates = (np.asarray(start, dtype="datetime64[D]")
             + np.arange(n).astype("timedelta64[D]"))
    close = base * (1.0 + daily) ** np.arange(n)
    return dates, close


class TestAnnualizedBasis(unittest.TestCase):
    def test_nav_uses_intervals_not_points(self):
        # 3 个净值点 → 2 个收益区间；翻 1.21 倍按 2 区间年化
        nav = [1.0, 1.1, 1.21]
        self.assertAlmostEqual(annualized_from_nav(nav, trading_days_per_year=2),
                               1.21 ** (2 / 2) - 1.0, places=12)

    def test_total_return_uses_explicit_periods(self):
        self.assertAlmostEqual(
            annualized_from_total_return(0.21, periods=2, trading_days_per_year=2), 0.21)
        # periods<=0 或非有限 → 0.0（无区间可折算）
        self.assertEqual(annualized_from_total_return(0.21, periods=0), 0.0)

    def test_default_days_per_year_is_242(self):
        self.assertEqual(STRATEGY_DAYS_PER_YEAR, 242)
        nav = [1.0, 1.21, 1.21 * 1.1]
        expected = (1.0 * 1.21 * 1.1) ** (242 / 2) - 1.0
        self.assertAlmostEqual(annualized_from_nav(nav), expected, places=9)


class TestBenchmarkWindow(unittest.TestCase):
    def test_declared_window_not_truncated(self):
        """声明窗取区间内全部指数交易日，不因信号窗截断。"""
        dates, close = _index(n=30)
        declared = benchmark_window(dates, close, "2024-01-05", "2024-01-24")
        self.assertEqual(declared["n_days"], 20)
        self.assertEqual(declared["n_periods"], 19)
        self.assertAlmostEqual(declared["cumulative"],
                               float(close[23] / close[4] - 1.0), places=12)
        self.assertAlmostEqual(declared["annual"],
                               (close[23] / close[4]) ** (242 / 19) - 1.0, places=9)

    def test_actual_window_is_subset(self):
        dates, close = _index(n=30)
        declared = benchmark_window(dates, close, "2024-01-01", "2024-01-30")
        actual = benchmark_window(dates, close, "2024-01-01", "2024-01-17")
        self.assertLess(actual["n_days"], declared["n_days"])
        self.assertLess(actual["n_periods"], declared["n_periods"])

    def test_degenerate_window_returns_zero(self):
        dates, close = _index(n=5)
        out = benchmark_window(dates, close, "2024-01-03", "2024-01-03")
        self.assertEqual(out["n_days"], 1)
        self.assertEqual(out["n_periods"], 0)
        self.assertEqual(out["annual"], 0.0)


def _write_fold(root: Path, name: str, *, declared, actual, total_return, annual,
                peak=10, engine_annual=None):
    fold_dir = root / name
    fold_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "fold": {"name": name, "test_start": declared[0], "test_end": declared[1]},
        "preds": "preds.npz",
        "test_days": actual[2],
        "test_window_actual": {"start": actual[0], "end": actual[1],
                               "n_days": actual[2], "n_periods": actual[2] - 1},
        "primary": {"target": {
            "annualized_return": annual,
            "annualized_return_engine": engine_annual if engine_annual is not None else annual,
            "total_return": total_return,
            "excess": 0.0, "excess_actual": 0.0,
            "sharpe": 0.0, "max_drawdown": 0.0, "turnover": 0.0,
            "peak_holdings": peak}},
    }
    (fold_dir / "backtest.json").write_text(json.dumps(payload), encoding="utf-8")


class TestPeriodSummary(unittest.TestCase):
    """matched：两边都跳过空档；continuous：基准含空档、策略折间持现。"""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix="wf_period_")
        self.root = Path(self._tmp.name)
        # 指数 20 个交易日，日收益 0.5%；折间空档期指数继续走。
        self.dates, self.close = _index(n=20, daily=0.005)

    def tearDown(self):
        self._tmp.cleanup()

    def _rows(self):
        # 折 F1：声明窗 1-1..1-10，实际窗 1-1..1-8（后 2 天被标签截断）
        # 折 F2：声明窗 1-11..1-20，实际窗 1-13..1-18（前 2 天 + 后 2 天空档）
        _write_fold(self.root, "F1", declared=("2024-01-01", "2024-01-10"),
                    actual=("2024-01-01", "2024-01-08", 8), total_return=0.10,
                    annual=(1.10 ** (242 / 7)) - 1.0)
        _write_fold(self.root, "F2", declared=("2024-01-11", "2024-01-20"),
                    actual=("2024-01-13", "2024-01-18", 6), total_return=0.20,
                    annual=(1.20 ** (242 / 5)) - 1.0)
        return fold_rows(self.root, mode="target", index_dates=self.dates,
                         index_close=self.close)

    def test_fold_rows_read_payload_and_benchmarks(self):
        rows = self._rows()
        self.assertEqual([row["fold"] for row in rows], ["F1", "F2"])
        self.assertEqual(rows[0]["actual"]["truncated_days"], 2)
        self.assertEqual(rows[1]["actual"]["truncated_days"], 4)
        # 声明窗基准 = close(第10天)/close(第1天)，含截断日与空档
        self.assertAlmostEqual(rows[0]["benchmark_declared"]["cumulative"],
                               float(self.close[9] / self.close[0] - 1.0), places=12)
        self.assertAlmostEqual(rows[0]["benchmark_actual"]["cumulative"],
                               float(self.close[7] / self.close[0] - 1.0), places=12)
        self.assertAlmostEqual(rows[1]["benchmark_declared"]["cumulative"],
                               float(self.close[19] / self.close[10] - 1.0), places=12)

    def test_matched_skips_gaps_and_continuous_includes_them(self):
        summary = summarize_period(self._rows(), self.dates, self.close,
                                   trading_days_per_year=242)
        matched = summary["matched"]
        # matched 区间数 = (8-1) + (6-1) = 12；策略累计 = 1.10*1.20-1
        self.assertEqual(matched["periods"], 12)
        self.assertAlmostEqual(matched["strategy_cumulative"], 1.10 * 1.20 - 1.0, places=12)
        # matched 基准累计 = 实际窗指数连乘（空档两边都跳过）
        bench_matched = (self.close[7] / self.close[0]) * (self.close[17] / self.close[12])
        self.assertAlmostEqual(matched["benchmark_cumulative"],
                               float(bench_matched - 1.0), places=12)

        continuous = summary["continuous"]
        # continuous 区间数 = 全跨度 2024-01-01..2024-01-20 = 19
        self.assertEqual(continuous["periods"], 19)
        self.assertAlmostEqual(continuous["strategy_cumulative"],
                               matched["strategy_cumulative"], places=12)
        # continuous 基准 = 全跨度连续持有 = close(第20天)/close(第1天)
        self.assertAlmostEqual(continuous["benchmark_cumulative"],
                               float(self.close[19] / self.close[0] - 1.0), places=12)
        # 空档被显式标注：A→B 之间 1-09..1-12 共 4 个交易日（1-9,1-10 是 A 截断日，
        # 1-11,1-12 是 B 未开始日）
        self.assertEqual(summary["gaps"][0]["n_gap_days"], 4)
        self.assertEqual(summary["gap_days_total"], 4)

    def test_actual_window_outside_declared_rejected(self):
        _write_fold(self.root, "F1", declared=("2024-01-11", "2024-01-20"),
                    actual=("2024-01-05", "2024-01-18", 14), total_return=0.1, annual=0.1)
        with self.assertRaises(ValueError):
            fold_rows(self.root, mode="target", index_dates=self.dates,
                      index_close=self.close)

    def test_excess_align_uses_declared_period_count(self):
        """期数对齐：策略累计收益摊到声明窗区间数，比 own-periods 年化更低（更保守）。"""
        rows = self._rows()
        f1 = rows[0]
        # 策略自有 7 个区间，声明窗 9 个区间 → 用同一累计收益、更多区间折算，年化更低
        own_expected = (1.10 ** (242 / 7)) - 1.0
        aligned_expected = (1.10 ** (242 / 9)) - 1.0
        self.assertAlmostEqual(f1["annual"], own_expected, places=12)
        self.assertAlmostEqual(f1["annual_aligned"], aligned_expected, places=12)
        self.assertLess(f1["annual_aligned"], f1["annual"])
        self.assertAlmostEqual(
            f1["excess_align"],
            aligned_expected - f1["benchmark_declared"]["annual"], places=12)

    def test_continuous_decomposes_into_matched_gaps_and_boundaries(self):
        """对账：matched 基准 × 空档 × 首尾边界 = 连续持有基准（浮点残差 ~0）。"""
        summary = summarize_period(self._rows(), self.dates, self.close,
                                   trading_days_per_year=242)
        self.assertAlmostEqual(summary["decomposition_residual"], 0.0, places=12)
        # 本夹具首折从声明窗第一天开始（头部只有 1 天），末折实际止于 1-18、声明到 1-20
        self.assertEqual(summary["boundaries"]["head"]["n_days"], 1)
        self.assertEqual(summary["boundaries"]["tail"]["n_days"], 3)
        self.assertAlmostEqual(
            summary["boundary_benchmark_cumulative"],
            float((self.close[19] / self.close[17]) - 1.0), places=12)
        self.assertEqual(summary["gap_days_total"], 4)
        self.assertEqual(summary["gap_intervals_total"], 5)


if __name__ == "__main__":
    unittest.main()
