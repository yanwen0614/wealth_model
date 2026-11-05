"""连续账户纯函数单测：并集缓存拼接、折边界切片不产生「余仓折现」。

不跑引擎：``build_union_cache`` 只拼 npz，``slice_fold_boundaries`` 只切已有快照。
"""

from __future__ import annotations

import tempfile
import unittest
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np
from backtest_core.contracts.account import AccountSnapshot, PositionSnapshot

from scripts.research.walkforward_continuous import (
    build_union_cache,
    slice_fold_boundaries,
)


@dataclass(frozen=True)
class _Fold:
    name: str
    test_start: str
    test_end: str


def _write_npz(path: Path, days: list[date], score: float) -> None:
    dates = np.asarray(days, dtype="datetime64[D]")
    np.savez(
        path,
        exp_ret=np.full(len(days), score),
        true_ret=np.zeros(len(days)),
        dates=dates,
        codes=np.asarray(["A.SZ"] * len(days)),
    )


def _snapshot(day: date, *, cash: float, shares: int, price: float) -> AccountSnapshot:
    market_value = shares * price
    positions = {}
    if shares:
        positions["A.SZ"] = PositionSnapshot(
            shares=shares, cost=price, price=price, market_value=market_value)
    return AccountSnapshot(date=day, cash=cash, positions=positions, nav=cash + market_value)


class UnionCacheTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory(prefix="wf_cont_")
        self.root = Path(self.tmp.name)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_concatenates_folds_in_date_order(self) -> None:
        first = self.root / "F1.npz"
        second = self.root / "F2.npz"
        _write_npz(first, [date(2024, 1, 3), date(2024, 1, 4)], 0.1)
        _write_npz(second, [date(2024, 1, 5), date(2024, 1, 8)], 0.2)
        cache = build_union_cache([second, first])
        days = np.asarray(cache["dates"]).astype("datetime64[D]").tolist()
        self.assertEqual([str(day) for day in days],
                         ["2024-01-03", "2024-01-04", "2024-01-05", "2024-01-08"])
        self.assertEqual(list(cache["exp_ret"]), [0.1, 0.1, 0.2, 0.2])

    def test_overlapping_days_fail(self) -> None:
        first = self.root / "F1.npz"
        second = self.root / "F2.npz"
        _write_npz(first, [date(2024, 1, 3), date(2024, 1, 4)], 0.1)
        _write_npz(second, [date(2024, 1, 4), date(2024, 1, 5)], 0.2)
        with self.assertRaisesRegex(ValueError, "日期重叠"):
            build_union_cache([first, second])


class SliceBoundariesTest(unittest.TestCase):
    def test_carried_positions_are_not_converted_to_cash(self) -> None:
        calendar = [date(2024, 1, 2), date(2024, 1, 3), date(2024, 1, 4),
                    date(2024, 1, 5), date(2024, 1, 8)]
        folds = (_Fold("F1", "2024-01-02", "2024-01-03"),
                 _Fold("F2", "2024-01-04", "2024-01-08"))
        snapshots = [
            _snapshot(calendar[0], cash=1_000.0, shares=0, price=0.0),
            _snapshot(calendar[1], cash=0.0, shares=100, price=11.0),
            _snapshot(calendar[2], cash=0.0, shares=100, price=11.0),
            _snapshot(calendar[3], cash=0.0, shares=100, price=12.0),
            _snapshot(calendar[4], cash=1_200.0, shares=0, price=0.0),
        ]
        blocks = slice_fold_boundaries(
            snapshots, trades=(), calendar=calendar, folds=folds, initial_capital=1_000.0)
        self.assertEqual([block["fold"] for block in blocks], ["F1", "F2"])
        # F1 末为持仓 100 股，F2 起点必须是同一批持仓，不是 1,100 元现金
        self.assertEqual(blocks[0]["residual_positions"], {"A.SZ": 100})
        self.assertEqual(blocks[1]["carried_in_positions"], {"A.SZ": 100})
        self.assertAlmostEqual(blocks[1]["start_capital"], 1_100.0)
        self.assertAlmostEqual(blocks[1]["end_nav"], 1_200.0)
        self.assertAlmostEqual(blocks[1]["nav_total_return"], 1_200.0 / 1_100.0 - 1.0)
        self.assertFalse(blocks[1]["semantics"]["residual_is_cash"])

    def test_uncovered_fold_is_skipped_not_faked(self) -> None:
        calendar = [date(2024, 1, 2), date(2024, 1, 3)]
        folds = (_Fold("F1", "2024-01-02", "2024-01-03"),
                 _Fold("F2", "2024-02-01", "2024-02-29"))
        snapshots = [_snapshot(calendar[0], cash=1_000.0, shares=0, price=0.0),
                     _snapshot(calendar[1], cash=1_000.0, shares=0, price=0.0)]
        blocks = slice_fold_boundaries(
            snapshots, trades=(), calendar=calendar, folds=folds, initial_capital=1_000.0)
        self.assertEqual([block["fold"] for block in blocks], ["F1"])

    def test_signal_days_anchor_folds_instead_of_calendar(self) -> None:
        # 只跑单折时，锚点日（前一日历日）会落在上一折的声明窗内；按信号日定边界，
        # 不能把 1 天的空壳算成上一折。
        calendar = [date(2024, 1, 2), date(2024, 1, 3), date(2024, 1, 4)]
        folds = (_Fold("F1", "2024-01-02", "2024-01-03"),
                 _Fold("F2", "2024-01-04", "2024-01-05"))
        snapshots = [_snapshot(day, cash=1_000.0, shares=0, price=0.0) for day in calendar]
        blocks = slice_fold_boundaries(
            snapshots, trades=(), calendar=calendar, folds=folds,
            signal_days=[date(2024, 1, 4)], initial_capital=1_000.0)
        self.assertEqual([block["fold"] for block in blocks], ["F2"])
        self.assertEqual(blocks[0]["start_date"], "2024-01-04")
        self.assertEqual(blocks[0]["carried_in_positions"], {})


if __name__ == "__main__":
    unittest.main()
