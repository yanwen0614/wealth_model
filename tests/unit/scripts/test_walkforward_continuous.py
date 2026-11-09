"""连续账户纯函数单测：并集缓存拼接、折边界切片不产生「余仓折现」。

另覆盖 ``--fold-set`` 折集分派：折表、``benchmark_declared_span`` 首末端点、
``payload`` 披露字段与默认产物根。折集用例用 mock 替掉引擎/行情读取，不跑训练或回测。
"""

from __future__ import annotations

import tempfile
import unittest
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pandas as pd
from backtest_core.contracts.account import AccountSnapshot, PositionSnapshot

from scripts.research.walkforward_continuous import (
    DEFAULT_OUT,
    DEFAULT_OUT_BY_FOLD_SET,
    build_union_cache,
    continuous_account,
    fold_names_of,
    resolve_fold_set,
    slice_fold_boundaries,
)
from scripts.research.walkforward_folds import ACCEPTANCE_FOLDS
from scripts.research.walkforward_folds_v2 import ACCEPTANCE_FOLDS_V2, FOLD_NAMES_V2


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


class FoldSetDispatchTest(unittest.TestCase):
    """``--fold-set`` 决定折表与声明基准窗；引擎/行情全部 mock，不跑回测。"""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory(prefix="wf_cont_foldset_")
        self.root = Path(self.tmp.name)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_resolve_fold_set(self) -> None:
        self.assertEqual(resolve_fold_set("d0"), ACCEPTANCE_FOLDS)
        self.assertEqual(len(resolve_fold_set("d0")), 8)
        self.assertEqual(resolve_fold_set("v2"), ACCEPTANCE_FOLDS_V2)
        self.assertEqual(len(resolve_fold_set("v2")), 10)
        self.assertEqual(fold_names_of("v2"), FOLD_NAMES_V2)
        with self.assertRaisesRegex(ValueError, "未知折集"):
            resolve_fold_set("v3")

    def test_default_out_root_by_fold_set(self) -> None:
        self.assertEqual(DEFAULT_OUT_BY_FOLD_SET["d0"], "logs/walkforward")
        self.assertEqual(DEFAULT_OUT, "logs/walkforward/continuous_account.json")
        self.assertEqual(
            DEFAULT_OUT_BY_FOLD_SET["v2"], "logs/walkforward_v2_continuous_fullcalendar")
        self.assertNotEqual(DEFAULT_OUT_BY_FOLD_SET["d0"], DEFAULT_OUT_BY_FOLD_SET["v2"])

    def test_parser_exposes_fold_set(self) -> None:
        from scripts.research.walkforward_continuous import _build_parser

        parser = _build_parser()
        args = parser.parse_args([])
        self.assertEqual(args.fold_set, "d0")
        self.assertIsNone(args.out_root)
        help_text = parser.format_help()
        self.assertIn("--fold-set", help_text)
        self.assertIn("v2", help_text)

    def _run(self, fold_set: str) -> dict:
        import scripts.research.walkforward_continuous as wc

        folds = resolve_fold_set(fold_set)
        index_days = [day.date() for day in pd.bdate_range("2019-01-02", "2026-06-30")]
        index_dates = np.asarray(index_days, dtype="datetime64[D]")
        index_close = np.linspace(3000.0, 4000.0, len(index_days))

        signal_days: list[date] = []
        for fold in folds:
            window = pd.bdate_range(fold.test_start, fold.test_end)
            signal_days.append(window[0].date())
        paths = []
        for fold, day in zip(folds, signal_days, strict=True):
            path = self.root / f"{fold.name}.npz"
            _write_npz(path, [day], 0.1)
            paths.append(path)

        calendar = [day.date() for day in pd.bdate_range(signal_days[0], signal_days[-1])]
        snapshots = tuple(
            _snapshot(day, cash=1_000_000.0 + index, shares=0, price=0.0)
            for index, day in enumerate(calendar)
        )
        outcome = SimpleNamespace(
            result=SimpleNamespace(account_snapshots=snapshots, trades=()),
            evaluation_date=None, end_state={}, account_semantics={},
        )

        class _States:
            def __init__(self, *args, **kwargs) -> None:
                pass

            def diagnose(self, *, calendar):
                return {"states_gate": {
                    "state_coverage": "assumed_closed_world",
                    "st_verification": "unverifiable",
                    "formal_acceptance": "hypothesis_only",
                }}

        bundle = SimpleNamespace(roster={}, ex_references={}, provider=None, diagnostics={})
        out_root = self.root / fold_set
        with mock.patch.multiple(
            wc,
            load_index=mock.Mock(return_value=(index_dates, index_close)),
            build_execution_calendar=mock.Mock(return_value=calendar),
            load_action_bundle=mock.Mock(return_value=bundle),
            RawExecutionStateLookup=_States,
            run_cnn_backtest=mock.Mock(return_value=outcome),
            _provider_market=mock.Mock(return_value=None),
            build_account_semantics=mock.Mock(return_value={}),
        ):
            return continuous_account(
                preds_paths=paths, out_root=out_root, fold_set=fold_set)

    def test_v2_declared_span_is_10_fold_coverage(self) -> None:
        payload = self._run("v2")
        self.assertEqual(payload["fold_set"], "v2")
        self.assertEqual(payload["fold_names"], list(FOLD_NAMES_V2))
        self.assertEqual(len(payload["fold_names"]), 10)
        declared = payload["benchmark_declared_span"]
        self.assertEqual((declared["start"], declared["end"]),
                         ("2020-10-01", "2025-09-30"))

    def test_d0_declared_span_unchanged(self) -> None:
        payload = self._run("d0")
        self.assertEqual(payload["fold_set"], "d0")
        self.assertEqual(payload["fold_names"], ["F1", "F2", "F3", "F4",
                                                 "F5", "F6", "F7", "F8"])
        declared = payload["benchmark_declared_span"]
        self.assertEqual((declared["start"], declared["end"]),
                         ("2021-10-01", "2025-09-30"))

    def test_fold_slices_follow_fold_set(self) -> None:
        d0 = self._run("d0")
        v2 = self._run("v2")
        self.assertEqual([block["fold"] for block in d0["fold_slices"]],
                         ["F1", "F2", "F3", "F4", "F5", "F6", "F7", "F8"])
        self.assertEqual([block["fold"] for block in v2["fold_slices"]],
                         list(FOLD_NAMES_V2))


if __name__ == "__main__":
    unittest.main()
