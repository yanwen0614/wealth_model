"""ledger 透传与判据 #3 并集重建的单测（纯 mock / 临时 jsonl，不读数据、不训练）。

覆盖：
- ``_run_fold_backtest`` 不传 ledger 时 ``run_cnn_backtest`` 收到 ``ledger_path=None``；
- 传入时原样透传（``context`` 两条分支各一）；
- ``c3_union_from_ledger`` 的并集口径：``union > positions`` 与 ``union == positions``
  两种情形都能识别，并区分逐事件 / pre+post / 逐日决策三个 scope。
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from scripts.research.c3_union_from_ledger import (
    LedgerValidationError,
    load_ledger,
    occupied_codes,
    state_counts,
    summarize_ledger,
)
from scripts.research.walkforward_eval import (
    PRIMARY_TARGET,
    _build_parser,
    _primary_target_combo,
    _run_fold_backtest,
)


def _state(*, positions=None, locked=None, entitlements=None):
    return {
        "positions": positions or {},
        "locked": locked or {},
        "unlisted_entitlements": entitlements or {},
    }


def _ledger_row(*, phase, sequence_no, day, pre, post, event_id="run:execution:1"):
    return {
        "phase": phase,
        "event_id": f"{event_id}:{sequence_no}",
        "sequence_no": sequence_no,
        "trading_date": day,
        "pre_state": pre,
        "post_state": post,
    }


class TestRunFoldBacktestLedgerPassthrough(unittest.TestCase):
    def _call(self, **kwargs):
        with mock.patch("scripts.research.walkforward_eval.run_cnn_backtest") as fake:
            fake.return_value = "OUTCOME"
            result = _run_fold_backtest(
                {"codes": []}, parquet="p.parquet", mode="target",
                context=None, raw_market_dir="raw", **kwargs)
        return result, fake

    def test_default_none_is_forwarded_as_none(self):
        result, fake = self._call()
        self.assertEqual(result, "OUTCOME")
        self.assertIsNone(fake.call_args.kwargs["ledger_path"])
        self.assertIsNone(fake.call_args.kwargs["raw_trades_path"])

    def test_explicit_paths_are_forwarded_without_context(self):
        _, fake = self._call(ledger_path="a/ledger.jsonl",
                             raw_trades_path="a/trades_raw.jsonl")
        self.assertEqual(fake.call_args.kwargs["ledger_path"], "a/ledger.jsonl")
        self.assertEqual(fake.call_args.kwargs["raw_trades_path"], "a/trades_raw.jsonl")

    def test_explicit_paths_are_forwarded_with_context(self):
        context = mock.MagicMock()
        context.calendar = ["2021-01-01"]
        context.evaluation_end = None
        context.states = object()
        context.actions = object()
        context.execution_config = object()
        context.period_id = "F1"
        with mock.patch("scripts.research.walkforward_eval.run_cnn_backtest") as fake:
            fake.return_value = "OUTCOME"
            _run_fold_backtest(
                {"codes": []}, parquet="p.parquet", mode="target",
                context=context, raw_market_dir="raw", fee_mode="historical",
                ledger_path=Path("b/ledger.jsonl"))
        kwargs = fake.call_args.kwargs
        self.assertEqual(kwargs["ledger_path"], Path("b/ledger.jsonl"))
        self.assertIsNone(kwargs["raw_trades_path"])
        self.assertIs(kwargs["execution_calendar"], context.calendar)
        self.assertIs(kwargs["verified_execution_states"], context.states)


class TestPrimaryTargetCombo(unittest.TestCase):
    def test_default_grid_uses_preregistered_primary(self):
        combos = [(size, buffer) for size in (60, 80, 100, 120, 150, 200)
                  for buffer in (0, 200, 500)]
        self.assertEqual(_primary_target_combo(combos, None, 600), (100, 500))

    def test_explicit_thresholds_pick_nearest(self):
        combos = [(100, t - 100) for t in (300, 600, 700)]
        self.assertEqual(_primary_target_combo(combos, [300, 600, 700], 600),
                         (100, 500))
        self.assertEqual(_primary_target_combo(combos, [300, 600, 700], 650),
                         (100, 500))
        self.assertEqual(_primary_target_combo(combos, [300, 600, 700], 690),
                         (100, 600))

    def test_none_primary_threshold_falls_back_to_600(self):
        combos = [(100, t - 100) for t in (590, 595, 598, 600, 602, 605, 610)]
        self.assertEqual(_primary_target_combo(combos, list(range(590, 611)), None),
                         (100, 500))

    def test_none_primary_threshold_picks_nearest_to_600(self):
        # 网格无 600 时仍按 600 取最近（595 与 605 等距 → 取靠前者 595）。
        combos = [(100, t - 100) for t in (590, 595, 605, 610)]
        self.assertEqual(_primary_target_combo(combos, [590, 595, 605, 610], None),
                         (100, 495))

    def test_none_thresholds_ignores_primary_argument(self):
        combos = [(size, buffer) for size in (60, 80, 100, 120, 150, 200)
                  for buffer in (0, 200, 500)]
        self.assertEqual(_primary_target_combo(combos, None, None), PRIMARY_TARGET)
        self.assertEqual(_primary_target_combo(combos, None, 605), PRIMARY_TARGET)

    def test_explicit_primary_threshold_605(self):
        combos = [(100, t - 100) for t in (590, 595, 598, 600, 602, 605, 610)]
        self.assertEqual(_primary_target_combo(combos, list(range(590, 611)), 605),
                         (100, 505))

    def test_cli_parser_thresholds_without_primary_threshold(self):
        # CLI 默认 --primary-threshold 为 None，不得在网格选取时崩溃。
        args = _build_parser().parse_args(
            ["--fold", "F1", "--backtest",
             "--thresholds", "590", "595", "598", "600", "602", "605", "610"])
        self.assertIsNone(args.primary_threshold)
        combos = [(100, t - 100) for t in args.thresholds]
        self.assertEqual(_primary_target_combo(combos, args.thresholds,
                                               args.primary_threshold),
                         (100, 500))


class TestC3UnionFromLedger(unittest.TestCase):
    def _write(self, directory: Path, rows) -> Path:
        path = directory / "ledger.jsonl"
        path.write_text(
            "\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n",
            encoding="utf-8")
        return path

    def test_union_exceeds_positions(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = self._write(Path(tmp), [
                _ledger_row(phase="snapshot", sequence_no=1, day="2021-01-04",
                            pre=_state(), post=_state(positions={"A": 100})),
                _ledger_row(phase="terminal", sequence_no=2, day="2021-01-04",
                            pre=_state(positions={"A": 100}),
                            post=_state(positions={"A": 100},
                                        locked={"B": 50},
                                        entitlements={"k": {"instrument_id": "C",
                                                            "shares": 10.0}})),
            ])
            report = summarize_ledger(path)
            scope = report["scope_row_post_state"]
            self.assertEqual(scope["peak_union"], 3)
            self.assertEqual(scope["n_union_ne_positions"], 1)
            self.assertEqual(scope["n_union_gt_max_holdings"], 0)
            self.assertEqual(report["event_count"], 2)
            self.assertEqual(report["phases"], {"snapshot": 1, "terminal": 1})

    def test_union_equals_positions(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = self._write(Path(tmp), [
                _ledger_row(phase="snapshot", sequence_no=1, day="2021-01-04",
                            pre=_state(), post=_state(positions={"A": 100, "B": 0})),
            ])
            report = summarize_ledger(path)
            scope = report["scope_row_post_state"]
            self.assertEqual(scope["peak_union"], 1)
            self.assertEqual(scope["n_union_ne_positions"], 0)

    def test_zero_share_entitlement_not_occupied(self):
        self.assertEqual(
            occupied_codes(_state(entitlements={"k": {"instrument_id": "C",
                                                      "shares": 0.0}})),
            frozenset())
        self.assertEqual(
            state_counts(_state(entitlements={"k": {"instrument_id": "C",
                                                    "shares": 0.0}}))["union"], 0)

    def test_negative_entitlement_shares_is_rejected(self):
        with self.assertRaises(LedgerValidationError):
            state_counts(_state(entitlements={"k": {"instrument_id": "C",
                                                    "shares": -5.0}}))

    def test_over_limit_counted(self):
        with tempfile.TemporaryDirectory() as tmp:
            codes = {f"S{i:02d}": 100 for i in range(11)}
            path = self._write(Path(tmp), [
                _ledger_row(phase="snapshot", sequence_no=1, day="2021-01-04",
                            pre=_state(), post=_state(positions=codes)),
            ])
            scope = summarize_ledger(path)["scope_row_post_state"]
            self.assertEqual(scope["peak_union"], 11)
            self.assertEqual(scope["n_union_gt_max_holdings"], 1)

    def test_daily_decision_prefers_last_action_over_first_snapshot(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = self._write(Path(tmp), [
                _ledger_row(phase="snapshot", sequence_no=1, day="2021-01-04",
                            pre=_state(), post=_state(positions={"A": 100})),
                _ledger_row(phase="terminal", sequence_no=2, day="2021-01-04",
                            pre=_state(), post=_state()),
            ])
            report = summarize_ledger(path)
            daily = report["scope_daily_decision"]
            self.assertEqual(daily["n_states"], 1)
            self.assertEqual(daily["peak_union"], 0)
            pre_post = report["scope_all_states_pre_post"]
            self.assertEqual(pre_post["n_states"], 4)
            self.assertEqual(pre_post["peak_union"], 1)

    def test_load_ledger_skips_blank_lines(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "ledger.jsonl"
            path.write_text('{"a": 1}\n\n{"a": 2}\n', encoding="utf-8")
            self.assertEqual([row["a"] for row in load_ledger(path)], [1, 2])


if __name__ == "__main__":
    unittest.main()
