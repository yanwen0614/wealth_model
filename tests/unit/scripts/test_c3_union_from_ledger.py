"""``c3_union_from_ledger`` 的 fail-closed 校验单测（纯内存/临时 jsonl，不读数据）。

覆盖要求：证据缺失**不得**被读成「并集 0、合规」。

- 负例：空 ledger / 缺 ``post_state`` / 缺 bucket / ``shares`` 非数值 / NaN / inf /
  负数，都必须得到 ``validity != "ok"``（或直接 raise），且统计量为 ``None``。
- 正例：合法空 bucket ``{}`` 与真实形状的最小 ledger（positions 含 2 code、locked 空）
  必须 ``validity == "ok"``，``union == 2``。
"""

from __future__ import annotations

import json
import math
import tempfile
import unittest
from pathlib import Path

from scripts.research.c3_union_from_ledger import (
    LedgerValidationError,
    main,
    state_counts,
    summarize_ledger,
    validate_rows,
)

DAY = "2024-01-02"


def _state(*, positions=None, locked=None, entitlements=None):
    return {
        "positions": positions if positions is not None else {},
        "locked": locked if locked is not None else {},
        "unlisted_entitlements": entitlements if entitlements is not None else {},
    }


def _row(*, post=None, pre=None, phase="snapshot", sequence_no=1, day=DAY,
         with_pre=True, with_post=True):
    row = {"phase": phase, "sequence_no": sequence_no, "trading_date": day}
    if with_pre:
        row["pre_state"] = pre if pre is not None else _state()
    if with_post:
        row["post_state"] = post if post is not None else _state()
    return row


def _write(directory: Path, rows) -> Path:
    path = directory / "ledger.jsonl"
    path.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n",
        encoding="utf-8")
    return path


class TestInvalidLedgerIsNotZeroPeak(unittest.TestCase):
    def _report(self, rows):
        with tempfile.TemporaryDirectory() as tmp:
            return summarize_ledger(_write(Path(tmp), rows))

    def _assert_not_ok(self, report, validity):
        self.assertEqual(report["validity"], validity)
        self.assertTrue(report["problems"], "problems must explain why evidence is unusable")
        for key in ("scope_row_post_state", "scope_all_states_pre_post",
                    "scope_daily_decision"):
            scope = report[key]
            self.assertFalse(scope["valid"])
            self.assertIsNone(scope["peak_union"])
            self.assertIsNone(scope["n_union_gt_max_holdings"])
            self.assertIsNone(scope["n_union_ne_positions"])
            self.assertEqual(scope["states"], [])

    def test_empty_ledger_is_not_ok(self):
        report = self._report([])
        self._assert_not_ok(report, "empty")
        self.assertEqual(report["event_count"], 0)

    def test_missing_post_state_row_is_incomplete(self):
        report = self._report([_row(with_post=False)])
        self._assert_not_ok(report, "incomplete")
        self.assertTrue(any("row[0].post_state" in p for p in report["problems"]),
                        report["problems"])

    def test_missing_pre_state_row_is_incomplete(self):
        report = self._report([_row(with_pre=False)])
        self._assert_not_ok(report, "incomplete")
        self.assertTrue(any("row[0].pre_state" in p for p in report["problems"]),
                        report["problems"])

    def test_missing_positions_bucket_is_incomplete(self):
        incomplete_state = {"locked": {}, "unlisted_entitlements": {}}
        report = self._report([_row(post=incomplete_state, pre=incomplete_state)])
        self._assert_not_ok(report, "incomplete")
        self.assertTrue(
            any("positions: missing" in p for p in report["problems"]),
            report["problems"])

    def test_missing_locked_bucket_is_incomplete(self):
        incomplete_state = {"positions": {}, "unlisted_entitlements": {}}
        report = self._report([_row(post=incomplete_state, pre=incomplete_state)])
        self._assert_not_ok(report, "incomplete")
        self.assertTrue(
            any("locked: missing" in p for p in report["problems"]),
            report["problems"])

    def test_missing_entitlements_bucket_is_incomplete(self):
        incomplete_state = {"positions": {}, "locked": {}}
        report = self._report([_row(post=incomplete_state, pre=incomplete_state)])
        self._assert_not_ok(report, "incomplete")
        self.assertTrue(
            any("unlisted_entitlements: missing" in p for p in report["problems"]),
            report["problems"])

    def test_string_shares_is_incomplete(self):
        broken = _state(positions={f"S{i:02d}": "broken" for i in range(11)})
        report = self._report([_row(post=broken, pre=broken)])
        self._assert_not_ok(report, "incomplete")
        self.assertTrue(any("shares must be a number" in p for p in report["problems"]),
                        report["problems"])

    def test_nan_shares_is_incomplete(self):
        broken = _state(positions={"A": math.nan})
        report = self._report([_row(post=broken, pre=broken)])
        self._assert_not_ok(report, "incomplete")
        self.assertTrue(any("shares must be finite" in p for p in report["problems"]),
                        report["problems"])

    def test_inf_shares_is_incomplete(self):
        broken = _state(locked={"A": math.inf})
        report = self._report([_row(post=broken, pre=broken)])
        self._assert_not_ok(report, "incomplete")
        self.assertTrue(any("shares must be finite" in p for p in report["problems"]),
                        report["problems"])

    def test_negative_shares_is_incomplete(self):
        broken = _state(positions={"A": -1.0})
        report = self._report([_row(post=broken, pre=broken)])
        self._assert_not_ok(report, "incomplete")
        self.assertTrue(any("shares must be >= 0" in p for p in report["problems"]),
                        report["problems"])

    def test_entitlement_with_positive_shares_needs_instrument_id(self):
        broken = _state(entitlements={"k": {"shares": 10.0}})
        report = self._report([_row(post=broken, pre=broken)])
        self._assert_not_ok(report, "incomplete")
        self.assertTrue(any("instrument_id" in p for p in report["problems"]),
                        report["problems"])

    def test_non_mapping_state_is_incomplete(self):
        report = self._report([_row(post=["not", "a", "state"])])
        self._assert_not_ok(report, "incomplete")
        self.assertTrue(any("must be an object" in p for p in report["problems"]),
                        report["problems"])


class TestValidLedgerStillOk(unittest.TestCase):
    def test_empty_buckets_are_valid_and_union_zero(self):
        with tempfile.TemporaryDirectory() as tmp:
            report = summarize_ledger(_write(Path(tmp), [_row()]))
        self.assertEqual(report["validity"], "ok")
        self.assertEqual(report["problems"], [])
        for key in ("scope_row_post_state", "scope_all_states_pre_post",
                    "scope_daily_decision"):
            scope = report[key]
            self.assertTrue(scope["valid"])
            self.assertEqual(scope["peak_union"], 0)
            self.assertEqual(scope["n_union_gt_max_holdings"], 0)
            self.assertEqual(scope["n_union_ne_positions"], 0)

    def test_minimal_real_shape_counts_two_codes(self):
        rows = [
            _row(phase="snapshot", sequence_no=1, day="2021-01-04",
                 pre=_state(),
                 post=_state(positions={"600000.SH": 100.0, "000001.SZ": 200.0})),
            _row(phase="terminal", sequence_no=2, day="2021-01-04",
                 pre=_state(positions={"600000.SH": 100.0, "000001.SZ": 200.0}),
                 post=_state(positions={"600000.SH": 100.0, "000001.SZ": 200.0},
                             locked={"600000.SH": 100.0})),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            report = summarize_ledger(_write(Path(tmp), rows))
        self.assertEqual(report["validity"], "ok")
        self.assertEqual(report["problems"], [])
        self.assertEqual(report["phases"], {"snapshot": 1, "terminal": 1})
        self.assertEqual(report["scope_row_post_state"]["peak_union"], 2)
        self.assertEqual(report["scope_row_post_state"]["n_union_gt_max_holdings"], 0)
        self.assertEqual(report["scope_daily_decision"]["peak_union"], 2)
        self.assertEqual(report["scope_daily_decision"]["n_states"], 1)
        self.assertEqual(report["scope_all_states_pre_post"]["n_states"], 4)


class TestValidateRowsAndCli(unittest.TestCase):
    def test_validate_rows_collects_all_problems(self):
        problems = validate_rows([
            {"phase": "snapshot"},
            {"phase": "fill", "sequence_no": 2, "trading_date": DAY,
             "pre_state": {"positions": {}, "locked": {},
                           "unlisted_entitlements": {}},
             "post_state": {"positions": {"A": "x"}, "locked": {},
                            "unlisted_entitlements": {}}},
        ])
        self.assertTrue(any("row[0].trading_date" in p for p in problems))
        self.assertTrue(any("row[0].pre_state: missing" in p for p in problems))
        self.assertTrue(any("row[1].post_state.positions" in p for p in problems))

    def test_cli_returns_3_for_invalid_evidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = _write(Path(tmp), [])
            self.assertEqual(main(["--ledger", str(path)]), 3)

    def test_cli_returns_3_for_missing_state(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = _write(Path(tmp), [_row(with_post=False)])
            self.assertEqual(main(["--ledger", str(path)]), 3)

    def test_cli_returns_0_for_valid_ledger(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = _write(Path(tmp), [
                _row(post=_state(positions={"A": 1.0})),
            ])
            self.assertEqual(main(["--ledger", str(path)]), 0)

    def test_state_counts_raises_on_missing_bucket(self):
        with self.assertRaises(LedgerValidationError):
            state_counts({"positions": {}, "locked": {}})


if __name__ == "__main__":
    unittest.main()
