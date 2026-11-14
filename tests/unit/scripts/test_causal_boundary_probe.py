"""Pure oracle/sensitivity contract tests; real dataset execution is the probe's CPU stage."""
from __future__ import annotations

import unittest
from unittest.mock import patch

from scripts.research.causal_probe.contracts import FAULT_RULES, ProbeViolation, require
from scripts.research.causal_probe.oracle import day, expected_windows, select_rows
from scripts.research.causal_probe.provenance import frozen_head


def rows(count=150, code="A"):
    from datetime import date, timedelta

    first = date(2019, 8, 1)
    return [{"code": code, "kline_time": (first + timedelta(days=i)).isoformat(),
             "is_trading": True, "open": 10 + i * 0.1} for i in range(count)]


class TestIndependentSelection(unittest.TestCase):
    def test_selects_last_59_valid_rows_without_future_only_code(self):
        source = rows()
        source[65]["is_trading"] = False
        start, end = source[90]["kline_time"], source[120]["kline_time"]
        future = [{**source[130], "code": "FUTURE"}]
        selected = select_rows(source + future, start, end)
        before = [r for r in selected if r["_transform_context"]]
        self.assertEqual(len(before), 59)
        self.assertEqual(before[0]["kline_time"], source[30]["kline_time"])
        self.assertNotIn(source[65]["kline_time"], [r["kline_time"] for r in before])
        self.assertEqual({r["code"] for r in selected}, {"A"})
        self.assertTrue(all(day(r["kline_time"]) <= end for r in selected))

    def test_context_can_enter_window_but_cannot_be_label(self):
        source = rows()
        start, end = source[90]["kline_time"], source[120]["kline_time"]
        result = expected_windows(select_rows(source, start, end))
        windows = result["windows"]
        self.assertEqual(len(windows), 20)
        self.assertEqual(min(date for _code, date in windows), start)
        self.assertEqual(max(date for _code, date in windows), source[109]["kline_time"])
        first = windows[("A", start)]
        self.assertLess(first["feature_dates"][0], start)
        self.assertEqual(first["price_dates"], [source[91]["kline_time"], source[101]["kline_time"]])

    def test_excess_contributor_includes_group_without_window_on_that_day(self):
        source = rows()
        other = [{**r, "code": "B", "open": r["open"] * 1.1} for r in rows()[70:]]
        start, end = source[90]["kline_time"], source[140]["kline_time"]
        result = expected_windows(select_rows(source + other, start, end))
        key = ("A", start)
        self.assertNotIn(("B", start), result["windows"])
        self.assertEqual(result["windows"][key]["excess_contributors"], ["A", "B"])
        self.assertIn(("B", start), result["raw_dependencies"])

    def test_duplicate_primary_keys_rejected(self):
        source = rows()
        with self.assertRaises(ProbeViolation) as caught:
            select_rows(source + [source[90]], source[80]["kline_time"], source[120]["kline_time"])
        self.assertEqual(caught.exception.rule, "fixture_primary_key")

    def test_raw_label_uses_t1_and_t11_prices(self):
        source = rows()
        source[91]["open"], source[101]["open"] = 10.0, 12.0
        start, end = source[90]["kline_time"], source[120]["kline_time"]
        window = expected_windows(select_rows(source, start, end))["windows"][("A", start)]
        self.assertAlmostEqual(window["absolute_label"], 0.2, places=7)
        self.assertEqual(window["excess_label"], 0.0)


class TestFaultOutcomeContract(unittest.TestCase):
    def test_only_identified_invariant_faults_are_accepted(self):
        self.assertEqual(FAULT_RULES, {"context58": "selected_rows", "end_extra": "selected_rows",
                                      "feature_shift": "prefix_features"})
        with self.assertRaises(ProbeViolation) as caught:
            require(False, "unrelated_error", "not a sensitivity pass")
        self.assertNotEqual(caught.exception.rule, FAULT_RULES["context58"])


class TestFrozenSourceIdentity(unittest.TestCase):
    def test_explicit_head_and_clean_scope_accepted(self):
        head = "a" * 40
        with patch("scripts.research.causal_probe.provenance.git", side_effect=[head.encode(), b""]):
            self.assertEqual(frozen_head(head), head)

    def test_other_head_rejected(self):
        with patch("scripts.research.causal_probe.provenance.git", return_value=b"b" * 40):
            with self.assertRaises(ProbeViolation) as caught:
                frozen_head("a" * 40)
        self.assertEqual(caught.exception.rule, "expected_head")

    def test_uncommitted_source_scope_rejected(self):
        with patch("scripts.research.causal_probe.provenance.git", side_effect=[b"a" * 40, b" M data/reader.py\n"]):
            with self.assertRaises(ProbeViolation) as caught:
                frozen_head("a" * 40)
        self.assertEqual(caught.exception.rule, "source_scope_dirty")


if __name__ == "__main__":
    unittest.main()
