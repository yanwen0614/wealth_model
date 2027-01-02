"""Scope selection semantics, including unvalidated private transition inputs."""

import unittest
from dataclasses import replace
from datetime import date

from backtest_core.ext.ashare_ca.tax_ledger.contracts import (
    CoverageResult,
    DayClose,
    LedgerSnapshot,
    OpeningPosition,
    PositionCoverage,
    canonical,
)
from backtest_core.ext.ashare_ca.tax_ledger.ledger import _close

START, OLD, ON = date(2023, 6, 1), date(2023, 6, 2), date(2023, 6, 5)


def opening(account, code, *, clean=True):
    return OpeningPosition(account, code, f"opening-{account}-{code}", (), True, clean, "s")


def result(account, code, on, *, issues=()):
    return CoverageResult(account, code, on, True, not issues, issues)


def closing(*scopes):
    return DayClose("close", ON, tuple(PositionCoverage(*scope, 0, True, "s", True) for scope in scopes))


class ScopeSelectionTest(unittest.TestCase):
    def assert_transition(self, state, day, expected_results):
        expected = replace(state, closes=(*state.closes, day), coverage=(*state.coverage, *expected_results))
        self.assertEqual(canonical(_close(state, day)), canonical(expected))

    def test_partial_history_keeps_account_and_code_separate_and_output_order(self):
        state = LedgerSnapshot(START, openings=(opening("b", "A"), opening("a", "B"), opening("a", "A")),
                               coverage=(result("a", "A", OLD, issues=("older-gap",)),))
        day = closing(("b", "A"), ("a", "B"), ("a", "A"))
        self.assert_transition(state, day, (result("a", "A", ON, issues=("older-gap",)),
                                           result("a", "B", ON), result("b", "A", ON)))

    def test_history_uses_last_tuple_entry_rather_than_max_date_or_first_match(self):
        # Private input deliberately includes duplicate history; restore must still reject inconsistency.
        state = LedgerSnapshot(START, openings=(opening("a", "A"),), coverage=(
            result("a", "A", ON, issues=("first-gap",)),
            result("a", "A", OLD, issues=("last-gap",)),
        ))
        self.assert_transition(state, closing(("a", "A")), (result("a", "A", ON, issues=("last-gap",)),))

    def test_duplicate_opening_private_input_uses_first_match(self):
        state = LedgerSnapshot(START, openings=(opening("a", "A", clean=None), opening("a", "A")))
        self.assert_transition(state, closing(("a", "A")),
                               (result("a", "A", ON, issues=("historical_tax_coverage_unknown",)),))

    def test_missing_history_uses_opening_coverage(self):
        state = LedgerSnapshot(START, openings=(opening("a", "A", clean=None),))
        self.assert_transition(state, closing(("a", "A")),
                               (result("a", "A", ON, issues=("historical_tax_coverage_unknown",)),))

    def test_missing_opening_private_input_preserves_stop_iteration(self):
        state = LedgerSnapshot(START, coverage=(result("a", "A", OLD),))
        with self.assertRaises(StopIteration):
            _close(state, closing(("a", "A")))

    def test_history_for_unrequested_scope_does_not_change_results(self):
        state = LedgerSnapshot(START, openings=(opening("a", "A"),), coverage=(
            result("a", "A", OLD, issues=("gap",)), result("other", "A", OLD),
        ))
        self.assert_transition(state, closing(("a", "A")), (result("a", "A", ON, issues=("gap",)),))
