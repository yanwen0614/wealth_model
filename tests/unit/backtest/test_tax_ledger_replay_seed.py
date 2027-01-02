"""Replay initialization preserves public seeding and hostile-checkpoint semantics."""

import unittest
from dataclasses import replace
from datetime import date
from types import SimpleNamespace

from backtest_core.ext.ashare_ca.tax_ledger import serialization
from backtest_core.ext.ashare_ca.tax_ledger.contracts import (
    CalendarBinding,
    FillFact,
    LedgerSnapshot,
    OpeningPosition,
    TaxLot,
    canonical,
)
from backtest_core.ext.ashare_ca.tax_ledger.ledger import HoldingTaxLedger

START = date(2023, 6, 1)
ACQUIRED = date(2023, 1, 10)


def opening(account="acct", code="A", *, lot_id=None, acquired=ACQUIRED, source="s", clean=True):
    lots = () if lot_id is None else (TaxLot(account, code, lot_id, acquired, 100, 100, source),)
    return OpeningPosition(account, code, f"o-{account}-{code}", lots, True, clean, source)


def seeded(openings=(), *, binding=None):
    ledger = HoldingTaxLedger(START, calendar_binding=binding)
    for item in openings:
        ledger.seed_opening(item)
    return ledger


class ReplaySeedTest(unittest.TestCase):
    def assert_rejected(self, candidate, message, *, binding=None):
        caller = seeded((opening("keeper", "K", lot_id="keeper-lot"),), binding=binding)
        before = caller.snapshot()
        with self.assertRaises(ValueError) as caught:
            if binding is None:
                caller.restore(candidate)
            else:
                caller.restore_v2(candidate, expected_calendar_binding=binding)
        self.assertEqual(str(caught.exception), message)
        self.assertIs(caller.snapshot(), before)

    def test_empty_zero_and_nonzero_initial_lots_roundtrip_v1_v2(self):
        cases = ((), (opening(),), (opening("b", "A", lot_id="z"),
                                   opening("a", "B"), opening("a", "A", lot_id="a")))
        for binding in (None, CalendarBinding()):
            for items in cases:
                with self.subTest(binding=binding, scopes=len(items)):
                    expected = seeded(items, binding=binding).snapshot()
                    caller = seeded(binding=binding)
                    if binding is None:
                        caller.restore(expected)
                    else:
                        caller.restore_v2(expected, expected_calendar_binding=binding)
                    self.assertEqual(canonical(caller.snapshot()), canonical(expected))
                    self.assertEqual(caller.snapshot().as_of_date, START)
                    self.assertEqual(type(caller.snapshot()), type(expected))

    def test_unknown_source_acquisition_and_coverage_remain_allowed(self):
        for binding in (None, CalendarBinding()):
            for source, acquired, clean in ((None, ACQUIRED, True), ("s", None, True), ("s", ACQUIRED, None)):
                with self.subTest(binding=binding, source=source, acquired=acquired, clean=clean):
                    expected = seeded((opening(lot_id="lot", source=source, acquired=acquired, clean=clean),),
                                      binding=binding).snapshot()
                    rebuilt = seeded(binding=binding)
                    actual = serialization._replay(expected, rebuilt)
                    self.assertEqual(canonical(actual), canonical(expected))

    def test_identical_scope_is_idempotent_but_duplicate_candidate_is_not_silently_repaired(self):
        item = opening(lot_id="lot")
        expected = seeded((item,)).snapshot()
        candidate = replace(expected, openings=(item, item))
        rebuilt = seeded()
        with self.assertRaises(ValueError) as caught:
            serialization._replay(candidate, rebuilt)
        self.assertEqual(str(caught.exception),
                         "checkpoint references, conservation, coverage or derived state is inconsistent")
        self.assertEqual(canonical(rebuilt.snapshot()), canonical(expected))

    def test_scope_conflict_precedes_future_date_or_lot_checks(self):
        first = opening(lot_id="lot")
        second = opening(lot_id="lot", acquired=date(2023, 6, 2))
        candidate = LedgerSnapshot(START, openings=(first, second))
        self.assert_rejected(candidate, "conflicting opening position")

    def test_cross_scope_lot_conflict_precedes_future_acquisition_even_in_earlier_lot(self):
        first = opening("acct", "A", lot_id="shared")
        second = OpeningPosition("acct", "B", "o-B", (
            TaxLot("acct", "B", "future", date(2023, 6, 2), 100, 100, "s"),
            TaxLot("acct", "B", "shared", ACQUIRED, 100, 100, "s"),
        ), True, True, "s")
        for binding in (None, CalendarBinding()):
            candidate = replace(seeded(binding=binding).snapshot(), openings=(first, second))
            self.assert_rejected(candidate, "opening lot IDs must be globally unique", binding=binding)

    def test_future_acquisition_is_rejected_and_caller_not_published(self):
        for binding in (None, CalendarBinding()):
            candidate = replace(seeded(binding=binding).snapshot(), openings=(
                opening(lot_id="future", acquired=date(2023, 6, 2)),))
            self.assert_rejected(candidate, "opening acquisition follows initial date", binding=binding)

    def test_unordered_openings_or_initial_lots_are_still_rejected(self):
        expected = seeded((opening(code="B", lot_id="b"), opening(code="A", lot_id="a"))).snapshot()
        for candidate in (replace(expected, openings=tuple(reversed(expected.openings))),
                          replace(expected, lots=tuple(reversed(expected.lots)))):
            self.assert_rejected(candidate,
                                 "checkpoint references, conservation, coverage or derived state is inconsistent")

    def test_initial_lots_are_taken_from_openings_not_candidate_current_lots(self):
        expected = seeded((opening(lot_id="lot"),)).snapshot()
        candidate = replace(expected, lots=(replace(expected.lots[0], remaining_shares=0),))
        self.assert_rejected(candidate,
                             "checkpoint references, conservation, coverage or derived state is inconsistent")

    def test_nonfresh_same_opening_keeps_public_seed_idempotence(self):
        item = opening(lot_id="lot")
        rebuilt = seeded((item,))
        expected = rebuilt.snapshot()
        actual = serialization._replay(expected, rebuilt)
        self.assertEqual(canonical(actual), canonical(expected))

    def test_nonfresh_fact_boundary_uses_original_public_seed_error(self):
        first = opening(lot_id="lot")
        rebuilt = seeded((first,))
        rebuilt.add_fill(FillFact("acct", "A", "fill", date(2023, 6, 2), "buy", 100, "s"))
        candidate = LedgerSnapshot(START, openings=(first, opening(code="B")))
        with self.assertRaises(ValueError) as caught:
            serialization._replay(candidate, rebuilt)
        self.assertEqual(str(caught.exception), "opening scope is frozen after the first fact")

    def test_private_replay_rejects_nonexact_opening_type(self):
        with self.assertRaises(ValueError) as caught:
            serialization._replay(SimpleNamespace(openings=(object(),)), seeded())
        self.assertEqual(str(caught.exception), "expected OpeningPosition")

    def test_decode_still_checks_source_scope_and_lot_record_fields(self):
        expected = seeded((opening(lot_id="lot"),)).snapshot()
        for field, value, message in (
                ("source_id", 0, "source_id must be a nonempty string"),
                ("account_id", "", "account_id must be a nonempty string"),
                ("quantity_complete", None, "coverage declarations require bool or explicit unknown")):
            payload = serialization.checkpoint(expected)
            payload["openings"][0][field] = value
            self.assert_rejected(payload, message)
        payload = serialization.checkpoint(expected)
        payload["openings"][0]["lots"][0]["admitted_shares"] = True
        self.assert_rejected(payload, "shares must be a nonnegative integer")

    def test_bulk_conforms_to_current_public_seed_sequence_and_first_error(self):
        old = opening(lot_id="shared")
        future = opening(code="B", lot_id="future", acquired=date(2023, 6, 2))
        collision = opening(code="B", lot_id="shared", acquired=date(2023, 6, 2))
        cases = ((), (opening(),), (old,), (old, old),
                 (opening(code="B"), old),
                 (opening(lot_id="unknown", source=None, acquired=None, clean=None),),
                 (future,), (old, collision),
                 (old, opening(lot_id="different", acquired=date(2023, 6, 2))))
        final_error = "checkpoint references, conservation, coverage or derived state is inconsistent"
        for binding in (None, CalendarBinding()):
            for items in cases:
                with self.subTest(binding=binding, items=items):
                    public = seeded(binding=binding)
                    public_error = None
                    try:
                        for item in items:
                            public.seed_opening(item)
                    except ValueError as error:
                        public_error = (type(error), str(error))
                    # Preserve the input sequence, including duplicates/disorder; never repair its wire.
                    candidate = replace(seeded(binding=binding).snapshot(), openings=items,
                                        lots=public.snapshot().lots)
                    bulk = seeded(binding=binding)
                    bulk_error = None
                    try:
                        serialization._replay(candidate, bulk)
                    except ValueError as error:
                        bulk_error = (type(error), str(error))
                    if public_error is not None:
                        self.assertEqual(bulk_error, public_error)
                    else:
                        expected_error = None if canonical(candidate) == canonical(public.snapshot()) else (ValueError, final_error)
                        self.assertEqual(bulk_error, expected_error)
                        self.assertEqual(canonical(bulk.snapshot()), canonical(public.snapshot()))
