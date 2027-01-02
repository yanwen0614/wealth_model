"""Hand-calculated tax facts, independent invariants and hostile checkpoints; no market IO."""

import copy
import json
import unittest
from dataclasses import FrozenInstanceError, replace
from datetime import UTC, date, datetime
from decimal import Decimal, localcontext
from typing import cast

from backtest_core.ext.ashare_ca.tax_ledger import (
    DayClose,
    DividendEvent,
    DividendReceipt,
    FillFact,
    HoldingTaxLedger,
    OpeningPosition,
    PositionCoverage,
    TaxLot,
    TaxObligation,
    checkpoint,
    classify_holding,
)
from backtest_core.ext.ashare_ca.tax_ledger.contracts import decimal_value, exact_tax

START = date(2023, 6, 1)
ACQUIRED = date(2023, 1, 10)


def make_ledger(shares: int = 100, *, acquired: date | None = ACQUIRED,
                clean: bool | None = True, source: str | None = "source") -> HoldingTaxLedger:
    ledger = HoldingTaxLedger(START)
    lots = () if shares == 0 else (TaxLot("acct", "A", "opening-lot", acquired, shares, shares, source),)
    ledger.seed_opening(OpeningPosition("acct", "A", "opening", lots, True, clean, source))
    return ledger


def close(ledger: HoldingTaxLedger, day: date, shares: int | None, *, events: bool | None = True,
          source: str | None = "source", quantities: bool | None = True):
    return ledger.close_day(DayClose(f"close-{day}", day, (
        PositionCoverage("acct", "A", shares, events, source, quantities),
    )))


def fill(ledger: HoldingTaxLedger, day: date, identifier: str, side: str, shares: int, *,
         source: str | None = "source", origin: str = "ordinary_market_trade"):
    fact = FillFact("acct", "A", identifier, day, side, shares, source, origin)
    ledger.add_fill(fact)
    return fact


def event(ledger: HoldingTaxLedger, identifier: str, on: date,
          gross: Decimal | str | None = "0.12345", pay: date | None = None):
    item = DividendEvent("acct", "A", identifier, on, gross, pay, "source")
    ledger.add_dividend(item)
    return item


class QuantityTest(unittest.TestCase):
    def test_roundtrip_preserves_two_old_lots_then_net_sale_is_fifo(self):
        ledger = HoldingTaxLedger(START)
        old = (TaxLot("acct", "A", "old", ACQUIRED, 100, 100, "s"),
               TaxLot("acct", "A", "newer", date(2023, 2, 10), 200, 200, "s"))
        ledger.seed_opening(OpeningPosition("acct", "A", "o", old, True, True, "s"))
        day = date(2023, 6, 2)
        fill(ledger, day, "sell", "sell", 100)
        fill(ledger, day, "buy", "buy", 100)
        close(ledger, day, 300)
        self.assertEqual({item.lot_id: item.remaining_shares for item in ledger.snapshot().lots},
                         {"old": 100, "newer": 200})
        self.assertEqual(ledger.snapshot().disposals, ())
        day = date(2023, 6, 5)
        fill(ledger, day, "sale", "sell", 150)
        close(ledger, day, 150)
        self.assertEqual({item.lot_id: item.shares for item in ledger.snapshot().disposals},
                         {"old": 100, "newer": 50})
        self.assertEqual(sum(item.remaining_shares for item in ledger.snapshot().lots), 150)

    def test_unknown_nonordinary_or_mismatched_quantity_is_not_an_ordinary_buy(self):
        for origin, observed in (("capitalization", 150), ("ordinary_market_trade", 160)):
            with self.subTest(origin=origin):
                ledger = make_ledger()
                day = date(2023, 6, 2)
                fill(ledger, day, "b", "buy", 50, origin=origin)
                result = close(ledger, day, observed)[0]
                self.assertFalse(result.quantity_complete)
                self.assertFalse(result.tax_detail_complete)
                self.assertEqual(sum(item.remaining_shares for item in ledger.snapshot().lots), 100)

    def test_initial_quantity_does_not_prove_historical_tax_coverage(self):
        ledger = make_ledger(clean=None)
        result = close(ledger, date(2023, 6, 2), 100)[0]
        self.assertTrue(result.quantity_complete)
        self.assertFalse(result.tax_detail_complete)
        self.assertIn("historical_tax_coverage_unknown", result.issues)

    def test_daily_missing_events_is_not_zero_and_gap_persists(self):
        ledger = make_ledger()
        self.assertFalse(close(ledger, date(2023, 6, 2), 100, events=None)[0].tax_detail_complete)
        result = close(ledger, date(2023, 6, 5), 100)[0]
        self.assertTrue(result.quantity_complete)
        self.assertFalse(result.tax_detail_complete)

    def test_missing_acquisition_or_source_never_produces_reliable_tax(self):
        for acquired, source in ((None, "source"), (ACQUIRED, None)):
            with self.subTest(acquired=acquired):
                ledger = make_ledger(acquired=acquired, source=source)
                self.assertFalse(close(ledger, date(2023, 6, 2), 100)[0].tax_detail_complete)

    def test_daily_quantity_declaration_is_independent_of_matching_position(self):
        ledger = make_ledger()
        result = close(ledger, date(2023, 6, 2), 100, quantities=None)[0]
        self.assertFalse(result.quantity_complete)


class EntitlementTest(unittest.TestCase):
    def _known_amounts(self, items: tuple[TaxObligation, ...]) -> list[Decimal]:
        amounts = []
        for item in items:
            self.assertIsNotNone(item.unrounded_tax)
            self.assertIsInstance(item.unrounded_tax, Decimal)
            amounts.append(cast(Decimal, item.unrounded_tax))
        return amounts

    def test_each_event_has_independent_partial_disposal_conservation(self):
        ledger = make_ledger()
        a = date(2023, 6, 2)
        event(ledger, "A", a)
        close(ledger, a, 100)
        b = date(2023, 6, 5)
        event(ledger, "B", b, "0.06789")
        fill(ledger, b, "first-sale", "sell", 40)
        close(ledger, b, 60)
        c = date(2023, 6, 6)
        fill(ledger, c, "second-sale", "sell", 30)
        close(ledger, c, 30)
        self.assertEqual({item.event_id: (item.registered_shares, item.disposed_shares, item.remaining_shares)
                          for item in ledger.snapshot().allocations}, {"A": (100, 70, 30), "B": (60, 30, 30)})
        d = date(2023, 6, 7)
        fill(ledger, d, "later-buy", "buy", 20)
        close(ledger, d, 50)
        self.assertEqual([item.remaining_shares for item in ledger.snapshot().allocations], [30, 30])
        obligations = ledger.snapshot().obligations
        self.assertTrue(all(item.status == "DETAIL" for item in obligations))
        self.assertEqual(sorted(self._known_amounts(obligations)),
                         sorted(map(Decimal, ("0.4938", "0.37035", "0.20367"))))

    def test_two_dividends_produce_exact_unrounded_hand_calculated_amounts(self):
        ledger = make_ledger(300)
        record = date(2023, 6, 2)
        event(ledger, "A", record)
        event(ledger, "B", record, "0.06789")
        close(ledger, record, 300)
        sold = date(2023, 6, 5)
        fill(ledger, sold, "sale", "sell", 150)
        close(ledger, sold, 150)
        self.assertEqual(sorted(self._known_amounts(ledger.snapshot().obligations)),
                         list(map(Decimal, ("1.01835", "1.85175"))))

    def test_net_increase_creates_only_net_quantity(self):
        ledger = make_ledger()
        day = date(2023, 6, 2)
        fill(ledger, day, "b", "buy", 200)
        fill(ledger, day, "s", "sell", 100)
        close(ledger, day, 200)
        self.assertEqual(sorted(item.remaining_shares for item in ledger.snapshot().lots), [100, 100])
        self.assertEqual(ledger.snapshot().disposals, ())

    def test_disposal_before_actual_receipt_keeps_allocation_and_tax_detail(self):
        ledger = make_ledger()
        record, sold, paid = date(2023, 6, 2), date(2023, 6, 5), date(2023, 6, 7)
        event(ledger, "div", record, "1", date(2023, 6, 6))
        close(ledger, record, 100)
        fill(ledger, sold, "sale", "sell", 100)
        close(ledger, sold, 0)
        self.assertEqual(ledger.snapshot().obligations[0].unrounded_tax, Decimal("10"))
        self.assertEqual(ledger.snapshot().receipts, ())
        ledger.record_payment(DividendReceipt("acct", "A", "receipt", "div", paid, "100", "bank"))
        close(ledger, paid, 0)
        self.assertEqual(ledger.snapshot().receipts[0].actual_date, paid)
        self.assertEqual(ledger.snapshot().allocations[0].disposed_shares, 100)
        self.assertFalse(ledger.snapshot().formal_actual)

    def test_missing_dividend_amount_has_no_reliable_zero_tax(self):
        ledger = make_ledger()
        record, sold = date(2023, 6, 2), date(2023, 6, 5)
        event(ledger, "div", record, None)
        close(ledger, record, 100)
        fill(ledger, sold, "sale", "sell", 10)
        close(ledger, sold, 90)
        item = ledger.snapshot().obligations[0]
        self.assertEqual(item.status, "UNRESOLVED")
        self.assertIsNone(item.unrounded_tax)

    def test_new_historical_dividend_is_rejected_but_same_event_replay_is_safe(self):
        ledger = make_ledger()
        record = date(2023, 6, 2)
        original = event(ledger, "A", record)
        close(ledger, record, 100)
        before = ledger.snapshot()
        ledger.add_dividend(original)
        self.assertIs(ledger.snapshot(), before)
        with self.assertRaises(ValueError):
            event(ledger, "late", record)
        self.assertIs(ledger.snapshot(), before)

    def test_account_scopes_do_not_share_entitlements(self):
        ledger = make_ledger()
        ledger.seed_opening(OpeningPosition("other", "A", "other-opening", (
            TaxLot("other", "A", "other-lot", ACQUIRED, 50, 50, "source"),
        ), True, True, "source"))
        record = date(2023, 6, 2)
        event(ledger, "same-event", record)
        ledger.add_dividend(DividendEvent("other", "A", "same-event", record, "2", None, "source"))
        ledger.close_day(DayClose("both", record, (
            PositionCoverage("acct", "A", 100, True, "source", True),
            PositionCoverage("other", "A", 50, True, "source", True),
        )))
        self.assertEqual({item.account_id: item.registered_shares for item in ledger.snapshot().allocations},
                         {"acct": 100, "other": 50})


class CalendarAndDecimalTest(unittest.TestCase):
    def test_ordinary_month_and_year_boundaries_are_inclusive(self):
        record = date(2020, 1, 15)
        acquired = date(2020, 1, 10)
        for disposed, expected in ((date(2020, 2, 10), "0.2"), (date(2020, 2, 11), "0.1"),
                                   (date(2021, 1, 10), "0.1"), (date(2021, 1, 11), "0")):
            self.assertEqual(classify_holding(record, acquired, disposed), (Decimal(expected), ()))

    def test_special_dates_missing_date_and_old_policy_are_unresolved(self):
        cases = ((date(2020, 2, 1), date(2020, 1, 31), date(2020, 2, 28)),
                 (date(2020, 3, 2), date(2020, 2, 29), date(2021, 2, 28)),
                 (date(2020, 2, 1), None, date(2020, 6, 5)))
        for record, acquired, disposed in cases:
            self.assertIsNone(classify_holding(record, acquired, disposed)[0])
        self.assertIsNone(classify_holding(date(2015, 9, 8), date(2015, 8, 10), date(2015, 10, 10))[0])
        self.assertEqual(classify_holding(date(2015, 9, 9), date(2015, 8, 10), date(2015, 10, 10))[0],
                         Decimal("0.1"))

    def test_decimal_calculation_and_wire_ignore_hostile_context(self):
        from backtest_core.ext.ashare_ca.tax_ledger.contracts import decimal_wire
        gross, rate = Decimal("0.12345"), Decimal("0.1")
        for trapped in (True, False):
            with localcontext() as ctx:
                ctx.prec, ctx.Emax, ctx.Emin = 1, 1, -1
                for signal in ctx.traps:
                    ctx.traps[signal] = trapped
                result = exact_tax(gross, 150, rate)
                self.assertEqual(decimal_wire(result), "185175e-5")
                self.assertEqual(decimal_wire(decimal_value("0.00000000000001")), "1e-14")

    def test_unsupported_decimal_values_are_rejected_not_rounded(self):
        for value in (1.25, True, "NaN", "-1", "1e129", "1e999999999999999999999", Decimal("Infinity")):
            with self.subTest(value=value), self.assertRaises(ValueError):
                decimal_value(cast(Decimal | str, value))

    def test_strict_date_and_integer_contracts(self):
        with self.assertRaises(ValueError):
            FillFact("acct", "A", "f", date(2023, 6, 2), "buy", True, "s")
        with self.assertRaises(ValueError):
            HoldingTaxLedger(datetime(2023, 6, 1, tzinfo=UTC))


class ReplayAndRestoreTest(unittest.TestCase):
    def test_same_id_replay_conflict_and_closed_day_new_facts(self):
        ledger = make_ledger()
        on = date(2023, 6, 2)
        fact = fill(ledger, on, "b", "buy", 10)
        before = ledger.snapshot()
        ledger.add_fill(fact)
        self.assertIs(ledger.snapshot(), before)
        with self.assertRaises(ValueError):
            ledger.add_fill(replace(fact, shares=20))
        result = close(ledger, on, 110)
        before = ledger.snapshot()
        self.assertEqual(close(ledger, on, 110), result)
        self.assertIs(ledger.snapshot(), before)
        with self.assertRaises(ValueError):
            fill(ledger, on, "late", "buy", 10)
        with self.assertRaises(ValueError):
            close(ledger, on, 120)

    def test_open_day_checkpoint_resume_matches_uninterrupted_result(self):
        ledger = make_ledger()
        on = date(2023, 6, 2)
        event(ledger, "div", on)
        fill(ledger, on, "b", "buy", 10)
        restored = HoldingTaxLedger(date(2000, 1, 1))
        restored.restore(json.loads(json.dumps(checkpoint(ledger.snapshot()))))
        close(ledger, on, 110)
        close(restored, on, 110)
        self.assertEqual(restored.snapshot(), ledger.snapshot())

    def test_closed_checkpoint_retains_disposal_before_receipt(self):
        ledger = make_ledger()
        event(ledger, "div", date(2023, 6, 2))
        close(ledger, date(2023, 6, 2), 100)
        fill(ledger, date(2023, 6, 5), "s", "sell", 40)
        close(ledger, date(2023, 6, 5), 60)
        restored = HoldingTaxLedger(START)
        restored.restore(checkpoint(ledger.snapshot()))
        self.assertEqual(restored.snapshot(), ledger.snapshot())
        receipt = DividendReceipt("acct", "A", "paid", "div", date(2023, 6, 6), "12.345", "s")
        restored.record_payment(receipt)
        close(restored, date(2023, 6, 6), 60)
        self.assertEqual(restored.snapshot().allocations[0].disposed_shares, 40)

    def test_snapshot_and_constructor_sequences_have_no_mutable_alias(self):
        ledger = make_ledger()
        coverage = [PositionCoverage("acct", "A", 100, True, "s", True)]
        closing = DayClose("close", date(2023, 6, 2), coverage)
        coverage.clear()
        ledger.close_day(closing)
        snapshot = ledger.snapshot()
        with self.assertRaises((FrozenInstanceError, AttributeError)):
            setattr(snapshot.lots[0], "remaining_shares", 99)
        payload = checkpoint(snapshot)
        payload["lots"].clear()
        self.assertEqual(ledger.snapshot().lots[0].remaining_shares, 100)

    def test_input_arrival_order_does_not_change_closed_state(self):
        left, right = make_ledger(), make_ledger()
        on = date(2023, 6, 2)
        facts = (FillFact("acct", "A", "b", on, "buy", 20, "s"),
                 FillFact("acct", "A", "s", on, "sell", 10, "s"))
        for fact in facts:
            left.add_fill(fact)
        for fact in reversed(facts):
            right.add_fill(fact)
        close(left, on, 110)
        close(right, on, 110)
        self.assertEqual(left.snapshot(), right.snapshot())

    def test_restore_rejects_tampered_candidates_without_changing_live_ledger(self):
        ledger = make_ledger()
        event(ledger, "div", date(2023, 6, 2))
        close(ledger, date(2023, 6, 2), 100)
        fill(ledger, date(2023, 6, 5), "s", "sell", 40)
        close(ledger, date(2023, 6, 5), 60)
        before = ledger.snapshot()
        baseline = checkpoint(before)
        cases = []
        for collection, field, value in (
            ("lots", "remaining_shares", 61), ("lots", "remaining_shares", True),
            ("allocations", "lot_id", "foreign"), ("allocations", "disposed_shares", 39),
            ("obligations", "account_id", "foreign"), ("obligations", "unrounded_tax", {"decimal": "NaN"}),
            ("coverage", "tax_detail_complete", False), ("fills", "shares", 41),
        ):
            modified = copy.deepcopy(baseline)
            modified[collection][0][field] = value
            cases.append(modified)
        for field, value in (("schema", "unknown"), ("formal_actual", True), ("extra", 1)):
            modified = copy.deepcopy(baseline)
            modified[field] = value
            cases.append(modified)
        for payload in cases:
            with self.subTest(payload=payload), self.assertRaises(ValueError):
                ledger.restore(payload)
            self.assertIs(ledger.snapshot(), before)

    def test_close_failure_does_not_partially_publish_disposition(self):
        ledger = make_ledger(10000)
        event(ledger, "huge", date(2023, 6, 2), "1e128")
        close(ledger, date(2023, 6, 2), 10000)
        fill(ledger, date(2023, 6, 5), "s", "sell", 1000)
        before = ledger.snapshot()
        with self.assertRaises(ValueError):
            close(ledger, date(2023, 6, 5), 9000)
        self.assertIs(ledger.snapshot(), before)
        self.assertEqual(ledger.snapshot().allocations[0].disposed_shares, 0)

    def test_no_implicit_empty_opening_and_no_multiple_open_days(self):
        ledger = HoldingTaxLedger(START)
        with self.assertRaises(ValueError):
            fill(ledger, date(2023, 6, 2), "b", "buy", 10)
        ledger = make_ledger(0)
        fill(ledger, date(2023, 6, 2), "b", "buy", 10)
        with self.assertRaises(ValueError):
            fill(ledger, date(2023, 6, 5), "later", "buy", 10)

    def test_checkpoint_encoding_is_independent_of_decimal_context(self):
        ledger = make_ledger()
        event(ledger, "div", date(2023, 6, 2))
        close(ledger, date(2023, 6, 2), 100)
        expected = json.dumps(checkpoint(ledger.snapshot()), sort_keys=True)
        with localcontext() as ctx:
            ctx.prec, ctx.Emax, ctx.Emin = 1, 1, -1
            for signal in ctx.traps:
                ctx.traps[signal] = True
            actual = checkpoint(ledger.snapshot())
            restored = HoldingTaxLedger(START)
            restored.restore(actual)
            self.assertEqual(json.dumps(checkpoint(restored.snapshot()), sort_keys=True), expected)


class KnownRecordDayTest(unittest.TestCase):
    def test_cannot_close_across_known_record_day_from_initial_boundary(self):
        ledger = make_ledger()
        event(ledger, "div", date(2023, 6, 2), "1")
        before = ledger.snapshot()
        with self.assertRaisesRegex(ValueError, "known dividend record day"):
            close(ledger, date(2023, 6, 5), 100)
        self.assertIs(ledger.snapshot(), before)
        self.assertEqual(ledger.snapshot().closes, ())

    def test_cannot_close_across_known_record_day_from_previous_close(self):
        ledger = make_ledger()
        event(ledger, "div", date(2023, 6, 5), "1")
        close(ledger, date(2023, 6, 2), 100)
        before = ledger.snapshot()
        with self.assertRaisesRegex(ValueError, "known dividend record day"):
            close(ledger, date(2023, 6, 6), 100)
        self.assertIs(ledger.snapshot(), before)

    def test_closing_record_day_first_retains_exact_ten_tax_candidate(self):
        ledger = make_ledger()
        event(ledger, "div", date(2023, 6, 2), "1")
        self.assertTrue(close(ledger, date(2023, 6, 2), 100)[0].tax_detail_complete)
        self.assertTrue(close(ledger, date(2023, 6, 5), 100)[0].tax_detail_complete)
        fill(ledger, date(2023, 6, 6), "sell", "sell", 100)
        self.assertTrue(close(ledger, date(2023, 6, 6), 0)[0].tax_detail_complete)
        self.assertEqual(len(ledger.snapshot().allocations), 1)
        self.assertEqual(ledger.snapshot().allocations[0].disposed_shares, 100)
        self.assertEqual(len(ledger.snapshot().obligations), 1)
        self.assertEqual(ledger.snapshot().obligations[0].unrounded_tax, Decimal("10"))

    def test_restore_rejects_old_checkpoint_shape_with_missed_known_record_day(self):
        # An otherwise-consistent checkpoint can still omit an already-known registration.
        old_shape = make_ledger()
        close(old_shape, date(2023, 6, 5), 100)
        fill(old_shape, date(2023, 6, 6), "sell", "sell", 100)
        close(old_shape, date(2023, 6, 6), 0)
        payload = checkpoint(old_shape.snapshot())
        registered = make_ledger()
        event(registered, "div", date(2023, 6, 2), "1")
        payload["dividends"] = checkpoint(registered.snapshot())["dividends"]
        target = make_ledger()
        before = target.snapshot()
        with self.assertRaisesRegex(ValueError, "known dividend record day"):
            target.restore(payload)
        self.assertIs(target.snapshot(), before)
