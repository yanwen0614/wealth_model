"""Synthetic date model oracles and byte-pinned default compatibility."""
import json
import unittest
from dataclasses import replace
from datetime import date, timedelta
from decimal import Decimal
from hashlib import sha256

from backtest_core.ext.ashare_ca.tax_exec.tax_execution import prepare_tax_plan
from backtest_core.ext.ashare_ca.tax_ledger.calendar import classify_holding
from backtest_core.ext.ashare_ca.tax_ledger.contracts import canonical
from backtest_core.ext.ashare_ca.tax_ledger.serialization import checkpoint

from tests.unit.backtest.test_tax_execution import cash, disposed


def legacy_golden():
    grid = []
    for year in (2023, 2024):
        for month in range(1, 13):
            for day in (1, 14, 28):
                acquired = date(year, month, day)
                for disposed_on in (date(year + 1, 1, 1), date(year + 1, 6, 28), date(year + 2, 1, 28)):
                    grid.append((acquired.isoformat(), disposed_on.isoformat(),
                                 repr(classify_holding(acquired, acquired, disposed_on))))
    state = disposed()
    plan = prepare_tax_plan(state, cash(), date(2024, 2, 5))
    return json.dumps({"grid": grid, "canonical": canonical(state.ledger), "checkpoint": checkpoint(state.ledger),
                       "groups": repr(state.groups), "operations": repr(plan.operations)},
                      sort_keys=True, separators=(",", ":"))


class LegacyGoldenTests(unittest.TestCase):
    def test_legacy_bytes(self):
        self.assertEqual(sha256(legacy_golden().encode()).hexdigest(),
                         "bcde10b9ae83f748b90959024351489c8b57797d6573b0c4c553e1a705490790")


class CandidateCalendarTests(unittest.TestCase):
    def test_handwritten_candidate_date_table(self):
        from backtest_core.ext.ashare_ca.tax_ledger.calendar import classify_holding_for
        from backtest_core.ext.ashare_ca.tax_ledger.contracts import CalendarBinding
        # These are research convention oracles, including leap-day clamping, not CSDC evidence.
        rows = (
            ("2023-01-31", "2023-02-28", "2024-01-31"),
            ("2024-01-31", "2024-02-29", "2025-01-31"),
            ("2024-02-29", "2024-03-29", "2025-02-28"),
            ("2024-04-30", "2024-05-30", "2025-04-30"),
            ("2024-05-31", "2024-06-30", "2025-05-31"),
        )
        for acquired_text, month_text, year_text in rows:
            acquired = date.fromisoformat(acquired_text)
            for threshold_text, rates in ((month_text, ("0.2", "0.2", "0.1")),
                                           (year_text, ("0.1", "0.1", "0"))):
                for offset, rate in zip((-1, 0, 1), rates, strict=True):
                    disposed_on = date.fromisoformat(threshold_text) + timedelta(days=offset)
                    with self.subTest(acquired=acquired, disposed=disposed_on):
                        self.assertEqual(classify_holding_for(CalendarBinding(), acquired, acquired, disposed_on),
                                         (Decimal(rate), ()))
        self.assertEqual(date(2024, 6, 30).weekday(), 6)
        self.assertEqual(classify_holding_for(CalendarBinding(), date(2024, 5, 31), date(2024, 5, 31),
                                             date(2024, 7, 1))[0], Decimal("0.1"))

    def test_unknown_and_inconsistent_dates_stay_unknown(self):
        from backtest_core.ext.ashare_ca.tax_ledger.calendar import classify_holding_for
        from backtest_core.ext.ashare_ca.tax_ledger.contracts import CalendarBinding
        rows = ((date(2024, 1, 31), None, date(2024, 2, 29), "acquisition_date_unknown"),
                (date(2015, 9, 8), date(2015, 1, 1), date(2015, 9, 9), "policy_record_date_unsupported"),
                (date(2024, 1, 1), date(2024, 1, 31), date(2024, 2, 1), "inconsistent_holding_dates"),
                (date(2024, 3, 1), date(2024, 1, 31), date(2024, 2, 29), "inconsistent_holding_dates"),
                (date(2024, 1, 31), date(2024, 1, 31), date(2024, 1, 30), "inconsistent_holding_dates"),
                (date(9999, 1, 31), date(9999, 1, 31), date(9999, 2, 28), "special_calendar_unconfirmed"))
        for record, acquired, disposed_on, reason in rows:
            self.assertEqual(classify_holding_for(CalendarBinding(), record, acquired, disposed_on), (None, (reason,)))
        self.assertEqual(classify_holding(date(2024, 1, 31), date(2024, 1, 31), date(2024, 2, 29)),
                         (None, ("special_calendar_unconfirmed",)))

    def test_binding_metadata_is_canonical_and_strict(self):
        from backtest_core.ext.ashare_ca.tax_ledger.contracts import CalendarBinding
        binding = CalendarBinding()
        self.assertIn("not an exact CSDC oracle", binding.interpretation)
        for changes in ({"profile": "official"}, {"version": "2"}, {"source_references": ()},
                        {"source_references": ("",)}, {"interpretation": "official CSDC"}):
            with self.assertRaises(ValueError):
                replace(binding, **changes)
        self.assertNotEqual(binding.digest, replace(binding, source_references=("fixture alternative reference",)).digest)

    def test_explicit_ledger_entrypoint(self):
        from backtest_core.ext.ashare_ca.tax_ledger.contracts import CalendarBinding
        from backtest_core.ext.ashare_ca.tax_ledger.ledger import HoldingTaxLedger
        from backtest_core.ext.ashare_ca.tax_ledger.serialization import checkpoint_v2, validated_snapshot_v2
        binding = CalendarBinding()
        ledger = HoldingTaxLedger(date(2024, 1, 31), calendar_binding=binding)
        payload = checkpoint_v2(ledger.snapshot(), expected_calendar_binding=binding)
        restored = validated_snapshot_v2(payload, expected_calendar_binding=binding)
        self.assertEqual(restored, ledger.snapshot())


if __name__ == "__main__":
    print(legacy_golden())
    print("SHA256", sha256(legacy_golden().encode()).hexdigest())
