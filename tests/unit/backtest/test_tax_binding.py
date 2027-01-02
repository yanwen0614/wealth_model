"""Synthetic provenance and public-provider operation identity oracles."""

import hashlib
import importlib.metadata as metadata
import json
import unittest
from dataclasses import replace
from datetime import UTC, date, datetime
from decimal import Decimal
from pathlib import Path
from zoneinfo import ZoneInfo

import backtest_core
from backtest_core.ext.ashare_ca.ca_core.corporate_actions import CorporateActionProvider
from backtest_core.ext.ashare_ca.ca_core.snapshot_loader import descriptor_from_row
from backtest_core.ext.ashare_ca.ca_core.tax_binding import (
    ActionStream,
    BindingScope,
    CashSourceFact,
    bind_tax_declarations,
)

SH = ZoneInfo("Asia/Shanghai")
ANN, RECORD, EX, PAY = date(2024, 1, 2), date(2024, 1, 8), date(2024, 1, 9), date(2024, 1, 10)
FILE = "a" * 64


def fixture(cash: str | None = "0.1234500", shares="0", *, known=True, changes=None):
    row = {"id": 7, "证券代码": "AAA", "分红年度": 20231231, "公告日期": 20240102,
           "股权登记日": 20240108, "除权除息日": 20240109, "派息日": 20240110,
           "红股上市日": None, "每股派息税前": cash, "每股送转": shares,
           "每股送股比例": "0", "每股转增比例": "0", "方案进度": "fixture-confirmed",
           "fixture_extra": {"tags": ["source"]}}
    row.update(changes or {})
    digest = hashlib.sha256(json.dumps(row, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()).hexdigest()
    row["_row_hash"] = digest
    descriptor = descriptor_from_row(row, table="dividend", file_sha256=FILE)
    scope = BindingScope("acct", "window-1", date(2024, 1, 3), date(2024, 1, 12), "fixture-window")
    fact = CashSourceFact(scope, descriptor.event_id, descriptor.instrument_id, "dividend", FILE, digest,
                          None if cash is None else Decimal(cash), "original-decimal-source",
                          True, "implementation-source",
                          datetime(2024, 1, 3, tzinfo=SH) if known else None,
                          "announcement-date-source" if known else None)
    provider = CorporateActionProvider((descriptor.event,)) if descriptor.event is not None else CorporateActionProvider(())
    days = [] if descriptor.event is None else sorted({day for day in (
        descriptor.record_date, descriptor.event.ex_date, descriptor.event.pay_date) if day is not None})
    operations = tuple(operation for day in days
                       for operation in provider.account_operations_for_day(day, period_id=scope.period_id)) if shares == "0" else ()
    return row, descriptor, scope, fact, ActionStream(scope, operations)


class TaxBindingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        assert backtest_core.__version__ == metadata.version("backtest-core")
        distribution = metadata.distribution("backtest-core")
        metadata_paths = [Path(path.locate()) for path in distribution.files or () if str(path).endswith(".dist-info/METADATA")]
        assert len(metadata_paths) == 1 and metadata_paths[0].is_file()
        print(json.dumps({"actual_core_module": backtest_core.__file__, "actual_core_version": backtest_core.__version__,
                          "actual_core_metadata": str(metadata_paths[0])}))

    def bind(self, descriptor, scope, fact, stream):
        return bind_tax_declarations((descriptor,), scope=scope, facts=(fact,), stream=stream)

    def test_exact_public_provider_ids_and_original_decimal_are_bound(self):
        _, descriptor, scope, fact, stream = fixture()
        result = bind_tax_declarations((descriptor,), scope=scope, facts=(fact,), stream=stream)
        self.assertEqual(result.covered_event_ids, (descriptor.event_id,))
        self.assertEqual(result.unresolved, ())
        declaration = result.declarations[0]
        self.assertEqual(declaration.event.account_id, "acct")
        self.assertEqual(declaration.event.gross_per_share, Decimal("0.1234500"))
        self.assertEqual(declaration.record_operation_id, stream.operations[0].operation_id)
        self.assertEqual(declaration.receivable_operation_id, stream.operations[1].operation_id)
        self.assertEqual(declaration.payment_operation_id, stream.operations[2].operation_id)
        self.assertEqual(declaration.known_asof, datetime(2024, 1, 3, tzinfo=SH))
        self.assertEqual(declaration.core_event_id, descriptor.event_id)
        self.assertEqual(result.events[0].original_gross, fact.original_gross)
        self.assertFalse(result.formal_actual)

    def test_scope_owner_period_and_provenance_cannot_be_rebound(self):
        _, item, scope, fact, stream = fixture()
        for change in ({"account_id": "other"}, {"provenance_id": "other"}):
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, "scope"):
                self.bind(item, scope, fact, ActionStream(replace(scope, **change), stream.operations))
        wrong = replace(scope, period_id="other-period")
        with self.assertRaisesRegex(ValueError, "period"):
            self.bind(item, wrong, replace(fact, scope=wrong), ActionStream(wrong, stream.operations))
        wrong_window = replace(scope, window_start=EX)
        with self.assertRaisesRegex(ValueError, "outside binding window"):
            self.bind(item, wrong_window, replace(fact, scope=wrong_window), ActionStream(wrong_window, stream.operations))
        with self.assertRaisesRegex(ValueError, "source fact scope"):
            self.bind(item, scope, replace(fact, scope=replace(scope, account_id="other")), stream)

    def test_source_row_file_event_code_and_decimal_conflicts(self):
        _, item, scope, fact, stream = fixture()
        for change in ({"event_id": "wrong"}, {"instrument_id": "BBB"}, {"file_sha256": "b" * 64},
                       {"row_sha256": "c" * 64}, {"source_table": "right_issue"}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.bind(item, scope, replace(fact, **change), stream)
        with self.assertRaisesRegex(ValueError, "original decimal"):
            self.bind(item, scope, replace(fact, original_gross=Decimal("0.123450000000000001")), stream)
        with self.assertRaisesRegex(ValueError, "caller-supplied Decimal"):
            replace(fact, original_gross=0.12345)
        with self.assertRaisesRegex(ValueError, "identity"):
            self.bind(replace(item, event_id="changed"), scope, fact, stream)

    def test_real_operations_wrong_code_event_date_amount_policy_or_multiple_are_rejected(self):
        _, item, scope, fact, stream = fixture()
        assert item.event is not None
        candidates = (
            (replace(stream.operations[0], instrument_id="BBB"), *stream.operations[1:]),
            (replace(stream.operations[0], event_id="other-event"), *stream.operations[1:]),
            (*stream.operations[:2], replace(stream.operations[2], effective_date=date(2024, 1, 11))),
            (stream.operations[0], replace(stream.operations[1], cash_per_share=0.2), stream.operations[2]),
            (*stream.operations, stream.operations[0]),
        )
        for operations in candidates:
            with self.subTest(operations=operations), self.assertRaises(ValueError):
                self.bind(item, scope, fact, ActionStream(scope, operations))
        provider = CorporateActionProvider((item.event,))
        stress = tuple(op for day in (RECORD, EX, PAY)
                       for op in provider.account_operations_for_day(day, period_id=scope.period_id,
                                                                     tax_policy="cash_dividend_20pct_stress"))
        with self.assertRaisesRegex(ValueError, "policy"):
            self.bind(item, scope, fact, ActionStream(scope, stress))

    def test_missing_operations_are_retained_as_unresolved_without_fabricated_ids(self):
        _, item, scope, fact, stream = fixture()
        result = self.bind(item, scope, fact, ActionStream(scope, stream.operations[:1]))
        self.assertEqual(result.covered_event_ids, ())
        self.assertEqual(result.declarations, ())
        self.assertIn("public_cash_operations_missing", result.unresolved[0].issues)
        self.assertEqual(result.unresolved[0].operation_ids, (stream.operations[0].operation_id,))

    def test_event_row_and_fact_duplicates_are_rejected(self):
        _, item, scope, fact, stream = fixture()
        with self.assertRaisesRegex(ValueError, "duplicate"):
            bind_tax_declarations((item, item), scope=scope, facts=(fact,), stream=stream)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            bind_tax_declarations((item,), scope=scope, facts=(fact, fact), stream=stream)

    def test_date_only_is_a_conservative_gate_and_verified_timestamp_must_match(self):
        _, item, scope, fact, stream = fixture()
        assert item.event is not None
        result = self.bind(item, scope, fact, stream)
        self.assertEqual(result.events[0].availability_kind, "date_only_conservative_gate")
        with self.assertRaisesRegex(ValueError, "known_asof"):
            self.bind(item, scope, replace(fact, known_asof=datetime(2024, 1, 2, 15, tzinfo=SH)), stream)
        stamp = datetime(2024, 1, 2, 9, tzinfo=SH)
        event = replace(item.event, known_at=stamp, known_at_quality="verified_timestamp")
        verified = self.bind(replace(item, event=event), scope, replace(fact, known_asof=stamp), stream)
        self.assertEqual(verified.events[0].availability_kind, "verified_timestamp")
        self.assertEqual(verified.declarations[0].known_asof, stamp)
        same_instant = self.bind(replace(item, event=event), scope, replace(fact, known_asof=stamp.astimezone(UTC)), stream)
        self.assertEqual(same_instant, verified)
        self.assertEqual(same_instant.declarations[0].known_asof.tzinfo, SH)
        with self.assertRaisesRegex(ValueError, "known_asof"):
            self.bind(replace(item, event=event), scope, fact, stream)
        date_only = replace(item.event, known_at=ANN, known_at_quality="date_only")
        explicit_date = self.bind(replace(item, event=date_only), scope, fact, stream)
        self.assertEqual(explicit_date.events[0].availability_kind, "date_only_conservative_gate")
        _, late_item, scope, late_fact, late_stream = fixture(changes={"公告日期": 20240108})
        late = self.bind(late_item, scope, replace(late_fact, known_asof=datetime(2024, 1, 9, tzinfo=SH)), late_stream)
        self.assertIn("availability_after_record_day", late.unresolved[0].issues)

    def test_missing_implementation_and_knowledge_stay_unresolved(self):
        _, item, scope, fact, stream = fixture()
        for change in ({"implementation_confirmed": None}, {"implementation_confirmed": False},
                       {"implementation_source": None}, {"known_asof": None}, {"availability_source": None},
                       {"gross_source": None}, {"original_gross": None}):
            with self.subTest(change=change):
                result = self.bind(item, scope, replace(fact, **change), stream)
                self.assertEqual(result.covered_event_ids, ())
                self.assertEqual(result.declarations, ())
                self.assertTrue(result.unresolved[0].issues)

    def test_zero_cash_is_distinct_from_unknown_and_has_no_invented_operations(self):
        _, item, scope, fact, stream = fixture(cash="0")
        self.assertEqual(stream.operations, ())
        zero = self.bind(item, scope, fact, stream)
        self.assertEqual(zero.events[0].status, "ZERO_CASH")
        self.assertEqual(zero.events[0].original_gross, Decimal("0"))
        self.assertEqual(zero.declarations, ())
        self.assertEqual(zero.covered_event_ids, (item.event_id,))
        _, unknown_item, scope, unknown_fact, unknown_stream = fixture(cash=None)
        unknown = self.bind(unknown_item, scope, unknown_fact, unknown_stream)
        self.assertIsNone(unknown.events[0].original_gross)
        self.assertEqual(unknown.covered_event_ids, ())
        self.assertIn("normalized_cash_amount_unknown", unknown.unresolved[0].issues)

    def test_mixed_event_is_not_covered_even_with_a_valid_cash_fragment(self):
        _, item, scope, fact, _ = fixture(shares="0.1", changes={"红股上市日": 20240111})
        assert item.event is not None
        event = replace(item.event, ratio_denominator=10, rounding_rule="fixture-only")
        item = replace(item, event=event)
        provider = CorporateActionProvider((event,))
        full = tuple(operation for day in (RECORD, EX, PAY, date(2024, 1, 11))
                     for operation in provider.account_operations_for_day(day, period_id=scope.period_id))
        cash_only = tuple(op for op in full if type(op).__name__ in ("RecordPosition", "CreateCashReceivable", "CashPayment"))
        for operations in (full, cash_only):
            result = self.bind(item, scope, fact, ActionStream(scope, operations))
            self.assertEqual(result.covered_event_ids, ())
            self.assertEqual(result.declarations, ())
            self.assertIn("mixed_or_non_cash_event", result.unresolved[0].issues)

    def test_mutable_input_aliases_cannot_change_frozen_output(self):
        row, item, scope, fact, stream = fixture()
        operations = list(stream.operations)
        detached = ActionStream(scope, operations)
        descriptors, facts = [item], [fact]
        result = bind_tax_declarations(descriptors, scope=scope, facts=facts, stream=detached)
        frozen_json = result.events[0].raw_row_json
        record_id = result.declarations[0].record_operation_id
        row["fixture_extra"]["tags"].append("mutated")
        operations[0].__dict__["operation_id"] = "mutated"
        operations.clear()
        descriptors.clear()
        facts.clear()
        self.assertEqual(result.events[0].raw_row_json, frozen_json)
        self.assertEqual(json.loads(frozen_json)["fixture_extra"]["tags"], ["source"])
        self.assertEqual(result.declarations[0].record_operation_id, record_id)
        self.assertEqual(detached.operations[0].operation_id, record_id)
        self.assertEqual(str(result.events[0].original_gross), "0.1234500")

    def test_row_hash_tamper_is_rejected_and_original_float_is_not_source(self):
        row, item, scope, fact, stream = fixture()
        row["fixture_extra"]["tags"].append("tamper-before-binding")
        with self.assertRaisesRegex(ValueError, "row_hash"):
            self.bind(item, scope, fact, stream)
        _, item, scope, fact, stream = fixture(cash="0.1")
        result = self.bind(item, scope, replace(fact, original_gross=None), stream)
        self.assertIsNone(result.events[0].original_gross)
        self.assertIn("original_decimal_evidence_missing", result.unresolved[0].issues)

    def test_missing_event_same_day_stages_and_outside_window_are_explicit(self):
        _, item, scope, fact, stream = fixture(changes={"除权除息日": None})
        missing = self.bind(item, scope, fact, stream)
        self.assertIn("unsupported_or_missing_cash_event", missing.unresolved[0].issues)
        _, item, scope, fact, stream = fixture(changes={"除权除息日": 20240108})
        same_day = self.bind(item, scope, fact, stream)
        self.assertIn("same_day_record_ex_unsupported", same_day.unresolved[0].issues)
        _, item, scope, fact, stream = fixture()
        short = replace(scope, window_end=EX)
        outside = self.bind(item, short, replace(fact, scope=short), ActionStream(short, stream.operations[:2]))
        self.assertIn("event_stages_outside_window", outside.unresolved[0].issues)

    def test_all_supplied_events_are_retained_and_result_is_canonical(self):
        _, first, scope, fact1, stream1 = fixture()
        _, second, _, fact2, stream2 = fixture(changes={"id": 8, "证券代码": "BBB"})
        stream = ActionStream(scope, (*stream1.operations, *stream2.operations))
        result = bind_tax_declarations((first, second), scope=scope, facts=(fact1, fact2), stream=stream)
        reverse = bind_tax_declarations((second, first), scope=scope, facts=(fact2, fact1),
                                         stream=ActionStream(scope, tuple(reversed(stream.operations))))
        self.assertEqual(result, reverse)
        missing_fact = bind_tax_declarations((first, second), scope=scope, facts=(fact1,), stream=stream)
        self.assertEqual(len(missing_fact.events), 2)
        self.assertEqual(len(missing_fact.covered_event_ids), 1)
        self.assertIn("source_fact_missing", missing_fact.unresolved[0].issues)

    def test_float_mechanical_payload_requires_an_independent_original_decimal(self):
        _, item, scope, fact, stream = fixture(cash="0.12500", changes={"每股派息税前": 0.125})
        result = self.bind(item, scope, fact, stream)
        self.assertEqual(str(result.events[0].original_gross), "0.12500")
        no_original = self.bind(item, scope, replace(fact, original_gross=None), stream)
        self.assertEqual(no_original.declarations, ())
        self.assertIsNone(no_original.events[0].original_gross)

    def test_missing_share_components_and_rights_are_whole_event_unresolved(self):
        _, item, scope, fact, stream = fixture(changes={"每股送转": None})
        result = self.bind(item, scope, fact, stream)
        self.assertIn("share_components_unknown", result.unresolved[0].issues)
        row, _, scope, _, _ = fixture()
        rights = descriptor_from_row(row, table="right_issue", file_sha256=FILE)
        right_fact = replace(fact, event_id=rights.event_id, source_table="right_issue", row_sha256=row["_row_hash"])
        unresolved = self.bind(rights, scope, right_fact, ActionStream(scope, ()))
        self.assertEqual(unresolved.covered_event_ids, ())
        self.assertEqual(unresolved.declarations, ())
        self.assertEqual(unresolved.events[0].event_id, rights.event_id)
