"""Synthetic pinned cache bytes; source-view checks do not certify real event coverage."""
import hashlib
import importlib
import json
import unittest
from dataclasses import asdict, replace
from datetime import date, datetime
from decimal import Decimal

from backtest_core.contracts import Side
from backtest_core.contracts.order import OrderIntent
from backtest_core.ext.ashare_ca.ca_core.snapshot_loader import descriptor_from_row
from backtest_core.ext.ashare_ca.ca_core.tax_binding import _descriptor
from backtest_core.ext.ashare_ca.ca_core.tax_delegation import build_tax_delegation_plan

from tests.unit.backtest.test_tax_ca_delegation import DAYS, SH, fixture
from tests.unit.backtest.test_tax_ca_runner import Reader, Strategy, make_policy, run


def original(cash=.02):
    snapshot, scope, _, coverage = fixture(gross=str(cash))
    row = asdict(snapshot.descriptors[0].event)
    row = {key: value.isoformat() if isinstance(value, (date, datetime)) else value for key, value in row.items()}
    row.update(event_id="dividend:7", source_version="TEST_ONLY_original_cache_v1", share_ratio=0.0)
    row.update({"每股送转": 0.0, "每股送股比例": None, "每股转增比例": None})
    return row, scope, coverage


def build(row=None, *, raw=None, implementation=True, known=True, extras=(), include_raw=True, raw_override=None,
          array_raw=False, raw_numeric_lexeme=None, hex_override=None, closed=True, protocol_columns=False):
    api = importlib.import_module("backtest_core.ext.ashare_ca.ca_core.cached_dividend_view")
    source, scope, coverage = original() if row is None else (row, original()[1], original()[2])
    raw = json.dumps([source], ensure_ascii=False, allow_nan=True).encode() if raw is None else raw
    digest = hashlib.sha256(raw).hexdigest()
    def ref(sha, record):
        return api.CachedDividendReference(sha, "/0", *(record[k] for k in (
            "event_id", "source_row_id", "source_table", "source_version", "source_snapshot_hash", "instrument_id")))
    refs, payloads = [ref(digest, source)], {digest: raw}
    for blob, record in extras:
        sha = hashlib.sha256(blob).hexdigest()
        payloads[sha] = blob
        refs.append(ref(sha, record))
    raw_refs = []
    if include_raw:
        source_row = {"id": source["source_row_id"], "证券代码": source["instrument_id"], "方案进度": 3,
                      "每股派息税前": source.get("gross_cash_per_share"),
                      "每股送转": source.get("每股送转", source.get("share_ratio")),
                      "每股送股比例": source.get("每股送股比例"), "每股转增比例": source.get("每股转增比例")}
        for field, name in (("record_date", "股权登记日"), ("ex_date", "除权除息日"), ("pay_date", "派息日"),
                            ("listing_date", "红股上市日"), ("announced_date", "公告日期")):
            source_row[name] = None if source.get(field) is None else int(source[field].replace("-", ""))
        source_row.update(raw_override or {})
        header_sha = None
        if array_raw:
            columns = [f"extra_{i}" for i in range(26)]
            positions = {0: "id", 1: "证券代码", 2: "方案进度", 3: "每股送转", 4: "每股派息税前", 6: "股权登记日", 7: "除权除息日",
                         8: "派息日", 14: "公告日期", 19: "红股上市日", 20: "每股转增比例", 22: "每股送股比例", 25: "记录类型"}
            for index, name in positions.items():
                columns[index] = name
            vector = [source_row.get(name) for name in columns]
            hex_values = {str(i): value.hex() for i, value in enumerate(vector) if type(value) is float}
            hex_values.update(hex_override or {})
            header = json.dumps({"source_columns": columns + (["audit"] * 15 if protocol_columns else [])}, ensure_ascii=False).encode()
            header_sha = hashlib.sha256(header).hexdigest()
            payloads[header_sha] = header
            raw_document = {"cursor_eof": closed, "records": [{"v": vector, "role": "TEST_ONLY_cash", "flags": [], "binary64_hex": hex_values}]}
        else:
            raw_document = {"results": {"CA_exact_rows": {"columns": list(source_row), "rows": [list(source_row.values())]}}}
        blob = json.dumps(raw_document, ensure_ascii=False).encode()
        if raw_numeric_lexeme is not None:
            blob = blob.replace(b"0.02", raw_numeric_lexeme.encode(), 1)
        sha = hashlib.sha256(blob).hexdigest()
        payloads[sha] = blob
        raw_refs.append(api.CachedRawEvidence(sha, "/records/0/v" if array_raw else "/results/CA_exact_rows/rows/0",
            source["source_row_id"], source["instrument_id"], "/source_columns" if array_raw else "/results/CA_exact_rows/columns",
            columns_file_sha256=header_sha, source_namespace="TEST_ONLY_raw_json",
            role_pointer="/records/0/role" if array_raw else None, flags_pointer="/records/0/flags" if array_raw else None,
            binary64_hex_pointer="/records/0/binary64_hex" if array_raw else None, closed_eof_pointer="/cursor_eof" if array_raw else None))
        refs[0] = replace(refs[0], payload_id="TEST_ONLY_history", role="history", raw26_ref=raw_refs[0])
    evidence = api.CachedCashEvidence(source["event_id"], implementation, "TEST_ONLY implementation",
        datetime(2024, 1, 3, tzinfo=SH) if known else None, "TEST_ONLY availability" if known else None)
    view = api.build_cached_dividend_view(payloads, refs, scope=scope, source_evidence=(evidence,))
    return view, scope, coverage, api, payloads, refs


class CachedDividendViewTests(unittest.TestCase):
    def test_numeric_cash_total_zero_null_parts_single_core_cash_application(self):
        row, _, _ = original(.149971)
        view, scope, coverage, _, _, _ = build(row, array_raw=True)
        item, fact = view.snapshot.descriptors[0], view.facts[0]
        self.assertEqual(fact.original_gross, Decimal("0.149971"))
        self.assertIn("cached_json_numeric_lexeme", fact.gross_source)
        self.assertIsNone(item.raw_row["每股送股比例"])
        self.assertIsNone(item.raw_row["每股转增比例"])
        self.assertEqual(item.event.source_version, row["source_version"])
        self.assertEqual(item.event.source_snapshot_hash, row["source_snapshot_hash"])
        self.assertEqual((item.event_id, item.file_sha256, item.raw_row["_row_hash"]), (fact.event_id, fact.file_sha256, fact.row_sha256))
        self.assertEqual(hashlib.sha256(view.view_bytes).hexdigest(), item.file_sha256)
        policy = make_policy(view.snapshot, scope, view.facts, coverage)
        reader = Reader()
        result = run(view.snapshot, scope, view.facts, coverage, policy, Strategy({
            DAYS[0]: (OrderIntent("AAA", Side.BUY, shares=300),), DAYS[1]: (OrderIntent("AAA", Side.SELL, shares=100),),
        }), observers=(reader,), capital=10000)
        self.assertEqual(len(policy.tax_state.ledger.receipts), 1)
        self.assertEqual(policy.tax_state.ledger.receipts[0].actual_amount, Decimal(str(300 * .149971)))
        self.assertEqual(result.final_account_state.positions["AAA"], 200)
        self.assertFalse(policy.tax_state.ledger.ca_facts)
        self.assertEqual(len(result.final_account_state.processed_action_operations), 3)
        self.assertEqual(item.raw_row["raw_evidence"][0]["columns_pointer"], "/source_columns")
        self.assertNotEqual(item.raw_row["raw_evidence"][0]["file_sha256"], item.raw_row["raw_evidence"][0]["columns_file_sha256"])

    def test_total_zero_only_and_sqlite_semantics_unchanged(self):
        for component in (None, 0, 0.0):
            row, _, _ = original()
            row["每股送股比例"] = component
            view, scope, _, _, _, _ = build(row)
            plan = build_tax_delegation_plan(view.snapshot, scope=scope, source_facts=view.facts)
            self.assertEqual(len(plan.binding.declarations), 1)
            self.assertEqual(view.snapshot.descriptors[0].raw_row["每股送股比例"], component)
        for total in (None, .1):
            row, _, _ = original()
            row["每股送转"] = row["share_ratio"] = total
            if total:
                row["kind"] = "capitalization"
            view, scope, _, _, _, _ = build(row)
            self.assertFalse(build_tax_delegation_plan(view.snapshot, scope=scope, source_facts=view.facts).binding.declarations)
        row, _, _ = original()
        row.pop("每股送转")
        row["share_ratio"] = None
        view, scope, _, _, _, _ = build(row)
        self.assertFalse(build_tax_delegation_plan(view.snapshot, scope=scope, source_facts=view.facts).binding.declarations)
        view, scope, _, _, _, _ = build(include_raw=False)
        self.assertFalse(build_tax_delegation_plan(view.snapshot, scope=scope, source_facts=view.facts).binding.declarations)
        row, _, _ = original()
        row["每股送转"] = row["share_ratio"] = None
        view, scope, _, _, _, _ = build(row, raw_override={"每股送转": 0.0})
        self.assertIsNone(view.snapshot.descriptors[0].raw_row["origin"]["share_ratio"])
        self.assertEqual(view.snapshot.descriptors[0].event.share_ratio, 0.0)
        self.assertEqual(len(build_tax_delegation_plan(view.snapshot, scope=scope, source_facts=view.facts).binding.declarations), 1)
        legacy, scope, facts, _ = fixture(gross="0.02")
        self.assertEqual(legacy.descriptors[0].event.source_version, "sqlite_export_v2")
        self.assertEqual(len(build_tax_delegation_plan(legacy, scope=scope, source_facts=facts).binding.declarations), 1)
        export_row = dict(legacy.descriptors[0].raw_row)
        export_row.pop("_row_hash")
        export_row["每股送股比例"] = export_row["每股转增比例"] = None
        export_row["_row_hash"] = hashlib.sha256(json.dumps(export_row, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
        item = descriptor_from_row(export_row, table="dividend", file_sha256=legacy.descriptors[0].file_sha256)
        old_fact = replace(facts[0], event_id=item.event_id, row_sha256=export_row["_row_hash"])
        legacy = replace(legacy, descriptors=(item,))
        self.assertFalse(build_tax_delegation_plan(legacy, scope=scope, source_facts=(old_fact,)).binding.declarations)

    def test_conflicting_invalid_components_and_total_rejected(self):
        row, _, _ = original()
        row["每股送股比例"] = .1
        view, scope, _, _, _, _ = build(row)
        self.assertFalse(build_tax_delegation_plan(view.snapshot, scope=scope, source_facts=view.facts).binding.declarations)
        for field in ("每股送股比例", "每股转增比例", "每股送转"):
            for value in (True, -1, "0", float("nan"), float("inf")):
                row, _, _ = original()
                row[field] = value
                with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                    build(row)
        row, _, _ = original()
        row.update(source_version="walkforward_raw_validated_v2", kind="capitalization", share_ratio=.15,
                   rounding_rule="round_0.01", ratio_denominator=1)
        row["每股送转"] = .149971
        view, scope, _, _, _, _ = build(row)
        self.assertEqual(view.snapshot.descriptors[0].event.share_ratio, .15)
        self.assertEqual(view.snapshot.descriptors[0].raw_row["每股送转"], "0.149971")
        self.assertFalse(build_tax_delegation_plan(view.snapshot, scope=scope, source_facts=view.facts).binding.declarations)

    def test_numeric_lexeme_and_other_guards_are_independent(self):
        row, _, _ = original()
        raw = json.dumps([row], ensure_ascii=False).replace('"gross_cash_per_share": 0.02', '"gross_cash_per_share": 0.0200').encode()
        view, scope, _, _, _, _ = build(row, raw=raw, raw_numeric_lexeme="0.0200")
        self.assertEqual(view.facts[0].original_gross.as_tuple().exponent, -4)
        for options in ({"implementation": False}, {"known": False}):
            guarded, scope, _, _, _, _ = build(**options)
            self.assertFalse(build_tax_delegation_plan(guarded.snapshot, scope=scope, source_facts=guarded.facts).binding.declarations)
        guarded, scope, _, _, _, _ = build(raw_override={"方案进度": 1})
        self.assertFalse(build_tax_delegation_plan(guarded.snapshot, scope=scope, source_facts=guarded.facts).binding.declarations)
        guarded, scope, _, _, _, _ = build(raw_override={"记录类型": "touch"}, array_raw=True)
        self.assertFalse(build_tax_delegation_plan(guarded.snapshot, scope=scope, source_facts=guarded.facts).binding.declarations)
        for field in ("record_date", "ex_date", "pay_date", "gross_cash_per_share"):
            row, _, _ = original()
            row[field] = None
            view, scope, _, _, _, _ = build(row)
            self.assertFalse(build_tax_delegation_plan(view.snapshot, scope=scope, source_facts=view.facts).binding.declarations)
        for missing in ("每股派息税前", "每股送转", "派息日", "公告日期"):
            guarded, scope, _, _, _, _ = build(raw_override={missing: None})
            self.assertFalse(build_tax_delegation_plan(guarded.snapshot, scope=scope, source_facts=guarded.facts).binding.declarations)
        row, _, _ = original()
        row["gross_cash_per_share"] = "0.02"
        with self.assertRaises(ValueError):
            build(row)
        for conflict in ({"id": "8"}, {"证券代码": "BBB"}, {"每股派息税前": .03}, {"除权除息日": 20240109}):
            with self.subTest(conflict=conflict), self.assertRaises(ValueError):
                build(raw_override=conflict)
        missing_plan = build_tax_delegation_plan(view.snapshot, scope=scope, source_facts=view.facts)
        self.assertFalse(missing_plan.binding.declarations)
        self.assertEqual(missing_plan.binding.events[0].status, "UNRESOLVED")
        complete, scope, _, _, _, _ = build()
        complete_plan = build_tax_delegation_plan(complete.snapshot, scope=scope, source_facts=complete.facts)
        self.assertEqual(len(complete_plan.binding.declarations), 1)
        bad = replace(complete.facts[0], original_gross=Decimal("0.03"))
        with self.assertRaises(ValueError):
            build_tax_delegation_plan(complete.snapshot, scope=scope, source_facts=(bad,))

    def test_pins_identity_pointer_and_same_namespace_roundtrip(self):
        view, scope, _, api, payloads, refs = build()
        item = view.snapshot.descriptors[0]
        rebuilt, _ = _descriptor(item)
        self.assertEqual(rebuilt.event, item.event)
        plan = build_tax_delegation_plan(view.snapshot, scope=scope, source_facts=view.facts)
        self.assertEqual(plan.snapshot.descriptors[0].event, item.event)
        for field, value in (("event_id", "wrong"), ("source_row_id", "8"), ("source_table", "right_issue"),
                             ("source_version", "wrong"), ("source_snapshot_hash", "f" * 64), ("instrument_id", "BBB"),
                             ("pointer", "/999"), ("pointer", "/history/0")):
            with self.subTest(field=field), self.assertRaises(ValueError):
                api.build_cached_dividend_view(payloads, (replace(refs[0], **{field: value}),), scope=scope)
        with self.assertRaises(ValueError):
            api.build_cached_dividend_view({"f" * 64: next(iter(payloads.values()))}, (replace(refs[0], file_sha256="f"*64),), scope=scope)
        for options in ({"hex_override": {"4": "0x0.0p+0"}}, {"hex_override": {"0": "0x1.0p+0"}}, {"closed": False}, {"protocol_columns": True}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                build(array_raw=True, **options)
        for field, value in (("_row_hash", "f" * 64), ("_consumer_namespace", "sqlite_export_v2")):
            damaged = dict(item.raw_row)
            damaged[field] = value
            with self.assertRaises(ValueError):
                _descriptor(replace(item, raw_row=damaged))

    def test_duplicate_references_merge_and_conflicts_reject(self):
        row, _, _ = original()
        blob = json.dumps([row], ensure_ascii=False).encode() + b"\n"
        view, scope, _, api, payloads, refs = build(row, extras=((blob, row),))
        self.assertEqual(len(view.snapshot.descriptors), 1)
        self.assertEqual(len(view.facts), 1)
        self.assertEqual(len(view.snapshot.descriptors[0].raw_row["references"]), 2)
        duplicate = api.build_cached_dividend_view(payloads, (*refs, refs[0]), scope=scope)
        reversed_view = api.build_cached_dividend_view(payloads, tuple(reversed(refs)), scope=scope)
        self.assertEqual(duplicate.view_bytes, reversed_view.view_bytes)
        for field, value in (("source_version", "different"), ("gross_cash_per_share", .03), ("source_snapshot_hash", "c" * 64)):
            conflict = dict(row)
            conflict[field] = value
            blob = json.dumps([conflict], ensure_ascii=False).encode()
            with self.subTest(field=field), self.assertRaises(ValueError):
                build(row, extras=((blob, conflict),))
        with self.assertRaises(ValueError):
            build(row, raw=b'[{"event_id":"one","event_id":"two"}]')
