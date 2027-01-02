"""Pure direct-loader tests; package facade integration is a separate scope."""

import hashlib
import importlib.util
import json
import math
import struct
import sys
import unittest
from dataclasses import FrozenInstanceError, replace
from datetime import date
from pathlib import Path
from unittest.mock import patch

_BASE_SPEC = importlib.util.find_spec("backtest_core.ext.ashare_ca.ca_core.phase_facts")
assert _BASE_SPEC is not None and _BASE_SPEC.origin is not None
TARGET = Path(_BASE_SPEC.origin)
_MODULE_NAME = "_ashare_ca_phase_facts_pure"
SPEC = importlib.util.spec_from_file_location(_MODULE_NAME, TARGET)
assert SPEC is not None and SPEC.loader is not None
pf = importlib.util.module_from_spec(SPEC)
sys.modules[_MODULE_NAME] = pf
try:
    SPEC.loader.exec_module(pf)
except Exception:
    sys.modules.pop(_MODULE_NAME, None)
    raise
module_file = pf.__file__
assert module_file is not None
assert Path(module_file).resolve() == TARGET.resolve()


def event(**changes):
    row = {
        "event_id": "dividend:7", "instrument_id": "AAA", "kind": "capitalization",
        "source_table": "dividend", "source_row_id": "7", "source_snapshot_hash": "c" * 64,
        "source_version": "walkforward_raw_validated_v2", "record_date": "2021-03-31",
        "ex_date": "2021-04-01", "pay_date": None, "listing_date": "2021-04-01",
        "announced_date": "2021-03-25", "known_at": None, "known_at_quality": "unknown",
        "gross_cash_per_share": None, "share_ratio": 0.6, "bonus_tax_rule": None,
        "fractional_cash_rule": None, "rounding_rule": None, "ratio_denominator": None,
        "reference_price": None, "reference_source": None, "reference_version": None,
    }
    row.update(changes)
    return row


def scope(**changes):
    values = {
        "phase_id": "train", "period_id": "episode-1", "signal_start": date(2020, 10, 1),
        "signal_end": date(2021, 3, 31), "anchor": date(2020, 9, 30),
        "history_start": date(2020, 9, 1), "main_dates": (date(2020, 10, 9), date(2021, 3, 31)),
        "buffer_dates": (date(2021, 4, 1), date(2021, 4, 6)),
        "economic_roster": ("AAA",), "eligibility_source": None, "eligibility_status": "unknown",
        "opening_mode": "empty_reset", "opening_source": "declared-zero-opening",
    }
    values.update(changes)
    return pf.PhaseScope(**values)


def artifact(rows=None, *, source_id="source-1", role="actions", raw=None):
    raw = raw if raw is not None else json.dumps([event()] if rows is None else rows).encode()
    ref = pf.ArtifactRef(source_id, "D:/sealed/" + source_id + ".json", len(raw),
                         hashlib.sha256(raw).hexdigest(), role, "walkforward_events_v2", "producer_row_hash")
    return pf.ArtifactPayload(ref, raw)


def build(rows=None, **changes):
    return pf.build_phase_facts(scope(**changes), (artifact(rows),), pf.CoverageClaims("caller", True, True))


class PhaseFactsTests(unittest.TestCase):
    def restore(self, value, **changes):
        args = {"expected_scope_digest": value.scope_digest, "expected_sources": value.sources,
                "expected_binding_digest": value.digest}
        args.update(changes)
        return pf.from_payload(pf.to_payload(value), **args)

    def test_source_pins_and_size_are_checked_on_actual_bytes(self):
        source = artifact()
        for ref in (replace(source.ref, size=source.ref.size + 1), replace(source.ref, sha256="f" * 64)):
            with self.subTest(ref=ref), self.assertRaises(ValueError):
                pf.build_phase_facts(scope(), (pf.ArtifactPayload(ref, source.content),), pf.CoverageClaims())

    def test_unknowns_and_nulls_are_not_promoted_from_announcements_or_claims(self):
        value = build()
        row = value.facts[0].to_row()
        self.assertIsNone(row["known_at"])
        self.assertIsNone(row["gross_cash_per_share"])
        self.assertIn("source_events_coverage_claim_only", value.unknown)
        self.assertIn("economic_eligibility_unverified", value.unknown)
        self.assertIn("known_at_unknown:dividend:7", value.unknown)
        self.assertFalse(hasattr(value, "verified"))

    def test_future_source_coverage_never_sets_economic_eligibility(self):
        value = build([event(instrument_id="FUTURE")])
        self.assertEqual(value.scope.economic_roster, ("AAA",))
        self.assertEqual(value.source_codes, ("FUTURE",))
        self.assertEqual(value.scope.eligibility_status, "unknown")

    def test_independent_phase_rosters_can_reuse_the_same_source(self):
        first = build()
        other = build(economic_roster=("BBB",), eligibility_status="declared", eligibility_source="phase-local")
        self.assertEqual(first.facts, other.facts)
        self.assertNotEqual(first.scope_digest, other.scope_digest)
        self.assertNotEqual(first.digest, other.digest)

    def test_duplicate_identical_events_keep_all_source_references(self):
        inputs = (artifact(source_id="main"), artifact(source_id="history", role="history"))
        value = pf.build_phase_facts(scope(), inputs, pf.CoverageClaims())
        self.assertEqual(len(value.facts), 1)
        self.assertEqual(value.facts[0].source_ids, ("history", "main"))
        self.assertEqual(len(value.sources), 2)

    def test_conflicting_identity_is_rejected_even_for_python_equal_numbers(self):
        for left, right in ((0.0, -0.0), (0, 0.0), (0.6, 0.7)):
            with self.subTest(left=left, right=right), self.assertRaises(ValueError):
                pf.build_phase_facts(scope(), (artifact([event(share_ratio=left)]),
                    artifact([event(share_ratio=right)], source_id="history", role="history")), pf.CoverageClaims())

    def test_signed_zero_and_float_bits_survive_roundtrip(self):
        value = build([event(share_ratio=-0.0, gross_cash_per_share=math.nextafter(0.07, math.inf))])
        restored = self.restore(value)
        row = restored.facts[0].to_row()
        self.assertEqual(struct.pack(">d", row["share_ratio"]), struct.pack(">d", -0.0))
        self.assertEqual(struct.pack(">d", row["gross_cash_per_share"]),
                         struct.pack(">d", math.nextafter(0.07, math.inf)))
        self.assertNotEqual(value.digest, build([event(share_ratio=0.0,
            gross_cash_per_share=math.nextafter(0.07, math.inf))]).digest)

    def test_decimal_source_spelling_is_preserved_without_float_conversion(self):
        row = self.restore(build([event(gross_cash_per_share="0.070000000000000001")])).facts[0].to_row()
        self.assertEqual(row["gross_cash_per_share"], "0.070000000000000001")

    def test_all_stage_dates_are_retained_across_history_anchor_and_buffer(self):
        value = build([event(record_date="2020-09-02", pay_date="2021-04-08")])
        self.assertEqual(value.facts[0].to_row()["pay_date"], "2021-04-08")
        self.assertEqual(dict(value.facts[0].stages), {
            "record_date": "history", "ex_date": "buffer", "pay_date": "after_execution",
            "listing_date": "buffer"})

    def test_roundtrip_is_strict_detached_and_expected_scope_bound(self):
        value = build()
        restored = self.restore(value)
        self.assertEqual(restored, value)
        payload = pf.to_payload(value)
        payload["facts"][0]["row"]["share_ratio"] = 9
        self.assertEqual(value.facts[0].to_row()["share_ratio"], 0.6)
        with self.assertRaises(ValueError):
            self.restore(value, expected_scope_digest="0" * 64)
        with self.assertRaises(ValueError):
            self.restore(value, expected_binding_digest="0" * 64)
        with self.assertRaises(ValueError):
            self.restore(value, expected_sources=(replace(value.sources[0], source_hash_role="unknown"),))

    def test_scope_is_frozen_and_does_not_alias_input_sequences(self):
        roster = ["AAA"]
        dates = [date(2020, 10, 9), date(2021, 3, 31)]
        spec = scope(economic_roster=roster, main_dates=dates)
        roster.clear()
        dates.clear()
        self.assertEqual(spec.economic_roster, ("AAA",))
        self.assertEqual(len(spec.main_dates), 2)
        with self.assertRaises(FrozenInstanceError):
            spec.period_id = "changed"

    def test_raw_row_hash_role_is_separate_from_file_hash(self):
        value = build()
        self.assertEqual(value.facts[0].to_row()["source_snapshot_hash"], "c" * 64)
        self.assertNotEqual(value.sources[0].sha256, "c" * 64)
        self.assertEqual(value.sources[0].source_hash_role, "producer_row_hash")

    def test_rehashed_projection_cannot_replace_external_binding_identity(self):
        trusted = build()
        changed = build([event(share_ratio=0.7)])
        forged = pf.to_payload(changed)
        forged["sources"] = pf.to_payload(trusted)["sources"]
        forged["digest"] = pf.binding_digest(forged)
        with self.assertRaises(ValueError):
            pf.from_payload(forged, expected_scope_digest=trusted.scope_digest,
                expected_sources=trusted.sources, expected_binding_digest=trusted.digest)

    def test_fields_formats_versions_and_duplicate_json_keys_are_rejected(self):
        bad_rows = [event(extra=1), {k: v for k, v in event().items() if k != "known_at"},
                    event(source_version="future"), event(ex_date="2021-4-01"),
                    event(known_at="2021-03-25T00:00:00+08:00"), event(ratio_denominator=True)]
        for row in bad_rows:
            with self.subTest(row=row), self.assertRaises(ValueError):
                build([row])
        for raw in (b'[{"event_id":"a","event_id":"b"}]', b'[] trailing'):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                pf.build_phase_facts(scope(), (artifact(raw=raw),), pf.CoverageClaims())
        with self.assertRaises(ValueError):
            replace(artifact().ref, format_version="future")

    def test_nonfinite_and_bool_amounts_are_rejected(self):
        for field in ("share_ratio", "gross_cash_per_share", "reference_price"):
            for number in (True, math.nan, math.inf, -1):
                with self.subTest(field=field, number=number), self.assertRaises(ValueError):
                    build([event(**{field: number})])

    def test_bad_scope_dates_claim_types_and_duplicate_refs_are_rejected(self):
        for changes in ({"anchor": date(2020, 10, 9)}, {"economic_roster": ("AAA", "AAA")},
                        {"buffer_dates": (date(2021, 3, 31),)}, {"eligibility_status": "verified"},
                        {"main_dates": (date(2021, 3, 31), date(2020, 10, 9))}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                scope(**changes)
        with self.assertRaises(ValueError):
            pf.CoverageClaims("caller", 1, True)
        item = artifact()
        with self.assertRaises(ValueError):
            pf.build_phase_facts(scope(), (item, item), pf.CoverageClaims())

    def test_wire_rejects_extra_keys_wrong_sources_and_forged_unknowns(self):
        value = build()
        for mutate in (lambda p: p.update(extra=True), lambda p: p["unknown"].clear(),
                       lambda p: p["facts"][0]["source_ids"].append("foreign"),
                       lambda p: p["facts"][0].update(extra="forged")):
            payload = pf.to_payload(value)
            mutate(payload)
            with self.assertRaises(ValueError):
                pf.from_payload(payload, expected_scope_digest=value.scope_digest,
                    expected_sources=value.sources, expected_binding_digest=value.digest)

    def test_json_wire_roundtrip_retains_float_bits_and_all_duplicate_offsets(self):
        rows = [event(share_ratio=-0.0), event(share_ratio=-0.0)]
        value = build(rows)
        self.assertEqual(value.facts[0].references, (("source-1", 0), ("source-1", 1)))
        wire = json.loads(json.dumps(pf.to_payload(value), allow_nan=False))
        actual = pf.from_payload(wire, expected_scope_digest=value.scope_digest,
            expected_sources=value.sources, expected_binding_digest=value.digest)
        self.assertEqual(actual, value)
        self.assertEqual(math.copysign(1, actual.facts[0].to_row()["share_ratio"]), -1)

    def test_build_and_restore_do_not_open_source_paths(self):
        inputs, spec, claims = (artifact(),), scope(), pf.CoverageClaims()
        with patch("builtins.open", side_effect=AssertionError("unexpected IO")), \
                patch.object(Path, "open", side_effect=AssertionError("unexpected path IO")):
            value = pf.build_phase_facts(spec, inputs, claims)
            self.assertEqual(self.restore(value), value)

    def test_absolute_source_paths_and_unknown_hash_roles_are_explicit(self):
        with self.assertRaises(ValueError):
            replace(artifact().ref, path="relative.json")
        with self.assertRaises(ValueError):
            replace(artifact().ref, path="D:/sealed/../other.json")
        source = artifact()
        value = pf.build_phase_facts(scope(), (replace(source,
            ref=replace(source.ref, source_hash_role="unknown")),), pf.CoverageClaims())
        self.assertIn("source_snapshot_hash_role_unknown:source-1", value.unknown)

    def test_known_timestamp_quality_is_preserved_without_reinterpreting_date_only(self):
        for quality, known in (("date_only", "2021-03-25"),
                               ("verified_timestamp", "2021-03-25T15:00:00+08:00")):
            row = build([event(known_at_quality=quality, known_at=known)]).facts[0].to_row()
            self.assertEqual((row["known_at_quality"], row["known_at"]), (quality, known))
        with self.assertRaises(ValueError):
            build([event(known_at_quality="verified_timestamp", known_at="20210325T150000+0800")])


if __name__ == "__main__":
    unittest.main()
