"""Owned narrow inventories and exact wide plans from explicit mini sources."""
from __future__ import annotations

import json
import unittest
from dataclasses import replace
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from data import reader
from data.source_inventory import (
    InventoryLimits,
    LogicalReader,
    build_source_inventory,
    load_source_inventory,
    plan_source_inventory,
)
from data.training_preflight import (
    BuildLimits,
    bind_prepared_dataset,
    build_private_training_generation,
    plan_source_build,
)
from tests.unit.data.test_training_preflight import MiniSourceFixture


class SourceInventoryTests(MiniSourceFixture):
    def inventory(self):
        plan = plan_source_inventory(self.source, self.cfg, InventoryLimits())
        return build_source_inventory(plan, inventory_ref=self.root / "inventory")

    def long_source(self, *, one_rg=False):
        before = self.frame.iloc[np.zeros(3000, dtype=np.int64)].copy()
        before["kline_time"] = pd.bdate_range(end="2019-12-31", periods=len(before))
        before["open"] = 10 + np.arange(len(before))*.001
        self.frame = pd.concat([before, self.frame], ignore_index=True)
        pq.write_table(pa.Table.from_pandas(self.frame, preserve_index=False), self.source,
                       row_group_size=len(self.frame) if one_rg else 120)

    def test_narrow_only_and_short_history_code_retained(self):
        original = reader._filter_row_group
        calls = []

        def checked(pf, rg, columns, predicate, **kwargs):
            calls.append(tuple(columns))
            self.assertEqual(tuple(columns), ("code", "kline_time", "is_trading"))
            return original(pf, rg, columns, predicate, **kwargs)

        with patch.object(reader, "_filter_row_group", side_effect=checked):
            inventory = self.inventory()
        self.assertEqual(inventory.codes, ("A", "B"))
        self.assertTrue(calls)
        self.assertEqual(inventory.row_count, 135)
        self.assertFalse(hasattr(inventory, "production"))
        self.assertFalse(hasattr(inventory, "receipt"))
        observed = {}
        loaded = load_source_inventory(inventory.inventory_ref, inventory.digest,
                                       explicit_source=self.source, cfg=self.cfg, io_report=observed)
        self.assertEqual(loaded.digest, inventory.digest)
        self.assertIsNot(loaded, inventory)
        self.assertEqual(loaded.get("rows").dtype, np.dtype("<i8"))
        self.assertGreater(observed["artifact_read_bytes"], 0)
        self.assertGreater(observed["source_metadata_logical_bytes"], 0)

    def test_long_history_exact_cardinality_and_whole_rg_budget(self):
        self.long_source()
        inventory = self.inventory()
        self.assertEqual(inventory.row_count, 194)
        self.assertEqual(inventory.codes, ("A", "B"))
        plan = plan_source_build(self.source, self.cfg, BuildLimits(), inventory=inventory)
        self.assertEqual(dict(plan.memory_components)["selected_rows"], 194)
        features = next(p for p in plan.passes if p.name == "features")
        with pq.ParquetFile(self.source) as pf:
            exact = sum(pf.metadata.row_group(r).column(c).total_compressed_size
                        for r in features.row_groups for c in range(pf.metadata.num_columns)
                        if pf.metadata.row_group(r).column(c).path_in_schema in features.columns)
        self.assertEqual(features.compressed_bytes, exact)
        self.assertFalse(any("sha256" in p.name for p in plan.passes))
        assert plan.estimated_artifact_bytes is not None and plan.narrow_pass is not None
        self.assertLess(plan.estimated_artifact_bytes, 200_000)
        self.assertEqual(plan.narrow_pass.columns, ("code", "kline_time", "is_trading"))
        print("INVENTORY_BUDGET_EXAMPLE", json.dumps({"source_rows": len(self.frame),
              "retained_rows": inventory.row_count, "narrow_io": json.loads(inventory.report_json),
              "wide_passes": [(p.name, p.compressed_bytes) for p in plan.passes],
              "peak_estimate": plan.estimated_peak_bytes, "components": dict(plan.memory_components),
              "artifact_estimate": plan.estimated_artifact_bytes}, sort_keys=True))

    def test_oversized_single_rg_refuses_before_wide_read(self):
        self.long_source(one_rg=True)
        inventory = self.inventory()
        plan = plan_source_build(self.source, self.cfg, BuildLimits(), inventory=inventory)
        components = dict(plan.memory_components)
        limited = replace(plan.limits, max_peak_bytes=components["runtime_baseline"]
                          + components["inventory_resident"] + components["max_rg_decode"]//2)
        denied = plan_source_build(self.source, self.cfg, limited, inventory=inventory)
        with patch.object(reader, "_filter_row_group", side_effect=AssertionError("unexpected wide decode")):
            with self.assertRaisesRegex(ValueError, "predicted RSS"):
                build_private_training_generation(denied, generation_ref=self.root / "denied")
        self.assertFalse((self.root / "denied").exists())

    def test_loaded_inventory_and_public_aliases_have_owned_lifetime(self):
        inventory = self.inventory()
        loaded = load_source_inventory(inventory.inventory_ref, inventory.digest,
                                       explicit_source=self.source, cfg=self.cfg)
        expected = loaded.get("rows").copy()
        for factory in (bytearray, memoryview, lambda buffer: memoryview(buffer).toreadonly()):
            payload = bytearray(dict(loaded.arrays)["rows"].data)
            arrays = tuple((name, replace(arr, data=factory(payload)) if name == "rows" else arr)
                           for name, arr in loaded.arrays)
            owned = replace(loaded, arrays=arrays)
            payload[:] = b"\0"*len(payload)
            np.testing.assert_array_equal(owned.get("rows"), expected)
            self.assertIs(type(dict(owned.arrays)["rows"].data), bytes)
        with self.assertRaises((TypeError, ValueError)):
            replace(loaded, arrays=list(loaded.arrays))
        bad_shape = tuple((name, replace(arr, shape=list(arr.shape)) if name == "rows" else arr)
                          for name, arr in loaded.arrays)
        with self.assertRaises((TypeError, ValueError)):
            replace(loaded, arrays=bad_shape)
        with self.assertRaisesRegex(ValueError, "digest"):
            replace(loaded, digest="0"*64)
        path = self.root / "inventory" / "rows.bytes"
        path.write_bytes(b"\0"*path.stat().st_size)
        np.testing.assert_array_equal(loaded.get("rows"), expected)
        # Existing owned inventory remains authoritative; new disk loads fail.
        plan_source_build(self.source, self.cfg, BuildLimits(), inventory=loaded)
        with self.assertRaisesRegex(ValueError, "content"):
            load_source_inventory(inventory.inventory_ref, inventory.digest,
                                  explicit_source=self.source, cfg=self.cfg)

    def test_named_load_and_plan_reject_wrong_parent_config_digest(self):
        inventory = self.inventory()
        for changes in ({"expected_digest": "0"*64},
                        {"explicit_source": self.root / "other.parquet"},
                        {"cfg": replace(self.cfg, start_date="2020-01-02")}):
            options: dict[str, Any] = {"expected_digest": inventory.digest, "explicit_source": self.source, "cfg": self.cfg}
            options.update(changes)
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                load_source_inventory(inventory.inventory_ref, **options)
        with self.assertRaisesRegex(ValueError, "configuration"):
            plan_source_build(self.source, replace(self.cfg, end_date="2020-05-18"), BuildLimits(), inventory=inventory)
        with self.assertRaisesRegex(ValueError, "latest"):
            load_source_inventory(self.root / "latest", inventory.digest, explicit_source=self.source, cfg=self.cfg)

    def test_optional_full_hash_is_separately_charged(self):
        inventory = self.inventory()
        partial = plan_source_build(self.source, self.cfg, BuildLimits(), inventory=inventory)
        full = plan_source_build(self.source, self.cfg, BuildLimits(), inventory=inventory, full_source_sha256=True)
        extra = [p for p in full.passes if p.name == "source_sha256_optional"]
        self.assertEqual(len(extra), 1)
        self.assertEqual(extra[0].compressed_bytes, self.source.stat().st_size)
        self.assertEqual(sum(p.compressed_bytes for p in full.passes)-sum(p.compressed_bytes for p in partial.passes),
                         self.source.stat().st_size)
        from data.training_preflight import _source_digest
        with patch.object(Path, "open", side_effect=AssertionError("unexpected full-file read")):
            _source_digest(partial)

    def test_metadata_proposals_do_not_decode_row_groups(self):
        with patch.object(reader, "_filter_row_group", side_effect=AssertionError("unexpected RG decode")):
            inventory_plan = plan_source_inventory(self.source, self.cfg, InventoryLimits())
            pending = plan_source_build(self.source, self.cfg, BuildLimits())
        self.assertGreater(inventory_plan.compressed_bytes, 0)
        self.assertIsNone(pending.inventory)

    def test_logical_read_limit_rejects_before_returning_source_bytes(self):
        with LogicalReader(self.source, byte_limit=1) as measured:
            with self.assertRaisesRegex(ValueError, "before read"):
                measured.read(2)
            self.assertEqual(measured.logical_bytes, 0)

    def test_metadata_planning_obeys_explicit_shared_ledger_allowance(self):
        with self.assertRaisesRegex(ValueError, "before read"):
            plan_source_inventory(self.source, self.cfg, InventoryLimits(), metadata_io_limit=1)
        inventory = self.inventory()
        with self.assertRaisesRegex(ValueError, "before read"):
            plan_source_build(self.source, self.cfg, BuildLimits(), inventory=inventory, metadata_io_limit=1)
        plan = plan_source_build(self.source, self.cfg, BuildLimits(), inventory=inventory,
                                  metadata_io_limit=4*1024**2)
        self.assertLessEqual(plan.metadata_planning_bytes, 4*1024**2)

    def test_compatibility_inventory_snapshot_counts_toward_generation_artifacts(self):
        inventory = self.inventory()
        exact = plan_source_build(self.source, self.cfg, BuildLimits(), inventory=inventory)
        assert exact.estimated_artifact_bytes is not None
        limits = replace(exact.limits, max_artifact_bytes=exact.estimated_artifact_bytes)
        pending = plan_source_build(self.source, self.cfg, limits)
        with self.assertRaisesRegex(ValueError, "predicted artifacts"):
            build_private_training_generation(pending, generation_ref=self.root / "combined_artifact_limit")
        self.assertFalse((self.root / "combined_artifact_limit" / "complete.json").exists())

    def test_named_manifest_field_layout_and_schema_are_checked(self):
        inventory = self.inventory()
        manifest = self.root / "inventory" / "inventory.json"
        original = manifest.read_bytes()
        for mode in ("extra_field", "wrong_dtype", "wrong_parent"):
            header = json.loads(original)
            if mode == "extra_field":
                header["fallback"] = "latest"
            elif mode == "wrong_dtype":
                header["payloads"][0]["dtype"] = "<f8"
            else:
                source = json.loads(header["source_identity_json"])
                source["parent"] = str(self.root / "wrong")
                header["source_identity_json"] = json.dumps(source)
            manifest.write_text(json.dumps(header), encoding="utf-8")
            with self.subTest(mode=mode), self.assertRaises((TypeError, ValueError)):
                load_source_inventory(inventory.inventory_ref, inventory.digest, explicit_source=self.source, cfg=self.cfg)
        manifest.write_bytes(original)
        changed = []
        for name, arr in inventory.arrays:
            if name == "dates":
                dates = arr.view().copy()
                dates[0] = np.datetime64("NaT", "D")
                arr = replace(arr, data=dates.tobytes())
            changed.append((name, arr))
        with self.assertRaisesRegex(ValueError, "calendar"):
            replace(inventory, arrays=tuple(changed))

    def test_source_drift_before_narrow_and_between_inventory_wide_is_fail(self):
        pending = plan_source_inventory(self.source, self.cfg, InventoryLimits())
        self.frame.loc[0, "open"] = 11.0
        self.write_source()
        with self.assertRaisesRegex(ValueError, "drift"):
            build_source_inventory(pending, inventory_ref=self.root / "stale_inventory")
        self.assertFalse((self.root / "stale_inventory" / "inventory.json").exists())
        inventory = self.inventory()
        plan = plan_source_build(self.source, self.cfg, BuildLimits(), inventory=inventory)
        self.frame.loc[0, "open"] = 12.0
        self.write_source()
        with self.assertRaisesRegex(ValueError, "source changed"):
            build_private_training_generation(plan, generation_ref=self.root / "stale_wide")
        self.assertFalse((self.root / "stale_wide" / "complete.json").exists())
        with self.assertRaisesRegex(ValueError, "drift"):
            load_source_inventory(inventory.inventory_ref, inventory.digest, explicit_source=self.source, cfg=self.cfg)

    def test_drift_during_projection_is_fail_without_publish(self):
        inventory = self.inventory()
        plan = plan_source_build(self.source, self.cfg, BuildLimits(), inventory=inventory)
        original = reader.read_training_selected

        def drift(*args, **kwargs):
            result = original(*args, **kwargs)
            self.frame.loc[0, "open"] = 99.0
            self.write_source()
            return result

        with patch.object(reader, "read_training_selected", side_effect=drift):
            with self.assertRaisesRegex(ValueError, "drift"):
                build_private_training_generation(plan, generation_ref=self.root / "during_wide")
        self.assertFalse((self.root / "during_wide" / "complete.json").exists())

    def test_selected_code_date_trading_row_all_match_inventory(self):
        inventory = self.inventory()
        plan = plan_source_build(self.source, self.cfg, BuildLimits(), inventory=inventory)
        original = reader.read_training_selected
        for field, bad in (("code", "BAD"), ("kline_time", pd.Timestamp("1999-01-01")),
                           ("is_trading", False), ("_source_row", 999)):
            def mismatched(*args, _field=field, _bad=bad, **kwargs):
                result = original(*args, **kwargs)
                result.loc[result.index[0], _field] = _bad
                return result
            with patch.object(reader, "read_training_selected", side_effect=mismatched):
                with self.subTest(field=field), self.assertRaisesRegex(ValueError, "differs from inventory"):
                    build_private_training_generation(plan, generation_ref=self.root / field)
            self.assertFalse((self.root / field / "complete.json").exists())

    def test_loaded_inventory_wide_matches_compatibility_all_outputs(self):
        self.cfg.start_date = str(self.frame.kline_time.iloc[75].date())
        self.frame.loc[5:11, "is_trading"] = False
        self.frame = self.frame.iloc[np.random.default_rng(31).permutation(len(self.frame))].copy()
        self.write_source()
        inventory = self.inventory()
        loaded = load_source_inventory(inventory.inventory_ref, inventory.digest,
                                       explicit_source=self.source, cfg=self.cfg)
        pending = plan_source_build(self.source, self.cfg, BuildLimits())
        self.assertIsNone(pending.estimated_artifact_bytes)
        self.assertFalse(any(p.name == "features" for p in pending.passes))
        compat = build_private_training_generation(pending, generation_ref=self.root / "compat")
        plan = plan_source_build(self.source, self.cfg, BuildLimits(), inventory=loaded)
        with patch.object(reader, "read_training_calendar", side_effect=AssertionError("narrow fallback")):
            explicit = build_private_training_generation(plan, generation_ref=self.root / "explicit")
        old, _ = bind_prepared_dataset(compat, compat.spec, compat.generation_digest)
        new, _ = bind_prepared_dataset(explicit, explicit.spec, explicit.generation_digest)
        self.assertIsNot(old.bound.bundle, new.bound.bundle)
        self.assertIsNot(compat.production, explicit.production)
        self.assertEqual(len(old), len(new))
        for i in range(len(new)):
            self.assertEqual(old.bound.sample(i), new.bound.sample(i))
            for a, b in zip(old[i], new[i], strict=True):
                np.testing.assert_array_equal(a, b)
        partial_report = json.loads(explicit.report_json)
        self.assertEqual(partial_report["optional_full_source_hash_bytes"], 0)
        self.assertIn("full source/PIT unverified", partial_report["source_credit"])
        full_plan = plan_source_build(self.source, self.cfg, BuildLimits(), inventory=loaded, full_source_sha256=True)
        full = build_private_training_generation(full_plan, generation_ref=self.root / "full_hash")
        self.assertEqual(json.loads(full.report_json)["optional_full_source_hash_bytes"], self.source.stat().st_size)
        print("PROJECTION_IO_EXAMPLE", json.dumps(partial_report["projection_io"], sort_keys=True))


if __name__ == "__main__":
    unittest.main()
