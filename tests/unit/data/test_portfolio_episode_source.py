"""Owned synthetic parquet tests; execution requires the explicit CPU slot."""
from __future__ import annotations

import hashlib
import importlib
import json
import tempfile
import unittest
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

# This fixture establishes a namespace data package without executing its facade.
from tests.unit.data.test_portfolio_episode_inputs import synthetic_frame

reader = importlib.import_module("data.reader")
inputs = importlib.import_module("data.portfolio_episode_inputs")
producer = importlib.import_module("data.portfolio_episode_source")
inventory_api = importlib.import_module("data.source_inventory")
EpisodeSpec = inputs.EpisodeSpec
InventoryLimits = inventory_api.InventoryLimits
LabelFreeInventoryConfig = inventory_api.LabelFreeInventoryConfig
LabelFreeSourceInventory = inventory_api.LabelFreeSourceInventory
plan_episode_source = producer.plan_episode_source
build_episode_source = producer.build_episode_source


class EpisodeSourceTests(unittest.TestCase):
    def setUp(self):
        root = Path(__file__).resolve().parents[3] / "tmp"
        root.mkdir(exist_ok=True)
        self.root = Path(tempfile.mkdtemp(prefix="episode_source_", dir=root))
        self.frame = synthetic_frame().drop(columns=["_source_row", "_transform_context"])
        self.source = self.root / "owned.parquet"
        self.spec = EpisodeSpec("synthetic-source", "2021-03-01", "2021-04-10")
        self.limits = InventoryLimits(32*1024**2, 1024**3, 16*1024**2)
        self.write()

    def write(self):
        pq.write_table(pa.Table.from_pandas(self.frame, preserve_index=False), self.source, row_group_size=37)

    def config(self):
        return LabelFreeInventoryConfig(str(self.source), self.spec.start_date, self.spec.end_date)

    def legacy_config(self):
        return SimpleNamespace(parquet_path=str(self.source), start_date=self.spec.start_date,
                               end_date=self.spec.end_date, seq_len=60, horizon=10, normalize="relative",
                               label_mode="excess", filter_is_trading=True, max_codes=None,
                               max_windows_per_code=None, require_labels=True, role="training",
                               exclude_codes=False, excluded_codes_path=None, mkt_factors=True)

    def build(self, name):
        cfg = self.config()
        plan = plan_episode_source(self.source, cfg, self.spec, self.limits, metadata_io_limit=1024**2)
        return build_episode_source(plan, cfg, self.spec, inventory_ref=self.root/name,
                                    projection_limits=self.limits, metadata_io_limit=1024**2)

    def test_explicit_label_free_inventory_retains_context_only_and_tail(self):
        produced = self.build("label_free")
        self.assertIs(type(produced.inventory), LabelFreeSourceInventory)
        self.assertEqual(produced.inventory.schema, "label_free_source_inventory_v1")
        self.assertNotIn("role", json.loads(produced.inventory.config_json))
        self.assertNotIn("require_labels", json.loads(produced.inventory.config_json))
        rows = produced.rows
        self.assertIn("H", rows.codes)
        h = rows.codes.index("H")
        self.assertEqual(rows.offsets[h+1]-rows.offsets[h], 59)
        self.assertEqual(rows.day_refs("2021-04-10", ("C2",)).candidates, ("C2",))
        self.assertEqual(rows.day_refs("2021-04-10", ("C1",)).issues[0].reason, "insufficient_history")
        for day in pd.date_range("2021-03-31", "2021-04-10"):
            self.assertEqual(len(rows.day_refs(day.date().isoformat(), ("A",)).refs), 1)

    def test_context_only_future_live_counterexample_is_prefix_invariant(self):
        before = self.build("before")
        cutoff, codes = "2021-03-05", ("A", "B", "C2", "C1", "H")
        old = before.rows.day_refs(cutoff, codes)
        added = self.frame[self.frame.code == "H"].iloc[[-1]].copy()
        added["kline_time"] = pd.Timestamp("2021-04-10")
        self.frame = pd.concat([self.frame, added], ignore_index=True)
        self.source = self.root / "owned_future.parquet"
        self.write()
        after = self.build("after")
        new = after.rows.day_refs(cutoff, codes)
        self.assertEqual(old.candidates, new.candidates)
        self.assertEqual(old.issues, new.issues)
        self.assertNotEqual(before.rows.generation, after.rows.generation)
        self.assertNotEqual(before.projection_digest, after.projection_digest)
        for left, right in zip(old.refs, new.refs, strict=True):
            self.assertEqual((left.code, left.start, left.end, left.cutoff),
                             (right.code, right.start, right.end, right.cutoff))
            for store, ref in ((before.rows, left), (after.rows, right)):
                self.assertEqual(ref.generation, store.generation)
            lo = before.rows.offsets[before.rows.codes.index(left.code)]
            hi = after.rows.offsets[after.rows.codes.index(right.code)]
            np.testing.assert_array_equal(before.rows.dates[lo+left.start:lo+left.end+1],
                                          after.rows.dates[hi+right.start:hi+right.end+1])
            np.testing.assert_array_equal(before.rows.source_rows[lo+left.start:lo+left.end+1],
                                          after.rows.source_rows[hi+right.start:hi+right.end+1])
        self.assertEqual(before.rows.gather(old.refs, 2).tobytes(), after.rows.gather(new.refs, 2).tobytes())
        with self.assertRaises(ValueError):
            after.rows.gather(old.refs, 2)

    def test_no_future_label_computation_or_column_decode(self):
        calls = []
        original = reader._filter_row_group

        def observed(pf, rg, columns, predicate, **kwargs):
            calls.append(tuple(columns))
            self.assertNotIn("future_ret", columns)
            self.assertNotIn("label_valid", columns)
            return original(pf, rg, columns, predicate, **kwargs)

        with patch.object(reader, "_filter_row_group", side_effect=observed), patch.object(
                reader, "_future_ret_open_open", side_effect=AssertionError("no y allowed")):
            produced = self.build("no_y")
        self.assertTrue(calls)
        self.assertIn("volume", producer.EPISODE_SOURCE_COLUMNS)
        self.assertIn("TOT_SHARE", producer.EPISODE_SOURCE_COLUMNS)
        report = json.loads(produced.report_json)
        self.assertFalse(report["labels_computed"])
        self.assertFalse(report["label_valid_filter"])
        self.assertEqual(report["projection"]["selected_rows"], len(produced.rows.dates))

    def test_v1_default_snapshot_schema_digest_and_live_selection_remain(self):
        cfg = self.legacy_config()
        text, config_hash = inventory_api.config_snapshot(cfg)
        expected = dict(vars(cfg), parquet_path=str(self.source.resolve()))
        self.assertEqual(text, json.dumps(expected, sort_keys=True))
        canonical = json.dumps(expected, sort_keys=True, separators=(",", ":"), allow_nan=False)
        self.assertEqual(config_hash, hashlib.sha256(canonical.encode()).hexdigest())
        plan = inventory_api.plan_source_inventory(self.source, cfg, self.limits)
        legacy = inventory_api.build_source_inventory(plan, inventory_ref=self.root/"v1")
        self.assertIs(type(legacy), inventory_api.SourceInventory)
        self.assertEqual(legacy.schema, "source_inventory_v1")
        self.assertNotIn("H", legacy.codes)
        self.assertNotIn("calendar_mode", json.loads(legacy.config_json))
        expected_payload = {"schema": legacy.schema, "ref": legacy.inventory_ref,
                            "source": json.loads(legacy.source_identity_json), "config": legacy.config_digest,
                            "codes": legacy.codes, "report": json.loads(legacy.report_json),
                            "arrays": [(n, a.dtype, a.shape, hashlib.sha256(a.data).hexdigest()) for n, a in legacy.arrays]}
        old_hash_bytes = json.dumps(expected_payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
        self.assertEqual(legacy.digest, hashlib.sha256(old_hash_bytes).hexdigest())
        self.assertEqual(set(asdict(legacy)), {"schema", "inventory_ref", "source_identity_json", "config_json",
                                             "config_digest", "codes", "arrays", "digest", "report_json"})
        added = self.frame[self.frame.code == "H"].iloc[[-1]].copy()
        added["kline_time"] = pd.Timestamp("2021-04-10")
        self.frame = pd.concat([self.frame, added], ignore_index=True)
        self.source = self.root / "v1_future.parquet"
        self.write()
        after_cfg = self.legacy_config()
        after_plan = inventory_api.plan_source_inventory(self.source, after_cfg, self.limits)
        after = inventory_api.build_source_inventory(after_plan, inventory_ref=self.root/"v1_future")
        self.assertIn("H", after.codes)

    def test_explicit_contracts_cannot_cross_or_disguise_roles(self):
        cfg = self.config()
        plan = plan_episode_source(self.source, cfg, self.spec, self.limits)
        self.assertIs(type(plan), inventory_api.LabelFreeInventoryPlan)
        with self.assertRaises(ValueError):
            inventory_api.build_source_inventory(plan, inventory_ref=self.root/"wrong_v1")
        produced = self.build("explicit")
        with self.assertRaises(ValueError):
            inventory_api.validate_inventory(produced.inventory, self.source, self.legacy_config())
        with self.assertRaises(ValueError):
            inventory_api.SourceInventory(**{key: getattr(produced.inventory, key) for key in asdict(produced.inventory)})
        with self.assertRaises(ValueError):
            plan_episode_source(self.source, replace(cfg, calendar_mode="supervised"), self.spec, self.limits)
        with self.assertRaises(ValueError):
            plan_episode_source(self.source, cfg, replace(self.spec, end_date="2021-04-09"), self.limits)
        with self.assertRaises(TypeError):
            plan_episode_source(self.source, self.legacy_config(), self.spec, self.limits)


if __name__ == "__main__":
    unittest.main()
