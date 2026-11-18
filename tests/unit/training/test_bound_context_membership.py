"""Synthetic supervised context membership; no model/optimizer execution."""
from __future__ import annotations

import json
import tempfile
import unittest
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from data import reader
from data.dataset import ParquetDataConfig
from data.schema import APPROVED_RAW_FEATURES
from data.source_inventory import (
    InventoryLimits,
    PastOnlySourceInventory,
    build_source_inventory,
    config_snapshot,
    plan_source_inventory,
    validate_inventory,
)
from data.training_binding import SplitBounds
from data.training_preflight import (
    BuildLimits,
    bind_prepared_dataset,
    build_private_training_generation,
    plan_source_build,
)
from tests.unit.data.test_portfolio_episode_inputs import synthetic_frame
from training.bound_initialization import BoundRunSpec, InitializationBudget, _role_cfg


class BoundContextMembershipTests(unittest.TestCase):
    def setUp(self):
        root = Path(__file__).resolve().parents[3] / "tmp"
        root.mkdir(exist_ok=True)
        self.root = Path(tempfile.mkdtemp(prefix="bound_context_", dir=root))
        self.frames = {}

    def source(self, role, future=False):
        start = "2020-10-01" if role == "training" else "2021-04-01"
        frame = synthetic_frame().drop(columns=["_source_row", "_transform_context"])
        frame["kline_time"] += pd.Timestamp(start)-pd.Timestamp("2021-03-01")
        if future:
            extra = frame[frame.code == "H"].iloc[[-1]].copy()
            extra["kline_time"] = pd.Timestamp("2021-03-31" if role == "training" else "2021-09-30")
            frame = pd.concat([frame, extra], ignore_index=True)
            frame = frame.sample(frac=1, random_state=11).reset_index(drop=True)
        path = self.root / f"{role}_{future}.parquet"
        self.frames[str(path)] = frame.reset_index(drop=True)
        pq.write_table(pa.Table.from_pandas(frame, preserve_index=False), path, row_group_size=37)
        return path

    def config(self, path, role, mode):
        start, end = ("2020-10-01", "2021-03-31") if role == "training" else ("2021-04-01", "2021-09-30")
        return ParquetDataConfig(parquet_path=str(path), role=role, start_date=start, end_date=end,
                                 normalize="relative", label_mode="excess", cs_rank=True, mkt_factors=True,
                                 feature_cols=list(APPROVED_RAW_FEATURES), exclude_codes=False,
                                 num_workers=0, batch_size=16, cache_enabled=False, context_membership=mode)

    def build(self, cfg, name):
        narrow = plan_source_inventory(cfg.parquet_path, cfg, InventoryLimits(32*1024**2, 1024**3, 8*1024**2))
        inventory = build_source_inventory(narrow, inventory_ref=self.root/(name+"_inv"))
        wide = plan_source_build(cfg.parquet_path, cfg, BuildLimits(64*1024**2, 1024**3, 8*1024**2),
                                 inventory=inventory, supervised_train_bounds=("2020-10-01", "2021-03-31"),
                                 split_bounds=SplitBounds(cfg.start_date, cfg.end_date, cfg.end_date))
        prepared = build_private_training_generation(wide, generation_ref=self.root/(name+"_gen"))
        self.assertEqual(prepared.production.status, "PASS", prepared.production.reasons)
        dataset, _ = bind_prepared_dataset(prepared, prepared.spec, prepared.generation_digest, expected_role=cfg.role)
        self.assertIs(dataset.bound.bundle, prepared.bundle)
        return inventory, prepared, dataset

    def prefix(self, dataset, cutoff):
        ids = [i for i in range(len(dataset)) if dataset.bound.sample(i).label_date <= cutoff]
        self.assertTrue(ids)
        keys = [(dataset.bound.sample(i).code, dataset.bound.sample(i).label_date, dataset.bound.sample(i).start) for i in ids]
        batch = dataset.__getitems__(ids)
        features = np.stack([item[0].numpy() for item in batch])
        labels = np.array([item[1].item() for item in batch])
        returns = dataset.label_returns(tuple(str(i) for i in ids))
        return keys, features, labels, returns

    def test_past_only_train_and_validation_future_H_prefix(self):
        for role, cutoff in (("training", "2020-10-05"), ("validation", "2021-04-05")):
            cfg = self.config(self.source(role), role, "past_only_v1")
            inv, prepared, before = self.build(cfg, role+"_before")
            self.assertIs(type(inv), PastOnlySourceInventory)
            self.assertIn("H", inv.codes)
            future_cfg = self.config(self.source(role, True), role, "past_only_v1")
            _, after_prepared, after = self.build(future_cfg, role+"_after")
            left, right = self.prefix(before, cutoff), self.prefix(after, cutoff)
            self.assertEqual(left[0], right[0])
            for a, b in zip(left[1:], right[1:], strict=True):
                self.assertEqual(a.tobytes(), b.tobytes())
            self.assertNotEqual(prepared.generation_digest, after_prepared.generation_digest)
            self.assertNotEqual(before.bound.sample(0).source_rows, after.bound.sample(0).source_rows)
            traced = []
            for dataset, path in ((before, cfg.parquet_path), (after, future_cfg.parquet_path)):
                sample = dataset.bound.sample(0)
                physical = self.frames[path].iloc[list(sample.source_rows)]
                self.assertTrue((physical.code == sample.code).all())
                dates = tuple(str(day) for day in physical.kline_time.to_numpy(dtype="datetime64[D]"))
                self.assertEqual(dates[59], sample.label_date)
                self.assertEqual(dates[70], sample.end_date)
                traced.append(dates)
            self.assertEqual(traced[0], traced[1])
            self.assertFalse(any(before.bound.sample(i).code == "H" for i in range(len(before))))
            self.assertEqual(before.preprocessing_metadata["context_membership"], "past_only_v1")

    def test_legacy_reproduces_difference_and_label_window_eligibility_is_unchanged(self):
        for role, cutoff in (("training", "2020-10-05"), ("validation", "2021-04-05")):
            path = self.source(role)
            legacy_cfg = self.config(path, role, "legacy_future_live_v1")
            legacy_inv, legacy_prepared, legacy = self.build(legacy_cfg, role+"_legacy")
            self.assertNotIn("H", legacy_inv.codes)
            old_config = asdict(legacy_cfg)
            old_config.pop("context_membership")
            old_config["parquet_path"] = str(path.resolve())
            self.assertEqual(config_snapshot(legacy_cfg)[0], json.dumps(old_config, sort_keys=True))
            past_cfg = replace(legacy_cfg, context_membership="past_only_v1")
            past_inv, past_prepared, past = self.build(past_cfg, role+"_past")
            self.assertEqual(legacy.label_dates(), past.label_dates())
            self.assertEqual(legacy.label_returns().tobytes(), past.label_returns().tobytes())
            self.assertEqual([(legacy.bound.sample(i).code, legacy.bound.sample(i).start) for i in range(len(legacy))],
                             [(past.bound.sample(i).code, past.bound.sample(i).start) for i in range(len(past))])
            self.assertNotEqual(legacy.preprocessing_id, past.preprocessing_id)
            self.assertNotEqual(legacy_prepared.spec.config_digest, past_prepared.spec.config_digest)
            with self.assertRaises(ValueError):
                validate_inventory(legacy_inv, path, past_cfg)
            with self.assertRaises(ValueError):
                validate_inventory(past_inv, path, legacy_cfg)
            with self.assertRaises(ValueError):
                bind_prepared_dataset(past_prepared, legacy_prepared.spec, legacy_prepared.generation_digest,
                                      expected_role=role)
            future_cfg = self.config(self.source(role, True), role, "legacy_future_live_v1")
            _, _, future = self.build(future_cfg, role+"_legacy_future")
            left, right = self.prefix(legacy, cutoff), self.prefix(future, cutoff)
            self.assertEqual(left[0], right[0])
            self.assertNotEqual(left[1].tobytes(), right[1].tobytes())
            self.assertEqual(left[2].tobytes(), right[2].tobytes())
            self.assertEqual(left[3].tobytes(), right[3].tobytes())

    def test_public_spec_split_propagation_cache_and_mode_guards(self):
        source = self.source("training")
        budget = InitializationBudget(64*1024**2, 1024**3, 16*1024**2)
        spec = BoundRunSpec(str(source), str(self.root/"output"), "2020-10-01", "2021-03-31",
                            "2021-04-01", "2021-09-30", budget,
                            epochs=12, build_only=True, context_membership="past_only_v1")
        parsed = BoundRunSpec.from_mapping({**asdict(spec), "budget": asdict(budget), "model": {}})
        for role in ("training", "validation"):
            cfg = _role_cfg(parsed, role)
            self.assertEqual(cfg.context_membership, "past_only_v1")
            self.assertEqual(cfg.role, role)
            self.assertFalse(cfg.cache_enabled)
            self.assertEqual(json.loads(config_snapshot(cfg)[0])["context_membership"], "past_only_v1")
        self.assertEqual(parsed.epochs, 12)
        self.assertNotIn("patience", asdict(parsed))
        for change in ({"cache_enabled": True}, {"rebuild_cache": True}, {"cache_dir": "cache"}):
            with self.assertRaises(ValueError):
                replace(_role_cfg(parsed, "training"), **change)
        with self.assertRaises(ValueError):
            replace(parsed, context_membership="past")
        with self.assertRaises(ValueError):
            _role_cfg(parsed, "val")
        raw = synthetic_frame()
        cfg = self.config(source, "training", "past_only_v1")
        assert cfg.start_date is not None
        raw["kline_time"] += pd.Timestamp(cfg.start_date)-pd.Timestamp("2021-03-01")
        before = reader.apply_time_filter_with_context(raw, cfg, context_membership="past_only_v1")
        self.assertIn("H", set(before.code))
        with self.assertRaises(ValueError):
            reader.apply_time_filter_with_context(raw, cfg, context_membership="legacy_future_live_v1")


if __name__ == "__main__":
    unittest.main()
