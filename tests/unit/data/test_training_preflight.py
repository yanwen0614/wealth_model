"""Private training generation tests use only explicitly created mini parquet."""
from __future__ import annotations

import tempfile
import unittest
import weakref
from dataclasses import replace
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from data.dataset import ParquetDataConfig, ParquetDataset
from data.schema import APPROVED_RAW_FEATURES
from data.training_preflight import (
    BuildLimits,
    bind_prepared_dataset,
    build_private_training_generation,
    plan_source_build,
)


class MiniSourceFixture(unittest.TestCase):
    def setUp(self):
        root = Path(__file__).resolve().parents[3] / "tmp"
        root.mkdir(exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(dir=root)
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        days = pd.bdate_range("2020-01-01", periods=100)
        frames = []
        for code, selected, rate in (("A", days, 0.001), ("B", days[65:], 0.01)):
            n = len(selected)
            values: dict[str, Any] = {col: np.full(n, 0.5) for col in APPROVED_RAW_FEATURES}
            values.update(code=[code]*n, kline_time=selected, is_trading=[True]*n)
            values["open"] = 10 * np.exp(np.arange(n)*rate)
            values["close"] = values["open"]
            frames.append(pd.DataFrame(values))
        self.frame = pd.concat(frames, ignore_index=True)
        self.source = self.root / "fixture.parquet"
        self.write_source()
        self.cfg = ParquetDataConfig(
            parquet_path=str(self.source), start_date="2020-01-01",
            end_date=str(np.asarray(days, dtype="datetime64[D]")[-1]), normalize="relative", role="training",
            label_mode="excess", cs_rank=True, mkt_factors=True, num_workers=0,
            batch_size=4, exclude_codes=False,
        )

    def write_source(self):
        pq.write_table(pa.Table.from_pandas(self.frame, preserve_index=False),
                       self.source, row_group_size=23)

    def prepare(self):
        plan = plan_source_build(self.source, self.cfg, BuildLimits())
        return build_private_training_generation(plan, generation_ref=self.root / "generation")


class TrainingPreflightTests(MiniSourceFixture):
    def test_complete_contributor_universe_and_default_regression(self):
        prepared = self.prepare()
        self.assertEqual(prepared.production.status, "PASS")
        bound, receipt = bind_prepared_dataset(prepared, prepared.spec, prepared.generation_digest)
        self.assertEqual(receipt.meaning, "binding_established")
        old = ParquetDataset(self.cfg)
        self.assertEqual(len(bound), len(old))
        np.testing.assert_array_equal(bound[0][0], old[0][0])
        i = next(i for i in range(len(bound)) if bound.bound.sample(i).label_position == 65)
        expected = np.float32((np.float32(np.exp(.01)-1)-np.float32(np.exp(.1)-1))/2)
        self.assertAlmostEqual(bound[i][2].item(), float(expected), places=7)
        self.assertAlmostEqual(old[i][2].item(), 0.0, places=7)
        self.assertEqual(tuple(bound[i][0].shape), (80, 60))
        self.assertEqual(bound.bound.bundle.index.codes, ("A", "B"))

    def test_wrong_generation_rejected(self):
        prepared = self.prepare()
        with self.assertRaisesRegex(ValueError, "generation"):
            bind_prepared_dataset(prepared, prepared.spec, "0"*64)

    def test_owned_store_item_batch_and_loader_policy(self):
        prepared = self.prepare()
        dataset, _ = bind_prepared_dataset(prepared, prepared.spec, prepared.generation_digest)
        item = dataset[0]
        batch = dataset.__getitems__([0, 1])
        np.testing.assert_array_equal(item[0], batch[0][0])
        item[0].fill_(123)
        item[1].fill_(0)
        self.assertFalse((dataset[0][0].numpy() == 123).any())
        for _, frozen in prepared.store:
            with self.assertRaises(ValueError):
                frozen.view().setflags(write=True)
        with self.assertRaisesRegex(ValueError, "batch"):
            dataset.__getitems__([0]*5)
        loader = dataset.dataloader()
        self.assertEqual(loader.num_workers, 0)
        self.assertFalse(loader.pin_memory)
        self.assertFalse(loader.drop_last)
        self.assertEqual(len(loader), (len(dataset)+3)//4)
        self.assertEqual(tuple(next(iter(loader))[0].shape), (4, 80, 60))
        self.assertIn('"shuffle": false', prepared.config_json)
        self.assertIn('"sampler": "sequential"', prepared.config_json)

    def test_metadata_only_plan_budget_refusal_and_exclusive_generation(self):
        with patch("data.reader._filter_row_group", side_effect=AssertionError("decode")):
            plan = plan_source_build(self.source, self.cfg, BuildLimits(max_compressed_bytes=1))
        generation = self.root / "denied"
        with self.assertRaisesRegex(ValueError, "IO"):
            build_private_training_generation(plan, generation_ref=generation)
        self.assertFalse(generation.exists())
        plan = plan_source_build(self.source, self.cfg, BuildLimits(max_peak_bytes=1))
        with self.assertRaisesRegex(ValueError, "RSS"):
            build_private_training_generation(plan, generation_ref=generation)
        self.assertFalse(generation.exists())
        prepared = self.prepare()
        with self.assertRaises(FileExistsError):
            build_private_training_generation(plan_source_build(self.source, self.cfg, BuildLimits()),
                                               generation_ref=prepared.spec.generation_ref)

    def test_mutated_builder_arrays_and_wrong_bundle_store_rejected(self):
        from data.training_binding import freeze_bundle
        prepared = self.prepare()
        clone = freeze_bundle(prepared.spec, {
            "codes": prepared.bundle.index.codes,
            **{name: arr.view().copy() for name, arr in prepared.bundle.index.arrays},
            **dict(prepared.bundle.index.refs),
        }, {**{name: arr.view().copy() for name, arr in prepared.bundle.contributors.arrays},
            **dict(prepared.bundle.contributors.refs)})
        with self.assertRaisesRegex(ValueError, "identity|association"):
            bind_prepared_dataset(replace(prepared, bundle=clone), prepared.spec, prepared.generation_digest)
        changed = list(prepared.store)
        name, arr = changed[0]
        changed[0] = (name, replace(arr, data=b"\0"*len(arr.data)))
        with self.assertRaisesRegex(ValueError, "store"):
            bind_prepared_dataset(replace(prepared, store=tuple(changed)), prepared.spec, prepared.generation_digest)

    def test_builder_array_mutation_cannot_pollute_frozen_store(self):
        from data import training_preflight as preflight
        original = preflight._freeze_generation

        def freeze_then_mutate(plan, generation, source, assembly, captured):
            feature_refs = [group["features"] for group in assembly.groups.values()]
            captured_refs = [(values["source_rows"], values["dates"]) for values in captured.values()]
            self.assertGreater(len(feature_refs), 0)
            self.assertGreater(len(captured_refs), len(feature_refs))
            result = original(plan, generation, source, assembly, captured)
            before = tuple((name, arr.data) for name, arr in result.store)
            metadata = result.bundle.index.arrays + result.bundle.contributors.arrays
            before_metadata = tuple((name, arr.data) for name, arr in metadata)
            for features in feature_refs:
                features.fill(999)
            for rows, dates in captured_refs:
                rows.fill(-1)
                dates[:] = np.datetime64("NaT", "D")
            self.assertTrue(all((features == 999).all() for features in feature_refs))
            self.assertTrue(all((rows == -1).all() and np.isnat(dates).all() for rows, dates in captured_refs))
            self.assertEqual(before, tuple((name, arr.data) for name, arr in result.store))
            self.assertEqual(before_metadata, tuple((name, arr.data) for name, arr in metadata))
            return result

        with patch.object(preflight, "_freeze_generation", side_effect=freeze_then_mutate):
            prepared = self.prepare()
        dataset, _ = bind_prepared_dataset(prepared, prepared.spec, prepared.generation_digest)
        self.assertFalse((dataset[0][0].numpy() == 999).any())
        self.assertEqual(dataset.bound.sample(0).source_rows, tuple(range(71)))

    def test_group_arrays_die_before_flat_feature_serialization(self):
        from data import training_preflight as preflight
        original, freeze = preflight._freeze_generation, preflight._freeze
        refs, observed = [], []

        def observe(plan, generation, source, assembly, captured):
            refs.extend(weakref.ref(arr) for group in assembly.groups.values()
                        for arr in group.values() if isinstance(arr, np.ndarray))
            self.assertGreater(len(refs), 0)
            return original(plan, generation, source, assembly, captured)

        def serialize(arr):
            if arr.ndim == 2:
                self.assertEqual(arr.shape[1], 80)
                self.assertTrue(all(ref() is None for ref in refs), "group arrays still live at serialization")
                observed.append(True)
            return freeze(arr)

        with patch.object(preflight, "_freeze_generation", new=observe), \
                patch.object(preflight, "_freeze", new=serialize):
            self.prepare()
        self.assertEqual(observed, [True])

    def test_flat_features_die_before_bundle_freeze(self):
        from data import training_preflight as preflight
        freeze, bundle = preflight._freeze, preflight.freeze_bundle
        refs, observed = [], []

        def serialize(arr):
            if arr.ndim == 2:
                refs.append(weakref.ref(arr))
            return freeze(arr)

        def bind(*args):
            self.assertEqual(len(refs), 1)
            self.assertIsNone(refs[0](), "flat features still live at bundle freeze")
            observed.append(True)
            return bundle(*args)

        with patch.object(preflight, "_freeze", new=serialize), \
                patch.object(preflight, "freeze_bundle", new=bind):
            self.prepare()
        self.assertEqual(observed, [True])

    def test_all_store_and_bundle_array_bytes_match_builder_inputs(self):
        from data import training_preflight as preflight
        from data.labels import _cross_sectional_excess
        from data.training_binding import FrozenArray
        original, checked = preflight._freeze_generation, []

        def payloads(arrays):
            return {name: (arr.dtype.str, arr.shape, arr.tobytes(order="C")) for name, arr in arrays.items()}

        def verify(plan, generation, source, assembly, captured):
            codes = tuple(captured)
            counts = np.array([len(captured[code]["dates"]) for code in codes], dtype="<i8")
            offsets = np.r_[np.int64(0), counts.cumsum()]
            dates = np.concatenate([captured[code]["dates"] for code in codes])
            absolute = np.concatenate([captured[code]["absolute"] for code in codes]).astype("<f8")
            excess = _cross_sectional_excess(dates, absolute)
            rows = np.concatenate([captured[code]["source_rows"] for code in codes])
            context = np.concatenate([captured[code]["context"] for code in codes])
            valid = np.concatenate([captured[code]["valid"] for code in codes])
            features = np.concatenate([
                assembly.groups[code]["features"] if code in assembly.groups
                else np.zeros((counts[i], 80), dtype="<f4") for i, code in enumerate(codes)])
            feature_rows = np.concatenate([
                np.arange(offsets[i], offsets[i+1], dtype="<i8") if code in assembly.groups
                else np.full(counts[i], -1, dtype="<i8") for i, code in enumerate(codes)])
            ids = {code: i for i, code in enumerate(codes)}
            window_ids = np.array([ids[code] for code, _ in assembly.index], dtype="<i8")
            starts = np.array([start for _, start in assembly.index], dtype="<i8")
            label_dates = set(dates[offsets[window_ids] + starts + 59])
            candidates = [(i, j, bool(captured[code]["valid"][j]), day)
                          for i, code in enumerate(codes) for j, day in enumerate(captured[code]["dates"])
                          if day in label_dates]
            declared = [row for row in candidates if row[2]]
            expected_store = payloads({"features": features, "feature_rows": feature_rows,
                "y_ret": excess.astype("<f4"), "y_cls": np.digitize(excess, plan.cfg.bins).astype("<i8"),
                "bins": np.asarray(plan.cfg.bins, dtype="<f8"), "dates": dates, "source_rows": rows,
                "context": context, "offsets": offsets, "n_per_code": counts})
            expected_index = payloads({"dates": dates, "source_rows": rows, "context": context,
                "offsets": offsets, "n_per_code": counts, "eligible": valid & ~context,
                "window_code_ids": window_ids, "window_starts": starts})
            expected_contributors = payloads({
                "candidate_code_ids": np.array([row[0] for row in candidates], dtype="<i8"),
                "candidate_label_positions": np.array([row[1] for row in candidates], dtype="<i8"),
                "valid": np.array([row[2] for row in candidates], dtype=bool),
                "declared_code_ids": np.array([row[0] for row in declared], dtype="<i8"),
                "declared_label_dates": np.array([row[3] for row in declared], dtype="datetime64[D]")})
            self.assertEqual(set(codes) - set(assembly.groups), {"B"})
            self.assertIn(ids["B"], [row[0] for row in declared])
            result = original(plan, generation, source, assembly, captured)
            self.assertEqual(expected_store, {name: (arr.dtype, arr.shape, arr.data) for name, arr in result.store})
            for expected, metadata in ((expected_index, result.bundle.index),
                                       (expected_contributors, result.bundle.contributors)):
                self.assertEqual(expected, {name: (arr.dtype, arr.shape, arr.data) for name, arr in metadata.arrays})
            self.assertEqual(result.bundle.index.codes, codes)
            expected_frozen = tuple((name, FrozenArray(*values)) for name, values in expected_store.items())
            self.assertEqual(result.store_digest, preflight._store_digest(expected_frozen))
            checked.append(True)
            return result

        with patch.object(preflight, "_freeze_generation", new=verify):
            prepared = self.prepare()
        self.assertEqual(checked, [True])
        self.assertEqual(prepared.production.status, "PASS")

    def test_duplicate_nat_and_invalid_canonical_label_fail_without_completion(self):
        original = self.frame.copy()
        for kind in ("duplicate", "nat", "infinite"):
            with self.subTest(kind=kind):
                self.frame = original.copy()
                if kind == "duplicate":
                    self.frame.loc[65, "kline_time"] = self.frame.loc[64, "kline_time"]
                elif kind == "nat":
                    self.frame.loc[65, "kline_time"] = pd.NaT
                else:
                    self.frame.loc[70, "open"] = np.inf
                self.write_source()
                plan = plan_source_build(self.source, self.cfg, BuildLimits())
                generation = self.root / kind
                with self.assertRaises(ValueError):
                    build_private_training_generation(plan, generation_ref=generation)
                self.assertFalse((generation / "complete.json").exists())
                self.assertIn('"status": "FAIL"', (generation / "report.json").read_text())

    def test_source_change_and_unsupported_roles_rejected(self):
        plan = plan_source_build(self.source, self.cfg, BuildLimits())
        self.frame.loc[0, "open"] = 123.0
        self.write_source()
        with self.assertRaisesRegex(ValueError, "source changed"):
            build_private_training_generation(plan, generation_ref=self.root / "changed")
        for changes in ({"role": "validation"}, {"normalize": "rolling"},
                        {"max_codes": 1}, {"gate_head": True}, {"sample_weight": True},
                        {"num_workers": 1}, {"cache_enabled": True}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                plan_source_build(self.source, replace(self.cfg, **changes), BuildLimits())

    def test_cutoff_and_label_endpoints_are_explicit(self):
        prepared = self.prepare()
        bound, _ = bind_prepared_dataset(prepared, prepared.spec, prepared.generation_digest)
        for i in range(len(bound)):
            sample = bound.bound.sample(i)
            self.assertEqual(sample.base_position, sample.label_position+1)
            self.assertEqual(sample.end_position, sample.label_position+11)
            self.assertLessEqual(sample.end_date, str(self.cfg.end_date))
        self.assertEqual(bound.bound.sample(len(bound)-1).end_date, self.cfg.end_date)

    def test_nan_and_zero_denominator_contributor_validity(self):
        self.frame.loc[70, "open"] = 0.0
        self.frame.loc[72, "open"] = np.nan
        self.frame.loc[101, "open"] = np.nan
        self.write_source()
        prepared = self.prepare()
        bound, _ = bind_prepared_dataset(prepared, prepared.spec, prepared.generation_digest)
        label_positions = {bound.bound.sample(i).label_position for i in range(len(bound))}
        self.assertNotIn(69, label_positions)
        self.assertNotIn(71, label_positions)
        ids = prepared.bundle.contributors.get("candidate_code_ids")
        positions = prepared.bundle.contributors.get("candidate_label_positions")
        valid = prepared.bundle.contributors.get("valid")
        assert ids is not None and positions is not None and valid is not None
        # B's missing entry remains in the candidate domain, with invalid evidence.
        selected = valid[(ids == 1) & (positions == 0)]
        self.assertEqual(len(selected), 1)
        self.assertFalse(bool(selected[0]))

    def test_training_context_uses_physical_gap_mapping(self):
        self.cfg.start_date = str(self.frame.kline_time.iloc[75].date())
        self.frame.loc[12:18, "is_trading"] = False
        self.write_source()
        prepared = self.prepare()
        bound, _ = bind_prepared_dataset(prepared, prepared.spec, prepared.generation_digest)
        sample = bound.bound.sample(0)
        expected = pd.DataFrame(self.frame[(self.frame.code == "A") & self.frame.is_trading])
        pre = pd.DataFrame(expected[expected.kline_time < self.cfg.start_date]).tail(59)
        active = pd.DataFrame(expected[expected.kline_time >= self.cfg.start_date])
        physical = pd.concat([pre, active]).index.to_numpy(dtype=np.int64)
        self.assertEqual(sample.source_rows, tuple(int(x) for x in physical[:71]))
        self.assertEqual(sample.label_date, self.cfg.start_date)
        self.assertEqual(sample.end_date, str(self.frame.kline_time.iloc[86].date()))

    def test_nonpass_never_publishes_or_binds_and_fail_precedes_unknown(self):
        from data import training_preflight as preflight
        source_digest = preflight._source_digest
        assemble = preflight._assemble

        def unverified(plan):
            return replace(source_digest(plan), verification="declared")

        for conflict, expected in ((False, "UNKNOWN"), (True, "FAIL")):
            def capture(plan, _conflict=conflict):
                assembly, captured = assemble(plan)
                if _conflict:
                    captured["A"]["source_rows"][0] = captured["A"]["source_rows"][1]
                return assembly, captured

            with patch.object(preflight, "_source_digest", side_effect=unverified), \
                    patch.object(preflight, "_assemble", side_effect=capture):
                generation = self.root / expected
                prepared = build_private_training_generation(
                    plan_source_build(self.source, self.cfg, BuildLimits()), generation_ref=generation)
            self.assertEqual(prepared.production.status, expected)
            self.assertFalse((generation / "complete.json").exists())
            with self.assertRaisesRegex(ValueError, expected):
                bind_prepared_dataset(prepared, prepared.spec, prepared.generation_digest)

    def test_actual_rss_refusal_after_read_has_no_completion(self):
        from data import training_preflight as preflight
        plan = plan_source_build(self.source, self.cfg, BuildLimits())
        generation = self.root / "rss_failure"
        assemble = preflight._assemble
        with patch("data.training_preflight.peak_rss", return_value=0) as measured:
            def after_wide(current):
                result = assemble(current)
                measured.return_value = plan.limits.max_peak_bytes + 1
                return result
            with self.assertRaisesRegex(ValueError, "actual RSS"):
                with patch.object(preflight, "_assemble", side_effect=after_wide) as wide:
                    build_private_training_generation(plan, generation_ref=generation)
            wide.assert_called_once()
        self.assertFalse((generation / "complete.json").exists())
        self.assertIn('"status": "FAIL"', (generation / "report.json").read_text())

    def test_completion_publish_failure_has_no_complete_marker(self):
        plan = plan_source_build(self.source, self.cfg, BuildLimits())
        generation = self.root / "publish_failure"
        with patch.object(Path, "replace", side_effect=OSError("fixture publish failure")):
            with self.assertRaisesRegex(OSError, "publish failure"):
                build_private_training_generation(plan, generation_ref=generation)
        self.assertFalse((generation / "complete.json").exists())
        self.assertIn('"status": "FAIL"', (generation / "report.json").read_text())

    def test_all_public_consumer_constructors_reject_retargeted_store(self):
        from data.training_preflight import BoundDataset
        prepared = self.prepare()
        dataset, _ = bind_prepared_dataset(prepared, prepared.spec, prepared.generation_digest)
        changed = []
        for name, arr in prepared.store:
            if name == "features":
                values = arr.view().copy()
                values.fill(7)
                arr = replace(arr, data=values.tobytes())
            changed.append((name, arr))
        bad = replace(prepared, store=tuple(changed))
        for construct in (
            lambda: bind_prepared_dataset(bad, bad.spec, bad.generation_digest),
            lambda: BoundDataset(dataset.bound, bad, dataset.batch_size),
            lambda: replace(dataset, prepared=bad),
        ):
            with self.subTest(construct=construct), self.assertRaises(ValueError):
                construct()

    def test_same_content_buffer_is_owned_by_every_public_constructor(self):
        from data.training_preflight import BoundDataset
        prepared = self.prepare()
        dataset, _ = bind_prepared_dataset(prepared, prepared.spec, prepared.generation_digest)
        for payload_type in (bytearray, memoryview):
            for entry in ("features", "y_cls", "y_ret", "feature_rows"):
                with self.subTest(payload_type=payload_type, entry=entry):
                    arr = dict(prepared.store)[entry]
                    alias = bytearray(arr.data)
                    payload = payload_type(alias)
                    changed = tuple((name, replace(value, data=payload) if name == entry else value)
                                    for name, value in prepared.store)
                    aliased = replace(prepared, store=changed)
                    bound, receipt = bind_prepared_dataset(aliased, aliased.spec, aliased.generation_digest)
                    direct = BoundDataset(dataset.bound, aliased, dataset.batch_size)
                    replaced = replace(dataset, prepared=aliased)
                    before = [consumer[0] for consumer in (bound, direct, replaced)]
                    alias[:] = b"\0"*len(alias)
                    for consumer, original in zip((bound, direct, replaced), before, strict=True):
                        self.assertTrue(all(np.array_equal(a, b) for a, b in zip(consumer[0], original, strict=True)))
                        self.assertIs(type(dict(consumer.prepared.store)[entry].data), bytes)
                        self.assertIs(consumer.bound.bundle, prepared.bundle)
                    self.assertEqual(receipt.meaning, "binding_established")

    def test_valid_immutable_alias_and_consumer_replace_remain_usable(self):
        prepared = self.prepare()
        dataset, _ = bind_prepared_dataset(prepared, prepared.spec, prepared.generation_digest)
        alias = replace(prepared, store=tuple((name, replace(arr, data=bytes(bytearray(arr.data))))
                                              for name, arr in prepared.store))
        cloned = replace(dataset, prepared=alias)
        np.testing.assert_array_equal(cloned[0][0], dataset[0][0])
        self.assertIs(cloned.bound.bundle, prepared.bundle)

    def test_store_container_and_array_schema_are_runtime_validated(self):
        from data.training_preflight import BoundDataset
        prepared = self.prepare()
        dataset, _ = bind_prepared_dataset(prepared, prepared.spec, prepared.generation_digest)
        store = prepared.store
        name, arr = store[0]
        malformed = [list(store), (list(store[0]), *store[1:]), (*store, store[0]),
                     (("unknown", arr), *store[1:]),
                     ((name, replace(arr, shape=list(arr.shape))), *store[1:]),
                     ((name, replace(arr, shape=(True, 80))), *store[1:]),
                     ((name, replace(arr, shape=(135,))), *store[1:]),
                     ((name, replace(arr, dtype=np.dtype(arr.dtype))), *store[1:]),
                     ((name, replace(arr, dtype="<f8")), *store[1:]),
                     ((name, replace(arr, data=arr.data[:-1])), *store[1:]),
                     ((name, replace(arr, data=np.frombuffer(arr.data, dtype=np.uint8))), *store[1:])]
        for number, changed in enumerate(malformed):
            bad = replace(prepared, store=changed)
            for construct in (
                lambda _bad=bad: bind_prepared_dataset(_bad, _bad.spec, _bad.generation_digest),
                lambda _bad=bad: BoundDataset(dataset.bound, _bad, dataset.batch_size),
                lambda _bad=bad: replace(dataset, prepared=_bad),
            ):
                with self.subTest(number=number), self.assertRaises((TypeError, ValueError)):
                    construct()

    def test_public_constructor_checks_config_spec_generation_and_bundle(self):
        from data.training_preflight import BoundDataset
        prepared = self.prepare()
        dataset, _ = bind_prepared_dataset(prepared, prepared.spec, prepared.generation_digest)
        for bad in (replace(prepared, config_json='{}'),
                    replace(prepared, generation_digest="0"*64),
                    replace(prepared, spec=replace(prepared.spec, config_digest="1"*64)),
                    replace(prepared, production=replace(prepared.production, status="FAIL"))):
            for construct in (lambda _bad=bad: bind_prepared_dataset(_bad, _bad.spec, _bad.generation_digest),
                              lambda _bad=bad: BoundDataset(dataset.bound, _bad, dataset.batch_size),
                              lambda _bad=bad: replace(dataset, prepared=_bad)):
                with self.subTest(bad=bad.generation_digest), self.assertRaises((TypeError, ValueError)):
                    construct()

    def test_consumption_does_not_repeat_construction_hash_or_binding(self):
        prepared = self.prepare()
        dataset, _ = bind_prepared_dataset(prepared, prepared.spec, prepared.generation_digest)
        with patch("data.training_preflight._store_digest", side_effect=AssertionError("rehash")), \
                patch("data.training_preflight.bind_consumer", side_effect=AssertionError("rebind")):
            self.assertGreater(len(dataset), 0)
            self.assertEqual(tuple(dataset[0][0].shape), (80, 60))
            self.assertEqual(len(dataset.__getitems__([0, 1])), 2)
            self.assertEqual(tuple(next(iter(dataset.dataloader()))[0].shape), (4, 80, 60))


if __name__ == "__main__":
    unittest.main()
