"""Synthetic leaf-module checks; no package facade or training integration."""
import hashlib
import importlib.util
import json
import sys
import unittest
from dataclasses import asdict, fields, replace
from pathlib import Path

import numpy as np

_PATH = Path(__file__).resolve().parents[3] / "data" / "training_binding.py"
_LOADER = importlib.util.spec_from_file_location("synthetic_training_binding", _PATH)
assert _LOADER is not None and _LOADER.loader is not None
binding = importlib.util.module_from_spec(_LOADER)
sys.modules[_LOADER.name] = binding
_LOADER.loader.exec_module(binding)


def fixture():
    ref = binding.EvidenceRef("synthetic", "synthetic/source-v1", "a" * 64, "verified")
    spec = binding.BindingSpec(
        schema="sample_binding_v1", run_id="synthetic-run", role="training",
        source=ref, dependencies=(ref,), config_digest="b" * 64,
        generation_ref="synthetic/generation-001", generation_digest="c" * 64,
        seq_len=60, horizon=10, label_mode="excess",
        train_start="2020-02-29", train_end="2020-04-30",
        feature_cols=("open", "close"), filter_ref=ref, sort_policy="code,date",
        cap_policy="all",
    )
    days = np.arange(np.datetime64("2020-01-01"), np.datetime64("2020-03-21"))
    # A and B have different calendars; C contributes without a training window.
    dates = np.concatenate((days, days + np.timedelta64(1, "D"), days))
    n = len(days)
    index = {
        "codes": ("A", "B", "C"), "offsets": np.array([0, n, 2*n, 3*n], dtype="int64"),
        "n_per_code": np.array([n, n, n], dtype="int64"), "dates": dates,
        "source_rows": np.arange(3*n, dtype="int64"),
        "context": dates < np.datetime64(spec.train_start),
        "eligible": np.ones(3*n, dtype="bool"), "eligibility_source": ref,
        "mapping_source": ref, "window_code_ids": np.array([0, 1], dtype="int64"),
        "window_starts": np.array([0, 0], dtype="int64"),
    }
    contrib = {
        "candidate_code_ids": np.array([0, 1, 2, 0, 1, 2], dtype="int64"),
        "candidate_label_positions": np.array([59, 58, 59, 60, 59, 60], dtype="int64"),
        "valid": np.ones(6, dtype="bool"), "universe_source": ref, "validity_source": ref,
        "declared_code_ids": np.array([0, 1, 2, 0, 1, 2], dtype="int64"),
        "declared_label_dates": np.array([days[59]]*3 + [days[60]]*3),
    }
    return spec, index, contrib


class TestTrainingBinding(unittest.TestCase):
    def produce(self, spec=None, index=None, contrib=None):
        original = fixture()
        bundle = binding.freeze_bundle(
            original[0] if spec is None else spec,
            original[1] if index is None else index,
            original[2] if contrib is None else contrib,
        )
        return bundle, binding.prepare_binding(bundle)

    def test_multicode_independent_contributors_and_context_pass(self):
        bundle, product = self.produce()
        self.assertEqual(product.status, "PASS", product.reasons)
        result = binding.bind_consumer(bundle, product, bundle.spec, bundle.spec.generation_digest)
        self.assertEqual(result.status, "PASS", result.reasons)
        self.assertIs(result.bound.bundle, bundle)
        self.assertEqual(result.bound.sample(0).label_date, "2020-02-29")
        self.assertEqual(result.bound.sample(1).label_date, "2020-03-01")
        self.assertEqual(result.receipt.meaning, "binding_established")
        self.assertEqual(product.attestation.sample_count, 2)

    def test_same_object_required_even_when_content_identical(self):
        bundle, product = self.produce()
        other, _ = self.produce()
        result = binding.bind_consumer(other, product, bundle.spec, bundle.spec.generation_digest)
        self.assertEqual(result.status, "FAIL")
        self.assertIsNone(result.bound)
        self.assertIsNone(result.receipt)

    def test_omitting_nonwindow_stock_from_both_sets_is_detected(self):
        spec, index, contrib = fixture()
        keep = np.array([0, 1, 3, 4])
        for key in ("candidate_code_ids", "candidate_label_positions", "valid",
                    "declared_code_ids", "declared_label_dates"):
            contrib[key] = contrib[key][keep]
        _, product = self.produce(spec, index, contrib)
        self.assertEqual(product.status, "FAIL")

    def test_owned_bytes_survive_alias_mutation_and_reference_replacement(self):
        spec, index, contrib = fixture()
        dates_alias = index["dates"].view()
        bundle, product = self.produce(spec, index, contrib)
        result = binding.bind_consumer(bundle, product, spec, spec.generation_digest)
        before = result.bound.sample(0)
        dates_alias[:] = np.datetime64("1990-01-01")
        index["window_starts"][:] = 500
        contrib["valid"][:] = False
        bundle_external, _ = self.produce()
        self.assertIsNot(result.bound.bundle, bundle_external)
        self.assertEqual(result.bound.sample(0), before)
        owned_arrays = result.bound.bundle.index.arrays + result.bound.bundle.contributors.arrays
        for _, owned in owned_arrays:
            view = owned.view()
            self.assertIsInstance(owned.data, bytes)
            with self.assertRaises(ValueError):
                view.setflags(write=True)
            if len(view):
                with self.assertRaises(ValueError):
                    view[0] = view[0]
            # ndarray descriptor metadata remains mutable even with immutable data.
            # Internal consumers must reconstruct from the fixed bytes/schema.
            view.shape = (1, view.size)
            view.dtype = np.dtype("uint8")
            self.assertEqual(owned.view().shape, owned.shape)
            self.assertEqual(owned.view().dtype.str, owned.dtype)
            self.assertFalse(owned.view().flags.writeable)
        self.assertEqual(result.bound.sample(0), before)
        self.assertEqual(binding.prepare_binding(result.bound.bundle), product)
        with self.assertRaises((AttributeError, TypeError)):
            result.receipt.meaning = "optimizer_step"

    def test_generated_and_reused_bundle_paths(self):
        spec, index, contrib = fixture()
        generated = binding.freeze_bundle(spec, index, contrib)
        for bundle in (generated, generated):
            product = binding.prepare_binding(bundle)
            result = binding.bind_consumer(bundle, product, spec, spec.generation_digest)
            self.assertEqual(result.status, "PASS")
            self.assertIs(result.bound.bundle, generated)
            self.assertEqual(result.bound.sample(0).end_position, 70)
            self.assertEqual(result.bound.sample(0).base_position, 60)

    def test_metadata_and_product_values_are_deeply_immutable(self):
        bundle, product = self.produce()
        for obj, key, value in ((bundle.spec, "feature_cols", ("x",)),
                                (product.manifest, "bundle_digest", "x"),
                                (product.attestation, "sample_count", 10),
                                (bundle.index, "codes", ("x",))):
            with self.assertRaises((AttributeError, TypeError)):
                setattr(obj, key, value)
        self.assertIsInstance(product.reasons, tuple)
        self.assertIsInstance(bundle.spec.dependencies, tuple)
        self.assertIsInstance(bundle.index.arrays, tuple)

    def test_strict_dtype_shape_layout_and_unknown_fields(self):
        bad_arrays = [np.array([0, 1], dtype=dtype) for dtype in
                      ("int32", "uint64", "float64", "object", ">i8", "complex128", "U2")]
        bad_arrays += [np.zeros(2, dtype=[("x", "int64")]), np.zeros((2, 1), dtype="int64"),
                       np.arange(4, dtype="int64")[::2], [0, 1]]
        for value in bad_arrays:
            with self.subTest(dtype=getattr(value, "dtype", type(value))):
                _, index, _ = fixture()
                index["window_starts"] = value
                with self.assertRaises((TypeError, ValueError)):
                    self.produce(index=index)
        _, index, _ = fixture()
        index["extra_field"] = "not silently ignored"
        with self.assertRaises(ValueError):
            self.produce(index=index)

    def test_spec_rejects_implicit_generation_and_mutable_schema(self):
        spec, _, _ = fixture()
        changes = [{"generation_ref": value} for value in
                   ("latest", "latest.json", "synthetic/latest/part", "synthetic/*", "synthetic/g?1")]
        changes += [{"feature_cols": ["open"]}, {"dependencies": [spec.source]},
                    {"schema": "unknown"}, {"seq_len": True}, {"seq_len": 59},
                    {"horizon": 11}, {"label_mode": "raw"}, {"config_digest": "bad"},
                    {"feature_cols": ("open", "open")}, {"train_start": "20200401"},
                    {"train_start": "2021-01-01"}]
        for change in changes:
            with self.subTest(change=change), self.assertRaises((TypeError, ValueError)):
                self.produce(spec=replace(spec, **change))

    def test_index_and_window_conflicts(self):
        cases = [("offsets", 1, 0), ("n_per_code", 0, 99), ("source_rows", 1, 0),
                 ("dates", 1, np.datetime64("2020-01-01")),
                 ("dates", 1, np.datetime64("NaT", "D")), ("context", 59, True),
                 ("eligible", 59, False), ("window_code_ids", 0, -1),
                 ("window_code_ids", 0, 3), ("window_starts", 0, -1),
                 ("window_starts", 0, 10), ("window_starts", 0, np.iinfo("int64").max)]
        for key, pos, value in cases:
            with self.subTest(key=key, value=value):
                _, index, _ = fixture()
                index[key][pos] = value
                _, product = self.produce(index=index)
                self.assertEqual(product.status, "FAIL", product.reasons)
        _, index, _ = fixture()
        index["eligible"] = index["eligible"][:-1].copy()
        self.assertEqual(self.produce(index=index)[1].status, "FAIL")

    def test_cutoff_role_and_label_window_conflicts(self):
        spec, _, _ = fixture()
        for changes in ({"train_end": "2020-03-10"}, {"train_start": "2020-03-01"},
                        {"role": "validation"}, {"sort_policy": "date,code"}, {"cap_policy": "top10"}):
            with self.subTest(changes=changes):
                self.assertEqual(self.produce(spec=replace(spec, **changes))[1].status, "FAIL")

    def test_missing_evidence_unknown_and_nonpass_never_binds(self):
        spec, _, _ = fixture()
        variations = [self.produce(spec=replace(spec, source=None)),
                      self.produce(spec=replace(spec, dependencies=())),
                      self.produce(spec=replace(spec, source=replace(spec.source, verification="declared")))]
        for field in ("dates", "eligible", "mapping_source", "eligibility_source"):
            _, index, _ = fixture()
            index.pop(field)
            variations.append(self.produce(index=index))
        for field in ("valid", "universe_source", "validity_source", "candidate_label_positions"):
            _, _, contrib = fixture()
            contrib.pop(field)
            variations.append(self.produce(contrib=contrib))
        for bundle, product in variations:
            self.assertEqual(product.status, "UNKNOWN", product.reasons)
            result = binding.bind_consumer(bundle, product, bundle.spec, bundle.spec.generation_digest)
            self.assertEqual(result.status, "UNKNOWN")
            self.assertIsNone(result.bound)
            self.assertIsNone(result.receipt)

    def test_excess_conflicts_omission_duplicate_wrongday_and_cutoff(self):
        for field, pos, value in (("declared_code_ids", 2, 1),
                                  ("declared_label_dates", 2, np.datetime64("2020-03-02")),
                                  ("candidate_label_positions", 2, 58),
                                  ("candidate_label_positions", 2, 79),
                                  ("candidate_code_ids", 2, -1),
                                  ("valid", 2, False)):
            with self.subTest(field=field, value=value):
                _, _, contrib = fixture()
                contrib[field][pos] = value
                self.assertEqual(self.produce(contrib=contrib)[1].status, "FAIL")
        _, _, contrib = fixture()
        for key in ("declared_code_ids", "declared_label_dates"):
            contrib[key] = contrib[key][:-1].copy()
        self.assertEqual(self.produce(contrib=contrib)[1].status, "FAIL")
        # C has no window, but its individually dated endpoint must meet cutoff.
        _, index, _ = fixture()
        index["dates"][-10:] += np.timedelta64(60, "D")
        self.assertEqual(self.produce(index=index)[1].status, "FAIL")

    def test_invalid_candidates_can_be_excluded_with_consistent_declaration(self):
        _, _, contrib = fixture()
        contrib["valid"][2] = False
        for key in ("declared_code_ids", "declared_label_dates"):
            contrib[key] = np.delete(contrib[key], 2)
        bundle, product = self.produce(contrib=contrib)
        self.assertEqual(product.status, "PASS", product.reasons)
        self.assertEqual(product.attestation.checked_contributors, 5)
        self.assertEqual(binding.prepare_binding(bundle), product)

    def test_empty_samples_and_missing_mapping_are_not_qualified(self):
        _, index, _ = fixture()
        for key in ("window_code_ids", "window_starts"):
            index[key] = np.array([], dtype="int64")
        self.assertEqual(self.produce(index=index)[1].status, "UNKNOWN")
        _, index, _ = fixture()
        index["source_rows"][0] = -1
        self.assertEqual(self.produce(index=index)[1].status, "UNKNOWN")

    def test_fail_precedes_unknown(self):
        _, index, contrib = fixture()
        index["context"][59] = True
        contrib.pop("validity_source")
        _, product = self.produce(index=index, contrib=contrib)
        self.assertEqual(product.status, "FAIL")
        self.assertTrue(product.attestation.missing)
        self.assertTrue(product.attestation.failures)

    def test_independent_known_conflicts_survive_missing_row_evidence(self):
        for key, pos, value in (("window_starts", 0, -1), ("offsets", 0, 1),
                                ("source_rows", 1, 0)):
            _, index, _ = fixture()
            index.pop("eligible")
            index[key][pos] = value
            self.assertEqual(self.produce(index=index)[1].status, "FAIL")
        _, _, contrib = fixture()
        contrib.pop("valid")
        contrib["candidate_label_positions"][0] = -1
        self.assertEqual(self.produce(contrib=contrib)[1].status, "FAIL")

    def test_reference_schema_and_date_mask_dtypes_are_strict(self):
        spec, _, _ = fixture()
        for ref in (replace(spec.source, path="source/latest.json"),
                    replace(spec.source, digest="x"), replace(spec.source, verification="guess"),
                    replace(spec.source, name=[])):
            with self.subTest(ref=ref), self.assertRaises((ValueError, TypeError)):
                self.produce(spec=replace(spec, source=ref))
        for key, dtype in (("dates", "datetime64[ns]"), ("eligible", "int8"), ("context", "float32")):
            _, index, _ = fixture()
            index[key] = index[key].astype(dtype)
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.produce(index=index)

    def test_candidate_duplicates_and_unknown_proofs(self):
        _, _, contrib = fixture()
        contrib["candidate_code_ids"][2] = contrib["candidate_code_ids"][0]
        contrib["candidate_label_positions"][2] = contrib["candidate_label_positions"][0]
        self.assertEqual(self.produce(contrib=contrib)[1].status, "FAIL")
        spec, index, _ = fixture()
        index["eligibility_source"] = replace(spec.source, verification="unknown")
        self.assertEqual(self.produce(index=index)[1].status, "UNKNOWN")
        _, index, _ = fixture()
        index["eligibility_source"] = replace(spec.source, verification="conflict")
        self.assertEqual(self.produce(index=index)[1].status, "FAIL")

    def test_wrong_parent_identity_and_conflicting_source(self):
        spec, index, _ = fixture()
        index["mapping_source"] = replace(spec.source, digest="f"*64)
        self.assertEqual(self.produce(index=index)[1].status, "FAIL")
        _, _, contrib = fixture()
        contrib["validity_source"] = replace(spec.source, path="other/source")
        self.assertEqual(self.produce(contrib=contrib)[1].status, "FAIL")

    def test_generation_spec_and_all_production_fields_checked(self):
        bundle, product = self.produce()
        tampered = [replace(product, manifest=replace(product.manifest, index_order_digest="x")),
                    replace(product, manifest=replace(product.manifest, generation_digest="d"*64)),
                    replace(product, attestation=replace(product.attestation, max_endpoint="2020-02-29")),
                    replace(product, status="UNKNOWN"), replace(product, reasons=("tampered",))]
        for changed in tampered:
            result = binding.bind_consumer(bundle, changed, bundle.spec, bundle.spec.generation_digest)
            self.assertEqual(result.status, "FAIL")
            self.assertIsNone(result.bound)
        self.assertEqual(binding.bind_consumer(bundle, product, bundle.spec, "e"*64).status, "FAIL")
        self.assertEqual(binding.bind_consumer(bundle, product, replace(bundle.spec, run_id="other"),
                                               bundle.spec.generation_digest).status, "FAIL")

    def test_hashes_cover_order_schema_and_content_not_only_count(self):
        bundle, product = self.produce()
        spec, index, _ = fixture()
        for key in ("window_code_ids", "window_starts"):
            index[key] = index[key][::-1].copy()
        reordered, reordered_product = self.produce(index=index)
        self.assertEqual(reordered_product.status, "PASS")
        self.assertNotEqual(bundle.digest, reordered.digest)
        self.assertNotEqual(product.manifest.index_order_digest, reordered_product.manifest.index_order_digest)
        self.assertEqual(product.manifest.index_set_digest, reordered_product.manifest.index_set_digest)
        for replacement in (reordered, self.produce(spec=replace(spec, feature_cols=("close", "open")))[0]):
            self.assertEqual(binding.bind_consumer(replacement, product, replacement.spec,
                                                   replacement.spec.generation_digest).status, "FAIL")
        _, index, _ = fixture()
        index["source_rows"] += 10
        changed, _ = self.produce(index=index)
        self.assertNotEqual(bundle.digest, changed.digest)
        for key in ("window_code_ids", "window_starts"):
            index[key] = index[key][:1].copy()
        truncated, _ = self.produce(index=index)
        self.assertNotEqual(bundle.digest, truncated.digest)

    def test_bundle_digest_tamper_and_sample_index_contract(self):
        bundle, product = self.produce()
        tampered = replace(bundle, digest="0"*64)
        self.assertEqual(binding.prepare_binding(tampered).status, "FAIL")
        bound = binding.bind_consumer(bundle, product, bundle.spec, bundle.spec.generation_digest).bound
        for i in (-1, 2):
            with self.assertRaises(IndexError):
                bound.sample(i)
        for i in (True, np.int64(0), "0"):
            with self.assertRaises(TypeError):
                bound.sample(i)


    def test_public_product_retarget_cannot_replace_producer_association(self):
        bundle, product = self.produce()
        replacement, _ = self.produce()
        for altered in (replace(product, producer_bundle=replacement),
                        replace(product, producer_bundle=replacement,
                                manifest=replace(product.manifest))):
            result = binding.bind_consumer(replacement, altered, replacement.spec,
                                           replacement.spec.generation_digest)
            self.assertEqual(result.status, "FAIL")
            self.assertIsNone(result.bound)
            self.assertIsNone(result.receipt)
        untouched_alias = replace(product, manifest=replace(product.manifest))
        result = binding.bind_consumer(bundle, untouched_alias, bundle.spec, bundle.spec.generation_digest)
        self.assertEqual(result.status, "PASS")
        self.assertIs(result.bound.bundle, bundle)

    def test_missing_mask_does_not_hide_independent_mapping_upper_bounds(self):
        for missing in ("valid", "declared_label_dates", "declared_code_ids"):
            for key, value in (("candidate_code_ids", 99),
                               ("candidate_label_positions", np.iinfo("int64").max)):
                _, _, contrib = fixture()
                contrib.pop(missing)
                contrib[key][0] = value
                with self.subTest(missing=missing, key=key):
                    self.assertEqual(self.produce(contrib=contrib)[1].status, "FAIL")
        _, _, contrib = fixture()
        contrib.pop("declared_label_dates")
        contrib["declared_code_ids"][0] = 99
        self.assertEqual(self.produce(contrib=contrib)[1].status, "FAIL")

    def test_valid_nonwindow_endpoint_checked_without_declaration_or_windows(self):
        index_fields = ("window_starts", "offsets", "n_per_code")
        for missing in ("declared_label_dates", "declared_code_ids", *index_fields):
            _, index, contrib = fixture()
            index["dates"][-10:] += np.timedelta64(60, "D")
            (index if missing in index_fields else contrib).pop(missing)
            with self.subTest(missing=missing):
                product = self.produce(index=index, contrib=contrib)[1]
                self.assertEqual(product.status, "FAIL")
                self.assertTrue(any("cutoff" in reason for reason in product.reasons))
        # An unknown calendar does not erase a known dictionary or declared-date conflict.
        _, index, contrib = fixture()
        index.pop("dates")
        contrib.pop("candidate_label_positions")
        contrib["candidate_code_ids"][0] = 99
        self.assertEqual(self.produce(index=index, contrib=contrib)[1].status, "FAIL")
        _, _, contrib = fixture()
        contrib.pop("declared_code_ids")
        contrib["declared_label_dates"][0] = np.datetime64("NaT", "D")
        self.assertEqual(self.produce(contrib=contrib)[1].status, "FAIL")

    def test_missing_or_false_validity_does_not_invent_active_endpoint(self):
        _, index, contrib = fixture()
        index["dates"][-10:] += np.timedelta64(60, "D")
        contrib.pop("valid")
        product = self.produce(index=index, contrib=contrib)[1]
        self.assertEqual(product.status, "UNKNOWN", product.reasons)
        _, index, contrib = fixture()
        index["dates"][-10:] += np.timedelta64(60, "D")
        contrib["valid"][[2, 5]] = False
        for key in ("declared_code_ids", "declared_label_dates"):
            contrib[key] = np.delete(contrib[key], [2, 5])
        self.assertEqual(self.produce(index=index, contrib=contrib)[1].status, "PASS")
        contrib.pop("declared_label_dates")
        self.assertEqual(self.produce(index=index, contrib=contrib)[1].status, "UNKNOWN")
        for validity in ("missing", "false"):
            for missing in ("declared_label_dates", "declared_code_ids", "window_starts"):
                _, index, contrib = fixture()
                index["dates"][-10:] += np.timedelta64(60, "D")
                if validity == "missing":
                    contrib.pop("valid")
                else:
                    contrib["valid"][[2, 5]] = False
                    for key in ("declared_code_ids", "declared_label_dates"):
                        contrib[key] = np.delete(contrib[key], [2, 5])
                (index if missing == "window_starts" else contrib).pop(missing)
                with self.subTest(validity=validity, missing=missing):
                    product = self.produce(index=index, contrib=contrib)[1]
                    self.assertEqual(product.status, "UNKNOWN", product.reasons)
                    self.assertFalse(any("cutoff" in reason for reason in product.reasons))


    def test_every_provided_candidate_pair_must_align_despite_missing_third(self):
        fields = ("candidate_code_ids", "candidate_label_positions", "valid")
        for missing in fields:
            retained = [key for key in fields if key != missing]
            for false_mask in (False, True):
                _, _, contrib = fixture()
                if false_mask:
                    contrib["valid"][:] = False
                contrib.pop(missing)
                contrib[retained[0]] = contrib[retained[0]][:-1].copy()
                with self.subTest(missing=missing, false_mask=false_mask):
                    bundle, product = self.produce(contrib=contrib)
                    self.assertEqual(product.status, "FAIL", product.reasons)
                    result = binding.bind_consumer(bundle, product, bundle.spec, bundle.spec.generation_digest)
                    self.assertIsNone(result.bound)
                    self.assertIsNone(result.receipt)
            _, _, contrib = fixture()
            contrib.pop(missing)
            self.assertEqual(self.produce(contrib=contrib)[1].status, "UNKNOWN")
            if missing != "valid":
                contrib["valid"][:] = False
                self.assertEqual(self.produce(contrib=contrib)[1].status, "UNKNOWN")

    def test_other_provided_row_and_declaration_lengths_are_independent(self):
        row_fields = ("dates", "source_rows", "context", "eligible")
        for missing in row_fields:
            _, index, _ = fixture()
            index.pop(missing)
            retained = next(key for key in row_fields if key != missing)
            index[retained] = index[retained][:-1].copy()
            with self.subTest(missing=missing):
                self.assertEqual(self.produce(index=index)[1].status, "FAIL")
        for missing in ("candidate_code_ids", "candidate_label_positions", "valid"):
            _, _, contrib = fixture()
            contrib.pop(missing)
            contrib["declared_code_ids"] = contrib["declared_code_ids"][:-1].copy()
            self.assertEqual(self.produce(contrib=contrib)[1].status, "FAIL")

    def test_partition_lengths_cannot_hide_behind_missing_row_or_code_evidence(self):
        for missing_offsets in (False, True):
            _, index, _ = fixture()
            index.pop("dates")
            if missing_offsets:
                index.pop("offsets")
            for key in ("source_rows", "context", "eligible"):
                index[key] = index[key][:-1].copy()
            self.assertEqual(self.produce(index=index)[1].status, "FAIL")
        _, index, _ = fixture()
        for key in ("codes", "dates", "source_rows", "context", "eligible"):
            index.pop(key)
        index["offsets"] = index["offsets"][:-1].copy()
        self.assertEqual(self.produce(index=index)[1].status, "FAIL")


    def test_physical_row_permutation_is_preserved_with_time_sorted_calendar(self):
        spec, index, contrib = fixture()
        physical = np.random.default_rng(19).permutation(index["source_rows"])
        index["source_rows"] = physical.copy()
        bundle, product = self.produce(spec, index, contrib)
        self.assertEqual(product.status, "PASS", product.reasons)
        result = binding.bind_consumer(bundle, product, spec, spec.generation_digest)
        self.assertEqual(result.status, "PASS", result.reasons)
        self.assertEqual(result.bound.sample(0).source_rows, tuple(int(x) for x in physical[:71]))
        offset = int(index["offsets"][1])
        self.assertEqual(result.bound.sample(1).source_rows,
                         tuple(int(x) for x in physical[offset:offset+71]))
        np.testing.assert_array_equal(index["source_rows"], physical)
        np.testing.assert_array_equal(bundle.index.get("source_rows"), physical)

    def test_permuted_physical_rows_retain_identity_and_date_guards(self):
        for case, expected in (("duplicate_source", "FAIL"), ("negative_source", "UNKNOWN"),
                               ("reversed_dates", "FAIL"), ("duplicate_dates", "FAIL")):
            spec, index, contrib = fixture()
            index["source_rows"] = np.random.default_rng(19).permutation(index["source_rows"])
            if case == "duplicate_source":
                index["source_rows"][0] = index["source_rows"][1]
            elif case == "negative_source":
                index["source_rows"][0] = -1
            elif case == "reversed_dates":
                n = int(index["n_per_code"][0])
                index["dates"][:n] = index["dates"][:n][::-1]
            else:
                index["dates"][1] = index["dates"][0]
            with self.subTest(case=case):
                self.assertEqual(self.produce(spec, index, contrib)[1].status, expected)


def split_fixture(role):
    legacy, _, _ = fixture()
    start, end = ("2020-10-01", "2021-03-31") if role == "training" else ("2021-04-01", "2021-09-30")
    values = {item.name: getattr(legacy, item.name) for item in fields(legacy)}
    values.update(schema="sample_binding_v2", role=role, run_id=f"synthetic-F3-{role}",
                  train_start="2020-10-01", train_end="2021-03-31",
                  generation_ref=f"synthetic/F3-{role}-001",
                  generation_digest=("c" if role == "training" else "d")*64)
    bounds = binding.SplitBounds(start, end, end)
    spec = binding.BindingSpecV2(**values, split_bounds=bounds)
    days = np.arange(np.datetime64(start)-np.timedelta64(59, "D"),
                     np.datetime64(end)+np.timedelta64(1, "D"))
    n = len(days)
    dates = np.tile(days, 3)
    index = {"codes": ("A", "B", "C"), "offsets": np.arange(4, dtype="int64")*n,
             "n_per_code": np.full(3, n, dtype="int64"), "dates": dates,
             "source_rows": np.arange(3*n, dtype="int64"),
             "context": dates < np.datetime64(start), "eligible": np.ones(3*n, dtype="bool"),
             "eligibility_source": legacy.source, "mapping_source": legacy.source,
             "window_code_ids": np.array([0, 1], dtype="int64"),
             "window_starts": np.array([0, 0], dtype="int64")}
    contrib = {"candidate_code_ids": np.arange(3, dtype="int64"),
               "candidate_label_positions": np.full(3, 59, dtype="int64"),
               "valid": np.ones(3, dtype="bool"), "universe_source": legacy.source,
               "validity_source": legacy.source, "declared_code_ids": np.arange(3, dtype="int64"),
               "declared_label_dates": np.full(3, np.datetime64(start), dtype="datetime64[D]")}
    return spec, index, contrib


class TestSplitRoleBinding(unittest.TestCase):
    def test_v1_canonical_outputs_remain_exactly_compatible(self):
        vectors = {
            "training": "faf19bc56d5cbf1f3a942f089a05218db6f5ee215d48718e9adafd6466d854bf",
            "validation": "6464269937efa4f1c8dc844820354a72abe3483be32522ca1e8b993193f0d383",
            "cutoff": "fe513b0b8235e676c6d82e5e9787f0a3ff6436b0ab52b93322b7847785947268",
            "missing": "d20addd5bc9e93e8559a68fe3353bc970e4c4ea5e690cfaf5059c0be5c939fd8",
        }
        for case, expected in vectors.items():
            spec, index, contributors = fixture()
            if case == "validation":
                spec = replace(spec, role="validation")
            elif case == "cutoff":
                spec = replace(spec, train_end="2020-03-10")
            elif case == "missing":
                contributors.pop("validity_source")
            bundle = binding.freeze_bundle(spec, index, contributors)
            product = binding.prepare_binding(bundle)
            result = binding.bind_consumer(bundle, product, spec, spec.generation_digest)
            value = {"spec": asdict(spec), "bundle_digest": bundle.digest,
                     "manifest": asdict(product.manifest), "attestation": asdict(product.attestation),
                     "status": product.status, "reasons": product.reasons,
                     "binding_status": result.status, "binding_reasons": result.reasons,
                     "receipt": asdict(result.receipt) if result.receipt else None,
                     "sample": asdict(result.bound.sample(0)) if result.bound else None}
            canonical = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)
            with self.subTest(case=case):
                self.assertEqual(hashlib.sha256(canonical.encode()).hexdigest(), expected)
                self.assertNotIn("split_bounds", asdict(spec))
                self.assertNotIn("role", asdict(product.manifest))

    def produce(self, role, update=None):
        spec, index, contributors = split_fixture(role)
        if update is not None:
            spec, index, contributors = update(spec, index, contributors)
        bundle = binding.freeze_bundle(spec, index, contributors)
        return bundle, binding.prepare_binding(bundle)

    def bind(self, bundle, product, **kwargs):
        return binding.bind_consumer(bundle, product, bundle.spec, bundle.spec.generation_digest,
                                     expected_role=kwargs.get("expected_role", bundle.spec.role))

    def test_f3_training_and_validation_have_explicit_immutable_scope(self):
        for role, start, end in (("training", "2020-10-01", "2021-03-31"),
                                 ("validation", "2021-04-01", "2021-09-30")):
            bundle, product = self.produce(role)
            self.assertEqual(product.status, "PASS", product.reasons)
            result = self.bind(bundle, product)
            self.assertEqual(result.status, "PASS", result.reasons)
            self.assertIs(result.bound.bundle, bundle)
            self.assertEqual(result.bound.sample(0).label_date, start)
            self.assertLessEqual(result.bound.sample(0).end_date, end)
            self.assertTrue(bundle.index.get("context")[:59].all())
            self.assertEqual(product.manifest.schema, "sample_binding_v2")
            self.assertEqual(product.manifest.role, role)
            self.assertEqual(product.manifest.split_bounds, bundle.spec.split_bounds)
            self.assertEqual(result.receipt.role, role)
            self.assertEqual(result.receipt.meaning, "binding_established")
            with self.assertRaises((AttributeError, TypeError)):
                bundle.spec.split_bounds.label_start = "1990-01-01"

    def test_explicit_consumer_role_required_and_role_exchange_rejected(self):
        train, train_product = self.produce("training")
        val, val_product = self.produce("validation")
        for bundle, product in ((train, train_product), (val, val_product)):
            for expected_role in (None, "validation" if bundle is train else "training", "test", "train", "val"):
                result = self.bind(bundle, product, expected_role=expected_role)
                self.assertEqual(result.status, "FAIL")
                self.assertIsNone(result.bound)
                self.assertIsNone(result.receipt)
            result = binding.bind_consumer(bundle, product, bundle.spec, bundle.spec.generation_digest)
            self.assertEqual(result.status, "FAIL")
        for bundle, product in ((train, val_product), (val, train_product)):
            self.assertEqual(self.bind(bundle, product).status, "FAIL")
        result = binding.bind_consumer(train, train_product, val.spec, train.spec.generation_digest,
                                       expected_role="training")
        self.assertEqual(result.status, "FAIL")
        result = binding.bind_consumer(val, val_product, val.spec, "e"*64, expected_role="validation")
        self.assertEqual(result.status, "FAIL")
        altered = replace(train_product, producer_bundle=val)
        self.assertEqual(self.bind(val, altered).status, "FAIL")
        self.assertNotEqual(train.digest, val.digest)
        self.assertNotEqual(train_product.manifest.spec_digest, val_product.manifest.spec_digest)

    def test_role_disguise_and_split_boundary_conflicts_fail(self):
        for role in ("training", "validation"):
            spec, index, contributors = split_fixture(role)
            variants = [replace(spec, role="validation" if role == "training" else "training"),
                        replace(spec, role="test"), replace(spec, role="train"), replace(spec, role="val"),
                        replace(spec, split_bounds=replace(spec.split_bounds, endpoint_cutoff="2022-03-31"))]
            if role == "training":
                variants += [replace(spec, split_bounds=binding.SplitBounds("2020-09-30", "2021-03-31", "2021-03-31")),
                             replace(spec, split_bounds=binding.SplitBounds("2020-10-01", "2021-04-01", "2021-03-31"))]
            else:
                variants += [replace(spec, split_bounds=binding.SplitBounds("2021-03-31", "2021-09-30", "2021-09-30"))]
            for changed in variants:
                bundle = binding.freeze_bundle(changed, index, contributors)
                product = binding.prepare_binding(bundle)
                with self.subTest(role=role, spec=changed):
                    self.assertEqual(product.status, "FAIL", product.reasons)
                    self.assertIsNone(self.bind(bundle, product).bound)

    def test_context_labels_and_nonwindow_contributors_obey_each_cutoff(self):
        for role in ("training", "validation"):
            spec, index, contrib = split_fixture(role)
            index["context"][59] = True
            bundle = binding.freeze_bundle(spec, index, contrib)
            self.assertEqual(binding.prepare_binding(bundle).status, "FAIL")
            spec, index, contrib = split_fixture(role)
            n = int(index["n_per_code"][2])
            first = np.datetime64(spec.split_bounds.endpoint_cutoff)+np.timedelta64(1, "D")
            index["dates"][2*n+70:3*n] = first+np.arange(n-70).astype("timedelta64[D]")
            self.assertNotIn(2, index["window_code_ids"])
            bundle = binding.freeze_bundle(spec, index, contrib)
            product = binding.prepare_binding(bundle)
            with self.subTest(role=role):
                self.assertEqual(product.status, "FAIL", product.reasons)
                self.assertTrue(any("cutoff" in reason for reason in product.reasons))
                self.assertIsNone(self.bind(bundle, product).receipt)
            contrib.pop("declared_label_dates")
            partial = binding.prepare_binding(binding.freeze_bundle(spec, index, contrib))
            self.assertEqual(partial.status, "FAIL")
            self.assertTrue(partial.attestation.missing)
            self.assertTrue(any("cutoff" in reason for reason in partial.reasons))

    def test_active_context_contributors_cannot_supply_split_labels(self):
        for role in ("training", "validation"):
            spec, index, contrib = split_fixture(role)
            contrib["candidate_code_ids"] = np.tile(np.arange(3, dtype="int64"), 2)
            contrib["candidate_label_positions"] = np.array([59]*3+[58]*3, dtype="int64")
            contrib["valid"] = np.ones(6, dtype="bool")
            contrib["declared_code_ids"] = contrib["candidate_code_ids"].copy()
            start = np.datetime64(spec.split_bounds.label_start)
            contrib["declared_label_dates"] = np.array([start]*3+[start-np.timedelta64(1, "D")]*3)
            product = binding.prepare_binding(binding.freeze_bundle(spec, index, contrib))
            self.assertEqual(product.status, "FAIL", product.reasons)
            self.assertTrue(any("label outside" in reason for reason in product.reasons))

    def test_last_eleven_rows_are_not_borrowed_from_next_split(self):
        for role in ("training", "validation"):
            spec, index, contrib = split_fixture(role)
            n = int(index["n_per_code"][0])
            starts = np.arange(n-70, dtype="int64")
            index["window_code_ids"] = np.zeros(len(starts), dtype="int64")
            index["window_starts"] = starts
            contrib["candidate_code_ids"] = np.tile(np.arange(3, dtype="int64"), len(starts))
            contrib["candidate_label_positions"] = np.repeat(starts+59, 3)
            contrib["valid"] = np.ones(3*len(starts), dtype="bool")
            contrib["declared_code_ids"] = contrib["candidate_code_ids"].copy()
            contrib["declared_label_dates"] = np.repeat(index["dates"][starts+59], 3)
            bundle = binding.freeze_bundle(spec, index, contrib)
            product = binding.prepare_binding(bundle)
            self.assertEqual(product.status, "PASS", product.reasons)
            self.assertEqual(product.attestation.max_endpoint, spec.split_bounds.endpoint_cutoff)
            last_label = np.datetime64(spec.split_bounds.label_end)-np.timedelta64(11, "D")
            self.assertEqual(product.attestation.label_max, str(last_label))
            index["window_starts"] = np.append(starts, np.int64(n-70))
            index["window_code_ids"] = np.zeros(len(starts)+1, dtype="int64")
            rejected = binding.prepare_binding(binding.freeze_bundle(spec, index, contrib))
            self.assertEqual(rejected.status, "FAIL")

    def test_missing_evidence_unknown_but_known_conflict_wins(self):
        for role in ("training", "validation"):
            for missing in ("validity_source", "declared_code_ids", "declared_label_dates"):
                spec, index, contrib = split_fixture(role)
                contrib.pop(missing)
                bundle = binding.freeze_bundle(spec, index, contrib)
                product = binding.prepare_binding(bundle)
                self.assertEqual(product.status, "UNKNOWN", product.reasons)
                self.assertIsNone(self.bind(bundle, product).bound)
                index["eligible"][59] = False
                bundle = binding.freeze_bundle(spec, index, contrib)
                product = binding.prepare_binding(bundle)
                self.assertEqual(product.status, "FAIL")
                self.assertTrue(product.attestation.missing)

    def test_future_calendar_rows_cannot_fill_split_tail(self):
        for role in ("training", "validation"):
            spec, index, contrib = split_fixture(role)
            n = int(index["n_per_code"][0])
            first = index["dates"][0]
            days = first+np.arange(n+11).astype("timedelta64[D]")
            m = len(days)
            index.update(offsets=np.arange(4, dtype="int64")*m,
                         n_per_code=np.full(3, m, dtype="int64"), dates=np.tile(days, 3),
                         source_rows=np.arange(3*m, dtype="int64"),
                         context=np.tile(days < np.datetime64(spec.split_bounds.label_start), 3),
                         eligible=np.ones(3*m, dtype="bool"),
                         window_code_ids=np.array([0], dtype="int64"),
                         window_starts=np.array([n-60], dtype="int64"))
            contrib["candidate_label_positions"][:] = n-1
            contrib["declared_label_dates"][:] = np.datetime64(spec.split_bounds.label_end)
            product = binding.prepare_binding(binding.freeze_bundle(spec, index, contrib))
            with self.subTest(role=role):
                self.assertEqual(product.status, "FAIL")
                self.assertTrue(any("cutoff" in reason for reason in product.reasons))
                self.assertFalse(any("out of bounds" in reason for reason in product.reasons))

    def test_v2_digest_and_products_cover_role_and_split_bounds(self):
        bundle, product = self.produce("training")
        other_spec = replace(bundle.spec, split_bounds=replace(bundle.spec.split_bounds, endpoint_cutoff="2021-03-30"))
        _, index, contrib = split_fixture("training")
        other = binding.freeze_bundle(other_spec, index, contrib)
        other_product = binding.prepare_binding(other)
        self.assertEqual(other_product.status, "PASS")
        self.assertNotEqual(bundle.digest, other.digest)
        self.assertNotEqual(product.manifest.spec_digest, other_product.manifest.spec_digest)
        self.assertEqual(self.bind(other, product).status, "FAIL")
        altered = replace(product, manifest=replace(product.manifest, role="validation"))
        self.assertEqual(self.bind(bundle, altered).status, "FAIL")
        changed = binding.freeze_bundle(replace(bundle.spec, role="validation"), index, contrib)
        self.assertNotEqual(changed.digest, bundle.digest)
        self.assertNotEqual(binding.prepare_binding(changed).manifest.spec_digest, product.manifest.spec_digest)
        result = self.bind(bundle, product)
        self.assertEqual(result.receipt.schema, "sample_binding_v2")
        self.assertEqual(result.receipt.split_bounds, bundle.spec.split_bounds)
        with self.assertRaises((AttributeError, TypeError)):
            result.receipt.split_bounds.endpoint_cutoff = "2099-01-01"

    def test_schema_types_and_bounds_are_explicit(self):
        legacy, index, contributors = fixture()
        with self.assertRaises(ValueError):
            binding.freeze_bundle(replace(legacy, schema="sample_binding_v2"), index, contributors)
        spec, index, contributors = split_fixture("validation")
        for changed in (replace(spec, schema="sample_binding_v1"),
                        replace(spec, split_bounds={"label_start": "2021-04-01"}),
                        replace(spec, split_bounds=binding.SplitBounds("20210401", "2021-09-30", "2021-09-30"))):
            with self.assertRaises((ValueError, TypeError)):
                binding.freeze_bundle(changed, index, contributors)
        for bounds in (binding.SplitBounds("2021-10-01", "2021-09-30", "2021-09-30"),
                       binding.SplitBounds("2021-04-01", "2021-09-30", "2021-03-31")):
            bundle = binding.freeze_bundle(replace(spec, split_bounds=bounds), index, contributors)
            self.assertEqual(binding.prepare_binding(bundle).status, "FAIL")
        old_bundle = binding.freeze_bundle(legacy, *fixture()[1:])
        old_product = binding.prepare_binding(old_bundle)
        self.assertEqual(binding.bind_consumer(old_bundle, old_product, legacy, legacy.generation_digest,
                                               expected_role="validation").status, "FAIL")


if __name__ == "__main__":
    unittest.main()
