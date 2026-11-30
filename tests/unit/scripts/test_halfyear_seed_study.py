"""CPU-only study preparation tests; no models, market IO or account execution."""
import contextlib
import copy
import hashlib
import io
import json
import os
import tempfile
import unittest
from datetime import date
from pathlib import Path
from unittest.mock import patch

import numpy as np

from scripts.research import halfyear_seed_study as study
from scripts.research.protocol_identity import assert_preds_meta_protocol, build_training_provenance

SNAPSHOT = "a" * 40


def sample(scores=(1.0, 2.0), labels=(float("nan"), 0.2)):
    return {"exp_ret": np.array(scores), "true_ret": np.array(labels),
            "dates": np.array(["2020-10-09", "2020-10-09"], dtype="datetime64[ns]"),
            "codes": np.array(["B", "A"])}


class StudyTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.guard = patch.object(study, "STUDY_ROOT", self.root)
        self.guard.start()
        self.addCleanup(self.guard.stop)

    def plan(self):
        return study.build_plan(snapshot=SNAPSHOT, generation="g1", root=self.root,
                                input_manifest={"parquet": "source.parquet"})

    def test_plan_all_nodes_dependencies_windows_and_no_execution(self):
        with patch("subprocess.Popen", side_effect=AssertionError("must not spawn")):
            plan = self.plan()
            self.assertEqual(plan, self.plan())
            jobs = plan["jobs"]
            self.assertEqual(len(jobs), 100)
            ids = {j["id"] for j in jobs}
            self.assertEqual(len(ids), 100)
            self.assertEqual([sum(j["stage"] == s for j in jobs)
                              for s in ("train", "infer", "eval")], [30, 30, 40])
            for job in jobs:
                self.assertTrue(set(job["depends_on"]).issubset(ids))
                self.assertFalse(job["execution_ready"])
                self.assertTrue(Path(job["output"]).is_relative_to(self.root))
            trains = [j for j in jobs if j["stage"] == "train"]
            self.assertEqual(len({(j["seed"], j["fold"]["name"]) for j in trains}), 30)
            self.assertEqual(trains[0]["fold"]["train_start"], "2019-10-01")
            self.assertEqual(trains[0]["fold"]["train_end"], "2020-03-31")
            self.assertEqual(trains[0]["fold"]["test_end"], "2021-03-31")
            self.assertEqual(plan["blocked"], 10)
            study.write_plan(plan)
            self.assertTrue((self.root / "g1" / "COMPLETE.json").is_file())

    def test_new_path_traversal_and_overwrite_rejected(self):
        for name in ("../old", "a/b", ".", "a\\b"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                study.build_plan(snapshot=SNAPSHOT, generation=name, root=self.root,
                                 input_manifest={"parquet": "x"})
        with self.assertRaises(ValueError):
            study.build_plan(snapshot=SNAPSHOT, generation="g", root=self.root.parent,
                             input_manifest={"parquet": "x"})
        study.write_plan(self.plan())
        with self.assertRaises(FileExistsError):
            self.plan()

    def test_cli_only_prepares_and_has_no_execute_mode(self):
        source = self.root / "input.json"
        source.write_text(json.dumps({"parquet": "fixture", "sha_status": "reused"}), encoding="utf-8")
        with patch("subprocess.Popen", side_effect=AssertionError("spawn")), \
                contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(study.main(["plan", "--snapshot", SNAPSHOT,
                "--input-manifest", str(source), "--root", str(self.root),
                "--generation", "cli"]), 0)
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            study.main(["--execute"])

    def test_fixed_mean_key_sort_and_tie(self):
        arrays, digest = study.mean_predictions({s: sample((3, 3)) for s in study.SEEDS})
        self.assertEqual(arrays["codes"].tolist(), ["A", "B"])
        self.assertEqual(arrays["exp_ret"].dtype, np.dtype("float64"))
        self.assertEqual(len(digest), 64)
        parents = {42: sample((1, 2)), 123: sample((4, 5)), 2024: sample((7, 8))}
        np.testing.assert_array_equal(study.mean_predictions(parents)[0]["exp_ret"], [5, 4])
        self.assertTrue(np.isnan(arrays["true_ret"][1]))

    def test_bad_arrays_fail_closed(self):
        mutations = [lambda a: a.pop("true_ret"),
                     lambda a: a.update(codes=np.array(["A", "A"])),
                     lambda a: a.update(codes=np.array(["B", "C"])),
                     lambda a: a.update(true_ret=np.array([0.0, 0.2])),
                     lambda a: a.update(true_ret=np.array([np.nan, 0.3])),
                     lambda a: a.update(true_ret=np.array([np.inf, 0.2])),
                     lambda a: a.update(exp_ret=np.array([np.inf, 1])),
                     lambda a: a.update(exp_ret=np.array([np.nan, 1]))]
        for mutate in mutations:
            parents = {s: sample() for s in study.SEEDS}
            mutate(parents[123])
            with self.subTest(mutate=mutate), self.assertRaises((ValueError, KeyError)):
                study.mean_predictions(parents)
        with self.assertRaises(ValueError):
            study.mean_predictions({42: sample(), 123: sample()})

    def test_output_array_types_follow_real_loader_and_adapter(self):
        from backtest.cnn_adapter.predictions import CnnPredictionAdapter
        from scripts.run_backtest import load_preds

        arrays, _ = study.mean_predictions({s: sample((3, 3)) for s in study.SEEDS})
        path = self.root / "array-contract.npz"
        np.savez(path, **arrays)
        loaded = load_preds(str(path))
        adapter = CnnPredictionAdapter(loaded, model_name="array-contract-only",
            checkpoint="array-contract-only", bins_version="test", eval_script_version="test")
        predictions = adapter.predictions_for_date(date(2020, 10, 9))
        self.assertEqual([(p.instrument_id, p.value) for p in predictions], [("A", 3), ("B", 3)])

    def fixtures(self):
        fold = study.folds_v2_for_protocol("half_year")[0].as_dict()
        parents = []
        for seed in study.SEEDS:
            directory = self.root / f"s{seed}"
            directory.mkdir()
            paths = {"npz": directory / "preds.npz", "meta": directory / "preds_meta.json",
                     "checkpoint": directory / "best_model.pth", "config": directory / "config.json",
                     "run_identity": directory / "run_identity.json"}
            paths["checkpoint"].write_bytes(b"fixture weights never loaded")
            np.savez(paths["npz"], **sample())
            cfg = {**study.TRAIN_CONFIG, "SEED": seed,
                   "PARQUET_PATH": "fixture.parquet", "SCALER_PATH": None, "ROLLING_SCOPE": "e5",
                   "CS_RANK_FEATURES": None, "MKT_FACTOR_LIST": None, "MAX_CODES": None,
                   "FEATURE_COLS": None, "model": "CNNTransformer", "MODEL": "cnn_transformer",
                   "criterion": "EMDLoss", "EMLossConfig": {"p": 2, "label_smoothing": True, "smooth_eps": 0.1},
                   "DUAL_HEAD": False, "PURE_REG": False, "LAMBDA_REG": 0.2, "HUBER_DELTA": 1.0,
                   "SAMPLE_WEIGHT": False, "SAMPLE_WEIGHT_THRESHOLD": -0.02, "SAMPLE_WEIGHT_FACTOR": 2.0,
                   "GATE_HEAD": False, "GATE_LOSS_LAMBDA": 0.3, "GATE_POS_WEIGHT": 0.5,
                   "RETAIL_POS_WEIGHT": 2.0, "RETAIL_GAMMA_NEG": 4.0, "RETAIL_LAMBDA_REG": 0.2,
                   "RETAIL_DEFAULT_THRESHOLD": 0.5, "RETAIL_TARGET_PRECISION": 0.75, "num_classes": 52,
                   "preprocessing": {"seed": seed, "feature_cols_out": study.FEATURES,
                        "feature_cols": list(study.APPROVED_RAW_FEATURES), "mode": "relative",
                        "featurenum": 80, "seq_len": 60, "num_classes": 52},
                   "BINS": list(study.DEFAULT_BINS), "CENTERS": list(study.DEFAULT_CENTERS),
                    "CNNTransformerConfig": {"featurenum": 80, "seq_len": 60,
                        "num_classes": 52, "dropout_rate": 0.3, "cnn_out_channels": 128,
                        "d_model": 256, "nhead": 8, "num_encoder_layers": 4,
                        "cnn_kernel_sizes": [1, 3, 5, 7, 10], "gate_head": False}}
            rid = {**study.RUN_CONFIG, "fold": fold, "fold_set": "v2", "train_protocol": "half_year",
                   "git_head": SNAPSHOT, "seed": seed, "predicted_horizon": 10,
                   "label_mode": "excess", "featurenum": 80, "seq_len": 60, "normalize": "relative",
                   "parquet": {"path": "fixture.parquet", "size": 1, "mtime_ns": 2}}
            rid["train_script_sha256"] = study.sha256(study.ROOT / "scripts/research/walkforward_train.py")
            for role in ("train", "val", "test"):
                rid[f"{role}_window"] = {edge: fold[f"{role}_{edge}"] for edge in ("start", "end")}
                if role != "test":
                    cfg.update({f"{role}_{e}".upper(): fold[f"{role}_{e}"] for e in ("start", "end")})
            paths["config"].write_text(json.dumps(cfg), encoding="utf-8")
            paths["run_identity"].write_text(json.dumps(rid), encoding="utf-8")
            meta = {"fold": "F1", "train_protocol": "half_year", "completed": True,
                    "inference_script_sha256": study.sha256(study.ROOT / "scripts/research/walkforward_fullcalendar.py"),
                    "horizon": 10, "label_mode": "excess", "require_labels": False,
                    "coverage": "full_calendar", "sampling": "none", "n_samples": 2,
                    "parquet": "fixture.parquet", "parquet_size": 1,
                    "n_labeled": 1, "n_unlabeled": 1, "labels_present": "partial",
                    "first_signal_date": "2020-10-09", "last_signal_date": "2020-10-09",
                    "coverage_verified_against_calendar": True,
                    "per_day_counts": {"2020-10-09": 2},
                    "declared_window": {"start": fold["test_start"], "end": fold["test_end"], "trading_days": 1},
                    "checkpoint": str(paths["checkpoint"]),
                    "checkpoint_sha256": study.sha256(paths["checkpoint"]),
                    "preds_sha256": study.sha256(paths["npz"]),
                    "train_identity_sha256": study.sha256(paths["run_identity"]),
                    "bins": list(study.DEFAULT_BINS),
                    "train_identity": build_training_provenance(train_protocol="half_year",
                        fold=fold, run_identity_path=paths["run_identity"], fold_set="v2")}
            paths["meta"].write_text(json.dumps(meta), encoding="utf-8")
            parents.append({"seed": seed, **{k: str(p) for k, p in paths.items()},
                            "hashes": {k: study.sha256(p) for k, p in paths.items()}})
        return {"snapshot": SNAPSHOT, "fold": "F1", "parents": parents,
                "input_manifest": {"parquet_identity": {"path": "fixture.parquet", "size": 1,
                                                       "mtime_ns": 2}}}

    def test_parent_graph_and_real_consumer_refusal(self):
        manifest = self.fixtures()
        destination = study.ensemble(manifest, root=self.root, generation="ensemble1")
        meta = study.read_json(destination / "preds_meta.json")
        self.assertEqual(meta["kind"], "seed_ensemble")
        self.assertNotIn("checkpoint", meta)
        self.assertEqual([p["seed"] for p in meta["parents"]], list(study.SEEDS))
        self.assertTrue((destination / "COMPLETE.json").is_file())
        with self.assertRaisesRegex(ValueError, "multiple-parent"):
            assert_preds_meta_protocol(destination / "preds_meta.json", "half_year", fold_set="v2")
        with self.assertRaises(FileExistsError):
            study.ensemble(manifest, root=self.root, generation="ensemble1")

    @staticmethod
    def edit_parent(parent, kind, update):
        path = Path(parent[kind])
        value = study.read_json(path)
        update(value)
        path.write_text(json.dumps(value), encoding="utf-8")
        parent["hashes"][kind] = study.sha256(path)

    def shared_npz_case(self, alias):
        manifest = self.fixtures()
        source = Path(manifest["parents"][0]["npz"])
        duplicate = alias(source)
        for parent in manifest["parents"][1:]:
            parent["npz"] = str(duplicate)
            parent["hashes"]["npz"] = study.sha256(duplicate)
            self.edit_parent(parent, "meta", lambda m, digest=parent["hashes"]["npz"]: m.update(preds_sha256=digest))
        with self.assertRaisesRegex(ValueError, "physical NPZ"):
            study.ensemble(manifest, root=self.root, generation="duplicate")
        self.assertFalse((self.root / "duplicate").exists())

    def test_same_physical_npz_path_rejected(self):
        self.shared_npz_case(lambda source: source)

    def test_relative_npz_alias_rejected(self):
        with contextlib.chdir(self.root):
            self.shared_npz_case(lambda source: Path(os.path.relpath(source)))

    def test_hardlink_npz_alias_rejected(self):
        def alias(source):
            link = source.parent / "hardlink.npz"
            os.link(source, link)
            return link
        self.shared_npz_case(alias)

    def test_symlink_npz_alias_rejected(self):
        def alias(source):
            link = source.parent / "symlink.npz"
            try:
                link.symlink_to(source)
            except OSError as exc:
                self.skipTest(f"OS does not permit file symlinks: {exc}")
            return link
        self.shared_npz_case(alias)

    def test_identical_content_independent_npz_files_allowed(self):
        manifest = self.fixtures()
        self.assertEqual(len({p["hashes"]["npz"] for p in manifest["parents"]}), 1)
        self.assertEqual(len({Path(p["npz"]).stat().st_ino for p in manifest["parents"]}), 3)
        result = study.ensemble(manifest, root=self.root, generation="independent")
        self.assertTrue((result / "COMPLETE.json").is_file())

    def test_unknown_physical_identity_fails_closed(self):
        manifest = self.fixtures()
        with patch.object(Path, "samefile", side_effect=OSError("identity unavailable")):
            with self.assertRaisesRegex(ValueError, "physical NPZ"):
                study.ensemble(manifest, root=self.root, generation="unknown")

    def test_inference_source_declarations_bound_to_study(self):
        manifest = self.fixtures()
        originals = {p["meta"]: Path(p["meta"]).read_bytes() for p in manifest["parents"]}
        for both in (False, True):
            for changes in ({"parquet": "other-source.parquet"}, {"parquet_size": 999}):
                bad = copy.deepcopy(manifest)
                for parent in (bad["parents"] if both else bad["parents"][:1]):
                    self.edit_parent(parent, "meta", lambda m, changes=changes: m.update(changes))
                with self.subTest(all_parents=both, changes=changes), self.assertRaisesRegex(ValueError, "parquet"):
                    study.ensemble(bad, root=self.root, generation=f"source-{int(both)}-{next(iter(changes))}")
                for path, content in originals.items():
                    Path(path).write_bytes(content)

    def test_source_access_and_canonical_paths_may_be_equivalent(self):
        manifest = self.fixtures()
        for parent in manifest["parents"]:
            self.edit_parent(parent, "meta", lambda m: m.update(parquet="relative/../fixture.parquet"))
        out = study.ensemble(manifest, root=self.root, generation="source-alias")
        self.assertTrue((out / "COMPLETE.json").is_file())

    def set_parent_source_identity(self, parent, **changes):
        self.edit_parent(parent, "run_identity", lambda r: r["parquet"].update(changes))
        digest = parent["hashes"]["run_identity"]
        def update_meta(meta):
            meta["train_identity_sha256"] = digest
            meta["train_identity"]["source_run_identity_sha256"] = digest
        self.edit_parent(parent, "meta", update_meta)

    def test_study_absolute_parent_relative_source_identity_allowed(self):
        manifest = self.fixtures()
        manifest["input_manifest"]["parquet_identity"]["path"] = str(study.ROOT / "fixture.parquet")
        original = copy.deepcopy(manifest)
        result = study.ensemble(manifest, root=self.root, generation="study-absolute")
        meta = study.read_json(result / "preds_meta.json")
        self.assertEqual(manifest, original)
        self.assertEqual(meta["study_manifest"], original)
        self.assertEqual(meta["parents"][0]["inference_source_binding"]["training_declaration"]["path"],
                         "fixture.parquet")

    def test_study_relative_parent_absolute_source_identity_allowed(self):
        manifest = self.fixtures()
        absolute = str(study.ROOT / "fixture.parquet")
        for parent in manifest["parents"]:
            self.set_parent_source_identity(parent, path=absolute)
        original = copy.deepcopy(manifest)
        result = study.ensemble(manifest, root=self.root, generation="parents-absolute")
        meta = study.read_json(result / "preds_meta.json")
        self.assertEqual(manifest, original)
        self.assertEqual(meta["study_manifest"]["input_manifest"]["parquet_identity"]["path"], "fixture.parquet")
        self.assertTrue(all(p["inference_source_binding"]["training_declaration"]["path"] == absolute
                            for p in meta["parents"]))

    def test_mixed_parent_source_aliases_allowed_without_modifying_input_files(self):
        manifest = self.fixtures()
        aliases = (str(study.ROOT / "fixture.parquet"), "relative/../fixture.parquet", "fixture.parquet")
        for parent, alias in zip(manifest["parents"], aliases):
            self.set_parent_source_identity(parent, path=alias)
        hashes = [{k: study.sha256(Path(p[k])) for k in p["hashes"]} for p in manifest["parents"]]
        result = study.ensemble(manifest, root=self.root, generation="mixed-aliases")
        self.assertTrue((result / "COMPLETE.json").is_file())
        self.assertEqual(hashes, [{k: study.sha256(Path(p[k])) for k in p["hashes"]} for p in manifest["parents"]])

    def test_source_identity_other_fields_and_canonical_path_stay_strict(self):
        manifest = self.fixtures()
        for parent in manifest["parents"]:
            self.set_parent_source_identity(parent, sha256="a" * 64)
        declared = manifest["input_manifest"]["parquet_identity"]
        declared["sha256"] = "a" * 64
        study.ensemble(manifest, root=self.root, generation="same-full-declaration")
        changes = ({"path": str(study.ROOT / "other.parquet")}, {"size": 2},
                   {"mtime_ns": 3}, {"mtime_ns": 2.0}, {"sha256": "b" * 64}, {"row_count": 7})
        for index, update in enumerate(changes):
            bad = copy.deepcopy(manifest)
            bad["input_manifest"]["parquet_identity"].update(update)
            with self.subTest(update=update), self.assertRaisesRegex(ValueError, "study input parquet identity"):
                study.ensemble(bad, root=self.root, generation=f"identity-conflict-{index}")

    def test_source_identity_normalization_unknown_is_explicitly_rejected(self):
        for bad in ({}, {"path": None}, {"path": ""}):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "parquet access path"):
                study._parquet_identity_view(bad)
        with patch.object(study, "_source_path", side_effect=OSError("mapping unknown")):
            with self.assertRaisesRegex(ValueError, "cannot normalize parquet identity path"):
                study._parquet_identity_view({"path": "unresolved.parquet", "size": 1})

    def test_all_parents_coherently_different_source_still_rejected_by_study(self):
        manifest = self.fixtures()
        for parent in manifest["parents"]:
            self.edit_parent(parent, "config", lambda c: c.update(PARQUET_PATH="other.parquet"))
            self.edit_parent(parent, "run_identity", lambda r: r["parquet"].update(path="other.parquet", size=999))
            digest = parent["hashes"]["run_identity"]
            def update_meta(meta, digest=digest):
                meta.update(parquet="other.parquet", parquet_size=999, train_identity_sha256=digest)
                meta["train_identity"]["source_run_identity_sha256"] = digest
            self.edit_parent(parent, "meta", update_meta)
        with self.assertRaisesRegex(ValueError, "study input parquet identity"):
            study.ensemble(manifest, root=self.root, generation="all-other-data")

    def test_each_actual_array_summary_field_is_required_and_exact(self):
        manifest = self.fixtures()
        parent = manifest["parents"][0]
        original = Path(parent["meta"]).read_bytes()
        bad_values = {"n_labeled": 2, "n_unlabeled": 0, "labels_present": "complete",
                      "first_signal_date": "2020-10-01", "last_signal_date": "2021-03-31",
                      "n_samples": 3, "per_day_counts": {"2020-10-09": 3},
                      "declared_window": {"start": "2020-10-01", "end": "2021-03-31", "trading_days": 125}}
        self.assertEqual(np.isfinite(sample()["true_ret"]).sum(), 1)
        for key, value in bad_values.items():
            for missing in (False, True):
                bad = copy.deepcopy(manifest)
                target = bad["parents"][0]
                mutate = ((lambda m, key=key: m.pop(key)) if missing else
                          (lambda m, key=key, value=value: m.update({key: value})))
                self.edit_parent(target, "meta", mutate)
                with self.subTest(key=key, missing=missing), self.assertRaises(ValueError):
                    study.ensemble(bad, root=self.root, generation=f"summary-{key}-{int(missing)}")
                Path(parent["meta"]).write_bytes(original)

    def test_single_and_all_parent_scientific_variants_rejected(self):
        manifest = self.fixtures()
        originals = {p["config"]: Path(p["config"]).read_bytes() for p in manifest["parents"]}
        mutations = [lambda c: c["CNNTransformerConfig"].update(d_model=128),
            lambda c: c["CNNTransformerConfig"].update(num_encoder_layers=2),
            lambda c: c["CNNTransformerConfig"].update(nhead=4),
            lambda c: c["CNNTransformerConfig"].update(cnn_out_channels=64),
            lambda c: c["CNNTransformerConfig"].update(cnn_kernel_sizes=[1, 3]),
            lambda c: c["CNNTransformerConfig"].update(gate_head=True),
            lambda c: c.update(DUAL_HEAD=True), lambda c: c.update(PURE_REG=True),
            lambda c: c.update(GATE_HEAD=True), lambda c: c.update(SAMPLE_WEIGHT=True),
            lambda c: c.update(MODEL="retail_friendly"), lambda c: c.update(model="OtherModel"),
            lambda c: c.update(criterion="OtherLoss"),
            lambda c: c["EMLossConfig"].update(smooth_eps=0.2),
            lambda c: c.update(NEW_TASK_BRANCH=True),
            lambda c: c["CNNTransformerConfig"].update(new_head=True)]
        for all_parents in (False, True):
            for index, mutation in enumerate(mutations):
                bad = copy.deepcopy(manifest)
                for parent in (bad["parents"] if all_parents else bad["parents"][:1]):
                    self.edit_parent(parent, "config", mutation)
                with self.subTest(all_parents=all_parents, mutation=index), self.assertRaisesRegex(ValueError, "science"):
                    study.ensemble(bad, root=self.root, generation=f"science-{int(all_parents)}-{index}")
                for path, content in originals.items():
                    Path(path).write_bytes(content)

    def test_plan_and_ensemble_bind_the_same_complete_science_contract(self):
        plan = self.plan()
        contract = plan["science"]
        payload = contract["payload"]
        self.assertEqual(payload["schema"], "halfyear_seed_science_v1")
        self.assertEqual(payload["config"]["CNNTransformerConfig"], {
            "featurenum": 80, "seq_len": 60, "num_classes": 52, "cnn_out_channels": 128,
            "d_model": 256, "nhead": 8, "cnn_kernel_sizes": [1, 3, 5, 7, 10],
            "num_encoder_layers": 4, "dropout_rate": 0.3, "gate_head": False})
        self.assertEqual(payload["config"]["EMLossConfig"],
                         {"p": 2, "label_smoothing": True, "smooth_eps": 0.1})
        for key in ("DUAL_HEAD", "PURE_REG", "GATE_HEAD", "SAMPLE_WEIGHT"):
            self.assertIs(payload["config"][key], False)
        serialized = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
        self.assertEqual(contract["sha256"], hashlib.sha256(serialized.encode()).hexdigest())
        self.assertTrue(all(job["science"] == contract for job in plan["jobs"]))
        manifest = self.fixtures()
        manifest["science"] = contract
        result = study.ensemble(manifest, root=self.root, generation="bound-science")
        meta = study.read_json(result / "preds_meta.json")
        self.assertEqual(meta["science"], contract)
        self.assertTrue(all(p["science_sha256"] == contract["sha256"] for p in meta["parents"]))

    def test_missing_or_noninteger_inference_bytes_rejected(self):
        manifest = self.fixtures()
        original = Path(manifest["parents"][0]["meta"]).read_bytes()
        for index, value in enumerate((None, "1", True, 1.0)):
            bad = copy.deepcopy(manifest)
            self.edit_parent(bad["parents"][0], "meta", lambda m, value=value: m.update(parquet_size=value))
            with self.subTest(value=value), self.assertRaises(ValueError):
                study.ensemble(bad, root=self.root, generation=f"bytes-{index}")
            Path(manifest["parents"][0]["meta"]).write_bytes(original)

    def test_identity_conflicts_and_hash_tampering_leave_no_output(self):
        manifest = self.fixtures()
        for key, bad in (("train_protocol", "expanding"), ("predicted_horizon", 5),
                         ("git_head", "b" * 40), ("seed", 123)):
            bad_manifest = copy.deepcopy(manifest)
            parent = bad_manifest["parents"][0]
            rid_path = Path(parent["run_identity"])
            original = rid_path.read_bytes()
            rid = study.read_json(rid_path)
            rid[key] = bad
            rid_path.write_text(json.dumps(rid), encoding="utf-8")
            parent["hashes"]["run_identity"] = study.sha256(rid_path)
            meta_path = Path(parent["meta"])
            original_meta = meta_path.read_bytes()
            meta = study.read_json(meta_path)
            meta["train_identity_sha256"] = study.sha256(rid_path)
            meta["train_identity"]["source_run_identity_sha256"] = study.sha256(rid_path)
            meta_path.write_text(json.dumps(meta), encoding="utf-8")
            parent["hashes"]["meta"] = study.sha256(meta_path)
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                study.ensemble(bad_manifest, root=self.root, generation="invalid")
            self.assertFalse((self.root / "invalid").exists())
            rid_path.write_bytes(original)
            meta_path.write_bytes(original_meta)
        Path(manifest["parents"][0]["checkpoint"]).write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "hashes"):
            study.ensemble(manifest, root=self.root, generation="invalid")

    def test_publication_failure_removes_partial_directory(self):
        manifest = self.fixtures()
        with patch.object(study, "_dump", side_effect=OSError("disk failure")):
            with self.assertRaises(OSError):
                study.ensemble(manifest, root=self.root, generation="broken")
        self.assertFalse((self.root / "broken").exists())


if __name__ == "__main__":
    unittest.main()
