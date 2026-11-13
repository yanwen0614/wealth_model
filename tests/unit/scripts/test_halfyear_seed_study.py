"""CPU-only study preparation tests; no models, market IO or account execution."""
import contextlib
import copy
import io
import json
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
                   "preprocessing": {"seed": seed, "feature_cols_out": study.FEATURES,
                        "feature_cols": list(study.APPROVED_RAW_FEATURES), "mode": "relative",
                        "featurenum": 80, "seq_len": 60, "num_classes": 52},
                   "BINS": list(study.DEFAULT_BINS), "CENTERS": list(study.DEFAULT_CENTERS),
                   "CNNTransformerConfig": {"featurenum": 80, "seq_len": 60,
                                            "num_classes": 52, "dropout_rate": 0.3}}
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
                    "coverage_verified_against_calendar": True,
                    "per_day_counts": {"2020-10-09": 2},
                    "declared_window": {"start": fold["test_start"], "end": fold["test_end"]},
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
