"""Unit tests for the read-only daily shadow inference ledger (P1)."""
from __future__ import annotations

import json
import math
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np

from scripts.research.shadow_infer_b4060_v2 import (
    GRU_SHADOW_KEY,
    ShadowError,
    _load_gru_shadow,
    load_day_inputs,
    load_reference_schema,
    run_shadow_inference,
    upsert_records,
    verify_bundle,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
BUNDLE_DIR = REPO_ROOT / "artifacts" / "baseline" / "b4060_robust_v2"
PANEL_DIR = REPO_ROOT / "tmp" / "new_data_20261226" / "panel_cache"
TIER2E_PANEL = REPO_ROOT / "logs" / "research_cache_20261226" / "tier2e_panel.parquet"
GRU_PREDS = REPO_ROOT / "logs" / "research_cache_20261227" / "cash_deep_gpu" / "preds.json"


class TestBundleVerification(unittest.TestCase):
    def test_verify_bundle_ok(self) -> None:
        if not (BUNDLE_DIR / "manifest.json").is_file():
            self.skipTest("baseline bundle not present")
        manifest, report = verify_bundle(BUNDLE_DIR)
        self.assertEqual(manifest["bundle_name"], "B4060_robust_v2")
        self.assertTrue(report["passed"])
        self.assertTrue(report["manifest_fields_ok"])
        self.assertEqual(report["sha256_files_verified"], 29)
        self.assertEqual(report["model_files"], 28)
        self.assertEqual(report["expected_sha256_entries"], 29)
        self.assertEqual(report["expected_model_files"], 28)
        self.assertEqual(report["unexpected_files"], [])
        self.assertEqual(report["missing_files"], [])

    def test_tampered_weight_fails_closed(self) -> None:
        if not (BUNDLE_DIR / "manifest.json").is_file():
            self.skipTest("baseline bundle not present")
        with tempfile.TemporaryDirectory() as td:
            copied = Path(td) / "bundle"
            shutil.copytree(BUNDLE_DIR, copied)
            with (copied / "exp_fix100" / "s42.ubj").open("ab") as f:
                f.write(b"\x00")
            with self.assertRaises(ShadowError):
                verify_bundle(copied)

    def test_tampered_manifest_field_fails_closed(self) -> None:
        if not (BUNDLE_DIR / "manifest.json").is_file():
            self.skipTest("baseline bundle not present")
        with tempfile.TemporaryDirectory() as td:
            copied = Path(td) / "bundle"
            shutil.copytree(BUNDLE_DIR, copied)
            mp = copied / "manifest.json"
            manifest = json.loads(mp.read_text(encoding="utf-8"))
            manifest["total_model_files"] = 27
            mp.write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaises(ShadowError):
                verify_bundle(copied)


class TestShadowInference20261218(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if not ((BUNDLE_DIR / "manifest.json").is_file() and PANEL_DIR.is_dir() and TIER2E_PANEL.is_file()):
            raise unittest.SkipTest("local baseline bundle / panel cache / tier2e cache unavailable")
        cls.manifest, cls.bundle_report = verify_bundle(BUNDLE_DIR)
        cls.schema = load_reference_schema(PANEL_DIR, cls.manifest)

    def _record(self) -> dict:
        day = load_day_inputs("2026-12-18", PANEL_DIR, TIER2E_PANEL, None, self.schema, self.manifest)
        return run_shadow_inference(
            "2026-12-18",
            BUNDLE_DIR,
            self.manifest,
            self.bundle_report,
            self.schema,
            day,
            GRU_PREDS,
        )

    def test_self_check_and_shadow_20261218(self) -> None:
        record = self._record()
        smoke = self.manifest["smoke_check"]
        self.assertEqual(record["top10_codes"], smoke["top10_eligible_codes"])
        self.assertEqual(record["data_identity"]["n_stocks"], 5177)
        self.assertEqual(record["data_identity"]["n_eligible"], 4557)
        self.assertEqual(record["radar"]["r1_pred_cash_rank"], 0.48648)
        self.assertEqual(record["radar"]["r2_c_z_top100"], -4.31254)
        self.assertEqual(record["target_exposure"]["q20_to_0pct"], 0.9684)
        self.assertEqual(record["target_exposure"]["q60_to_0pct"], 1.0)
        self.assertEqual(record["target_exposure"]["soft_floor_50"], 0.9842)
        self.assertTrue(record["self_check"]["applicable"])
        self.assertTrue(record["self_check"]["passed"])
        self.assertFalse(record["data_identity"]["post_manifest_cutoff_date"])
        self.assertTrue(record["data_identity"]["exploratory_in_sample"])
        self.assertEqual(record["data_identity"]["source"], "panel_cache+tier2e_panel")
        shadow = record["shadow_gru_l60_2l_h64"]
        if GRU_PREDS.is_file():
            self.assertEqual(shadow["status"], "available_cached_fold_prediction")
            self.assertEqual(shadow["model_key"], GRU_SHADOW_KEY)
            self.assertEqual(shadow["primary_fold"], "OOD_1M")
            self.assertEqual(shadow["pred"], 0.407243)
        else:
            self.assertIn(shadow["status"], ("unavailable", "unavailable_for_new_date"))
        json.dumps(record, allow_nan=False)

    def test_idempotent_ledger_and_conflict(self) -> None:
        record = self._record()
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "ledger"
            statuses, _ = upsert_records(out, [record])
            self.assertEqual(statuses, [{"date": "2026-12-18", "status": "appended"}])
            first_bytes = (out / "ledger.jsonl").read_bytes()
            statuses2, _ = upsert_records(out, [record])
            self.assertEqual(statuses2, [{"date": "2026-12-18", "status": "unchanged_idempotent"}])
            self.assertEqual((out / "ledger.jsonl").read_bytes(), first_bytes)
            lines = [line for line in (out / "ledger.jsonl").read_text(encoding="utf-8").splitlines() if line]
            self.assertEqual(len(lines), 1)
            ledger = json.loads((out / "ledger.json").read_text(encoding="utf-8"))
            self.assertEqual(ledger["n_records"], 1)
            self.assertEqual(ledger["dates"], ["2026-12-18"])
            bad = json.loads(json.dumps(record))
            bad["target_exposure"]["q20_to_0pct"] = 0.0
            with self.assertRaises(ShadowError):
                upsert_records(out, [bad])

    def test_missing_date_fails_closed(self) -> None:
        with self.assertRaises(ShadowError):
            load_day_inputs("2026-12-19", PANEL_DIR, TIER2E_PANEL, None, self.schema, self.manifest)


class TestDailySnapshotContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if not ((BUNDLE_DIR / "manifest.json").is_file() and (PANEL_DIR / "meta.json").is_file()):
            raise unittest.SkipTest("baseline bundle / reference panel meta unavailable")
        cls.manifest, cls.bundle_report = verify_bundle(BUNDLE_DIR)
        cls.schema = load_reference_schema(PANEL_DIR, cls.manifest)

    def _write_snapshot(self, root: Path, date_str: str) -> Path:
        snap = root / date_str
        snap.mkdir(parents=True, exist_ok=True)
        rng = np.random.default_rng(20261227)
        x_day = rng.normal(0.0, 0.1, size=(12, self.schema["feature_cols_count"])).astype(np.float32)
        x_day[:, self.schema["amt_idx"]] = 0.5
        x_day[:, self.schema["price_idx"]] = math.log(3.0)
        codes = np.array([f"{i:06d}.SZ" for i in range(12)], dtype="<U9")
        tier = {c: float(v) for c, v in zip(self.schema["r1_feature_cols"], rng.normal(0.0, 0.1, size=46), strict=True)}
        np.save(snap / "X_day.npy", x_day)
        np.save(snap / "codes.npy", codes)
        meta = {
            "date": date_str,
            "feature_cols": self.schema["feature_cols"],
            "tier2e": tier,
            "sources": ["synthetic_unit_fixture_only"],
        }
        (snap / "day_meta.json").write_text(json.dumps(meta), encoding="utf-8")
        return snap

    def test_snapshot_future_date_contract_and_shadow_unavailable(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "snapshots"
            self._write_snapshot(root, "2026-12-21")
            day = load_day_inputs("2026-12-21", PANEL_DIR, TIER2E_PANEL, root, self.schema, self.manifest)
            self.assertEqual(day["source"], "daily_snapshot")
            self.assertTrue(day["identity"]["post_manifest_cutoff_date"])
            self.assertFalse(day["identity"]["exploratory_in_sample"])
            record = run_shadow_inference(
                "2026-12-21",
                BUNDLE_DIR,
                self.manifest,
                self.bundle_report,
                self.schema,
                day,
                GRU_PREDS,
            )
            self.assertEqual(len(record["candidates_top10"]), 10)
            self.assertFalse(record["self_check"]["applicable"])
            shadow = record["shadow_gru_l60_2l_h64"]
            if GRU_PREDS.is_file():
                self.assertEqual(shadow["status"], "unavailable_for_new_date")
                self.assertEqual(shadow["latest_cached_prediction_date"], "2026-12-18")
            else:
                self.assertEqual(shadow["status"], "unavailable")
            json.dumps(record, allow_nan=False)

    def test_snapshot_missing_tier2e_field_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "snapshots"
            snap = self._write_snapshot(root, "2026-12-21")
            meta_path = snap / "day_meta.json"
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            meta["tier2e"].pop(self.schema["r1_feature_cols"][0])
            meta_path.write_text(json.dumps(meta), encoding="utf-8")
            with self.assertRaises(ShadowError):
                load_day_inputs("2026-12-21", PANEL_DIR, TIER2E_PANEL, root, self.schema, self.manifest)

    def test_snapshot_wrong_feature_cols_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "snapshots"
            snap = self._write_snapshot(root, "2026-12-21")
            meta_path = snap / "day_meta.json"
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            meta["feature_cols"] = meta["feature_cols"][:-1]
            meta_path.write_text(json.dumps(meta), encoding="utf-8")
            with self.assertRaises(ShadowError):
                load_day_inputs("2026-12-21", PANEL_DIR, TIER2E_PANEL, root, self.schema, self.manifest)

    def test_gru_shadow_new_date_unavailable(self) -> None:
        shadow = _load_gru_shadow("2026-12-21", GRU_PREDS)
        if GRU_PREDS.is_file():
            self.assertEqual(shadow["status"], "unavailable_for_new_date")
            self.assertFalse(shadow["modifies_baseline"])
            self.assertIn("required_daily_input", shadow)
        else:
            self.assertEqual(shadow["status"], "unavailable")


if __name__ == "__main__":
    unittest.main()
