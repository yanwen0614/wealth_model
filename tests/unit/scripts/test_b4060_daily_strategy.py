"""B4060 daily strategy entry tests: path resolution, schema/snapshot contracts, ledger."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

import scripts.b4060_daily_strategy as daily


def _synthetic_panel_meta(manifest: dict) -> dict:
    cols = ["cs_log_amt_20d", "log_raw_price", *[f"f{i:03d}" for i in range(168)]]
    assert len(cols) == 170 and len(set(cols)) == 170
    return {
        "f71_cols": cols[:71],
        "extra_cols": cols[71:135],
        "pit_cols": cols[135:],
        "feature_cols_count": 170,
    }


def _write_panel_meta(export_root: Path, meta: dict) -> Path:
    panel_dir = export_root / "panel"
    panel_dir.mkdir(parents=True, exist_ok=True)
    (panel_dir / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    return panel_dir


def _write_snapshot(
    export_root: Path,
    date_str: str,
    x_day: np.ndarray,
    codes: np.ndarray,
    feature_cols: list[str],
    r1_cols: list[str],
) -> Path:
    snap_dir = export_root / "daily" / date_str
    snap_dir.mkdir(parents=True, exist_ok=True)
    np.save(snap_dir / "X_day.npy", x_day)
    np.save(snap_dir / "codes.npy", codes)
    day_meta = {
        "date": date_str,
        "feature_cols": feature_cols,
        "tier2e": {col: float(i) * 0.01 for i, col in enumerate(r1_cols)},
    }
    (snap_dir / "day_meta.json").write_text(json.dumps(day_meta), encoding="utf-8")
    return snap_dir


def _write_panel_slice(
    export_root: Path,
    date_str: str,
    x_day: np.ndarray,
    codes: np.ndarray,
    r1_cols: list[str],
) -> Path:
    panel_dir = export_root / "panel"
    panel_dir.mkdir(parents=True, exist_ok=True)
    n = len(codes)
    np.save(panel_dir / "dates.npy", np.array([date_str] * n, dtype="datetime64[D]"))
    np.save(panel_dir / "codes.npy", codes)
    np.save(panel_dir / "X_f71.npy", x_day[:, :71].astype(np.float32))
    np.save(panel_dir / "X_extra.npy", x_day[:, 71:135].astype(np.float32))
    np.save(panel_dir / "X_pitfin.npy", x_day[:, 135:].astype(np.float32))
    data: dict[str, list] = {"date": [date_str]}
    for col in r1_cols:
        data[col] = [float(r1_cols.index(col)) * 0.01]
    pq.write_table(pa.table(data), export_root / "p_style_idx.parquet")
    return panel_dir


class TestPathResolution(unittest.TestCase):
    def test_resolve_env_precedence_and_validation(self):
        self.assertEqual(daily.resolve_env(None, {}), "prd")
        self.assertEqual(daily.resolve_env("DEV", {}), "dev")
        self.assertEqual(daily.resolve_env(None, {"QUANT_DB_ENV": " Prd "}), "prd")
        self.assertEqual(daily.resolve_env("dev", {"QUANT_DB_ENV": "prd"}), "dev")
        with self.assertRaises(daily.ShadowError):
            daily.resolve_env("prod", {})

    def test_default_export_root_follows_quant_data_root(self):
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.dict(
                "os.environ",
                {"QUANT_Z_ROOT": "", "QUANT_DATA_ROOT": tmp},
                clear=False,
            ):
                self.assertEqual(
                    daily.default_export_root("prd"),
                    Path(tmp) / "prd" / "train_data_b4060",
                )
            explicit = daily.default_export_root("dev", env_root=tmp)
            self.assertEqual(explicit, Path(tmp) / "dev" / "train_data_b4060")


class TestBundleAndSchema(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest, cls.report = daily.verify_bundle(Path(daily.DEFAULT_BUNDLE_DIR))

    def test_repo_bundle_verifies(self):
        self.assertTrue(self.report["passed"])
        self.assertEqual(self.report["sha256_files_verified"], 29)
        self.assertEqual(self.report["model_files"], 28)

    def test_snapshot_and_panel_inputs_load_identically(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "train_data_b4060"
            meta = _synthetic_panel_meta(self.manifest)
            panel_dir = _write_panel_meta(root, meta)
            r1_cols = list(self.manifest["cash_rank_r1_def_es"]["feature_cols"])
            feature_cols = [*meta["f71_cols"], *meta["extra_cols"], *meta["pit_cols"]]
            rng = np.random.default_rng(3)
            x_day = rng.random((20, 170)).astype(np.float32)
            x_day[:, feature_cols.index("cs_log_amt_20d")] = 0.5
            x_day[:, feature_cols.index("log_raw_price")] = 1.0
            codes = np.array([f"{i:06d}.SZ" for i in range(20)], dtype="<U9")
            _write_snapshot(root, "2026-12-31", x_day, codes, feature_cols, r1_cols)
            _write_panel_slice(root, "2026-12-31", x_day, codes, r1_cols)

            schema = daily.load_reference_schema(panel_dir, self.manifest)
            assert schema is not None
            snap_day = daily.load_day_inputs(
                "2026-12-31",
                panel_dir,
                root / "p_style_idx.parquet",
                root / "daily",
                schema,
                self.manifest,
            )
            panel_day = daily.load_day_inputs(
                "2026-12-31",
                panel_dir,
                root / "p_style_idx.parquet",
                None,
                schema,
                self.manifest,
            )
            self.assertEqual(snap_day["source"], "daily_snapshot")
            self.assertEqual(panel_day["source"], "panel_cache+tier2e_panel")
            self.assertTrue(np.array_equal(snap_day["x_day"], panel_day["x_day"]))
            self.assertTrue(np.array_equal(snap_day["x_day"], x_day))
            self.assertEqual(snap_day["codes"].tolist(), panel_day["codes"].tolist())
            self.assertTrue(np.allclose(snap_day["tier2e_values"], panel_day["tier2e_values"]))

            # Malformed snapshot must fail closed instead of silently falling back.
            day_meta_path = root / "daily" / "2026-12-31" / "day_meta.json"
            bad = json.loads(day_meta_path.read_text(encoding="utf-8"))
            bad["feature_cols"] = feature_cols[:-1]
            day_meta_path.write_text(json.dumps(bad), encoding="utf-8")
            with self.assertRaises(daily.ShadowError):
                daily.load_day_inputs(
                    "2026-12-31",
                    panel_dir,
                    root / "p_style_idx.parquet",
                    root / "daily",
                    schema,
                    self.manifest,
                )

    def test_real_bundle_strategy_on_synthetic_snapshot(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "train_data_b4060"
            meta = _synthetic_panel_meta(self.manifest)
            panel_dir = _write_panel_meta(root, meta)
            r1_cols = list(self.manifest["cash_rank_r1_def_es"]["feature_cols"])
            feature_cols = [*meta["f71_cols"], *meta["extra_cols"], *meta["pit_cols"]]
            rng = np.random.default_rng(11)
            x_day = rng.random((20, 170)).astype(np.float32)
            x_day[:, feature_cols.index("cs_log_amt_20d")] = 0.5
            x_day[:, feature_cols.index("log_raw_price")] = 1.0
            codes = np.array([f"{i:06d}.SZ" for i in range(20)], dtype="<U9")
            _write_snapshot(root, "2026-12-31", x_day, codes, feature_cols, r1_cols)
            schema = daily.load_reference_schema(panel_dir, self.manifest)
            assert schema is not None
            day = daily.load_day_inputs(
                "2026-12-31",
                panel_dir,
                root / "p_style_idx.parquet",
                root / "daily",
                schema,
                self.manifest,
            )
            record = daily.run_shadow_inference(
                "2026-12-31",
                Path(daily.DEFAULT_BUNDLE_DIR),
                self.manifest,
                self.report,
                schema,
                day,
                Path(tmp) / "missing_gru_preds.json",
            )
            self.assertEqual(record["bundle"]["model_files_loaded"], 28)
            self.assertEqual(len(record["candidates_top10"]), 10)
            self.assertEqual(len(record["top10_codes"]), 10)
            self.assertIn("r1_pred_cash_rank", record["radar"])
            self.assertIn("default_recommended_exposure", record["target_exposure"])
            self.assertFalse(record["self_check"]["applicable"])
            self.assertEqual(record["shadow_gru_l60_2l_h64"]["status"], "unavailable")


class TestLedgerUpsert(unittest.TestCase):
    def test_idempotent_and_conflict(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            record = {"date": "2026-12-31", "value": 1}
            statuses, records = daily.upsert_records(out, [record])
            self.assertEqual(statuses, [{"date": "2026-12-31", "status": "appended"}])
            self.assertEqual(len(records), 1)
            statuses2, records2 = daily.upsert_records(out, [record])
            self.assertEqual(statuses2, [{"date": "2026-12-31", "status": "unchanged_idempotent"}])
            self.assertEqual(records2, records)
            with self.assertRaises(daily.ShadowError):
                daily.upsert_records(out, [{"date": "2026-12-31", "value": 2}])


if __name__ == "__main__":
    unittest.main()
