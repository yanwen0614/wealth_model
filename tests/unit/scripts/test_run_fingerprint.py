"""源码 + 依赖指纹快照单测：不训练、不读大文件，全部用 tmp 目录。"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from scripts.research import run_fingerprint as rf

_HEX = set("0123456789abcdef")


class TestCollectSourceFingerprints(unittest.TestCase):
    def test_present_files_hash_and_missing_marker(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            present = rf.SOURCE_FILES[0]
            target = root / present
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text("alpha\n", encoding="utf-8")

            fingerprints = rf.collect_source_fingerprints(root)

            self.assertEqual(set(fingerprints), set(rf.SOURCE_FILES))
            digest = fingerprints[present]
            self.assertEqual(len(digest), 64)
            self.assertTrue(set(digest) <= _HEX)
            # 未创建的文件必须显式记为 missing，而不是抛错或省略。
            self.assertEqual(fingerprints[rf.SOURCE_FILES[1]], "missing")

    def test_same_content_same_hash(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            first, second = rf.SOURCE_FILES[0], rf.SOURCE_FILES[1]
            for relative in (first, second):
                path = root / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("same payload\n", encoding="utf-8")
            fingerprints = rf.collect_source_fingerprints(root)
            self.assertEqual(fingerprints[first], fingerprints[second])


class TestSourceFileCoverage(unittest.TestCase):
    """清单必须覆盖训练依赖闭包与评估编排链，且两组互斥。"""

    REQUIRED_TRAIN = (
        "scripts/research/walkforward_train.py",
        "train.py",
        "data/cs_mkt.py",
        "training/batch.py",
        "training/checkpoint.py",
    )
    REQUIRED_EVAL = (
        "scripts/research/walkforward_continuous.py",
        "scripts/research/run_fingerprint.py",
        "backtest/cnn_adapter/st_filter.py",
    )
    # 原始 22 项必须全部保留（顺序可追加，不得删改）。
    ORIGINAL_22 = (
        "scripts/research/walkforward_train.py",
        "scripts/research/walkforward_eval.py",
        "scripts/research/walkforward_folds.py",
        "scripts/research/walkforward_folds_v2.py",
        "scripts/research/walkforward_fullcalendar.py",
        "scripts/research/walkforward_sample_counts.py",
        "scripts/research/v2_pipeline.py",
        "data/reader.py",
        "data/dataset.py",
        "data/cached_dataset.py",
        "data/feature_cache.py",
        "data/transform_kernel.py",
        "data/scaler.py",
        "data/schema.py",
        "data/labels.py",
        "models/cnn_transformer/model.py",
        "models/cnn_transformer/config.py",
        "criterion/emd_loss.py",
        "training/trainer.py",
        "training/early_stopping.py",
        "training/factory.py",
        "config/defaults.py",
    )

    def test_source_files_cover_29_entries(self):
        self.assertGreaterEqual(len(rf.SOURCE_FILES), 29)
        self.assertEqual(len(rf.SOURCE_FILES), len(set(rf.SOURCE_FILES)))
        for relative in self.REQUIRED_TRAIN + self.REQUIRED_EVAL:
            self.assertIn(relative, rf.SOURCE_FILES)
        for relative in self.ORIGINAL_22:
            self.assertIn(relative, rf.SOURCE_FILES)

    def test_groups_disjoint_and_union_equals_source_files(self):
        train = set(rf.TRAIN_DEPENDENCY_FILES)
        eval_ = set(rf.EVAL_DEPENDENCY_FILES)
        self.assertEqual(train & eval_, set())
        self.assertEqual(train | eval_, set(rf.SOURCE_FILES))
        self.assertEqual(len(rf.SOURCE_FILES),
                         len(rf.TRAIN_DEPENDENCY_FILES) + len(rf.EVAL_DEPENDENCY_FILES))
        self.assertLessEqual(set(self.REQUIRED_TRAIN), train)
        self.assertLessEqual(set(self.REQUIRED_EVAL), eval_)


class TestWriteFingerprint(unittest.TestCase):
    def test_writes_parseable_json_with_all_top_level_keys(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out_dir = root / "stage_out"
            path = rf.write_fingerprint(out_dir, extra={"stage": "train"},
                                        root=root)

            self.assertEqual(path, out_dir / "source_fingerprint.json")
            self.assertTrue(path.is_file())
            payload = json.loads(path.read_text(encoding="utf-8"))
            for key in ("fingerprint_version", "generated_at", "git_head",
                        "git_dirty", "files", "env", "extra"):
                self.assertIn(key, payload)
            self.assertEqual(payload["fingerprint_version"], rf.FINGERPRINT_VERSION)
            self.assertEqual(payload["extra"], {"stage": "train"})
            self.assertEqual(set(payload["files"]), set(rf.SOURCE_FILES))


class TestVerifyFingerprint(unittest.TestCase):
    def _snapshot(self, root: Path, relative: str, content: str) -> Path:
        target = root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return rf.write_fingerprint(root / "out", root=root)

    def test_unchanged_files_verify_clean(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            relative = rf.SOURCE_FILES[0]
            path = self._snapshot(root, relative, "stable\n")
            consistent, mismatched = rf.verify_fingerprint(path)
            self.assertTrue(consistent)
            self.assertEqual(mismatched, [])

    def test_tampered_file_is_reported(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            relative = rf.SOURCE_FILES[0]
            path = self._snapshot(root, relative, "stable\n")
            (root / relative).write_text("tampered\n", encoding="utf-8")
            consistent, mismatched = rf.verify_fingerprint(path)
            self.assertFalse(consistent)
            self.assertEqual(mismatched, [relative])

    def test_explicit_root_overrides_snapshot_root(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            relative = rf.SOURCE_FILES[0]
            path = self._snapshot(root, relative, "stable\n")
            # 用另一目录重算：文件不存在 → 记录为 missing，与快照不一致。
            other = root / "other"
            other.mkdir()
            consistent, mismatched = rf.verify_fingerprint(path, root=other)
            self.assertFalse(consistent)
            self.assertEqual(mismatched, [relative])


class TestDiffFingerprint(unittest.TestCase):
    """漂移必须按训练链/评估链分组，且两组互不污染。"""

    def _snapshot(self, root: Path) -> Path:
        for relative in rf.SOURCE_FILES:
            target = root / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text("stable\n", encoding="utf-8")
        return rf.write_fingerprint(root / "out", root=root)

    def test_clean_snapshot_has_no_drift(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = self._snapshot(root)
            diff = rf.diff_fingerprint(path, root=root)
            self.assertEqual(diff["train_drift"], [])
            self.assertEqual(diff["eval_drift"], [])
            self.assertEqual(diff["missing"], [])
            self.assertTrue(diff["train_clean"])
            self.assertTrue(diff["eval_clean"])

    def test_drift_is_grouped_by_role(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = self._snapshot(root)
            train_file = rf.TRAIN_DEPENDENCY_FILES[0]
            eval_file = rf.EVAL_DEPENDENCY_FILES[0]
            (root / train_file).write_text("tampered\n", encoding="utf-8")

            diff = rf.diff_fingerprint(path, root=root)
            self.assertEqual(diff["train_drift"], [train_file])
            self.assertEqual(diff["eval_drift"], [])
            self.assertEqual(diff["missing"], [])
            self.assertFalse(diff["train_clean"])
            self.assertTrue(diff["eval_clean"])

            (root / eval_file).write_text("tampered\n", encoding="utf-8")
            diff = rf.diff_fingerprint(path, root=root)
            self.assertEqual(diff["train_drift"], [train_file])
            self.assertEqual(diff["eval_drift"], [eval_file])
            self.assertFalse(diff["train_clean"])
            self.assertFalse(diff["eval_clean"])

    def test_train_clean_while_eval_drift(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = self._snapshot(root)
            eval_file = rf.EVAL_DEPENDENCY_FILES[0]
            (root / eval_file).write_text("tampered\n", encoding="utf-8")
            diff = rf.diff_fingerprint(path, root=root)
            self.assertTrue(diff["train_clean"])
            self.assertFalse(diff["eval_clean"])
            self.assertEqual(diff["eval_drift"], [eval_file])

    def test_missing_file_is_reported(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = self._snapshot(root)
            removed = rf.TRAIN_DEPENDENCY_FILES[0]
            (root / removed).unlink()
            diff = rf.diff_fingerprint(path, root=root)
            self.assertEqual(diff["missing"], [removed])
            self.assertIn(removed, diff["train_drift"])
            self.assertFalse(diff["train_clean"])


class TestCollectEnvFingerprint(unittest.TestCase):
    def test_contains_python_and_torch_keys(self):
        env = rf.collect_env_fingerprint()
        self.assertIn("python", env)
        self.assertIn("torch", env)
        self.assertIsInstance(env["python"], str)
        self.assertTrue(env["python"])


class TestPipelineIntegration(unittest.TestCase):
    """v2_pipeline 接入点：门槛常量化、预注册 §4.6 锚点、status 指纹列、verdict 内嵌。"""

    def test_frozen_cap_thresholds_match_prereg(self):
        from scripts.research import v2_pipeline as vp

        self.assertEqual(vp.CAP_BUDGET_HOURS, 24.0)
        self.assertEqual(vp.CAP_EPOCH_BUDGET, 10)
        self.assertEqual(vp.CAP_MAX_EPOCHS_UPPER_BOUND, 50)
        # 历史别名必须与冻结常量逐值一致。
        self.assertEqual(vp.DEFAULT_BUDGET_HOURS, vp.CAP_BUDGET_HOURS)
        self.assertEqual(vp.DEFAULT_EPOCH_BUDGET, vp.CAP_EPOCH_BUDGET)
        self.assertEqual(vp.MAX_EPOCHS_UPPER_BOUND, vp.CAP_MAX_EPOCHS_UPPER_BOUND)

    def test_real_prereg_declares_cap_anchors(self):
        from scripts.research import v2_pipeline as vp

        vp._assert_prereg_has_cap_anchors(vp.PREREG_PATH)

    def test_prereg_missing_cap_section_raises(self):
        from scripts.research import v2_pipeline as vp

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "prereg.md"
            path.write_text("### 4.4 规则\n预算 24 小时，epoch 10\n", encoding="utf-8")
            with self.assertRaises(RuntimeError) as ctx:
                vp._assert_prereg_has_cap_anchors(path)
            self.assertIn("4.6", str(ctx.exception))

    def test_prereg_missing_anchor_raises(self):
        from scripts.research import v2_pipeline as vp

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "prereg.md"
            path.write_text(
                f"{vp.CAP_PREREG_SECTION}\n预算上限：24 小时。\n", encoding="utf-8")
            with self.assertRaises(RuntimeError) as ctx:
                vp._assert_prereg_has_cap_anchors(path)
            self.assertIn("锚点", str(ctx.exception))

    def test_status_reports_fingerprint_column(self):
        import io
        from contextlib import redirect_stdout

        from scripts.research import v2_pipeline as vp

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            stage = root / "train"
            rf.write_fingerprint(stage, root=root)
            with redirect_stdout(io.StringIO()):
                status = vp.stage_status(
                    train_root=stage, infer_root=root / "infer",
                    bt_root=root / "bt", neighborhood_root=root / "nb",
                    continuous_root=root / "cont", selection_path=root / "sel.json")
            self.assertTrue(status["train"]["fingerprint"]["exists"])
            self.assertEqual(status["train"]["fingerprint"]["label"], "一致")
            # 未落指纹的阶段一律「缺失」。
            self.assertEqual(status["backtest"]["fingerprint"]["label"], "缺失")
            # 篡改受控文件 → 不一致并列出相对路径。
            relative = vp.SOURCE_FINGERPRINT_FILES[0]
            target = root / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text("tampered\n", encoding="utf-8")
            with redirect_stdout(io.StringIO()):
                status = vp.stage_status(
                    train_root=stage, infer_root=root / "infer",
                    bt_root=root / "bt", neighborhood_root=root / "nb",
                    continuous_root=root / "cont", selection_path=root / "sel.json")
            self.assertFalse(status["train"]["fingerprint"]["consistent"])
            self.assertIn(relative, status["train"]["fingerprint"]["mismatched"])
            self.assertIn("不一致(", status["train"]["fingerprint"]["label"])

    def test_status_separates_train_and_eval_drift(self):
        import io
        from contextlib import redirect_stdout

        from scripts.research import v2_pipeline as vp

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            stage = root / "train"
            # 所有受控文件先落稳定内容，指纹才可能整体一致。
            for relative in rf.SOURCE_FILES:
                target = root / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text("stable\n", encoding="utf-8")
            rf.write_fingerprint(stage, root=root)
            with redirect_stdout(io.StringIO()):
                status = vp.stage_status(
                    train_root=stage, infer_root=root / "infer",
                    bt_root=root / "bt", neighborhood_root=root / "nb",
                    continuous_root=root / "cont", selection_path=root / "sel.json")
            self.assertEqual(status["train"]["fingerprint"]["train_label"], "一致")
            self.assertEqual(status["train"]["fingerprint"]["eval_label"], "一致")

            # 只改评估链文件：训练链仍一致，评估链漂移 1。
            eval_file = rf.EVAL_DEPENDENCY_FILES[0]
            (root / eval_file).write_text("tampered\n", encoding="utf-8")
            with redirect_stdout(io.StringIO()):
                status = vp.stage_status(
                    train_root=stage, infer_root=root / "infer",
                    bt_root=root / "bt", neighborhood_root=root / "nb",
                    continuous_root=root / "cont", selection_path=root / "sel.json")
            fp = status["train"]["fingerprint"]
            self.assertEqual(fp["train_label"], "一致")
            self.assertEqual(fp["eval_label"], "漂移(1)")
            self.assertFalse(fp["consistent"])
            self.assertEqual(fp["eval_drift"], [eval_file])
            self.assertEqual(fp["train_drift"], [])

    def test_stage_fingerprint_uses_repo_source_root(self):
        from scripts.research import v2_pipeline as vp

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "stage"
            path = vp._write_stage_fingerprint(out, "train", cap="250", seed=42)
            payload = json.loads(path.read_text(encoding="utf-8"))
            # 代码基线恒为仓库根，与阶段产物目录无关。
            self.assertEqual(Path(payload["root"]), vp.REPO_ROOT)
            self.assertEqual(payload["extra"]["stage"], "train")
            self.assertEqual(payload["extra"]["cap"], "250")
            self.assertEqual(Path(payload["root"]).name, vp.REPO_ROOT.name)

    def test_verdict_embeds_source_fingerprint_and_prereg(self):
        import io
        from contextlib import redirect_stdout
        from unittest import mock

        from scripts.research import v2_pipeline as vp

        def _fake_summary() -> dict:
            criteria = {
                "c4_pass_folds": 10, "c4_ok": True,
                "c5_negative_excess_folds": 0, "c5_ok": True,
                "c6_mean_excess_drop_best": 0.01, "c6_ok": True,
                "c7_neighborhood_all_same_sign": True,
                "c8_spearman_mean": 0.7, "c8_ok": True,
                "c9_plateau_range_max": 0.05, "c9_plateau_range_ok": True,
            }
            per_fold = {
                name: {"target": {"c1_return_nonneg": True, "c2_excess_positive": True,
                                  "c3_holdings_le_10": True},
                       "rolling": {"c1_return_nonneg": True, "c2_excess_positive": True,
                                   "c3_holdings_le_10": True}}
                for name in vp.FOLD_NAMES_V2
            }
            return {"fold_set": "v2", "missing_folds": [], "per_fold": per_fold,
                    "criteria": {"target": criteria, "rolling": criteria}}

        fake_causality = {
            "modules": {module: {"module": module, "returncode": 0, "ok": True,
                                 "tests_run": 1, "tail": []}
                        for module in vp.CAUSALITY_EVIDENCE_MODULES},
            "all_ok": True,
        }
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in vp.FOLD_NAMES_V2:
                for sub in ("bt", "nb"):
                    path = root / sub / name / "backtest.json"
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_text(json.dumps({"fold": name}), encoding="utf-8")
            with (
                mock.patch("scripts.research.walkforward_eval.summarize",
                           side_effect=[_fake_summary(), _fake_summary()]),
                mock.patch.object(vp, "collect_causality_evidence",
                                  return_value=fake_causality),
                redirect_stdout(io.StringIO()),
            ):
                verdict = vp.run_summary(bt_root=root / "bt",
                                         neighborhood_root=root / "nb")
            self.assertIsNotNone(verdict)
            self.assertEqual(set(verdict["source_fingerprint"]),
                             set(rf.SOURCE_FILES))
            self.assertEqual(verdict["prereg"], {
                "path": str(vp.PREREG_PATH),
                "sha256": verdict["prereg_sha256"]})
            self.assertEqual(len(verdict["prereg"]["sha256"]), 64)
            persisted = json.loads(
                (root / "bt" / "verdict.json").read_text(encoding="utf-8"))
            self.assertIn("source_fingerprint", persisted)
            self.assertIn("prereg", persisted)


if __name__ == "__main__":
    unittest.main()
