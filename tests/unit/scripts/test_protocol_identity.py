"""训练协议身份校验单测：写路径拒绝保护 + 读身份溯源（全临时目录，不读真实 logs）。"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from scripts.research import protocol_identity as pi
from scripts.research.walkforward_folds import half_year_train_start
from scripts.research.walkforward_folds_v2 import get_fold_v2

FREEZE = {
    "d0": "2013-01-01",
    "v2": "2015-07-01",
}
NAMES = ("F1", "F2", "F3")


def _fold(fold_set: str, name: str, protocol: str) -> dict:
    """按真实折表派生 fold 窗口（half_year 只改 train_start）。"""
    from dataclasses import replace

    from scripts.research.walkforward_folds import get_fold

    base = get_fold_v2(name) if fold_set == "v2" else get_fold(name)
    if protocol == "half_year":
        base = replace(base, train_start=half_year_train_start(base.train_end))
    return base.as_dict()


def _write(path: Path, payload: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return path


class TestReadIdentity(unittest.TestCase):
    """6 类读身份判定（对应需求的 1–6 条）。"""

    def test_half_year_artifact_accepts_half_year_request(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = _write(Path(tmp) / "bt" / "F1" / "backtest.json",
                          {"fold_set": "v2",
                           "train_protocol": "half_year",
                           "fold": _fold("v2", "F1", "half_year")})
            pi.assert_protocol_matches_artifact(path, "half_year", fold_set="v2")

    def test_default_expanding_request_rejects_half_year_payload(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = _write(Path(tmp) / "bt" / "F1" / "backtest.json",
                          {"fold_set": "v2",
                           "train_protocol": "half_year",
                           "fold": _fold("v2", "F1", "half_year")})
            with self.assertRaises(ValueError) as ctx:
                pi.assert_protocol_matches_artifact(path, None, fold_set="v2")
            message = str(ctx.exception)
            self.assertIn("half_year", message)
            self.assertIn("expanding", message)
            self.assertIn(str(path), message)

    def test_expanding_artifact_without_field_passes_expanding(self):
        """既有 expanding 产物（无 train_protocol 字段）→ 零漂移通过。"""
        with tempfile.TemporaryDirectory() as tmp:
            path = _write(Path(tmp) / "walkforward_v2_fullcalendar_bt" / "F1"
                          / "backtest.json",
                          {"fold_set": "v2", "fold": _fold("v2", "F1", "expanding")})
            pi.assert_protocol_matches_artifact(path, "expanding", fold_set="v2")

    def test_half_year_request_rejects_expanding_artifact(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = _write(Path(tmp) / "bt" / "F1" / "backtest.json",
                          {"fold_set": "v2", "fold": _fold("v2", "F1", "expanding")})
            with self.assertRaises(ValueError):
                pi.assert_protocol_matches_artifact(path, "half_year", fold_set="v2")

    def test_half_year_directory_rejected_for_expanding_request(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "walkforward_v2_halfyear_fullcalendar_bt"
            with self.assertRaises(ValueError) as ctx:
                pi.assert_out_root_matches_protocol(root, "expanding")
            self.assertIn("half_year", str(ctx.exception))
            self.assertIn(str(root), str(ctx.exception))

    def test_missing_artifact_is_not_checked(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bt" / "F1" / "backtest.json"
            pi.assert_protocol_matches_artifact(path, "half_year", fold_set="v2")
            self.assertFalse(path.exists())
            pi.assert_out_root_writable(Path(tmp) / "walkforward_v2_halfyear",
                                        "half_year")


class TestWriteProtection(unittest.TestCase):
    """8 类写路径正/负例（对应需求的 1–8 条）。"""

    def test_half_year_rejected_on_expanding_root(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "logs" / "walkforward_v2"
            root.mkdir(parents=True)
            with self.assertRaises(ValueError) as ctx:
                pi.assert_out_root_writable(root, "half_year",
                                            expanding_root=root)
            self.assertIn("half_year", str(ctx.exception))
            self.assertIn(str(root), str(ctx.exception))

    def test_expanding_rejected_on_half_year_root(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "logs" / "walkforward_v2_halfyear"
            root.mkdir(parents=True)
            with self.assertRaises(ValueError) as ctx:
                pi.assert_out_root_writable(root, "expanding")
            self.assertIn("half_year", str(ctx.exception))

    def test_run_dir_identity_mismatch_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "F1" / "run_s42"
            _write(run_dir / "run_identity.json",
                   {"fold_set": "v2", "train_protocol": "expanding",
                    "fold": _fold("v2", "F1", "expanding")})
            with self.assertRaises(ValueError) as ctx:
                pi.assert_run_dir_identity(run_dir, "half_year", fold_set="v2")
            self.assertIn("expanding", str(ctx.exception))
            self.assertIn("half_year", str(ctx.exception))

    def test_run_dir_without_identity_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "F1" / "run_s42"
            run_dir.mkdir(parents=True)
            (run_dir / "best_model.pth").write_bytes(b"stub")
            with self.assertRaises(ValueError) as ctx:
                pi.assert_run_dir_identity(run_dir, "expanding", fold_set="v2")
            self.assertIn("run_identity.json", str(ctx.exception))

    def test_empty_run_dir_allowed(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "F1" / "run_s42"
            run_dir.mkdir(parents=True)
            pi.assert_run_dir_identity(run_dir, "half_year", fold_set="v2")

    def test_missing_run_dir_allowed(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "F1" / "run_s42"
            pi.assert_run_dir_identity(run_dir, "half_year", fold_set="v2")
            self.assertFalse(run_dir.exists())

    def test_expanding_on_expanding_root_allowed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "logs" / "walkforward_v2"
            root.mkdir(parents=True)
            pi.assert_out_root_writable(root, "expanding", expanding_root=root)

    def test_half_year_on_half_year_root_allowed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "logs" / "walkforward_v2_halfyear"
            root.mkdir(parents=True)
            pi.assert_out_root_writable(root, "half_year",
                                        expanding_root=Path(tmp) / "logs"
                                        / "walkforward_v2")

    def test_half_year_identity_on_matching_run_dir_allowed(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "F1" / "run_s42"
            _write(run_dir / "run_identity.json",
                   {"fold_set": "v2", "train_protocol": "half_year",
                    "fold": _fold("v2", "F1", "half_year")})
            pi.assert_run_dir_identity(run_dir, "half_year", fold_set="v2")


class TestProvenance(unittest.TestCase):
    """溯源优先级与 fail-closed（run_identity 权威、backtest 字段不自证）。"""

    def test_run_identity_field_wins_over_backtest_cli_field(self):
        """backtest 说 half_year，但权威 run_identity 是 expanding → 判 expanding。"""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            identity = _write(root / "F1" / "run_s42" / "run_identity.json",
                              {"fold_set": "v2", "train_protocol": "expanding",
                               "fold": _fold("v2", "F1", "expanding")})
            artifact = _write(root / "bt" / "F1" / "backtest.json",
                              {"fold_set": "v2", "train_protocol": "half_year",
                               "fold": _fold("v2", "F1", "half_year")})
            # 用 run_identity 作权威：请求 expanding 通过。
            pi.assert_fold_artifact_protocol(artifact, "expanding", fold_set="v2",
                                            run_identity_path=identity)
            # 若忽略 run_identity，产物自身字段说 half_year，请求 expanding 会 raise。
            with self.assertRaises(ValueError):
                pi.assert_fold_artifact_protocol(artifact, "expanding", fold_set="v2")

    def test_explicit_protocol_contradicting_window_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = _write(Path(tmp) / "F1" / "run_identity.json",
                          {"fold_set": "v2", "train_protocol": "half_year",
                           "fold": _fold("v2", "F1", "expanding")})
            with self.assertRaises(ValueError) as ctx:
                pi.assert_protocol_matches_run_identity(path, "half_year",
                                                       fold_set="v2")
            self.assertIn("自相矛盾", str(ctx.exception))

    def test_unknown_window_cannot_be_traced(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = _write(Path(tmp) / "unknown" / "backtest.json",
                          {"fold": {"train_start": "1999-01-01",
                                    "train_end": "2000-01-01"}})
            with self.assertRaises(ValueError) as ctx:
                pi.assert_protocol_matches_artifact(path, "expanding")
            self.assertIn("无法溯源", str(ctx.exception))

    def test_no_identity_no_window_fails_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = _write(Path(tmp) / "mystery" / "backtest.json", {"fold": "F1"})
            with self.assertRaises(ValueError):
                pi.assert_protocol_matches_artifact(path, "expanding")

    def test_unknown_non_empty_dir_without_identity_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "mystery" / "F1" / "run_s42"
            run_dir.mkdir(parents=True)
            (run_dir / "notes.txt").write_text("x", encoding="utf-8")
            with self.assertRaises(ValueError):
                pi.assert_run_dir_identity(run_dir, "expanding", fold_set="v2")

    def test_provenance_block_contains_source_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            identity = _write(Path(tmp) / "run_s42" / "run_identity.json",
                              {"git_head": "deadbeef", "n_train": 123,
                               "best_epoch": 4})
            block = pi.build_training_provenance(
                train_protocol="half_year", fold=_fold("v2", "F1", "half_year"),
                run_identity_path=identity, fold_set="v2")
            self.assertEqual(block["train_protocol"], "half_year")
            self.assertEqual(block["train_window"]["start"],
                             half_year_train_start("2020-03-31"))
            self.assertEqual(block["source_train_git_head"], "deadbeef")
            self.assertEqual(block["source_n_train"], 123)
            self.assertEqual(block["source_best_epoch"], 4)
            self.assertEqual(len(block["source_run_identity_sha256"]), 64)

    def test_preds_meta_traces_to_run_identity(self):
        """旧 meta 无协议字段时，按 checkpoint 定位 run_identity 并核 sha256。"""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            identity = _write(root / "train" / "F1" / "run_s42" / "run_identity.json",
                              {"fold_set": "v2", "train_protocol": "half_year",
                               "fold": _fold("v2", "F1", "half_year")})
            meta = _write(root / "infer" / "F1" / "preds_meta.json", {
                "fold": "F1",
                "checkpoint": str(root / "train" / "F1" / "run_s42"
                                  / "best_model.pth"),
                "train_identity_sha256": pi._sha256_file(identity),
            })
            pi.assert_preds_meta_protocol(meta, "half_year", fold_set="v2")
            with self.assertRaises(ValueError):
                pi.assert_preds_meta_protocol(meta, "expanding", fold_set="v2")

    def test_preds_meta_tainted_identity_hash_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            identity = _write(root / "train" / "F1" / "run_s42" / "run_identity.json",
                              {"fold_set": "v2", "train_protocol": "half_year",
                               "fold": _fold("v2", "F1", "half_year")})
            meta = _write(root / "infer" / "F1" / "preds_meta.json", {
                "fold": "F1",
                "checkpoint": str(identity.parent / "best_model.pth"),
                "train_identity_sha256": "0" * 64,
            })
            with self.assertRaises(ValueError) as ctx:
                pi.assert_preds_meta_protocol(meta, "half_year", fold_set="v2")
            self.assertIn("训练身份哈希不符", str(ctx.exception))


class TestPredsMetaFoldName(unittest.TestCase):
    """推理 meta 的 ``fold`` 是折名字符串（不是折窗对象）：不得因此误报。"""

    def test_string_fold_with_explicit_protocol_is_traced(self):
        """回归：``fold="F1"`` + 顶层 ``train_protocol`` → 按显式协议溯源，不 raise。"""
        with tempfile.TemporaryDirectory() as tmp:
            path = _write(Path(tmp) / "walkforward_v2_halfyear_fullcalendar" / "F1"
                          / "preds_meta.json",
                          {"fold": "F1", "train_protocol": "half_year"})
            identity = pi.identity_protocol({"fold": "F1",
                                             "train_protocol": "half_year"})
            self.assertEqual(identity.protocol, "half_year")
            pi.assert_preds_meta_protocol(path, "half_year", fold_set="v2")
            with self.assertRaises(ValueError) as ctx:
                pi.assert_preds_meta_protocol(path, "expanding", fold_set="v2")
            self.assertIn("half_year", str(ctx.exception))

    def test_string_fold_with_train_identity_block_wins(self):
        """``fold="F1"`` + ``train_identity`` → 用内嵌身份溯源并核对源 sha256。"""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = _write(root / "train" / "F1" / "run_s42" / "run_identity.json",
                            {"fold_set": "v2", "train_protocol": "half_year",
                             "fold": _fold("v2", "F1", "half_year")})
            nested = pi.build_training_provenance(
                train_protocol="half_year", fold=_fold("v2", "F1", "half_year"),
                run_identity_path=source, fold_set="v2")
            payload = {"fold": "F1", "train_identity": nested}
            meta = _write(root / "walkforward_v2_halfyear_fullcalendar" / "F1"
                          / "preds_meta.json", payload)
            identity = pi.identity_protocol(payload)
            self.assertEqual(identity.protocol, "half_year")
            self.assertIn("train_identity", identity.evidence)
            pi.assert_preds_meta_protocol(meta, "half_year", fold_set="v2")
            with self.assertRaises(ValueError):
                pi.assert_preds_meta_protocol(meta, "expanding", fold_set="v2")

    def test_train_identity_source_sha_mismatch_rejected(self):
        """内嵌身份的 ``source_run_identity_sha256`` 与源文件不符 → 自相矛盾。"""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = _write(root / "train" / "F1" / "run_s42" / "run_identity.json",
                            {"fold_set": "v2", "train_protocol": "half_year",
                             "fold": _fold("v2", "F1", "half_year")})
            nested = pi.build_training_provenance(
                train_protocol="half_year", fold=_fold("v2", "F1", "half_year"),
                run_identity_path=source, fold_set="v2")
            nested["source_run_identity_sha256"] = "0" * 64
            with self.assertRaises(ValueError) as ctx:
                pi.identity_protocol({"fold": "F1", "train_identity": nested})
            self.assertIn("哈希不符", str(ctx.exception))

    def test_string_fold_without_protocol_fails_closed(self):
        """``fold`` 是字符串 + 无任何协议字段 + 非历史根 → raise（保持 fail-closed）。"""
        with tempfile.TemporaryDirectory() as tmp:
            path = _write(Path(tmp) / "mystery" / "F1" / "preds_meta.json",
                          {"fold": "F1"})
            with self.assertRaises(ValueError) as ctx:
                pi.assert_preds_meta_protocol(path, "expanding", fold_set="v2")
            self.assertIn("无法溯源", str(ctx.exception))

    def test_object_fold_with_contradicting_protocol_rejected(self):
        """``fold`` 是对象 + 显式协议与窗口矛盾 → raise（保持自相矛盾检测）。"""
        with tempfile.TemporaryDirectory() as tmp:
            path = _write(Path(tmp) / "F1" / "backtest.json",
                          {"fold_set": "v2", "train_protocol": "half_year",
                           "fold": _fold("v2", "F1", "expanding")})
            with self.assertRaises(ValueError) as ctx:
                pi.identity_protocol({"fold_set": "v2",
                                      "train_protocol": "half_year",
                                      "fold": _fold("v2", "F1", "expanding")})
            self.assertIn("自相矛盾", str(ctx.exception))
            with self.assertRaises(ValueError):
                pi.assert_protocol_matches_artifact(path, "half_year", fold_set="v2")

    def test_missing_fold_without_protocol_fails_closed(self):
        """``fold`` 缺失 + 无协议字段 + 非历史根 → raise。"""
        with tempfile.TemporaryDirectory() as tmp:
            path = _write(Path(tmp) / "mystery" / "F1" / "preds_meta.json",
                          {"n_samples": 1})
            with self.assertRaises(ValueError):
                pi.assert_preds_meta_protocol(path, "expanding", fold_set="v2")

    def test_top_level_protocol_contradicting_train_identity_rejected(self):
        """顶层协议与内嵌 ``train_identity`` 冲突 → raise（不得择一静默采信）。"""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = _write(root / "train" / "F1" / "run_s42" / "run_identity.json",
                            {"fold_set": "v2", "train_protocol": "half_year",
                             "fold": _fold("v2", "F1", "half_year")})
            nested = pi.build_training_provenance(
                train_protocol="half_year", fold=_fold("v2", "F1", "half_year"),
                run_identity_path=source, fold_set="v2")
            with self.assertRaises(ValueError) as ctx:
                pi.identity_protocol({"fold": "F1", "train_protocol": "expanding",
                                      "train_identity": nested})
            self.assertIn("自相矛盾", str(ctx.exception))

    def test_historical_expanding_meta_string_fold_passes_expanding(self):
        """历史 expanding meta（str fold、无协议字段）+ 请求 expanding → 通过。"""
        with tempfile.TemporaryDirectory() as tmp:
            path = _write(Path(tmp) / "walkforward_v2_fullcalendar" / "F1"
                          / "preds_meta.json", {"fold": "F1"})
            pi.assert_preds_meta_protocol(path, "expanding", fold_set="v2")
            with self.assertRaises(ValueError):
                pi.assert_preds_meta_protocol(path, "half_year", fold_set="v2")

    def test_legacy_expanding_root_flag_accepts_string_fold(self):
        """历史 expanding 根凭据显式传入：str fold + 无协议字段 → expanding。"""
        with tempfile.TemporaryDirectory() as tmp:
            path = _write(Path(tmp) / "walkforward_v2_fullcalendar" / "F1"
                          / "preds_meta.json", {"fold": "F1"})
            payload = json.loads(path.read_text(encoding="utf-8"))
            identity = pi.identity_protocol(payload, "v2", source=str(path),
                                            legacy_expanding_root=True)
            self.assertEqual(identity.protocol, "expanding")
            self.assertIn("已知历史 expanding 根", identity.evidence)
            with self.assertRaises(ValueError):
                pi.identity_protocol(payload, "v2", source=str(path),
                                     legacy_expanding_root=False)


if __name__ == "__main__":
    unittest.main()
