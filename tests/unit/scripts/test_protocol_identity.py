"""训练协议身份校验单测：写路径拒绝保护 + 读身份溯源（全临时目录，不读真实 logs）。"""

from __future__ import annotations

import json
import os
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


class TestIdentityGuardRegressions(unittest.TestCase):
    """两个 fail-open 反例的回归：窗口交叉校验 + 目录名白名单。

    真实产物用例默认只读本 checkout 的 ``logs/``；worktree 通常没有 logs 产物，
    可用 ``CNN_LOGS_ROOT`` 指向已有产物目录做一次真实回归（缺失则退化为等价构造）。
    """

    REAL_LOGS = Path(
        os.environ.get("CNN_LOGS_ROOT")
        or Path(__file__).resolve().parents[3] / "logs")

    def _half_year_f1_payload(self) -> dict:
        fold = _fold("v2", "F1", "half_year")
        return {"fold_set": "v2",
                "train_protocol": "half_year",
                "fold": fold,
                "train_window": {"start": fold["train_start"],
                                 "end": fold["train_end"]}}

    def test_half_year_payload_with_consistent_train_window_passes(self):
        """真实 F1 half_year 身份（三窗自洽）→ 仍判 half_year。"""
        identity = pi.identity_protocol(self._half_year_f1_payload(), source="<x>")
        self.assertEqual(identity.protocol, "half_year")
        self.assertIn("显式", identity.evidence)

    def test_train_window_start_contradicting_fold_rejected(self):
        """反例 1：显式 half_year + expanding 起点 train_window → raise。"""
        payload = self._half_year_f1_payload()
        payload["train_window"] = {"start": "2015-07-01", "end": "2020-03-31"}
        with self.assertRaises(ValueError) as ctx:
            pi.identity_protocol(payload, source="<x>")
        message = str(ctx.exception)
        self.assertIn("train_window.start", message)
        self.assertIn("fold.train_start", message)
        self.assertIn("2015-07-01", message)
        self.assertIn("2019-10-01", message)

    def test_train_window_end_contradicting_fold_rejected(self):
        payload = self._half_year_f1_payload()
        payload["train_window"] = {"start": "2019-10-01", "end": "2020-09-30"}
        with self.assertRaises(ValueError) as ctx:
            pi.identity_protocol(payload, source="<x>")
        self.assertIn("train_window.end", str(ctx.exception))
        self.assertIn("fold.train_end", str(ctx.exception))

    def test_real_half_year_run_identity_payload_then_tampered(self):
        """真实 run_identity.json：原样 PASS，篡改 train_window 后 raise。"""
        source = self.REAL_LOGS / "walkforward_v2_halfyear" / "F1" / "run_s42" / "run_identity.json"
        if not source.is_file():
            self.skipTest(f"真实产物不存在：{source}")
        payload = json.loads(source.read_text(encoding="utf-8"))
        self.assertEqual(
            pi.identity_protocol(payload, source=str(source)).protocol, "half_year")
        tampered = json.loads(json.dumps(payload))
        tampered["train_window"] = {"start": "2015-07-01", "end": "2020-03-31"}
        with self.assertRaises(ValueError):
            pi.identity_protocol(tampered, source=str(source))

    def test_nested_train_identity_window_contradiction_rejected(self):
        """内嵌 train_identity 的 train_window 与自身 fold 不符 → raise。"""
        block = self._half_year_f1_payload()
        block["train_window"] = {"start": "2015-07-01", "end": "2020-03-31"}
        with self.assertRaises(ValueError) as ctx:
            pi.identity_protocol({"fold": "F1", "train_identity": block},
                                 source="<x>")
        self.assertIn("train_window.start", str(ctx.exception))

    def test_arbitrary_walkforward_dir_empty_payload_rejected(self):
        """反例 2：任意自造 walkforward* 目录 + 空 payload → 不得兜底 expanding。"""
        payload: dict = {}
        with self.assertRaises(ValueError) as ctx:
            pi.identity_protocol(
                payload, source="logs/walkforward_unknown_custom/F1/backtest.json",
                legacy_expanding_root=True)
        self.assertIn("无法溯源", str(ctx.exception))
        self.assertIn("白名单", str(ctx.exception))
        self.assertFalse(
            pi.is_known_historical_expanding_path(
                "logs/walkforward_unknown_custom/F1/backtest.json"))

    def test_registered_root_empty_payload_still_passes(self):
        """已登记历史根 + 空身份 → 仍按兼容凭据判 expanding（能力不回退）。"""
        source = "logs/walkforward_v2_fullcalendar/F1/preds_meta.json"
        self.assertTrue(pi.is_known_historical_expanding_path(source))
        identity = pi.identity_protocol({}, source=source, legacy_expanding_root=True)
        self.assertEqual(identity.protocol, "expanding")
        self.assertIn("已知历史 expanding 根", identity.evidence)

    def test_half_year_dir_never_in_whitelist(self):
        for path in ("logs/walkforward_v2_halfyear/F1/backtest.json",
                     "logs/walkforward_v2_halfyear_fullcalendar/F1/preds_meta.json"):
            self.assertFalse(pi.is_known_historical_expanding_path(path))

    def test_half_year_marker_below_whitelisted_root_rejected(self):
        """深层 half_year 子目录不得被浅层白名单根掩盖。"""
        path = "logs/walkforward_v2/F1/half_year_sidecar/backtest.json"
        self.assertFalse(pi.is_known_historical_expanding_path(path))
        with self.assertRaises(ValueError):
            pi.identity_protocol({}, source=path, legacy_expanding_root=True)

    def test_real_expanding_v2_artifact_still_traced_as_expanding(self):
        """真实 v2 expanding 产物（run_identity / backtest）仍判 expanding；缺失时用等价构造。"""
        identity_path = (self.REAL_LOGS / "walkforward_v2" / "F1" / "run_s42"
                         / "run_identity.json")
        if identity_path.is_file():
            payload = json.loads(identity_path.read_text(encoding="utf-8"))
            self.assertEqual(
                pi.identity_protocol(payload, "v2", source=str(identity_path)).protocol,
                "expanding")
            backtest_path = (self.REAL_LOGS / "walkforward_v2_fullcalendar_bt" / "F1"
                             / "backtest.json")
            if backtest_path.is_file():
                self.assertEqual(
                    pi.resolve_artifact_identity(backtest_path, "v2").protocol,
                    "expanding")
            return
        with tempfile.TemporaryDirectory() as tmp:
            path = _write(Path(tmp) / "logs" / "walkforward_v2_fullcalendar_bt" / "F1"
                          / "backtest.json",
                          {"fold_set": "v2", "fold": _fold("v2", "F1", "expanding")})
            self.assertEqual(pi.resolve_artifact_identity(path, "v2").protocol,
                             "expanding")
            pi.assert_protocol_matches_artifact(path, "expanding", fold_set="v2")
            with self.assertRaises(ValueError):
                pi.assert_protocol_matches_artifact(path, "half_year", fold_set="v2")

    def test_real_half_year_backtest_still_traced_as_half_year(self):
        """真实 half_year 折级产物仍判 half_year，请求 expanding 必须 raise；缺失时用等价构造。"""
        path = self.REAL_LOGS / "walkforward_v2_halfyear" / "F1" / "backtest.json"
        if path.is_file():
            self.assertEqual(pi.resolve_artifact_identity(path, "v2").protocol,
                             "half_year")
            pi.assert_protocol_matches_artifact(path, "half_year", fold_set="v2")
            with self.assertRaises(ValueError):
                pi.assert_protocol_matches_artifact(path, "expanding", fold_set="v2")
            return
        with tempfile.TemporaryDirectory() as tmp:
            built = _write(Path(tmp) / "logs" / "walkforward_v2_halfyear" / "F1"
                           / "backtest.json",
                           {"fold_set": "v2", "train_protocol": "half_year",
                            "fold": _fold("v2", "F1", "half_year")})
            self.assertEqual(pi.resolve_artifact_identity(built, "v2").protocol,
                             "half_year")
            pi.assert_protocol_matches_artifact(built, "half_year", fold_set="v2")
            with self.assertRaises(ValueError):
                pi.assert_protocol_matches_artifact(built, "expanding", fold_set="v2")

    def test_every_real_walkforward_backtest_is_traced(self):
        """真实产物回归：所有 walkforward*/F*/backtest.json 都能解析出协议。"""
        if not self.REAL_LOGS.is_dir():
            self.skipTest(f"log 根不存在：{self.REAL_LOGS}")
        failures = []
        checked = 0
        for path in sorted(self.REAL_LOGS.glob("walkforward*/F*/backtest.json")):
            hint = "v2" if path.parent.parent.name.startswith("walkforward_v2") else None
            checked += 1
            try:
                pi.resolve_artifact_identity(path, hint)
            except Exception as exc:  # noqa: BLE001 - 汇总失败清单
                failures.append(f"{path}：{type(exc).__name__}: {exc}")
        if checked == 0:
            self.skipTest(f"{self.REAL_LOGS} 下无真实折级产物")
        self.assertEqual(failures, [])


if __name__ == "__main__":
    unittest.main()
