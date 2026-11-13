"""分批网格脚本折集/协议参数化单测（P1–P6；纯函数 + 临时目录，不读 parquet、不写 logs）。"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from scripts.research import staged_policy_sweep as sps
from scripts.research.walkforward_folds import ACCEPTANCE_FOLD_NAMES, get_fold
from scripts.research.walkforward_folds_v2 import (
    ACCEPTANCE_FOLD_NAMES_V2,
    FOLD_NAMES_V2,
    get_fold_v2_for_protocol,
)

# 改动前 build_grid() 的 16 点内容哈希（d0 零漂移基线，2026-11-13 冻结）。
FROZEN_GRID_SHA256 = "246fa5e8dfdfc50791bd0a95c5188e20bc3a325ce3c85388c70c177cbf31b5d2"


def _grid_digest() -> str:
    payload = [policy.as_dict() for policy in sps.build_grid()]
    blob = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode()
    return hashlib.sha256(blob).hexdigest()


class TestD0ZeroDrift(unittest.TestCase):
    def test_grid_is_frozen_16_points(self):
        self.assertEqual(len(sps.build_grid()), 16)
        self.assertEqual(_grid_digest(), FROZEN_GRID_SHA256)

    def test_default_fold_set_is_d0(self):
        self.assertEqual(sps.FOLD_SETS, ("d0", "v2"))
        self.assertEqual(sps.default_out_root(), "logs/walkforward")
        self.assertEqual(sps.default_checkpoint_root(), "logs/walkforward")
        self.assertEqual(sps.acceptance_fold_names(), ACCEPTANCE_FOLD_NAMES)
        self.assertEqual(len(sps.acceptance_fold_names("d0")), 8)

    def test_d0_routes_through_get_fold_and_fold_for_protocol(self):
        expected = get_fold("F1")
        with mock.patch.object(sps, "get_fold", return_value=expected) as m_get, \
                mock.patch.object(sps, "fold_for_protocol", return_value=expected) as m_protocol:
            resolved = sps.resolve_fold("F1")
        m_get.assert_called_once_with("F1")
        m_protocol.assert_called_once_with(expected, "expanding")
        self.assertIs(resolved, expected)

    def test_d0_checkpoint_path_matches_legacy_string(self):
        self.assertEqual(
            sps._checkpoint_path("logs/walkforward", "F1"),
            "logs/walkforward/F1/run_s42/best_model.pth")

    def test_main_d0_default_calls_run_staged_fold_unchanged(self):
        with mock.patch.object(sps, "run_staged_fold") as m_run:
            self.assertEqual(sps.main(["--fold", "F1"]), 0)
        m_run.assert_called_once_with(
            "F1", parquet=sps.DEFAULT_PARQUET, out_root=None,
            preds_path=None, index_dir=None, only=None, verify_horizon=True,
            fold_set="d0", train_protocol="expanding",
            checkpoint_root=None, allow_overwrite=False)


class TestFoldSetV2(unittest.TestCase):
    def test_v2_expanding_names_match_folds_v2(self):
        self.assertEqual(sps.acceptance_fold_names("v2"), ACCEPTANCE_FOLD_NAMES_V2)
        self.assertEqual(len(FOLD_NAMES_V2), 10)
        for name in FOLD_NAMES_V2:
            self.assertEqual(sps.resolve_fold(name, "v2", "expanding"),
                             get_fold_v2_for_protocol(name, "expanding"))
        self.assertEqual(
            sps.default_out_root("v2", "expanding"), "logs/walkforward_v2")
        self.assertEqual(
            sps.default_checkpoint_root("v2", "expanding"), "logs/walkforward_v2")

    def test_v2_half_year_ten_folds(self):
        fold = sps.resolve_fold("F1", "v2", "half_year")
        self.assertEqual(fold.train_start, "2019-10-01")
        self.assertEqual(fold.train_end, "2020-03-31")
        self.assertEqual(fold.test_start, "2020-10-01")
        self.assertEqual(len(sps.acceptance_fold_names("v2")), 10)
        self.assertEqual(
            sps.default_out_root("v2", "half_year"), "logs/walkforward_v2_halfyear_staged")
        self.assertEqual(
            sps.default_checkpoint_root("v2", "half_year"),
            "logs/walkforward_v2_halfyear")
        self.assertEqual(
            sps._checkpoint_path(
                sps.default_checkpoint_root("v2", "half_year"), "F1"),
            "logs/walkforward_v2_halfyear/F1/run_s42/best_model.pth")

    def test_d0_half_year_rejected(self):
        with self.assertRaises(ValueError):
            sps.resolve_fold("F1", "d0", "half_year")
        with self.assertRaises(SystemExit):
            sps.main(["--fold", "F1", "--fold-set", "d0", "--train_protocol", "half_year"])

    def test_v2_default_checkpoint_root_rejected(self):
        with self.assertRaises(ValueError):
            sps._assert_checkpoint_root("v2", "expanding", "logs/walkforward")
        with self.assertRaises(ValueError):
            sps.run_staged_fold("F1", fold_set="v2", train_protocol="expanding",
                                checkpoint_root="logs/walkforward")
        # 显式 v2 根通过；half_year 根在 expanding 下不合法。
        self.assertEqual(
            sps._assert_checkpoint_root("v2", "expanding", "logs/walkforward_v2"),
            "logs/walkforward_v2")
        with self.assertRaises(ValueError):
            sps._assert_checkpoint_root(
                "v2", "expanding", "logs/walkforward_v2_halfyear")
        with self.assertRaises(ValueError):
            sps._assert_checkpoint_root(
                "d0", "expanding", "logs/walkforward_v2_halfyear")


class TestWriteGuards(unittest.TestCase):
    def test_v2_out_root_cannot_be_d0_root(self):
        with self.assertRaises(ValueError):
            sps.run_staged_fold("F1", fold_set="v2", train_protocol="expanding",
                                out_root="logs/walkforward")

    def test_v2_half_year_out_root_must_be_half_year_root(self):
        with self.assertRaises(ValueError):
            sps.run_staged_fold("F1", fold_set="v2", train_protocol="half_year",
                                out_root="logs/walkforward_v2",
                                checkpoint_root="logs/walkforward_v2_halfyear")
        with self.assertRaises(ValueError):
            sps.run_staged_fold("F1", fold_set="v2", train_protocol="expanding",
                                out_root="logs/walkforward_v2_halfyear",
                                checkpoint_root="logs/walkforward_v2")

    def test_d0_out_root_cannot_be_half_year_root(self):
        for root in ("logs/walkforward_v2_halfyear", "logs/walkforward_v2_halfyear_fullcalendar"):
            with self.assertRaises(ValueError):
                sps.run_staged_fold("F1", fold_set="d0",
                                    out_root=root)

    def test_existing_target_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / "F1" / "staged_backtest.json"
            target.parent.mkdir(parents=True)
            target.write_text("{}", encoding="utf-8")
            with self.assertRaises(ValueError) as ctx:
                sps.run_staged_fold("F1", fold_set="v2", train_protocol="expanding",
                                    out_root=str(root),
                                    checkpoint_root="logs/walkforward_v2")
            self.assertIn(str(target), str(ctx.exception))

    def test_legacy_d0_artifact_protected(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "staged_backtest.json"
            target.write_text("{}", encoding="utf-8")
            with self.assertRaises(ValueError) as ctx:
                sps.assert_writable_target(
                    target, fold="F1", fold_set="d0", out_root="logs/walkforward")
            self.assertIn("受保护", str(ctx.exception))
            # 非 D0 根的同名文件不受「旧产物」额外保护，但默认仍拒绝覆盖。
            with self.assertRaises(ValueError):
                sps.assert_writable_target(
                    target, fold="F1", fold_set="d0", out_root=str(Path(tmp)))
            with mock.patch("builtins.print") as m_print:
                sps.assert_writable_target(
                    target, fold="F1", fold_set="d0", out_root="logs/walkforward",
                    allow_overwrite=True)
            self.assertTrue(m_print.called)

    def test_legacy_predicate(self):
        self.assertTrue(sps.is_legacy_d0_staged_artifact("F1", "d0", "logs/walkforward"))
        self.assertTrue(sps.is_legacy_d0_staged_artifact("F8", "d0", "logs/walkforward"))
        self.assertFalse(sps.is_legacy_d0_staged_artifact("F1", "v2", "logs/walkforward_v2"))
        self.assertFalse(sps.is_legacy_d0_staged_artifact("F9", "d0", "logs/walkforward"))


class TestSummaryDenominator(unittest.TestCase):
    @staticmethod
    def _payload(fold: str) -> dict:
        grid = [{"policy": {"name": name}, "excess": 0.01, "annualized_return": 0.01,
                 "peak_holdings": 10, "holdings_violation": False}
                for name in ("A_N3_k3_equal", "A_N2_k3_equal", "A_N3_k1_equal")]
        return {"fold": {"name": fold}, "staged": {"grid": grid, "reference": []}}

    def test_v2_missing_folds_uses_ten_fold_denominator(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "F1").mkdir(parents=True)
            (root / "F1" / "staged_backtest.json").write_text(
                json.dumps(self._payload("F1"), ensure_ascii=False), encoding="utf-8")
            with mock.patch("builtins.print"):
                sps._print_summary(str(root), fold_set="v2",
                                   train_protocol="half_year")
            summary = json.loads(
                (root / "staged_summary.json").read_text(encoding="utf-8"))
        self.assertEqual(summary["fold_set"], "v2")
        self.assertEqual(summary["train_protocol"], "half_year")
        self.assertEqual(summary["folds_present"], ["F1"])
        self.assertEqual(summary["missing_folds"], [n for n in FOLD_NAMES_V2 if n != "F1"])
        self.assertEqual(len(summary["missing_folds"]), 9)

    def test_d0_missing_folds_uses_eight_fold_denominator(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "F1").mkdir(parents=True)
            (root / "F1" / "staged_backtest.json").write_text(
                json.dumps(self._payload("F1"), ensure_ascii=False), encoding="utf-8")
            with mock.patch("builtins.print"):
                sps._print_summary(str(root))
            summary = json.loads(
                (root / "staged_summary.json").read_text(encoding="utf-8"))
        self.assertEqual(summary["missing_folds"], list(ACCEPTANCE_FOLD_NAMES[1:]))
        self.assertEqual(len(summary["missing_folds"]), 7)


class TestProtectedEvidenceRoots(unittest.TestCase):
    """P4 收紧：只读证据根（含任意子目录）fail-closed。"""

    PROTECTED = (
        "logs/walkforward_v2_halfyear",
        "logs/walkforward_v2_halfyear_7thr",
        "logs/walkforward_v2_halfyear_ledger",
        "logs/walkforward_v2_halfyear_taxstress",
        "logs/walkforward_v2_halfyear_boardcap3",
    )

    def test_new_out_root_is_not_any_protected_root(self):
        out_root = sps.default_out_root("v2", "half_year")
        self.assertEqual(out_root, "logs/walkforward_v2_halfyear_staged")
        for protected in self.PROTECTED:
            self.assertNotEqual(os.path.normcase(str(Path(out_root).resolve())),
                                os.path.normcase(str(Path(protected).resolve())))
            self.assertIsNone(sps.protected_root_of(out_root))

    def _assert_rejected(self, root: str, expected_hit: str) -> None:
        with self.assertRaises(ValueError) as ctx:
            sps._assert_fold_set_root("v2", root, "half_year")
        message = str(ctx.exception)
        self.assertIn("拒绝写入", message)
        self.assertIn("只读证据根", message)
        self.assertIn("logs/walkforward_v2_halfyear_staged", message)
        self.assertIn(expected_hit, message)

    def test_half_year_root_rejected(self):
        self._assert_rejected("logs/walkforward_v2_halfyear",
                              "logs/walkforward_v2_halfyear")

    def test_7thr_root_rejected(self):
        self._assert_rejected("logs/walkforward_v2_halfyear_7thr",
                              "logs/walkforward_v2_halfyear_7thr")

    def test_ledger_root_rejected(self):
        self._assert_rejected("logs/walkforward_v2_halfyear_ledger",
                              "logs/walkforward_v2_halfyear_ledger")

    def test_taxstress_root_rejected(self):
        self._assert_rejected("logs/walkforward_v2_halfyear_taxstress",
                              "logs/walkforward_v2_halfyear_taxstress")

    def test_boardcap3_root_rejected(self):
        self._assert_rejected("logs/walkforward_v2_halfyear_boardcap3",
                              "logs/walkforward_v2_halfyear_boardcap3")

    def test_subdir_of_half_year_root_rejected(self):
        self._assert_rejected("logs/walkforward_v2_halfyear/F1",
                              "logs/walkforward_v2_halfyear")

    def test_subdir_of_7thr_root_rejected(self):
        self._assert_rejected("logs/walkforward_v2_halfyear_7thr/F3",
                              "logs/walkforward_v2_halfyear_7thr")

    def test_staged_root_allowed(self):
        sps._assert_fold_set_root("v2", "logs/walkforward_v2_halfyear_staged", "half_year")
        self.assertIsNone(sps.protected_root_of("logs/walkforward_v2_halfyear_staged"))

    def test_staged_subdir_allowed(self):
        sps._assert_fold_set_root(
            "v2", "logs/walkforward_v2_halfyear_staged/F1", "half_year")
        self.assertIsNone(
            sps.protected_root_of("logs/walkforward_v2_halfyear_staged/F1"))

    def test_protected_root_of_exact_sibling(self):
        # 精确命中各自根（不能因字符串前缀把 _7thr 并进 halfyear）。
        self.assertEqual(
            sps.protected_root_of("logs/walkforward_v2_halfyear_7thr"),
            "logs/walkforward_v2_halfyear_7thr")
        self.assertEqual(
            sps.protected_root_of("logs/walkforward_v2_halfyear_7thr/F3"),
            "logs/walkforward_v2_halfyear_7thr")
        self.assertEqual(
            sps.protected_root_of("logs/walkforward_v2_halfyear"),
            "logs/walkforward_v2_halfyear")
        self.assertIsNone(sps.protected_root_of("logs/walkforward_v2"))

    def test_sibling_prefix_not_confused(self):
        # `_staged` 与 `_7thr` 都是 `walkforward_v2_halfyear` 的字符串前缀延伸，
        # 必须按祖先关系判定，不能把新根当成受保护根。
        self.assertTrue(os.path.normcase("logs/walkforward_v2_halfyear_staged").startswith(
            os.path.normcase("logs/walkforward_v2_halfyear")))
        self.assertIsNone(sps.protected_root_of("logs/walkforward_v2_halfyear_staged"))
        self.assertEqual(
            sps.protected_root_of("logs/walkforward_v2_halfyear_7thr/F3"),
            "logs/walkforward_v2_halfyear_7thr")


class TestHalfYearWhitelist(unittest.TestCase):
    """v2 + half_year 的产物根白名单（deny-by-default）：非白名单根一律拒绝。"""

    def _assert_rejected(self, root: str) -> None:
        with self.assertRaises(ValueError) as ctx:
            sps._assert_not_protected_root("v2", root, "half_year")
        message = str(ctx.exception)
        self.assertIn("不在白名单根", message)
        self.assertIn("logs/walkforward_v2_halfyear_staged", message)
        self.assertIn(root, message)

    def test_future_sibling_newexp_rejected(self):
        self._assert_rejected("logs/walkforward_v2_halfyear_newexp")

    def test_future_sibling_staged2_rejected(self):
        self._assert_rejected("logs/walkforward_v2_halfyear_staged2")

    def test_staged_root_allowed_by_whitelist(self):
        sps._assert_not_protected_root(
            "v2", "logs/walkforward_v2_halfyear_staged", "half_year")

    def test_staged_subdir_allowed_by_whitelist(self):
        sps._assert_not_protected_root(
            "v2", "logs/walkforward_v2_halfyear_staged/F1", "half_year")

    def test_blacklisted_roots_still_rejected(self):
        for root in sps.PROTECTED_OUTPUT_ROOTS:
            with self.assertRaises(ValueError) as ctx:
                sps._assert_not_protected_root("v2", root, "half_year")
            self.assertIn("只读证据根", str(ctx.exception))
            self.assertIn(root, str(ctx.exception))

    def test_whitelist_scoped_to_v2_half_year_only(self):
        # 白名单只在 v2+half_year 生效；d0 / v2+expanding 不被它误拦。
        sps._assert_not_protected_root("d0", "logs/walkforward", "expanding")
        sps._assert_not_protected_root("v2", "logs/walkforward_v2", "expanding")


class TestV2LabelMode(unittest.TestCase):
    """v2 折集要求 excess 标签口径；d0 保持既有 absolute 缺省（零漂移）。"""

    def _meta_dir(self, root: Path, meta: dict) -> Path:
        fold_dir = root / "F1"
        fold_dir.mkdir(parents=True, exist_ok=True)
        (fold_dir / "preds_meta.json").write_text(
            json.dumps(meta, ensure_ascii=False), encoding="utf-8")
        return fold_dir / "preds.npz"

    def test_v2_missing_label_mode_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            npz = self._meta_dir(Path(tmp), {"fold": "F1"})
            with self.assertRaises(ValueError) as ctx:
                sps._horizon_status(sps.resolve_fold("F1", "v2", "half_year"), npz,
                                    npz.parent / "best_model.pth", False, fold_set="v2")
            self.assertIn("label_mode='excess'", str(ctx.exception))
            self.assertIn("缺该字段", str(ctx.exception))

    def test_v2_absolute_label_mode_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            npz = self._meta_dir(Path(tmp), {"fold": "F1", "label_mode": "absolute"})
            with self.assertRaises(ValueError) as ctx:
                sps._horizon_status(sps.resolve_fold("F1", "v2", "half_year"), npz,
                                    npz.parent / "best_model.pth", False, fold_set="v2")
            self.assertIn("label_mode='excess'", str(ctx.exception))
            self.assertIn("absolute", str(ctx.exception))

    def test_v2_excess_label_mode_accepted(self):
        with tempfile.TemporaryDirectory() as tmp:
            npz = self._meta_dir(Path(tmp), {"fold": "F1", "label_mode": "excess"})
            status = sps._horizon_status(
                sps.resolve_fold("F1", "v2", "half_year"), npz,
                npz.parent / "best_model.pth", False, fold_set="v2")
        self.assertEqual(status["label_mode"], "excess")
        self.assertFalse(status["verified"])

    def test_d0_default_path_not_asserted(self):
        # d0 缺 label_mode 时保持既有 absolute 缺省，不因 v2 断言抛错。
        with tempfile.TemporaryDirectory() as tmp:
            npz = self._meta_dir(Path(tmp), {"fold": "F1"})
            status = sps._horizon_status(sps.resolve_fold("F1"), npz,
                                         npz.parent / "best_model.pth", False)
        self.assertEqual(status["label_mode"], "absolute")
        self.assertFalse(status["verified"])


if __name__ == "__main__":
    unittest.main()
