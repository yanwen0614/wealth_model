"""分批网格脚本折集/协议参数化单测（P1–P6；纯函数 + 临时目录，不读 parquet、不写 logs）。"""

from __future__ import annotations

import hashlib
import json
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
            sps.default_out_root("v2", "half_year"), "logs/walkforward_v2_halfyear")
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


if __name__ == "__main__":
    unittest.main()
