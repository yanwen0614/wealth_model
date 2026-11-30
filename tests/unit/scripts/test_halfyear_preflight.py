"""``scripts.research.halfyear_preflight`` 单测：只读预检的缺折/归零/半年窗行为。"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from scripts.research import halfyear_preflight as hp

_DAYS = 242


def _write_fold(root: Path, name: str, *, train_start: str = "2020-04-01",
                train_end: str = "2020-09-30", train_protocol: str | None = "half_year",
                annualized_return: float = 0.20, excess: float = 0.10,
                peak_holdings: int = 10, total_return: float = 0.10,
                benchmark_declared_annual: float = 0.10, periods: int = 121,
                stale_mark_count: int = 0, delisted_or_suspended_count: int = 0,
                account_semantics: dict | None = None,
                tax_policy: str | None = None,
                tax_status: str | None = None) -> None:
    payload: dict = {
        "fold": {"name": name, "train_start": train_start, "train_end": train_end},
        "primary": {
            "target": {
                "annualized_return": annualized_return,
                "excess": excess,
                "peak_holdings": peak_holdings,
                "total_return": total_return,
                "benchmark_declared_annual": benchmark_declared_annual,
                "periods": periods,
                "stale_mark_count": stale_mark_count,
                "delisted_or_suspended_count": delisted_or_suspended_count,
            }
        },
    }
    if train_protocol is not None:
        payload["train_protocol"] = train_protocol
    if tax_policy is not None:
        payload["dividend_tax_policy"] = tax_policy
    if tax_status is not None:
        payload["execution"] = {"actions": {"dividend_tax_status": tax_status}}
    if account_semantics is not None:
        payload["primary"]["target"]["account_semantics"] = account_semantics
    path = root / name / "backtest.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


class TestMissingFolds(unittest.TestCase):
    def test_missing_folds_never_claims_joint_pass(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # 三折全部账面通过，但缺折 → 不得给出通过结论。
            for name in ("F1", "F2", "F3"):
                _write_fold(root, name)
            report = hp.scan(root, expected_folds=("F1", "F2", "F3", "F4"),
                             train_protocol="half_year")
            self.assertEqual(report["missing_folds"], ["F4"])
            self.assertFalse(report["book_proxy_joint_ok"])
            self.assertIn("不可判定", report["joint_conclusion"])
            self.assertIn("WARNING", hp.format_report(report))
            self.assertIn("缺折", report["joint_conclusion"])

    def test_empty_root_reports_all_missing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            report = hp.scan(Path(tmp), expected_folds=("F1", "F2"),
                             train_protocol="half_year")
            self.assertEqual(report["missing_folds"], ["F1", "F2"])
            self.assertFalse(report["book_proxy_joint_ok"])
            # 乐观上界 = 已通过折 + 全部缺折（全通过），但仍不构成结论。
            self.assertEqual(report["optimistic_upper_bound"], "2/2")
            self.assertIn("不可判定", report["joint_conclusion"])


class TestStaleZeroSensitivity(unittest.TestCase):
    def test_zeroed_sensitivity_matches_manual_recompute(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # 账面：total +16.9850%，stale 持仓 114,240 元 / nav_baseline 1,000,000。
            total_return = 0.169850186976
            periods = 122
            annual = (1.0 + total_return) ** (_DAYS / periods) - 1.0
            bench_annual = 0.246361
            _write_fold(
                root, "F8", annualized_return=annual,
                excess=annual - bench_annual, total_return=total_return,
                benchmark_declared_annual=bench_annual, periods=periods,
                stale_mark_count=1, delisted_or_suspended_count=1,
                account_semantics={
                    "nav_baseline": 1_000_000.0,
                    "stale_marks": [{"code": "002089.SZ", "market_value": 114_240.0}],
                })
            report = hp.scan(root, expected_folds=("F8",), train_protocol="half_year")
            item = report["folds"][0]
            self.assertTrue(item["book_pass"])
            self.assertEqual(item["stale_detail"], "ok")

            expected_total = total_return - 114_240.0 / 1_000_000.0
            expected_annual = (1.0 + expected_total) ** (_DAYS / periods) - 1.0
            self.assertAlmostEqual(item["zeroed_total_return"], expected_total, places=12)
            self.assertAlmostEqual(item["zeroed_annualized_return"], expected_annual, places=12)
            self.assertAlmostEqual(item["zeroed_excess"], expected_annual - bench_annual,
                                   places=12)
            # 归零后年化仍为正、超额转负 → #1 不翻、#2 翻转。
            self.assertTrue(item["zeroed_c1"])
            self.assertFalse(item["zeroed_c2"])
            self.assertFalse(item["zeroed_pass"])
            self.assertEqual(report["zero_sensitivity_pass_count"], 0)

    def test_stale_without_detail_is_unknown_not_zero(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_fold(root, "F8", stale_mark_count=1, delisted_or_suspended_count=1)
            report = hp.scan(root, expected_folds=("F8",), train_protocol="half_year")
            item = report["folds"][0]
            self.assertEqual(item["stale_detail"], "unknown")
            self.assertIsNone(item["zeroed_pass"])
            self.assertEqual(report["zero_sensitivity_unknown_folds"], ["F8"])
            self.assertIn("unknown", hp.format_report(report))

    def test_no_stale_keeps_zero_sensitivity_equal_to_book(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_fold(root, "F9", stale_mark_count=0, delisted_or_suspended_count=0)
            report = hp.scan(root, expected_folds=("F9",), train_protocol="half_year")
            item = report["folds"][0]
            # 无 stale 持仓 → 归零不改变数字，敏感性与账面一致。
            self.assertEqual(item["stale_detail"], "none")
            self.assertTrue(item["zeroed_c1"])
            self.assertTrue(item["zeroed_c2"])
            self.assertTrue(item["zeroed_pass"])
            self.assertEqual(report["zero_sensitivity_unknown_folds"], [])
            self.assertEqual(report["zero_sensitivity_pass_count"], 1)


class TestHalfYearWindowCheck(unittest.TestCase):
    def test_non_half_year_window_is_flagged(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # expanding 口径训练窗（2015-07-01 起）：不是半年，必须标记。
            _write_fold(root, "F1", train_start="2015-07-01", train_end="2020-03-31")
            report = hp.scan(root, expected_folds=("F1",), train_protocol="half_year")
            item = report["folds"][0]
            self.assertFalse(item["half_year_ok"])
            self.assertEqual(item["expected_train_start"], "2019-10-01")
            self.assertEqual(report["non_half_year_folds"], ["F1"])
            self.assertIn("非半年", hp.format_report(report))

    def test_half_year_window_passes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_fold(root, "F1", train_start="2019-10-01", train_end="2020-03-31")
            report = hp.scan(root, expected_folds=("F1",), train_protocol="half_year")
            self.assertTrue(report["folds"][0]["half_year_ok"])
            self.assertEqual(report["non_half_year_folds"], [])

    def test_protocol_mismatch_is_flagged(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_fold(root, "F1", train_protocol="expanding")
            report = hp.scan(root, expected_folds=("F1",), train_protocol="half_year")
            self.assertEqual(report["protocol_mismatch_folds"], ["F1"])
            self.assertIn(
                "[warning] F1: train_protocol='expanding' ≠ 请求 'half_year'",
                hp.format_report(report))


class TestReportShape(unittest.TestCase):
    def test_unknown_protocol_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                hp.scan(Path(tmp), train_protocol="nope")

    def test_scan_does_not_write_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_fold(root, "F1")
            before = sorted(p.name for p in root.rglob("*"))
            hp.scan(root, expected_folds=("F1",), train_protocol="half_year")
            after = sorted(p.name for p in root.rglob("*"))
            self.assertEqual(before, after)

    def test_main_exit_code_reflects_window_check(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_fold(root, "F1")
            self.assertEqual(hp.main(["--out-root", str(root), "--fold", "F1"]), 0)
            _write_fold(root, "F1", train_start="2015-07-01", train_end="2020-03-31")
            self.assertEqual(hp.main(["--out-root", str(root), "--fold", "F1"]), 1)


class TestTaxPolicyDisclosure(unittest.TestCase):
    """本工具只解释 pretax：非默认/未声明/混口径都必须显式披露，不静默当 pretax。"""

    def test_non_default_policy_is_disclosed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_fold(root, "F1", tax_policy="cash_dividend_20pct_stress")
            report = hp.scan(root, expected_folds=("F1",), train_protocol="half_year")
            self.assertEqual(report["non_default_tax_policy_folds"], ["F1"])
            self.assertIn("F1", " ".join(report["warnings"]))
            self.assertIn("非 pretax", hp.format_report(report))

    def test_undeclared_policy_is_not_silently_pretax(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_fold(root, "F1")  # 无税字段
            report = hp.scan(root, expected_folds=("F1",), train_protocol="half_year")
            self.assertEqual(report["undeclared_tax_policy_folds"], ["F1"])
            self.assertIsNone(report["dividend_tax_policy_declared"]["F1"])
            self.assertIn("未声明税务口径折: ['F1']", hp.format_report(report))

    def test_mixed_policy_blocks_joint_conclusion(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_fold(root, "F1", tax_policy="pretax")
            _write_fold(root, "F2", tax_policy="cash_dividend_20pct_stress")
            report = hp.scan(root, expected_folds=("F1", "F2"),
                             train_protocol="half_year")
            self.assertTrue(report["tax_policy_mixed"])
            self.assertFalse(report["book_proxy_joint_ok"])
            self.assertIn("税务口径不一致", report["joint_conclusion"])

    def test_uniform_pretax_is_clean(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_fold(root, "F1", tax_policy="pretax")
            _write_fold(root, "F2", tax_policy="pretax")
            report = hp.scan(root, expected_folds=("F1", "F2"),
                             train_protocol="half_year")
            self.assertFalse(report["tax_policy_mixed"])
            self.assertEqual(report["non_default_tax_policy_folds"], [])
            self.assertEqual(report["undeclared_tax_policy_folds"], [])

    def test_self_contradictory_policy_is_flagged(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_fold(root, "F1", tax_policy="pretax",
                        tax_status="cash_dividend_20pct_stress")
            report = hp.scan(root, expected_folds=("F1",), train_protocol="half_year")
            self.assertEqual(report["tax_policy_conflict_folds"], ["F1"])
            self.assertIn("自相矛盾", hp.format_report(report))


class TestUnknownTaxPolicy(unittest.TestCase):
    """口径取值未知时不可安全解释：必须阻断，不得当作已知口径汇总。"""

    def test_unknown_value_is_flagged_and_blocks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_fold(root, "F1", tax_policy="some_future_policy")
            report = hp.scan(root, expected_folds=("F1",), train_protocol="half_year")
            self.assertEqual(report["unknown_tax_policy_folds"], ["F1"])
            self.assertEqual(report["non_default_tax_policy_folds"], [])
            self.assertFalse(report["book_proxy_joint_ok"])
            self.assertTrue(report["blocking"])
            self.assertIn("不可判定", report["joint_conclusion"])
            self.assertIn("未知税口径", report["joint_conclusion"])

    def test_uniform_unknown_value_blocks_even_without_mixing(self) -> None:
        """十折都取同一未知值：不是「混口径」，但依然不可解释。"""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            names = tuple(f"F{i}" for i in range(1, 11))
            for name in names:
                _write_fold(root, name, tax_policy="some_future_policy")
            report = hp.scan(root, expected_folds=names, train_protocol="half_year")
            self.assertFalse(report["tax_policy_mixed"])
            self.assertEqual(list(report["unknown_tax_policy_folds"]), list(names))
            self.assertFalse(report["book_proxy_joint_ok"])
            self.assertIn("不可判定", report["joint_conclusion"])


class TestConflictBlocksJointConclusion(unittest.TestCase):
    """自相矛盾的折不得参与联合判定（巡检发现的漏洞 A）。"""

    _NAMES = tuple(f"F{i}" for i in range(1, 11))

    def test_conflict_fold_blocks_ten_of_ten_joint_pass(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in self._NAMES:
                if name == "F1":
                    _write_fold(root, name, tax_policy="pretax",
                                tax_status="cash_dividend_20pct_stress")
                else:
                    _write_fold(root, name, tax_policy="pretax")
            report = hp.scan(root, expected_folds=self._NAMES,
                             train_protocol="half_year")
            self.assertEqual(report["tax_policy_conflict_folds"], ["F1"])
            self.assertFalse(report["tax_policy_mixed"])
            self.assertEqual(report["book_pass_count"], 10)
            self.assertFalse(report["book_proxy_joint_ok"])
            self.assertTrue(report["blocking"])
            self.assertIn("不可判定", report["joint_conclusion"])
            self.assertIn("F1", report["joint_conclusion"])
            self.assertNotIn("达到 10/10", report["joint_conclusion"])

    def test_uniform_pretax_ten_folds_still_pass(self) -> None:
        """回归：全 pretax、全正收益时不得误伤。"""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in self._NAMES:
                _write_fold(root, name, tax_policy="pretax")
            report = hp.scan(root, expected_folds=self._NAMES,
                             train_protocol="half_year")
            self.assertEqual(report["tax_policy_conflict_folds"], [])
            self.assertEqual(report["unknown_tax_policy_folds"], [])
            self.assertFalse(report["blocking"])
            self.assertEqual(report["book_pass_count"], 10)
            self.assertTrue(report["book_proxy_joint_ok"])
            self.assertIn("达到 10/10", report["joint_conclusion"])

    def test_mixed_policy_still_blocks(self) -> None:
        """回归：折间口径不同（各自自洽）仍阻断。"""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in self._NAMES:
                policy = ("pretax" if name == "F1"
                          else "cash_dividend_20pct_stress")
                _write_fold(root, name, tax_policy=policy)
            report = hp.scan(root, expected_folds=self._NAMES,
                             train_protocol="half_year")
            self.assertTrue(report["tax_policy_mixed"])
            self.assertFalse(report["book_proxy_joint_ok"])
            self.assertIn("税务口径不一致", report["joint_conclusion"])

    def test_cli_exit_code_reflects_tax_blocking(self) -> None:
        """阻断即非零退出：只打印「不可判定」却退 0 会让调用方误判。"""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in self._NAMES:
                if name == "F1":
                    _write_fold(root, name, tax_policy="pretax",
                                tax_status="cash_dividend_20pct_stress")
                else:
                    _write_fold(root, name, tax_policy="pretax")
            exit_code = hp.main(["--out-root", str(root)])
            self.assertEqual(exit_code, 1)


if __name__ == "__main__":
    unittest.main()
