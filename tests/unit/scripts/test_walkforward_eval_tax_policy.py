"""``walkforward_eval`` 股息税开关的单测（纯 mock / 无 IO，不读数据、不训练）。

覆盖：
- CLI 默认 ``pretax``、显式 ``cash_dividend_20pct_stress`` 与非法值被 argparse 拒绝；
- ``build_fold_execution_context`` 在构造任何数据前就拒绝非法税务口径；
- ``_run_fold_backtest`` 把上下文的税务口径原样透传给 ``run_cnn_backtest``；
- 默认上下文的税务口径是 ``pretax``（回归保护：历史结果逐位不变的前提）。
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from scripts.research.walkforward_eval import (
    DEFAULT_DIVIDEND_TAX_POLICY,
    DIVIDEND_TAX_POLICIES,
    FoldExecutionContext,
    _artifact_dividend_tax_policy,
    _assert_tax_policy_writable,
    _build_parser,
    _run_fold_backtest,
    build_fold_execution_context,
)


class TestCliDefaults(unittest.TestCase):
    def test_default_is_pretax(self):
        args = _build_parser().parse_args(["--fold", "F1", "--backtest"])
        self.assertEqual(args.dividend_tax_policy, "pretax")
        self.assertEqual(DEFAULT_DIVIDEND_TAX_POLICY, "pretax")
        self.assertEqual(DIVIDEND_TAX_POLICIES,
                         ("pretax", "cash_dividend_20pct_stress"))

    def test_explicit_stress_policy(self):
        args = _build_parser().parse_args(
            ["--fold", "F1", "--backtest",
             "--dividend-tax-policy", "cash_dividend_20pct_stress"])
        self.assertEqual(args.dividend_tax_policy, "cash_dividend_20pct_stress")

    def test_unknown_policy_rejected(self):
        with self.assertRaises(SystemExit):
            _build_parser().parse_args(
                ["--fold", "F1", "--backtest", "--dividend-tax-policy", "actual_tax"])


class TestBuildContextValidation(unittest.TestCase):
    def test_invalid_policy_rejected_before_any_io(self):
        # 校验在读取 cache/磁盘之前完成，故空 cache 也足以触发。
        with self.assertRaises(ValueError):
            build_fold_execution_context(
                {}, fold_name="F1", index_dates=[], raw_market_dir="raw",
                status_db="db", dividend_tax_policy="actual_tax")

    def test_default_argument_is_pretax(self):
        import inspect

        default = inspect.signature(build_fold_execution_context).parameters[
            "dividend_tax_policy"].default
        self.assertEqual(default, "pretax")


class TestRunFoldBacktestForwarding(unittest.TestCase):
    def _context(self, policy: str) -> FoldExecutionContext:
        return FoldExecutionContext(
            calendar=("2021-01-01",), evaluation_end=None,
            execution_config=object(), states=object(), actions=object(),
            period_id="F1", diagnostics={}, dividend_tax_policy=policy)

    def _call(self, policy: str):
        with mock.patch("scripts.research.walkforward_eval.run_cnn_backtest") as fake:
            fake.return_value = "OUTCOME"
            _run_fold_backtest(
                {"codes": []}, parquet="p.parquet", mode="target",
                context=self._context(policy), raw_market_dir="raw",
                fee_mode="historical")
        return fake

    def test_pretax_forwarded(self):
        fake = self._call("pretax")
        self.assertEqual(
            fake.call_args.kwargs["corporate_action_tax_policy"], "pretax")

    def test_stress_forwarded(self):
        fake = self._call("cash_dividend_20pct_stress")
        self.assertEqual(
            fake.call_args.kwargs["corporate_action_tax_policy"],
            "cash_dividend_20pct_stress")

    def test_default_dataclass_policy_is_pretax(self):
        context = FoldExecutionContext(
            calendar=("2021-01-01",), evaluation_end=None,
            execution_config=object(), states=object(), actions=object(),
            period_id="F1", diagnostics={})
        self.assertEqual(context.dividend_tax_policy, "pretax")


class TestWriteGuard(unittest.TestCase):
    """税务口径写入保护：非默认口径不得写默认根、不得覆写异税既有产物。"""

    def _write(self, path: Path, policy: str | None) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"fold": {"name": "F1"}}
        if policy is not None:
            payload["dividend_tax_policy"] = policy
        path.write_text(json.dumps(payload), encoding="utf-8")
        return path

    def test_missing_field_means_pretax(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = self._write(Path(tmp) / "F1" / "backtest.json", None)
            self.assertEqual(_artifact_dividend_tax_policy(path), "pretax")

    def test_stress_rejected_on_default_root(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "walkforward_v2_halfyear"
            fold = root / "F1"
            with self.assertRaises(ValueError):
                _assert_tax_policy_writable(
                    root, fold, fold / "backtest.json",
                    "cash_dividend_20pct_stress", default_root=root)

    def test_pretax_allowed_on_default_root(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "walkforward_v2_halfyear"
            fold = root / "F1"
            _assert_tax_policy_writable(
                root, fold, fold / "backtest.json", "pretax", default_root=root)

    def test_stress_allowed_on_independent_root(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "tax_probe"
            fold = root / "F1"
            _assert_tax_policy_writable(
                root, fold, fold / "backtest.json",
                "cash_dividend_20pct_stress", default_root=Path(tmp) / "other")

    def test_overwrite_with_different_policy_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "tax_probe"
            fold = root / "F1"
            artifact = self._write(fold / "backtest.json", "pretax")
            with self.assertRaises(ValueError):
                _assert_tax_policy_writable(
                    root, fold, artifact, "cash_dividend_20pct_stress",
                    default_root=Path(tmp) / "other")

    def test_overwrite_with_same_policy_allowed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "tax_probe"
            fold = root / "F1"
            artifact = self._write(fold / "backtest.json", "cash_dividend_20pct_stress")
            _assert_tax_policy_writable(
                root, fold, artifact, "cash_dividend_20pct_stress",
                default_root=Path(tmp) / "other")


if __name__ == "__main__":
    unittest.main()
