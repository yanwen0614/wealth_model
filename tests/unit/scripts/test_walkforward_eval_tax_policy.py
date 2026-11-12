"""``walkforward_eval`` 股息税开关的单测（纯 mock / 无 IO，不读数据、不训练）。

覆盖：
- CLI 默认 ``pretax``、显式 ``cash_dividend_20pct_stress`` 与非法值被 argparse 拒绝；
- ``build_fold_execution_context`` 在构造任何数据前就拒绝非法税务口径；
- ``_run_fold_backtest`` 把上下文的税务口径原样透传给 ``run_cnn_backtest``；
- 默认上下文的税务口径是 ``pretax``（回归保护：历史结果逐位不变的前提）；
- ``backtest_fold`` 的 ``price_basis`` × ``dividend_tax_policy`` 组合校验：
  adjusted 链路无执行上下文，非默认税务口径必须早拒绝（不得虚假声明）。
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
    backtest_fold,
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

    def test_stress_requires_corporate_actions(self):
        # 关公司行动账务后没有现金分红应收可预扣，stress 会静默退化为 pretax 却仍被
        # 声明；必须在读取 cache/构造日历之前拒绝（空 cache 足以触发）。
        with self.assertRaises(ValueError) as ctx:
            build_fold_execution_context(
                {}, fold_name="F1", index_dates=[], raw_market_dir="raw",
                status_db="db", corporate_actions=False,
                dividend_tax_policy="cash_dividend_20pct_stress")
        self.assertIn("corporate_actions=True", str(ctx.exception))

    def test_pretax_allows_corporate_actions_disabled(self):
        # 默认口径零漂移：该组合不得被新检查拦下，应继续走到 cache 读取（空 cache
        # 报 KeyError，不是税务口径错误）。
        with self.assertRaises(KeyError) as ctx:
            build_fold_execution_context(
                {}, fold_name="F1", index_dates=[], raw_market_dir="raw",
                status_db="db", corporate_actions=False,
                dividend_tax_policy="pretax")
        self.assertNotIn("corporate_actions", str(ctx.exception))
        self.assertNotIn("dividend_tax_policy", str(ctx.exception))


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
                    root, fold / "backtest.json",
                    "cash_dividend_20pct_stress", default_root=root)

    def test_pretax_allowed_on_default_root(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "walkforward_v2_halfyear"
            fold = root / "F1"
            _assert_tax_policy_writable(
                root, fold / "backtest.json", "pretax", default_root=root)

    def test_stress_allowed_on_independent_root(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "tax_probe"
            fold = root / "F1"
            _assert_tax_policy_writable(
                root, fold / "backtest.json",
                "cash_dividend_20pct_stress", default_root=Path(tmp) / "other")

    def test_overwrite_with_different_policy_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "tax_probe"
            fold = root / "F1"
            artifact = self._write(fold / "backtest.json", "pretax")
            with self.assertRaises(ValueError):
                _assert_tax_policy_writable(
                    root, artifact, "cash_dividend_20pct_stress",
                    default_root=Path(tmp) / "other")

    def test_overwrite_with_same_policy_allowed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "tax_probe"
            fold = root / "F1"
            artifact = self._write(fold / "backtest.json", "cash_dividend_20pct_stress")
            _assert_tax_policy_writable(
                root, artifact, "cash_dividend_20pct_stress",
                default_root=Path(tmp) / "other")


class TestPriceBasisTaxPolicyCombination(unittest.TestCase):
    """adjusted 链路无执行上下文（``context=None``），非默认税务口径必须早拒绝。

    引擎在 ``context is None`` 时不接收 ``corporate_action_tax_policy``，会按
    ``pretax`` 执行；若接受请求值，``backtest.json`` 会记录一个从未生效的口径。
    """

    STRESS = "cash_dividend_20pct_stress"

    def _call(self, tmp: str, *, price_basis: str, policy: str, preds: str | None = None):
        return backtest_fold(
            "F1", preds_path=preds or str(Path(tmp) / "no_such.npz"),
            out_root=str(Path(tmp) / "out"), price_basis=price_basis,
            dividend_tax_policy=policy, fold_set="v2", train_protocol="expanding")

    def test_adjusted_with_stress_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError) as ctx:
                self._call(tmp, price_basis="adjusted", policy=self.STRESS)
            message = str(ctx.exception)
        self.assertIn("只在 price_basis='raw' 下生效", message)
        self.assertIn("context=None", message)

    def test_rejection_precedes_any_write_or_load(self):
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(Path, "mkdir") as mkdir_mock, \
                    mock.patch("scripts.research.walkforward_eval.load_preds") as load_mock:
                with self.assertRaises(ValueError) as ctx:
                    self._call(tmp, price_basis="adjusted", policy=self.STRESS)
                mkdir_mock.assert_not_called()
                load_mock.assert_not_called()
            self.assertFalse((Path(tmp) / "out").exists())
        self.assertIn("dividend_tax_policy=", str(ctx.exception))

    def test_adjusted_with_pretax_not_rejected(self):
        # 历史 adjusted 路径必须仍可用：越过组合校验后因缺 preds 失败。
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError):
                self._call(tmp, price_basis="adjusted", policy="pretax")

    def test_raw_with_stress_not_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError):
                self._call(tmp, price_basis="raw", policy=self.STRESS)

    def test_raw_with_pretax_not_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError):
                self._call(tmp, price_basis="raw", policy="pretax")


if __name__ == "__main__":
    unittest.main()
