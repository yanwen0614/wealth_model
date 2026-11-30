"""``walkforward_eval`` 股息税开关的单测（纯 mock / 无 IO，不读数据、不训练）。

覆盖：
- CLI 默认 ``None``（--summary 下「不断言」；--backtest 下归一化为 ``pretax``）、
  显式 ``cash_dividend_20pct_stress`` 与非法值被 argparse 拒绝；
- ``build_fold_execution_context`` 在构造任何数据前就拒绝非法税务口径；
- ``_run_fold_backtest`` 把上下文的税务口径原样透传给 ``run_cnn_backtest``；
- 默认上下文的税务口径是 ``pretax``（回归保护：历史结果逐位不变的前提）；
- ``backtest_fold`` 的 ``price_basis`` × ``dividend_tax_policy`` 组合校验：
  adjusted 链路无执行上下文，非默认税务口径必须早拒绝（不得虚假声明）；
- ``summarize`` 的税口径来源一致性（混折/断言不符/缺字段回退默认）与
  ``_assert_tax_policy_writable`` 的根内混折保护；
- ``main`` 的 ``--summary`` 分支把税口径传给 ``summarize``（不再静默无效）；
  非默认口径覆盖 ``tax_note``，默认口径文本逐字不变。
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
    summarize,
)

STRESS = "cash_dividend_20pct_stress"


class TestCliDefaults(unittest.TestCase):
    def test_parser_default_is_none_for_summary_semantics(self):
        # 参数默认 None：``--summary`` 才能区分「未传」与「显式 pretax」。
        args = _build_parser().parse_args(["--fold", "F1", "--backtest"])
        self.assertIsNone(args.dividend_tax_policy)
        self.assertIsNone(_build_parser().parse_args(["--summary"]).dividend_tax_policy)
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


class TestSummaryTaxPolicyIdentity(unittest.TestCase):
    """``summarize`` 的税口径来源一致性与身份字段。"""

    _NAMES = ("F1", "F2")

    def _payload(self, name: str, *, top: str | None = None,
                 status: str | None = None) -> dict:
        from scripts.research.walkforward_folds_v2 import get_fold_v2

        row = {"target_size": 100, "sell_buffer": 500, "excess": 0.05, "top_n": None}
        rolling = {"top_n": 10, "excess": 0.05, "target_size": None, "sell_buffer": None}
        primary = {"annualized_return": 0.1, "total_return": 0.1, "excess": 0.05,
                   "peak_holdings": 10}
        payload = {
            "fold_set": "v2", "fold": get_fold_v2(name).as_dict(),
            "primary": {"target": dict(primary), "rolling": dict(primary)},
            "benchmark": {"declared": {"n_periods": 120, "annual": 0.01},
                          "actual": {"n_periods": 120, "annual": 0.01}},
            "grid": {"target": [row], "rolling": [rolling]},
        }
        if top is not None:
            payload["dividend_tax_policy"] = top
        if status is not None:
            payload["execution"] = {"actions": {"dividend_tax_status": status}}
        return payload

    def _write(self, root: Path, name: str, payload: dict) -> None:
        (root / name).mkdir(parents=True, exist_ok=True)
        (root / name / "backtest.json").write_text(
            json.dumps(payload), encoding="utf-8")

    def test_mixed_root_raises_and_names_both_folds(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._write(root, "F1", self._payload("F1", top="pretax"))
            self._write(root, "F2", self._payload("F2", top=STRESS))
            with self.assertRaises(ValueError) as ctx:
                summarize(str(root), fold_set="v2")
            message = str(ctx.exception)
        self.assertIn("F1", message)
        self.assertIn("F2", message)
        self.assertIn("pretax", message)
        self.assertIn(STRESS, message)
        self.assertIn("不一致", message)

    def test_explicit_assertion_mismatch_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._write(root, "F1", self._payload("F1", top="pretax"))
            self._write(root, "F2", self._payload("F2", top="pretax"))
            with self.assertRaises(ValueError) as ctx:
                summarize(str(root), fold_set="v2", dividend_tax_policy=STRESS)
            message = str(ctx.exception)
        self.assertIn(STRESS, message)
        self.assertIn("pretax", message)

    def test_explicit_assertion_match_passes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._write(root, "F1", self._payload("F1", top=STRESS))
            self._write(root, "F2", self._payload("F2", top=STRESS))
            summary = summarize(str(root), fold_set="v2", dividend_tax_policy=STRESS)
        self.assertEqual(summary["dividend_tax_policy"], STRESS)
        self.assertEqual(summary["dividend_tax_policy_source"], "fold_artifacts")

    def test_missing_tax_fields_default_to_pretax_and_are_recorded(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # 完全无税字段（旧产物）→ 按默认 pretax 处理并记入 assumed 清单。
            self._write(root, "F1", self._payload("F1"))
            self._write(root, "F2", self._payload("F2", status="pretax"))
            summary = summarize(str(root), fold_set="v2")
        self.assertEqual(summary["dividend_tax_policy"], "pretax")
        self.assertEqual(summary["dividend_tax_policy_source"], "fold_artifacts")
        self.assertEqual(summary["dividend_tax_policy_assumed_default_folds"], ["F1"])
        self.assertEqual(summary["dividend_tax_policy_per_fold"],
                         {"F1": "pretax", "F2": "pretax"})

    def test_all_missing_tax_fields_reports_default_assumed_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._write(root, "F1", self._payload("F1"))
            self._write(root, "F2", self._payload("F2"))
            summary = summarize(str(root), fold_set="v2")
        self.assertEqual(summary["dividend_tax_policy"], "pretax")
        self.assertEqual(summary["dividend_tax_policy_source"], "default_assumed")
        self.assertEqual(sorted(summary["dividend_tax_policy_assumed_default_folds"]),
                         ["F1", "F2"])

    def test_self_contradictory_fold_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._write(root, "F1", self._payload("F1", top="pretax", status=STRESS))
            self._write(root, "F2", self._payload("F2", top="pretax"))
            with self.assertRaises(ValueError) as ctx:
                summarize(str(root), fold_set="v2")
        self.assertIn("自相矛盾", str(ctx.exception))

    def test_all_pretax_source_is_fold_artifacts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._write(root, "F1", self._payload("F1", status="pretax"))
            self._write(root, "F2", self._payload("F2", top="pretax"))
            summary = summarize(str(root), fold_set="v2")
        self.assertEqual(summary["dividend_tax_policy"], "pretax")
        self.assertEqual(summary["dividend_tax_policy_source"], "fold_artifacts")
        self.assertEqual(summary["dividend_tax_policy_assumed_default_folds"], [])


class TestRootMixedFoldGuard(unittest.TestCase):
    """``_assert_tax_policy_writable`` 扫描整个 out_root 的折口径。"""

    def _write(self, root: Path, name: str, policy: str | None) -> Path:
        path = root / name / "backtest.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"fold": {"name": name}}
        if policy is not None:
            payload["dividend_tax_policy"] = policy
        path.write_text(json.dumps(payload), encoding="utf-8")
        return path

    def test_existing_pretax_fold_blocks_stress_request(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "custom"
            self._write(root, "F1", "pretax")
            with self.assertRaises(ValueError) as ctx:
                _assert_tax_policy_writable(
                    root, root / "F2" / "backtest.json", STRESS,
                    default_root=Path(tmp) / "other")
            message = str(ctx.exception)
        self.assertIn("F1", message)
        self.assertIn("pretax", message)
        self.assertIn(STRESS, message)

    def test_existing_pretax_fold_allows_pretax_rerun(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "custom"
            self._write(root, "F1", "pretax")
            # 同口径重跑自身不得被误拦。
            _assert_tax_policy_writable(
                root, root / "F2" / "backtest.json", "pretax",
                default_root=Path(tmp) / "other")

    def test_existing_stress_fold_blocks_pretax_request(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "custom"
            self._write(root, "F1", STRESS)
            with self.assertRaises(ValueError):
                _assert_tax_policy_writable(
                    root, root / "F2" / "backtest.json", "pretax",
                    default_root=Path(tmp) / "other")

    def test_empty_root_and_summary_only_root_are_allowed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "custom"
            root.mkdir()
            (root / "summary.json").write_text("{}", encoding="utf-8")
            _assert_tax_policy_writable(
                root, root / "F1" / "backtest.json", STRESS,
                default_root=Path(tmp) / "other")

    def test_pretax_artifact_without_field_counts_as_pretax(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "custom"
            self._write(root, "F1", None)  # 旧产物：无税字段 = pretax
            _assert_tax_policy_writable(
                root, root / "F2" / "backtest.json", "pretax",
                default_root=Path(tmp) / "other")

    def test_artifact_only_reading_falls_back_to_default(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "F1" / "backtest.json"
            path.parent.mkdir()
            path.write_text(json.dumps({"execution": {"actions": {}}}), encoding="utf-8")
            self.assertEqual(_artifact_dividend_tax_policy(path), "pretax")


class TestSummaryCliWiring(unittest.TestCase):
    """``main`` 的 ``--summary`` 分支必须把税口径传给 ``summarize``。"""

    def test_summary_without_flag_passes_none(self):
        with mock.patch(
                "scripts.research.walkforward_eval.summarize",
                return_value={"ok": True}) as fake:
            rc = __import__(
                "scripts.research.walkforward_eval", fromlist=["main"]
            ).main(["--summary", "--fold-set", "v2", "--out-root", "tmp/none"])
        self.assertEqual(rc, 0)
        self.assertIn("dividend_tax_policy", fake.call_args.kwargs)
        self.assertIsNone(fake.call_args.kwargs["dividend_tax_policy"])

    def test_summary_with_flag_passes_value(self):
        with mock.patch(
                "scripts.research.walkforward_eval.summarize",
                return_value={"ok": True}) as fake:
            rc = __import__(
                "scripts.research.walkforward_eval", fromlist=["main"]
            ).main(["--summary", "--fold-set", "v2", "--out-root", "tmp/x",
                    "--dividend-tax-policy", STRESS])
        self.assertEqual(rc, 0)
        self.assertEqual(fake.call_args.kwargs["dividend_tax_policy"], STRESS)

    def test_backtest_without_flag_normalizes_to_pretax(self):
        with mock.patch(
                "scripts.research.walkforward_eval.backtest_fold",
                side_effect=SystemExit(0)) as fake:
            with self.assertRaises(SystemExit):
                __import__(
                    "scripts.research.walkforward_eval", fromlist=["main"]
                ).main(["--fold", "F1", "--backtest", "--preds", "no_such.npz"])
        self.assertEqual(
            fake.call_args.kwargs["dividend_tax_policy"], DEFAULT_DIVIDEND_TAX_POLICY)

    def test_backtest_with_flag_forwards_value(self):
        with mock.patch(
                "scripts.research.walkforward_eval.backtest_fold",
                side_effect=SystemExit(0)) as fake:
            with self.assertRaises(SystemExit):
                __import__(
                    "scripts.research.walkforward_eval", fromlist=["main"]
                ).main(["--fold", "F1", "--backtest", "--preds", "no_such.npz",
                        "--dividend-tax-policy", STRESS])
        self.assertEqual(fake.call_args.kwargs["dividend_tax_policy"], STRESS)


class TestTaxNoteOverride(unittest.TestCase):
    """非默认口径必须覆盖 ``tax_note``；默认口径文本逐字不变。"""

    class _Bundle:
        def __init__(self):
            self.diagnostics = {
                "dividend_tax_status": "pretax",
                "tax_note": (
                    "现金分红按税前总额入账；持股 >1 年免税、1 月–1 年 10%、<1 月 20% "
                    "的差别化个税未实现，故「原始价 + 历史交易费用」不等于完整税后结果"),
                "corporate_action_tax": "pretax（红利税缺口未计，见审计 D7）",
            }
            self.roster = None
            self.provider = object()
            self.ex_references = {}

    class _States:
        stats: dict = {}

        def __init__(self, *args, **kwargs):
            pass

        def diagnose(self, *, calendar):
            return {"states_gate": {"state_coverage": None,
                                    "st_verification": "unverifiable",
                                    "formal_acceptance": "unknown"}}

    def _context(self, policy: str) -> FoldExecutionContext:
        from datetime import date

        with mock.patch("scripts.research.walkforward_eval.load_action_bundle",
                        return_value=self._Bundle()), \
                mock.patch("scripts.research.walkforward_eval.RawExecutionStateLookup",
                           self._States), \
                mock.patch("scripts.research.walkforward_eval.build_execution_calendar",
                           return_value=(date(2021, 1, 1), date(2021, 1, 5))), \
                mock.patch("scripts.research.walkforward_eval.TERMINAL_BUFFER_DAYS", 0):
            return build_fold_execution_context(
                {"dates": ["2021-01-04"], "codes": ["000001.SZ"]},
                fold_name="F1", index_dates=[], raw_market_dir="raw",
                status_db="db", dividend_tax_policy=policy)

    def test_default_pretax_note_is_untouched(self):
        context = self._context("pretax")
        self.assertEqual(context.diagnostics["actions"]["tax_note"], (
            "现金分红按税前总额入账；持股 >1 年免税、1 月–1 年 10%、<1 月 20% "
            "的差别化个税未实现，故「原始价 + 历史交易费用」不等于完整税后结果"))
        self.assertNotIn("dividend_tax_policy", context.diagnostics)

    def test_stress_overrides_tax_note(self):
        context = self._context(STRESS)
        note = context.diagnostics["actions"]["tax_note"]
        self.assertIn("按毛股息 20% 预扣", note)
        self.assertIn("不等于完整税后结果", note)
        self.assertNotIn("按税前总额入账", note)
        self.assertEqual(context.diagnostics["actions"]["dividend_tax_status"], STRESS)


if __name__ == "__main__":
    unittest.main()
