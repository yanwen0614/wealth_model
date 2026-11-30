"""判据 #8 单测（纯函数 + 临时目录 summary，不读数据、不训练）。

覆盖两个折集口径：
- ``d0``：冻结算法「跨折均值含本折」（``np.nanmean``），有效折数不作强制；
- ``v2``：留一法，要求有效折数等于预注册 10 折，Spearman 未定义的折单独披露。
"""

from __future__ import annotations

import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from scripts.research.walkforward_eval import (
    _cross_fold_mean_inclusive_spearman,
    _leave_one_out_spearman,
    summarize,
)

# 3 折 7 参数反例：含本折均值代理 Spearman = 0.500000，拼接口径 = 0.488095。
_COUNTEREXAMPLE = [
    [-0.1083, -0.5531, -0.6518, 0.5103, -0.4906, 1.3203, 0.4945],
    [-0.0675, 0.5182, -0.8453, 1.4005, 0.2575, 0.9786, -0.7014],
    [0.2680, 0.2777, 1.3508, 0.4721, 0.2364, -0.2593, -0.1042],
]

# target 网格的 7 个参数点（主参数 (100, 500) 必须在内）。
_GRID_KEYS = [
    (100, 500), (80, 500), (120, 500), (100, 200), (100, 0), (80, 200), (120, 200),
]


class TestCrossFoldMeanInclusiveSpearman(unittest.TestCase):
    def test_matches_self_inclusive_proxy(self):
        """D0 算法 = 含本折的跨折均值代理；3 折反例均值必须等于手算 0.500000。"""
        from data.labels import rank_ic

        values, meta = _cross_fold_mean_inclusive_spearman(_COUNTEREXAMPLE)
        arr = np.asarray(_COUNTEREXAMPLE, dtype=np.float64)
        expected = [rank_ic(arr[k], arr.mean(axis=0)) for k in range(arr.shape[0])]
        for k, want in enumerate(expected):
            self.assertAlmostEqual(values[k], want, places=12)
        self.assertAlmostEqual(float(np.mean(list(values.values()))), 0.500000, places=5)
        self.assertEqual(meta["n_folds"], 3)
        self.assertEqual(meta["skipped_params"], [])

    def test_single_fold_is_self_correlated(self):
        """单折时窗口 B 就是本折自身 → Spearman = 1（原算法的固有语义）。"""
        values, meta = _cross_fold_mean_inclusive_spearman([_COUNTEREXAMPLE[0]])
        self.assertAlmostEqual(values[0], 1.0, places=12)
        self.assertEqual(meta["n_folds"], 1)


class TestLeaveOneOutSpearman(unittest.TestCase):
    def test_window_b_excludes_own_fold(self):
        """窗口 B 必须是其余折算术平均，不含折 k 自身。"""
        from data.labels import rank_ic

        values, _ = _leave_one_out_spearman(_COUNTEREXAMPLE)
        arr = np.asarray(_COUNTEREXAMPLE, dtype=np.float64)
        expected = []
        for k in range(arr.shape[0]):
            others = np.delete(arr, k, axis=0)
            loo_mean = others.mean(axis=0)
            expected.append(rank_ic(arr[k], loo_mean))
        for got, want in zip(values, expected):
            self.assertAlmostEqual(got, want, places=12)

    def test_counterexample_differs_from_self_inclusive_proxy(self):
        """留一法结果必须 ≠ 含本折代理（0.500000），并复现拼接反例（0.488095）。"""
        from data.labels import rank_ic

        values, meta = _leave_one_out_spearman(_COUNTEREXAMPLE)
        arr = np.asarray(_COUNTEREXAMPLE, dtype=np.float64)

        proxy = [rank_ic(arr[k], arr.mean(axis=0)) for k in range(arr.shape[0])]
        self.assertAlmostEqual(float(np.mean(proxy)), 0.500000, places=5)

        concatenated = np.prod(1.0 + arr, axis=0) - 1.0
        concat_sp = [rank_ic(arr[k], concatenated) for k in range(arr.shape[0])]
        self.assertAlmostEqual(float(np.mean(concat_sp)), 0.488095, places=5)

        loo_mean = float(np.mean(values))
        self.assertNotAlmostEqual(loo_mean, float(np.mean(proxy)), places=5)
        self.assertEqual(meta["n_folds"], 3)
        self.assertEqual(meta["skipped_params"], [])
        self.assertEqual(meta["undefined_reasons"], {})

    def test_single_fold_returns_nan(self):
        values, meta = _leave_one_out_spearman([_COUNTEREXAMPLE[0]])
        self.assertEqual(len(values), 1)
        self.assertTrue(math.isnan(values[0]))
        self.assertEqual(meta["n_folds"], 1)
        self.assertEqual(meta["undefined_reasons"], {0: "single_fold"})

    def test_constant_window_fold_is_undefined_not_dropped_silently(self):
        """本折 7 参数全同值 → Spearman 未定义，必须显式记录原因。"""
        values, meta = _leave_one_out_spearman([
            _COUNTEREXAMPLE[0],
            _COUNTEREXAMPLE[1],
            [0.05] * 7,
        ])
        self.assertAlmostEqual(values[0], values[0], places=12)
        self.assertTrue(math.isnan(values[2]))
        self.assertEqual(meta["undefined_reasons"][2], "constant_window")

    def test_all_nan_column_is_skipped_without_warning(self):
        """整列全 NaN 时不得触发 nanmean 的 RuntimeWarning，参数被跳过。"""
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            values, meta = _leave_one_out_spearman([
                [0.1, float("nan"), 0.3, 0.0],
                [0.2, float("nan"), 0.1, 0.4],
                [0.3, float("nan"), 0.2, 0.1],
            ])
        self.assertEqual(meta["skipped_params"], [1])
        for value in values:
            self.assertTrue(np.isfinite(value))

    def test_too_few_valid_params_yields_nan(self):
        values, meta = _leave_one_out_spearman([
            [0.1, 0.2, float("nan")],
            [float("nan"), float("nan"), float("nan")],
            [0.3, 0.4, float("nan")],
        ])
        self.assertTrue(math.isnan(values[1]))
        self.assertEqual(meta["n_params_used_by_fold"][1], 0)
        self.assertEqual(meta["undefined_reasons"][1], "too_few_valid_params")


def _fold_identity(fold_set: str, name: str) -> dict:
    """真实产物必带的身份块：供应商按折集派生的 fold 窗口（expanding 口径）。"""
    from scripts.research.walkforward_folds import get_fold
    from scripts.research.walkforward_folds_v2 import get_fold_v2

    fold = get_fold_v2(name) if fold_set == "v2" else get_fold(name)
    return {"fold_set": fold_set, "fold": fold.as_dict()}


def _payload(excess_by_param: dict[tuple[int, int], float]) -> dict:
    rows = [
        {"target_size": size, "sell_buffer": buffer, "excess": excess, "top_n": None}
        for (size, buffer), excess in excess_by_param.items()
    ]
    rolling_rows = [
        {"top_n": top_n, "excess": 0.01 * (top_n - 10), "target_size": None,
         "sell_buffer": None}
        for top_n in (8, 9, 10, 11, 12)
    ]
    primary_target = {
        "annualized_return": 0.1, "total_return": 0.1, "excess": 0.05,
        "peak_holdings": 10,
    }
    primary_rolling = {
        "annualized_return": 0.1, "total_return": 0.1, "excess": 0.05,
        "peak_holdings": 10,
    }
    return {
        "primary": {"target": primary_target, "rolling": primary_rolling},
        "benchmark": {"declared": {"n_periods": 120, "annual": 0.01},
                      "actual": {"n_periods": 120, "annual": 0.01}},
        "grid": {"target": rows, "rolling": rolling_rows},
    }


def _monotone_values(fold_index: int) -> dict[tuple[int, int], float]:
    """逐参数严格递增（排名与折无关）→ 留一法 Spearman 恒为 1。"""
    return {key: 0.01 * (param + 1) + 1e-4 * fold_index
            for param, key in enumerate(_GRID_KEYS)}


def _write_folds(root: Path, values_by_fold: dict[str, dict[tuple[int, int], float]],
                 fold_set: str = "d0") -> None:
    for name, values in values_by_fold.items():
        fold_dir = root / name
        fold_dir.mkdir(parents=True, exist_ok=True)
        payload = {**_payload(values), **_fold_identity(fold_set, name)}
        (fold_dir / "backtest.json").write_text(
            json.dumps(payload), encoding="utf-8")


class TestSummaryD0(unittest.TestCase):
    def test_d0_uses_self_inclusive_mean_not_loo(self):
        """D0 必须回到含本折均值：3 折反例 = 0.500000，方法名不是 LOO。"""
        fold_names = ("F1", "F2", "F3")
        values_by_fold = {
            name: {key: row[param] for param, key in enumerate(_GRID_KEYS)}
            for name, row in zip(fold_names, _COUNTEREXAMPLE)
        }
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_folds(root, values_by_fold)
            summary = summarize(str(root), fold_set="d0")
        target = summary["criteria"]["target"]
        self.assertEqual(target["c8_method"], "cross_fold_mean_inclusive")
        self.assertIsNone(target["c8_required_folds"])
        self.assertAlmostEqual(target["c8_spearman_mean"], 0.500000, places=5)
        self.assertEqual(target["c8_n_folds_used"], 3)
        # 留一法只作诊断另立字段，不参与判据。
        self.assertTrue(target["c8_loo_diagnostic"]["not_used_for_judgement"])
        self.assertNotAlmostEqual(target["c8_loo_diagnostic"]["spearman_mean"],
                                  target["c8_spearman_mean"], places=4)

    def test_d0_does_not_require_full_fold_count(self):
        """D0 不受「有效折数必须齐」约束：只有 3 折且均值 1.0 仍判通过。"""
        values_by_fold = {name: _monotone_values(index)
                          for index, name in enumerate(("F1", "F2", "F3"))}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_folds(root, values_by_fold)
            summary = summarize(str(root), fold_set="d0")
        target = summary["criteria"]["target"]
        self.assertEqual(target["c8_method"], "cross_fold_mean_inclusive")
        self.assertEqual(target["c8_n_folds_used"], 3)
        self.assertAlmostEqual(target["c8_spearman_mean"], 1.0, places=12)
        self.assertTrue(target["c8_ok"])


class TestSummaryV2(unittest.TestCase):
    _NAMES = tuple(f"F{i}" for i in range(1, 11))

    def test_v2_uses_leave_one_out(self):
        values_by_fold = {name: _monotone_values(index)
                          for index, name in enumerate(self._NAMES)}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_folds(root, values_by_fold, fold_set="v2")
            summary = summarize(str(root), fold_set="v2")
        target = summary["criteria"]["target"]
        self.assertEqual(target["c8_method"], "leave_one_out_average_rank")
        self.assertEqual(target["c8_required_folds"], 10)
        self.assertEqual(target["c8_n_folds_used"], 10)
        self.assertAlmostEqual(target["c8_spearman_mean"], 1.0, places=12)
        self.assertEqual(target["c8_status"], "pass")
        self.assertTrue(target["c8_ok"])
        self.assertEqual(target["c8_detail"]["undefined_folds"], [])

    def test_v2_summary_equals_hand_computed_loo_on_counterexample(self):
        """v2 汇总层的 #8 必须等于手算「其余 9 折均值 vs 本折」Spearman 的算术平均。"""
        from data.labels import rank_ic

        # 用反例的三行模式循环铺满 10 折，避免与单折常量退化。
        patterns = [_COUNTEREXAMPLE[index % 3] for index in range(10)]
        values_by_fold = {
            name: {key: row[param] for param, key in enumerate(_GRID_KEYS)}
            for name, row in zip(self._NAMES, patterns)
        }
        arr = np.asarray(patterns, dtype=np.float64)
        expected = []
        for k in range(arr.shape[0]):
            loo_mean = np.delete(arr, k, axis=0).mean(axis=0)
            expected.append(rank_ic(arr[k], loo_mean))
        expected_mean = float(np.mean(expected))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_folds(root, values_by_fold, fold_set="v2")
            summary = summarize(str(root), fold_set="v2")
        target = summary["criteria"]["target"]
        self.assertAlmostEqual(target["c8_spearman_mean"], expected_mean, places=12)
        for k, name in enumerate(self._NAMES):
            self.assertAlmostEqual(target["c8_spearman_by_fold"][name], expected[k],
                                   places=12)

    def test_v2_nan_fold_blocks_pass_and_is_reported(self):
        """某折 Spearman 未定义时 c8_ok=False，且 undefined_folds 明确列出该折。"""
        values_by_fold = {name: _monotone_values(index)
                          for index, name in enumerate(self._NAMES)}
        values_by_fold["F3"] = {key: 0.05 for key in _GRID_KEYS}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_folds(root, values_by_fold, fold_set="v2")
            summary = summarize(str(root), fold_set="v2")
        target = summary["criteria"]["target"]
        self.assertEqual(target["c8_n_folds_used"], 9)
        self.assertIn("F3", target["c8_detail"]["undefined_folds"])
        self.assertEqual(target["c8_status"], "undefined")
        self.assertFalse(target["c8_ok"])

    def test_v2_incomplete_fold_count_fails_even_if_mean_high(self):
        """有效折数 9 < 10 时即使 9 折均值 ≥0.5 也判不通过，且正式均值未定义。"""
        values_by_fold = {name: _monotone_values(index)
                          for index, name in enumerate(self._NAMES[:9])}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_folds(root, values_by_fold, fold_set="v2")
            summary = summarize(str(root), fold_set="v2")
        target = summary["criteria"]["target"]
        self.assertEqual(target["c8_required_folds"], 10)
        self.assertEqual(target["c8_n_folds_used"], 9)
        # 折不齐时正式十折均值未定义，9 折均值只作诊断值。
        self.assertIsNone(target["c8_spearman_mean"])
        self.assertAlmostEqual(target["c8_spearman_mean_valid_folds"], 1.0, places=12)
        self.assertTrue(target["c8_spearman_mean_is_diagnostic"])
        self.assertEqual(target["c8_status"], "fail")
        self.assertFalse(target["c8_ok"])


if __name__ == "__main__":
    unittest.main()
