"""v2 #8 平均秩 Spearman 语义测试（纯函数 + 现成产物重算，不训练/不推理/不回测）。

覆盖：
- 巡检反例：序位秩会把并列拆成不同名次（1.0 / 0.5），标准 Spearman 恒为 0.8660254；
- 置换不变性：同一组值只换枚举顺序，结果逐位相同；
- 常数窗口（全并列）→ NaN（不是 0）；
- 无并列时与 ``data.labels.rank_ic`` 一致；
- 实际 F1/F2 阈值网格（7 点，含大量并列）与 F8 常数窗口；
- summary 打印：``c8_spearman_mean=None`` 时不抛 TypeError，D0 分支数值不变。
"""

from __future__ import annotations

import contextlib
import io
import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from scripts.research.walkforward_eval import (
    _average_rank,
    _leave_one_out_spearman,
    _print_c8,
    _spearman_average_rank,
    summarize,
)

# 巡检反例：序位秩给出 1.0，置换枚举顺序后 0.5；标准 Spearman 恒 0.8660254。
_A = [1.0, 1.0, 2.0]
_B = [1.0, 2.0, 3.0]

# 实际 F1 / F2 的 7 点阈值网格超额（backtest.json 原始值）。
_F1_EXCESS = [1.251117, 1.251117, 1.251117, 1.236655, 1.236655, 1.236655, 1.212752]
_F2_EXCESS = [0.261768, 0.106185, 0.106185, 0.106185, 0.106185, 0.106185, 0.106185]
# F8 七点全同值（常数窗口）→ Spearman 未定义。
_F8_EXCESS = [-0.104321] * 7

_THRESHOLDS = (590, 595, 598, 600, 602, 605, 610)


class TestAverageRank(unittest.TestCase):
    def test_tied_values_get_average_rank(self):
        ranks = _average_rank(np.asarray([1.0, 1.0, 2.0]))
        np.testing.assert_allclose(ranks, [1.5, 1.5, 3.0], atol=0.0)

    def test_ranks_start_at_one(self):
        np.testing.assert_allclose(_average_rank(np.asarray([3.0, 1.0, 2.0])),
                                   [3.0, 1.0, 2.0], atol=0.0)

    def test_matches_scipy_rankdata_average(self):
        rng = np.random.default_rng(20261110)
        values = np.round(rng.normal(size=40), 1)  # 制造并列
        expected = _scipy_average_rank(values)
        np.testing.assert_allclose(_average_rank(values), expected, atol=1e-12)


def _scipy_average_rank(values: np.ndarray) -> np.ndarray:
    """参考实现：直接按定义算平均名次（不依赖 scipy 版本）。"""
    values = np.asarray(values, dtype=np.float64)
    ranks = np.empty(values.size, dtype=np.float64)
    for index, value in enumerate(values):
        lower = int((values < value).sum())
        same = int((values == value).sum())
        ranks[index] = lower + (same + 1) / 2.0
    return ranks


class TestSpearmanAverageRank(unittest.TestCase):
    def test_counterexample_is_08660254(self):
        """巡检反例必须是标准 Spearman 0.8660254，不是 1.0 或 0.5。"""
        got = _spearman_average_rank(np.asarray(_A), np.asarray(_B))
        self.assertAlmostEqual(got, 0.8660254037844387, places=12)

    def test_permutation_invariance(self):
        """只置换参数枚举顺序，结果必须逐位相同。"""
        base = _spearman_average_rank(np.asarray(_A), np.asarray(_B))
        order = [1, 0, 2]
        permuted = _spearman_average_rank(np.asarray(_A)[order], np.asarray(_B)[order])
        self.assertEqual(base, permuted)
        self.assertAlmostEqual(permuted, 0.8660254037844387, places=12)

    def test_constant_input_returns_nan(self):
        got = _spearman_average_rank(np.asarray([5.0, 5.0, 5.0]),
                                     np.asarray([1.0, 2.0, 3.0]))
        self.assertTrue(math.isnan(got))
        got_b = _spearman_average_rank(np.asarray([1.0, 2.0, 3.0]),
                                       np.asarray([5.0, 5.0, 5.0]))
        self.assertTrue(math.isnan(got_b))

    def test_no_ties_matches_rank_ic(self):
        """无并列时与 data.labels.rank_ic 完全一致（-1.0 反向完全相关）。"""
        from data.labels import rank_ic

        a = np.asarray([1.0, 2.0, 3.0])
        b = np.asarray([3.0, 2.0, 1.0])
        got = _spearman_average_rank(a, b)
        self.assertAlmostEqual(got, -1.0, places=12)
        self.assertAlmostEqual(got, rank_ic(a, b), places=12)

    def test_real_grid_ties_are_handled(self):
        """F1 7 点网格（3 个 distinct 值）与 F2（2 个）的并列必须按平均名次处理。"""
        f1 = np.asarray(_F1_EXCESS)
        f2 = np.asarray(_F2_EXCESS)
        got = _spearman_average_rank(f1, f2)
        expected = _pearson(_scipy_average_rank(f1), _scipy_average_rank(f2))
        self.assertAlmostEqual(got, expected, places=12)
        # 序位秩在此网格会给出不同数值，说明修复确实改变了并列处理。
        ordinal = _ordinal_spearman(f1, f2)
        self.assertNotAlmostEqual(got, ordinal, places=6)

    def test_f8_constant_window_is_nan(self):
        got = _spearman_average_rank(np.asarray(_F8_EXCESS),
                                     np.asarray(_F1_EXCESS))
        self.assertTrue(math.isnan(got))

    def test_nan_input_is_rejected(self):
        with self.assertRaises(ValueError):
            _spearman_average_rank(np.asarray([1.0, float("nan")]),
                                   np.asarray([1.0, 2.0]))


def _pearson(x: np.ndarray, y: np.ndarray) -> float:
    xc = x - x.mean()
    yc = y - y.mean()
    return float((xc * yc).sum() / np.sqrt((xc ** 2).sum() * (yc ** 2).sum()))


def _ordinal_spearman(x: np.ndarray, y: np.ndarray) -> float:
    """修复前的序位秩口径（复现缺陷，仅用于对照断言不相等）。"""
    xr = np.argsort(np.argsort(x)).astype(np.float64)
    yr = np.argsort(np.argsort(y)).astype(np.float64)
    return _pearson(xr, yr)


class TestLeaveOneOutUsesAverageRank(unittest.TestCase):
    def test_loo_matches_average_rank_recomputation(self):
        """v2 留一法逐折必须等于「本折 vs 其余折均值」的平均秩 Spearman。"""
        folds = [_F1_EXCESS, _F2_EXCESS, [0.3, 0.3, 0.4, 0.5, 0.5, 0.6, 0.7]]
        values, meta = _leave_one_out_spearman(folds)
        arr = np.asarray(folds, dtype=np.float64)
        for k in range(arr.shape[0]):
            loo_mean = np.delete(arr, k, axis=0).mean(axis=0)
            expected = _spearman_average_rank(arr[k], loo_mean)
            self.assertAlmostEqual(values[k], expected, places=12)
        self.assertEqual(meta["undefined_reasons"], {})
        self.assertEqual(meta["rank_method"], "average")

    def test_ordinal_mode_still_available_for_d0_diagnostic(self):
        """D0 留一法诊断保持序位秩口径（average_rank=False）。"""
        from data.labels import rank_ic

        folds = [_F1_EXCESS, _F2_EXCESS, [0.3, 0.3, 0.4, 0.5, 0.5, 0.6, 0.7]]
        values, meta = _leave_one_out_spearman(folds, average_rank=False)
        arr = np.asarray(folds, dtype=np.float64)
        for k in range(arr.shape[0]):
            expected = rank_ic(arr[k], np.delete(arr, k, axis=0).mean(axis=0))
            self.assertAlmostEqual(values[k], expected, places=12)
        self.assertEqual(meta["rank_method"], "ordinal")


def _identity(fold_set: str, name: str) -> dict:
    """真实产物必带的身份块：按折集派生的 expanding fold 窗口。"""
    from scripts.research.walkforward_folds import get_fold
    from scripts.research.walkforward_folds_v2 import get_fold_v2

    fold = get_fold_v2(name) if fold_set == "v2" else get_fold(name)
    return {"fold_set": fold_set, "fold": fold.as_dict()}


def _payload(excesses: list[float]) -> dict:
    rows = [
        {"target_size": 100, "sell_buffer": threshold - 100, "excess": excess,
         "threshold": threshold, "top_n": None}
        for threshold, excess in zip(_THRESHOLDS, excesses)
    ]
    primary_target = {"annualized_return": 0.1, "total_return": 0.1, "excess": 0.05,
                      "peak_holdings": 10}
    primary_rolling = {"annualized_return": 0.1, "total_return": 0.1, "excess": 0.05,
                       "peak_holdings": 10}
    rolling_rows = [
        {"top_n": top_n, "excess": 0.01 * (top_n - 10), "target_size": None,
         "sell_buffer": None}
        for top_n in (8, 9, 10, 11, 12)
    ]
    return {
        "primary": {"target": primary_target, "rolling": primary_rolling},
        "benchmark": {"declared": {"n_periods": 120, "annual": 0.01},
                      "actual": {"n_periods": 120, "annual": 0.01}},
        "thresholds": list(_THRESHOLDS),
        "primary_threshold": 600,
        "grid": {"target": rows, "rolling": rolling_rows},
    }


def _write_real_grids(root: Path) -> None:
    """把真实十折形状的 F1..F10 网格写到临时目录（值取自现成 backtest.json）。"""
    for name, excess in _real_values().items():
        fold_dir = root / name
        fold_dir.mkdir(parents=True, exist_ok=True)
        (fold_dir / "backtest.json").write_text(
            json.dumps({**_payload(excess), **_identity("v2", name)}), encoding="utf-8")


def _real_values() -> dict[str, list[float]]:
    return {
        "F1": _F1_EXCESS,
        "F2": _F2_EXCESS,
        "F3": [0.016135, 0.016135, 0.018124, 0.062461, 0.062461, 0.062461, 0.092158],
        "F4": [0.339042, 0.339042, 0.339042, 0.339042, 0.329325, 0.329325, 0.329325],
        "F5": [0.037958, 0.036811, 0.036811, 0.061839, 0.087282, 0.087282, 0.087282],
        "F6": [0.071738, 0.071738, 0.071738, 0.063390, 0.063390, 0.063390, 0.056039],
        "F7": [0.217273] * 6 + [0.268618],
        "F8": _F8_EXCESS,
        "F9": [0.484521, 0.608456, 0.461511, 0.536972, 0.536972, 0.563448, 0.583365],
        "F10": [-0.310732] * 6 + [-0.314040],
    }


def _write_grids(root: Path, values: dict[str, list[float]]) -> None:
    for name, excess in values.items():
        fold_dir = root / name
        fold_dir.mkdir(parents=True, exist_ok=True)
        (fold_dir / "backtest.json").write_text(
            json.dumps({**_payload(excess), **_identity("v2", name)}), encoding="utf-8")


class TestSummaryV2AverageRank(unittest.TestCase):
    def test_f8_constant_fold_leaves_mean_undefined(self):
        """十折齐备但 F8 常数 → 正式均值 None、status undefined、9 折均值仅诊断。"""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_real_grids(root)
            with contextlib.redirect_stdout(io.StringIO()):
                summary = summarize(str(root), fold_set="v2",
                                    neighborhood_band=5, primary_threshold=600)
        target = summary["criteria"]["target"]
        self.assertEqual(target["c8_method"], "leave_one_out_average_rank")
        self.assertIsNone(target["c8_spearman_mean"])
        self.assertEqual(target["c8_n_folds_used"], 9)
        self.assertEqual(target["c8_required_folds"], 10)
        self.assertEqual(target["c8_detail"]["undefined_folds"], ["F8"])
        self.assertEqual(target["c8_missing_folds"], [])
        self.assertEqual(target["c8_status"], "undefined")
        self.assertFalse(target["c8_ok"])
        self.assertTrue(target["c8_spearman_mean_is_diagnostic"])
        self.assertTrue(np.isfinite(target["c8_spearman_mean_valid_folds"]))
        self.assertTrue(math.isnan(target["c8_spearman_by_fold"]["F8"]))

    def test_missing_fold_with_all_finite_leaves_mean_undefined(self):
        """缺 1 折产物、其余 9 折 Spearman 全有限 → 正式均值仍为 None（仅诊断）。"""
        values = _real_values()
        values["F8"] = [0.05, 0.10, 0.12, 0.16, 0.20, 0.23, 0.31]  # 去掉常数折
        values.pop("F10")  # 只落盘 9 折
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_grids(root, values)
            with contextlib.redirect_stdout(io.StringIO()):
                summary = summarize(str(root), fold_set="v2",
                                    neighborhood_band=5, primary_threshold=600)
        target = summary["criteria"]["target"]
        self.assertIsNone(target["c8_spearman_mean"])
        self.assertTrue(np.isfinite(target["c8_spearman_mean_valid_folds"]))
        self.assertTrue(target["c8_spearman_mean_is_diagnostic"])
        self.assertEqual(target["c8_status"], "fail")
        self.assertFalse(target["c8_ok"])
        self.assertEqual(target["c8_n_folds_used"], 9)
        self.assertEqual(target["c8_required_folds"], 10)
        self.assertEqual(target["c8_detail"]["undefined_folds"], [])
        self.assertEqual(target["c8_missing_folds"], ["F10"])
        self.assertEqual(target["c8_detail"]["missing_folds"], ["F10"])
        # 9 折均值与正式均值的关系：正式未定义，诊断值等于有限折均值。
        finite = [v for v in target["c8_spearman_by_fold"].values() if np.isfinite(v)]
        self.assertEqual(len(finite), 9)
        self.assertAlmostEqual(target["c8_spearman_mean_valid_folds"],
                               float(np.mean(finite)), places=12)

    def test_complete_finite_folds_give_formal_mean(self):
        """10 折齐备且全有限 → 正式均值有值，不是诊断值。"""
        values = _real_values()
        values["F8"] = [0.05, 0.10, 0.12, 0.16, 0.20, 0.23, 0.31]  # 去掉常数折
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_grids(root, values)
            with contextlib.redirect_stdout(io.StringIO()):
                summary = summarize(str(root), fold_set="v2",
                                    neighborhood_band=5, primary_threshold=600)
        target = summary["criteria"]["target"]
        self.assertIsNotNone(target["c8_spearman_mean"])
        self.assertTrue(np.isfinite(target["c8_spearman_mean"]))
        self.assertFalse(target["c8_spearman_mean_is_diagnostic"])
        self.assertEqual(target["c8_n_folds_used"], 10)
        self.assertEqual(target["c8_required_folds"], 10)
        self.assertEqual(target["c8_detail"]["undefined_folds"], [])
        self.assertEqual(target["c8_missing_folds"], [])
        self.assertAlmostEqual(target["c8_spearman_mean"],
                               target["c8_spearman_mean_valid_folds"], places=12)
        self.assertEqual(target["c8_status"],
                         "pass" if target["c8_spearman_mean"] >= 0.5 else "fail")

    def test_print_missing_fold_reports_reason(self):
        """缺产物折的打印必须给出缺折清单，并展示诊断均值。"""
        values = _real_values()
        values["F8"] = [0.05, 0.10, 0.12, 0.16, 0.20, 0.23, 0.31]
        values.pop("F10")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_grids(root, values)
            buffer = io.StringIO()
            with contextlib.redirect_stdout(buffer):
                summarize(str(root), fold_set="v2",
                          neighborhood_band=5, primary_threshold=600)
        output = buffer.getvalue()
        self.assertIn("缺产物折（折不齐，判据不通过）：['F10']", output)
        self.assertIn("正式十折均值=undefined", output)
        self.assertNotIn("None", output.split("#8")[1].split("#9")[0])

    def test_print_does_not_crash_on_undefined_mean(self):
        """c8_spearman_mean=None 时打印必须显示 undefined，不得 TypeError。"""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_real_grids(root)
            buffer = io.StringIO()
            with contextlib.redirect_stdout(buffer):
                summarize(str(root), fold_set="v2",
                          neighborhood_band=5, primary_threshold=600)
        output = buffer.getvalue()
        self.assertIn("undefined", output)
        self.assertIn("[诊断，不作正式均值]", output)
        self.assertIn("F8", output)
        self.assertNotIn("None", output.split("#8")[1].split("#9")[0])


class TestPrintC8Boundary(unittest.TestCase):
    def _v2_criteria(self, mean: float | None, diagnostic: float | None) -> dict:
        return {
            "c8_method": "leave_one_out_average_rank",
            "c8_spearman_mean": mean,
            "c8_spearman_mean_valid_folds": diagnostic,
            "c8_n_folds_used": 9,
            "c8_required_folds": 10,
            "c8_status": "undefined",
            "c8_ok": False,
            "c8_detail": {"undefined_folds": ["F8"]},
        }

    def test_undefined_mean_prints_without_typeerror(self):
        """c8_spearman_mean=None 时打印 undefined，不抛 TypeError。"""
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            _print_c8(self._v2_criteria(None, -0.238252), fold_set="v2",
                      n_folds_present=10)
        output = buffer.getvalue()
        self.assertIn("undefined", output)
        self.assertIn("有效折 9/10", output)
        self.assertIn("['F8']", output)
        self.assertIn("[诊断，不作正式均值] 9 折均值=-0.238252", output)
        self.assertIn("正式十折均值=undefined", output)

    def test_defined_mean_prints_number(self):
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            _print_c8({**self._v2_criteria(0.7, 0.7),
                       "c8_status": "pass", "c8_ok": True,
                       "c8_detail": {"undefined_folds": []}},
                      fold_set="v2", n_folds_present=10)
        output = buffer.getvalue()
        self.assertIn("+0.700000", output)
        self.assertNotIn("[诊断", output)

    def test_d0_branch_prints_number_and_loo_diagnostic(self):
        """D0 分支：数值均值 + 留一法诊断，不打印 undefined。"""
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            _print_c8({
                "c8_spearman_mean": 0.391640866873065,
                "c8_spearman_mean_valid_folds": 0.391640866873065,
                "c8_n_folds_used": 8,
                "c8_status": "fail",
                "c8_ok": False,
                "c8_loo_diagnostic": {"spearman_mean": 0.20407636738906088},
            }, fold_set="d0", n_folds_present=8)
        output = buffer.getvalue()
        self.assertIn("+0.391641", output)
        self.assertIn("有效折 8/8", output)
        self.assertIn("留一法均值: +0.204076", output)
        self.assertNotIn("undefined", output)


class TestSummaryD0Unaffected(unittest.TestCase):
    def test_d0_counterexample_mean_unchanged(self):
        """D0 冻结分支均值必须仍是 0.500000（含本折均值 + 序位秩）。"""
        pattern = [
            [-0.1083, -0.5531, -0.6518, 0.5103, -0.4906, 1.3203, 0.4945],
            [-0.0675, 0.5182, -0.8453, 1.4005, 0.2575, 0.9786, -0.7014],
            [0.2680, 0.2777, 1.3508, 0.4721, 0.2364, -0.2593, -0.1042],
        ]
        grid_keys = [(100, 500), (80, 500), (120, 500), (100, 200),
                     (100, 0), (80, 200), (120, 200)]
        values_by_fold = {
            name: {key: row[param] for param, key in enumerate(grid_keys)}
            for name, row in zip(("F1", "F2", "F3"), pattern)
        }
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name, values in values_by_fold.items():
                fold_dir = root / name
                fold_dir.mkdir(parents=True, exist_ok=True)
                rows = [
                    {"target_size": size, "sell_buffer": buffer, "excess": excess,
                     "top_n": None}
                    for (size, buffer), excess in values.items()
                ]
                payload = {
                    "primary": {"target": {"annualized_return": 0.1, "total_return": 0.1,
                                           "excess": 0.05, "peak_holdings": 10},
                                "rolling": {"annualized_return": 0.1, "total_return": 0.1,
                                            "excess": 0.05, "peak_holdings": 10}},
                    "benchmark": {"declared": {"n_periods": 120, "annual": 0.01},
                                  "actual": {"n_periods": 120, "annual": 0.01}},
                    "grid": {"target": rows,
                             "rolling": [{"top_n": top_n, "excess": 0.01 * (top_n - 10),
                                          "target_size": None, "sell_buffer": None}
                                         for top_n in (8, 9, 10, 11, 12)]},
                }
                (fold_dir / "backtest.json").write_text(
                    json.dumps({**payload, **_identity("d0", name)}),
                    encoding="utf-8")
            with contextlib.redirect_stdout(io.StringIO()):
                summary = summarize(str(root), fold_set="d0")
        target = summary["criteria"]["target"]
        self.assertEqual(target["c8_method"], "cross_fold_mean_inclusive")
        self.assertAlmostEqual(target["c8_spearman_mean"], 0.500000, places=5)
        self.assertFalse(target["c8_spearman_mean_is_diagnostic"])
        self.assertAlmostEqual(target["c8_spearman_mean"],
                               target["c8_spearman_mean_valid_folds"], places=12)


if __name__ == "__main__":
    unittest.main()
