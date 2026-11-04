"""早停指标诊断脚本的纯函数单测：head_metrics / exact_perm_p / report 缺折处理。"""
import unittest

import numpy as np

from scripts.research.early_stop_metric_diagnosis import (
    exact_perm_p,
    head_metrics,
    report,
)


def _cache(n_days: int, n_codes: int = 120, *, noise: float = 0.0):
    rng = np.random.default_rng(7)
    dates, exp, true = [], [], []
    for day in range(n_days):
        base = np.linspace(-1.0, 1.0, n_codes)
        dates.extend([np.datetime64("2025-01-01") + np.timedelta64(day, "D")] * n_codes)
        exp.append(base)
        true.append(base + rng.normal(0.0, noise, n_codes))
    return {"exp_ret": np.concatenate(exp), "true_ret": np.concatenate(true),
            "dates": np.asarray(dates)}


class TestHeadMetrics(unittest.TestCase):
    def test_perfect_ranking_gives_full_ic_and_positive_head(self):
        metrics = head_metrics(_cache(5))
        self.assertAlmostEqual(metrics["ic_mean"], 1.0, places=6)
        self.assertGreater(metrics["head_rev"], 0.0)
        # 组序按预测排名降序，理想排序 = 组收益单调递减 → Spearman ≈ -1
        self.assertAlmostEqual(metrics["mono_decile"], -1.0, places=6)

    def test_small_cross_section_days_are_skipped(self):
        cache = _cache(5, n_codes=50)
        metrics = head_metrics(cache)
        self.assertEqual(metrics["n_days"], 0)
        self.assertTrue(np.isnan(metrics["ic_mean"]))

    def test_constant_true_returns_nan_ic_without_crash(self):
        cache = _cache(4)
        cache["true_ret"] = np.zeros_like(cache["true_ret"])
        metrics = head_metrics(cache)
        self.assertEqual(metrics["n_days"], 0)


class TestExactPermP(unittest.TestCase):
    def test_monotone_relation_is_significant(self):
        values = np.arange(7, dtype=np.float64)
        target = values * 2.0
        _, p_value = exact_perm_p(values, target)
        self.assertLess(p_value, 0.001)

    def test_independent_relation_not_significant(self):
        values = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0])
        target = np.array([1.0, 7.0, 2.0, 6.0, 3.0, 5.0, 4.0])
        _, p_value = exact_perm_p(values, target)
        self.assertGreater(p_value, 0.05)


class TestReport(unittest.TestCase):
    def test_missing_fold_is_skipped_not_zeroed(self):
        folds = ("F1", "F2", "F3", "F4")
        values = {"F1": 1.0, "F2": 2.0, "F4": 4.0}
        target = np.array([1.0, 2.0, 3.0, 4.0])
        result = report("demo", values, target, folds)
        self.assertEqual(result["n"], 3)

    def test_too_few_samples_returns_empty(self):
        result = report("demo", {"F1": 1.0}, np.array([1.0, 2.0, 3.0]), ("F1", "F2", "F3"))
        self.assertEqual(result, {})


if __name__ == "__main__":
    unittest.main()
