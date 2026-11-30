"""折集 v2 单测（纯函数，不读数据、不训练）。"""

from __future__ import annotations

import unittest
from dataclasses import replace

from scripts.research.walkforward_eval import (
    MAX_NEGATIVE_EXCESS_FOLDS,
    MAX_NEGATIVE_EXCESS_FOLDS_BY_FOLD_SET,
    MIN_PASS_FOLDS,
    MIN_PASS_FOLDS_BY_FOLD_SET,
)
from scripts.research.walkforward_folds import (
    COVERAGE_END,
    COVERAGE_START,
    TRAIN_START,
    get_fold,
)
from scripts.research.walkforward_folds_v2 import (
    ACCEPTANCE_FOLD_NAMES_V2,
    ACCEPTANCE_FOLDS_V2,
    COVERAGE_END_V2,
    COVERAGE_START_V2,
    D0_TO_V2,
    FOLD_NAMES_V2,
    FOLDS_V2,
    MIN_PASS_FOLDS_V2,
    folds_v2,
    get_fold_v2,
    validate_folds_v2,
)


class TestFoldsV2(unittest.TestCase):
    def test_ten_folds_and_valid(self):
        self.assertEqual(len(FOLDS_V2), 10)
        validate_folds_v2()

    def test_train_start_is_fixed_2015_07_01(self):
        for fold in folds_v2():
            self.assertEqual(fold.train_start, "2015-07-01", fold.name)

    def test_d0_mapping_val_test_identical(self):
        """v2 的 F3–F10 必须与 D0 的 F1–F8 的 val/test 窗逐位相同。"""
        self.assertEqual(len(D0_TO_V2), 8)
        for d0_name, v2_name in D0_TO_V2.items():
            d0 = get_fold(d0_name)
            v2 = get_fold_v2(v2_name)
            self.assertEqual(
                (d0.val_start, d0.val_end, d0.test_start, d0.test_end),
                (v2.val_start, v2.val_end, v2.test_start, v2.test_end),
                f"{d0_name} ↔ {v2_name}")

    def test_acceptance_all_ten_and_threshold(self):
        self.assertEqual(len(ACCEPTANCE_FOLDS_V2), 10)
        self.assertEqual(ACCEPTANCE_FOLD_NAMES_V2, FOLD_NAMES_V2)
        self.assertEqual(MIN_PASS_FOLDS_V2, 8)
        self.assertEqual(MIN_PASS_FOLDS_BY_FOLD_SET["v2"], 8)
        self.assertEqual(MAX_NEGATIVE_EXCESS_FOLDS_BY_FOLD_SET["d0"], 3)
        self.assertEqual(MAX_NEGATIVE_EXCESS_FOLDS_BY_FOLD_SET["v2"], 3)

    def test_coverage_endpoints(self):
        ordered = sorted(FOLDS_V2, key=lambda fold: fold.test_start)
        self.assertEqual(ordered[0].test_start, COVERAGE_START_V2)
        self.assertEqual(ordered[-1].test_end, COVERAGE_END_V2)

    def test_get_fold_v2(self):
        self.assertEqual(get_fold_v2("F3").train_start, "2015-07-01")
        self.assertEqual(get_fold_v2("f3").name, "F3")
        with self.assertRaises(ValueError):
            get_fold_v2("fx")

    def test_gap_between_test_windows_rejected(self):
        broken = list(FOLDS_V2)
        broken[1] = replace(broken[1], test_start="2021-04-02")  # 与 F1 之间留空档
        with self.assertRaises(ValueError) as ctx:
            validate_folds_v2(tuple(broken))
        self.assertIn("不连续", str(ctx.exception))

    def test_wrong_train_start_rejected(self):
        broken = list(FOLDS_V2)
        broken[0] = replace(broken[0], train_start=TRAIN_START)
        with self.assertRaises(ValueError) as ctx:
            validate_folds_v2(tuple(broken))
        self.assertIn("F1", str(ctx.exception))


class TestD0RegressionGuard(unittest.TestCase):
    """回归保护：D0 的常量与阈值必须保持原样，未被 v2 改动。"""

    def test_d0_constants_unchanged(self):
        self.assertEqual(TRAIN_START, "2013-01-01")
        self.assertEqual(COVERAGE_START, "2021-10-01")
        self.assertEqual(COVERAGE_END, "2026-09-30")
        self.assertEqual(MIN_PASS_FOLDS, 7)
        self.assertEqual(MAX_NEGATIVE_EXCESS_FOLDS, 3)
        self.assertEqual(MIN_PASS_FOLDS_BY_FOLD_SET["d0"], 7)


class TestNeighborhoodBand(unittest.TestCase):
    """v2 + 显式阈值：邻域只取 ±band 内的阈值点，不混入远端大间隔点。"""

    def _payload(self, excess_by_threshold: dict[int, float]) -> dict:
        return {
            "thresholds": sorted(excess_by_threshold),
            "grid": {"target": [
                {"threshold": t, "target_size": 100, "sell_buffer": t - 100,
                 "excess": e, "top_n": None}
                for t, e in excess_by_threshold.items()
            ]},
        }

    def test_band_excludes_far_points(self):
        from scripts.research.walkforward_eval import _neighborhood_pass

        payload = self._payload({580: 0.05, 600: 0.06, 620: 0.07, 900: -0.02})
        result = _neighborhood_pass(payload, "target", fold_set="v2",
                                    neighborhood_band=5, primary_threshold=600)
        self.assertEqual(result["thresholds"], [580, 600, 620, 900])
        self.assertEqual(result["neighborhood_band"], 5)
        self.assertEqual(result["rank_values"], [600])  # 只有主阈值本身在 ±5 内
        self.assertTrue(result["all_same_sign"])

    def test_band_includes_near_points(self):
        from scripts.research.walkforward_eval import _neighborhood_pass

        payload = self._payload({600: 0.06, 605: -0.01, 620: 0.07})
        result = _neighborhood_pass(payload, "target", fold_set="v2",
                                    neighborhood_band=10, primary_threshold=600)
        self.assertEqual(result["rank_values"], [600, 605])
        self.assertFalse(result["all_same_sign"])

    def test_d0_without_thresholds_keeps_original_semantics(self):
        from scripts.research.walkforward_eval import _neighborhood_pass

        rows = []
        for size in (80, 100, 120):
            for buffer in (200, 500):
                rows.append({"target_size": size, "sell_buffer": buffer,
                             "excess": 0.01, "top_n": None})
        result = _neighborhood_pass({"grid": {"target": rows}}, "target", fold_set="d0")
        self.assertEqual(result["n_neighbors"], 6)


class TestFoldSetOutputRoots(unittest.TestCase):
    """v2 必须写独立产物目录，避免覆写/误读 D0（d0 默认保持不变）。"""

    def test_train_default_out_root_by_fold_set(self):
        from scripts.research.walkforward_train import (
            DEFAULT_OUT_ROOT_BY_FOLD_SET,
            _build_parser,
        )

        self.assertEqual(DEFAULT_OUT_ROOT_BY_FOLD_SET["d0"], "logs/walkforward")
        self.assertEqual(DEFAULT_OUT_ROOT_BY_FOLD_SET["v2"], "logs/walkforward_v2")
        self.assertNotIn("d0", DEFAULT_OUT_ROOT_BY_FOLD_SET["v2"])
        opts, _ = _build_parser().parse_known_args(["--fold", "F1"])
        self.assertIsNone(opts.out_root)  # 解析层不写死 d0 目录，交给折集解析

    def test_eval_default_out_root_by_fold_set(self):
        from scripts.research.walkforward_eval import (
            DEFAULT_OUT_ROOT_BY_FOLD_SET,
            _resolve_out_root,
        )

        self.assertEqual(DEFAULT_OUT_ROOT_BY_FOLD_SET["d0"], "logs/walkforward")
        self.assertEqual(DEFAULT_OUT_ROOT_BY_FOLD_SET["v2"], "logs/walkforward_v2")
        self.assertEqual(_resolve_out_root(None, "d0"), "logs/walkforward")
        self.assertEqual(_resolve_out_root(None, "v2"), "logs/walkforward_v2")
        self.assertEqual(_resolve_out_root("custom", "v2"), "custom")


if __name__ == "__main__":
    unittest.main()
