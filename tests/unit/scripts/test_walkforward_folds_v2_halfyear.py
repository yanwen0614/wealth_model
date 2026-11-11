"""v2 折集 × 训练协议（expanding / half_year）单测：纯函数，不读数据、不训练。"""

from __future__ import annotations

import unittest
from dataclasses import replace

from scripts.research.walkforward_folds import (
    COVERAGE_END,
    COVERAGE_START,
    FOLDS,
    TRAIN_START,
    folds_for_protocol,
    get_fold,
    half_year_train_start,
    validate_folds,
)
from scripts.research.walkforward_folds_v2 import (
    COVERAGE_END_V2,
    COVERAGE_START_V2,
    FOLD_NAMES_V2,
    FOLDS_V2,
    TRAIN_START_V2,
    fold_v2_for_protocol,
    folds_v2,
    folds_v2_for_protocol,
    get_fold_v2,
    get_fold_v2_for_protocol,
    validate_folds_v2,
    validate_folds_v2_for_protocol,
)


class TestExpandingZeroDrift(unittest.TestCase):
    """expanding 必须原样返回既有对象：FOLDS_V2 常量语义不得漂移。"""

    def test_expanding_returns_same_objects(self):
        self.assertIs(folds_v2_for_protocol("expanding"), FOLDS_V2)
        self.assertIs(folds_v2(), FOLDS_V2)
        for fold in FOLDS_V2:
            self.assertIs(fold_v2_for_protocol(fold, "expanding"), fold)
            self.assertIs(get_fold_v2_for_protocol(fold.name, "expanding"),
                          get_fold_v2(fold.name))

    def test_expanding_field_by_field_identical(self):
        derived = folds_v2_for_protocol("expanding")
        self.assertEqual(len(derived), len(FOLDS_V2))
        for left, right in zip(derived, FOLDS_V2):
            self.assertEqual(left.as_dict(), right.as_dict(), left.name)

    def test_train_start_constant_unchanged(self):
        self.assertEqual(TRAIN_START_V2, "2015-07-01")
        for fold in FOLDS_V2:
            self.assertEqual(fold.train_start, TRAIN_START_V2, fold.name)

    def test_expanding_validation_still_passes(self):
        validate_folds_v2()
        validate_folds_v2_for_protocol(FOLDS_V2, "expanding")


class TestHalfYearDerivation(unittest.TestCase):
    """half_year 只改 train_start；val/test 与 expanding 逐位相同。"""

    def test_train_start_is_half_year_of_train_end(self):
        for fold in folds_v2_for_protocol("half_year"):
            self.assertEqual(fold.train_start, half_year_train_start(fold.train_end),
                             fold.name)

    def test_val_test_windows_identical_to_expanding(self):
        half_year = folds_v2_for_protocol("half_year")
        self.assertEqual(len(half_year), len(FOLDS_V2))
        for left, right in zip(half_year, FOLDS_V2):
            self.assertEqual(left.name, right.name)
            self.assertEqual(left.train_end, right.train_end, left.name)
            self.assertEqual(
                (left.val_start, left.val_end, left.test_start, left.test_end),
                (right.val_start, right.val_end, right.test_start, right.test_end),
                left.name)

    def test_train_window_is_six_calendar_months(self):
        for fold in folds_v2_for_protocol("half_year"):
            start = fold.train_start
            end = fold.train_end
            self.assertTrue(start.endswith("-01"), f"{fold.name}: {start}")
            start_year, start_month = int(start[:4]), int(start[5:7])
            end_year, end_month = int(end[:4]), int(end[5:7])
            months = (end_year * 12 + end_month) - (start_year * 12 + start_month) + 1
            self.assertEqual(months, 6, f"{fold.name}: {start}~{end}")

    def test_expected_f1_and_f10_boundaries(self):
        self.assertEqual(get_fold_v2_for_protocol("F1", "half_year").train_start,
                         half_year_train_start("2020-03-31"))
        self.assertEqual(get_fold_v2_for_protocol("F10", "half_year").train_start,
                         half_year_train_start("2024-09-30"))
        self.assertEqual(get_fold_v2_for_protocol("F1", "half_year").train_start,
                         "2019-10-01")
        self.assertEqual(get_fold_v2_for_protocol("F10", "half_year").train_start,
                         "2024-04-01")

    def test_fold_names_unchanged(self):
        names = tuple(fold.name for fold in folds_v2_for_protocol("half_year"))
        self.assertEqual(names, FOLD_NAMES_V2)

    def test_half_year_validation_passes(self):
        validate_folds_v2_for_protocol(folds_v2_for_protocol("half_year"), "half_year")

    def test_coverage_endpoints_unchanged(self):
        ordered = sorted(folds_v2_for_protocol("half_year"), key=lambda fold: fold.test_start)
        self.assertEqual(ordered[0].test_start, COVERAGE_START_V2)
        self.assertEqual(ordered[-1].test_end, COVERAGE_END_V2)


class TestHalfYearValidation(unittest.TestCase):
    """half_year 校验必须拒绝窗口与协议不符的折表。"""

    def _half_year(self):
        return list(folds_v2_for_protocol("half_year"))

    def test_wrong_train_start_rejected(self):
        broken = self._half_year()
        broken[0] = replace(broken[0], train_start="2015-07-01")
        with self.assertRaises(ValueError) as ctx:
            validate_folds_v2_for_protocol(tuple(broken), "half_year")
        self.assertIn("F1", str(ctx.exception))
        self.assertIn("train_start", str(ctx.exception))

    def test_expanding_table_rejected_under_half_year(self):
        with self.assertRaises(ValueError):
            validate_folds_v2_for_protocol(FOLDS_V2, "half_year")

    def test_changed_val_window_rejected(self):
        broken = self._half_year()
        broken[1] = replace(broken[1], val_start="2020-10-02")
        with self.assertRaises(ValueError) as ctx:
            validate_folds_v2_for_protocol(tuple(broken), "half_year")
        self.assertIn("F2", str(ctx.exception))

    def test_changed_test_window_rejected(self):
        broken = self._half_year()
        broken[2] = replace(broken[2], test_end="2022-03-30")
        with self.assertRaises(ValueError):
            validate_folds_v2_for_protocol(tuple(broken), "half_year")

    def test_unknown_protocol_rejected(self):
        with self.assertRaises(ValueError):
            folds_v2_for_protocol("quarterly")
        with self.assertRaises(ValueError):
            fold_v2_for_protocol(FOLDS_V2[0], "quarterly")
        with self.assertRaises(ValueError):
            validate_folds_v2_for_protocol(FOLDS_V2, "quarterly")

    def test_unknown_fold_name_rejected(self):
        with self.assertRaises(ValueError):
            get_fold_v2_for_protocol("F11", "half_year")


class TestD0Unaffected(unittest.TestCase):
    """D0 折集与其协议派生必须保持原样。"""

    def test_d0_expanding_unchanged(self):
        self.assertIs(folds_for_protocol("expanding"), FOLDS)
        for fold in FOLDS:
            self.assertEqual(fold.train_start, TRAIN_START, fold.name)
        validate_folds()

    def test_d0_half_year_still_half_year(self):
        half_year = folds_for_protocol("half_year")
        for fold in half_year:
            self.assertEqual(fold.train_start, half_year_train_start(fold.train_end),
                             fold.name)
        validate_folds(half_year, protocol="half_year")

    def test_d0_coverage_constants_unchanged(self):
        self.assertEqual(TRAIN_START, "2013-01-01")
        self.assertEqual(COVERAGE_START, "2021-10-01")
        self.assertEqual(COVERAGE_END, "2026-09-30")
        self.assertEqual(get_fold("F1").train_start, TRAIN_START)


class TestOutRootIsolation(unittest.TestCase):
    """v2 + half_year 必须写独立产物根，expanding/d0 默认值不得变化。"""

    def test_train_out_root_by_protocol(self):
        from scripts.research.walkforward_train import (
            DEFAULT_OUT_ROOT_BY_FOLD_SET,
            HALF_YEAR_OUT_ROOT_BY_FOLD_SET,
            resolve_out_root,
        )

        self.assertEqual(DEFAULT_OUT_ROOT_BY_FOLD_SET["d0"], "logs/walkforward")
        self.assertEqual(DEFAULT_OUT_ROOT_BY_FOLD_SET["v2"], "logs/walkforward_v2")
        self.assertEqual(HALF_YEAR_OUT_ROOT_BY_FOLD_SET["v2"],
                         "logs/walkforward_v2_halfyear")
        self.assertEqual(resolve_out_root("d0", "expanding"), "logs/walkforward")
        self.assertEqual(resolve_out_root("d0", "half_year"), "logs/walkforward")
        self.assertEqual(resolve_out_root("v2", "expanding"), "logs/walkforward_v2")
        self.assertEqual(resolve_out_root("v2", "half_year"),
                         "logs/walkforward_v2_halfyear")
        self.assertEqual(resolve_out_root("v2", "half_year", "custom"), "custom")
        self.assertFalse(resolve_out_root("v2", "half_year").startswith(
            "logs/walkforward_v2/"))

    def test_eval_out_root_by_protocol(self):
        from scripts.research.walkforward_eval import (
            DEFAULT_OUT_ROOT_BY_FOLD_SET,
            HALF_YEAR_OUT_ROOT_BY_FOLD_SET,
            _resolve_out_root,
        )

        self.assertEqual(DEFAULT_OUT_ROOT_BY_FOLD_SET["v2"], "logs/walkforward_v2")
        self.assertEqual(HALF_YEAR_OUT_ROOT_BY_FOLD_SET["v2"],
                         "logs/walkforward_v2_halfyear")
        self.assertEqual(_resolve_out_root(None, "d0"), "logs/walkforward")
        self.assertEqual(_resolve_out_root(None, "v2"), "logs/walkforward_v2")
        self.assertEqual(_resolve_out_root(None, "v2", "half_year"),
                         "logs/walkforward_v2_halfyear")
        self.assertEqual(_resolve_out_root("custom", "v2", "half_year"), "custom")

    def test_fullcalendar_roots_by_protocol(self):
        from scripts.research.walkforward_fullcalendar import (
            DEFAULT_OLD_ROOT_BY_FOLD_SET,
            DEFAULT_OUT_ROOT_BY_FOLD_SET,
            HALF_YEAR_OLD_ROOT_BY_FOLD_SET,
            HALF_YEAR_OUT_ROOT_BY_FOLD_SET,
            resolve_roots,
        )

        self.assertEqual(resolve_roots("v2", None, None),
                         (DEFAULT_OUT_ROOT_BY_FOLD_SET["v2"],
                          DEFAULT_OLD_ROOT_BY_FOLD_SET["v2"]))
        self.assertEqual(resolve_roots("d0", None, None, "half_year"),
                         (DEFAULT_OUT_ROOT_BY_FOLD_SET["d0"],
                          DEFAULT_OLD_ROOT_BY_FOLD_SET["d0"]))
        self.assertEqual(resolve_roots("v2", None, None, "half_year"),
                         (HALF_YEAR_OUT_ROOT_BY_FOLD_SET["v2"],
                          HALF_YEAR_OLD_ROOT_BY_FOLD_SET["v2"]))

    def test_continuous_roots_by_protocol(self):
        from scripts.research.walkforward_continuous import (
            DEFAULT_OUT_BY_FOLD_SET,
            HALF_YEAR_OUT_BY_FOLD_SET,
            resolve_fold_set,
            resolve_out_root,
        )

        self.assertEqual(resolve_out_root("d0").as_posix(),
                         DEFAULT_OUT_BY_FOLD_SET["d0"])
        self.assertEqual(resolve_out_root("v2").as_posix(),
                         DEFAULT_OUT_BY_FOLD_SET["v2"])
        self.assertEqual(resolve_out_root("v2", "half_year").as_posix(),
                         HALF_YEAR_OUT_BY_FOLD_SET["v2"])
        self.assertEqual(resolve_fold_set("v2"),
                         folds_v2_for_protocol("expanding"))
        self.assertEqual(resolve_fold_set("v2", "half_year"),
                         folds_v2_for_protocol("half_year"))

    def test_v2_pipeline_roots_by_protocol(self):
        from scripts.research import v2_pipeline as vp

        expanding = vp.resolve_roots("expanding")
        half_year = vp.resolve_roots("half_year")
        self.assertEqual(expanding["train"], vp.DEFAULT_TRAIN_ROOT)
        self.assertEqual(expanding["infer"], vp.DEFAULT_FULLCALENDAR_ROOT)
        self.assertEqual(expanding["backtest"], vp.DEFAULT_BT_ROOT)
        self.assertEqual(expanding["continuous"], vp.DEFAULT_CONTINUOUS_ROOT)
        self.assertEqual(expanding["neighborhood"], vp.DEFAULT_NEIGHBORHOOD_ROOT)
        for key, value in half_year.items():
            self.assertIn("halfyear", value.name, key)
            self.assertNotEqual(value, expanding[key], key)


if __name__ == "__main__":
    unittest.main()
