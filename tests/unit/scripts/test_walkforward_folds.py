"""滚动验证折定义单测（纯函数，不读数据、不训练）。"""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from dataclasses import replace

import numpy as np

from scripts.research.walkforward_folds import (
    ACCEPTANCE_FOLD_NAMES,
    ACCEPTANCE_FOLDS,
    BURNED_SAMPLE_START,
    COVERAGE_END,
    COVERAGE_START,
    DIAGNOSTIC_FOLDS,
    FOLDS,
    HALF_YEAR_MONTHS,
    TRAIN_START,
    fold_for_protocol,
    folds_for_protocol,
    get_fold,
    half_year_train_start,
    main,
    validate_folds,
)
from scripts.research.walkforward_train import (
    _daily_rank_ic,
    _val_targets,
    build_fold_args,
)


class TestFoldDefinitions(unittest.TestCase):
    def test_ten_folds_and_valid(self):
        self.assertEqual(len(FOLDS), 10)
        validate_folds()

    def test_prereg_table_matches(self):
        """预注册 §2 表逐行核对（train_end / val / test 三者）。"""
        expected = {
            "F1": ("2021-03-31", "2021-04-01", "2021-09-30", "2021-10-01", "2022-03-31"),
            "F2": ("2021-09-30", "2021-10-01", "2022-03-31", "2022-04-01", "2022-09-30"),
            "F3": ("2022-03-31", "2022-04-01", "2022-09-30", "2022-10-01", "2023-03-31"),
            "F4": ("2022-09-30", "2022-10-01", "2023-03-31", "2023-04-01", "2023-09-30"),
            "F5": ("2023-03-31", "2023-04-01", "2023-09-30", "2023-10-01", "2024-03-31"),
            "F6": ("2023-09-30", "2023-10-01", "2024-03-31", "2024-04-01", "2024-09-30"),
            "F7": ("2024-03-31", "2024-04-01", "2024-09-30", "2024-10-01", "2025-03-31"),
            "F8": ("2024-09-30", "2024-10-01", "2025-03-31", "2025-04-01", "2025-09-30"),
            "F9": ("2025-03-31", "2025-04-01", "2025-09-30", "2025-10-01", "2026-03-31"),
            "F10": ("2025-09-30", "2025-10-01", "2026-03-31", "2026-04-01", "2026-09-30"),
        }
        for fold in FOLDS:
            train_end, val_start, val_end, test_start, test_end = expected[fold.name]
            self.assertEqual(fold.train_start, TRAIN_START, fold.name)
            self.assertEqual((fold.train_end, fold.val_start, fold.val_end,
                              fold.test_start, fold.test_end),
                             (train_end, val_start, val_end, test_start, test_end), fold.name)

    def test_coverage_endpoints(self):
        ordered = sorted(FOLDS, key=lambda fold: fold.test_start)
        self.assertEqual(ordered[0].test_start, COVERAGE_START)
        self.assertEqual(ordered[-1].test_end, COVERAGE_END)

    def test_get_fold_is_case_insensitive(self):
        self.assertEqual(get_fold("f5").name, "F5")
        with self.assertRaises(ValueError):
            get_fold("F11")

    def test_overlapping_test_windows_rejected(self):
        broken = list(FOLDS)
        broken[0] = replace(broken[0], test_end="2022-04-15")  # 与 F2 重叠
        with self.assertRaises(ValueError) as ctx:
            validate_folds(tuple(broken))
        self.assertIn("F1", str(ctx.exception))

    def test_gap_between_test_windows_rejected(self):
        broken = list(FOLDS)
        broken[1] = replace(broken[1], test_start="2022-04-02")  # 与 F1 之间留空档
        with self.assertRaises(ValueError) as ctx:
            validate_folds(tuple(broken))
        self.assertIn("不连续", str(ctx.exception))

    def test_train_end_not_before_val_start_rejected(self):
        broken = list(FOLDS)
        broken[4] = replace(broken[4], train_end="2023-04-01")  # train_end == val_start
        with self.assertRaises(ValueError) as ctx:
            validate_folds(tuple(broken))
        self.assertIn("F5", str(ctx.exception))

    def test_corrected_endpoint_rejected(self):
        broken = list(FOLDS)
        broken[-1] = replace(broken[-1], test_end="2026-08-31")
        with self.assertRaises(ValueError) as ctx:
            validate_folds(tuple(broken))
        self.assertIn(COVERAGE_END, str(ctx.exception))

    def test_cli_writes_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, "nested", "folds.json")
            self.assertEqual(main(["--out", out]), 0)
            with open(out, encoding="utf-8") as handle:
                payload = json.loads(handle.read())
        self.assertEqual(payload["n_folds"], 10)
        self.assertEqual([fold["name"] for fold in payload["folds"]],
                         [fold.name for fold in FOLDS])
        self.assertEqual(payload["coverage"], [COVERAGE_START, COVERAGE_END])


class TestTrainProtocols(unittest.TestCase):
    """训练窗协议：expanding 默认不变，half_year 每折 train_end 前 6 个日历月。"""

    def test_expanding_is_default_and_unchanged(self):
        self.assertEqual(folds_for_protocol("expanding"), FOLDS)
        self.assertIs(folds_for_protocol(), FOLDS)
        for fold in FOLDS:
            self.assertIs(fold_for_protocol(fold), fold)
            self.assertEqual(fold.train_start, TRAIN_START)

    def test_half_year_window_is_previous_six_calendar_months(self):
        expected = {
            "F1": "2020-10-01",
            "F2": "2021-04-01",
            "F3": "2021-10-01",
            "F4": "2022-04-01",
            "F5": "2022-10-01",
            "F6": "2023-04-01",
            "F7": "2023-10-01",
            "F8": "2024-04-01",
            "F9": "2024-10-01",
            "F10": "2025-04-01",
        }
        for fold in folds_for_protocol("half_year"):
            self.assertEqual(fold.train_start, expected[fold.name], fold.name)
            self.assertEqual(fold.train_end, get_fold(fold.name).train_end, fold.name)
            # val/test 窗必须与 expanding 完全一致（只有训练窗变化）
            base = get_fold(fold.name)
            self.assertEqual((fold.val_start, fold.val_end, fold.test_start, fold.test_end),
                             (base.val_start, base.val_end, base.test_start, base.test_end),
                             fold.name)
            validate_folds(folds_for_protocol("half_year"), protocol="half_year")

    def test_half_year_train_start_is_first_of_month(self):
        self.assertEqual(half_year_train_start("2021-03-31"), "2020-10-01")
        self.assertEqual(half_year_train_start("2021-09-30"), "2021-04-01")
        self.assertEqual(half_year_train_start("2024-03-31", HALF_YEAR_MONTHS), "2023-10-01")
        self.assertEqual(half_year_train_start("2025-09-30"), "2025-04-01")

    def test_unknown_protocol_rejected(self):
        with self.assertRaises(ValueError):
            folds_for_protocol("quarter")
        with self.assertRaises(ValueError):
            validate_folds(FOLDS, protocol="quarter")

    def test_half_year_mismatch_rejected(self):
        """协议与窗口不符必须显式失败，不得静默按错误窗口训练。"""
        with self.assertRaises(ValueError) as ctx:
            validate_folds(FOLDS, protocol="half_year")
        self.assertIn("half_year", str(ctx.exception))

    def test_cli_writes_protocol_payload(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, "half_year_folds.json")
            self.assertEqual(main(["--out", out, "--protocol", "half_year"]), 0)
            with open(out, encoding="utf-8") as handle:
                payload = json.loads(handle.read())
        self.assertEqual(payload["train_protocol"], "half_year")
        self.assertEqual(payload["half_year_months"], HALF_YEAR_MONTHS)
        self.assertEqual(payload["folds"][0]["train_start"], "2020-10-01")


class TestBuildFoldArgs(unittest.TestCase):
    def _base(self):
        from train import parse_args

        return parse_args([])

    def test_fold_window_applied_and_test_blinded(self):
        base = self._base()
        fold = get_fold("F7")
        args = build_fold_args(base, fold, seed=123, patience=5, epochs=50, lr=3e-4,
                               batch_size=256, num_workers=0)
        self.assertEqual((args.train_start, args.train_end),
                         (fold.train_start, fold.train_end))
        self.assertEqual((args.val_start, args.val_end), (fold.val_start, fold.val_end))
        # TEST 窗刻意为 None：训练栈拿不到 test 日期
        self.assertIsNone(args.test_start)
        self.assertIsNone(args.test_end)
        self.assertEqual(args.seed, 123)
        self.assertEqual(args.label_mode, "excess")
        self.assertEqual(args.normalize, "relative")
        self.assertTrue(args.cs_rank)
        self.assertTrue(args.mkt_factors)

    def test_base_args_not_mutated(self):
        base = self._base()
        snapshot = dict(vars(base))
        build_fold_args(base, get_fold("F1"), seed=42, patience=5, epochs=1, lr=3e-4,
                        batch_size=8, num_workers=0)
        self.assertEqual(snapshot, dict(vars(base)))

    def test_half_year_fold_window_applied(self):
        base = self._base()
        fold = folds_for_protocol("half_year")[0]
        args = build_fold_args(base, fold, seed=42, patience=5, epochs=1, lr=3e-4,
                               batch_size=8, num_workers=0)
        self.assertEqual((args.train_start, args.train_end), ("2020-10-01", "2021-03-31"))


class _FakeGroup(dict):
    pass


class _FakeDataset:
    """最小 dataset 替身：只提供 index/groups/config.seq_len。"""

    def __init__(self, seq_len: int):
        self.config = type("Cfg", (), {"seq_len": seq_len})()
        self.groups = {}
        self.index = []

    def add(self, code: str, dates, rets):
        self.groups[code] = _FakeGroup(kline_time=np.asarray(dates, dtype="datetime64[ns]"),
                                       future_ret=np.asarray(rets, dtype=np.float64))
        for start in range(len(dates) - self.config.seq_len + 1):
            self.index.append((code, start))


class TestValTargets(unittest.TestCase):
    def test_alignment_uses_label_position(self):
        ds = _FakeDataset(seq_len=3)
        dates = np.array(["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04"],
                         dtype="datetime64[D]")
        ds.add("000001", dates, [0.1, 0.2, 0.3, 0.4])
        out_dates, out_rets = _val_targets(ds)
        # 两个窗口：start=0 → label_pos=2；start=1 → label_pos=3
        self.assertEqual(len(out_dates), 2)
        self.assertEqual(out_dates[0], np.datetime64("2024-01-03"))
        self.assertEqual(out_dates[1], np.datetime64("2024-01-04"))
        np.testing.assert_allclose(out_rets, [0.3, 0.4])


class TestAcceptanceSplit(unittest.TestCase):
    """验收折/诊断折划分（预注册 §2.1）：test 窗触达烧样本红线的折不得进入验收。"""

    def test_acceptance_folds_all_end_before_burned_sample(self):
        for fold in ACCEPTANCE_FOLDS:
            self.assertLess(fold.test_end, BURNED_SAMPLE_START, f"{fold.name} 不应为验收折")

    def test_diagnostic_folds_are_exactly_the_rest(self):
        self.assertEqual(ACCEPTANCE_FOLD_NAMES, ("F1", "F2", "F3", "F4", "F5", "F6", "F7", "F8"))
        self.assertEqual(tuple(f.name for f in DIAGNOSTIC_FOLDS), ("F9", "F10"))
        self.assertEqual(len(ACCEPTANCE_FOLDS) + len(DIAGNOSTIC_FOLDS), len(FOLDS))

    def test_acceptance_coverage_is_contiguous(self):
        """验收折的 test 窗必须首尾相接，覆盖 2021-10-01 ~ 2025-09-30。"""
        ordered = sorted(ACCEPTANCE_FOLDS, key=lambda f: f.test_start)
        self.assertEqual(ordered[0].test_start, "2021-10-01")
        self.assertEqual(ordered[-1].test_end, "2025-09-30")
        for prev, nxt in zip(ordered, ordered[1:], strict=False):
            self.assertEqual(prev.test_end, _minus_one_day(nxt.test_start))


def _minus_one_day(value: str) -> str:
    from datetime import date, timedelta

    return (date.fromisoformat(value) - timedelta(days=1)).isoformat()


class TestDailyRankIc(unittest.TestCase):
    def test_mean_over_days_and_min_size_filter(self):
        # 两日各 40 样本：第 1 日完全同序（IC=1），第 2 日完全逆序（IC=-1）
        dates = np.array(["2024-01-01"] * 40 + ["2024-01-02"] * 40, dtype="datetime64[D]")
        base = np.arange(40, dtype=np.float64)
        scores = np.concatenate([base, base])
        rets = np.concatenate([base, -base])
        ic, days = _daily_rank_ic(dates, scores, rets)
        self.assertEqual(days, 2)
        self.assertAlmostEqual(ic, 0.0, places=6)

    def test_small_cross_section_skipped(self):
        dates = np.array(["2024-01-01"] * 5, dtype="datetime64[D]")
        ic, days = _daily_rank_ic(dates, np.arange(5.0), np.arange(5.0))
        self.assertEqual(days, 0)
        self.assertTrue(np.isnan(ic))


if __name__ == "__main__":
    unittest.main()
