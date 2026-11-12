"""v2 全流程编排脚本单测：不训练、不推理、不回测，只验证编排、规则与幂等判定。"""

from __future__ import annotations

import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

from scripts.research import v2_pipeline as vp

# 注入用假交易日历（不依赖 Z: 盘）：2020-10-01~10-08 为国庆休市，
# 声明窗起点 2020-10-01 之后的首个交易日是 2020-10-09。
_FAKE_CALENDAR: tuple[str, ...] = (
    "2020-09-28", "2020-09-29", "2020-09-30",
    "2020-10-09", "2020-10-12", "2020-10-13", "2021-04-01", "2021-10-08",
    "2024-10-08", "2025-09-29", "2025-09-30",
)
_FAKE_FIRST_TRADING_DAY = "2020-10-09"
_FAKE_LAST_TRADING_DAY = "2025-09-30"


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _write_probe_fold(root: Path, tag: str, fold: str, *, best_rank_ic: float,
                      n_train: int = 1000, epoch_seconds: float = 2.0) -> None:
    run_dir = root / tag / fold / "run_s42"
    run_dir.mkdir(parents=True, exist_ok=True)
    _write_json(run_dir / "epoch_metrics.json", {
        "metric": "rank_ic",
        "best_epoch": 3,
        "epochs_run": 4,
        "history": [
            {"epoch": 1, "val_rank_ic": best_rank_ic / 2.0},
            {"epoch": 3, "val_rank_ic": best_rank_ic},
            {"epoch": 4, "val_rank_ic": best_rank_ic / 3.0},
        ],
    })
    _write_json(run_dir / "run_identity.json", {
        "fold": {"name": fold},
        "fold_set": "v2",
        "n_train": n_train,
    })
    # 两条 epoch 行间隔 epoch_seconds，供单 epoch 墙钟估计。
    (run_dir / "training.log").write_text(
        "2026-11-09 10:00:00,000 [INFO] epoch 1/50 train_loss=1\n"
        f"2026-11-09 10:00:{int(epoch_seconds):02d},000 [INFO] epoch 2/50 train_loss=1\n",
        encoding="utf-8")


def _write_window_counts(counts_dir: Path, cap_label: str, total_windows: int) -> None:
    folds = {name: {"windows_after_downsample": total_windows // 10}
             for name in vp.FOLD_NAMES_V2}
    _write_json(counts_dir / f"v2_cap_probe_{cap_label}.json", {
        "max_windows_per_code": cap_label, "folds": folds})


def _make_cap_scenario(root: Path, *, f1_rank_ic: dict[str, float],
                       f10_rank_ic: dict[str, float],
                       totals: dict[str, int]) -> tuple[Path, Path]:
    """构造 F1（选参）与 F10（诊断）两折的 cap_probe 产物。

    ``f1_rank_ic`` 决定选参结果，``f10_rank_ic`` 只影响诊断字段，不得影响选定。
    """
    probe = root / "cap_probe"
    counts = root / "logs"
    for label in ("250", "500", "None"):
        _write_probe_fold(probe, f"F1_cap{label}", "F1", best_rank_ic=f1_rank_ic[label])
        _write_probe_fold(probe, f"F10_cap{label}", "F10",
                          best_rank_ic=f10_rank_ic[label])
        _write_window_counts(counts, label.lower(), totals[label])
    return probe, counts


def _write_prereg(path: Path, text: str) -> Path:
    path.write_text(text, encoding="utf-8")
    return path


_PREREG_OK = "预注册：可行档中取 F1 val RankIC 最高者；F10 val 不参与全局选参。\n"


class TestSelectCap(unittest.TestCase):
    def _select(self, root: Path, probe: Path, counts: Path, **kwargs) -> dict:
        prereg = _write_prereg(root / "prereg.md", kwargs.pop("prereg_text", _PREREG_OK))
        return vp.select_cap(cap_probe_root=probe, window_counts_dir=counts,
                             epoch_budget=10, budget_hours=24.0,
                             selection_path=root / "sel.json", prereg_path=prereg,
                             **kwargs)

    def test_highest_f1_rank_ic_among_feasible_wins(self):
        """三档 F1/F10 齐全 → 选 F1 val RankIC 最高者（F10 指标不参与）。"""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            probe, counts = _make_cap_scenario(
                root,
                f1_rank_ic={"250": 0.09, "500": 0.11, "None": 0.20},
                f10_rank_ic={"250": 0.30, "500": 0.05, "None": 0.01},
                totals={"250": 10_000, "500": 20_000, "None": 30_000},
            )
            result = self._select(root, probe, counts)
            self.assertTrue(result["decided"])
            self.assertIsNone(result["selected_cap"])
            self.assertEqual(result["selected_cap_label"], "None")
            self.assertEqual(result["primary_fold"], "F1")
            self.assertEqual(result["diagnostic_fold"], "F10")
            self.assertEqual(result["selection_basis"], "F1_val_rank_ic")
            self.assertFalse(result["cross_window_generalization_verified"])
            self.assertTrue(result["caps"]["None"]["selection_eligible"])
            self.assertEqual(result["caps"]["None"]["selection_rank_ic"], 0.20)
            self.assertIsNone(result["selected_cap"])

    def test_f1_highest_but_over_budget_is_excluded(self):
        """cap=None F1 最高但外推超预算 → 排除原因为 over_budget，选次高 F1 档。"""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            probe, counts = _make_cap_scenario(
                root,
                f1_rank_ic={"250": 0.09, "500": 0.11, "None": 0.20},
                f10_rank_ic={"250": 0.09, "500": 0.11, "None": 0.20},
                totals={"250": 10_000, "500": 20_000, "None": 100_000_000},
            )
            result = self._select(root, probe, counts)
            self.assertTrue(result["decided"])
            self.assertEqual(result["selected_cap"], 500)
            none_item = result["caps"]["None"]
            self.assertFalse(none_item["feasible"])
            self.assertNotEqual(none_item["feasibility_evidence"], "missing")
            self.assertEqual(none_item["excluded_reason"], vp.EXCLUDED_OVER_BUDGET)
            self.assertNotIn(vp.EXCLUDED_INSUFFICIENT_EVIDENCE,
                             none_item["excluded_reasons"])
            self.assertEqual(result["excluded"][vp.EXCLUDED_OVER_BUDGET], ["None"])

    def test_missing_f1_blocks_cap_even_if_f10_complete(self):
        """某档 F1 缺失 → 该档不可选（即使 F10 齐全且 F10 指标最高）。"""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            probe, counts = _make_cap_scenario(
                root,
                f1_rank_ic={"250": 0.09, "500": 0.11, "None": 0.20},
                f10_rank_ic={"250": 0.01, "500": 0.02, "None": 0.99},
                totals={"250": 10_000, "500": 20_000, "None": 30_000},
            )
            (probe / "F1_capNone" / "F1" / "run_s42" / "epoch_metrics.json").unlink()
            result = self._select(root, probe, counts)
            self.assertTrue(result["decided"])
            self.assertEqual(result["selected_cap"], 500)
            none_item = result["caps"]["None"]
            self.assertFalse(none_item["primary_fold_complete"])
            self.assertFalse(none_item["selection_eligible"])
            self.assertIsNone(none_item["selection_rank_ic"])
            self.assertEqual(none_item["excluded_reason"],
                             vp.EXCLUDED_INSUFFICIENT_EVIDENCE)

    def test_missing_f10_measurement_blocks_entire_decision(self):
        """任一档 F10 缺实测（run_identity + training.log 均无）→ 整体不定选。"""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            probe, counts = _make_cap_scenario(
                root,
                f1_rank_ic={"250": 0.05, "500": 0.08, "None": 0.20},
                f10_rank_ic={"250": 0.05, "500": 0.08, "None": 0.20},
                totals={"250": 10_000, "500": 20_000, "None": 30_000},
            )
            run_dir = probe / "F10_capNone" / "F10" / "run_s42"
            (run_dir / "training.log").unlink()
            (run_dir / "run_identity.json").unlink()
            result = self._select(root, probe, counts)
            self.assertFalse(result["decided"])
            self.assertIsNone(result["selected_cap"])
            none_item = result["caps"]["None"]
            self.assertTrue(none_item["primary_fold_complete"])
            self.assertEqual(none_item["selection_rank_ic"], 0.20)
            self.assertEqual(none_item["feasibility_evidence"], "missing")
            self.assertFalse(none_item["selection_eligible"])
            self.assertIn(vp.EXCLUDED_INSUFFICIENT_EVIDENCE,
                          none_item["excluded_reasons"])
            self.assertNotIn(vp.EXCLUDED_OVER_BUDGET, none_item["excluded_reasons"])

    def test_only_first_finished_cap_does_not_win(self):
        """只有 250 有 F10 实测、其余缺失，且 F1 最高为 None → 不得选 250。"""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            probe, counts = _make_cap_scenario(
                root,
                f1_rank_ic={"250": 0.099923, "500": 0.094369, "None": 0.106013},
                f10_rank_ic={"250": 0.12, "500": 0.12, "None": 0.12},
                totals={"250": 10_000, "500": 20_000, "None": 30_000},
            )
            for label in ("500", "None"):
                run_dir = probe / f"F10_cap{label}" / "F10" / "run_s42"
                (run_dir / "training.log").unlink()
                (run_dir / "run_identity.json").unlink()
            result = self._select(root, probe, counts)
            self.assertFalse(result["decided"])
            self.assertIsNone(result["selected_cap"])
            self.assertEqual(sorted(result["blocking"]["missing_evidence"]),
                             ["500", "None"])
            self.assertEqual(result["blocking"]["over_budget"], [])
            self.assertEqual(sorted(result["excluded"][vp.EXCLUDED_INSUFFICIENT_EVIDENCE]),
                             ["500", "None"])
            self.assertEqual(result["next_action"],
                             "先完成 F10 三档训练再重跑 select-cap")
            self.assertIn("缺 F10 实测证据", result["reason"])

    def test_over_budget_picks_among_remaining_by_f1(self):
        """三档 F10 实测齐全但 None 外推 30h → 仅 None 判 over_budget，其余按 F1 选。"""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            probe, counts = _make_cap_scenario(
                root,
                f1_rank_ic={"250": 0.05, "500": 0.08, "None": 0.20},
                f10_rank_ic={"250": 0.05, "500": 0.08, "None": 0.20},
                # None 1,000,000 窗口 × (2s/1000) × 10ep ≈ 5.56h；用 10,000,000 拉到 55.6h。
                totals={"250": 10_000, "500": 20_000, "None": 10_000_000},
            )
            result = self._select(root, probe, counts)
            self.assertTrue(result["decided"])
            self.assertEqual(result["selected_cap"], 500)
            self.assertEqual(result["blocking"]["over_budget"], ["None"])
            self.assertEqual(result["blocking"]["missing_evidence"], [])
            self.assertEqual(result["excluded"][vp.EXCLUDED_OVER_BUDGET], ["None"])
            self.assertEqual(result["excluded"][vp.EXCLUDED_INSUFFICIENT_EVIDENCE], [])
            none_item = result["caps"]["None"]
            self.assertEqual(none_item["feasibility_evidence"], "measured")
            self.assertFalse(none_item["feasible"])

    def test_decided_with_missing_evidence_raises(self):
        """人为构造 decided=True 但某档 feasibility_evidence="missing" → raise。"""
        payload = {
            "250": {"feasibility_evidence": "measured"},
            "500": {"feasibility_evidence": "measured"},
            "None": {"feasibility_evidence": "missing"},
        }
        with self.assertRaises(RuntimeError) as ctx:
            vp._assert_decision_consistent(True, payload)
        self.assertIn("缺 F10 实测证据", str(ctx.exception))
        # decided=False 时不得 raise。
        vp._assert_decision_consistent(False, payload)

    def test_tie_on_f1_rank_ic_picks_larger_cap(self):
        """F1 val RankIC 并列时取更大 cap（None > 500 > 250）。"""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            probe, counts = _make_cap_scenario(
                root,
                f1_rank_ic={"250": 0.05, "500": 0.12, "None": 0.12},
                f10_rank_ic={"250": 0.05, "500": 0.50, "None": 0.01},
                totals={"250": 10_000, "500": 20_000, "None": 30_000},
            )
            result = self._select(root, probe, counts)
            self.assertTrue(result["decided"])
            self.assertIsNone(result["selected_cap"])
            self.assertEqual(result["selected_cap_label"], "None")

    def test_f1_not_f10_decides_selection(self):
        """反例回归：F1 最高为 250、F10 val RankIC 最高为 None → 必须选 250。"""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            probe, counts = _make_cap_scenario(
                root,
                f1_rank_ic={"250": 0.30, "500": 0.10, "None": 0.01},
                f10_rank_ic={"250": 0.01, "500": 0.10, "None": 0.90},
                totals={"250": 10_000, "500": 20_000, "None": 30_000},
            )
            result = self._select(root, probe, counts)
            self.assertTrue(result["decided"])
            self.assertEqual(result["selected_cap"], 250)
            # 诊断字段保留旧口径均值，但显式标注不参与选参。
            self.assertTrue(result["caps"]["None"]["not_used_for_selection"])
            self.assertIsNotNone(
                result["caps"]["None"]["diagnostic_mean_val_rank_ic"])

    def test_diagnostic_mean_is_disclosure_only(self):
        """旧两端点均值只作披露：cap=250 的均值最高（0.495），但选参仍按 F1 取 None。"""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            probe, counts = _make_cap_scenario(
                root,
                f1_rank_ic={"250": 0.09, "500": 0.11, "None": 0.20},
                f10_rank_ic={"250": 0.90, "500": 0.05, "None": 0.01},
                totals={"250": 10_000, "500": 20_000, "None": 30_000},
            )
            result = self._select(root, probe, counts)
            self.assertIsNone(result["selected_cap"])
            self.assertAlmostEqual(
                result["caps"]["250"]["diagnostic_mean_val_rank_ic"], 0.495)
            # 旧口径下 250 的均值最高；若仍按均值决策就会选 250 —— 断言没有。
            self.assertGreater(result["caps"]["250"]["diagnostic_mean_val_rank_ic"],
                               result["caps"]["None"]["diagnostic_mean_val_rank_ic"])
            self.assertTrue(result["caps"]["250"]["not_used_for_selection"])

    def test_all_endpoints_missing_blocks_decision(self):
        """端点未齐 → 排除原因为 insufficient_evidence，绝不是 over_budget。"""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            probe, counts = _make_cap_scenario(
                root,
                f1_rank_ic={"250": 0.09, "500": 0.11, "None": 0.20},
                f10_rank_ic={"250": 0.09, "500": 0.11, "None": 0.20},
                totals={"250": 10_000, "500": 20_000, "None": 30_000},
            )
            for label in ("250", "500", "None"):
                (probe / f"F1_cap{label}" / "F1" / "run_s42" / "epoch_metrics.json").unlink()
            result = self._select(root, probe, counts)
            self.assertFalse(result["decided"])
            self.assertIsNone(result["selected_cap"])
            for label in ("250", "500", "None"):
                self.assertEqual(result["caps"][label]["excluded_reason"],
                                 vp.EXCLUDED_INSUFFICIENT_EVIDENCE)
                self.assertNotIn(vp.EXCLUDED_OVER_BUDGET,
                                 result["caps"][label]["excluded_reasons"])
            self.assertEqual(
                sorted(result["excluded"][vp.EXCLUDED_INSUFFICIENT_EVIDENCE]),
                ["250", "500", "None"])
            self.assertEqual(result["excluded"][vp.EXCLUDED_OVER_BUDGET], [])
            self.assertIn("尚未定选", result["reason"])

    def test_prereg_drift_raises(self):
        """预注册缺「F1 val RankIC 最高」→ 判定文档与代码漂移并 raise。"""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            probe, counts = _make_cap_scenario(
                root,
                f1_rank_ic={"250": 0.09, "500": 0.11, "None": 0.20},
                f10_rank_ic={"250": 0.09, "500": 0.11, "None": 0.20},
                totals={"250": 10_000, "500": 20_000, "None": 30_000},
            )
            with self.assertRaises(RuntimeError) as ctx:
                self._select(root, probe, counts,
                             prereg_text="预注册：F10 只做诊断，不参与全局选参。\n")
            self.assertIn("预注册口径与脚本不一致", str(ctx.exception))

    def test_prereg_missing_file_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            probe, counts = _make_cap_scenario(
                root,
                f1_rank_ic={"250": 0.09, "500": 0.11, "None": 0.20},
                f10_rank_ic={"250": 0.09, "500": 0.11, "None": 0.20},
                totals={"250": 10_000, "500": 20_000, "None": 30_000},
            )
            with self.assertRaises(RuntimeError):
                vp.select_cap(cap_probe_root=probe, window_counts_dir=counts,
                              epoch_budget=10, budget_hours=24.0,
                              selection_path=root / "sel.json",
                              prereg_path=root / "no_such_prereg.md")

    def test_real_prereg_is_consistent(self):
        """仓库内真实预注册必须与脚本口径一致。"""
        vp._assert_prereg_consistent(vp.PREREG_PATH)


class TestSelectCapTestIsolation(unittest.TestCase):
    def test_guard_rejects_test_window_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            forbidden = Path(tmp) / "logs" / "walkforward_v2_fullcalendar_bt" / "F1"
            with self.assertRaises(vp.TestIsolationError):
                vp._guard_read_path(forbidden)

    def test_select_cap_raises_when_reading_test_artifacts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            probe, _counts = _make_cap_scenario(
                root,
                f1_rank_ic={"250": 0.09, "500": 0.11, "None": 0.20},
                f10_rank_ic={"250": 0.09, "500": 0.11, "None": 0.20},
                totals={"250": 10_000, "500": 20_000, "None": 30_000},
            )
            test_dir = root / "walkforward_v2_fullcalendar_bt"
            _write_window_counts(test_dir, "250", 10_000)
            with self.assertRaises(vp.TestIsolationError):
                vp.select_cap(cap_probe_root=probe, window_counts_dir=test_dir,
                              epoch_budget=10, budget_hours=24.0,
                              selection_path=root / "sel.json",
                              prereg_path=vp.PREREG_PATH)


class TestStatus(unittest.TestCase):
    def test_empty_dirs_report_zero(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with redirect_stdout(io.StringIO()):
                status = vp.stage_status(
                    train_root=root / "train", infer_root=root / "infer",
                    bt_root=root / "bt", neighborhood_root=root / "nb",
                    continuous_root=root / "cont", selection_path=root / "sel.json")
            self.assertEqual(status["train"]["count"], 0)
            self.assertEqual(status["infer"]["count"], 0)
            self.assertEqual(status["backtest"]["count"], 0)
            self.assertEqual(status["neighborhood"]["count"], 0)
            self.assertFalse(status["continuous"]["done"])
            self.assertFalse(status["summary"]["summary_json"])
            self.assertFalse(status["cap_selection"]["exists"])


class TestIdempotency(unittest.TestCase):
    def test_train_skips_completed_folds(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for fold in ("F1", "F2"):
                run_dir = root / fold / "run_s42"
                _write_json(run_dir / "run_identity.json",
                            {"fold": fold, **_v2_identity(fold)})
                _write_json(run_dir / "epoch_metrics.json", {
                    "metric": "rank_ic", "best_epoch": 2, "epochs_run": 3,
                    "history": [{"epoch": 2, "val_rank_ic": 0.1}]})
            with mock.patch.object(vp, "run_command",
                                   side_effect=AssertionError("不应调用子进程")):
                progress = vp.run_train(cap=250, folds=["F1", "F2"], out_root=root)
            self.assertEqual(progress["folds"]["F1"]["status"], "skipped")
            self.assertEqual(progress["folds"]["F2"]["status"], "skipped")
            self.assertTrue((root / "train_progress.json").is_file())

    def test_infer_skips_completed_folds(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for fold in ("F1", "F2"):
                fold_dir = root / fold
                fold_dir.mkdir(parents=True)
                (fold_dir / "preds.npz").write_bytes(b"stub")
                _write_json(fold_dir / "preds_meta.json",
                            {"fold": fold, **_v2_identity(fold)})
            with mock.patch.object(vp, "run_command",
                                   side_effect=AssertionError("不应调用子进程")):
                done = vp.run_infer(folds=["F1", "F2"], out_root=root)
            self.assertEqual(done, ["F1", "F2"])

    def test_backtest_skips_completed_folds(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for fold in ("F1", "F2"):
                _write_json(root / fold / "backtest.json",
                            {"fold": fold, **_v2_identity(fold)})
            with mock.patch.object(vp, "run_command",
                                   side_effect=AssertionError("不应调用子进程")):
                done = vp.run_backtest(folds=["F1", "F2"], out_root=root)
            self.assertEqual(done, ["F1", "F2"])


class TestBacktestRoots(unittest.TestCase):
    def test_st_filter_uses_independent_directory(self):
        main_root = vp.backtest_root(False)
        st_root = vp.backtest_root(True)
        self.assertNotEqual(main_root, st_root)
        self.assertEqual(main_root, vp.DEFAULT_BT_ROOT)
        self.assertEqual(st_root, vp.DEFAULT_BT_STFILTER_ROOT)
        self.assertIn("stfilter", st_root.name)

    def test_st_filter_command_targets_stfilter_root(self):
        recorded: list[list[str]] = []

        def _recorder(cmd, *, dry_run=False, cwd=None):
            recorded.append([str(item) for item in cmd])
            return 0

        with tempfile.TemporaryDirectory() as tmp:
            preds_root = Path(tmp) / "preds"
            fold_dir = preds_root / "F1"
            fold_dir.mkdir(parents=True)
            (fold_dir / "preds.npz").write_bytes(b"stub")
            with mock.patch.object(vp, "run_command", side_effect=_recorder):
                vp.run_backtest(folds=["F1"], preds_root=preds_root, with_st_filter=True)
        self.assertEqual(len(recorded), 1)
        cmd = recorded[0]
        self.assertIn("--st-filter", cmd)
        out_root = Path(cmd[cmd.index("--out-root") + 1])
        self.assertEqual(out_root.resolve(), vp.DEFAULT_BT_STFILTER_ROOT.resolve())

    def test_explicit_out_root_with_st_filter_gets_suffix(self):
        explicit = Path("logs") / "walkforward_v2_fullcalendar_bt"
        self.assertEqual(vp.backtest_root(True, explicit),
                         explicit.with_name(explicit.name + "_stfilter"))
        self.assertEqual(vp.backtest_root(False, explicit), explicit)

    def test_main_backtest_does_not_enable_st_filter(self):
        recorded: list[list[str]] = []

        def _recorder(cmd, *, dry_run=False, cwd=None):
            recorded.append([str(item) for item in cmd])
            return 0

        with tempfile.TemporaryDirectory() as tmp:
            preds_root = Path(tmp) / "preds"
            fold_dir = preds_root / "F1"
            fold_dir.mkdir(parents=True)
            (fold_dir / "preds.npz").write_bytes(b"stub")
            bt_root = Path(tmp) / "bt"
            with mock.patch.object(vp, "run_command", side_effect=_recorder):
                vp.run_backtest(folds=["F1"], preds_root=preds_root, out_root=bt_root)
        self.assertNotIn("--st-filter", recorded[0])


def _valid_continuous_payload(**overrides: object) -> dict:
    """构造一份合法的 v2 连续账户产物（供校验用例逐项注入缺陷）。"""
    names = list(vp.FOLD_NAMES_V2)
    payload: dict = {
        "fold_set": "v2",
        "fold_names": names,
        "fold_slices": [{"fold": name} for name in names],
        "signal_start": _FAKE_FIRST_TRADING_DAY,
        "signal_end": _FAKE_LAST_TRADING_DAY,
        "benchmark_declared_span": {"start": _FAKE_FIRST_TRADING_DAY,
                                    "end": _FAKE_LAST_TRADING_DAY},
        "benchmark_strategy_span": {"start": _FAKE_FIRST_TRADING_DAY,
                                    "end": _FAKE_LAST_TRADING_DAY},
        "strategy_span": {"start": _FAKE_FIRST_TRADING_DAY,
                          "end": _FAKE_LAST_TRADING_DAY,
                          "n_days": 10, "n_periods": 9},
        "periods": 9,
    }
    payload.update(overrides)
    return payload


class TestContinuous(unittest.TestCase):
    def _verify(self, path: Path) -> dict:
        return vp._verify_continuous(path, vp.COVERAGE_START_V2, vp.COVERAGE_END_V2,
                                     calendar=_FAKE_CALENDAR)

    def _write(self, tmp: str, **overrides: object) -> Path:
        path = Path(tmp) / "continuous_account.json"
        _write_json(path, _valid_continuous_payload(**overrides))
        return path

    def test_skips_when_account_exists(self):
        with tempfile.TemporaryDirectory() as tmp:
            # 放在与真实产物同形的已知历史 expanding 根下（不写真实 logs/）。
            root = Path(tmp) / "logs" / "walkforward_v2_continuous_fullcalendar"
            _write_json(root / "continuous_account.json",
                        {"signal_start": "x", **_valid_continuous_payload()})
            with mock.patch.object(vp, "run_command",
                                   side_effect=AssertionError("不应调用子进程")):
                out = vp.run_continuous(out_root=root)
            self.assertEqual(out, root / "continuous_account.json")

    def test_valid_v2_payload_passes(self):
        with tempfile.TemporaryDirectory() as tmp:
            payload = self._verify(self._write(tmp))
            self.assertEqual(payload["fold_set"], "v2")
            self.assertEqual(payload["fold_names"], list(vp.FOLD_NAMES_V2))

    def test_missing_fold_set_caveat_constant(self):
        self.assertFalse(hasattr(vp, "CONTINUOUS_FOLD_SET_CAVEAT"))

    def test_rejects_fold_set_d0(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(RuntimeError) as ctx:
                self._verify(self._write(tmp, fold_set="d0"))
            self.assertIn("fold_set", str(ctx.exception))

    def test_rejects_eight_fold_names(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(RuntimeError) as ctx:
                self._verify(self._write(tmp, fold_names=[f"F{i}" for i in range(1, 9)]))
            self.assertIn("fold_names", str(ctx.exception))

    def test_rejects_d0_fold_slices(self):
        with tempfile.TemporaryDirectory() as tmp:
            slices = [{"fold": f"D0-F{i}"} for i in range(1, 9)]
            with self.assertRaises(RuntimeError) as ctx:
                self._verify(self._write(tmp, fold_slices=slices))
            self.assertIn("fold_slices", str(ctx.exception))

    def test_rejects_declared_span_end_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(RuntimeError) as ctx:
                self._verify(self._write(
                    tmp, benchmark_declared_span={"start": _FAKE_FIRST_TRADING_DAY,
                                                 "end": "2026-03-31"}))
            self.assertIn("2026-03-31", str(ctx.exception))

    def test_rejects_declared_span_start_outside_first_day(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(RuntimeError) as ctx:
                self._verify(self._write(
                    tmp, benchmark_declared_span={"start": "2021-10-01",
                                                 "end": _FAKE_LAST_TRADING_DAY}))
            self.assertIn("benchmark_declared_span.start", str(ctx.exception))

    def test_rejects_strategy_span_start_after_first_day(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(RuntimeError) as ctx:
                self._verify(self._write(
                    tmp, strategy_span={"start": "2020-10-12", "end": _FAKE_LAST_TRADING_DAY,
                                        "n_days": 9, "n_periods": 8}, periods=8))
            self.assertIn("strategy_span.start", str(ctx.exception))

    def test_rejects_strategy_span_end_before_last_day(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(RuntimeError) as ctx:
                self._verify(self._write(
                    tmp, strategy_span={"start": _FAKE_FIRST_TRADING_DAY,
                                        "end": "2025-09-29",
                                        "n_days": 9, "n_periods": 8}, periods=8))
            self.assertIn("strategy_span.end", str(ctx.exception))

    def test_rejects_periods_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(RuntimeError) as ctx:
                self._verify(self._write(tmp, periods=10))
            self.assertIn("periods", str(ctx.exception))

    def test_verify_span_mismatch_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(RuntimeError):
                self._verify(self._write(tmp, signal_start="2021-10-01"))

    def test_rejects_calendar_day_start(self):
        """``2020-10-01`` 是国庆休市日：声明窗起点不等于首个交易日。"""
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(RuntimeError) as ctx:
                self._verify(self._write(tmp, signal_start="2020-10-01"))
            message = str(ctx.exception)
            self.assertIn("2020-10-01~2025-09-30", message)
            self.assertIn("2020-10-09~2025-09-30", message)

    def test_rejects_later_than_first_trading_day(self):
        """晚于首个交易日说明缺日，必须报错而不是放行。"""
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(RuntimeError) as ctx:
                self._verify(self._write(tmp, signal_start="2020-10-12"))
            message = str(ctx.exception)
            self.assertIn("2020-10-09", message)
            self.assertIn("2020-10-12", message)

    def test_rejects_end_before_last_trading_day(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(RuntimeError):
                self._verify(self._write(tmp, signal_end="2025-09-29"))

    def test_declared_window_requires_trading_day(self):
        with self.assertRaises(RuntimeError):
            vp.declared_trading_window("2020-10-01", "2020-10-08", calendar=_FAKE_CALENDAR)

    def test_default_calendar_is_injectable(self):
        """不依赖真实 Z: 盘：默认日历读取必须可 monkeypatch。"""
        with tempfile.TemporaryDirectory() as tmp:
            path = self._write(tmp)
            with mock.patch.object(vp, "load_index_trading_days",
                                   return_value=list(_FAKE_CALENDAR)) as loader:
                vp._verify_continuous(path, vp.COVERAGE_START_V2, vp.COVERAGE_END_V2)
            loader.assert_called_once_with()

    def test_run_continuous_dry_run_passes_fold_set_v2(self):
        with tempfile.TemporaryDirectory() as tmp:
            buffer = io.StringIO()
            with redirect_stdout(buffer):
                vp.run_continuous(out_root=Path(tmp) / "out", dry_run=True)
            command = buffer.getvalue()
            self.assertIn("walkforward_continuous", command)
            self.assertIn("--fold-set v2", command)

    def test_run_continuous_verifies_with_injected_calendar(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out_path = root / "out" / "continuous_account.json"

            def _fake_command(cmd, **_: object) -> int:
                _write_json(out_path, _valid_continuous_payload())
                return 0

            preds_root = root / "preds"
            for name in vp.FOLD_NAMES_V2:
                fold_dir = preds_root / name
                fold_dir.mkdir(parents=True, exist_ok=True)
                (fold_dir / "preds.npz").write_bytes(b"stub")
                _write_json(fold_dir / "preds_meta.json",
                            {"fold": name, **_v2_identity(name)})
            with mock.patch.object(vp, "run_command", side_effect=_fake_command), \
                    mock.patch.object(vp, "load_index_trading_days",
                                      return_value=list(_FAKE_CALENDAR)):
                vp.run_continuous(preds_root=preds_root, out_root=root / "out")
            payload = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertEqual(payload["fold_set"], "v2")
            self.assertNotIn("fold_set_caveat", payload)


class TestD0WriteGuard(unittest.TestCase):
    def test_d0_output_rejected(self):
        with self.assertRaises(ValueError):
            vp._assert_not_d0(Path("logs") / "walkforward_d0_fullcalendar_bt" / "summary.json")

    def test_v2_output_allowed(self):
        vp._assert_not_d0(Path("logs") / "walkforward_v2_fullcalendar_bt" / "summary.json")


def _fake_summary(*, pass_folds: int = 9) -> dict:
    names = list(vp.FOLD_NAMES_V2)
    criteria = {
        "c4_pass_folds": pass_folds, "c4_ok": pass_folds >= 8,
        "c5_negative_excess_folds": len(names) - pass_folds, "c5_ok": True,
        "c6_mean_excess_drop_best": 0.01, "c6_ok": True,
        "c7_neighborhood_all_same_sign": True, "c8_spearman_mean": 0.7, "c8_ok": True,
        "c9_plateau_range_max": 0.05, "c9_plateau_range_ok": True,
    }
    per_fold = {}
    for index, name in enumerate(names):
        ok = index < pass_folds
        row = {"c1_return_nonneg": ok, "c2_excess_positive": ok, "c3_holdings_le_10": True}
        per_fold[name] = {"target": dict(row), "rolling": dict(row)}
    return {
        "fold_set": "v2",
        "missing_folds": [],
        "per_fold": per_fold,
        "criteria": {"target": criteria, "rolling": criteria},
    }


def _v2_identity(name: str) -> dict:
    """真实 v2 产物必带的身份块：``fold_set`` + 完整（expanding）fold 窗。"""
    from scripts.research.walkforward_folds_v2 import get_fold_v2

    return {"fold_set": "v2", "fold": get_fold_v2(name).as_dict()}


def _materialize_neighborhood(root: Path) -> None:
    for name in vp.FOLD_NAMES_V2:
        _write_json(root / name / "backtest.json", {"fold": name, **_v2_identity(name)})


def _materialize_backtest(root: Path) -> None:
    for name in vp.FOLD_NAMES_V2:
        _write_json(root / name / "backtest.json", {"fold": name, **_v2_identity(name)})


class TestCriteriaView(unittest.TestCase):
    def test_per_fold_criteria_reflect_every_fold(self):
        view = vp._criteria_view(_fake_summary(pass_folds=9), "target", False)
        ids = {item["id"]: item for item in view["criteria"]}
        self.assertFalse(ids[1]["ok"])  # 有 1 折收益为负
        self.assertEqual(sum(ids[1]["detail"].values()), 9)
        self.assertTrue(ids[4]["ok"])
        self.assertFalse(ids[10]["ok"])  # 因果性未确认
        self.assertFalse(view["all_passed"])
        self.assertTrue(view["gates_passed"])

    def test_all_ten_pass_requires_causality(self):
        view = vp._criteria_view(_fake_summary(pass_folds=10), "target", True)
        self.assertTrue(view["all_passed"])


class TestSummaryHardGate(unittest.TestCase):
    def test_missing_neighborhood_refuses_without_fallback(self):
        """邻域不齐即拒绝，且绝不回退 18 点主网格。"""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _materialize_backtest(root / "bt")
            buffer = io.StringIO()
            with redirect_stderr(buffer):
                result = vp.run_summary(bt_root=root / "bt",
                                        neighborhood_root=root / "nb")
            self.assertIsNone(result)
            self.assertIn("请先跑 neighborhood", buffer.getvalue())
            self.assertFalse((root / "bt" / "verdict.json").exists())

    def test_missing_backtest_returns_none(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _materialize_neighborhood(root / "nb")
            buffer = io.StringIO()
            with redirect_stderr(buffer):
                result = vp.run_summary(bt_root=root / "bt",
                                        neighborhood_root=root / "nb")
            self.assertIsNone(result)
            self.assertIn("没有任何验收折", buffer.getvalue())

    def test_verdict_contains_protocol_and_fingerprints(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _materialize_backtest(root / "bt")
            _materialize_neighborhood(root / "nb")
            fake_causality = {
                "modules": {module: {"module": module, "returncode": 0, "ok": True,
                                     "tests_run": 1, "tail": []}
                            for module in vp.CAUSALITY_EVIDENCE_MODULES},
                "all_ok": True,
            }
            with (
                mock.patch("scripts.research.walkforward_eval.summarize",
                           side_effect=[_fake_summary(pass_folds=10),   # main
                                        _fake_summary(pass_folds=8)]),  # neighborhood
                mock.patch.object(vp, "collect_causality_evidence",
                                  return_value=fake_causality),
            ):
                verdict = vp.run_summary(bt_root=root / "bt",
                                         neighborhood_root=root / "nb")
            self.assertIsNotNone(verdict)
            self.assertEqual(verdict["protocol"], "v2")
            self.assertEqual(verdict["prereg_path"], str(vp.PREREG_PATH))
            self.assertIsNotNone(verdict["prereg_sha256"])
            self.assertEqual(len(verdict["prereg_sha256"]), 64)
            fingerprints = verdict["source_fingerprints"]
            for relative in vp.SOURCE_FINGERPRINT_FILES:
                self.assertIn(relative, fingerprints)
                self.assertEqual(len(fingerprints[relative]["sha256"]), 64)
            self.assertEqual(verdict["criteria_source"], "neighborhood")
            self.assertIn("causality_evidence", verdict)
            self.assertTrue((root / "bt" / "verdict.json").is_file())

    def test_verdict_transcribes_tax_identity_from_summary(self):
        """两根口径一致时 ``verdict`` 原样转述，且不向 summarize 传断言。"""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _materialize_backtest(root / "bt")
            _materialize_neighborhood(root / "nb")
            main_summary = {**_fake_summary(pass_folds=10),
                            "dividend_tax_policy": "pretax",
                            "dividend_tax_policy_source": "fold_artifacts",
                            "dividend_tax_policy_per_fold": {"F1": "pretax"},
                            "dividend_tax_policy_assumed_default_folds": []}
            pre_summary = {**_fake_summary(pass_folds=8),
                           "dividend_tax_policy": "pretax",
                           "dividend_tax_policy_source": "fold_artifacts",
                           "dividend_tax_policy_per_fold": {"F1": "pretax"},
                           "dividend_tax_policy_assumed_default_folds": []}
            fake_causality = {
                "modules": {module: {"module": module, "returncode": 0, "ok": True,
                                     "tests_run": 1, "tail": []}
                            for module in vp.CAUSALITY_EVIDENCE_MODULES},
                "all_ok": True,
            }
            with (
                mock.patch("scripts.research.walkforward_eval.summarize",
                           side_effect=[main_summary, pre_summary]) as fake,
                mock.patch.object(vp, "collect_causality_evidence",
                                  return_value=fake_causality),
            ):
                verdict = vp.run_summary(bt_root=root / "bt",
                                         neighborhood_root=root / "nb")
            self.assertIsNotNone(verdict)
            self.assertEqual(verdict["dividend_tax_policy"], "pretax")
            self.assertEqual(verdict["dividend_tax_policy_source"], "fold_artifacts")
            # 本工具只汇总不声明：不得向 summarize 传税口径断言。
            for call in fake.call_args_list:
                self.assertNotIn("dividend_tax_policy", call.kwargs)

    def _run_with_policies(self, main_policy, pre_policy):
        """两根各给一份 summary，返回 run_summary 的结果（异常原样冒出）。"""
        fake_causality = {
            "modules": {module: {"module": module, "returncode": 0, "ok": True,
                                 "tests_run": 1, "tail": []}
                        for module in vp.CAUSALITY_EVIDENCE_MODULES},
            "all_ok": True,
        }
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _materialize_backtest(root / "bt")
            _materialize_neighborhood(root / "nb")
            main_summary = {**_fake_summary(pass_folds=10),
                            "dividend_tax_policy": main_policy,
                            "dividend_tax_policy_source": "fold_artifacts",
                            "dividend_tax_policy_per_fold": {"F1": main_policy},
                            "dividend_tax_policy_assumed_default_folds": []}
            pre_summary = {**_fake_summary(pass_folds=8),
                           "dividend_tax_policy": pre_policy,
                           "dividend_tax_policy_source": "fold_artifacts",
                           "dividend_tax_policy_per_fold": {"F1": pre_policy},
                           "dividend_tax_policy_assumed_default_folds": []}
            with (
                mock.patch("scripts.research.walkforward_eval.summarize",
                           side_effect=[main_summary, pre_summary]),
                mock.patch.object(vp, "collect_causality_evidence",
                                  return_value=fake_causality),
            ):
                return vp.run_summary(bt_root=root / "bt",
                                      neighborhood_root=root / "nb")

    def test_cross_root_tax_mismatch_main_pretax_raises(self):
        with self.assertRaises(ValueError) as ctx:
            self._run_with_policies("pretax", "cash_dividend_20pct_stress")
        message = str(ctx.exception)
        self.assertIn("pretax", message)
        self.assertIn("cash_dividend_20pct_stress", message)
        self.assertIn("main_root", message)
        self.assertIn("pre_root", message)

    def test_cross_root_tax_mismatch_main_stress_raises(self):
        with self.assertRaises(ValueError) as ctx:
            self._run_with_policies("cash_dividend_20pct_stress", "pretax")
        message = str(ctx.exception)
        self.assertIn("pretax", message)
        self.assertIn("cash_dividend_20pct_stress", message)

    def test_uniform_pretax_roots_write_verdict(self):
        verdict = self._run_with_policies("pretax", "pretax")
        self.assertIsNotNone(verdict)
        for key in ("dividend_tax_policy", "dividend_tax_policy_source",
                    "dividend_tax_policy_per_fold",
                    "dividend_tax_policy_assumed_default_folds"):
            self.assertIn(key, verdict)
        self.assertEqual(verdict["dividend_tax_policy"], "pretax")

    def test_uniform_stress_roots_write_verdict(self):
        verdict = self._run_with_policies(
            "cash_dividend_20pct_stress", "cash_dividend_20pct_stress")
        self.assertIsNotNone(verdict)
        self.assertEqual(verdict["dividend_tax_policy"],
                         "cash_dividend_20pct_stress")

    def test_same_root_does_not_raise_on_self_consistency(self):
        """同一根仅有一份口径，不构成跨根混用，不得误报。"""
        same = Path("logs") / "walkforward_v2_halfyear_fullcalendar_bt"
        self.assertEqual(
            vp._check_cross_root_tax_consistency(
                {"dividend_tax_policy": "pretax"},
                {"dividend_tax_policy": "pretax"},
                same, same),
            "pretax")

    def test_causality_verified_rejected_when_module_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _materialize_backtest(root / "bt")
            _materialize_neighborhood(root / "nb")
            failing = {module: {"module": module, "returncode": 1, "ok": False,
                                "tests_run": 1, "tail": []}
                       for module in vp.CAUSALITY_EVIDENCE_MODULES}
            with (
                mock.patch("scripts.research.walkforward_eval.summarize",
                           side_effect=[_fake_summary(), _fake_summary()]),
                mock.patch.object(vp, "collect_causality_evidence",
                                  return_value={"modules": failing, "all_ok": False}),
            ):
                with self.assertRaises(ValueError) as ctx:
                    vp.run_summary(bt_root=root / "bt", neighborhood_root=root / "nb",
                                   causality_verified=True)
            self.assertIn("causality-verified", str(ctx.exception))


class TestCausalityEvidenceModules(unittest.TestCase):
    def test_fixed_module_list(self):
        self.assertEqual(vp.CAUSALITY_EVIDENCE_MODULES, (
            "tests.unit.data.test_identity",
            "tests.unit.data.test_causality_truncation",
            "tests.unit.scripts.test_walkforward_signals",
            "tests.unit.data.test_transform_kernel",
        ))

    def test_run_unittest_module_records_result(self):
        result = vp.run_unittest_module(
            "tests.unit.scripts.test_walkforward_folds_v2")
        self.assertEqual(result["module"], "tests.unit.scripts.test_walkforward_folds_v2")
        self.assertTrue(result["ok"])
        self.assertGreater(result["tests_run"], 0)


class TestAllRequiresCapDecision(unittest.TestCase):
    def test_all_exits_when_cap_not_decided(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            selection = root / "sel.json"
            _write_json(selection, {"decided": False, "selected_cap": None})
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                rc = vp.run_all(selection_path=selection, dry_run=True,
                                cap_probe_root=root / "probe",
                                window_counts_dir=root / "counts",
                                train_root=root / "train", infer_root=root / "infer",
                                bt_root=root / "bt", continuous_root=root / "cont",
                                neighborhood_root=root / "nb")
            self.assertEqual(rc, 2)
            self.assertFalse((root / "train").exists())


if __name__ == "__main__":
    unittest.main()
