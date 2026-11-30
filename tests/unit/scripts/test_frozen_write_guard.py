"""冻结产物写保护单测：全部用 tmp 目录，绝不写 ``logs/``。

事故背景：``walkforward_eval --summary --out-root logs/walkforward_d0_fullcalendar_bt``
覆盖了冻结 D0 的 ``summary.json``。本文件锁定代码级防护：冻结前缀下的任何写入必须
显式 ``allow_frozen`` / ``--allow-frozen-write`` 才放行。
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from scripts.research import run_fingerprint as rf
from scripts.research import v2_pipeline as vp
from scripts.research import walkforward_eval as wf


class TestAssertWritable(unittest.TestCase):
    def test_frozen_d0_bt_summary_is_blocked(self):
        with self.assertRaises(rf.FrozenPathWriteError):
            rf.assert_writable("logs/walkforward_d0_fullcalendar_bt/summary.json")

    def test_allow_frozen_passes(self):
        path = rf.assert_writable(
            "logs/walkforward_d0_fullcalendar_bt/summary.json", allow_frozen=True)
        self.assertEqual(path, Path("logs/walkforward_d0_fullcalendar_bt/summary.json"))

    def test_v2_path_is_writable(self):
        path = rf.assert_writable("logs/walkforward_v2/summary.json")
        self.assertEqual(path, Path("logs/walkforward_v2/summary.json"))

    def test_prefix_boundary_does_not_hit_d0x(self):
        # ``logs/walkforward_d0`` 不得误伤同名前缀的其它目录。
        path = rf.assert_writable("logs/walkforward_d0x/foo.json")
        self.assertEqual(path, Path("logs/walkforward_d0x/foo.json"))

    def test_keep_baseline_is_blocked(self):
        with self.assertRaises(rf.FrozenPathWriteError):
            rf.assert_writable("logs/KEEP/baseline/x.json")

    def test_is_frozen_path_matches_prefixes(self):
        for prefix in rf.FROZEN_PATH_PREFIXES:
            self.assertTrue(rf.is_frozen_path(f"{prefix}/probe.json"))
        self.assertFalse(rf.is_frozen_path("logs/walkforward_v2/probe.json"))
        self.assertFalse(rf.is_frozen_path("logs/KEEPX/probe.json"))
        # 绝对路径同样命中（前缀后接 / 的段边界判定）。
        absolute = Path.cwd() / "logs" / "walkforward_d0" / "summary.json"
        self.assertTrue(rf.is_frozen_path(absolute))


class TestWriteFingerprintGuard(unittest.TestCase):
    def test_write_fingerprint_into_frozen_dir_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            frozen_dir = Path(tmp) / "logs" / "walkforward_d0_fullcalendar_bt"
            with mock.patch.object(rf, "FROZEN_PATH_PREFIXES",
                                   (frozen_dir.as_posix(),)):
                with self.assertRaises(rf.FrozenPathWriteError):
                    rf.write_fingerprint(frozen_dir, root=tmp)
            self.assertFalse((frozen_dir / "source_fingerprint.json").exists())

    def test_write_fingerprint_allow_frozen_writes(self):
        with tempfile.TemporaryDirectory() as tmp:
            frozen_dir = Path(tmp) / "logs" / "KEEP"
            with mock.patch.object(rf, "FROZEN_PATH_PREFIXES",
                                   (frozen_dir.as_posix(),)):
                path = rf.write_fingerprint(frozen_dir, root=tmp, allow_frozen=True)
            self.assertTrue(path.is_file())
            self.assertEqual(json.loads(path.read_text(encoding="utf-8"))["extra"], {})


def _minimal_payload(fold_set: str = "d0", name: str = "F1") -> dict:
    """单折 backtest.json 的最小可判据结构（D0 主参数 (100, 500) 必需）。

    同时带真实产物固有的身份块（``fold_set`` + 完整 ``fold`` 窗），使协议溯源
    可核；缺它会被身份校验判为「无法溯源」。
    """
    from scripts.research.walkforward_folds import get_fold
    from scripts.research.walkforward_folds_v2 import get_fold_v2

    fold = get_fold_v2(name) if fold_set == "v2" else get_fold(name)
    target_rows = [
        {"target_size": size, "sell_buffer": buffer, "excess": 0.05,
         "annualized_return": 0.1, "peak_holdings": 10}
        for size, buffer in ((100, 500), (80, 500), (120, 500),
                             (100, 200), (100, 0), (80, 200), (120, 200))
    ]
    rolling_rows = [
        {"top_n": top_n, "excess": 0.01, "annualized_return": 0.1, "peak_holdings": 10}
        for top_n in (8, 9, 10, 11, 12)
    ]
    primary_target = {"annualized_return": 0.1, "total_return": 0.1, "excess": 0.05,
                      "peak_holdings": 10}
    primary_rolling = {"annualized_return": 0.1, "total_return": 0.1, "excess": 0.05,
                       "peak_holdings": 10}
    return {
        "primary": {"target": primary_target, "rolling": primary_rolling},
        "benchmark": {"declared": {"n_periods": 120, "annual": 0.01},
                      "actual": {"n_periods": 120, "annual": 0.01}},
        "grid": {"target": target_rows, "rolling": rolling_rows},
        "fold_set": fold_set,
        "fold": fold.as_dict(),
    }


class TestSummarizeGuard(unittest.TestCase):
    def _materialize(self, root: Path, names: tuple[str, ...] = ("F1",)) -> None:
        for name in names:
            path = root / name / "backtest.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(_minimal_payload("d0", name)), encoding="utf-8")

    def test_summarize_frozen_out_root_raises(self):
        """monkeypatch 冻结前缀，构造 frozen out_root → 计算后写盘前 raise。"""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "logs" / "walkforward_d0_fullcalendar_bt"
            self._materialize(root)
            with mock.patch.object(rf, "FROZEN_PATH_PREFIXES", (root.as_posix(),)):
                with self.assertRaises(rf.FrozenPathWriteError):
                    wf.summarize(str(root), fold_set="d0")
            # 不得留下任何 summary.json（写保护在写盘前生效）。
            self.assertFalse((root / "summary.json").exists())

    def test_summarize_allow_frozen_write_passes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "logs" / "walkforward_d0_fullcalendar_bt"
            self._materialize(root)
            with mock.patch.object(rf, "FROZEN_PATH_PREFIXES", (root.as_posix(),)):
                summary = wf.summarize(str(root), fold_set="d0", allow_frozen_write=True)
            self.assertTrue((root / "summary.json").is_file())
            self.assertEqual(summary["fold_set"], "d0")

    def test_cli_rejects_frozen_out_root(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "logs" / "walkforward_d0_fullcalendar_bt"
            self._materialize(root)
            with mock.patch.object(rf, "FROZEN_PATH_PREFIXES", (root.as_posix(),)):
                rc = wf.main(["--summary", "--out-root", str(root)])
            self.assertEqual(rc, 2)


class TestV2PipelineGuard(unittest.TestCase):
    def test_assert_not_d0_delegates_to_run_fingerprint(self):
        with self.assertRaises(ValueError):
            vp._assert_not_d0(Path("logs") / "walkforward_d0_fullcalendar_bt"
                              / "summary.json")
        # 非冻结路径不 raise。
        vp._assert_not_d0(Path("logs") / "walkforward_v2_fullcalendar_bt" / "summary.json")

    def test_frozen_prefixes_single_source_of_truth(self):
        """v2_pipeline 不再自持写前缀清单，与 run_fingerprint 同源。"""
        self.assertFalse(hasattr(vp, "FORBIDDEN_WRITE_PREFIXES"))
        self.assertEqual(rf.FROZEN_PATH_PREFIXES, (
            "logs/walkforward_d0",
            "logs/walkforward_d0_fullcalendar",
            "logs/walkforward_d0_fullcalendar_bt",
            "logs/walkforward_d0_continuous_fullcalendar",
            "logs/KEEP",
        ))

    def test_run_summary_rejects_frozen_bt_root(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "logs" / "walkforward_d0_fullcalendar_bt"
            self._materialize(root)
            with mock.patch.object(rf, "FROZEN_PATH_PREFIXES", (root.as_posix(),)):
                with self.assertRaises(rf.FrozenPathWriteError):
                    vp.run_summary(bt_root=root, neighborhood_root=root)

    def _materialize(self, root: Path) -> None:
        for name in vp.FOLD_NAMES_V2:
            path = root / name / "backtest.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({"fold": name}), encoding="utf-8")


if __name__ == "__main__":
    unittest.main()
