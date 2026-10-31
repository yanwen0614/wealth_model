"""load_preds horizon 自证 + 生成脚本 horizon 默认值单测（mini parquet，不读 Z 盘大文件）."""

from __future__ import annotations

import contextlib
import inspect
import io
import os
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
import pandas as pd

import scripts.eval_bins_mapping as evaluation
import scripts.eval_three_way as three_way
import scripts.run_backtest as entry_mod
import scripts.run_eval_pipeline as pipeline
from backtest.cnn_adapter.cache import save_prediction_cache
from backtest.cnn_adapter.predictions import PREDICTED_HORIZON

_OTHER_HORIZON = 5
_N_DAYS = 40
_DAYS = pd.bdate_range("2025-01-02", periods=_N_DAYS)
_STARTS = (0, 2, 5, 8, 12)


def _opens(n: int = _N_DAYS, base: float = 10.0, step: float = 0.13) -> list[float]:
    """单调递增价格：H=10 与 H=5 的收益显著不同，可区分 horizon。"""
    return [base * (1.0 + step * i) for i in range(n)]


def _future_ret(opens: list[float], pos: int, horizon: int) -> float:
    return opens[pos + 1 + horizon] / opens[pos + 1] - 1.0


def _write_parquet(path: str, grids: dict[str, list[float]],
                   suspended: set | None = None) -> None:
    """写 mini parquet（8 列）；``suspended`` 中 (code, 行号) 为停牌合成行（OHLC=NaN）."""
    suspended = suspended or set()
    rows = []
    for code, opens in grids.items():
        for i, (day, price) in enumerate(zip(_DAYS, opens)):
            trading = (code, i) not in suspended
            rows.append({
                "code": code, "kline_time": day,
                "open": float(price) if trading else float("nan"),
                "high": float(price) * 1.01 if trading else float("nan"),
                "low": float(price) * 0.99 if trading else float("nan"),
                "close": float(price) if trading else float("nan"),
                "volume": 1e6 if trading else float("nan"),
                "amount": 1e7 if trading else float("nan"),
                "is_trading": trading,
            })
    frame = pd.DataFrame(rows).sort_values(["code", "kline_time"]).reset_index(drop=True)
    frame.to_parquet(path, index=False)


class _HorizonFixture(unittest.TestCase):
    """共享 fixture：mini parquet + 按 (code, 行号) 生成的预测缓存 npz."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="hz_guard_")
        self.tmp = self._tmp.name
        self.parquet = os.path.join(self.tmp, "mini.parquet")

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _build(self, horizon: int, grids: dict[str, list[float]],
               suspended: set | None = None, starts: tuple[int, ...] = _STARTS,
               mixed: dict[str, int] | None = None) -> str:
        """写 parquet + 缓存；``mixed`` 为 {code: horizon} 覆盖该 code 的标签 horizon.

        缓存样本与 Dataset 口径一致：只取 ``is_trading=True`` 的行组成序列，
        样本位置是该**过滤后**序列的下标，日期取对应行日期。
        """
        suspended = suspended or set()
        _write_parquet(self.parquet, grids, suspended)
        dates, codes, true_ret = [], [], []
        for code, opens in grids.items():
            kept = [(day, price) for i, (day, price) in enumerate(zip(_DAYS, opens))
                    if (code, i) not in suspended]
            filtered_opens = [price for _day, price in kept]
            code_horizon = (mixed or {}).get(code, horizon)
            for pos in starts:
                if pos + 1 + code_horizon >= len(kept):
                    continue
                dates.append(kept[pos][0])
                codes.append(code)
                true_ret.append(_future_ret(filtered_opens, pos, code_horizon))
        path = os.path.join(self.tmp, "preds.npz")
        save_prediction_cache(path, np.linspace(-0.02, 0.02, len(true_ret)),
                              np.asarray(true_ret),
                              np.asarray(dates, dtype="datetime64[D]"), np.asarray(codes))
        return path


class TestLoadPredsHorizonGuard(_HorizonFixture):
    def test_h10_cache_passes(self):
        path = self._build(PREDICTED_HORIZON, {"000001.SZ": _opens(), "600000.SH": _opens(base=20.0)})
        preds = entry_mod.load_preds(path, parquet_path=self.parquet)
        self.assertEqual(len(preds["true_ret"]), 2 * len(_STARTS))
        self.assertEqual(preds["true_ret"].dtype, np.float64)

    def test_h5_cache_rejected_with_detected_horizon(self):
        path = self._build(_OTHER_HORIZON, {"000001.SZ": _opens(), "600000.SH": _opens(base=20.0)})
        with self.assertRaises(entry_mod.PredictionHorizonError) as ctx:
            entry_mod.load_preds(path, parquet_path=self.parquet)
        message = str(ctx.exception)
        self.assertIn(f"H={_OTHER_HORIZON}", message)
        self.assertIn(f"H={PREDICTED_HORIZON}", message)
        self.assertIn(path, message)
        self.assertIn("不改变回测标签口径", message)

    def test_cli_rejects_h5_cache_with_parser_error(self):
        path = self._build(_OTHER_HORIZON, {"000001.SZ": _opens(), "600000.SH": _opens(base=20.0)})
        out_dir = os.path.join(self.tmp, "out")
        buffer = io.StringIO()
        with contextlib.redirect_stderr(buffer), self.assertRaises(SystemExit) as ctx:
            entry_mod.main(["--preds", path, "--parquet", self.parquet, "--out_dir", out_dir])
        self.assertEqual(ctx.exception.code, 2)
        err = buffer.getvalue()
        self.assertIn(f"H={_OTHER_HORIZON}", err)
        self.assertIn(path, err)
        self.assertIn("usage:", err)
        self.assertFalse(os.path.exists(os.path.join(out_dir, "metrics.json")))

    def test_suspended_rows_skipped_from_alignment(self):
        """停牌行（is_trading=False，open=NaN）不进入对齐序列：命中被停牌切开的样本仍能通过."""
        suspended = {("000001.SZ", i) for i in (1, 3, 4, 6)}
        path = self._build(PREDICTED_HORIZON,
                           {"000001.SZ": _opens(), "600000.SH": _opens(base=20.0)},
                           suspended=suspended)
        entry_mod.load_preds(path, parquet_path=self.parquet)

    def test_unreproducible_cache_reports_unknown_horizon(self):
        grids = {"000001.SZ": _opens(), "600000.SH": _opens(base=20.0)}
        suspended = {(code, i) for code in grids for i in range(_N_DAYS)}
        path = self._build(PREDICTED_HORIZON, grids, suspended=suspended)
        with self.assertRaises(entry_mod.PredictionHorizonError) as ctx:
            entry_mod.load_preds(path, parquet_path=self.parquet)
        self.assertIn("无法判定", str(ctx.exception))

    def test_mixed_horizon_cache_is_undetermined(self):
        """同一缓存混装 H=10/H=5 样本 → 结论冲突 → 无法判定（不误判为通过）."""
        path = self._build(PREDICTED_HORIZON,
                           {"000001.SZ": _opens(), "600000.SH": _opens(base=20.0)},
                           mixed={"600000.SH": _OTHER_HORIZON})
        with self.assertRaises(entry_mod.PredictionHorizonError) as ctx:
            entry_mod.load_preds(path, parquet_path=self.parquet)
        self.assertIn("无法判定", str(ctx.exception))

    def test_none_parquet_degrades_to_warning(self):
        path = self._build(_OTHER_HORIZON, {"000001.SZ": _opens(), "600000.SH": _opens(base=20.0)})
        with self.assertLogs(entry_mod.logger, level="WARNING") as logs:
            preds = entry_mod.load_preds(path)
        self.assertTrue(any("horizon 自证" in message for message in logs.output))
        self.assertEqual(preds["dates"].dtype.kind, "M")

    def test_missing_parquet_file_surfaces_error(self):
        """传了不存在的 parquet：不得静默降级，错误必须抛出（不产出 metrics）."""
        path = self._build(PREDICTED_HORIZON, {"000001.SZ": _opens(), "600000.SH": _opens(base=20.0)})
        with self.assertRaises(FileNotFoundError):
            entry_mod.load_preds(path, parquet_path=os.path.join(self.tmp, "no_such.parquet"))


class TestCliPassesParquet(_HorizonFixture):
    """CLI 主路径（rolling/target）必须把 --parquet 传给 load_preds，走强校验."""

    def _args(self, parquet: str):
        return mock.Mock(preds=["x.npz"], parquet=parquet, topn=[5], capital=1e6,
                         buy_rate=0.0, sell_rate=0.0, stamp_rate=0.0, transfer_rate=0.0,
                         min_commission=0.0, benchmark_index="000300.SH", index_dir="D:/idx",
                         model_name="m", checkpoint="c", bins_version="b",
                         target_size=10, sell_buffer=5, exit_on_nonpositive=False,
                         exit_threshold=0.0, strong_buy_threshold=0.0, min_edge=0.0,
                         min_edge_tail_ratio=0.3, stop_half=None, stop_full=None)

    def _run(self, runner, parquet: str):
        preds = {"exp_ret": np.array([0.1]), "true_ret": np.array([0.1]),
                 "dates": np.array(["2026-01-05"], dtype="datetime64[D]"),
                 "codes": np.array(["000001.SZ"])}
        loader = mock.Mock(return_value=preds)
        outcome = mock.Mock(account_evaluation={"total_return": 0.0},
                            config_hash="h", data_fingerprint="f")
        with (mock.patch.multiple(entry_mod, load_preds=loader,
                                  _resolve_benchmark=mock.Mock(return_value=(None, None)),
                                  run_cnn_backtest=mock.Mock(return_value=outcome)),
              tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO())):
            runner(self._args(parquet), tmp)
        return loader

    def test_rolling_passes_parquet(self):
        loader = self._run(entry_mod.run_adapter_rolling, "q.parquet")
        self.assertEqual(loader.call_args.kwargs.get("parquet_path"), "q.parquet")

    def test_target_passes_parquet(self):
        loader = self._run(entry_mod.run_adapter_target, "q.parquet")
        self.assertEqual(loader.call_args.kwargs.get("parquet_path"), "q.parquet")


class TestGenerationScriptHorizonDefaults(_HorizonFixture):
    """三个 npz 生成脚本的 horizon 必须等于谱系常量（否则自身也会被下游拒绝）."""

    def test_eval_bins_mapping_default(self):
        with mock.patch.object(sys, "argv", ["eval_bins_mapping"]):
            self.assertEqual(evaluation.parse_args().horizon, PREDICTED_HORIZON)

    def test_eval_three_way_default(self):
        with mock.patch.object(sys, "argv", ["eval_three_way"]):
            self.assertEqual(three_way.parse_args().horizon, PREDICTED_HORIZON)

    def test_eval_three_way_explicit_other_warns(self):
        with self.assertWarns(UserWarning) as ctx:
            three_way.warn_on_horizon_mismatch(_OTHER_HORIZON)
        self.assertIn(str(_OTHER_HORIZON), str(ctx.warning))
        with mock.patch.object(three_way.warnings, "warn") as warned:
            three_way.warn_on_horizon_mismatch(PREDICTED_HORIZON)
        warned.assert_not_called()

    def test_eval_bins_mapping_explicit_other_warns(self):
        args = mock.Mock(horizon=_OTHER_HORIZON, seed=0, checkpoint="ckpt")
        with (mock.patch.object(evaluation, "resolve_checkpoint", side_effect=SystemExit(0)),
              self.assertWarns(UserWarning)):
            with self.assertRaises(SystemExit):
                evaluation.evaluate(args)

    def test_run_eval_pipeline_uses_lineage_constant(self):
        source = inspect.getsource(pipeline)
        self.assertNotIn("horizon=5", source)
        self.assertEqual(source.count("horizon=PREDICTED_HORIZON"), 3)


if __name__ == "__main__":
    unittest.main()
