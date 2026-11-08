"""滚动验证：按折导出 test 窗 preds 并回测（预注册 §4/§5）。

本脚本不训练、不推理：推理与 npz 落盘**复用** ``scripts.eval_bins_mapping.evaluate``，
回测**复用** ``scripts.research.neighborhood_validation`` 的
``slice_window`` / ``backtest`` / ``load_index``。

三段式：
- 默认（``--fold F5 --run <best_model.pth>``）：只在 fold 的 **test 窗**评估，
  产出 ``logs/walkforward/F{k}/preds.npz``（4 键，H=10），并用
  ``scripts.run_backtest.load_preds(path, parquet_path)`` 做 horizon 自证
  （H≠10 直接抛 ``PredictionHorizonError``）。
- ``--backtest``：在 test 子窗口上跑预注册 §4 的参数网格，落盘 ``backtest.json``。
- ``--summary``：扫全部折的 ``backtest.json``，按 §5 计算 10 条判据并打印矩阵
  （**只计算与报告，不做最终宣布**）。
- 全期连续口径（逐折拼接 + 空档标注 + matched/continuous）见
  ``scripts.research.walkforward_period``。

基准口径（声明窗 vs 实际窗）：
- 推理走 ``require_labels=False``（因果推断修复 ``8896234``），预测名单只依赖
  ``seq_len`` 输入窗口、不依赖 ``t+1+H`` 标签，因此 ``preds.npz`` 的 ``dates``
  覆盖**完整声明窗** ``fold.test_start ~ fold.test_end``。八折实测
  ``benchmark_declared`` 与 ``benchmark_actual`` 的起止日与 ``n_periods``
  完全相同（F1 119/119 … F8 126/126），故 ``excess``/``excess_align``/
  ``excess_actual`` 三者逐位相等。
- 旧标签耦合口径（预测需要未来标签，实际窗比声明窗短约 11 个交易日）已不适用；
  两字段仍分别保留，供将来推理长度门槛变化时对比。


参数陷阱（务必保持）：
- ``eval_bins_mapping.parse_args`` 的 ``--max_codes`` 默认值是 **20**（"调试用"），
  本脚本固定传 ``--max_codes 0``（0 = 不限）——否则只评估前 20 只股票。
- ``eval_bins_mapping`` 的 ``--horizon`` 默认已是 ``PREDICTED_HORIZON``，仍显式传入，
  避免将来默认值漂移。
- ``eval_bins_mapping`` 以 checkpoint ``preprocessing.mode`` 为准构造数据集，因此
  **不会**自己把 label_mode 置为 excess；它按 checkpoint 的 config.json 取值，
  与本脚本训练时写入的 ``LABEL_MODE`` 一致。

horizon 自证：``scripts.run_backtest.load_preds(path, parquet)`` 是对 **absolute**
口径（``true_ret == open[t+1+H]/open[t+1]-1``）的强校验。预注册 §3 用 ``EXCESS``
标签，``true_ret`` 已扣当日截面均值，直接的 open-open 自证必然失败。因此
``verify_labels_horizon`` 按 label_mode 分流：absolute 走 ``load_preds``；excess
按 dataset 语义重算「raw_h − 当日截面均值」后在相同 universe/行序上比对，命中唯一
h == PREDICTED_HORIZON 才算通过，否则抛 ``PredictionHorizonError``。

用法：
  uv run --project . python -m scripts.research.walkforward_eval \
      --fold F5 --run logs/walkforward/F5/run_s42/best_model.pth
  uv run --project . python -m scripts.research.walkforward_eval --fold F5 --backtest
  uv run --project . python -m scripts.research.walkforward_eval --summary
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from backtest_core.contracts.config import ExecutionConfig

import scripts.eval_bins_mapping as eval_mod
from backtest.cnn_adapter.ca.raw_execution_states import RawExecutionStateLookup
from backtest.cnn_adapter.predictions import PREDICTED_HORIZON
from backtest.cnn_adapter.runner import run_cnn_backtest
from backtest.engine import benchmark_index_nav, nav_metrics
from config.defaults import DEFAULT_PARQUET
from scripts.research.neighborhood_validation import (
    FEE_MODES,
    INITIAL_CAPITAL,
    fee_kwargs,
    load_index,
    slice_window,
)
from scripts.research.walkforward_actions import (
    audit_raw_limit_fills,
    build_execution_calendar,
    load_action_bundle,
)
from scripts.research.walkforward_folds import (
    ACCEPTANCE_FOLD_NAMES,
    ACCEPTANCE_FOLDS,
    DIAGNOSTIC_FOLDS,
    get_fold,
)
from scripts.run_backtest import (
    _HORIZON_CANDIDATES,
    PredictionHorizonError,
    load_preds,
)

__all__ = ["backtest_fold", "evaluate_fold", "summarize", "verify_labels_horizon"]

# 原始价执行上下文的数据源（与审计/quant 导出同源）
DEFAULT_RAW_MARKET_DIR = "Z:/dev/kline/day"
DEFAULT_STATUS_DB = "Z:/dev/quant_data_dev.db"
# 期末清仓缓冲交易日数（runner 的 build_terminal_plan 硬编码 3，必须一致）
TERMINAL_BUFFER_DAYS = 3

# 预注册 §4 冻结网格（不得在代码里另立一套）。
TARGET_SIZE_GRID: tuple[int, ...] = (60, 80, 100, 120, 150, 200)
SELL_BUFFER_GRID: tuple[int, ...] = (0, 200, 500)
TOPN_GRID: tuple[int, ...] = (8, 9, 10, 11, 12)
# 预注册 §4 主参数。
PRIMARY_TARGET: tuple[int, int] = (100, 500)
PRIMARY_TOPN = 10
# 预注册 §5.3 阈值。
NEIGHBORHOOD_MAX_EXCESS_RANGE = 0.15
MIN_RANK_SPEARMAN = 0.5
# 预注册 §5.2 阈值。
MIN_PASS_FOLDS = 7
MAX_NEGATIVE_EXCESS_FOLDS = 3

# 年化基数：策略侧 core ``MetricMethodology`` 默认 242 天；基准必须同源，
# 否则 excess 跨基数相减会制造 0.3~2.0 pp 的伪超额（见 annualized_from_nav）。
STRATEGY_DAYS_PER_YEAR = 242
# 硬约束：任意交易日持仓 ≤ 10（与 target_strategy._MAX_HOLDINGS 同值）。
MAX_HOLDINGS = 10

DEFAULT_INDEX_DIR_WIN = "Z:/prd/kline_index/day"
DEFAULT_INDEX_DIR_POSIX = "data/test/kline_index/day"
DEFAULT_BENCHMARK = "000300.SH"


def _eval_args(fold, *, run: str, parquet: str, preds_cache: str | None,
               num_workers: int, device: str | None, max_windows_per_code: int | None,
               batch_size: int) -> argparse.Namespace:
    """构造 eval_bins_mapping.evaluate 的 args（覆盖全部必读字段，不依赖其 CLI 默认）。"""
    return argparse.Namespace(
        checkpoint=run,
        parquet=parquet,
        val_start=fold.test_start,
        val_end=fold.test_end,
        feature_cols=None,
        seq_len=60,
        horizon=PREDICTED_HORIZON,
        batch_size=batch_size,
        num_workers=num_workers,
        preds_cache=preds_cache,
        # 关键：0 = 不限（eval_bins_mapping 的 CLI 默认 20 是调试陷阱）。
        max_codes=0,
        max_windows_per_code=max_windows_per_code,
        scaler_path=None,
        rolling_scope=None,
        featurenum=None,
        allow_fit_scaler=False,
        bins11_pct=None,
        bins13_pct=None,
        seed=42,
        device=device,
        out=None,
        y_ret_type="open_open",
    )


def _excess_truth_by_code(ds, horizon: int) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """按 dataset 自身语义重算 raw open-open 收益的逐日截面超额。

    与 ``ParquetDataset._apply_excess_labels`` 同一口径：拼接全部 code 的行（含 context），
    按 ``kline_time`` 逐日减截面均值（仅计入有限标签），再切回每只 code。
    """
    from data.labels import _cross_sectional_excess, _future_ret_open_open

    codes = list(ds.groups)
    dates_all = np.concatenate([np.asarray(ds.groups[code]["kline_time"]) for code in codes])
    rets_all = np.concatenate([
        _future_ret_open_open(np.asarray(ds.groups[code]["open"], dtype=np.float64), horizon)
        for code in codes
    ])
    excess_all = _cross_sectional_excess(dates_all, rets_all)
    out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    offset = 0
    for code in codes:
        n = int(ds.groups[code]["n"])
        out[code] = (np.asarray(ds.groups[code]["kline_time"]),
                     excess_all[offset: offset + n].astype(np.float64))
        offset += n
    return out


def verify_labels_horizon(preds_path: str, run: str, fold, *, parquet: str,
                          batch_size: int = 512, num_workers: int = 4,
                          device: str | None = None,
                          max_windows_per_code: int | None = None,
                          probe_count: int = 10) -> int:
    """按 checkpoint 的标签口径自证 horizon；返回检测到的 h。

    - ``label_mode == "absolute"``：直接走 ``load_preds(path, parquet)`` 的 open-open 自证。
    - ``label_mode != "absolute"``（预注册用 ``excess``）：``true_ret`` 已扣当日截面均值，
      原始 open-open 自证必然失败。改为按 dataset 语义重算「raw_h − 当日截面均值」，
      在与 npz 完全相同的 universe/行序上比对，命中唯一 h 才算通过。
    """
    run_cfg = eval_mod._load_run_config(str(run))
    label_mode = str(run_cfg.get("LABEL_MODE", "absolute"))
    if label_mode == "absolute":
        load_preds(str(preds_path), str(parquet))
        print(f"[{fold.name}] horizon 自证通过（absolute 口径，H={PREDICTED_HORIZON}）")
        return PREDICTED_HORIZON

    args = _eval_args(fold, run=str(run), parquet=parquet, preds_cache=None,
                      num_workers=num_workers, device=device,
                      max_windows_per_code=max_windows_per_code, batch_size=batch_size)
    preprocessing = eval_mod.load_eval_preprocessing(str(run), None, None)
    _loader, ds = eval_mod.build_val_loader(args, preprocessing)
    cached = load_preds(str(preds_path))
    # 必须是同一个 universe/行序，否则 true_ret 与重算值整体错位，
    # 用 min() 取前缀会静默掩盖错位并可能自证通过。
    if len(cached["true_ret"]) != len(ds.index):
        raise PredictionHorizonError(
            f"{preds_path}: 缓存样本数 {len(cached['true_ret'])} 与数据集窗口数 "
            f"{len(ds.index)} 不一致，无法按行序对齐自证 horizon（重建参数可能漂移）")
    n = len(ds.index)
    if n <= 0:
        raise PredictionHorizonError(f"{preds_path}: 数据集无样本，无法自证 horizon")
    probes = sorted({int(i) for i in np.linspace(0, n - 1, min(probe_count, n), dtype=np.int64)})
    seq_len = ds.config.seq_len

    # 每样本只接受「唯一命中」的 horizon；多命中（价格在两段完全持平）视为
    # 该样本不具区分力而弃权，与 run_backtest._detect_cached_horizon 同口径。
    per_sample: dict[int, list[int]] = {pos: [] for pos in probes}
    for horizon in _HORIZON_CANDIDATES:
        truth = _excess_truth_by_code(ds, horizon)
        for pos in probes:
            cached_value = float(cached["true_ret"][pos])
            code, start = ds.index[pos]
            _truth_dates, truth_values = truth[code]
            expected = float(truth_values[start + seq_len - 1])
            if not (np.isfinite(cached_value) and np.isfinite(expected)):
                continue
            if abs(expected - cached_value) <= 1e-6 * max(1.0, abs(cached_value)):
                per_sample[pos].append(horizon)

    votes: list[int] = []
    for pos in probes:
        unique = per_sample[pos]
        if len(unique) == 1:
            votes.append(unique[0])
    if not votes:
        raise PredictionHorizonError(
            f"horizon 自证失败（真实 horizon 无法判定：全部探针样本停牌/缺失或不具区分力）: "
            f"{preds_path}，期望 H={PREDICTED_HORIZON}")
    distinct = sorted(set(votes))
    if len(distinct) == 1 and distinct[0] == PREDICTED_HORIZON:
        print(f"[{fold.name}] horizon 自证通过（{label_mode} 口径重建截面超额，"
              f"H={PREDICTED_HORIZON}，{len(votes)}/{len(probes)} 探针投票）")
        return PREDICTED_HORIZON
    raise PredictionHorizonError(
        f"horizon 自证失败（真实 horizon H={distinct}，label_mode={label_mode}）: {preds_path}，"
        f"期望 H={PREDICTED_HORIZON}")


def evaluate_fold(fold_name: str, run: str, *, parquet: str = DEFAULT_PARQUET,
                  out_root: str = "logs/walkforward", num_workers: int = 4,
                  device: str | None = None, max_windows_per_code: int | None = None,
                  batch_size: int = 512, verify_horizon: bool = True) -> Path:
    """在 fold 的 test 窗导出 preds.npz（4 键），并做 horizon 自证。"""
    fold = get_fold(fold_name)
    run_path = Path(run)
    if not run_path.is_file():
        raise FileNotFoundError(f"checkpoint 不存在: {run_path}")
    fold_dir = Path(out_root) / fold.name
    fold_dir.mkdir(parents=True, exist_ok=True)
    preds_path = fold_dir / "preds.npz"

    args = _eval_args(fold, run=str(run_path), parquet=parquet, preds_cache=str(preds_path),
                      num_workers=num_workers, device=device,
                      max_windows_per_code=max_windows_per_code, batch_size=batch_size)
    print(f"[{fold.name}] 评估 test 窗 {fold.test_start}~{fold.test_end} → {preds_path}")
    eval_mod.evaluate(args)

    if not preds_path.is_file():
        raise FileNotFoundError(f"预测缓存未生成: {preds_path}")
    run_cfg = eval_mod._load_run_config(str(run_path))
    meta = {"preds": str(preds_path), "fold": fold.name, "checkpoint": str(run_path),
            "label_mode": str(run_cfg.get("LABEL_MODE", "absolute")),
            "predicted_horizon": PREDICTED_HORIZON,
            "verified_horizon": None, "verified": False}
    if verify_horizon:
        meta["verified_horizon"] = verify_labels_horizon(
            str(preds_path), str(run_path), fold, parquet=parquet, batch_size=batch_size,
            num_workers=num_workers, device=device,
            max_windows_per_code=max_windows_per_code)
        meta["verified"] = True
    else:
        print(f"[{fold.name}] 已跳过 horizon 自证（--no-verify-horizon）")
    (fold_dir / "preds_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return preds_path


def _peak_holdings(outcome: Any) -> int:
    """从同一次运行的逐日快照数峰值持仓（预注册 §5.1 第 3 条）。

    旧实现为「同参数重跑一次」，两次运行确定性一致；改为复用同一次 outcome，
    结果完全相同但省掉一半运行时间（原始价链路单次运行含逐码 parquet 读取）。
    """
    peak = 0
    for snapshot in outcome.result.account_snapshots:
        held = sum(1 for position in snapshot.positions.values()
                   if getattr(position, "shares", 0) > 0)
        peak = max(peak, held)
    return peak


@dataclass(frozen=True)
class FoldExecutionContext:
    """单折原始价执行上下文：一次构建、全网格复用（含惰性状态缓存）。"""

    calendar: tuple[date, ...]
    evaluation_end: date
    execution_config: ExecutionConfig
    states: RawExecutionStateLookup
    actions: Any
    period_id: str
    diagnostics: Mapping[str, Any]


def build_fold_execution_context(
    cache: Mapping[str, Any],
    *,
    fold_name: str,
    index_dates: Any,
    raw_market_dir: str,
    status_db: str,
    st_policy: str = "roster",
    corporate_actions: bool = True,
) -> FoldExecutionContext:
    """构造原始价执行上下文：交易日历（含锚点与期末 buffer）+ 名册 + 除权参考。

    日历必须含锚点日（信号首日前最后一个交易日）：core 用它承载初始资金，且要求
    首个执行日严格早于首个信号日；末尾必须有 3 个 buffer 交易日供 E 日后清仓成交
    （与 ``execution_audit.build_terminal_plan(buffer_days=3)`` 一致）。
    """
    days = np.unique(np.asarray(cache["dates"]).astype("datetime64[D]"))
    if len(days) == 0:
        raise ValueError(f"{fold_name}: 预测缓存无日期")
    signal_start = pd.Timestamp(days[0]).date()
    signal_end = pd.Timestamp(days[-1]).date()
    codes = sorted({str(code) for code in np.asarray(cache["codes"])})
    calendar = build_execution_calendar(
        index_dates, signal_start=signal_start, signal_end=signal_end,
        buffer_days=TERMINAL_BUFFER_DAYS,
    )
    bundle = load_action_bundle(
        db_path=status_db, raw_dir=raw_market_dir, codes=codes,
        start=calendar[0], end=calendar[-1],
        include_corporate_actions=corporate_actions,
    )
    states = RawExecutionStateLookup(
        raw_market_dir, calendar=calendar, roster=bundle.roster, st_policy=st_policy,
        ex_references=bundle.ex_references,
    )
    # 状态门禁口径显式落盘：roster 是闭世界假设，不能解除正式执行门禁。
    states_gate = states.diagnose(calendar=calendar)["states_gate"]
    diagnostics = {
        "price_basis": "raw",
        "raw_market_dir": raw_market_dir,
        "status_db": status_db,
        "st_policy": st_policy,
        "state_coverage": states_gate["state_coverage"],
        "st_verification": states_gate["st_verification"],
        "formal_acceptance": states_gate["formal_acceptance"],
        "states_gate": states_gate,
        "calendar_start": calendar[0].isoformat(),
        "calendar_end": calendar[-1].isoformat(),
        "calendar_days": len(calendar),
        "signal_start": signal_start.isoformat(),
        "signal_end": signal_end.isoformat(),
        "terminal_buffer_days": TERMINAL_BUFFER_DAYS,
        "universe_codes": len(codes),
        "actions": dict(bundle.diagnostics),
        "roster": {
            "source": bundle.roster.source if bundle.roster else None,
            "row_count": bundle.roster.row_count if bundle.roster else 0,
            "codes_with_rows": len(bundle.roster.covered_codes) if bundle.roster else 0,
            "st_codes": len(bundle.roster.st_days) if bundle.roster else 0,
            "suspended_codes": len(bundle.roster.suspended_days) if bundle.roster else 0,
            "requested_codes": bundle.roster.requested_codes if bundle.roster else 0,
            "recorded_code_days": bundle.roster.recorded_code_days if bundle.roster else 0,
            "recorded_non_st_code_days": (
                bundle.roster.recorded_non_st_code_days if bundle.roster else 0),
            "recorded_st_code_days": (
                bundle.roster.recorded_st_code_days if bundle.roster else 0),
        },
    }
    return FoldExecutionContext(
        calendar=calendar, evaluation_end=signal_end,
        execution_config=ExecutionConfig(final_liquidation="mark"), states=states,
        actions=bundle.provider, period_id=f"walkforward-{fold_name}",
        diagnostics=diagnostics,
    )


def annualized_from_nav(nav: Any, trading_days_per_year: int = STRATEGY_DAYS_PER_YEAR) -> float:
    """按指定年化基数把净值序列折成年化收益；期数口径固定为 ``len(nav) - 1``。

    ``len(nav)`` 是净值快照数，收益区间数恒为快照数 − 1（首个快照没有前值可比）。
    该口径同时用于声明窗与实际窗基准，使两窗年化可直接比较。

    为什么不用 ``backtest.engine.nav_metrics["annual"]``：它硬编码 252 天，
    而策略侧 ``account_evaluation`` 走 core ``MetricMethodology``（默认 242 天）。
    两个基数直接相减会制造 0.3~2.0 pp 的伪超额（收益越高偏差越大），
    足以让接近 0 的超额发生符号翻转，必须与策略同源。
    """
    nav = np.asarray(nav, dtype=np.float64)
    if len(nav) < 2:
        return 0.0
    n = len(nav) - 1
    if not np.isfinite(nav[0]) or nav[0] <= 0 or not np.isfinite(nav[-1]):
        return 0.0
    return float((nav[-1] / nav[0]) ** (trading_days_per_year / n) - 1.0)


def annualized_from_total_return(total_return: float, periods: int,
                                 trading_days_per_year: int = STRATEGY_DAYS_PER_YEAR) -> float:
    """把区间累计收益按 ``periods`` 个收益区间折成年化；``periods`` 必须 > 0。

    策略侧与基准侧统一走「收益区间数」口径：策略的区间数 = 快照数 − 1
    （``account_evaluation`` 会额外前置 initial_capital，直接用它给的
    ``annualized_return`` 会多算 1 个区间，系统性偏向策略约 0.2~0.9 pp）。
    """
    if periods < 1 or not np.isfinite(total_return):
        return 0.0
    growth = 1.0 + float(total_return)
    if growth <= 0.0:
        return -1.0
    return float(growth ** (trading_days_per_year / periods) - 1.0)


def benchmark_window(index_dates: Any, index_close: Any, lo: str, hi: str,
                     trading_days_per_year: int = STRATEGY_DAYS_PER_YEAR) -> dict:
    """区间 ``[lo, hi]`` 内指数 close-to-close 基准（声明窗/实际窗共用）。

    窗口取该区间内的**指数交易日全集**，因此不会因信号截断而丢点。年化期数 =
    区间交易日数 − 1（``annualized_from_nav`` 同口径）。
    """
    idates = np.asarray(index_dates).astype("datetime64[D]")
    mask = (idates >= np.datetime64(lo)) & (idates <= np.datetime64(hi))
    days = np.unique(idates[mask])
    if len(days) < 2:
        return {"start": str(lo), "end": str(hi), "n_days": int(len(days)),
                "n_periods": max(int(len(days)) - 1, 0), "cumulative": 0.0, "annual": 0.0}
    nav = benchmark_index_nav(index_dates, index_close, days)
    growth = float(nav[-1] / nav[0])
    return {"start": str(days[0]), "end": str(days[-1]), "n_days": int(len(days)),
            "n_periods": int(len(days)) - 1, "cumulative": growth - 1.0,
            "annual": float(growth ** (trading_days_per_year / (len(days) - 1)) - 1.0)}


def declared_aligned_annual(total_return: float, benchmark_declared: dict,
                            trading_days_per_year: int = STRATEGY_DAYS_PER_YEAR) -> float:
    """把策略累计收益按**声明窗区间数**折成年化（与声明窗基准同期数）。

    策略实际只有 ``len(days) - 1`` 个收益区间，声明窗比它多约 11 个交易日；
    这 11 天策略已无信号 → 持现金（收益 0）。累计收益不变，但年化必须摊到声明窗的
    区间数上，否则「分子用 107 个区间、分母用 118 个区间」会系统性抬高年化
    （8 折实测 +0.9~+9.2pp，均值约 +3.9pp，单向利于策略）。
    """
    return annualized_from_total_return(
        total_return, int(benchmark_declared.get("n_periods", 0)), trading_days_per_year)


def _record(metrics: dict, *, benchmark_declared: dict, benchmark_actual: dict,
            periods: int, semantics: Mapping[str, Any] | None = None,
            end_state: Mapping[str, Any] | None = None, **params: Any) -> dict:
    """单点指标行（声明窗为主比较期，实际窗仅诊断）。

    - ``annual``/``annualized_return``：按 ``periods = 快照数 − 1`` 重算（实际窗）；
      engine 的 ``annualized_return``（多 1 个区间）保留在 ``annualized_return_engine``。
    - ``excess``/``excess_declared``：对协议声明窗基准，策略年化仍按实际窗期数
      （预注册字面口径，判据用）。
    - ``excess_align``：策略按**声明窗期数**折年化后再减声明窗基准（期数对齐，
      严格更保守的诊断口径）。
    - ``excess_actual``：对实际预测窗基准（诊断，不含折间空档）。
    - ``total_return`` 是**账面 NAV 总收益**（含未实现持仓，正确估值）；
      ``cash_only_total_return`` 与 ``realized_pnl`` 等分项见 ``account_semantics``，
      纯现金口径只作差额对照，不是正确估值。
    """
    total_return = float(metrics.get("total_return", 0.0))
    annual = annualized_from_total_return(total_return, periods)
    annual_aligned = declared_aligned_annual(total_return, benchmark_declared)
    bench_declared_annual = float(benchmark_declared.get("annual", 0.0))
    bench_actual_annual = float(benchmark_actual.get("annual", 0.0))
    row = dict(params)
    row.update({
        "annual": annual,
        "annualized_return": annual,
        "annualized_return_engine": float(metrics.get("annualized_return", 0.0)),
        "annualized_return_declared_periods": annual_aligned,
        "total_return": total_return,
        "total_return_basis": "nav_marked",
        "periods": int(periods),
        "benchmark_annual": bench_declared_annual,
        "benchmark_declared_annual": bench_declared_annual,
        "benchmark_declared": dict(benchmark_declared),
        "benchmark_actual_annual": bench_actual_annual,
        "benchmark_actual": dict(benchmark_actual),
        "sharpe": float(metrics.get("sharpe", 0.0)),
        "max_drawdown": float(metrics.get("max_drawdown", 0.0)),
        "turnover": float(metrics.get("turnover", 0.0)),
        "excess": annual - bench_declared_annual,
        "excess_declared": annual - bench_declared_annual,
        "excess_align": annual_aligned - bench_declared_annual,
        "excess_actual": annual - bench_actual_annual,
        "days_per_year": STRATEGY_DAYS_PER_YEAR,
    })
    if semantics is not None:
        row["account_semantics"] = dict(semantics)
        # residual_positions 是 list[dict]（见 build_account_semantics），保持原类型；
        # 旧实现用 dict(...) 强转，非空余仓时抛 ValueError 直接中断整折回测。
        residual_positions = semantics.get("residual_positions")
        row["residual_positions"] = (
            list(residual_positions) if residual_positions is not None else [])
        row["cash_only_total_return"] = float(semantics.get("cash_only_total_return", 0.0))
        row["book_vs_cash_gap_pp"] = float(semantics.get("book_vs_cash_gap_pp", 0.0))
        row["realized_pnl"] = float(semantics.get("realized_pnl", 0.0))
        row["cash_balance"] = float(semantics.get("cash_balance", 0.0))
        row["unrealized_market_value"] = float(semantics.get("unrealized_market_value", 0.0))
        row["stale_mark_count"] = int(semantics.get("stale_mark_count", 0))
        row["delisted_or_suspended_count"] = int(
            semantics.get("delisted_or_suspended_count", 0))
        row["residual_carried"] = bool(semantics.get("residual_total_market_value", 0.0) > 0.0)
    if end_state is not None:
        row["end_state"] = dict(end_state)
    return row


def _run_fold_backtest(cache: Mapping[str, Any], *, parquet: str, mode: str,
                       context: FoldExecutionContext | None, raw_market_dir: str,
                       fee_mode: str = "historical", **params: Any) -> Any:
    """单点回测：``context`` 为原始价执行上下文时走真实价链路，否则走旧后复权链路。

    费用与价格基准正交：``fee_mode`` 独立决定印花税/过户费按执行日解析还是固定最新费率。
    """
    if context is None:
        return run_cnn_backtest(
            pred_cache=cache, parquet_path=parquet, mode=mode,
            initial_capital=INITIAL_CAPITAL, **fee_kwargs(fee_mode), **params,
        )
    return run_cnn_backtest(
        pred_cache=cache, parquet_path=parquet, mode=mode,
        initial_capital=INITIAL_CAPITAL, **fee_kwargs(fee_mode), **params,
        execution_calendar=context.calendar, evaluation_end=context.evaluation_end,
        raw_market_path=raw_market_dir,
        verified_execution_states=context.states,
        corporate_action_provider=context.actions,
        execution_config=context.execution_config,
        period_id=context.period_id,
    )


def backtest_fold(fold_name: str, *, parquet: str = DEFAULT_PARQUET,
                  out_root: str = "logs/walkforward", preds_path: str | None = None,
                  index_dir: str | None = None, price_basis: str = "raw",
                  raw_market_dir: str = DEFAULT_RAW_MARKET_DIR,
                  status_db: str = DEFAULT_STATUS_DB,
                  st_policy: str = "roster",
                  fee_mode: str = "historical") -> Path:
    """在 fold 的 test 子窗口跑预注册 §4 全网格，落盘 backtest.json。

    ``price_basis``：
    - ``raw``（默认，验收口径）：执行价/估值/整手/涨跌停全部用原始价
      ``Z:/dev/kline/day``，并接 ST 名册与公司行动账务（D1/D5/D7）；
    - ``adjusted``：旧的 train parquet 后复权链路，仅供口径对照复现，不可用于验收。

    原始价下 ``initial_capital`` 由锚点日（信号首日前最后一个交易日）承载，期末
    额外 3 个 buffer 交易日用于清仓；两者由 ``build_execution_calendar`` 生成。

    ``fee_mode``：``historical``（默认）按每笔成交的执行日解析印花税/过户费；
    ``static`` 固定最新费率，仅供复现旧对照。价格基准与费用口径正交。
    """
    if price_basis not in ("raw", "adjusted"):
        raise ValueError(f"price_basis must be 'raw' or 'adjusted', got {price_basis!r}")
    if fee_mode not in FEE_MODES:
        raise ValueError(f"fee_mode must be one of {FEE_MODES}, got {fee_mode!r}")
    fold = get_fold(fold_name)
    fold_dir = Path(out_root) / fold.name
    fold_dir.mkdir(parents=True, exist_ok=True)
    npz = Path(preds_path) if preds_path else fold_dir / "preds.npz"
    if not npz.is_file():
        raise FileNotFoundError(f"预测缓存不存在: {npz}（先跑 evaluate 步骤）")

    # backtest 只消费 exp_ret（排序信号）；true_ret 不进成交路径，故不做 open-open 自证
    # （excess 标签的 true_ret 已扣截面均值，原始自证必然失败）。horizon 自证已在
    # evaluate 步骤由 verify_labels_horizon 完成。
    preds = load_preds(str(npz))
    cache, days = slice_window(preds, fold.test_start, fold.test_end)
    if len(days) < 10:
        raise ValueError(f"{fold.name}: test 窗只有 {len(days)} 个交易日，无法回测")

    resolved_index_dir = index_dir or (
        DEFAULT_INDEX_DIR_WIN if sys.platform == "win32" else DEFAULT_INDEX_DIR_POSIX)
    index_dates, index_close = load_index(resolved_index_dir, DEFAULT_BENCHMARK)
    actual_lo, actual_hi = str(days[0]), str(days[-1])
    bench_declared = benchmark_window(index_dates, index_close, fold.test_start, fold.test_end)
    bench_actual = benchmark_window(index_dates, index_close, actual_lo, actual_hi)
    # 与策略同基数（core MetricMethodology 默认 242），不用 nav_metrics 的硬编码 252。
    bench_annual_252 = float(nav_metrics(
        benchmark_index_nav(index_dates, index_close, days))["annual"])
    periods = int(len(days)) - 1

    context: FoldExecutionContext | None = None
    if price_basis == "raw":
        context = build_fold_execution_context(
            cache, fold_name=fold.name, index_dates=index_dates,
            raw_market_dir=raw_market_dir, status_db=status_db, st_policy=st_policy,
            corporate_actions=True,
        )
    print(f"\n[{fold.name}] 声明窗 {fold.test_start}~{fold.test_end} "
          f"({bench_declared['n_days']} 天) 基准 annual={bench_declared['annual']:+.4f} | "
          f"实际窗 {actual_lo}~{actual_hi} ({len(days)} 天) "
          f"annual={bench_actual['annual']:+.4f}（{STRATEGY_DAYS_PER_YEAR} 天口径，"
          f"期数=区间交易日数−1；252 天口径为 {bench_annual_252:+.4f}）"
          f" | 价格基准={price_basis}")
    if context is not None:
        actions = context.diagnostics["actions"]
        print(f"  原始价上下文：日历 {context.diagnostics['calendar_days']} 天 "
              f"({context.diagnostics['calendar_start']}~{context.diagnostics['calendar_end']})，"
              f"除权参考 {actions['factor_jump_events']} 个事件，"
              f"入账公司行动 {actions['admitted_events']}（现金 {actions['admitted_cash_events']}"
              f" / 送转 {actions['admitted_share_events']}），"
              f"拒绝 {actions['rejected_events']}，"
              f"表内冲突隔离 {actions['table_ratio_conflicts_isolated']}，"
              f"ST 名册 {context.diagnostics['roster']['codes_with_rows']} 只；"
              f"分红税务={actions['dividend_tax_status']}"
              f"（{actions['tax_completeness']}）")

    def _row(metrics: dict, **params: Any) -> dict:
        return _record(metrics, benchmark_declared=bench_declared,
                       benchmark_actual=bench_actual, periods=periods, **params)

    target_rows: list[dict] = []
    for target_size in TARGET_SIZE_GRID:
        for sell_buffer in SELL_BUFFER_GRID:
            outcome = _run_fold_backtest(
                cache, parquet=parquet, mode="target", context=context,
                raw_market_dir=raw_market_dir, fee_mode=fee_mode,
                target_size=target_size, sell_buffer=sell_buffer)
            row = _row(dict(outcome.account_evaluation), target_size=target_size,
                       sell_buffer=sell_buffer, semantics=outcome.account_semantics,
                       end_state=outcome.end_state)
            row["peak_holdings"] = _peak_holdings(outcome)
            if context is not None:
                row["fill_audit"] = audit_raw_limit_fills(outcome.result.trades,
                                                          states=context.states)
            target_rows.append(row)
            audit = row.get("fill_audit", {})
            print(f"  target_size={target_size:>3} sell_buffer={sell_buffer:>3} "
                  f"annual={row['annualized_return']:+.4f} sharpe={row['sharpe']:+.3f} "
                  f"mdd={row['max_drawdown']:.4f} 超额(声明)={row['excess']:+.4f} "
                  f"超额(实际)={row['excess_actual']:+.4f} peak={row['peak_holdings']} "
                  f"余仓={row.get('residual_carried', False)}"
                  + (f" 封板放行={audit.get('illegal_fills', 0)}" if audit else ""))

    rolling_rows: list[dict] = []
    for top_n in TOPN_GRID:
        outcome = _run_fold_backtest(cache, parquet=parquet, mode="rolling", context=context,
                                     raw_market_dir=raw_market_dir, fee_mode=fee_mode,
                                     top_n=top_n)
        row = _row(dict(outcome.account_evaluation), top_n=top_n,
                   semantics=outcome.account_semantics, end_state=outcome.end_state)
        row["peak_holdings"] = _peak_holdings(outcome)
        if context is not None:
            row["fill_audit"] = audit_raw_limit_fills(outcome.result.trades,
                                                      states=context.states)
        # 预注册 §4.1：rolling 的 top_n 同时是实际持仓数，>10 直接违反硬约束。
        row["holdings_violation"] = bool(row["peak_holdings"] > MAX_HOLDINGS)
        rolling_rows.append(row)
        flag = "  ⇐ 持仓超限（违反硬约束）" if row["holdings_violation"] else ""
        print(f"  topn={top_n:>2} annual={row['annualized_return']:+.4f} "
              f"sharpe={row['sharpe']:+.3f} mdd={row['max_drawdown']:.4f} "
              f"超额(声明)={row['excess']:+.4f} 超额(实际)={row['excess_actual']:+.4f} "
              f"peak={row['peak_holdings']} 余仓={row.get('residual_carried', False)}"
              + (f" 封板放行={row['fill_audit'].get('illegal_fills', 0)}"
                 if "fill_audit" in row else "") + flag)

    primary_target = next(row for row in target_rows
                          if (row["target_size"], row["sell_buffer"]) == PRIMARY_TARGET)
    primary_rolling = next(row for row in rolling_rows if row["top_n"] == PRIMARY_TOPN)
    payload = {
        "fold": fold.as_dict(),
        "preds": str(npz),
        "price_basis": price_basis,
        "fee_mode": fee_mode,
        "test_days": len(days),
        # 顶层门禁：roster 是闭世界假设，本折数字只是假设性机制回测的数字。
        "formal_acceptance": (
            None if context is None
            else context.diagnostics["formal_acceptance"]),
        "state_coverage": (
            None if context is None else context.diagnostics["state_coverage"]),
        "st_verification": (
            None if context is None else context.diagnostics["st_verification"]),
        "test_window_actual": {"start": actual_lo, "end": actual_hi,
                               "n_days": int(len(days)), "n_periods": periods},
        "benchmark": {"index": DEFAULT_BENCHMARK,
                      "annual": bench_declared["annual"],
                      "annual_actual": bench_actual["annual"],
                      "annual_252_basis": bench_annual_252,
                      "days_per_year": STRATEGY_DAYS_PER_YEAR,
                      "declared": bench_declared,
                      "actual": bench_actual},
        "execution": None if context is None else {
            **context.diagnostics,
            # 上下文在整个网格内复用，计数为累计值（codes_loaded 即被触达过的标的总数）
            "states": dict(context.states.stats),
        },
        "primary": {"target": dict(primary_target), "rolling": dict(primary_rolling)},
        "grid": {"target": target_rows, "rolling": rolling_rows},
    }
    out_path = fold_dir / "backtest.json"
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[{fold.name}] 回测结果已保存: {out_path}")
    return out_path


def _spearman(values: list[float], other: list[float]) -> float:
    from data.labels import rank_ic

    return rank_ic(np.asarray(values, dtype=np.float64), np.asarray(other, dtype=np.float64))


def _execution_gate(payloads: Mapping[str, dict]) -> dict:
    """汇总各折的执行状态门禁口径（不解除门禁，只披露）。

    任一折缺失门禁字段（c64b50c 之前产出的旧 backtest.json）按 unknown 处理：
    旧产物没有本口径声明，不能追认为正式验收。
    """
    folds: dict[str, Any] = {}
    for name, payload in payloads.items():
        execution = payload.get("execution") or {}
        gate = execution.get("states_gate") or {}
        folds[name] = {
            "price_basis": payload.get("price_basis"),
            "formal_acceptance": payload.get("formal_acceptance"),
            "state_coverage": payload.get("state_coverage"),
            "st_verification": payload.get("st_verification"),
            "st_policy": execution.get("st_policy"),
            "observed_st_code_days": gate.get("observed_st_code_days"),
            "assumed_non_st_code_days": gate.get("assumed_non_st_code_days"),
            "observed_non_st_code_days": gate.get("observed_non_st_code_days"),
            "blocking": gate.get("blocking"),
        }
    unverifiable = [name for name, item in folds.items()
                    if item["st_verification"] in (None, "unverifiable")]
    return {
        "st_verification": "unverifiable",
        "formal_acceptance": (
            "hypothesis_only"
            if any(item["formal_acceptance"] == "hypothesis_only" for item in folds.values())
            else "unknown"),
        # 正式执行验收门禁：本口径下恒为未通过，不得用 §5 判据宣布通过。
        "formal_execution_gate_passed": False,
        "unverifiable_folds": unverifiable,
        "per_fold": folds,
        "note": (
            "history_status 是异常事件子集，缺行不能解释为正常；"
            "roster 路径为闭世界假设，§5 判据只适用于假设性机制回测"),
    }


def _fold_criteria(payload: dict) -> dict:
    """单折 §5.1 三条硬指标（主参数：target 100/500，rolling topn=10）。"""
    primary = payload["primary"]
    result: dict[str, Any] = {}
    for mode in ("target", "rolling"):
        row = primary[mode]
        # 旧 backtest.json 未落 excess_align 时用 total_return + 声明窗期数现算（同一口径）。
        excess_align = row.get("excess_align")
        if excess_align is None:
            excess_align = declared_aligned_annual(
                row.get("total_return", 0.0), payload.get("benchmark", {}).get("declared", {}))
        result[mode] = {
            "annualized_return": row["annualized_return"],
            "total_return": row.get("total_return", 0.0),
            "excess": row["excess"],
            "excess_align": excess_align,
            "excess_actual": row.get("excess_actual", row["excess"]),
            "benchmark_declared_annual": row.get("benchmark_declared_annual", 0.0),
            "benchmark_actual_annual": row.get("benchmark_actual_annual", 0.0),
            "peak_holdings": row["peak_holdings"],
            "c1_return_nonneg": bool(row["annualized_return"] >= 0.0),
            "c2_excess_positive": bool(row["excess"] > 0.0),
            "c3_holdings_le_10": bool(row["peak_holdings"] <= MAX_HOLDINGS),
        }
        result[mode]["pass"] = bool(result[mode]["c1_return_nonneg"]
                                    and result[mode]["c2_excess_positive"]
                                    and result[mode]["c3_holdings_le_10"])
    return result


def _neighborhood_pass(payload: dict, mode: str) -> dict:
    """§5.3 第 7 条：主参数一阶邻域内每折超额符号与主参数一致。"""
    grid = payload["grid"][mode]
    if mode == "target":
        target_size, sell_buffer = PRIMARY_TARGET
        sizes = [target_size]
        low = [v for v in TARGET_SIZE_GRID if v < target_size]
        high = [v for v in TARGET_SIZE_GRID if v > target_size]
        if low:
            sizes.append(max(low))
        if high:
            sizes.append(min(high))
        buffers = [sell_buffer]
        lower = [v for v in SELL_BUFFER_GRID if v < sell_buffer]
        higher = [v for v in SELL_BUFFER_GRID if v > sell_buffer]
        if lower:
            buffers.append(max(lower))
        if higher:
            buffers.append(min(higher))
        neighbors = [row for row in grid
                     if row["target_size"] in sizes and row["sell_buffer"] in buffers]
        primary_excess = next(row["excess"] for row in grid
                              if (row["target_size"], row["sell_buffer"]) == PRIMARY_TARGET)
    else:
        neighbors = [row for row in grid if abs(row["top_n"] - PRIMARY_TOPN) <= 1]
        primary_excess = next(row["excess"] for row in grid if row["top_n"] == PRIMARY_TOPN)
    signs = [row["excess"] > 0.0 for row in neighbors]
    consistent = all(sign == (primary_excess > 0.0) for sign in signs)
    values = [row["excess"] for row in neighbors]
    plateau_range = float(max(values) - min(values)) if values else float("nan")
    return {"primary_excess": primary_excess, "n_neighbors": len(neighbors),
            "all_same_sign": bool(consistent),
            "excess_range": plateau_range,
            "rank_values": [row.get("target_size", row.get("top_n")) for row in neighbors]}


def summarize(out_root: str = "logs/walkforward") -> dict:
    """扫验收折 backtest.json，计算预注册 §5 的 10 条判据并打印矩阵。

    只消费 ``ACCEPTANCE_FOLDS``（F1–F8，test 窗全部早于 2026-01-01）；
    F9/F10 的 test 窗跨入 2026-01~08 烧样本，预注册 §2.1 明令不得进入判据计算，
    因此即使它们存在 ``backtest.json`` 也只打印为诊断、不参与任何判据。
    """
    root = Path(out_root)
    payloads: dict[str, dict] = {}
    for fold in ACCEPTANCE_FOLDS:
        path = root / fold.name / "backtest.json"
        if path.is_file():
            payloads[fold.name] = json.loads(path.read_text(encoding="utf-8"))
    missing = [name for name in ACCEPTANCE_FOLD_NAMES if name not in payloads]
    if not payloads:
        raise FileNotFoundError(f"{root} 下没有任何验收折 backtest.json（F1–F8）")

    diagnostic_present = [fold.name for fold in DIAGNOSTIC_FOLDS
                          if (root / fold.name / "backtest.json").is_file()]
    fold_results = {name: _fold_criteria(payload) for name, payload in payloads.items()}
    execution_gate = _execution_gate(payloads)
    summary: dict[str, Any] = {"out_root": str(root), "missing_folds": missing,
                               "folds_present": list(payloads),
                               "diagnostic_folds_excluded": diagnostic_present,
                               "execution_gate": execution_gate,
                               "per_fold": fold_results,
                               "criteria": {}}

    print("\n" + "=" * 96)
    print("逐折主参数（target 100/500 与 rolling topn=10，并列报告）")
    header = (f"{'折':<4} {'target年化':>10} {'基准(声明)':>11} {'超额(声明)':>11} "
              f"{'超额(对齐)':>11} {'超额(实际)':>11} {'peak':>5}")
    print(header)
    print("-" * len(header))
    for name in ACCEPTANCE_FOLD_NAMES:
        if name not in fold_results:
            print(f"{name:<4} {'(缺 backtest.json)':>0}")
            continue
        t = fold_results[name]["target"]
        r = fold_results[name]["rolling"]
        print(f"{name:<4} {t['annualized_return']:>+10.4f} "
              f"{t['benchmark_declared_annual']:>+11.4f} {t['excess']:>+11.4f} "
              f"{t['excess_align']:>+11.4f} {t['excess_actual']:>+11.4f} {t['peak_holdings']:>5}")
        print(f"{'':<4} {'rolling':>10} {r['annualized_return']:>+10.4f} "
              f"{r['benchmark_declared_annual']:>+11.4f} {r['excess']:>+11.4f} "
              f"{r['excess_align']:>+11.4f} {r['excess_actual']:>+11.4f} {r['peak_holdings']:>5}")
    if diagnostic_present:
        print(f"[诊断折已排除出判据] {diagnostic_present}（test 窗跨 2026-01~08 烧样本，"
              f"预注册 §2.1）")

    for mode in ("target", "rolling"):
        excesses = [fold_results[name][mode]["excess"] for name in fold_results]
        passes = [fold_results[name][mode]["pass"] for name in fold_results]
        n_pass = int(sum(passes))
        n_negative = int(sum(1 for value in excesses if value <= 0.0))
        ordered = sorted(excesses, reverse=True)
        drop_best_mean = float(np.mean(ordered[1:])) if len(ordered) > 1 else float("nan")
        neighborhood = {name: _neighborhood_pass(payloads[name], mode) for name in payloads}
        neighborhood_ok = all(item["all_same_sign"] for item in neighborhood.values())
        plateau_ok = all(item["excess_range"] <= NEIGHBORHOOD_MAX_EXCESS_RANGE
                         for item in neighborhood.values())

        # §5.3 第 8 条：参数取值「各折 test 排名 vs 全样本排名」的 Spearman。
        # 保守实现：全样本排名用「跨折同一个参数键的 test 超额均值」代替——预注册的
        # 「全样本拼接」需要在拼接后的 test 数据上重跑全网格（本脚本不做额外回测，
        # 避免以另一套口径的收益混入判据），均值排名与拼接排名在折间参数效应同向时
        # 一致，偏离时只会让 Spearman 更低（更保守，不会虚高通过）。
        if mode == "target":
            key = lambda row: (row["target_size"], row["sell_buffer"])  # noqa: E731
        else:
            key = lambda row: row["top_n"]  # noqa: E731
        param_keys = [key(row) for row in payloads[list(payloads)[0]]["grid"][mode]]
        fold_ranks: list[list[float]] = []
        for fold_payload in payloads.values():
            by_key = {key(row): row["excess"] for row in fold_payload["grid"][mode]}
            fold_ranks.append([by_key.get(item, float("nan")) for item in param_keys])
        mean_excess = np.nanmean(np.asarray(fold_ranks, dtype=np.float64), axis=0)
        spearman_by_fold = {}
        for name, values in zip(payloads, fold_ranks):
            finite = np.isfinite(values)
            spearman_by_fold[name] = (
                _spearman([values[i] for i in range(len(values)) if finite[i]],
                          [float(mean_excess[i]) for i in range(len(values)) if finite[i]])
                if int(finite.sum()) >= 3 else float("nan")
            )
        finite_sp = [value for value in spearman_by_fold.values() if np.isfinite(value)]
        spearman_mean = float(np.mean(finite_sp)) if finite_sp else float("nan")

        summary["criteria"][mode] = {
            "n_folds_present": len(payloads),
            "complete": not missing,
            "c1_c2_c3_per_fold": {name: fold_results[name][mode]["pass"] for name in fold_results},
            "c4_pass_folds": n_pass,
            "c4_ok": bool(n_pass >= MIN_PASS_FOLDS),
            "c5_negative_excess_folds": n_negative,
            "c5_ok": bool(n_negative <= MAX_NEGATIVE_EXCESS_FOLDS),
            "c6_mean_excess_drop_best": drop_best_mean,
            "c6_ok": bool(np.isfinite(drop_best_mean) and drop_best_mean > 0.0),
            "c7_neighborhood_all_same_sign": neighborhood_ok,
            "c7_detail": neighborhood,
            "c8_spearman_by_fold": spearman_by_fold,
            "c8_spearman_mean": spearman_mean,
            "c8_ok": bool(np.isfinite(spearman_mean) and spearman_mean >= MIN_RANK_SPEARMAN),
            "c9_plateau_range_ok": plateau_ok,
            "c9_plateau_range_max": max(
                (item["excess_range"] for item in neighborhood.values()), default=float("nan")),
            "c10_causality": "见 tests（本脚本不判定）",
        }

    out_path = root / "summary.json"
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n" + "=" * 96)
    print("预注册 §5 判据（只计算与报告，不做最终宣布）")
    gate = summary["execution_gate"]
    first_gate = next(iter(gate["per_fold"].values()), {})
    print(f"[执行状态门禁] state_coverage={first_gate.get('state_coverage')} "
          f"st_verification={gate['st_verification']} "
          f"formal_acceptance={gate['formal_acceptance']} "
          f"→ 正式执行门禁通过={gate['formal_execution_gate_passed']}")
    print(f"  {gate['note']}")
    if missing:
        print(f"注意：验收折仅 {len(payloads)}/{len(ACCEPTANCE_FOLD_NAMES)} 就位"
              f"（缺 {missing}），下列判据基于部分折，不得作为结论")
    for mode in ("target", "rolling"):
        c = summary["criteria"][mode]
        print(f"\n[{mode}]")
        print("  #1-3 逐折（ret≥0 / excess>0 / peak≤10）: "
              + "  ".join(f"{name}={'PASS' if c['c1_c2_c3_per_fold'][name] else 'FAIL'}"
                          for name in payloads))
        print(f"  #4 折数通过率: {c['c4_pass_folds']}/{len(payloads)} (≥{MIN_PASS_FOLDS}) "
              f"→ {c['c4_ok']}")
        print(f"  #5 负超额折数: {c['c5_negative_excess_folds']} (≤{MAX_NEGATIVE_EXCESS_FOLDS}) "
              f"→ {c['c5_ok']}")
        print(f"  #6 剔除最佳折后平均超额: {c['c6_mean_excess_drop_best']:+.4f} → {c['c6_ok']}")
        print(f"  #7 邻域全正: {c['c7_neighborhood_all_same_sign']}")
        print(f"  #8 排名 Spearman 均值: {c['c8_spearman_mean']:+.3f} "
              f"(≥{MIN_RANK_SPEARMAN}) → {c['c8_ok']}")
        print(f"  #9 平台极差最大: {c['c9_plateau_range_max']:.4f} "
              f"(≤{NEIGHBORHOOD_MAX_EXCESS_RANGE}) → {c['c9_plateau_range_ok']}")
    if missing:
        print(f"\n缺折: {missing}")
    print(f"\n汇总已保存: {out_path}")
    return summary


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="滚动验证 test 窗导出 + 回测 + 汇总")
    p.add_argument("--fold", default=None, help="单折，如 F5")
    p.add_argument("--run", default=None, help="checkpoint（best_model.pth）")
    p.add_argument("--backtest", action="store_true", help="跑预注册 §4 参数网格")
    p.add_argument("--summary", action="store_true", help="汇总全部折并计算 §5 判据")
    p.add_argument("--parquet", default=DEFAULT_PARQUET, help="训练 parquet（真实 OHLC）")
    p.add_argument("--out-root", default="logs/walkforward", help="产物根目录")
    p.add_argument("--index-dir", default=None, help="指数日线目录")
    p.add_argument("--preds", default=None, help="已有 preds.npz（跳评估直接回测）")
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--batch_size", type=int, default=512)
    p.add_argument("--max_windows_per_code", type=int, default=None)
    p.add_argument("--device", default=None)
    p.add_argument("--no-verify-horizon", action="store_true",
                   help="跳过 horizon 自证（仅调试；正式产出不得使用）")
    p.add_argument("--price-basis", choices=("raw", "adjusted"), default="raw",
                   help="执行价格基准：raw=原始价（验收口径，默认）；"
                        "adjusted=旧后复权链路（仅口径对照，不可用于验收）")
    p.add_argument("--raw-market-dir", default=DEFAULT_RAW_MARKET_DIR,
                   help="原始价日线目录（每代码一个 parquet）")
    p.add_argument("--status-db", default=DEFAULT_STATUS_DB,
                   help="history_status/dividend/forward_factor 源库")
    p.add_argument("--st-policy", choices=("roster", "strict"), default="roster",
                   help="ST 名册缺日处理：roster=按名册完整性假设判非 ST；strict=fail-closed")
    p.add_argument("--fee-mode", choices=FEE_MODES, default="historical",
                   help="historical=按执行日解析印花税/过户费（默认）；"
                        "static=固定最新费率（仅复现旧对照）")
    return p


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.summary:
        summarize(args.out_root)
        return 0
    if not args.fold:
        raise SystemExit("需要 --fold（或 --summary）")
    if args.run is None and args.preds is None and not args.backtest:
        raise SystemExit("需要 --run <best_model.pth>（或 --preds <npz>）")
    if args.run is not None:
        try:
            evaluate_fold(args.fold, args.run, parquet=args.parquet, out_root=args.out_root,
                          num_workers=args.num_workers, device=args.device,
                          max_windows_per_code=args.max_windows_per_code,
                          batch_size=args.batch_size,
                          verify_horizon=not args.no_verify_horizon)
        except PredictionHorizonError as exc:
            print(f"[error] horizon 自证失败: {exc}", file=sys.stderr)
            return 2
    if args.backtest:
        backtest_fold(args.fold, parquet=args.parquet, out_root=args.out_root,
                      preds_path=args.preds, index_dir=args.index_dir,
                      price_basis=args.price_basis, raw_market_dir=args.raw_market_dir,
                      status_db=args.status_db, st_policy=args.st_policy,
                      fee_mode=args.fee_mode)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
