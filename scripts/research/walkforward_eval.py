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

折集（``--fold-set``）：
  d0（默认）  历史 D0 折表与阈值（F1–F8 验收、7/8、负超额 ≤3），行为不变；
  v2          ``walkforward_folds_v2`` 折表（F1–F10 全为验收、8/10），配
              ``--thresholds`` 时邻域按显式阈值 ±``--neighborhood-band`` 判定。

ST 过滤（``--st-filter``，默认关闭）
-----------------------------------
``--st-filter`` 打开的是**策略层新买入资格**过滤（``buy_eligible_lookup``，
``backtest/cnn_adapter/st_filter.py``）：用 ``history_status`` 事件表判断信号日
附近是否有 ST/退市风险/暂停上市/当日停牌记录，命中则当日不允许该 code 新买入，
不强制卖出已有持仓、不改排名与退出判定。它只作用于 ``target`` 模式网格。

它与 ``--st-policy``（执行层 ST 名册）是**两个不同的东西**：
- ``--st-policy``：core 裁决的拒单口径（``roster`` 闭世界假设 / ``strict``
  fail-closed），作用于**成交流程**，不改候选名单；两条分支都不解除正式执行门禁。
- ``--st-filter``：策略层候选资格，不改执行层；默认关闭，关闭时 D0 结果逐位不变。
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from collections import OrderedDict
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from backtest_core.contracts.config import ExecutionConfig
from backtest_core.ext.ashare_ca.ashare_io.raw_execution_states import RawExecutionStateLookup

import scripts.eval_bins_mapping as eval_mod
from backtest.cnn_adapter.common import npz_fingerprint
from backtest.cnn_adapter.predictions import PREDICTED_HORIZON, CnnPredictionAdapter
from backtest.cnn_adapter.runner import run_cnn_backtest
from backtest.cnn_adapter.st_filter import (
    StFilterConfig,
    build_st_buy_eligible_from_preds,
    st_filter_summary,
)
from backtest.engine import benchmark_index_nav, nav_metrics
from config.defaults import DEFAULT_PARQUET
from config.paths import INDEX_DIR, RAW_MARKET_DIR, ST_FILTER_DB, STATUS_DB
from scripts.research.neighborhood_validation import (
    FEE_MODES,
    INITIAL_CAPITAL,
    fee_kwargs,
    load_index,
    slice_window,
)
from scripts.research.protocol_identity import (
    assert_fold_artifact_protocol,
    assert_out_root_writable,
    assert_preds_meta_protocol,
    assert_protocol_matches_run_identity,
    build_training_provenance,
)
from scripts.research.run_fingerprint import FrozenPathWriteError, assert_writable
from scripts.research.walkforward_actions import (
    audit_raw_limit_fills,
    build_execution_calendar,
    load_action_bundle,
)
from scripts.research.walkforward_folds import (
    ACCEPTANCE_FOLD_NAMES,
    ACCEPTANCE_FOLDS,
    DIAGNOSTIC_FOLDS,
    TRAIN_PROTOCOLS,
    Fold,
    fold_for_protocol,
    get_fold,
)
from scripts.research.walkforward_folds_v2 import (
    ACCEPTANCE_FOLD_NAMES_V2,
    ACCEPTANCE_FOLDS_V2,
    get_fold_v2_for_protocol,
)
from scripts.run_backtest import (
    _HORIZON_CANDIDATES,
    PredictionHorizonError,
    load_preds,
)

__all__ = ["backtest_fold", "evaluate_fold", "summarize", "verify_labels_horizon"]

# 原始价执行上下文的数据源（与审计/quant 导出同源）。
# 路径由 config.paths 统一解析：Windows 实验机 Z: / Linux 本机 quant-data。
DEFAULT_RAW_MARKET_DIR = RAW_MARKET_DIR
DEFAULT_STATUS_DB = STATUS_DB
# 策略层 ST/退市风险过滤（--st-filter）的默认事件库与自然日窗口。
DEFAULT_ST_FILTER_DB = ST_FILTER_DB
DEFAULT_ST_FILTER_LOOKBACK_DAYS = 10
# 期末清仓缓冲交易日数（runner 的 build_terminal_plan 硬编码 3，必须一致）
TERMINAL_BUFFER_DAYS = 3
# 现金分红税务口径（与 ``backtest_core.ext.ashare_ca.ca_core.corporate_actions.TaxPolicy`` 同值域）。
# 默认 ``pretax``：现金分红按税前总额入账，历史结果逐位不变。
# ``cash_dividend_20pct_stress`` 是**压力情景**（按毛股息 20% 预扣），不是实际个人税结果。
DIVIDEND_TAX_POLICIES: tuple[str, ...] = ("pretax", "cash_dividend_20pct_stress")
DEFAULT_DIVIDEND_TAX_POLICY = "pretax"

# 预注册 §4 冻结网格（不得在代码里另立一套）。
TARGET_SIZE_GRID: tuple[int, ...] = (60, 80, 100, 120, 150, 200)
SELL_BUFFER_GRID: tuple[int, ...] = (0, 200, 500)
TOPN_GRID: tuple[int, ...] = (8, 9, 10, 11, 12)
# 预注册 §4 主参数。
PRIMARY_TARGET: tuple[int, int] = (100, 500)
PRIMARY_TOPN = 10
# 预注册 §5.1 主参数退出阈值（= target_size 100 + sell_buffer 500）。
# ``--thresholds`` 显式阈值模式下未显式给出主阈值时的回退值。
DEFAULT_PRIMARY_THRESHOLD = 600
# 预注册 §5.3 阈值。
NEIGHBORHOOD_MAX_EXCESS_RANGE = 0.15
MIN_RANK_SPEARMAN = 0.5
# 预注册 §5.2 阈值（D0 口径；按 fold_set 取值见下方映射）。
MIN_PASS_FOLDS = 7
MAX_NEGATIVE_EXCESS_FOLDS = 3
# 判据阈值按折集分档：D0 为 8 折口径（7/8=87.5%）；v2 为 10 折口径（8/10=80%）。
# 负超额折数 v2 保持 3（10 折 = 30%，比 D0 的 3/8=37.5% 更严，不放宽）。
MIN_PASS_FOLDS_BY_FOLD_SET: dict[str, int] = {"d0": MIN_PASS_FOLDS, "v2": 8}
MAX_NEGATIVE_EXCESS_FOLDS_BY_FOLD_SET: dict[str, int] = {
    "d0": MAX_NEGATIVE_EXCESS_FOLDS, "v2": 3}
# 折集名（与 walkforward_train 的 --fold-set 同值）。
FOLD_SETS: tuple[str, ...] = ("d0", "v2")
# 折集默认产物根：d0 保持既有目录，v2 用独立目录，避免两套协议产物混放。
DEFAULT_OUT_ROOT_BY_FOLD_SET: dict[str, str] = {
    "d0": "logs/walkforward",
    "v2": "logs/walkforward_v2",
}
# 半年协议下的 v2 产物根：与 expanding 的 ``logs/walkforward_v2`` 完全隔离。
HALF_YEAR_OUT_ROOT_BY_FOLD_SET: dict[str, str] = {
    "v2": "logs/walkforward_v2_halfyear",
}

# 年化基数：策略侧 core ``MetricMethodology`` 默认 242 天；基准必须同源，
# 否则 excess 跨基数相减会制造 0.3~2.0 pp 的伪超额（见 annualized_from_nav）。
STRATEGY_DAYS_PER_YEAR = 242
# 硬约束：任意交易日持仓 ≤ 10（与 target_strategy._MAX_HOLDINGS 同值）。
MAX_HOLDINGS = 10

# 基准指数目录：两平台都取 config.paths.INDEX_DIR（Windows Z:/prd/...，
# Linux <quant-data>/prd/...）。保留 _WIN/_POSIX 别名以兼容既有调用点。
DEFAULT_INDEX_DIR_WIN = INDEX_DIR
DEFAULT_INDEX_DIR_POSIX = INDEX_DIR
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


def _resolve_fold(fold_name: str, fold_set: str = "d0",
                  train_protocol: str = "expanding") -> Fold:
    """按折集 + 训练协议取折定义。

    ``expanding`` 返回折表原对象（行为与既有完全一致）；``half_year`` 只改
    ``train_start``，``val``/``test`` 不变（评估/回测只消费 test 窗）。
    """
    if fold_set not in FOLD_SETS:
        raise ValueError(f"未知折集 {fold_set!r}，可选 {list(FOLD_SETS)}")
    if train_protocol not in TRAIN_PROTOCOLS:
        raise ValueError(
            f"未知训练协议 {train_protocol!r}，可选 {list(TRAIN_PROTOCOLS)}")
    if fold_set == "v2":
        return get_fold_v2_for_protocol(fold_name, train_protocol)
    return fold_for_protocol(get_fold(fold_name), train_protocol)


def _acceptance_folds(fold_set: str = "d0") -> tuple[Fold, ...]:
    return ACCEPTANCE_FOLDS_V2 if fold_set == "v2" else ACCEPTANCE_FOLDS


def _acceptance_fold_names(fold_set: str = "d0") -> tuple[str, ...]:
    return ACCEPTANCE_FOLD_NAMES_V2 if fold_set == "v2" else ACCEPTANCE_FOLD_NAMES


def _diagnostic_fold_names(fold_set: str = "d0") -> tuple[str, ...]:
    """诊断折名：v2 全部 10 折均为验收折，故诊断折为空。"""
    if fold_set == "v2":
        return ()
    return tuple(fold.name for fold in DIAGNOSTIC_FOLDS)


def _resolve_out_root(out_root: str | None, fold_set: str = "d0",
                      train_protocol: str = "expanding") -> str:
    """产物根：显式值优先，否则按折集 + 协议取默认。

    只有 ``v2`` + ``half_year`` 走独立目录（``logs/walkforward_v2_halfyear``）；
    ``d0`` 与 ``v2`` + ``expanding`` 保持原默认值（行为零漂移）。
    """
    if out_root:
        return out_root
    if train_protocol == "half_year" and fold_set in HALF_YEAR_OUT_ROOT_BY_FOLD_SET:
        return HALF_YEAR_OUT_ROOT_BY_FOLD_SET[fold_set]
    return DEFAULT_OUT_ROOT_BY_FOLD_SET[fold_set]


def evaluate_fold(fold_name: str, run: str, *, parquet: str = DEFAULT_PARQUET,
                  out_root: str | None = None, num_workers: int = 4,
                  device: str | None = None, max_windows_per_code: int | None = None,
                  batch_size: int = 512, verify_horizon: bool = True,
                  fold_set: str = "d0",
                  train_protocol: str = "expanding") -> Path:
    """在 fold 的 test 窗导出 preds.npz（4 键），并做 horizon 自证。"""
    fold = _resolve_fold(fold_name, fold_set, train_protocol)
    out_root = _resolve_out_root(out_root, fold_set, train_protocol)
    run_path = Path(run)
    if not run_path.is_file():
        raise FileNotFoundError(f"checkpoint 不存在: {run_path}")
    # 写入前身份保护：显式 checkpoint、显式 out-root、既有 meta 都必须与请求协议一致。
    run_identity = run_path.parent / "run_identity.json"
    if run_identity.is_file():
        assert_protocol_matches_run_identity(run_identity, train_protocol,
                                            fold_set=fold_set)
    assert_out_root_writable(
        out_root, train_protocol,
        expanding_root=(DEFAULT_OUT_ROOT_BY_FOLD_SET[fold_set]
                        if fold_set in DEFAULT_OUT_ROOT_BY_FOLD_SET else None))
    fold_dir = Path(out_root) / fold.name
    existing_meta = fold_dir / "preds_meta.json"
    if existing_meta.is_file():
        assert_preds_meta_protocol(existing_meta, train_protocol, fold_set=fold_set)
    fold_dir.mkdir(parents=True, exist_ok=True)
    preds_path = fold_dir / "preds.npz"

    args = _eval_args(fold, run=str(run_path), parquet=parquet, preds_cache=str(preds_path),
                      num_workers=num_workers, device=device,
                      max_windows_per_code=max_windows_per_code, batch_size=batch_size)
    print(f"[{fold.name}] fold_set={fold_set} 评估 test 窗 "
          f"{fold.test_start}~{fold.test_end} → {preds_path}")
    eval_mod.evaluate(args)

    if not preds_path.is_file():
        raise FileNotFoundError(f"预测缓存未生成: {preds_path}")
    run_cfg = eval_mod._load_run_config(str(run_path))
    meta = {"preds": str(preds_path), "fold": fold.name, "checkpoint": str(run_path),
            "label_mode": str(run_cfg.get("LABEL_MODE", "absolute")),
            "predicted_horizon": PREDICTED_HORIZON,
            "verified_horizon": None, "verified": False}
    # 可追溯身份：协议 + 折窗 + 源 run_identity 路径/sha256（下游不依赖 CLI 自描述）。
    meta["train_identity"] = build_training_provenance(
        train_protocol=train_protocol, fold=fold.as_dict(),
        run_identity_path=run_identity, fold_set=fold_set)
    if train_protocol != "expanding":
        meta["train_protocol"] = train_protocol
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
    dividend_tax_policy: str = DEFAULT_DIVIDEND_TAX_POLICY
    _raw_records_cache: dict = field(default_factory=dict, repr=False, compare=False)
    _raw_bytes_cache: OrderedDict[Path, bytes] = field(default_factory=OrderedDict, repr=False, compare=False)
    _adapter_cache: dict = field(default_factory=dict, repr=False, compare=False)
    _adapter_by_fingerprint: dict = field(default_factory=dict, repr=False, compare=False)


def build_fold_execution_context(
    cache: Mapping[str, Any],
    *,
    fold_name: str,
    index_dates: Any,
    raw_market_dir: str,
    status_db: str,
    st_policy: str = "roster",
    corporate_actions: bool = True,
    dividend_tax_policy: str = DEFAULT_DIVIDEND_TAX_POLICY,
) -> FoldExecutionContext:
    """构造原始价执行上下文：交易日历（含锚点与期末 buffer）+ 名册 + 除权参考。

    日历必须含锚点日（信号首日前最后一个交易日）：core 用它承载初始资金，且要求
    首个执行日严格早于首个信号日；末尾必须有 3 个 buffer 交易日供 E 日后清仓成交
    （与 ``execution_audit.build_terminal_plan(buffer_days=3)`` 一致）。

    ``dividend_tax_policy`` 只决定现金分红应收的预扣比例（``pretax`` 为默认、逐位
    保持既有结果）；它不改变名册、除权参考或日历，因此上下文构造本身与该值无关。
    非默认口径必须 ``corporate_actions=True``（公司行动账务是预扣的唯一载体），
    否则构造前直接拒绝。
    """
    if dividend_tax_policy not in DIVIDEND_TAX_POLICIES:
        raise ValueError(
            f"dividend_tax_policy must be one of {DIVIDEND_TAX_POLICIES}, "
            f"got {dividend_tax_policy!r}")
    if dividend_tax_policy != DEFAULT_DIVIDEND_TAX_POLICY and not corporate_actions:
        # 关掉公司行动账务时 bundle 无公司行动 → 没有现金分红应收可预扣，stress
        # 口径会静默退化为 pretax 却仍被声明。公司行动账务是预扣的唯一载体，
        # 故在任何数据读取/日历构造之前 fail-closed。
        raise ValueError(
            f"dividend_tax_policy={dividend_tax_policy!r} 需要 corporate_actions=True"
            f"（公司行动账务是预扣的唯一载体）")
    days = np.unique(np.asarray(cache["dates"]).astype("datetime64[D]"))
    if len(days) == 0:
        raise ValueError(f"{fold_name}: 预测缓存无日期")
    signal_start = pd.Timestamp(days[0]).date()
    signal_end = pd.Timestamp(days[-1]).date()
    codes = sorted({str(code) for code in np.unique(np.asarray(cache["codes"])).tolist()})
    calendar = build_execution_calendar(
        index_dates, signal_start=signal_start, signal_end=signal_end,
        buffer_days=TERMINAL_BUFFER_DAYS,
    )
    bundle = load_action_bundle(
        db_path=status_db, raw_dir=raw_market_dir, codes=codes,
        start=calendar[0], end=calendar[-1],
        include_corporate_actions=corporate_actions,
    )
    raw_bytes_cache: OrderedDict[Path, bytes] = OrderedDict()
    states = RawExecutionStateLookup(
        raw_market_dir, calendar=calendar, roster=bundle.roster, st_policy=st_policy,
        ex_references=bundle.ex_references, raw_bytes_cache=raw_bytes_cache,
    )
    # 状态门禁口径显式落盘：roster 是闭世界假设，不能解除正式执行门禁。
    states_gate = states.diagnose(calendar=calendar)["states_gate"]
    action_diagnostics = dict(bundle.diagnostics)
    if dividend_tax_policy != DEFAULT_DIVIDEND_TAX_POLICY:
        # 默认 ``pretax`` 时 bundle 的诊断已逐字记录同一事实，不改写以保持产物逐位不变。
        # ``tax_note`` 也必须一并覆盖：bundle 里是硬编码的「按税前总额入账」文案，
        # 只改 status 会让 stress 产物同时声称「已预扣」与「税前入账」（自相矛盾）。
        action_diagnostics["dividend_tax_status"] = dividend_tax_policy
        action_diagnostics["corporate_action_tax"] = (
            f"{dividend_tax_policy}（按毛股息 20% 预扣的压力情景，非实际个人税结果）")
        action_diagnostics["tax_note"] = (
            "现金分红按毛股息 20% 预扣（压力情景）；持股期差别化个税"
            "（>1年免税、1月-1年10%、<1月20%）未实现，故本结果不等于完整税后结果")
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
        "actions": action_diagnostics,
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
    if dividend_tax_policy != DEFAULT_DIVIDEND_TAX_POLICY:
        diagnostics["dividend_tax_policy"] = dividend_tax_policy
    return FoldExecutionContext(
        calendar=calendar, evaluation_end=signal_end,
        execution_config=ExecutionConfig(final_liquidation="mark"), states=states,
        actions=bundle.provider, period_id=f"walkforward-{fold_name}",
        diagnostics=diagnostics, dividend_tax_policy=dividend_tax_policy,
        _raw_bytes_cache=raw_bytes_cache,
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
                       fee_mode: str = "historical",
                       ledger_path: str | Path | None = None,
                       raw_trades_path: str | Path | None = None,
                       **params: Any) -> Any:
    """单点回测：``context`` 为原始价执行上下文时走真实价链路，否则走旧后复权链路。

    费用与价格基准正交：``fee_mode`` 独立决定印花税/过户费按执行日解析还是固定最新费率。

    ``ledger_path`` / ``raw_trades_path`` 原样透传给 :func:`run_cnn_backtest`（只影响
    证据落盘位置，不进引擎行为）；两者默认 ``None`` 时与旧路径逐位一致。

    ``corporate_action_tax_policy`` 从执行上下文取（``context.dividend_tax_policy``），
    默认 ``pretax``；非默认值会让现金分红应收按毛股息扣税，进而改变后续买入预算。
    """
    if context is None:
        return run_cnn_backtest(
            pred_cache=cache, parquet_path=parquet, mode=mode,
            initial_capital=INITIAL_CAPITAL, **fee_kwargs(fee_mode), **params,
            ledger_path=ledger_path, raw_trades_path=raw_trades_path,
        )
    adapter_entry = context._adapter_cache.get(id(cache))
    if adapter_entry is not None and adapter_entry[0] is cache:
        _, adapter, fp = adapter_entry
    else:
        fp = npz_fingerprint(cache)
        adapter = context._adapter_by_fingerprint.get(fp)
        if adapter is None:
            adapter = CnnPredictionAdapter(
                cache, model_name="cnn_transformer", checkpoint="unknown",
                bins_version="unknown", eval_script_version="unknown",
            )
            if len(context._adapter_by_fingerprint) >= 4:
                context._adapter_by_fingerprint.clear()
            context._adapter_by_fingerprint[fp] = adapter
        if len(context._adapter_cache) >= 4:
            context._adapter_cache.clear()
        context._adapter_cache[id(cache)] = (cache, adapter, fp)
    avail = adapter.available_dates
    raw_cache_key = (str(raw_market_dir), avail[0] if avail else None, avail[-1] if avail else None)
    raw_records_cache = context._raw_records_cache.setdefault(raw_cache_key, {})
    return run_cnn_backtest(
        pred_cache=cache, parquet_path=parquet, mode=mode,
        initial_capital=INITIAL_CAPITAL, **fee_kwargs(fee_mode), **params,
        execution_calendar=context.calendar, evaluation_end=context.evaluation_end,
        raw_market_path=raw_market_dir,
        verified_execution_states=context.states,
        corporate_action_provider=context.actions,
        corporate_action_tax_policy=getattr(
            context, "dividend_tax_policy", DEFAULT_DIVIDEND_TAX_POLICY),
        execution_config=context.execution_config,
        period_id=context.period_id,
        ledger_path=ledger_path, raw_trades_path=raw_trades_path,
        prediction_adapter=adapter,
        raw_records_cache=raw_records_cache,
        raw_bytes_cache=context._raw_bytes_cache,
        data_fingerprint=fp,
    )


def _primary_target_combo(target_combos: list[tuple[int, int]],
                          thresholds: list[int] | None,
                          primary_threshold: int | None) -> tuple[int, int]:
    """target 网格里的主参数点 ``(target_size, sell_buffer)``。

    显式阈值模式下与 ``primary_target`` 行选取同口径（阈值最接近
    ``primary_threshold``，平局取网格中靠前者）；否则即预注册 ``PRIMARY_TARGET``。
    ``primary_threshold is None`` 时回退 ``DEFAULT_PRIMARY_THRESHOLD``（600），
    与 CLI ``--primary-threshold`` 未给出时的语义一致。
    """
    if thresholds:
        target_threshold = (DEFAULT_PRIMARY_THRESHOLD if primary_threshold is None
                            else int(primary_threshold))
        return min(target_combos,
                   key=lambda combo: abs(int(combo[0] + combo[1]) - target_threshold))
    return PRIMARY_TARGET


def _payload_tax_policy_source(payload: Mapping[str, Any]) -> tuple[str | None, str | None]:
    """从 ``backtest.json`` 载荷取出两处可能的税务口径声明。

    返回 ``(顶层 dividend_tax_policy, execution.actions.dividend_tax_status)``；
    任一处缺失即返回 ``None``（是否回退默认由调用方决定）。
    """
    top = payload.get("dividend_tax_policy")
    execution = payload.get("execution")
    actions = execution.get("actions") if isinstance(execution, Mapping) else None
    status = actions.get("dividend_tax_status") if isinstance(actions, Mapping) else None
    return top, status


def _resolve_fold_tax_policy(payload: Mapping[str, Any], fold_name: str) -> tuple[str, str]:
    """解析单折税务口径，返回 ``(policy, source)``。

    来源优先：折产物自身记录（顶层 ``dividend_tax_policy`` 或
    ``execution.actions.dividend_tax_status``）。两者都存在且不一致 → raise
    （同一产物自相矛盾，不得任选其一）。两处都缺 → 按历史默认 ``pretax`` 处理，
    ``source="default_assumed"``；未知口径值同样 raise（无法安全比较）。
    """
    top, status = _payload_tax_policy_source(payload)
    for label, value in (("顶层 dividend_tax_policy", top),
                         ("execution.actions.dividend_tax_status", status)):
        if value is not None and str(value) not in DIVIDEND_TAX_POLICIES:
            raise ValueError(
                f"{fold_name}: {label}={value!r} 不是已知税务口径 "
                f"{list(DIVIDEND_TAX_POLICIES)}；无法在汇总层安全解释")
    if top is not None and status is not None and str(top) != str(status):
        raise ValueError(
            f"{fold_name}: 税务口径自相矛盾 —— 顶层 dividend_tax_policy={top!r} "
            f"vs execution.actions.dividend_tax_status={status!r}")
    if top is not None:
        return str(top), "fold_artifacts"
    if status is not None:
        return str(status), "fold_artifacts"
    return DEFAULT_DIVIDEND_TAX_POLICY, "default_assumed"


def _artifact_dividend_tax_policy(artifact_path: str | Path) -> str:
    """读既有 ``backtest.json`` 记录的税务口径；两处都缺即历史 ``pretax`` 产物。"""
    payload = json.loads(Path(artifact_path).read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        raise TypeError(f"{artifact_path}: backtest.json 顶层不是对象，无法读取税务口径")
    return _resolve_fold_tax_policy(payload, Path(artifact_path).parent.name)[0]


def _assert_tax_policy_writable(out_root: str | Path,
                                existing_backtest: Path, requested: str, *,
                                default_root: str | Path) -> None:
    """税务口径写入保护（``protocol_identity`` 只验训练协议，不验税务口径）。

    三道 fail-closed：
    1. 请求非默认口径时，拒绝写该折集/协议的默认根（那里是历史 ``pretax`` 产物）；
    2. 目标已有 ``backtest.json`` 且记录的税务口径与请求不同 → 拒绝覆写
       （同协议、异税产物不得被静默替换）；
    3. ``out_root`` 下**任一**已存在折的税务口径与本次请求不同 → 拒绝
       （同一产物根不得混放不同税务口径；``summary`` 会按根汇总，混根即失真）。
       根内只有 ``summary.json`` 或空目录时不阻止首次运行。
    """
    if requested != DEFAULT_DIVIDEND_TAX_POLICY:
        if Path(out_root).resolve() == Path(default_root).resolve():
            raise ValueError(
                f"拒绝写入：{out_root} 是该折集/协议的默认产物根（历史 "
                f"{DEFAULT_DIVIDEND_TAX_POLICY} 结果），但本次请求 "
                f"dividend_tax_policy={requested!r}；请显式传独立的 --out-root")
    if existing_backtest.is_file():
        recorded = _artifact_dividend_tax_policy(existing_backtest)
        if recorded != requested:
            raise ValueError(
                f"拒绝覆写：{existing_backtest} 记录的 dividend_tax_policy="
                f"{recorded!r}，本次请求 {requested!r}；异税产物必须写到独立 --out-root")
    root = Path(out_root)
    if not root.is_dir():
        return
    conflicts: list[tuple[str, str]] = []
    for artifact in sorted(root.glob("*/backtest.json")):
        recorded = _artifact_dividend_tax_policy(artifact)
        if recorded != requested:
            conflicts.append((artifact.parent.name, recorded))
    if conflicts:
        detail = "、".join(f"{name}={policy!r}" for name, policy in conflicts)
        raise ValueError(
            f"拒绝写入：{out_root} 内已有税务口径不同的折（{detail}），"
            f"本次请求 {requested!r}；同一产物根不得混放不同税务口径，"
            f"请显式传独立的 --out-root")


def backtest_fold(fold_name: str, *, parquet: str = DEFAULT_PARQUET,
                  out_root: str | None = None, preds_path: str | None = None,
                  index_dir: str | None = None, price_basis: str = "raw",
                  raw_market_dir: str = DEFAULT_RAW_MARKET_DIR,
                  status_db: str = DEFAULT_STATUS_DB,
                  st_policy: str = "roster",
                  fee_mode: str = "historical",
                  fold_set: str = "d0",
                  thresholds: list[int] | None = None,
                  primary_threshold: int | None = None,
                  st_filter: bool = False,
                  st_filter_db: str = DEFAULT_ST_FILTER_DB,
                  st_filter_lookback_days: int = DEFAULT_ST_FILTER_LOOKBACK_DAYS,
                  train_protocol: str = "expanding",
                  write_ledger: bool = False,
                  board_cap: int | None = None,
                  board_prefix: str = "688",
                  arm_identity_path: str | Path | None = None,
                  dividend_tax_policy: str = DEFAULT_DIVIDEND_TAX_POLICY,
                  target_only: bool = False) -> Path:
    """在 fold 的 test 子窗口跑预注册 §4 全网格，落盘 backtest.json。

    ``target_only=True`` 仅运行主档 target100/sell500，不包含 rolling 或稳定性网格；
    部分产物标记 evaluation_scope，不能进入 full summary/preflight。

    ``price_basis``：
    - ``raw``（默认，验收口径）：执行价/估值/整手/涨跌停全部用原始价
      ``Z:/dev/kline/day``，并接 ST 名册与公司行动账务（D1/D5/D7）；
    - ``adjusted``：旧的 train parquet 后复权链路，仅供口径对照复现，不可用于验收。

    原始价下 ``initial_capital`` 由锚点日（信号首日前最后一个交易日）承载，期末
    额外 3 个 buffer 交易日用于清仓；两者由 ``build_execution_calendar`` 生成。

    ``fee_mode``：``historical``（默认）按每笔成交的执行日解析印花税/过户费；
    ``static`` 固定最新费率，仅供复现旧对照。价格基准与费用口径正交。

    ``thresholds``：显式指定要回测的退出阈值列表（``rank > threshold`` 触发卖出）。
    卖出条件只有 ``rank > target_size + sell_buffer``，两参数只以和起作用，因此固定
    ``target_size=100``、令 ``sell_buffer = threshold - 100`` 即可唯一表示一个阈值，
    避免同一阈值重复跑。为 ``None`` 时保持既有 18 点网格。

    ``primary_threshold``：显式阈值模式下主参数点的阈值。``None``（CLI 未给出）时回退
    ``DEFAULT_PRIMARY_THRESHOLD``（600，预注册 §5.1）；18 点网格路径不受影响，仍取
    ``PRIMARY_TARGET``。

    ``st_filter``（默认 False，与 ``st_policy`` 无关）：开启后按 ``st_filter_db``
    的 ``history_status`` 事件表构建**策略层新买入资格**（``buy_eligible_lookup``，
    见 ``backtest/cnn_adapter/st_filter.py``），只过滤新买入候选，不强制卖出、不改
    排名与退出判定，也不触碰执行层 ST 拒单（``st_policy``）。仅 ``target`` 模式网格
    生效（``rolling`` 策略无该注入点）；关闭时 D0 结果逐位不变。

    ``write_ledger``（默认 False）：只对 **primary target 主档**那一次回测额外落
    ``<fold_dir>/ledger.jsonl``（``ExecutionUpdate`` 逐条，含权威 ``post_state``），
    供判据 #3 的占用并集重建（``scripts/research/c3_union_from_ledger.py``）。
    网格其余点不写 ledger（体积）；关闭时不产生 ``ledger.jsonl``，``backtest.json``
    与旧路径逐字节相同。

    ``dividend_tax_policy``（默认 ``pretax``）：现金分红税务口径，可选
    ``pretax`` / ``cash_dividend_20pct_stress``。后者按毛股息 20% 预扣，属于**压力
    情景**（不是实际个人税结果），会减少到账现金、改变后续买入预算与持仓路径；
    默认值下产物与历史结果逐位一致。该口径只能经原始价执行上下文下传，因此仅
    ``price_basis="raw"`` 支持非默认值；``adjusted`` 链路在参数校验区直接拒绝。

    ``board_cap``（默认 ``None`` = 不变，零漂移）：板块暴露上限，只注入 **target
    网格**（``rolling`` 行无等价语义，仍是未约束基线）。透传给 ``run_cnn_backtest``，
    由 :class:`BoardCapTargetStrategy` 限制新买入的 ``board_prefix``（默认 ``688``）
    只数。``backtest.json`` 结构不变；臂身份另落 ``arm_identity_path``（默认
    ``<fold_dir>/arm_identity.json``，仅 ``board_cap`` 非 ``None`` 时写）。
    """
    if target_only and (thresholds is not None or primary_threshold not in (None, 600)):
        raise ValueError("target_only fixes target=100/sell_buffer=500/threshold=600")
    if price_basis not in ("raw", "adjusted"):
        raise ValueError(f"price_basis must be 'raw' or 'adjusted', got {price_basis!r}")
    if fee_mode not in FEE_MODES:
        raise ValueError(f"fee_mode must be one of {FEE_MODES}, got {fee_mode!r}")
    if dividend_tax_policy not in DIVIDEND_TAX_POLICIES:
        raise ValueError(
            f"dividend_tax_policy must be one of {DIVIDEND_TAX_POLICIES}, "
            f"got {dividend_tax_policy!r}")
    if dividend_tax_policy != DEFAULT_DIVIDEND_TAX_POLICY and price_basis != "raw":
        # 税务口径只能经原始价执行上下文下传（``_run_fold_backtest`` 在
        # ``context is None`` 时不传 ``corporate_action_tax_policy``）。adjusted 链路
        # 得到 ``context=None``，此时接受该参数会按 pretax 执行却把请求值写进
        # ``backtest.json`` → 虚假声明，故在任何写盘/数据加载前 fail-closed。
        raise ValueError(
            f"dividend_tax_policy={dividend_tax_policy!r} 只在 price_basis='raw' 下生效；"
            f"adjusted 链路无执行上下文（context=None），不会应用税务口径。"
            f"请改用 --price-basis raw，或保持 pretax。")
    if board_cap is not None:
        if isinstance(board_cap, bool) or not isinstance(board_cap, int) or board_cap <= 0:
            raise ValueError(f"board_cap must be a positive int or None, got {board_cap!r}")
        if not isinstance(board_prefix, str) or not board_prefix.strip():
            raise ValueError(f"board_prefix must be a non-empty string, got {board_prefix!r}")
    # CLI 默认 None（便于 summarize 回读 backtest.json 记录值）；回测入口统一归一化，
    # 与预注册 §5.1 主参数阈值 600 一致。18 点网格路径不读取该值。
    if primary_threshold is None:
        primary_threshold = DEFAULT_PRIMARY_THRESHOLD
    else:
        primary_threshold = int(primary_threshold)
    fold = _resolve_fold(fold_name, fold_set, train_protocol)
    out_root = _resolve_out_root(out_root, fold_set, train_protocol)
    fold_dir = Path(out_root) / fold.name
    # 写入前身份保护：显式 out-root、既有 backtest.json、既有 preds meta 都要同协议。
    assert_out_root_writable(
        out_root, train_protocol,
        expanding_root=(DEFAULT_OUT_ROOT_BY_FOLD_SET[fold_set]
                        if fold_set in DEFAULT_OUT_ROOT_BY_FOLD_SET else None))
    existing_backtest = fold_dir / "backtest.json"
    if existing_backtest.is_file():
        assert_fold_artifact_protocol(existing_backtest, train_protocol,
                                      fold_set=fold_set)
        existing_scope = json.loads(existing_backtest.read_text(encoding="utf-8")).get(
            "evaluation_scope", "full_grid")
        requested_scope = "target_primary_only" if target_only else "full_grid"
        if existing_scope != requested_scope:
            raise ValueError("evaluation scope differs; use an independent out-root")
    _assert_tax_policy_writable(
        out_root, existing_backtest, dividend_tax_policy,
        default_root=_resolve_out_root(None, fold_set, train_protocol))
    existing_meta = fold_dir / "preds_meta.json"
    if existing_meta.is_file():
        assert_preds_meta_protocol(existing_meta, train_protocol, fold_set=fold_set)
    fold_dir.mkdir(parents=True, exist_ok=True)
    npz = Path(preds_path) if preds_path else fold_dir / "preds.npz"
    if not npz.is_file():
        raise FileNotFoundError(f"预测缓存不存在: {npz}（先跑 evaluate 步骤）")
    if preds_path:
        # 显式 --preds：其来源推理目录的 meta 也必须与请求协议一致。
        source_meta = npz.parent / "preds_meta.json"
        if source_meta.is_file():
            assert_preds_meta_protocol(source_meta, train_protocol, fold_set=fold_set)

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

    # 策略层 ST/退市风险新买入资格（默认关闭；与执行层 st_policy 无关）。
    st_lookup: dict[date, frozenset[str]] | None = None
    st_payload: dict[str, Any] = {"enabled": False}
    if st_filter:
        st_config = StFilterConfig(
            db_path=st_filter_db, lookback_days=int(st_filter_lookback_days))
        st_lookup = build_st_buy_eligible_from_preds(cache, st_config)
        st_payload = st_filter_summary(
            st_lookup, {str(code) for code in np.asarray(cache["codes"])}, st_config)
        print(f"  [ST 过滤] 启用（策略层新买入资格，非执行层 st_policy）："
              f"db={st_filter_db} 窗口={st_filter_lookback_days} 自然日 "
              f"覆盖 {st_payload['n_days']} 天，拦截 "
              f"{st_payload['n_blocked_code_days']} code-day "
              f"({st_payload['block_rate']:.2%})")
        print("  [ST 过滤] 注意：rolling 网格无 buy_eligible_lookup 注入点，"
              "其数字与 target 网格不可直接比较")

    context: FoldExecutionContext | None = None
    if price_basis == "raw":
        context = build_fold_execution_context(
            cache, fold_name=fold.name, index_dates=index_dates,
            raw_market_dir=raw_market_dir, status_db=status_db, st_policy=st_policy,
            corporate_actions=True, dividend_tax_policy=dividend_tax_policy,
        )
    print(f"\n[{fold.name}] fold_set={fold_set} 声明窗 {fold.test_start}~{fold.test_end} "
          f"({bench_declared['n_days']} 天) 基准 annual={bench_declared['annual']:+.4f} | "
          f"实际窗 {actual_lo}~{actual_hi} ({len(days)} 天) "
          f"annual={bench_actual['annual']:+.4f}（{STRATEGY_DAYS_PER_YEAR} 天口径，"
          f"期数=区间交易日数−1；252 天口径为 {bench_annual_252:+.4f}）"
          f" | 价格基准={price_basis} | ST过滤={st_filter}")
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

    # target 网格：显式阈值时固定 target_size=100、以 sell_buffer=阈值-100 表示，
    # 保证「一个阈值一次回测」；否则保持既有 (TARGET_SIZE_GRID × SELL_BUFFER_GRID)。
    if target_only:
        target_combos = [PRIMARY_TARGET]
    elif thresholds:
        # 阈值必须 > target_size，否则 sell_buffer 为负、卖出条件退化。
        target_combos: list[tuple[int, int]] = []
        seen: set[int] = set()
        for threshold in thresholds:
            t = int(threshold)
            if t in seen:
                continue
            seen.add(t)
            if t <= PRIMARY_TARGET[0]:
                raise ValueError(
                    f"threshold={t} 必须大于固定 target_size={PRIMARY_TARGET[0]}")
            target_combos.append((PRIMARY_TARGET[0], t - PRIMARY_TARGET[0]))
    else:
        target_combos = [(size, buffer) for size in TARGET_SIZE_GRID
                         for buffer in SELL_BUFFER_GRID]

    # 主档 ledger 只挂 primary target 那一次回测（体积考虑）。选取口径与下文
    # ``primary_target`` 完全一致（同一 ``target_combos`` 顺序 + 同一最近阈值 key），
    # 否则会写错点的 ledger。
    primary_combo = _primary_target_combo(target_combos, thresholds, primary_threshold)
    ledger_file = fold_dir / "ledger.jsonl" if write_ledger else None

    target_rows: list[dict] = []
    for target_size, sell_buffer in target_combos:
        outcome = _run_fold_backtest(
            cache, parquet=parquet, mode="target", context=context,
            raw_market_dir=raw_market_dir, fee_mode=fee_mode,
            target_size=target_size, sell_buffer=sell_buffer,
            buy_eligible_lookup=st_lookup,
            **({"board_cap": board_cap, "board_prefix": board_prefix}
               if board_cap is not None else {}),
            ledger_path=(ledger_file if (target_size, sell_buffer) == primary_combo
                         else None))
        row = _row(dict(outcome.account_evaluation), target_size=target_size,
                   sell_buffer=sell_buffer, semantics=outcome.account_semantics,
                   end_state=outcome.end_state)
        # 卖出条件只取决于 target_size + sell_buffer，显式落阈值便于下游索引。
        row["threshold"] = int(target_size + sell_buffer)
        row["peak_holdings"] = _peak_holdings(outcome)
        if context is not None:
            row["fill_audit"] = audit_raw_limit_fills(outcome.result.trades,
                                                      states=context.states)
        target_rows.append(row)
        audit = row.get("fill_audit", {})
        print(f"  target_size={target_size:>3} sell_buffer={sell_buffer:>3} "
              f"threshold={row['threshold']:>3} "
              f"annual={row['annualized_return']:+.4f} sharpe={row['sharpe']:+.3f} "
              f"mdd={row['max_drawdown']:.4f} 超额(声明)={row['excess']:+.4f} "
              f"超额(实际)={row['excess_actual']:+.4f} peak={row['peak_holdings']} "
              f"余仓={row.get('residual_carried', False)}"
              + (f" 封板放行={audit.get('illegal_fills', 0)}" if audit else ""))

    rolling_rows: list[dict] = []
    for top_n in (() if target_only else TOPN_GRID):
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

    if thresholds:
        # 主参数阈值：显式给出且落在集合内时取它，否则取最接近者（不改变网格本身）。
        primary_target = min(target_rows,
                             key=lambda row: abs(row["threshold"] - int(primary_threshold)))
    else:
        primary_target = next(row for row in target_rows
                              if (row["target_size"], row["sell_buffer"]) == PRIMARY_TARGET)
    primary_rolling = (None if target_only else
                       next(row for row in rolling_rows if row["top_n"] == PRIMARY_TOPN))
    payload = {
        "fold": fold.as_dict(),
        "fold_set": fold_set,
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
        "primary": {"target": dict(primary_target),
                    "rolling": None if target_only else dict(primary_rolling or {})},
        "grid": {"target": target_rows, "rolling": rolling_rows},
        # 策略层 ST/退市风险新买入资格（--st-filter）。未开启时为 {"enabled": false}。
        # 与 execution.st_policy / states_gate（执行层 ST 名册）是两个不同的东西。
        "st_filter": st_payload,
    }
    if target_only:
        payload["evaluation_scope"] = "target_primary_only"
        payload["missing_coverage"] = ["rolling", "target_grid", "stability_7_8_9"]
    if train_protocol != "expanding":
        # 仅非默认协议追加身份字段：expanding 产物保持既有字节结构不变。
        payload["train_protocol"] = train_protocol
    if thresholds:
        # 显式阈值仅覆盖 target 网格；rolling 仍是全量 top_n 网格。
        payload["thresholds"] = [int(t) for t in dict.fromkeys(thresholds)]
        payload["primary_threshold"] = int(primary_threshold)
    if dividend_tax_policy != DEFAULT_DIVIDEND_TAX_POLICY:
        # 非默认税务口径才落显式字段：默认产物保持既有字节结构不变。
        payload["dividend_tax_policy"] = dividend_tax_policy
    out_path = fold_dir / "backtest.json"
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[{fold.name}] 回测结果已保存: {out_path}")
    if board_cap is not None:
        _write_arm_identity(
            fold_dir=fold_dir, npz=npz, fold=fold, fold_set=fold_set,
            train_protocol=train_protocol, dividend_tax_policy=dividend_tax_policy,
            board_prefix=board_prefix, board_cap=board_cap,
            primary_target=dict(primary_target), path=arm_identity_path)
    return out_path


def _sha256_file(path: str | Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_arm_identity(*, fold_dir: Path, npz: Path, fold: Fold, fold_set: str,
                        train_protocol: str, dividend_tax_policy: str,
                        board_prefix: str, board_cap: int,
                        primary_target: Mapping[str, Any],
                        path: str | Path | None = None) -> Path:
    """臂身份 sidecar：``backtest.json`` 结构不变，板块口径与输入身份单独落盘。

    为什么另立文件：``backtest.json`` 的 payload keys 已冻结（判据/汇总按它索引），
    追加字段会破坏历史字节可比性；而板块臂与基线臂的 ``backtest.json`` 结构相同，
    没有 sidecar 就无法从产物反推「这是哪个板块上限」。
    """
    target_path = Path(path) if path is not None else fold_dir / "arm_identity.json"
    payload = {
        "fold": fold.name,
        "fold_set": fold_set,
        "train_protocol": train_protocol,
        "board_prefix": board_prefix,
        "board_cap": int(board_cap),
        "board_counting": "absolute_codes_planned_in_batch",
        "board_at_cap": "skip_candidate_and_continue_band",
        "board_forced_sell": False,
        "dividend_tax_policy": dividend_tax_policy,
        "preds": str(npz),
        "preds_sha256": _sha256_file(npz),
        "primary_target": dict(primary_target),
        "test_window": {"start": fold.test_start, "end": fold.test_end},
    }
    target_path.parent.mkdir(parents=True, exist_ok=True)
    target_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[{fold.name}] 臂身份已保存: {target_path}")
    return target_path


def _spearman(values: list[float], other: list[float]) -> float:
    from data.labels import rank_ic

    return rank_ic(np.asarray(values, dtype=np.float64), np.asarray(other, dtype=np.float64))


def _average_rank(values: np.ndarray) -> np.ndarray:
    """平均秩（并列取平均名次），与 ``scipy.stats.rankdata(method='average')`` 等价。

    名次从 1 开始。输入必须是有限值（调用方先过滤 NaN/Inf）：本函数不定义
    缺失值语义，NaN 会被 ``np.unique`` 当作互不相等的独立值。
    """
    x = np.asarray(values, dtype=np.float64)
    if x.ndim != 1:
        raise ValueError("平均秩只接受一维输入")
    order = np.argsort(x, kind="mergesort")
    positional = np.empty(x.size, dtype=np.float64)
    positional[order] = np.arange(1, x.size + 1, dtype=np.float64)
    if x.size == 0:
        return positional
    _, inverse, counts = np.unique(x, return_inverse=True, return_counts=True)
    sums = np.zeros(counts.size, dtype=np.float64)
    np.add.at(sums, inverse, positional)
    return (sums / counts)[inverse]


def _spearman_average_rank(a: np.ndarray, b: np.ndarray) -> float:
    """标准 Spearman：先取平均秩，再算 Pearson。

    与 ``data.labels.rank_ic`` 的差异只在并列值：``rank_ic`` 用序位秩
    （``argsort(argsort(x))``）会把同值拆成不同名次，结果依赖枚举顺序；
    这里并列取平均名次，因此对参数枚举顺序置换不变。

    常数输入（秩全同、分母为 0）返回 ``NaN``，不用 0 兜底——0 会被误读为
    「无相关性」，而常量窗口的 Spearman 是未定义的。
    """
    x = np.asarray(a, dtype=np.float64)
    y = np.asarray(b, dtype=np.float64)
    if x.ndim != 1 or y.ndim != 1:
        raise ValueError("Spearman 只接受一维输入")
    if x.size != y.size:
        raise ValueError("Spearman 两窗口长度必须一致")
    if x.size == 0:
        return float("nan")
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Spearman 输入含 NaN/Inf：调用方必须先过滤非有限值")
    xr = _average_rank(x)
    yr = _average_rank(y)
    xr -= xr.mean()
    yr -= yr.mean()
    denom = float(np.sqrt((xr ** 2).sum() * (yr ** 2).sum()))
    if not np.isfinite(denom) or denom <= 0.0:
        return float("nan")
    return float((xr * yr).sum() / denom)


def _cross_fold_mean_inclusive_spearman(
    fold_values: list[list[float]], *, min_params: int = 3,
) -> tuple[dict[int, float], dict[str, Any]]:
    """D0 冻结算法（判据 #8）：逐折「本折排序 vs 跨折均值排序」的 Spearman。

    - 窗口 B = **全部折（含本折自身）**同参数的有限值算术平均，即
      ``np.nanmean(fold_ranks, axis=0)``。
    - 本折有效参数 < ``min_params`` 时该折返回 NaN。

    与冻结 D0 ``summary.json`` 的 ``c8_spearman_mean`` 必须逐位一致，因此这里
    直接使用 ``np.nanmean``（不在数值路径上改写累加方式），只屏蔽全 NaN 列的
    ``RuntimeWarning``。
    """
    n_folds = len(fold_values)
    if n_folds == 0:
        return {}, {"n_folds": 0, "skipped_params": [], "n_params_used_by_fold": []}
    arr = np.asarray(fold_values, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError("fold_values 必须是二维（折 × 参数）")
    with warnings.catch_warnings():
        # 全 NaN 参数列没有跨折参照，nanmean 会告警；该列随后自然不进入任何折。
        warnings.simplefilter("ignore", RuntimeWarning)
        mean_excess = np.nanmean(arr, axis=0)
    results: dict[int, float] = {}
    used: list[int] = []
    for k in range(n_folds):
        finite = np.isfinite(arr[k])
        idx = np.flatnonzero(finite)
        used.append(int(idx.size))
        if idx.size >= min_params:
            results[k] = _spearman(
                [float(arr[k, i]) for i in idx],
                [float(mean_excess[i]) for i in idx])
        else:
            results[k] = float("nan")
    skip = [int(i) for i in np.flatnonzero(~np.isfinite(mean_excess))]
    return results, {
        "n_folds": n_folds,
        "skipped_params": skip,
        "n_params_used_by_fold": used,
    }


def _leave_one_out_spearman(
    fold_values: list[list[float]], *, min_params: int = 3, min_distinct: int = 2,
    average_rank: bool = True,
) -> tuple[list[float], dict[str, Any]]:
    """v2 留一法：逐折计算「本折排序 vs 其余折留一均值排序」的 Spearman。

    - 窗口 A = 折 k 自身的逐参数值（本折 test 的逐参数年化超额）。
    - 窗口 B = **其余折**同参数有限值的算术平均（**不含折 k 自身**），避免自包含。
    - 全折有限值 < 2 的参数列无法形成跨折参照，整列跳过并记录在 meta。
    - 单折、本折有效参数 < ``min_params``、或窗口 A/B 取值少于 ``min_distinct``
      个不同值（Spearman 在常数序列上未定义）时该折返回 NaN，并把原因写入
      ``meta["undefined_reasons"]``。
    - 秩相关用**平均秩** Spearman（``_spearman_average_rank``）：阈值网格大量并列
      （同一退出阈值在同一折常给出相同超额），序位秩会把并列拆成不同名次并让结果
      依赖参数枚举顺序。D0 冻结口径不受影响，仍走 ``_spearman``（序位秩）。

    手工累加有限值而不直接用 ``np.nanmean``，以避免全 NaN 列触发 RuntimeWarning。
    """
    n_folds = len(fold_values)
    if n_folds == 0:
        return [], {"n_folds": 0, "skipped_params": [], "n_params_used_by_fold": [],
                    "undefined_reasons": {}}
    arr = np.asarray(fold_values, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError("fold_values 必须是二维（折 × 参数）")
    skip = np.isfinite(arr).sum(axis=0) < 2
    results = [float("nan")] * n_folds
    used: list[int] = []
    undefined: dict[int, str] = {}
    if n_folds < 2:
        used.append(0)
        undefined[0] = "single_fold"
    else:
        for k in range(n_folds):
            others = np.delete(arr, k, axis=0)
            finite_others = np.isfinite(others)
            counts = finite_others.sum(axis=0)
            sums = np.where(finite_others, others, 0.0).sum(axis=0)
            loo_mean = np.where(counts > 0, sums / np.maximum(counts, 1), np.nan)
            valid = np.isfinite(arr[k]) & np.isfinite(loo_mean) & ~skip
            idx = np.flatnonzero(valid)
            used.append(int(idx.size))
            if idx.size < min_params:
                undefined[k] = "too_few_valid_params"
                continue
            window_a = [float(arr[k, i]) for i in idx]
            window_b = [float(loo_mean[i]) for i in idx]
            if len(set(window_a)) < min_distinct or len(set(window_b)) < min_distinct:
                undefined[k] = "constant_window"
                continue
            if average_rank:
                results[k] = _spearman_average_rank(
                    np.asarray(window_a, dtype=np.float64),
                    np.asarray(window_b, dtype=np.float64))
            else:
                results[k] = _spearman(window_a, window_b)
    return results, {
        "n_folds": n_folds,
        "skipped_params": [int(i) for i in np.flatnonzero(skip)],
        "n_params_used_by_fold": used,
        "undefined_reasons": undefined,
        "rank_method": "average" if average_rank else "ordinal",
    }


def _print_c8(criteria: Mapping[str, Any], *, fold_set: str,
              n_folds_present: int) -> None:
    """打印 §5.2 第 8 条（排名 Spearman）。

    v2 的正式十折均值在折不齐（缺产物或有折未定义）时为 ``None``：直接
    ``f"{None:+.6f}"`` 会抛 ``TypeError``，因此这里显式打印 ``undefined``，
    并把有效折均值单列为诊断值。D0 的均值恒为数值，打印口径保持不变。
    """
    if fold_set == "v2":
        mean = criteria.get("c8_spearman_mean")
        mean_text = "undefined" if mean is None else f"{mean:+.6f}"
        print(f"  #8 排名 Spearman 均值（留一法，平均秩）: {mean_text} "
              f"(≥{MIN_RANK_SPEARMAN}, 有效折 {criteria['c8_n_folds_used']}/"
              f"{criteria['c8_required_folds']}, status={criteria['c8_status']}) "
              f"→ {criteria['c8_ok']}")
        detail = criteria.get("c8_detail") or {}
        undefined_folds = detail.get("undefined_folds") or []
        missing_folds = criteria.get("c8_missing_folds") or detail.get("missing_folds") or []
        if undefined_folds:
            print(f"     未定义折（Spearman 无定义，判据不通过）：{undefined_folds}")
        if missing_folds:
            print(f"     缺产物折（折不齐，判据不通过）：{missing_folds}")
        if undefined_folds or missing_folds:
            diagnostic = criteria.get("c8_spearman_mean_valid_folds")
            diagnostic_text = "n/a" if diagnostic is None else f"{diagnostic:+.6f}"
            print(f"     [诊断，不作正式均值] {criteria['c8_n_folds_used']} 折均值="
                  f"{diagnostic_text}；正式十折均值=undefined")
        return
    print(f"  #8 排名 Spearman 均值（跨折均值含本折）: "
          f"{criteria['c8_spearman_mean']:+.6f} "
          f"(≥{MIN_RANK_SPEARMAN}, 有效折 {criteria['c8_n_folds_used']}/"
          f"{n_folds_present}) → {criteria['c8_ok']}")
    loo = criteria.get("c8_loo_diagnostic") or {}
    if loo:
        print(f"     [诊断，不参与判据] 留一法均值: {loo['spearman_mean']:+.6f}")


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


def assert_full_evaluation_scope(payload: Mapping[str, Any]) -> None:
    """Partial research artifacts cannot enter full-grid acceptance consumers."""
    scope = payload.get("evaluation_scope", "full_grid")
    if scope != "full_grid":
        raise ValueError(f"evaluation_scope={scope!r}: full grid/stability #7/#8/#9 unmeasured")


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


def _neighborhood_pass(payload: dict, mode: str, *, fold_set: str = "d0",
                       neighborhood_band: int = 5,
                       primary_threshold: int | None = None) -> dict:
    """§5.3 第 7 条：主参数邻域内每折超额符号与主参数一致。

    D0（默认）保持原语义：target 取 ``TARGET_SIZE_GRID``/``SELL_BUFFER_GRID`` 上
    主参数的一阶邻居，rolling 取 ``|top_n − PRIMARY_TOPN| ≤ 1``。

    v2 且 ``backtest.json`` 带显式 ``thresholds`` 时改用阈值语义：邻域 = 显式阈值
    集合中与主阈值之差在 ±``neighborhood_band`` 内的点（``target_size=100`` 固定），
    避免把远端大间隔阈值混进同号判定。主阈值默认取 payload 的
    ``primary_threshold``，缺失时回退 600。
    """
    grid = payload["grid"][mode]
    explicit_thresholds = payload.get("thresholds") if mode == "target" else None
    # 仅 v2 + 显式阈值模式启用阈值邻域语义；D0 即使带 thresholds 也保持原一阶邻居口径。
    if fold_set == "v2" and explicit_thresholds:
        # 邻域 = 阈值集合内与主阈值差 ≤ band 的点，不混入远端大间隔阈值。
        thresholds = [int(t) for t in explicit_thresholds]
        if primary_threshold is None:
            primary_threshold = int(payload.get("primary_threshold", 600))
        primary_row = min(grid,
                          key=lambda row: abs(int(row.get("threshold", 0)) - int(primary_threshold)))
        primary = int(primary_row["threshold"])
        neighbors = [row for row in grid
                     if abs(int(row.get("threshold", 0)) - primary) <= int(neighborhood_band)]
        primary_excess = primary_row["excess"]
        signs = [row["excess"] > 0.0 for row in neighbors]
        consistent = all(sign == (primary_excess > 0.0) for sign in signs)
        values = [row["excess"] for row in neighbors]
        plateau_range = float(max(values) - min(values)) if values else float("nan")
        return {"primary_excess": primary_excess, "n_neighbors": len(neighbors),
                "all_same_sign": bool(consistent),
                "excess_range": plateau_range,
                "rank_values": [int(row.get("threshold", 0)) for row in neighbors],
                "neighborhood_band": int(neighborhood_band),
                "thresholds": thresholds}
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


def summarize(out_root: str | None = None, fold_set: str = "d0", *,
              neighborhood_band: int = 5, primary_threshold: int | None = None,
              allow_frozen_write: bool = False,
              train_protocol: str = "expanding",
              dividend_tax_policy: str | None = None) -> dict:
    """扫验收折 backtest.json，计算预注册 §5 的 10 条判据并打印矩阵。

    ``fold_set``：
    - ``d0``（默认）：只消费 ``ACCEPTANCE_FOLDS``（F1–F8，test 窗全部早于
      2026-01-01）；F9/F10 的 test 窗跨入 2026-01~08 烧样本，预注册 §2.1 明令不得
      进入判据计算，即使存在 ``backtest.json`` 也只打印为诊断、不参与任何判据。
    - ``v2``：消费 ``ACCEPTANCE_FOLDS_V2``（F1–F10，全部早于烧样本）；阈值取
      ``MIN_PASS_FOLDS_BY_FOLD_SET`` / ``MAX_NEGATIVE_EXCESS_FOLDS_BY_FOLD_SET``。

    跟折集一起落 summary，避免 D0 与 v2 结果混淆。

    ``dividend_tax_policy``（默认 ``None`` = 不断言）：**只**是可选断言，绝不作为
    汇总口径的来源。``None`` 时由各折产物自身决定统一口径（不一致即 raise）；
    显式给值时要求每折产物都等于该值，否则 raise。无任何税字段的历史产物按
    ``DEFAULT_DIVIDEND_TAX_POLICY`` 处理并记入
    ``dividend_tax_policy_assumed_default_folds``。

    写盘保护：``summary.json`` 落在冻结产物前缀（``run_fingerprint.
    FROZEN_PATH_PREFIXES``，如 ``logs/walkforward_d0_fullcalendar_bt``）下时
    raise ``FrozenPathWriteError``；冻结产物只读，重算请用临时 out-root。
    ``allow_frozen_write=True`` 才放行（对应 CLI ``--allow-frozen-write``）。
    """
    if fold_set not in FOLD_SETS:
        raise ValueError(f"未知折集 {fold_set!r}，可选 {list(FOLD_SETS)}")
    if dividend_tax_policy is not None and dividend_tax_policy not in DIVIDEND_TAX_POLICIES:
        raise ValueError(
            f"dividend_tax_policy must be None or one of {DIVIDEND_TAX_POLICIES}, "
            f"got {dividend_tax_policy!r}")
    out_root = _resolve_out_root(out_root, fold_set, train_protocol)
    acceptance_folds = _acceptance_folds(fold_set)
    acceptance_names = _acceptance_fold_names(fold_set)
    diagnostic_names = _diagnostic_fold_names(fold_set)
    min_pass_folds = MIN_PASS_FOLDS_BY_FOLD_SET[fold_set]
    max_negative_folds = MAX_NEGATIVE_EXCESS_FOLDS_BY_FOLD_SET[fold_set]
    band = int(neighborhood_band)
    # 显式阈值网格时主阈值默认取 backtest.json 记录值，否则取 CLI/默认 600。
    if primary_threshold is None:
        primary_thr = None
    else:
        primary_thr = int(primary_threshold)

    root = Path(out_root)
    payloads: dict[str, dict] = {}
    tax_per_fold: dict[str, str] = {}
    tax_sources: dict[str, str] = {}
    for fold in acceptance_folds:
        path = root / fold.name / "backtest.json"
        if path.is_file():
            # 汇总既有产物前先溯源身份：backtest.json 的协议字段是 CLI 自描述，
            # 必须与其中的 fold 窗口（可核内容）自洽，否则视为跨协议误读。
            assert_fold_artifact_protocol(path, train_protocol, fold_set=fold_set)
            payload = json.loads(path.read_text(encoding="utf-8"))
            assert_full_evaluation_scope(payload)
            payloads[fold.name] = payload
            policy, source = _resolve_fold_tax_policy(payload, fold.name)
            tax_per_fold[fold.name] = policy
            tax_sources[fold.name] = source
    missing = [name for name in acceptance_names if name not in payloads]
    if not payloads:
        raise FileNotFoundError(
            f"{root} 下没有任何验收折 backtest.json（fold_set={fold_set}，"
            f"验收折 {list(acceptance_names)}）")

    # 税务口径一致性：混根（同 out_root 放过不同税口径的折）会让汇总数字失去
    # 单一语义，必须在计算任何判据之前 fail-closed，并逐折列出实测口径。
    distinct_policies = sorted(set(tax_per_fold.values()))
    if len(distinct_policies) > 1:
        detail = "、".join(f"{name}={policy!r}" for name, policy in tax_per_fold.items())
        raise ValueError(
            f"{root}: 各折税务口径不一致（{detail}）；同一 out_root 不得混放不同 "
            f"dividend_tax_policy，请分别汇总或清理混入的折")
    resolved_policy = distinct_policies[0]
    if dividend_tax_policy is not None and dividend_tax_policy != resolved_policy:
        detail = "、".join(f"{name}={policy!r}" for name, policy in tax_per_fold.items())
        raise ValueError(
            f"{root}: 显式断言 dividend_tax_policy={dividend_tax_policy!r} 与折产物"
            f"记录的口径 {resolved_policy!r} 不符（逐折：{detail}）；"
            f"CLI 声明不得覆盖产物来源")
    assumed_default = [name for name, source in tax_sources.items()
                       if source == "default_assumed"]
    # 各折口径不一致时上面已 raise，故 ``source`` 不会是 "mixed"：单一口径要么
    # 全部来自产物，要么全部/部分缺字段（缺字段折按默认 pretax 记入 assumed 清单）。
    if assumed_default and len(assumed_default) == len(tax_sources):
        tax_policy_source = "default_assumed"
    else:
        tax_policy_source = "fold_artifacts"

    diagnostic_present = [name for name in diagnostic_names
                          if (root / name / "backtest.json").is_file()]
    fold_results = {name: _fold_criteria(payload) for name, payload in payloads.items()}
    execution_gate = _execution_gate(payloads)
    st_filter_folds = {name: payload.get("st_filter") or {"enabled": False}
                       for name, payload in payloads.items()}
    summary: dict[str, Any] = {"out_root": str(root), "fold_set": fold_set,
                               "min_pass_folds": min_pass_folds,
                               "max_negative_excess_folds": max_negative_folds,
                               "missing_folds": missing,
                               "folds_present": list(payloads),
                               "diagnostic_folds_excluded": diagnostic_present,
                               "execution_gate": execution_gate,
                               "st_filter": st_filter_folds,
                               "per_fold": fold_results,
                               "criteria": {}}

    print("\n" + "=" * 96)
    print(f"[fold_set={fold_set}] 逐折主参数（target 与 rolling topn=10，并列报告）")
    st_enabled = [name for name, item in st_filter_folds.items() if item.get("enabled")]
    if st_enabled:
        print(f"[ST 过滤] 已启用（策略层新买入资格；target 网格生效，rolling 不变）："
              f"{st_enabled}")
    else:
        print("[ST 过滤] 未启用（--st-filter 关闭）")
    header = (f"{'折':<4} {'target年化':>10} {'基准(声明)':>11} {'超额(声明)':>11} "
              f"{'超额(对齐)':>11} {'超额(实际)':>11} {'peak':>5}")
    print(header)
    print("-" * len(header))
    for name in acceptance_names:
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
        neighborhood = {name: _neighborhood_pass(
            payloads[name], mode, fold_set=fold_set, neighborhood_band=band,
            primary_threshold=primary_thr) for name in payloads}
        neighborhood_ok = all(item["all_same_sign"] for item in neighborhood.values())
        plateau_ok = all(item["excess_range"] <= NEIGHBORHOOD_MAX_EXCESS_RANGE
                         for item in neighborhood.values())

        # §5.2 第 8 条：参数取值两窗口排名的 Spearman。算法按折集分档：
        # - d0：**冻结算法不变** —— 窗口 B = 全部折（含本折）同参数算术平均
        #   （``np.nanmean(fold_ranks, axis=0)``），逐折算 Spearman 后取算术
        #   平均，与冻结 summary.json 的 0.391641 逐位一致。判据语义、分母
        #   （8 折）与 ``c8_ok`` 均保持原样。
        # - v2：**留一法 + 平均秩** —— 窗口 B = 其余折同参数算术平均（不含本折），
        #   逐折算 Spearman 后对 10 折取算术平均，要求 ≥ 0.5 且有效折数必须
        #   等于 10（某折 Spearman 未定义即判不通过，不把未定义折当噪声）。
        #   秩取平均名次（阈值网格并列极多，序位秩会随枚举顺序变化）；
        #   有未定义折时正式均值记 None（undefined），有效折均值只作诊断另列。
        # #8 < 0.5 只表示该判据未满足，不得据此把档位差异定性为噪声。
        if mode == "target":
            if payloads[list(payloads)[0]].get("thresholds"):
                # 显式阈值网格：参数键就是阈值本身（target_size 固定 100）。
                key = lambda row: int(row.get("threshold", row["target_size"] + row["sell_buffer"]))  # noqa: E731
            else:
                key = lambda row: (row["target_size"], row["sell_buffer"])  # noqa: E731
        else:
            key = lambda row: row["top_n"]  # noqa: E731
        param_keys = [key(row) for row in payloads[list(payloads)[0]]["grid"][mode]]
        fold_ranks: list[list[float]] = []
        for fold_payload in payloads.values():
            by_key = {key(row): row["excess"] for row in fold_payload["grid"][mode]}
            fold_ranks.append([by_key.get(item, float("nan")) for item in param_keys])
        fold_names = list(payloads)
        if fold_set == "v2":
            c8_method = "leave_one_out_average_rank"
            spearman_values, c8_meta = _leave_one_out_spearman(fold_ranks)
            spearman_by_fold = dict(zip(fold_names, spearman_values))
            finite_sp = [value for value in spearman_by_fold.values() if np.isfinite(value)]
            undefined_folds = [name for name, value in spearman_by_fold.items()
                               if not np.isfinite(value)]
            c8_n_folds_used = len(finite_sp)
            c8_required_folds = len(ACCEPTANCE_FOLD_NAMES_V2)
            c8_missing_folds = list(missing)
            # 有效折均值只作**诊断**：正式十折均值要求 10 折齐备且全部有定义。
            # 任一折缺产物或 Spearman 未定义时正式均值即未定义（None），
            # 不得用剩余折均值冒充，也不得把它标成非诊断值。
            valid_fold_mean = float(np.mean(finite_sp)) if finite_sp else None
            folds_complete = (c8_n_folds_used == c8_required_folds
                              and not undefined_folds)
            c8_detail = {**c8_meta, "undefined_folds": undefined_folds,
                         "missing_folds": c8_missing_folds,
                         "required_folds": c8_required_folds}
            if folds_complete:
                spearman_mean = valid_fold_mean
                mean_is_diagnostic = False
                if (spearman_mean is not None and np.isfinite(spearman_mean)
                        and spearman_mean >= MIN_RANK_SPEARMAN):
                    c8_status = "pass"
                else:
                    c8_status = "fail"
            else:
                spearman_mean = None
                mean_is_diagnostic = True
                # 缺折（产物不齐）与未定义折（常数窗口）是两种不同原因，
                # 状态分别记 "fail" 与 "undefined"，但都不通过。
                c8_status = "undefined" if undefined_folds else "fail"
            c8_ok = bool(c8_status == "pass" and folds_complete)
        else:
            c8_method = "cross_fold_mean_inclusive"
            inclusive_values, c8_meta = _cross_fold_mean_inclusive_spearman(fold_ranks)
            spearman_by_fold = {name: inclusive_values[k]
                                for k, name in enumerate(fold_names)}
            finite_sp = [value for value in spearman_by_fold.values() if np.isfinite(value)]
            spearman_mean = float(np.mean(finite_sp)) if finite_sp else float("nan")
            valid_fold_mean = spearman_mean
            mean_is_diagnostic = False
            c8_n_folds_used = len(finite_sp)
            c8_required_folds = None
            c8_missing_folds = list(missing)
            undefined_folds = [name for name, value in spearman_by_fold.items()
                               if not np.isfinite(value)]
            c8_detail = {**c8_meta, "undefined_folds": undefined_folds,
                         "missing_folds": c8_missing_folds,
                         "required_folds": c8_required_folds}
            # D0 保持原行为：不强制有效折数齐，只看有限均值是否达阈。
            c8_status = ("pass" if bool(np.isfinite(spearman_mean)
                                        and spearman_mean >= MIN_RANK_SPEARMAN)
                         else "fail")
            c8_ok = bool(np.isfinite(spearman_mean) and spearman_mean >= MIN_RANK_SPEARMAN)

        summary["criteria"][mode] = {
            "n_folds_present": len(payloads),
            "complete": not missing,
            "c1_c2_c3_per_fold": {name: fold_results[name][mode]["pass"] for name in fold_results},
            "c4_pass_folds": n_pass,
            "c4_ok": bool(n_pass >= min_pass_folds),
            "c5_negative_excess_folds": n_negative,
            "c5_ok": bool(n_negative <= max_negative_folds),
            "c6_mean_excess_drop_best": drop_best_mean,
            "c6_ok": bool(np.isfinite(drop_best_mean) and drop_best_mean > 0.0),
            "c7_neighborhood_all_same_sign": neighborhood_ok,
            "c7_detail": neighborhood,
            "c8_method": c8_method,
            "c8_required_folds": c8_required_folds,
            "c8_n_folds_used": c8_n_folds_used,
            # 未定义折清单在 c8_detail 内另有副本；顶层同名字段便于判据消费方直接读取。
            "c8_undefined_folds": undefined_folds,
            # 缺产物折（折不齐）。与「未定义折」是两种不同原因，均使正式均值为 None。
            "c8_missing_folds": c8_missing_folds,
            "c8_spearman_by_fold": spearman_by_fold,
            "c8_spearman_mean": spearman_mean,
            # 有效折均值：v2 折不齐（缺产物或未定义折）时它只是**诊断值**，
            # 不作为正式十折均值；D0 无此区分，与 c8_spearman_mean 同值。
            "c8_spearman_mean_valid_folds": valid_fold_mean,
            "c8_spearman_mean_is_diagnostic": mean_is_diagnostic,
            "c8_ok": c8_ok,
            "c8_status": c8_status,
            "c8_detail": c8_detail,
            "c9_plateau_range_ok": plateau_ok,
            "c9_plateau_range_max": max(
                (item["excess_range"] for item in neighborhood.values()), default=float("nan")),
            "c10_causality": "见 tests（本脚本不判定）",
        }
        if fold_set == "d0":
            # D0 的留一法只作为诊断另立字段，不进入 c8_ok / c8_spearman_mean。
            # 该字段保持序位秩（average_rank=False），使 D0 全部数值与冻结产物一致：
            # 平均秩只用于 v2 判据，不回写 D0 口径。
            loo_values, loo_meta = _leave_one_out_spearman(fold_ranks, average_rank=False)
            summary["criteria"][mode]["c8_loo_diagnostic"] = {
                "c8_method": "leave_one_out",
                "not_used_for_judgement": True,
                "spearman_by_fold": dict(zip(fold_names, loo_values)),
                "spearman_mean": (
                    float(np.mean([v for v in loo_values if np.isfinite(v)]))
                    if any(np.isfinite(v) for v in loo_values) else float("nan")),
                "detail": loo_meta,
            }

    out_path = root / "summary.json"
    assert_writable(out_path, allow_frozen=allow_frozen_write)
    # 税口径身份字段只**追加**在末尾：既有字段的位置与取值逐位不变（默认 pretax
    # 产物重算的 summary.json 与历史产物差异仅限这 4 个新键）。
    summary["dividend_tax_policy"] = resolved_policy
    summary["dividend_tax_policy_source"] = tax_policy_source
    summary["dividend_tax_policy_per_fold"] = dict(tax_per_fold)
    summary["dividend_tax_policy_assumed_default_folds"] = assumed_default
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n" + "=" * 96)
    print(f"预注册 §5 判据（fold_set={fold_set}；只计算与报告，不做最终宣布）")
    gate = summary["execution_gate"]
    first_gate = next(iter(gate["per_fold"].values()), {})
    print(f"[执行状态门禁] state_coverage={first_gate.get('state_coverage')} "
          f"st_verification={gate['st_verification']} "
          f"formal_acceptance={gate['formal_acceptance']} "
          f"→ 正式执行门禁通过={gate['formal_execution_gate_passed']}")
    print(f"  {gate['note']}")
    if missing:
        print(f"注意：验收折仅 {len(payloads)}/{len(acceptance_names)} 就位"
              f"（缺 {missing}），下列判据基于部分折，不得作为结论")
    for mode in ("target", "rolling"):
        c = summary["criteria"][mode]
        print(f"\n[{mode}]")
        print("  #1-3 逐折（ret≥0 / excess>0 / peak≤10）: "
              + "  ".join(f"{name}={'PASS' if c['c1_c2_c3_per_fold'][name] else 'FAIL'}"
                          for name in payloads))
        print(f"  #4 折数通过率: {c['c4_pass_folds']}/{len(payloads)} (≥{min_pass_folds}) "
              f"→ {c['c4_ok']}")
        print(f"  #5 负超额折数: {c['c5_negative_excess_folds']} (≤{max_negative_folds}) "
              f"→ {c['c5_ok']}")
        print(f"  #6 剔除最佳折后平均超额: {c['c6_mean_excess_drop_best']:+.4f} → {c['c6_ok']}")
        print(f"  #7 邻域全正: {c['c7_neighborhood_all_same_sign']}")
        _print_c8(c, fold_set=fold_set, n_folds_present=len(payloads))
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
    p.add_argument("--target-only", action="store_true",
                   help="仅 target 100/500；无 rolling/网格/稳定性覆盖，不供 full summary")
    p.add_argument("--summary", action="store_true", help="汇总全部折并计算 §5 判据")
    p.add_argument("--parquet", default=DEFAULT_PARQUET, help="训练 parquet（真实 OHLC）")
    p.add_argument("--out-root", default=None,
                   help="产物根目录；默认按折集取（d0=logs/walkforward，"
                        "v2=logs/walkforward_v2）")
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
    p.add_argument("--dividend-tax-policy", choices=DIVIDEND_TAX_POLICIES,
                   default=None,
                   help="现金分红税务口径。--backtest 下不传等价 pretax（税前全额入账，"
                        "历史结果逐位不变）；cash_dividend_20pct_stress=按毛股息 20%% "
                        "预扣的压力情景（非实际个人税结果，会改变到账现金与后续买入预算）。"
                        "--summary 下不传=不断言（由折产物决定统一口径，不一致即报错）；"
                        "显式传入则作为断言，与产物不符即报错")
    p.add_argument("--fold-set", choices=FOLD_SETS, default="d0",
                   help="折集：d0=历史 D0 折表（默认）；v2=新一代 10 折（F1–F10）")
    p.add_argument("--train_protocol", choices=list(TRAIN_PROTOCOLS), default="expanding",
                   help="训练窗协议（决定 train_start 与默认产物根）：expanding（默认，历史口径）"
                        "/ half_year（v2+half_year 默认写 logs/walkforward_v2_halfyear）。"
                        "评估/回测只消费 test 窗，故 test 数字与协议无关")
    p.add_argument("--thresholds", type=int, nargs="+", default=None,
                   help="显式退出阈值列表（rank > threshold 触发卖出）；固定 "
                        "target_size=100、sell_buffer=阈值-100。不给时用既有 18 点网格")
    p.add_argument("--primary-threshold", type=int, default=None,
                   help="主参数退出阈值（仅 --thresholds 模式生效）。不给时回测取 600"
                        "（预注册 §5.1，与 target 100 + sell_buffer 500 等价）；"
                        "--summary 时回读 backtest.json 记录值，缺失同样回退 600")
    p.add_argument("--neighborhood-band", type=int, default=5,
                   help="v2 + --thresholds 下邻域半宽（阈值差绝对值上限，默认 5）")
    p.add_argument("--write-ledger", action="store_true",
                   help="仅对 primary target 主档额外落 <fold>/ledger.jsonl"
                        "（判据 #3 占用并集证据）；默认关闭，不改变 backtest.json")
    p.add_argument("--st-filter", action="store_true",
                   help="启用策略层新买入资格过滤（history_status 事件表）；"
                        "只过滤新买入候选，不改执行层 st-policy；默认关闭")
    p.add_argument("--st-filter-db", default=DEFAULT_ST_FILTER_DB,
                   help=f"ST 过滤事件库（默认 {DEFAULT_ST_FILTER_DB}）")
    p.add_argument("--st-filter-lookback-days", type=int,
                   default=DEFAULT_ST_FILTER_LOOKBACK_DAYS,
                   help="最近受限记录距信号日的自然日窗口（默认 10）")
    p.add_argument("--board-cap", type=int, default=None,
                   help="板块暴露上限（绝对只数，仅 --backtest 的 target 网格生效）；"
                        "不传=不限制（零漂移）。达上限跳过该候选并沿买入带继续，"
                        "已持仓超限不强制卖出；rolling 网格无注入点，仍是未约束基线")
    p.add_argument("--board-prefix", default="688",
                   help="板块代码前缀（默认 688 = 科创板）；仅 --board-cap 生效")
    p.add_argument("--allow-frozen-write", action="store_true",
                   help="显式允许写冻结产物目录（logs/walkforward_d0*、logs/KEEP）；"
                        "默认拒绝，冻结产物只读")
    return p


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.target_only and (not args.backtest or args.summary):
        raise ValueError("--target-only requires --backtest and cannot be used with --summary")
    if args.summary:
        if args.allow_frozen_write:
            print("[WARNING] 已显式允许写冻结目录，产物可能不再可复现；"
                  "冻结证据的字节级不变性不再有保证。", file=sys.stderr)
        try:
            # 不传即不断言（``None``）：汇总口径由折产物决定，混口径才 raise。
            # 传了则作为断言，与产物不符即 raise（CLI 声明不得覆盖产物来源）。
            summarize(args.out_root, fold_set=args.fold_set,
                      neighborhood_band=args.neighborhood_band,
                      primary_threshold=args.primary_threshold,
                      allow_frozen_write=args.allow_frozen_write,
                      train_protocol=args.train_protocol,
                      dividend_tax_policy=args.dividend_tax_policy)
        except FrozenPathWriteError as exc:
            print(f"[error] {exc}", file=sys.stderr)
            return 2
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
                          verify_horizon=not args.no_verify_horizon,
                          fold_set=args.fold_set,
                          train_protocol=args.train_protocol)
        except PredictionHorizonError as exc:
            print(f"[error] horizon 自证失败: {exc}", file=sys.stderr)
            return 2
    if args.backtest:
        # CLI 默认 ``None``（便于 --summary 区分「未传」与「显式 pretax」）；
        # 回测入口归一化为默认 pretax，保持历史行为逐位不变。
        backtest_fold(args.fold, parquet=args.parquet, out_root=args.out_root,
                      preds_path=args.preds, index_dir=args.index_dir,
                      price_basis=args.price_basis, raw_market_dir=args.raw_market_dir,
                      status_db=args.status_db, st_policy=args.st_policy,
                      fee_mode=args.fee_mode, fold_set=args.fold_set,
                      thresholds=args.thresholds,
                      primary_threshold=args.primary_threshold,
                      st_filter=args.st_filter, st_filter_db=args.st_filter_db,
                      st_filter_lookback_days=args.st_filter_lookback_days,
                      train_protocol=args.train_protocol,
                      write_ledger=args.write_ledger,
                      board_cap=args.board_cap, board_prefix=args.board_prefix,
                      target_only=args.target_only,
                      dividend_tax_policy=(args.dividend_tax_policy
                                           or DEFAULT_DIVIDEND_TAX_POLICY))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
