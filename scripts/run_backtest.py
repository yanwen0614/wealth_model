"""逐日回测 CLI（adapter 唯一路径骨架）。

默认 rolling 路径走 backtest.cnn_adapter 订单引擎（需 --parquet 指定 train parquet，
直读真实 OHLC，不走 ohlc 路径表）；--mode target 由 run_adapter_target 承接
（本骨架为占位，fee/target 的 runner 接线是 T04/T05 的事）。

用法：
  .venv/bin/python -m scripts.run_backtest --parquet <train.parquet> --preds logs/preds.npz
  .venv/bin/python -m scripts.run_backtest --parquet <train.parquet> --preds logs/preds.npz \
    --mode target --target_size 100 --sell_buffer 500

--ohlc/--full_ohlc/--cost_rate 均为废弃参数：显式传入仅告警并忽略。
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time

import numpy as np
import pandas as pd

from backtest.cnn_adapter.common import (
    UNIFIED_BUY_RATE,
    UNIFIED_MIN_COMMISSION,
    UNIFIED_SELL_RATE,
    UNIFIED_STAMP_RATE,
    UNIFIED_TRANSFER_RATE,
)
from backtest.cnn_adapter.predictions import PREDICTED_HORIZON
from backtest.cnn_adapter.runner import run_cnn_backtest
from backtest.engine import (
    DEFAULT_CAPITAL,
    benchmark_index_nav,
    nav_metrics,
)
from data.schema import PREDICTION_CACHE_KEYS, validate_prediction_cache_arrays

logger = logging.getLogger(__name__)

# 统一实盘费率引用 backtest.cnn_adapter.common 唯一事实源（旧 engine 费率常量已冻结退役，
# 此处不再引用；CLI 默认即统一口径：佣万2/min5 + 印花卖万5 + 过户万1双边）。

from config.paths import INDEX_DIR

# 两平台统一取 config.paths.INDEX_DIR；保留 _WIN/_POSIX 别名兼容既有调用点。
DEFAULT_INDEX_DIR_WIN = INDEX_DIR
DEFAULT_INDEX_DIR_POSIX = INDEX_DIR
DEFAULT_BENCHMARK_INDEX = "000300.SH"
NOTE = ("adapter 口径：parquet 直读真实 OHLC（停牌 None 语义），不走 ohlc 路径表；"
        "策略为 open-open 口径（T+1 open 买入，T+1+horizon open 卖出）。"
        "逐笔 A 股费用（买/卖佣金万2min5 + 卖出印花税万5 + 过户费万1双边）；基准为大盘指数 close-to-close（不收费率）。")
NOTE_TARGET = ("adapter 口径 target：parquet 直读真实 OHLC（停牌 None 语义），不走 ohlc 路径表；"
               "目标持仓模式：买入带 rank<=target_size，卖出带 rank>target_size+sell_buffer"
               "（或 exit_on_nonpositive 时 exp_ret<=exit_threshold）；"
               "strong_buy_threshold>0 时买入带内 exp_ret<阈值跳过留现金不补位（0.0 关闭）；"
               "min_edge>0 时买入带尾部（默认后30%）内 exp_ret<阈值跳过留现金不补位（0.0 关闭）；"
               "逐笔 A 股费用（买/卖佣金万2min5 + 卖出印花税万5 + 过户费万1双边）；基准为大盘指数 close-to-close（不收费率）。")

# 新引擎身份：默认 rolling 路径写 adapter 口径。
ADAPTER_ENGINE_NAME = "cnn_adapter"
ADAPTER_EVAL_VERSION = "scripts/run_backtest@n01"


class PredictionHorizonError(ValueError):
    """预测缓存 true_ret 的真实 horizon 与谱系常量不符/无法自证。"""


# 自证候选 horizon：谱系常量优先，其余仅用于诊断「缓存真实是哪个 H」。
_HORIZON_CANDIDATES = (PREDICTED_HORIZON, 5, 20, 1, 3, 60)
# 复算是 float 计算 vs 缓存（生成侧 future_ret 曾以 float32 落盘）→ 必须留 float32 量化余量：
# 相对 1e-6 足以吸收 float32 尾差，同时远小于 H=5 与 H=10 的收益差（通常 1e-3~1e-1）。
_HORIZON_TOL_ABS = 1e-8
_HORIZON_TOL_REL = 1e-6
# 候选样本池：确定性均匀取样（首/中/末必然覆盖），最多复算 10 个可复算样本。
_HORIZON_PROBE_POOL = 40
_HORIZON_PROBE_MAX = 10


def _horizon_probe_indices(n: int) -> list[int]:
    """确定性均匀取样下标（升序去重，含首末）；空缓存返回空列表。"""
    if n <= 0:
        return []
    count = min(n, _HORIZON_PROBE_POOL)
    return sorted({int(i) for i in np.linspace(0, n - 1, count, dtype=np.int64)})


def _probe_budget(indices: list[int]) -> list[int]:
    """从候选下标里再均匀抽 ``_HORIZON_PROBE_MAX`` 个（覆盖首/中/末，不只看前段）。"""
    if len(indices) <= _HORIZON_PROBE_MAX:
        return list(indices)
    picked = sorted({int(i) for i in np.linspace(0, len(indices) - 1, _HORIZON_PROBE_MAX, dtype=np.int64)})
    return [indices[i] for i in picked]


def _close_enough(value: float, cached: float) -> bool:
    """复算值 vs 缓存值：绝对/相对混合容差（吸收 float32 落盘量化）。"""
    return abs(value - cached) <= _HORIZON_TOL_ABS + _HORIZON_TOL_REL * abs(cached)


def _read_open_paths(parquet_path: str, codes: list[str]) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """只读 4 列（code/kline_time/open/is_trading）并按 code 过滤，返回 {code: (dates, open)}。

    成本：`pyarrow` 列裁剪 + ``filters=[("code", "in", codes)]`` 只物化涉及的少数 code
    的 row group，不读整张 70 列宽表（12M 行全表 ≈ GB 级；本路径典型为 10 只 × 数千行）。
    停牌合成行（``is_trading=False``，OHLC=NaN）在返回前剔除；每个 code 内按日期升序。
    """
    import pyarrow.parquet as pq

    unique = sorted({str(code) for code in codes})
    if not unique:
        return {}
    table = pq.read_table(parquet_path, columns=["code", "kline_time", "open", "is_trading"],
                          filters=[("code", "in", unique)])
    frame = table.to_pandas()
    frame = frame[frame["is_trading"]]
    frame = frame.assign(kline_time=pd.to_datetime(frame["kline_time"]))
    frame = frame.sort_values(["code", "kline_time"])
    paths: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for code, group in frame.groupby("code", sort=False):
        paths[str(code)] = (
            group["kline_time"].to_numpy().astype("datetime64[D]"),
            group["open"].to_numpy(dtype=np.float64),
        )
    return paths


def _probe_sample_return(dates: np.ndarray, open_arr: np.ndarray, day: np.datetime64,
                         horizon: int) -> float | None:
    """复算 ``open[t+1+h]/open[t+1]-1``；t/t+1/t+1+h 任一缺失或价格非正返回 None。"""
    if horizon < 1:
        return None
    pos = int(np.searchsorted(dates, day, side="left"))
    if pos >= len(dates) or dates[pos] != day:
        return None
    if pos + 1 + horizon >= len(open_arr):
        return None
    base = open_arr[pos + 1]
    target = open_arr[pos + 1 + horizon]
    if not np.isfinite(base) or not np.isfinite(target) or base <= 0:
        return None
    return float(target / base - 1.0)


def _as_day(value) -> np.datetime64:
    """日期统一到 datetime64[D]（npz 常见 datetime64[us]）。"""
    return np.datetime64(value, "D")


def _detect_cached_horizon(dates: np.ndarray, codes: np.ndarray, true_ret: np.ndarray,
                           parquet_path: str) -> int | None:
    """用 parquet 真值复算样本，返回缓存实际 horizon（无法判定返回 None）。

    流程：在确定性均匀下标（首/中/末）里再抽 ``_HORIZON_PROBE_MAX`` 个跨区间的样本，
    逐个跳过 ``true_ret`` 非有限 / parquet 无该 code / 无法复算的行，对每个可复算样本
    找能命中的候选 h：

    - 所有命中结论一致 → 返回该 h；
    - 出现互相冲突的结论（同一缓存混装不同 horizon）→ 无法判定；
    - 没有任何样本可复算 → 无法判定。
    """
    indices = _probe_budget(_horizon_probe_indices(len(true_ret)))
    if not indices:
        return None
    paths = _read_open_paths(parquet_path, [str(codes[i]) for i in indices])
    detected: list[int] = []
    for pos in indices:
        cached = float(true_ret[pos])
        if not np.isfinite(cached):
            continue
        arrays = paths.get(str(codes[pos]))
        if arrays is None:
            continue
        day = _as_day(dates[pos])
        hits = [h for h in _HORIZON_CANDIDATES
                if (value := _probe_sample_return(arrays[0], arrays[1], day, h)) is not None
                and _close_enough(value, cached)]
        if len(hits) != 1:
            # 无命中 → 不可复算；多命中（价格在这两段完全持平）→ 不具区分力，都不是证据。
            continue
        detected.append(hits[0])
        if len(set(detected)) > 1:
            return None
    if not detected:
        return None
    return detected[0]


def verify_predicted_horizon(path: str, arrays: dict, parquet_path: str) -> None:
    """强校验：缓存 ``true_ret`` 的真实 horizon 必须等于 ``PREDICTED_HORIZON``。

    口径：``future_ret[t] = open[t+1+horizon]/open[t+1]-1``（``data.labels`` 同一公式）。
    不符/无法自证抛 ``PredictionHorizonError``；调用方（CLI）转为 ``parser.error``。
    """
    detected = _detect_cached_horizon(np.asarray(arrays["dates"]), np.asarray(arrays["codes"]),
                                      np.asarray(arrays["true_ret"], dtype=np.float64), parquet_path)
    if detected == PREDICTED_HORIZON:
        logger.info("预测缓存 horizon 自证通过: %s (H=%d)", path, PREDICTED_HORIZON)
        return
    actual = "无法自证 horizon（样本均停牌/缺失，无法判定）" if detected is None else f"H={detected}"
    raise PredictionHorizonError(
        f"预测缓存 horizon 自证失败（真实 horizon 为 {actual}）: {path}，"
        f"期望 H={PREDICTED_HORIZON}（backtest.cnn_adapter.predictions.PREDICTED_HORIZON）；"
        f"该参数不改变回测标签口径，回测始终按 H={PREDICTED_HORIZON} 计收益，"
        f"用 H≠{PREDICTED_HORIZON} 的缓存会产出标称与真实不一致的 metrics。"
        f"请用与 PREDICTED_HORIZON 一致的生成脚本重建缓存；"
        f"若该缓存为 excess 标签（true_ret 已扣当日截面均值）或区间内样本均停牌/缺失，自证不适用")


def load_preds(path: str, parquet_path: str | None = None) -> dict:
    """读预测缓存 npz 并做 horizon 自证（T 强校验）。

    自证口径（``parquet_path`` 非 None 时）：确定性取首/中/末等最多 40 个候选下标，
    跳过 ``is_trading=False`` / t、t+1、t+1+H 缺 open 的样本，最多复算 10 个样本，
    与缓存 ``true_ret`` 比较 ``open[t+1+h]/open[t+1]-1``：

    - 命中 h=``PREDICTED_HORIZON`` → 通过；
    - 命中其它 h → 报错并把检测到的 h 写进提示；
    - 全部不可复算/不一致 → 报错提示「无法自证 horizon」并列出缓存路径与期望值。

    成本：只读 parquet 的 4 列（code/kline_time/open/is_trading）并按涉及的少数
    code 过滤，不读整张 70 列宽表；每次调用一次 parquet 扫描（典型 10 只 × 数千行）。

    ``parquet_path`` 为 None 时退化为 warning（保留旧调用点向后兼容，不做静态自证）。
    """
    with np.load(path, allow_pickle=False) as z:
        arrays = {key: z[key] for key in PREDICTION_CACHE_KEYS if key in z.files}
    validate_prediction_cache_arrays(arrays, path)
    if parquet_path is None:
        logger.warning("未提供 parquet，跳过预测缓存 horizon 自证（%s）", path)
    else:
        verify_predicted_horizon(path, arrays, parquet_path)
    return {"exp_ret": arrays["exp_ret"].astype(np.float64), "true_ret": arrays["true_ret"].astype(np.float64),
            "dates": arrays["dates"], "codes": arrays["codes"]}


def default_index_dir() -> str:
    """默认指数日线目录：win32 走 Z: 盘，其它平台回退仓库内路径."""
    return DEFAULT_INDEX_DIR_WIN if sys.platform == "win32" else DEFAULT_INDEX_DIR_POSIX


def load_index_close(index_dir: str, index_code: str) -> tuple[np.ndarray, np.ndarray]:
    """读取指数 parquet 的 (kline_time, close)；文件缺失显式报错."""
    import pyarrow.parquet as pq

    path = os.path.join(index_dir, f"{index_code}.parquet")
    if not os.path.exists(path):
        raise FileNotFoundError(f"指数数据缺失: {path}")
    table = pq.read_table(path, columns=["kline_time", "close"])
    dates = np.asarray(table.column("kline_time").to_numpy()).astype("datetime64[D]")
    close = np.asarray(table.column("close").to_numpy(), dtype=np.float64)
    return dates, close


def index_covers_trade_days(index_dates, trade_days) -> bool:
    """指数区间是否与策略交易日有交集（无交集则不可作基准，须告警跳过）."""
    idates = np.asarray(index_dates).astype("datetime64[D]")
    tdays = np.asarray(trade_days).astype("datetime64[D]")
    if len(tdays) == 0 or len(idates) == 0:
        return False
    return bool(((idates >= tdays.min()) & (idates <= tdays.max())).any())


def _resolve_benchmark(args, trade_days):
    """指数基准：缺文件让 FileNotFoundError 透出；无交集告警并返回 (None, None)."""
    index_dates, index_close = load_index_close(args.index_dir, args.benchmark_index)
    if not index_covers_trade_days(index_dates, trade_days):
        print(f"[bt-adapter] 警告: 指数 {args.benchmark_index} 在策略区间无数据，跳过基准与超额")
        return None, None
    bench = benchmark_index_nav(index_dates, index_close, trade_days)
    return bench, nav_metrics(bench)


def run_adapter_rolling(args, out_dir: str) -> None:
    """默认 rolling 路径：preds npz → cnn_adapter 订单引擎 → metrics.json（adapter 口径）。

    为什么不用 ohlc 路径表：adapter 直接消费 train parquet 真实 OHLC（停牌 None 语义），
    与旧 t_close/open_t1/open_t6 路径表不是同一口径，不做静默桥接。
    费用五参透传 runner（--capital→initial_capital；--buy_rate/--sell_rate/--min_commission/--stamp_rate/--transfer_rate
    → commission_rate_buy/sell + min_commission + stamp_tax_rate + transfer_fee_rate）；指数基准缺文件透出 FileNotFoundError，
    无交集告警跳过，有交集则 metrics["benchmark"] + 每档 excess_annual（年化口径，键缺失跳过）。
    """
    metrics = {"engine": ADAPTER_ENGINE_NAME, "mode": "rolling-adapter", "note": NOTE,
               "eval_script_version": ADAPTER_EVAL_VERSION, "topn_list": list(args.topn),
               "capital": args.capital, "buy_rate": args.buy_rate, "sell_rate": args.sell_rate,
               "stamp_rate": args.stamp_rate, "transfer_rate": args.transfer_rate,
               "min_commission": args.min_commission,
               "index": args.benchmark_index, "models": {}}
    for path in args.preds:
        preds = load_preds(path, parquet_path=args.parquet)
        name = os.path.splitext(os.path.basename(path))[0]
        trade_days = np.unique(preds["dates"])
        bench, bm = _resolve_benchmark(args, trade_days)
        if bm is not None and "benchmark" not in metrics:
            assert bench is not None  # _resolve_benchmark：bm 非空 ⟺ bench 非空
            metrics["benchmark"] = {"index": args.benchmark_index, **bm, "final_nav": float(bench[-1])}
            print(f"[bt-adapter] === {name} === 基准(大盘指数 {args.benchmark_index}): "
                  f"annual={bm['annual']:.4f} sharpe={bm['sharpe']:.3f} "
                  f"mdd={bm['mdd']:.4f} win={bm['win_rate']:.4f}")
        model_metrics = {}
        for n in args.topn:
            outcome = run_cnn_backtest(pred_cache=preds, parquet_path=args.parquet, top_n=n, mode="rolling",
                                       initial_capital=args.capital, commission_rate_buy=args.buy_rate,
                                       commission_rate_sell=args.sell_rate, min_commission=args.min_commission,
                                       stamp_tax_rate=args.stamp_rate,
                                       transfer_fee_rate=args.transfer_rate,
                                       model_name=args.model_name,
                                       checkpoint=args.checkpoint, bins_version=args.bins_version,
                                       eval_script_version=ADAPTER_EVAL_VERSION)
            m = outcome.account_evaluation
            final_nav = float(args.capital) * (1.0 + float(m["total_return"]))
            entry = {**m, "final_nav": final_nav, "config_hash": outcome.config_hash,
                     "data_fingerprint": outcome.data_fingerprint}
            excess_desc = ""
            if bm is not None and "annualized_return" in m:
                entry["excess_annual"] = float(m["annualized_return"]) - float(bm["annual"])
                excess_desc = f" 超额={entry['excess_annual']:+.4f}"
            model_metrics[f"top{n}"] = entry
            print(f"[bt-adapter] === {name} === top{n}: annual={m.get('annualized_return', 0.0):.4f} "
                  f"sharpe={m.get('sharpe', 0.0):.3f} mdd={m.get('max_drawdown', 0.0):.4f} "
                  f"final_nav={final_nav:.2f}{excess_desc}")
        metrics["models"][name] = model_metrics
    metrics_path = os.path.join(out_dir, "metrics.json")
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    print(f"[bt-adapter] 指标已保存: {metrics_path}")


def run_adapter_target(args, out_dir: str) -> None:
    """target 模式：preds npz → cnn_adapter target 策略 → metrics.json（adapter 口径）。

    mode="target" 调 runner，target 七参透传；费用五参同 rolling；指数基准同 rolling。
    core outcome 无 skipped 语义，不硬造 skipped，只写 account_evaluation + final_nav +
    config_hash/data_fingerprint（+ 有 bm 且有年化键时 excess_annual）。
    """
    metrics = {"engine": ADAPTER_ENGINE_NAME, "mode": "target-adapter", "note": NOTE_TARGET,
               "eval_script_version": ADAPTER_EVAL_VERSION, "capital": args.capital,
               "buy_rate": args.buy_rate, "sell_rate": args.sell_rate, "stamp_rate": args.stamp_rate,
               "transfer_rate": args.transfer_rate, "min_commission": args.min_commission,
               "index": args.benchmark_index,
               "target_size": args.target_size, "sell_buffer": args.sell_buffer,
               "exit_on_nonpositive": args.exit_on_nonpositive, "exit_threshold": args.exit_threshold,
                "strong_buy_threshold": args.strong_buy_threshold, "min_edge": args.min_edge,
                "min_edge_tail_ratio": args.min_edge_tail_ratio,
                "stop_half": args.stop_half, "stop_full": args.stop_full, "models": {}}
    for path in args.preds:
        preds = load_preds(path, parquet_path=args.parquet)
        name = os.path.splitext(os.path.basename(path))[0]
        trade_days = np.unique(preds["dates"])
        bench, bm = _resolve_benchmark(args, trade_days)
        if bm is not None and "benchmark" not in metrics:
            assert bench is not None  # _resolve_benchmark：bm 非空 ⟺ bench 非空
            metrics["benchmark"] = {"index": args.benchmark_index, **bm, "final_nav": float(bench[-1])}
            print(f"[bt-adapter] === {name} === 基准(大盘指数 {args.benchmark_index}): "
                  f"annual={bm['annual']:.4f} sharpe={bm['sharpe']:.3f} "
                  f"mdd={bm['mdd']:.4f} win={bm['win_rate']:.4f}")
        outcome = run_cnn_backtest(pred_cache=preds, parquet_path=args.parquet, mode="target",
                                   initial_capital=args.capital, commission_rate_buy=args.buy_rate,
                                   commission_rate_sell=args.sell_rate, min_commission=args.min_commission,
                                   stamp_tax_rate=args.stamp_rate,
                                   transfer_fee_rate=args.transfer_rate,
                                   target_size=args.target_size,
                                   sell_buffer=args.sell_buffer, exit_on_nonpositive=args.exit_on_nonpositive,
                                   exit_threshold=args.exit_threshold,
                                    strong_buy_threshold=args.strong_buy_threshold,
                                    min_edge=args.min_edge,
                                    min_edge_tail_ratio=args.min_edge_tail_ratio,
                                    stop_half=args.stop_half,
                                    stop_full=args.stop_full,
                                    model_name=args.model_name, checkpoint=args.checkpoint,
                                   bins_version=args.bins_version, eval_script_version=ADAPTER_EVAL_VERSION)
        m = outcome.account_evaluation
        final_nav = float(args.capital) * (1.0 + float(m["total_return"]))
        target_metrics = {**m, "final_nav": final_nav, "config_hash": outcome.config_hash,
                          "data_fingerprint": outcome.data_fingerprint}
        excess_desc = "n/a"
        if bm is not None and "annualized_return" in m:
            target_metrics["excess_annual"] = float(m["annualized_return"]) - float(bm["annual"])
            excess_desc = f"{target_metrics['excess_annual']:+.4f}"
        metrics["models"][name] = {"target": target_metrics}
        print(f"[bt-adapter] === {name} === target(size={args.target_size}, buffer={args.sell_buffer}, "
              f"strong_buy={args.strong_buy_threshold}, min_edge={args.min_edge}, "
              f"stop={args.stop_half}/{args.stop_full}): "
              f"annual={m.get('annualized_return', 0.0):.4f} "
              f"sharpe={m.get('sharpe', 0.0):.3f} mdd={m.get('max_drawdown', 0.0):.4f} "
              f"final_nav={final_nav:.2f} 超额={excess_desc}")
    metrics_path = os.path.join(out_dir, "metrics.json")
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    print(f"[bt-adapter] 指标已保存: {metrics_path}")


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    _validate_horizon_flag(parser, args)
    if args.ohlc is not None:
        logger.warning("--ohlc 已废弃并被忽略（adapter 直读 --parquet 真实 OHLC，不走 ohlc 路径表）")
    if args.full_ohlc is not None:
        logger.warning("--full_ohlc 已废弃并被忽略（adapter 直读 --parquet 真实 OHLC）")
    if args.cost_rate is not None:
        logger.warning("--cost_rate 已废弃并被忽略；费用改用逐笔模型 "
                       "(--capital/--buy_rate/--sell_rate/--stamp_rate/--transfer_rate/--min_commission)")
        args.cost_rate = None
    ts = time.strftime("%Y%m%d_%H%M%S")
    out_dir = args.out_dir if args.out_dir else os.path.join("logs", f"backtest_{ts}")
    os.makedirs(out_dir, exist_ok=True)
    if not args.parquet:
        raise ValueError("默认 adapter 路径需要 --parquet 指定 train parquet")
    try:
        if args.mode == "target":
            run_adapter_target(args, out_dir)
            return
        run_adapter_rolling(args, out_dir)
    except PredictionHorizonError as exc:
        # horizon 自证失败：按 argparse 用法错误退出，提示含缓存路径/真实 H/期望 H。
        parser.error(str(exc))


def _validate_horizon_flag(parser: argparse.ArgumentParser, args) -> None:
    """--horizon 不参与回测：只接受与 adapter 谱系常量一致的显式声明（不一致立即报错）。"""
    if args.horizon is not None and args.horizon != PREDICTED_HORIZON:
        parser.error(f"--horizon 已锁定为 {PREDICTED_HORIZON}"
                     f"（backtest.cnn_adapter.predictions.PREDICTED_HORIZON）：该参数不改变回测标签口径，"
                     f"收到 --horizon {args.horizon}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="逐日回测报告（adapter 唯一路径；直读 parquet 真实 OHLC）")
    p.add_argument("--preds", nargs="+", required=True, help="preds npz 路径（exp_ret/true_ret/dates/codes），多个做模型对比")
    p.add_argument("--parquet", default=None, help="adapter 默认路径必填：train parquet（真实 OHLC）")
    p.add_argument("--initial_capital", type=float, default=1_000_000.0)
    p.add_argument("--model_name", default="cnn_transformer")
    p.add_argument("--checkpoint", default="unknown")
    p.add_argument("--bins_version", default="unknown")
    p.add_argument("--topn", nargs="+", type=int, default=[5, 10, 20])
    p.add_argument("--horizon", type=int, default=None,
                   help=f"[已锁定 {PREDICTED_HORIZON}] 仅接受与 adapter 谱系常量一致的值；"
                        "本参数不改变回测行为，仅用于校验调用方预期与谱系常量一致")
    p.add_argument("--mode", choices=["rolling", "target"], default="rolling",
                   help="rolling=cnn_adapter 订单引擎等权（默认）；target=adapter 目标持仓（滞后带+强买门槛）")
    p.add_argument("--capital", type=float, default=DEFAULT_CAPITAL, help="组合本金（元），用于最低佣金折算")
    p.add_argument("--buy_rate", type=float, default=UNIFIED_BUY_RATE, help="买入佣金费率（统一实盘万2）")
    p.add_argument("--sell_rate", type=float, default=UNIFIED_SELL_RATE, help="卖出佣金费率（统一实盘万2）")
    p.add_argument("--stamp_rate", type=float, default=UNIFIED_STAMP_RATE, help="卖出印花税费率（统一实盘万5）")
    p.add_argument("--transfer_rate", type=float, default=UNIFIED_TRANSFER_RATE,
                   help="过户费费率（统一实盘万1双边）")
    p.add_argument("--min_commission", type=float, default=UNIFIED_MIN_COMMISSION,
                   help="单笔最低佣金（元）")
    p.add_argument("--index_dir", default=default_index_dir(), help="大盘指数日线 parquet 目录")
    p.add_argument("--benchmark_index", default=DEFAULT_BENCHMARK_INDEX,
                   help="基准指数代码，默认 000300.SH（沪深300）")
    p.add_argument("--cost_rate", type=float, default=None, help="[已废弃] 旧一次性成本率；显式传入仅告警并忽略")
    p.add_argument("--target_size", type=int, default=100, help="target 模式：买入带 rank<=target_size")
    p.add_argument("--sell_buffer", type=int, default=500, help="target 模式：rank>target_size+sell_buffer 才卖出")
    p.add_argument("--exit_on_nonpositive", "--exit-on-nonpositive", dest="exit_on_nonpositive",
                   action="store_true", help="target 模式：持仓 exp_ret<=exit_threshold 即卖出（忽略 rank buffer）")
    p.add_argument("--exit_threshold", type=float, default=0.0, help="target 模式：exit_on_nonpositive 的预测阈值")
    p.add_argument("--strong_buy_threshold", type=float, default=0.0,
                   help="target 模式：绝对预测收益强买门槛，买入带内 exp_ret>=阈值 才买（空槽留现金不补位）；"
                        "默认 0.0=关闭，负数由引擎 raise")
    p.add_argument("--min_edge", type=float, default=0.0,
                   help="target 模式：买入带尾部门槛，尾部 exp_ret>=阈值 才买（空槽留现金不补位）；"
                        "默认 0.0=关闭；尾部比例由 --min_edge_tail_ratio 控制")
    p.add_argument("--min_edge_tail_ratio", type=float, default=0.3,
                    help="target 模式：min_edge 作用的买入带尾部比例（(0,1]，默认 0.3，即后30%%）")
    p.add_argument("--stop_half", type=float, default=None,
                    help="target 模式：两档止损半仓线（亏损比例，如 0.03；None/0.0=关闭）")
    p.add_argument("--stop_full", type=float, default=None,
                    help="target 模式：两档止损全清线（亏损比例，如 0.06；None/0.0=关闭）")
    p.add_argument("--full_ohlc", default=None, help="[已废弃] 旧全期日频矩阵 npz；显式传入仅告警并忽略")
    p.add_argument("--ohlc", default=None, help="[已废弃] 旧 ohlc 路径表 npz；显式传入仅告警并忽略")
    p.add_argument("--out_dir", default=None, help="默认 logs/backtest_<时间戳>")
    return p


def parse_args(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    _validate_horizon_flag(parser, args)
    return args


if __name__ == "__main__":
    main()
