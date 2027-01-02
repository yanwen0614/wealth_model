"""滚动验证连续账户：单一账户跑完 F1–F8，折边界只切换信号，不重新注资、不把余仓当现金。

为什么需要单独一条链：逐折独立回测每次都从 ``initial_capital`` 起、期末按 mark 留仓，
把各折 ``total_return`` 连乘就是「把余仓按市值当成下一折的起始现金」。那不是连续账户，
也不能叫可部署全期收益。真正的连续账户只有一条路：**一次引擎调用跑完整个区间**，
模型切换体现为 ``preds.npz`` 在该日期之后来自另一折（信号缓存按日期拼接），
账户状态（现金/持仓/冻结/成本）全程连续。

实现要点：
- 预测缓存取各折 ``preds.npz`` 的并集（日期互不重叠），按日期升序；
- 交易日历取指数日历在 ``[首信号日, 末信号日 + buffer]`` 的并集；
- 尾日只做一次 terminal 规划（``ExitOnlyStrategy`` + ``mark``），不再按折清算；
- 折边界只做**只读切片**：从同一份快照序列切出各折窗口的语义报告，不改账户；
- 输出 ``continuous_account.json``：期末余仓、逐折切片、是否有余仓被误当现金。

内存/耗时提示：``RawExecutionStateLookup`` 按代码惰性派生整段日历的逐日状态，连续
区间约 1,000 个交易日 × 实际触达标的数，明显重于单折。生产跑批请用 tmux。

税务口径支持范围：本工具**只产出默认 ``pretax``**（``tax_basis`` 字段固定为
``pretax_dividends_raw_plus_historical_fees_NOT_complete_after_tax``）。它不读、
不校验 ``backtest.json`` 的 ``dividend_tax_policy``，也没有切换口径的开关；在
``cash_dividend_20pct_stress`` 折产物旁边运行本工具得到的是另一条 ``pretax`` 账户，
**不得**当作该压力情景的连续账户，也不得与前者的折级数字拼接比较。
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from backtest_core.ext.ashare_ca.ashare_io.raw_execution_states import RawExecutionStateLookup

from backtest.cnn_adapter.account_semantics import build_account_semantics
from backtest.cnn_adapter.runner import run_cnn_backtest
from scripts.research import protocol_identity as pp
from scripts.research.neighborhood_validation import INITIAL_CAPITAL, load_index
from scripts.research.walkforward_actions import build_execution_calendar, load_action_bundle
from scripts.research.walkforward_eval import (
    DEFAULT_BENCHMARK,
    DEFAULT_INDEX_DIR_POSIX,
    DEFAULT_INDEX_DIR_WIN,
    DEFAULT_RAW_MARKET_DIR,
    DEFAULT_STATUS_DB,
    STRATEGY_DAYS_PER_YEAR,
    TERMINAL_BUFFER_DAYS,
    annualized_from_total_return,
    benchmark_window,
)
from scripts.research.walkforward_folds import ACCEPTANCE_FOLDS, TRAIN_PROTOCOLS
from scripts.research.walkforward_folds_v2 import FOLD_NAMES_V2, folds_v2_for_protocol

__all__ = [
    "DEFAULT_OUT",
    "DEFAULT_OUT_BY_FOLD_SET",
    "FOLD_SETS",
    "HALF_YEAR_OUT_BY_FOLD_SET",
    "build_union_cache",
    "continuous_account",
    "fold_names_of",
    "resolve_fold_set",
    "resolve_out_root",
    "slice_fold_boundaries",
]

DEFAULT_OUT = "logs/walkforward/continuous_account.json"
# 折集默认产物根：d0 沿用既有目录（与 DEFAULT_OUT 的父目录一致），v2 用独立目录。
FOLD_SETS: tuple[str, ...] = ("d0", "v2")
DEFAULT_OUT_BY_FOLD_SET: dict[str, str] = {
    "d0": "logs/walkforward",
    "v2": "logs/walkforward_v2_continuous_fullcalendar",
}
# 半年协议下的 v2 产物根：与 expanding 的连续账户产物完全隔离。
HALF_YEAR_OUT_BY_FOLD_SET: dict[str, str] = {
    "v2": "logs/walkforward_v2_halfyear_continuous_fullcalendar",
}
_FOLD_NAMES_BY_SET: dict[str, tuple[str, ...]] = {
    "d0": tuple(fold.name for fold in ACCEPTANCE_FOLDS),
    "v2": FOLD_NAMES_V2,
}
_CACHE_KEYS = ("exp_ret", "true_ret", "dates", "codes")


def resolve_fold_set(fold_set: str, train_protocol: str = "expanding") -> tuple:
    """按折集名 + 训练协议取折表；未知折集/协议显式报错并列出可选值。

    连续账户只消费各折 test 窗，故 ``half_year`` 派生的折表 val/test 与
    ``expanding`` 逐位相同（只有 ``train_start`` 不同）。
    """
    if fold_set not in FOLD_SETS:
        raise ValueError(
            f"未知折集 {fold_set!r}，可选 {list(FOLD_SETS)}")
    if train_protocol not in TRAIN_PROTOCOLS:
        raise ValueError(
            f"未知训练协议 {train_protocol!r}，可选 {list(TRAIN_PROTOCOLS)}")
    if fold_set == "v2":
        return folds_v2_for_protocol(train_protocol)
    return ACCEPTANCE_FOLDS


def fold_names_of(fold_set: str, train_protocol: str = "expanding") -> tuple[str, ...]:
    """按折集名取折名序列（供缺省 preds 路径推导与披露字段）。"""
    resolve_fold_set(fold_set, train_protocol)
    return _FOLD_NAMES_BY_SET[fold_set]


def resolve_out_root(fold_set: str, train_protocol: str = "expanding",
                     out_root: str | Path | None = None) -> Path:
    """产物根：显式值优先，否则按折集 + 协议取默认（只有 v2+half_year 换目录）。"""
    if out_root is not None:
        return Path(out_root)
    if train_protocol == "half_year" and fold_set in HALF_YEAR_OUT_BY_FOLD_SET:
        return Path(HALF_YEAR_OUT_BY_FOLD_SET[fold_set])
    return Path(DEFAULT_OUT_BY_FOLD_SET[fold_set])


def build_union_cache(paths: Sequence[Path]) -> dict[str, np.ndarray]:
    """把各折 ``preds.npz`` 拼成单一按日期升序、覆盖折并集的缓存。

    日期不得重叠（同一信号日出现两个 checkpoint 视为配置错误，显式失败）。
    """
    if not paths:
        raise ValueError("至少需要一个 preds.npz")
    arrays: dict[str, list[np.ndarray]] = {key: [] for key in _CACHE_KEYS}
    seen_days: set[str] = set()
    for path in paths:
        with np.load(path, allow_pickle=False) as raw:
            days = np.asarray(raw["dates"])
            day_text = {str(np.datetime64(item, "D")) for item in days}
            overlap = day_text & seen_days
            if overlap:
                raise ValueError(f"{path}: 与已加载折的日期重叠 {sorted(overlap)[:3]}")
            seen_days |= day_text
            for key in _CACHE_KEYS:
                arrays[key].append(np.asarray(raw[key]))
    merged = {key: np.concatenate(values) for key, values in arrays.items()}
    order = np.argsort(merged["dates"], kind="stable")
    return {key: merged[key][order] for key in _CACHE_KEYS}


def _fold_anchors(signal_days: Sequence[date], folds: Sequence) -> list[tuple[Any, date]]:
    """折边界的**实际信号日**：取该折声明窗内最早的预测归属日。

    用信号日而不是全局交易日历定边界：只跑部分折时，日历锚点可能落在别的折的
    声明窗内（例如单跑 F5 时 2023-09-28 属 F4 窗），会把 1 天的空壳算成 F4。
    """
    ordered = sorted(set(signal_days))
    marks: list[tuple[Any, date]] = []
    for fold in folds:
        lo = pd.Timestamp(fold.test_start).date()
        hi = pd.Timestamp(fold.test_end).date()
        inside = [day for day in ordered if lo <= day <= hi]
        if inside:
            marks.append((fold, inside[0]))
    return marks


def slice_fold_boundaries(
    snapshots: Sequence[Any],
    *,
    trades: Sequence[Any],
    calendar: Sequence[date],
    folds: Sequence,
    signal_days: Sequence[date] | None = None,
    market: Any = None,
    initial_capital: float = INITIAL_CAPITAL,
) -> list[dict[str, Any]]:
    """按折窗口切**同一份**连续账户快照，逐段报告而不是逐段重跑。

    每段起点资金 = 上一段末 NAV（连续账户事实），段内收益为账面 NAV 收益；
    ``carried_in_positions`` 记为上一段末持仓，明确它没有变成现金。
    ``signal_days`` 给定时用预测归属日定折边界（只跑部分折时不会把空窗算成折）；
    缺省回退到交易日历。日历未覆盖的折直接跳过，不伪造空段。
    """
    anchors = _fold_anchors(signal_days if signal_days else calendar, folds)
    blocks: list[dict[str, Any]] = []
    start_capital = float(initial_capital)
    for index, (fold, anchor) in enumerate(anchors):
        next_anchor = anchors[index + 1][1] if index + 1 < len(anchors) else None
        window = [
            item for item in snapshots
            if item.date >= anchor and (next_anchor is None or item.date < next_anchor)
        ]
        if not window:
            continue
        # 区间已实现：成本基准取全历史快照，只报告本段增量（segment_start 过滤）。
        semantics = build_account_semantics(
            window, initial_capital=initial_capital, trades=trades,
            basis_snapshots=snapshots,
            market=market, calendar=calendar, label=f"continuous-{fold.name}",
            segment_start=(anchors[index - 1][1] if index else None),
            nav_baseline=start_capital,
        )
        blocks.append({
            "fold": fold.name,
            "start_date": window[0].date.isoformat(),
            "end_date": window[-1].date.isoformat(),
            "start_capital": start_capital,
            "end_nav": float(window[-1].nav),
            "nav_total_return": float(window[-1].nav) / start_capital - 1.0,
            "carried_in_positions": {
                code: int(position.shares)
                for code, position in sorted(
                    (window[0].positions if index else {}).items()
                ) if position.shares > 0
            },
            "residual_positions": {
                code: int(position.shares)
                for code, position in sorted(window[-1].positions.items()) if position.shares > 0
            },
            "semantics": semantics,
        })
        start_capital = float(window[-1].nav)
    return blocks


def continuous_account(
    *,
    preds_paths: Sequence[str | Path],
    out_root: str | Path | None = None,
    parquet: str | None = None,
    index_dir: str | None = None,
    raw_market_dir: str = DEFAULT_RAW_MARKET_DIR,
    status_db: str = DEFAULT_STATUS_DB,
    st_policy: str = "roster",
    initial_capital: float = INITIAL_CAPITAL,
    mode: str = "target",
    target_size: int = 100,
    sell_buffer: int = 500,
    top_n: int = 10,
    fold_set: str = "d0",
    train_protocol: str = "expanding",
) -> dict[str, Any]:
    """一次引擎调用跑完整段：折间不重置资金、不把余仓折现。

    ``fold_set`` 决定折表（``d0`` = 历史 8 折验收表；``v2`` = 新一代 10 折）：
    ``fold_slices`` 的折标签与 ``benchmark_declared_span`` 的首末 test 窗都取自
    该折表。``out_root`` 缺省按折集取（见 ``DEFAULT_OUT_BY_FOLD_SET``）。
    """
    from config.defaults import DEFAULT_PARQUET
    from scripts.research.neighborhood_validation import fee_kwargs
    from scripts.research.run_fingerprint import assert_writable

    if mode not in ("target", "rolling"):
        raise ValueError(f"mode must be 'target' or 'rolling', got {mode!r}")
    folds = resolve_fold_set(fold_set, train_protocol)
    root = resolve_out_root(fold_set, train_protocol, out_root)
    # 写入前身份保护：既有连续账户产物与显式 out-root 不得跨协议覆写。
    out_path = root / "continuous_account.json"
    if out_path.is_file():
        pp.assert_fold_artifact_protocol(out_path, train_protocol, fold_set=fold_set)
    pp.assert_out_root_writable(
        root, train_protocol,
        expanding_root=(Path(DEFAULT_OUT_BY_FOLD_SET[fold_set])
                        if fold_set in DEFAULT_OUT_BY_FOLD_SET else None))
    paths = [Path(item) for item in preds_paths]
    if train_protocol != "expanding":
        # 跨折读取预测时，源推理 meta 也必须与请求协议一致（防止拼错协议的 preds）。
        for path in paths:
            meta = path.parent / "preds_meta.json"
            if meta.is_file():
                pp.assert_preds_meta_protocol(meta, train_protocol, fold_set=fold_set)
    cache = build_union_cache(paths)
    signal_days = np.unique(np.asarray(cache["dates"]).astype("datetime64[D]"))
    if len(signal_days) == 0:
        raise ValueError("预测缓存无信号日")
    signal_start = pd.Timestamp(signal_days[0]).date()
    signal_end = pd.Timestamp(signal_days[-1]).date()
    codes = sorted({str(code) for code in np.asarray(cache["codes"])})

    resolved_index_dir = index_dir or (
        DEFAULT_INDEX_DIR_WIN if sys.platform == "win32" else DEFAULT_INDEX_DIR_POSIX)
    index_dates, index_close = load_index(resolved_index_dir, DEFAULT_BENCHMARK)
    calendar = build_execution_calendar(
        index_dates, signal_start=signal_start, signal_end=signal_end,
        buffer_days=TERMINAL_BUFFER_DAYS,
    )
    bundle = load_action_bundle(
        db_path=status_db, raw_dir=raw_market_dir, codes=codes,
        start=calendar[0], end=calendar[-1],
    )
    states = RawExecutionStateLookup(
        raw_market_dir, calendar=calendar, roster=bundle.roster,
        st_policy=st_policy, ex_references=bundle.ex_references,
    )
    states_diagnosis = states.diagnose(calendar=calendar)
    states_gate = states_diagnosis["states_gate"]
    from backtest_core.contracts.config import ExecutionConfig

    outcome = run_cnn_backtest(
        pred_cache=cache, parquet_path=parquet or DEFAULT_PARQUET, mode=mode,
        initial_capital=initial_capital, **fee_kwargs("historical"),
        top_n=top_n, target_size=target_size, sell_buffer=sell_buffer,
        execution_calendar=calendar, evaluation_end=signal_end,
        raw_market_path=raw_market_dir, verified_execution_states=states,
        corporate_action_provider=bundle.provider,
        execution_config=ExecutionConfig(final_liquidation="mark"),
        period_id="walkforward-continuous",
    )
    snapshots = outcome.result.account_snapshots
    evaluation_date = outcome.evaluation_date or signal_end
    evaluation_snapshots = tuple(item for item in snapshots if item.date <= evaluation_date)
    buffer_snapshots = tuple(item for item in snapshots if item.date > evaluation_date)
    # 切片用的行情提供者与引擎同源（只读）；用于把「当日 close」与「陈旧 mark」分开。
    slice_market = _provider_market(raw_market_dir, bundle, states, calendar,
                                    signal_start, signal_end)
    slices = slice_fold_boundaries(
        evaluation_snapshots, trades=outcome.result.trades, calendar=calendar, folds=folds,
        signal_days=[pd.Timestamp(day).date() for day in signal_days],
        market=slice_market, initial_capital=initial_capital,
    )
    final_nav = float(evaluation_snapshots[-1].nav)
    total_return = final_nav / float(initial_capital) - 1.0
    periods = int(len(evaluation_snapshots)) - 1
    buffer_return = (
        float(buffer_snapshots[-1].nav) / final_nav - 1.0 if buffer_snapshots else None
    )
    payload = {
        "mode": mode,
        "fold_set": fold_set,
        "fold_names": [fold.name for fold in folds],
        "basis": "single_account_no_reinvestment_no_residual_cash_conversion",
        "initial_capital": float(initial_capital),
        "signal_start": signal_start.isoformat(),
        "signal_end": signal_end.isoformat(),
        "calendar_start": calendar[0].isoformat(),
        "calendar_end": calendar[-1].isoformat(),
        "evaluation_date": evaluation_date.isoformat(),
        "snapshot_count": len(evaluation_snapshots),
        "snapshot_count_with_buffer": len(snapshots),
        "total_return": total_return,
        "annual": annualized_from_total_return(
            total_return, periods, STRATEGY_DAYS_PER_YEAR),
        "periods": periods,
        # 执行状态门禁：roster 为闭世界假设，formal_acceptance 恒为假设性口径。
        "state_coverage": states_gate["state_coverage"],
        "st_verification": states_gate["st_verification"],
        "formal_acceptance": states_gate["formal_acceptance"],
        "states_gate": states_gate,
        # 结算缓冲期单独报：E 日之后只发卖单、不再买入，与主段收益不可混算。
        "settlement_window_return": buffer_return,
        "end_state": outcome.end_state,
        "account_semantics": outcome.account_semantics,
        "fold_slices": slices,
        "residual_carried_into_next_fold_as_cash": False,
        # 策略侧账户从锚点日（只有初始资金、无信号）起，基准必须用同一起点同日对齐。
        "strategy_span": {
            "start": evaluation_snapshots[0].date.isoformat(),
            "end": evaluation_snapshots[-1].date.isoformat(),
            "n_days": len(evaluation_snapshots),
            "n_periods": periods,
        },
        "benchmark_strategy_span": benchmark_window(
            index_dates, index_close,
            evaluation_snapshots[0].date, evaluation_snapshots[-1].date),
        "benchmark_declared_span": benchmark_window(
            index_dates, index_close, folds[0].test_start, folds[-1].test_end),
        "actions": dict(bundle.diagnostics),
        "tax_basis": "pretax_dividends_raw_plus_historical_fees_NOT_complete_after_tax",
    }
    if train_protocol != "expanding":
        # 仅非默认协议追加身份字段：expanding 产物保持既有字节结构不变。
        payload["train_protocol"] = train_protocol
    out_path = root / "continuous_account.json"
    assert_writable(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


def _provider_market(raw_market_dir, bundle, states, calendar, signal_start, signal_end):
    """构造与引擎同源的行情提供者，供语义模块判定陈旧估值（只读）。"""
    from backtest_core.ext.ashare_ca.ashare_io.raw_market_provider import CnnRawMarketDataProvider

    corporate_dates = frozenset(
        (event.instrument_id, event.ex_date) for event in (bundle.provider.events
                                                           if bundle.provider else ())
        if event.ex_date is not None
    )
    return CnnRawMarketDataProvider(
        raw_market_dir, signal_start=signal_start, signal_end=signal_end,
        execution_end=calendar[-1], corporate_action_dates=corporate_dates,
        verified_states=states,
    )


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="连续账户回测（折间不重置资金、余仓不折现）")
    p.add_argument("--preds", nargs="+", default=None,
                   help="各折 preds.npz（缺省取 out-root/<折名>/preds.npz，折名按 --fold-set）")
    p.add_argument("--fold-set", choices=FOLD_SETS, default="d0",
                   help="折集：d0=历史 8 折验收表（默认，行为不变）；"
                        "v2=新一代 10 折（2020-10-01~2025-09-30）")
    p.add_argument("--train_protocol", choices=list(TRAIN_PROTOCOLS), default="expanding",
                   help="训练窗协议：expanding（默认）/ half_year"
                        "（v2+half_year 默认写 logs/walkforward_v2_halfyear_continuous_fullcalendar）")
    p.add_argument("--out-root", default=None,
                   help=f"产物根目录；默认按折集 + 协议取 {DEFAULT_OUT_BY_FOLD_SET} / "
                        f"{HALF_YEAR_OUT_BY_FOLD_SET}")
    p.add_argument("--parquet", default=None, help="训练 parquet（原始价链路只用日历/标签）")
    p.add_argument("--index-dir", default=None)
    p.add_argument("--raw-market-dir", default=DEFAULT_RAW_MARKET_DIR)
    p.add_argument("--status-db", default=DEFAULT_STATUS_DB)
    p.add_argument("--st-policy", choices=("roster", "strict"), default="roster")
    p.add_argument("--mode", choices=("target", "rolling"), default="target")
    p.add_argument("--target-size", type=int, default=100)
    p.add_argument("--sell-buffer", type=int, default=500)
    p.add_argument("--top-n", type=int, default=10)
    p.add_argument("--initial-capital", type=float, default=INITIAL_CAPITAL)
    return p


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    root = resolve_out_root(args.fold_set, args.train_protocol, args.out_root)
    folds = resolve_fold_set(args.fold_set, args.train_protocol)
    paths = [Path(item) for item in args.preds] if args.preds else [
        root / fold.name / "preds.npz" for fold in folds
    ]
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        print(f"[error] 缺预测缓存: {missing}", file=sys.stderr)
        return 2
    payload = continuous_account(
        preds_paths=paths, out_root=root, parquet=args.parquet, index_dir=args.index_dir,
        raw_market_dir=args.raw_market_dir, status_db=args.status_db,
        st_policy=args.st_policy, initial_capital=args.initial_capital,
        mode=args.mode, target_size=args.target_size, sell_buffer=args.sell_buffer,
        top_n=args.top_n, fold_set=args.fold_set, train_protocol=args.train_protocol,
    )
    print(f"[continuous] fold_set={payload['fold_set']} "
          f"折数={len(payload['fold_names'])} ({payload['fold_names'][0]}.."
          f"{payload['fold_names'][-1]})")
    print(f"[continuous] {payload['signal_start']}~{payload['signal_end']} "
          f"累计 {payload['total_return']:+.2%} 年化 {payload['annual']:+.2%} "
          f"余仓 {payload['account_semantics'].get('residual_count', 0)} 只")
    print(f"[状态门禁] state_coverage={payload['state_coverage']} "
          f"st_verification={payload['st_verification']} "
          f"formal_acceptance={payload['formal_acceptance']} "
          f"→ 假设性机制回测，不构成正式执行验收")
    print(f"已保存: {root / 'continuous_account.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
