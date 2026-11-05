"""滚动验证全期汇总：逐折声明窗/实际窗、折间空档与两种持有口径。

背景（口径修正）：每折 test 窗因标签 ``t+1+H``（H=10）在声明结束日前约 11 个
交易日截断，8 折之间存在 7 段空档。只把实际预测窗首尾相接会把空档期的指数收益
从基准里删掉，从而系统性高估超额。本脚本把两种口径分开报：

- ``matched``：策略与基准都只用各折**实际预测窗**，空档两边都跳过 → 可比超额；
- ``continuous``：基准**连续持有**指数（含空档），策略用各折账面 NAV 连乘、空档按
  0 收益 → 部署视角参考。

**账面连乘不是连续账户**：各折独立回测末尾的余仓按 mark 计价后，下一折又从
``initial_capital`` 重新起算，连乘等价于「余仓按市值折成现金且零成本变现」。
因此本文件的 ``matched.strategy_*`` 显式标注
``strategy_basis="fold_nav_compounded_residual_valued_at_mark"``，不称可部署全期
收益；真正的连续账户见 ``walkforward_continuous.py``（一次引擎调用、折间只换信号）。

两种口径的年化都按「收益区间数」折算（``len(nav) - 1``，与
``walkforward_eval.annualized_from_nav`` 同口径），基数 242 天。

用法：
  uv run --project . python -m scripts.research.walkforward_period
  uv run --project . python -m scripts.research.walkforward_period --mode target
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

from scripts.research.neighborhood_validation import load_index
from scripts.research.walkforward_eval import (
    DEFAULT_BENCHMARK,
    DEFAULT_INDEX_DIR_POSIX,
    DEFAULT_INDEX_DIR_WIN,
    STRATEGY_DAYS_PER_YEAR,
    annualized_from_total_return,
    benchmark_window,
    declared_aligned_annual,
)
from scripts.research.walkforward_folds import ACCEPTANCE_FOLD_NAMES, ACCEPTANCE_FOLDS

__all__ = [
    "fold_rows",
    "period_summary",
    "summarize_period",
]

DEFAULT_PERIOD_OUT = "logs/walkforward/period_summary.json"


def _actual_window(npz_path: Path) -> dict[str, Any] | None:
    """从 preds.npz 读实际有预测的交易日集合；文件缺失时返回 None（回退 payload）。"""
    if not npz_path.is_file():
        return None
    with np.load(npz_path) as raw:
        dates = np.unique(np.asarray(raw["dates"]).astype("datetime64[D]"))
    if len(dates) == 0:
        return None
    return {"start": str(dates[0]), "end": str(dates[-1]), "n_days": int(len(dates))}


def fold_rows(root: Path, *, mode: str = "target",
              index_dates: Any = None, index_close: Any = None) -> list[dict]:
    """逐折主参数行：策略/基准（声明窗与实际窗）与窗口边界。

    ``mode`` 取 ``target``（主参数 100/500）或 ``rolling``（topn=10）；两者都来自
    ``backtest.json`` 的 ``primary`` 段。实际窗优先读 ``preds.npz``，缺失时回退
    ``backtest.json.test_window_actual``，再缺则 fail-fast（不做静默猜测）。
    """
    rows: list[dict] = []
    for fold in ACCEPTANCE_FOLDS:
        path = root / fold.name / "backtest.json"
        if not path.is_file():
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        fold_meta = payload.get("fold", {})
        test_start = str(fold_meta.get("test_start", fold.test_start))
        test_end = str(fold_meta.get("test_end", fold.test_end))
        primary = payload["primary"][mode]
        actual = _actual_window(root / fold.name / "preds.npz") or payload.get("test_window_actual")
        if not actual:
            raise ValueError(f"{fold.name}: 缺实际窗信息（preds.npz 与 backtest.json 都没有）")
        if not (test_start <= actual["start"] and actual["end"] <= test_end):
            raise ValueError(
                f"{fold.name}: 实际窗 {actual['start']}~{actual['end']} 越出声明窗 "
                f"{test_start}~{test_end}")
        bench_declared = benchmark_window(index_dates, index_close, test_start, test_end)
        bench_actual = benchmark_window(index_dates, index_close, actual["start"], actual["end"])
        annual = float(primary["annualized_return"])
        annual_aligned = declared_aligned_annual(float(primary["total_return"]), bench_declared)
        row = {
            "fold": fold.name,
            "declared": {"start": test_start, "end": test_end},
            "actual": {**actual, "n_periods": int(actual["n_days"]) - 1,
                       "truncated_days": int(bench_declared["n_days"]) - int(actual["n_days"])},
            "total_return": float(primary["total_return"]),
            "annual": annual,
            "annual_aligned": annual_aligned,
            "annualized_return_engine": float(primary.get("annualized_return_engine", float("nan"))),
            "benchmark_declared": bench_declared,
            "benchmark_actual": bench_actual,
            "excess_declared": annual - bench_declared["annual"],
            "excess_align": annual_aligned - bench_declared["annual"],
            "excess_actual": annual - bench_actual["annual"],
            "sharpe": float(primary.get("sharpe", 0.0)),
            "max_drawdown": float(primary.get("max_drawdown", 0.0)),
            "turnover": float(primary.get("turnover", 0.0)),
            "peak_holdings": int(primary["peak_holdings"]),
        }
        rows.append(row)
    return rows


def _index_days(index_dates: Any, lo: str, hi: str) -> np.ndarray:
    dates = np.asarray(index_dates).astype("datetime64[D]")
    return np.unique(dates[(dates >= np.datetime64(lo)) & (dates <= np.datetime64(hi))])


def summarize_period(rows: list[dict], index_dates: Any, index_close: Any, *,
                     trading_days_per_year: int = STRATEGY_DAYS_PER_YEAR) -> dict:
    """把逐折行聚成全期两种口径（纯函数，不读文件）。"""
    if not rows:
        raise ValueError("无逐折行，无法汇总全期")
    ordered = sorted(rows, key=lambda row: row["actual"]["start"])
    strategy_growth = 1.0
    matched_bench_growth = 1.0
    matched_periods = 0
    for row in ordered:
        strategy_growth *= 1.0 + float(row["total_return"])
        matched_bench_growth *= 1.0 + float(row["benchmark_actual"]["cumulative"])
        matched_periods += int(row["actual"]["n_days"]) - 1

    gaps: list[dict] = []
    for prev, nxt in zip(ordered, ordered[1:]):
        lo, hi = prev["actual"]["end"], nxt["actual"]["start"]
        span = _index_days(index_dates, lo, hi)
        strict = span[(span > np.datetime64(lo)) & (span < np.datetime64(hi))]
        bench = benchmark_window(index_dates, index_close, lo, hi)
        gaps.append({"after": prev["fold"], "before": nxt["fold"], "from": lo, "to": hi,
                     "span_days": int(len(span)),
                     "n_gap_days": int(len(strict)),
                     "n_gap_intervals": int(bench["n_periods"]),
                     "benchmark_cumulative": float(bench["cumulative"]),
                     "benchmark_annual": float(bench["annual"])})
    gap_days_total = sum(item["n_gap_days"] for item in gaps)
    gap_intervals_total = sum(item["n_gap_intervals"] for item in gaps)

    span_start = ordered[0]["actual"]["start"]
    span_end = ordered[-1]["declared"]["end"]
    span_days = _index_days(index_dates, span_start, span_end)
    span_periods = int(len(span_days)) - 1
    cont_bench = benchmark_window(index_dates, index_close, span_start, span_end)
    actual_span_days = _index_days(index_dates, ordered[0]["actual"]["start"],
                                   ordered[-1]["actual"]["end"])

    # 首尾边界：连续跨度两端相对实际预测窗多出的指数收益（策略在这些日子无信号）。
    boundaries = {
        "head": benchmark_window(index_dates, index_close,
                                 ordered[0]["declared"]["start"], ordered[0]["actual"]["start"]),
        "tail": benchmark_window(index_dates, index_close,
                                 ordered[-1]["actual"]["end"], ordered[-1]["declared"]["end"]),
    }
    boundary_cumulative = ((1.0 + boundaries["head"]["cumulative"])
                           * (1.0 + boundaries["tail"]["cumulative"]) - 1.0)

    def _block(bench_growth: float, periods: int) -> dict:
        strategy_annual = annualized_from_total_return(
            strategy_growth - 1.0, periods, trading_days_per_year)
        bench_annual = annualized_from_total_return(
            bench_growth - 1.0, periods, trading_days_per_year)
        return {
            "periods": int(periods),
            "strategy_cumulative": float(strategy_growth - 1.0),
            "strategy_annual": float(strategy_annual),
            "benchmark_cumulative": float(bench_growth - 1.0),
            "benchmark_annual": float(bench_annual),
            "excess_annual": float(strategy_annual - bench_annual),
        }

    matched = _block(matched_bench_growth, matched_periods)
    continuous = _block(1.0 + float(cont_bench["cumulative"]), span_periods)
    return {
        "days_per_year": int(trading_days_per_year),
        "folds": [row["fold"] for row in ordered],
        "strategy_basis": "fold_nav_compounded_residual_valued_at_mark",
        "strategy_basis_note": (
            "逐折独立回测的账面 NAV 连乘：每折从 initial_capital 起算，期末余仓按 mark "
            "计价后进入下一折起点，等价于把余仓按市值零成本折成现金。**不是**连续账户，"
            "不能称可部署全期收益；连续账户见 walkforward_continuous.py"
        ),
        "matched": {
            **matched,
            "definition": "策略与基准都只用各折实际预测窗（空档两边都跳过）",
        },
        "continuous": {
            **continuous,
            "definition": ("基准连续持有指数（含空档）；策略用逐折账面 NAV 连乘、"
                           "空档按 0 收益（余仓按 mark 折现，非真实携带）"),
            "span": {"start": span_start, "end": span_end,
                     "n_days": int(len(span_days)), "n_periods": span_periods},
        },
        "strategy_actual_span": {"start": ordered[0]["actual"]["start"],
                                 "end": ordered[-1]["actual"]["end"],
                                 "n_days": int(len(actual_span_days)),
                                 "n_periods": int(len(actual_span_days)) - 1},
        "gaps": gaps,
        "gap_days_total": int(gap_days_total),
        "gap_intervals_total": int(gap_intervals_total),
        "gap_benchmark_cumulative": float(np.prod(
            [1.0 + item["benchmark_cumulative"] for item in gaps]) - 1.0) if gaps else 0.0,
        "boundaries": boundaries,
        "boundary_benchmark_cumulative": float(boundary_cumulative),
        # 对账：matched 基准 × 空档 × 首尾边界 = 连续持有基准（应逐位相等）。
        "decomposition_residual": float(
            matched_bench_growth * (1.0 + float(np.prod(
                [1.0 + item["benchmark_cumulative"] for item in gaps]) - 1.0) if gaps else 1.0)
            * (1.0 + boundary_cumulative) - (1.0 + float(cont_bench["cumulative"]))),
    }


def period_summary(root: str | Path, *, mode: str = "target", index_dir: str | None = None,
                   trading_days_per_year: int = STRATEGY_DAYS_PER_YEAR) -> dict:
    resolved_root = Path(root)
    resolved_index_dir = index_dir or (
        DEFAULT_INDEX_DIR_WIN if sys.platform == "win32" else DEFAULT_INDEX_DIR_POSIX)
    index_dates, index_close = load_index(resolved_index_dir, DEFAULT_BENCHMARK)
    rows = fold_rows(resolved_root, mode=mode, index_dates=index_dates, index_close=index_close)
    summary = summarize_period(rows, index_dates, index_close,
                               trading_days_per_year=trading_days_per_year)
    missing = [name for name in ACCEPTANCE_FOLD_NAMES
               if name not in {row["fold"] for row in rows}]
    return {"out_root": str(resolved_root), "mode": mode, "index": DEFAULT_BENCHMARK,
            "missing_folds": missing, "per_fold": rows, "period": summary}


def _print_report(payload: dict, mode: str) -> None:
    rows = payload["per_fold"]
    print("\n" + "=" * 130)
    print(f"[{mode}] 逐折主参数：策略 vs 声明窗/实际窗基准（年化 {payload['period']['days_per_year']} 天口径）")
    header = (f"{'折':<4} {'策略年化':>9} {'策略(声明期数)':>13} {'基准声明':>9} {'超额声明':>9} "
              f"{'超额对齐':>9} {'基准实际':>9} {'超额实际':>9} {'peak':>5} {'实际天':>6} {'截断天':>6}")
    print(header)
    print("-" * len(header))
    for row in rows:
        print(f"{row['fold']:<4} {row['annual']:>+9.4f} {row['annual_aligned']:>+13.4f} "
              f"{row['benchmark_declared']['annual']:>+9.4f} {row['excess_declared']:>+9.4f} "
              f"{row['excess_align']:>+9.4f} "
              f"{row['benchmark_actual']['annual']:>+9.4f} {row['excess_actual']:>+9.4f} "
              f"{row['peak_holdings']:>5} {row['actual']['n_days']:>6} "
              f"{row['actual']['truncated_days']:>6}")

    period = payload["period"]
    print("\n折间空档（基准在这些天里继续涨跌，逐折账面连乘按 0 收益处理，"
          "非真实携带持仓）：")
    for gap in period["gaps"]:
        print(f"  {gap['after']}→{gap['before']} {gap['from']}~{gap['to']} "
              f"{gap['n_gap_days']:>2} 天  指数 {gap['benchmark_cumulative']:+.2%}")
    print(f"  空档合计 {period['gap_days_total']} 个交易日"
          f"（{period['gap_intervals_total']} 个收益区间），"
          f"指数累计 {period['gap_benchmark_cumulative']:+.2%}")
    head, tail = period["boundaries"]["head"], period["boundaries"]["tail"]
    print(f"  首尾边界：头 {head['start']}~{head['end']} {head['n_days']} 天 "
          f"{head['cumulative']:+.2%}；尾 {tail['start']}~{tail['end']} {tail['n_days']} 天 "
          f"{tail['cumulative']:+.2%}（合计 {period['boundary_benchmark_cumulative']:+.2%}）")
    print(f"  对账残差（matched×空档×首尾 − 连续持有）: "
          f"{period['decomposition_residual']:+.3e}")

    for name in ("matched", "continuous"):
        block = period[name]
        print(f"\n全期 {name}（{block['definition']}）：")
        print(f"  收益区间数={block['periods']}  "
              f"策略累计 {block['strategy_cumulative']:+.2%} "
              f"年化 {block['strategy_annual']:+.2%} | "
              f"基准累计 {block['benchmark_cumulative']:+.2%} "
              f"年化 {block['benchmark_annual']:+.2%} | "
              f"超额 {block['excess_annual']:+.2%}")
    span = period["continuous"]["span"]
    print(f"\n连续观察跨度 {span['start']}~{span['end']}：{span['n_days']} 个交易日"
          f"（{span['n_periods']} 个收益区间，按 242 天/年 ≈ "
          f"{span['n_periods'] / period['days_per_year']:.2f} 年）")
    actual_span = period["strategy_actual_span"]
    print(f"策略实际窗首尾 {actual_span['start']}~{actual_span['end']}："
          f"{actual_span['n_days']} 个交易日（{actual_span['n_periods']} 个收益区间）")


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="滚动验证全期汇总（matched / continuous 两口径）")
    p.add_argument("--out-root", default="logs/walkforward", help="backtest.json 根目录")
    p.add_argument("--mode", default="target", choices=("target", "rolling"),
                   help="主参数族：target 100/500 或 rolling topn=10")
    p.add_argument("--index-dir", default=None, help="指数日线目录")
    p.add_argument("--out", default=None, help="JSON 输出路径（默认 out-root/period_summary.json）")
    return p


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    payload = period_summary(args.out_root, mode=args.mode, index_dir=args.index_dir)
    if payload["missing_folds"]:
        print(f"注意：验收折仅 {len(payload['per_fold'])}/{len(ACCEPTANCE_FOLD_NAMES)} 就位"
              f"（缺 {payload['missing_folds']}），下列全期数字不完整")
    _print_report(payload, args.mode)
    out_path = Path(args.out) if args.out else Path(args.out_root) / "period_summary.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n全期汇总已保存: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
