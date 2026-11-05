"""分批策略族全网格扫描（预注册 §8）。

吃 ``preds.npz``（4 键 exp_ret/true_ret/dates/codes）+ 折 test 窗，跑 §8.2 冻结网格
（16 个分批策略 + 3 个外部对照 + 1 个退化对照 = 20 行），逐日复核实际持仓峰值，
落盘 ``logs/walkforward/{fold}/staged_backtest.json``（结构与 ``backtest.json`` 对齐，
多一个 ``staged`` 段）。

为什么另立脚本而不复用 ``run_staged_window``：staged 链路只吃冻结信号 Parquet
（``trading_date/instrument_id/exp_ret/status/buy_eligible`` + 文件 SHA pin），且
``staged_allocation`` / ``staged_order_strategy`` 等 14 个文件被
``w1_prefix/prefix_attestor`` 源码 SHA pin 覆盖（故意保留的红项）。本脚本改用
``BatchedOrderStrategy`` + core 订单引擎，零改动既有语义。

用法：
  uv run --project . python -m scripts.research.staged_policy_sweep --fold F1
  uv run --project . python -m scripts.research.staged_policy_sweep --fold F1 --only A_N3_k3_equal
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Sequence
from datetime import date, datetime
from pathlib import Path
from typing import Any

import numpy as np
from backtest_core.contracts.config import CostConfig, ExecutionConfig, PortfolioConfig
from backtest_core.engine import run_account_backtest_from_orders
from backtest_core.evaluation import evaluate_account

from backtest.cnn_adapter.batched_order_strategy import (
    MAX_HOLDINGS,
    BatchedOrderStrategy,
    BatchedPolicy,
    holdings_violations,
    peak_holdings,
)
from backtest.cnn_adapter.historical_costs import build_cost_resolver
from backtest.cnn_adapter.market import CnnMarketDataProvider
from backtest.cnn_adapter.predictions import PREDICTED_HORIZON, CnnPredictionAdapter
from backtest.cnn_adapter.runner import run_cnn_backtest
from backtest.engine import benchmark_index_nav, nav_metrics
from config.defaults import DEFAULT_PARQUET
from scripts.research.neighborhood_validation import (
    COMMISSION,
    INITIAL_CAPITAL,
    backtest,
    fee_kwargs,
    load_index,
    slice_window,
)
from scripts.research.walkforward_eval import (
    DEFAULT_BENCHMARK,
    PRIMARY_TARGET,
    PRIMARY_TOPN,
    STRATEGY_DAYS_PER_YEAR,
    annualized_from_nav,
    verify_labels_horizon,
)
from scripts.research.walkforward_folds import get_fold

__all__ = ["build_grid", "run_staged_fold", "run_strategy", "summarize_fold"]

DEFAULT_INDEX_DIR_WIN = "Z:/prd/kline_index/day"
DEFAULT_INDEX_DIR_POSIX = "data/test/kline_index/day"
# 预注册 §8.2：主参数事后只读，不得因 test 数字调整。
PRIMARY_STAGED = "A_N3_k3_equal"


def build_grid() -> tuple[BatchedPolicy, ...]:
    """§8.2 冻结网格（A 档 12 + B 档 3 + C 档 1）。"""
    rows: list[BatchedPolicy] = []
    for tranches in (2, 3):
        for interval in (1, 3):
            for weight in ("equal", "front", "back"):
                rows.append(BatchedPolicy(
                    name=f"A_N{tranches}_k{interval}_{weight}",
                    tranches=tranches, interval=interval, weight_mode=weight))
    rows.append(BatchedPolicy(name="B_continuity", tranches=3, interval=3, continuity=True))
    rows.append(BatchedPolicy(name="B_exit2", tranches=3, interval=3, exit_tranches=2))
    rows.append(BatchedPolicy(name="B_exit_rank10", tranches=3, interval=3, exit_rank=10))
    rows.append(BatchedPolicy(name="C_batch1_n1", tranches=1))
    return tuple(rows)


def _adapter(preds: dict, fold_name: str) -> CnnPredictionAdapter:
    return CnnPredictionAdapter(
        preds, model_name="cnn_transformer",
        checkpoint=f"logs/walkforward/{fold_name}/run_s42/best_model.pth",
        bins_version="BINS52_v1", eval_script_version="walkforward_eval@v1")


def _cost() -> CostConfig:
    """券商佣金假设（买卖万2 / 最低佣金 5）；印花税/过户费由执行日 resolver 逐笔解析。"""
    return CostConfig(
        commission_rate_buy=COMMISSION["commission_rate_buy"],
        commission_rate_sell=COMMISSION["commission_rate_sell"],
        min_commission=COMMISSION["min_commission"],
    )


def _to_dates(days: Sequence[Any]) -> tuple[date, ...]:
    """numpy datetime64 / date 混合序列统一成 calendar ``date``。

    core 的 ``ensure_calendar_date`` 显式拒绝 ``np.datetime64``（``type(x) is date`` 检查），
    而 ``slice_window`` 返回的 ``np.unique`` 结果是 datetime64。
    """
    converted = {_as_date(day) for day in days}
    return tuple(sorted(converted))


def _as_date(day: Any) -> date:
    """单个日期规整：``np.datetime64`` 走 astype(object)，``datetime`` 取 .date()。"""
    if type(day) is date:
        return day
    if isinstance(day, np.datetime64):
        return np.datetime64(day, "D").astype(object)
    if isinstance(day, datetime):
        return day.date()
    return day


def run_strategy(preds: dict, fold_name: str, policy: BatchedPolicy, *,
                 parquet: str = DEFAULT_PARQUET,
                 days: Sequence[date] | None = None,
                 market: CnnMarketDataProvider | None = None) -> dict[str, Any]:
    """单策略单折：core 订单引擎跑完整窗 + 逐日持仓复核。"""
    adapter = _adapter(preds, fold_name)
    signal_days = (_to_dates(days) if days is not None
                   else tuple(adapter.available_dates))
    provider = market if market is not None else CnnMarketDataProvider(parquet)
    strategy = BatchedOrderStrategy(adapter, policy)
    cost = _cost()
    started = time.perf_counter()
    result = run_account_backtest_from_orders(
        dates=signal_days, execution_calendar=signal_days, signal_dates=signal_days,
        strategy=strategy, market=provider,
        execution_config=ExecutionConfig(final_liquidation="force"),
        portfolio_config=PortfolioConfig(top_n=policy.max_holdings, lot_size=policy.lot_size),
        cost_config=cost, cost_config_resolver=build_cost_resolver(commission=cost),
        run_id=f"staged_{fold_name}_{policy.name}",
        model_id="cnn_transformer", initial_capital=INITIAL_CAPITAL,
    )
    filled = tuple(event.amount for event in result.trades)
    evaluation = evaluate_account(result.account_snapshots, result.methodology,
                                  initial_capital=INITIAL_CAPITAL, trade_amounts=filled)
    peak = peak_holdings(result.account_snapshots)
    violations = holdings_violations(result.account_snapshots)
    return {
        "policy": policy.as_dict(),
        "annualized_return": float(evaluation.get("annualized_return", 0.0)),
        "sharpe": float(evaluation.get("sharpe", 0.0)),
        "max_drawdown": float(evaluation.get("max_drawdown", 0.0)),
        "turnover": float(evaluation.get("turnover", 0.0)),
        "peak_holdings": peak,
        "holdings_violation": bool(violations),
        "holdings_violation_dates": violations,
        "trade_count": len(result.trades),
        "counters": strategy.counters,
        "elapsed_seconds": round(time.perf_counter() - started, 2),
    }


def _reference_peak_holdings(cache: dict, parquet: str, **kwargs: Any) -> int:
    """对照组同样从逐日快照复核峰值持仓（口径与分批族一致，不引用 target 的常数）。"""
    outcome = run_cnn_backtest(pred_cache=cache, parquet_path=parquet,
                               initial_capital=INITIAL_CAPITAL, **fee_kwargs(), **kwargs)
    return peak_holdings(outcome.result.account_snapshots)


def _horizon_status(fold_dir: Path, npz: Path, verify: bool) -> dict[str, Any]:
    """确定本次使用的 horizon 自证口径（不重复跑整套 dataset 重建）。

    ``walkforward_eval`` 已把 ``label_mode`` 与 ``verified_horizon`` 写进
    ``preds_meta.json``；此处沿用该记录，只有缺失且 checkpoint 在场时才重跑自证。
    """
    meta_path = npz.parent / "preds_meta.json"
    meta: dict[str, Any] = {}
    if meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    label_mode = str(meta.get("label_mode", "absolute"))
    verified = (bool(meta.get("verified"))
                and meta.get("verified_horizon") == PREDICTED_HORIZON)
    if verify and not verified:
        checkpoint = Path(str(meta.get("checkpoint")
                               or fold_dir / "run_s42" / "best_model.pth"))
        if checkpoint.is_file():
            verify_labels_horizon(str(npz), str(checkpoint), get_fold(fold_dir.name),
                                  parquet=DEFAULT_PARQUET)
            verified = True
        else:
            print(f"[{fold_dir.name}] 缺 checkpoint，跳过 horizon 自证（结果标 UNVERIFIED）")
    if verified:
        print(f"[{fold_dir.name}] horizon 自证沿用 preds_meta.json"
              f"（label_mode={label_mode}, H={PREDICTED_HORIZON}）")
    return {"label_mode": label_mode, "verified": verified}


def run_staged_fold(fold_name: str, *, parquet: str = DEFAULT_PARQUET,
                    out_root: str = "logs/walkforward",
                    preds_path: str | None = None, index_dir: str | None = None,
                    only: str | None = None,
                    verify_horizon: bool = True) -> Path:
    """在 fold 的 test 窗跑 §8.2 全网格（含 3 个外部对照）并落盘。"""
    fold = get_fold(fold_name)
    fold_dir = Path(out_root) / fold.name
    npz = Path(preds_path) if preds_path else fold_dir / "preds.npz"
    if not npz.is_file():
        raise FileNotFoundError(f"预测缓存不存在: {npz}（先跑 walkforward_eval 导出）")
    horizon_status = _horizon_status(fold_dir, npz, verify_horizon)

    from backtest.cnn_adapter.cache import load_prediction_cache

    arrays = load_prediction_cache(str(npz))
    if arrays.get("true_ret") is None:
        raise ValueError(f"{npz} 缺 true_ret（历史缓存），无法按 §8 口径评估")
    if not horizon_status["verified"]:
        print(f"[{fold.name}] 警告：horizon 未经自证，本次结果标 UNVERIFIED")
    preds = {"exp_ret": np.asarray(arrays["exp_ret"], dtype=np.float64),
             "true_ret": np.asarray(arrays["true_ret"], dtype=np.float64),
             "dates": arrays["dates"], "codes": arrays["codes"]}
    cache, days = slice_window(preds, fold.test_start, fold.test_end)
    if len(days) < 10:
        raise ValueError(f"{fold.name}: test 窗只有 {len(days)} 个交易日，无法回测")

    resolved_index_dir = index_dir or (
        DEFAULT_INDEX_DIR_WIN if sys.platform == "win32" else DEFAULT_INDEX_DIR_POSIX)
    index_dates, index_close = load_index(resolved_index_dir, DEFAULT_BENCHMARK)
    bench_nav = benchmark_index_nav(index_dates, index_close, days)
    bench_annual = annualized_from_nav(bench_nav)
    bench_annual_252 = float(nav_metrics(bench_nav)["annual"])
    print(f"\n[{fold.name}] test 窗 {fold.test_start}~{fold.test_end} ({len(days)} 天) "
          f"基准 {DEFAULT_BENCHMARK} annual={bench_annual:+.4f}"
          f"（{STRATEGY_DAYS_PER_YEAR} 天口径）")

    policies = build_grid()
    if only:
        policies = tuple(p for p in policies if p.name == only)
        if not policies:
            raise ValueError(f"--only {only!r} 不在 §8.2 网格内")
    provider = CnnMarketDataProvider(parquet)

    rows: list[dict] = []
    for policy in policies:
        row = run_strategy(preds, fold.name, policy, parquet=parquet,
                           days=days, market=provider)
        row["excess"] = row["annualized_return"] - bench_annual
        row["benchmark_annual"] = bench_annual
        row["staged"] = True
        rows.append(row)
        flag = "  ⇐ 持仓超限" if row["holdings_violation"] else ""
        print(f"  {policy.name:<20} annual={row['annualized_return']:+.4f} "
              f"超额={row['excess']:+.4f} peak={row['peak_holdings']:>2} "
              f"trades={row['trade_count']:>4} ({row['elapsed_seconds']}s){flag}")

    reference_rows: list[dict] = []
    for label, kwargs in (
        ("target_100_500", {"mode": "target", "target_size": PRIMARY_TARGET[0],
                            "sell_buffer": PRIMARY_TARGET[1]}),
        ("target_100_0", {"mode": "target", "target_size": PRIMARY_TARGET[0], "sell_buffer": 0}),
        ("rolling_topn10", {"mode": "rolling", "top_n": PRIMARY_TOPN}),
    ):
        metrics = backtest(cache, parquet, **kwargs)
        annual = float(metrics.get("annualized_return", 0.0))
        # 对照组的持仓峰值必须实测而非默认值，否则 §8.4 第 11 条并列报告不成立。
        reference_rows.append({
            "name": label, **{k: v for k, v in kwargs.items()},
            "annualized_return": annual,
            "sharpe": float(metrics.get("sharpe", 0.0)),
            "max_drawdown": float(metrics.get("max_drawdown", 0.0)),
            "turnover": float(metrics.get("turnover", 0.0)),
            "benchmark_annual": bench_annual,
            "excess": annual - bench_annual,
            "peak_holdings": _reference_peak_holdings(cache, parquet, **kwargs),
            "holdings_violation": None,
            "staged": False,
        })
        row = reference_rows[-1]
        row["holdings_violation"] = bool(row["peak_holdings"] > MAX_HOLDINGS)
        print(f"  {label:<20} annual={annual:+.4f} 超额={row['excess']:+.4f} "
              f"peak={row['peak_holdings']}")

    payload = {
        "fold": fold.as_dict(),
        "preds": str(npz),
        "horizon_verification": horizon_status,
        "test_days": int(len(days)),
        "benchmark": {"index": DEFAULT_BENCHMARK, "annual": bench_annual,
                      "annual_252_basis": bench_annual_252,
                      "days_per_year": STRATEGY_DAYS_PER_YEAR, "nav_points": int(len(bench_nav))},
        "prereg": {"section": "docs/research/walkforward_prereg_20261101.md §8",
                   "primary": PRIMARY_STAGED, "max_holdings": MAX_HOLDINGS},
        "staged": {"grid": rows, "reference": reference_rows},
        "primary": _primary_entry(rows, reference_rows),
        "criteria": _fold_criteria(rows, reference_rows, bench_annual),
    }
    out_path = fold_dir / "staged_backtest.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[{fold.name}] 分批结果已保存: {out_path}")
    return out_path


def _primary_entry(rows: list[dict], reference_rows: list[dict]) -> dict[str, Any]:
    found = next((row for row in rows if row["policy"]["name"] == PRIMARY_STAGED), None)
    return {"staged": found, "reference": reference_rows}


def _fold_criteria(rows: list[dict], reference_rows: list[dict],
                   bench_annual: float) -> dict[str, Any]:
    """§5.1 三条 + §8.4 第 11–12 条（逐策略逐折）。"""
    def judge(row: dict) -> dict[str, bool]:
        annual = float(row["annualized_return"])
        excess = annual - bench_annual
        peak = int(row.get("peak_holdings", MAX_HOLDINGS))
        return {"c1_return_nonneg": annual >= 0.0, "c2_excess_positive": excess > 0.0,
                "c3_holdings_le_10": peak <= MAX_HOLDINGS and not row.get("holdings_violation", False)}

    per_policy = {}
    for row in rows:
        checks = judge(row)
        per_policy[row["policy"]["name"]] = {**checks, "pass": all(checks.values())}
    per_reference = {}
    for row in reference_rows:
        checks = judge(row)
        per_reference[row["name"]] = {**checks, "pass": all(checks.values())}
    return {"per_policy": per_policy, "per_reference": per_reference,
            "c11_reference_reported": bool(reference_rows),
            "c12_strict_return_gate": "任何折 annualized_return < 0 即 FAIL，不因 excess>0 放宽"}


def summarize_fold(payloads: dict[str, dict]) -> dict[str, Any]:
    """§8.4 第 13 条：主参数一阶邻域（N2k3equal / N3k1equal）逐折符号与极差。

    邻域行缺失时该折标 ``complete=False`` 并按「未满足」计入，不因缺行自证通过。
    """
    primary = PRIMARY_STAGED
    neighbors = ("A_N2_k3_equal", "A_N3_k1_equal")
    per_fold: dict[str, Any] = {}
    for fold_name, payload in payloads.items():
        rows = {row["policy"]["name"]: row for row in payload["staged"]["grid"]}
        primary_row = rows.get(primary)
        if primary_row is None:
            continue
        neighbor_rows = [rows[name] for name in neighbors if name in rows]
        complete = len(neighbor_rows) == len(neighbors)
        excesses = [primary_row["excess"]] + [row["excess"] for row in neighbor_rows]
        per_fold[fold_name] = {
            "complete": complete,
            "primary_excess": primary_row["excess"],
            "neighbor_excess": {row["policy"]["name"]: row["excess"] for row in neighbor_rows},
            "all_same_sign": complete and (
                all(value > 0.0 for value in excesses) or all(value <= 0.0 for value in excesses)),
            "excess_range": float(max(excesses) - min(excesses)) if complete else float("nan"),
        }
    return {
        "primary": primary, "neighbors": list(neighbors), "per_fold": per_fold,
        "c13_all_folds_same_sign": bool(per_fold) and all(
            v["all_same_sign"] for v in per_fold.values()),
        "c13_max_excess_range": max(
            (v["excess_range"] for v in per_fold.values() if v["complete"]),
            default=float("nan")),
        "c13_incomplete_folds": [name for name, v in per_fold.items() if not v["complete"]],
    }


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="分批策略族全网格扫描（预注册 §8）")
    p.add_argument("--fold", default=None, help="折名，如 F1（--summary 时可省略）")
    p.add_argument("--summary", action="store_true", help="汇总全部折的 §8.4 第 13 条")
    p.add_argument("--parquet", default=DEFAULT_PARQUET)
    p.add_argument("--out-root", default="logs/walkforward")
    p.add_argument("--preds", default=None)
    p.add_argument("--index-dir", default=None)
    p.add_argument("--only", default=None, help="只跑一个策略名（调试用）")
    p.add_argument("--no-verify-horizon", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.summary:
        return _print_summary(args.out_root)
    if not args.fold:
        raise SystemExit("需要 --fold（或 --summary）")
    run_staged_fold(args.fold, parquet=args.parquet, out_root=args.out_root,
                    preds_path=args.preds, index_dir=args.index_dir, only=args.only,
                    verify_horizon=not args.no_verify_horizon)
    return 0


def _print_summary(out_root: str) -> int:
    """只汇总已完成折；缺折如实列出，不插值也不宣布通过。"""
    from scripts.research.walkforward_folds import ACCEPTANCE_FOLD_NAMES

    root = Path(out_root)
    payloads: dict[str, dict] = {}
    for name in ACCEPTANCE_FOLD_NAMES:
        path = root / name / "staged_backtest.json"
        if path.is_file():
            payloads[name] = json.loads(path.read_text(encoding="utf-8"))
    if not payloads:
        raise FileNotFoundError(f"{root} 下没有任何验收折 staged_backtest.json")
    summary = summarize_fold(payloads)
    summary["folds_present"] = list(payloads)
    summary["missing_folds"] = [name for name in ACCEPTANCE_FOLD_NAMES if name not in payloads]
    (root / "staged_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n§8.4 第 13 条（主参数 {summary['primary']} 邻域 {summary['neighbors']}）")
    for fold_name, item in sorted(summary["per_fold"].items()):
        print(f"  {fold_name}: 主={item['primary_excess']:+.4f} 邻域={item['neighbor_excess']} "
              f"同号={item['all_same_sign']} 极差={item['excess_range']:.4f}")
    print(f"  全折同号={summary['c13_all_folds_same_sign']} "
          f"最大极差={summary['c13_max_excess_range']:.4f}")
    if summary["missing_folds"]:
        print(f"  缺折（不参与结论）: {summary['missing_folds']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
