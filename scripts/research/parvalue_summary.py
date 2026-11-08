"""PV（面值退市风险过滤）八折汇总。

只读 ``logs/parvalue_v2/F*.json`` + 冻结 D0 基线 ``backtest.json``，写
``logs/parvalue_v2/summary.json`` 与 ``matrix.csv``。

四组：raw / PV_allow（主口径 A）/ PV_deny（主口径 B）/ PV_ownrows_allow（窗口敏感性）。

晋级判定**不在此处自动宣布通过**：只输出与 D0 同口径的比较量（累计收益、
同窗累计超额、联合通过折数、最差折、被拦截买入），结论留给报告逐条对齐。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

BT = Path("logs/walkforward_d0_fullcalendar_bt")
FOLDS = [f"F{i}" for i in range(1, 9)]
GROUPS = ["raw", "PV_allow", "PV_deny", "PV_ownrows_allow"]
DAYS_PER_YEAR = 242


def ann_from(ret: float, periods: int) -> float:
    if periods <= 0:
        return float("nan")
    base = 1.0 + ret
    if base <= 0:
        return -1.0
    return base ** (DAYS_PER_YEAR / periods) - 1.0


def load_folds(src: Path) -> dict:
    out = {}
    for fold in FOLDS:
        p = src / f"{fold}.json"
        if p.is_file():
            out[fold] = json.loads(p.read_text(encoding="utf-8"))
    return out


def benchmark_declared(fold: str) -> tuple[float, int]:
    d = json.loads((BT / fold / "backtest.json").read_text(encoding="utf-8"))
    return (float(d["benchmark"]["declared"]["cumulative"]),
            int(d["primary"]["target"]["periods"]))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="logs/parvalue_v2")
    args = ap.parse_args()
    src = Path(args.src)

    folds = load_folds(src)
    if not folds:
        raise SystemExit(f"没有找到 PV 结果: {src}")

    rows = []
    for fold, payload in folds.items():
        bench_cum, periods = benchmark_declared(fold)
        bench_ann = ann_from(bench_cum, periods)
        for group in GROUPS:
            g = payload.get("groups", {}).get(group)
            if g is None:
                continue
            ret = float(g["total_return"])
            ann = ann_from(ret, periods)
            rows.append({
                "fold": fold, "group": group, "periods": periods,
                "total_return": ret, "annual": ann,
                "benchmark_declared_cumulative": bench_cum,
                "benchmark_annual": bench_ann,
                "cumulative_excess_pp": (ret - bench_cum) * 100.0,
                "annual_excess_pp": (ann - bench_ann) * 100.0,
                "joint_pass": bool(ret > 0.0 and ret > bench_cum),
                "turnover": float(g["turnover_engine"]),
                "cash_pct": float(g["cash_pct_mean"]),
                "stale_pct_end": float(g["stale_pct_end"]),
                "peak_occupancy": int(g["peak_occupancy"]),
                "buy_filled": int(g["buy_filled"]),
                "sell_filled": int(g["sell_filled"]),
                "fees_main": float(g["fees_main"]),
                "slippage_main": float(g["slippage_main"]),
                "nav_end": float(g["nav_end"]),
            })
        payload.setdefault("_bench", {})["benchmark_declared_cumulative"] = bench_cum
        payload["_bench"]["periods"] = periods

    frame = pd.DataFrame(rows)
    frame.to_csv(src / "matrix.csv", index=False, encoding="utf-8")

    summary: dict = {"src": str(src), "folds": list(folds), "groups": {}}
    for group in GROUPS:
        sub = frame[frame["group"] == group]
        if sub.empty:
            continue
        blocked = []
        for fold, payload in folds.items():
            blocked.extend(payload.get("blocked_buys", {}).get(group, []) or [])
        summary["groups"][group] = {
            "n_folds": int(len(sub)),
            "joint_pass_folds": int(sub["joint_pass"].sum()),
            "mean_total_return": float(sub["total_return"].mean()),
            "mean_cumulative_excess_pp": float(sub["cumulative_excess_pp"].mean()),
            "median_cumulative_excess_pp": float(sub["cumulative_excess_pp"].median()),
            "worst_fold": str(sub.loc[sub["total_return"].idxmin(), "fold"]),
            "worst_fold_return": float(sub["total_return"].min()),
            "best_fold": str(sub.loc[sub["total_return"].idxmax(), "fold"]),
            "best_fold_return": float(sub["total_return"].max()),
            "n_folds_positive_excess": int((sub["cumulative_excess_pp"] > 0).sum()),
            "buy_filled_total": int(sub["buy_filled"].sum()),
            "fees_main_total": float(sub["fees_main"].sum()),
            "slippage_main_total": float(sub["slippage_main"].sum()),
            "blocked_buy_count": len(blocked),
            "blocked_buys": blocked,
        }

    if "raw" in summary["groups"]:
        base = summary["groups"]["raw"]
        for group, stats in summary["groups"].items():
            if group == "raw":
                continue
            stats["delta_vs_raw"] = {
                "joint_pass_folds": (stats["joint_pass_folds"]
                                     - base["joint_pass_folds"]),
                "mean_cumulative_excess_pp": (stats["mean_cumulative_excess_pp"]
                                              - base["mean_cumulative_excess_pp"]),
                "worst_fold_return": (stats["worst_fold_return"]
                                      - base["worst_fold_return"]),
                "buy_filled_total": stats["buy_filled_total"] - base["buy_filled_total"],
                "fees_main_total": stats["fees_main_total"] - base["fees_main_total"],
            }

    (src / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
