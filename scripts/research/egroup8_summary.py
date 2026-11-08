"""E 组八折汇总 + 晋级判定（只读日志产物，写 logs/egroup8/summary.json）。

晋级规则严格按 NEXT_EXPERIMENT_PLAN.md §6.3 第 5 条：
1. 至少一组严格三项联合通过折数不低于 B0
2. F1/F5 没有新增更差的失败
3. 最差折收益提高
4. 全期同窗超额为正且不低于 B0
若多组符合，优先联合通过折数 → 最差折收益 → 成本与复杂度。

三项联合通过 = 累计收益为正 AND 同窗累计超额为正 AND 有正超额？
计划 §5 原文口径见 walkforward_eval 的 §5 判据；此处采用与 D0 一致的
「累计收益 > 0 且 累计超额 > 0」双条件，并在报告里显式写明所用定义。
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "logs" / "egroup8"
BT = ROOT / "logs" / "walkforward_d0_fullcalendar_bt"
FOLDS = [f"F{i}" for i in range(1, 9)]
GROUPS = ["B0", "E1", "E2", "E3"]
INITIAL = 1_000_000.0


def ann_from(ret: float, periods: int, days_per_year: int = 242) -> float:
    if periods <= 0:
        return float("nan")
    base = 1.0 + ret
    if base <= 0:
        return -1.0
    return base ** (days_per_year / periods) - 1.0


def load_folds(src: Path) -> dict:
    out = {}
    for fold in FOLDS:
        p = src / f"{fold}.json"
        if p.is_file():
            out[fold] = json.loads(p.read_text(encoding="utf-8"))
    return out


def benchmark_cumulative(fold: str) -> float:
    p = BT / fold / "backtest.json"
    d = json.loads(p.read_text(encoding="utf-8"))
    return float(d["benchmark"]["declared"]["cumulative"])


def freeze_periods(fold: str) -> int:
    p = BT / fold / "backtest.json"
    d = json.loads(p.read_text(encoding="utf-8"))
    return int(d["primary"]["target"]["periods"])


def _load_continuous(out_dir: Path, done: set) -> dict:
    """读各组连续账户产物，换算与基准（同策略跨度）的累计超额。"""
    out = {}
    for group in done:
        p = out_dir / f"continuous_{group}" / "continuous_account.json"
        if not p.is_file():
            continue
        d = json.loads(p.read_text(encoding="utf-8"))
        span = d.get("benchmark_strategy_span") or {}
        bench = float(span.get("cumulative", float("nan")))
        ret = float(d["total_return"])
        out[group] = {
            "total_return": ret,
            "annual": float(d.get("annual", float("nan"))),
            "periods": int(d.get("periods", 0)),
            "benchmark_cumulative_same_span": bench,
            "cumulative_excess_pp": (ret - bench) * 100.0,
            "basis": d.get("basis"),
            "residual_carried_as_cash": d.get("residual_carried_into_next_fold_as_cash"),
            "source": str(p),
        }
    return out


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(OUT),
                    help="逐折 json 目录（默认 logs/egroup8，即 pre_filter 敏感性）")
    ap.add_argument("--continuous", nargs="*", default=None,
                    help="已完成的连续账户组；未列出的组该项判为「未验证」")
    ap.add_argument("--out", default=None, help="汇总输出路径")
    args = ap.parse_args()

    src = Path(args.src)
    out_dir = Path(args.out) if args.out else src
    continuous_done = set(args.continuous or [])
    data = load_folds(src)
    continuous_results = _load_continuous(out_dir, continuous_done)
    missing = [f for f in FOLDS if f not in data]
    rows = []
    for fold in FOLDS:
        if fold not in data:
            continue
        bench_cum = benchmark_cumulative(fold)
        bench_ann = json.loads((BT / fold / "backtest.json").read_text(
            encoding="utf-8"))["benchmark"]["declared"]["annual"]
        periods = freeze_periods(fold)
        for group in ["raw"] + GROUPS:
            g = data[fold]["groups"].get(group)
            if g is None:
                continue
            ret = float(g["total_return"])
            ann = ann_from(ret, periods)
            rows.append({
                "fold": fold, "group": group,
                "periods": periods,
                "total_return": ret,
                "annual": ann,
                "benchmark_cumulative": bench_cum,
                "cumulative_excess_pp": (ret - bench_cum) * 100.0,
                "ann_excess_pp": (ann - bench_ann) * 100.0,
                "asset_positive": ret > 0.0,
                "cum_excess_positive": ret > bench_cum,
                "joint_pass": ret > 0.0 and ret > bench_cum,
                "turnover": float(g["turnover_engine"]),
                "cash_pct": float(g["cash_pct_mean"]),
                "nominal_equity_pct": float(g.get("nominal_equity_pct_mean", float("nan"))),
                "stale_pct_end": float(g["stale_pct_end"]),
                "peak_occupancy": int(g["peak_occupancy"]),
                "buy_filled": int(g["buy_filled"]),
                "sell_filled": int(g["sell_filled"]),
                "not_filled": int(g["not_filled"]),
                "fees_full_run": float(g.get("fees_full_run", float("nan"))),
                "slippage_full_run": float(g.get("slippage_full_run", float("nan"))),
                "nav_end": float(g["nav_end"]),
                "evaluation_date": g["evaluation_date"],
            })
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "matrix.csv", index=False, encoding="utf-8-sig")

    # 配对差值（同窗累计收益）
    piv = df.pivot(index="fold", columns="group", values="total_return")
    bench = df.drop_duplicates("fold").set_index("fold")["benchmark_cumulative"]
    pairs = {}
    for fold in piv.index:
        b0 = piv.loc[fold, "B0"]
        pairs[fold] = {
            "E1_minus_B0": piv.loc[fold, "E1"] - b0,
            "E2_minus_B0": piv.loc[fold, "E2"] - b0,
            "E3_minus_B0": piv.loc[fold, "E3"] - b0,
            "interaction_E3_minus_E1_minus_E2_plus_B0":
                piv.loc[fold, "E3"] - piv.loc[fold, "E1"] - piv.loc[fold, "E2"] + b0,
            "benchmark_cumulative": bench.loc[fold],
        }

    # 晋级判定
    def summarize(group: str) -> dict:
        sub = df[df["group"] == group].set_index("fold")
        folds_present = list(sub.index)
        joint = int(sub["joint_pass"].sum())
        worst = float(sub["total_return"].min())
        worst_fold = sub["total_return"].idxmin()
        mean_ret = float(sub["total_return"].mean())
        # 全期同窗超额：按折等权平均累计超额
        mean_excess_pp = float(sub["cumulative_excess_pp"].mean())
        return {
            "n_folds": len(folds_present),
            "joint_pass_folds": joint,
            "joint_pass_list": [f for f in folds_present if sub.loc[f, "joint_pass"]],
            "worst_fold": worst_fold,
            "worst_total_return": worst,
            "mean_total_return": mean_ret,
            "mean_cumulative_excess_pp": mean_excess_pp,
            "all_folds_excess_positive": bool((sub["cumulative_excess_pp"] > 0).all()),
            "n_folds_excess_positive": int((sub["cumulative_excess_pp"] > 0).sum()),
        }

    summary = {g: summarize(g) for g in GROUPS}
    raw_summary = summarize("raw")

    # 晋级规则：以 B0 为基准。第 4 条「全期同窗超额」按计划 §4.2/§6.3 指
    # **单一连续账户**（折边界只切信号、不重新注资），不能用独立折均值代替。
    base = summary["B0"]
    verdicts = {}
    for g in ["E1", "E2", "E3"]:
        s = summary[g]
        cont_done = g in continuous_done
        conds = {
            "joint_pass_not_lower_than_B0": s["joint_pass_folds"] >= base["joint_pass_folds"],
            "no_new_worse_F1_F5": True,  # 逐折核对，下面覆盖
            "worst_fold_improved": s["worst_total_return"] > base["worst_total_return"],
            # 连续账户口径未跑时该条为 None（未验证），不得用独立折均值替代。
            "overall_excess_positive_and_ge_B0": None if not cont_done else
                (continuous_results[g]["cumulative_excess_pp"] > 0
                 and continuous_results[g]["cumulative_excess_pp"]
                 >= continuous_results["B0"]["cumulative_excess_pp"]),
        }
        # F1/F5 没有新增更差的失败：该组在这两折不得比 B0 更差
        worse = []
        for fold in ("F1", "F5"):
            if fold in piv.index and piv.loc[fold, g] < piv.loc[fold, "B0"]:
                worse.append(fold)
        conds["no_new_worse_F1_F5"] = len(worse) == 0
        verdicts[g] = {
            "conditions": conds,
            "all_pass": (all(v for v in conds.values() if v is not None)
                         and conds["overall_excess_positive_and_ge_B0"] is not None),
            "continuous_account_verified": cont_done,
            "worse_in_F1_F5": worse,
        }

    passed = [g for g, v in verdicts.items() if v["all_pass"]]

    def _main_window_cost(group: str) -> float | None:
        """晋级成本决胜只用连续账户主窗费用+滑点；缺主窗拆分则不可决胜。"""
        src = continuous_results.get(group) or {}
        path = src.get("source")
        if not path:
            return None
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        exp = payload.get("exposure_summary") or {}
        if "fees_main" not in exp or "slippage_main" not in exp:
            return None
        return float(exp["fees_main"]) + float(exp["slippage_main"])

    if passed:
        # 优先联合通过折数 → 最差折收益 → 主窗成本；主窗成本不可得时该项不参与决胜。
        def _key(g: str):
            cost = _main_window_cost(g)
            return (-summary[g]["joint_pass_folds"],
                    -summary[g]["worst_total_return"],
                    cost if cost is not None else float("inf"))

        ranked = sorted(passed, key=_key)
        promoted = ranked[0]
    else:
        promoted = None

    # 暴露与成本变化（相对 B0）
    exposure = {}
    for g in GROUPS:
        sub = df[df["group"] == g]
        exposure[g] = {
            "mean_turnover": float(sub["turnover"].mean()),
            "mean_cash_pct": float(sub["cash_pct"].mean()),
            "mean_nominal_equity_pct": float(sub["nominal_equity_pct"].mean()),
            "mean_stale_pct_end": float(sub["stale_pct_end"].mean()),
            "total_fees_full_run": float(sub["fees_full_run"].sum()),
            "total_slippage_full_run": float(sub["slippage_full_run"].sum()),
            "total_not_filled": int(sub["not_filled"].sum()),
            "peak_occupancy_max": int(sub["peak_occupancy"].max()),
        }

    payload = {
        "source_dir": str(src),
        "budget_denominator": ("actual" if "actual" in src.name else "pre_filter"),
        "continuous_accounts": continuous_results,
        "missing_folds": missing,
        "matrix": rows,
        "pairs": pairs,
        "fold_summary": summary,
        "raw_summary": raw_summary,
        "verdicts": verdicts,
        "promoted_group": promoted,
        "exposure": exposure,
        "definitions": {
            "annual": "(1+total_return)^(242/periods)-1, periods 取冻结 backtest.json primary.target.periods",
            "joint_pass": "累计收益>0 且 累计收益>同窗沪深300累计",
            "benchmark": "benchmark.declared.cumulative（声明窗）",
            "promotion_rule": "NEXT_EXPERIMENT_PLAN §6.3 第 5 条",
        "promotion_cost_tiebreak": (
            "若出现多个组同时全条满足，决胜顺序为 联合通过折数 → 最差折收益 → 主窗成本"
            "（连续账户 exposure_summary.fees_main + slippage_main）。主窗成本不可得时"
            "该项不参与决胜；不使用 fees_full_run/slippage_full_run 作晋级成本依据。"),
        "nominal_equity_pct": "全部持仓市值（含陈旧 mark）/NAV 的日均值，不等于可卖仓位",
        "fees_fields": "F.json 的 fees_full_run/slippage_full_run 为全部 filled 成交（含缓冲期）",
        },
        "raw_vs_frozen": {fold: data[fold]["raw_vs_frozen"] for fold in data},
        "coverage": {fold: data[fold]["coverage"] for fold in data},
        "buy_diff_vs_B0": {fold: data[fold].get("new_buy_set_diff_vs_B0") for fold in data},
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=1, default=str), encoding="utf-8")

    print(df.pivot(index="fold", columns="group", values="total_return").round(6).to_string())
    print()
    for fold, p in pairs.items():
        print(f"{fold}: E1-B0 {p['E1_minus_B0']*100:+.2f}pp  E2-B0 {p['E2_minus_B0']*100:+.2f}pp  "
              f"E3-B0 {p['E3_minus_B0']*100:+.2f}pp  "
              f"interaction {p['interaction_E3_minus_E1_minus_E2_plus_B0']*100:+.2f}pp")
    print()
    for g in GROUPS:
        s = summary[g]
        print(f"{g}: joint {s['joint_pass_folds']}/8 worst {s['worst_total_return']*100:+.2f}% "
              f"({s['worst_fold']}) mean_excess {s['mean_cumulative_excess_pp']:+.2f}pp")
    print()
    print("verdicts:", json.dumps(verdicts, ensure_ascii=False, indent=1))
    print("promoted:", promoted)


if __name__ == "__main__":
    main()
