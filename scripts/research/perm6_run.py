"""固定全局置换：6 次等规则回测（直接加载已生成的 preds_permuted.npz）。

只跑回测，不重新置换。规则与 D0 主档完全一致：
target_size=100 / sell_buffer=500 / top_n=10 / raw 价 / historical 费率 /
final_liquidation=mark / st_policy=roster。

先跑 F1/F7 真实分数通过同一个包装器，核对冻结基线，再跑 6 条置换路径。

用法：
  python -m scripts.research.perm6_run            # 全流程（含基线核对）
  python -m scripts.research.perm6_run --baseline-only
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from config.defaults import DEFAULT_PARQUET  # noqa: E402
from scripts.research.walkforward_eval import (  # noqa: E402
    DEFAULT_BENCHMARK,
    DEFAULT_INDEX_DIR_POSIX,
    DEFAULT_INDEX_DIR_WIN,
    DEFAULT_RAW_MARKET_DIR,
    DEFAULT_STATUS_DB,
    _run_fold_backtest,
    annualized_from_total_return,
    benchmark_window,
    build_fold_execution_context,
    load_index,
    slice_window,
)
from scripts.research.walkforward_folds import get_fold  # noqa: E402
from scripts.run_backtest import load_preds  # noqa: E402

OUT_ROOT = ROOT / "logs" / "permutation"
PREDS_ROOT = ROOT / "logs" / "walkforward_d0_fullcalendar"
REF_ROOT = ROOT / "logs" / "walkforward_d0_fullcalendar_bt"
INITIAL_CAPITAL = 1_000_000.0
FOLDS = ("F1", "F7")
SEEDS = (101, 202, 303)


# ---------------------------------------------------------------- 预处理 / 引擎


def prep_context(fold_name: str, preds_path: Path):
    """读 preds、裁窗、构建原始价执行上下文。返回 (cache, days, context, bench, index)。"""
    fold = get_fold(fold_name)
    preds = load_preds(str(preds_path))
    cache, days = slice_window(preds, fold.test_start, fold.test_end)
    index_dir = DEFAULT_INDEX_DIR_WIN if sys.platform == "win32" else DEFAULT_INDEX_DIR_POSIX
    index_dates, index_close = load_index(index_dir, DEFAULT_BENCHMARK)
    context = build_fold_execution_context(
        cache, fold_name=fold.name, index_dates=index_dates,
        raw_market_dir=DEFAULT_RAW_MARKET_DIR, status_db=DEFAULT_STATUS_DB,
        st_policy="roster", corporate_actions=True)
    bench_declared = benchmark_window(index_dates, index_close, fold.test_start, fold.test_end)
    bench_actual = benchmark_window(index_dates, index_close, str(days[0]), str(days[-1]))
    return cache, days, context, fold, bench_declared, bench_actual


def run_engine(cache, context):
    return _run_fold_backtest(
        cache, parquet=DEFAULT_PARQUET, mode="target", context=context,
        raw_market_dir=DEFAULT_RAW_MARKET_DIR, fee_mode="historical",
        target_size=100, sell_buffer=500)


# ------------------------------------------------------------------- 指标提取


def _provider_market(context, days):
    from backtest_core.ext.ashare_ca.ashare_io.raw_market_provider import CnnRawMarketDataProvider

    corporate_dates = frozenset(
        (event.instrument_id, event.ex_date) for event in (context.actions.events
                                                           if context.actions else ())
        if event.ex_date is not None)
    return CnnRawMarketDataProvider(
        DEFAULT_RAW_MARKET_DIR,
        signal_start=pd.Timestamp(days[0]).date(),
        signal_end=pd.Timestamp(days[-1]).date(),
        execution_end=context.calendar[-1],
        corporate_action_dates=corporate_dates,
        verified_states=context.states,
    )


def extract_metrics(fold_name: str, label: str, outcome, days, context,
                    bench_declared, bench_actual, timings) -> dict:
    ev_date = outcome.evaluation_date or days[-1]
    snaps = [s for s in outcome.result.account_snapshots if s.date <= ev_date]
    sem = dict(outcome.account_semantics or {})
    metrics = dict(outcome.account_evaluation or {})

    nav_end = float(snaps[-1].nav)
    total_return = nav_end / INITIAL_CAPITAL - 1.0
    periods = len(snaps) - 1
    annual = annualized_from_total_return(total_return, periods)
    bench_d = float(bench_declared["annual"])
    bench_a = float(bench_actual["annual"])

    # ---- 成交 / 费用 / 滑点 / 拒单 ----
    # 引擎 turnover 口径：只计 evaluation_date 及之前 filled/forced_exit 的成交额，
    # 分母 = 评估窗快照 NAV 均值，再除以 2（一买一卖完整往返 = 1.0）。
    trades = list(outcome.result.trades)
    filled = [t for t in trades if t.status.value in ("filled", "forced_exit")]
    filled_in = [t for t in filled if t.execution_time.date() <= ev_date]
    not_filled = [t for t in trades if t.status.value not in ("filled", "forced_exit")]
    amt = float(sum(abs(t.amount) for t in filled_in))
    amt_all = float(sum(abs(t.amount) for t in filled))
    fees = {
        "commission": float(sum(t.commission for t in filled)),
        "stamp_tax": float(sum(t.stamp_tax for t in filled)),
        "transfer_fee": float(sum(t.transfer_fee for t in filled)),
    }
    fees["explicit_total"] = fees["commission"] + fees["stamp_tax"] + fees["transfer_fee"]
    slippage_total = float(sum(t.slippage_cost for t in filled))

    navs = np.array([float(s.nav) for s in snaps], dtype=np.float64)
    avg_nav = float(navs.mean())
    amt_buffer = amt_all - amt
    turnover = {
        "traded_amount_in_window": amt,
        "traded_amount_incl_buffer": amt_all,
        "buffer_traded_amount": amt_buffer,
        "avg_nav": avg_nav,
        # 引擎口径：Σ(评估日及之前成交额) / (2 × 评估窗平均 NAV)
        # 交叉校验：应与 account_evaluation["turnover"] 一致
        "engine": float(amt / (2.0 * avg_nav)) if avg_nav > 0 else 0.0,
        "engine_reported": float(metrics.get("turnover", float("nan"))),
        # 分母 = 平均 NAV（不减半，全额成交额占 NAV 比例）
        "on_avg_nav": float(amt / avg_nav) if avg_nav > 0 else 0.0,
        # 分母 = 初始资金
        "on_initial": float(amt / INITIAL_CAPITAL),
        "definition": ("成交额=Σ|amount|，仅 filled/forced_exit 且 execution_date≤评估日；"
                       "engine=成交额/(2×评估窗平均NAV)；缓冲期清算额单列"),
    }

    buy_n = sum(1 for t in filled if t.side.value == "buy")
    sell_n = sum(1 for t in filled if t.side.value == "sell")
    reject_counter = Counter(t.reason.value if t.reason is not None else "none"
                             for t in not_filled)
    suppressed = list(getattr(outcome, "suppressed_orders", ()) or ())

    # ---- 日度暴露（tradable / stale / cash）----
    market = _provider_market(context, days)
    day_index = {d: i for i, d in enumerate(context.calendar)}

    def today_close(code, day):
        bar = market.get_bar(code, day)
        if bar is None or not getattr(bar, "is_trading", False):
            return None
        close = getattr(bar, "close", None)
        if close is None or not np.isfinite(close) or close <= 0:
            return None
        return float(close)

    daily = []
    peak_occ = 0
    peak_held = 0
    last_valid = {}
    stale_rows = []
    pos_rows = []
    for s in snaps:
        trad_mv = stale_mv = missing_mv = unlisted_mv = 0.0
        n_trad = n_stale = n_missing = 0
        nav = float(s.nav)
        for code in sorted(s.positions):
            p = s.positions[code]
            if p.shares <= 0:
                continue
            tc = today_close(code, s.date)
            if tc is not None:
                last_valid[code] = s.date
            mv = p.market_value
            price = float(p.price) if p.price is not None else np.nan
            if mv is None:
                missing_mv += 0.0
                n_missing += 1
                cat = "missing"
            elif tc is not None and abs(price - tc) < 1e-9:
                trad_mv += float(mv)
                n_trad += 1
                cat = "tradable"
            else:
                stale_mv += float(mv)
                n_stale += 1
                cat = "stale"
            ds = (day_index[s.date] - day_index[last_valid[code]]
                  if code in last_valid else None)
            pos_rows.append({
                "date": s.date, "code": code, "shares": int(p.shares),
                "price": price, "market_value": float(mv) if mv is not None else 0.0,
                "category": cat, "days_stale": ds, "cost": float(p.cost),
            })
            if cat != "tradable":
                stale_rows.append({
                    "date": s.date, "code": code, "category": cat,
                    "shares": int(p.shares), "price": price,
                    "market_value": float(mv) if mv is not None else 0.0,
                    "days_stale": ds,
                })
        unlisted_codes = set()
        for ent in s.unlisted_entitlements.values():
            unlisted_mv += float(ent.market_value)
            if ent.shares > 0:
                unlisted_codes.add(ent.instrument_id)
        held_codes = {c for c, p in s.positions.items() if p.shares > 0}
        n_held = len(held_codes)
        n_unl = len(unlisted_codes)
        peak_held = max(peak_held, n_held)
        # 占用 = code 并集（持仓 ∪ 未上市送转权益）；权益标的常本就是已持仓股，
        # 直接相加会重复计数。
        peak_occ = max(peak_occ, len(held_codes | unlisted_codes))
        avail = s.available_cash
        daily.append({
            "date": s.date, "nav": nav, "cash": float(s.cash),
            "available_cash": float(avail) if avail is not None else np.nan,
            "receivables": float(s.receivables_value),
            "tradable_mv": trad_mv, "stale_mv": stale_mv,
            "missing_mv": missing_mv, "unlisted_mv": unlisted_mv,
            "tradable_pct": trad_mv / nav if nav else np.nan,
            "stale_pct": (stale_mv + missing_mv) / nav if nav else np.nan,
            "unlisted_pct": unlisted_mv / nav if nav else np.nan,
            "cash_pct": (float(s.cash) + float(s.receivables_value)) / nav if nav else np.nan,
            "n_tradable": n_trad, "n_stale": n_stale, "n_missing": n_missing,
            "n_held": n_held, "n_unlisted": n_unl,
        })
    daily_df = pd.DataFrame(daily)

    # ---- 终值陈旧 / 退市资产与归零敏感性 ----
    delisted = list(sem.get("delisted_or_suspended", []))
    stale_mv_end = float(sum(float(d["market_value"]) for d in delisted))
    nav_zeroed = nav_end - stale_mv_end
    zeroed_return = nav_zeroed / INITIAL_CAPITAL - 1.0

    trade_rows = [{
        "execution_date": t.execution_time.date(),
        "signal_date": t.signal_time.date(),
        "code": t.instrument_id,
        "side": t.side.value,
        "status": t.status.value,
        "reason": (t.reason.value if t.reason is not None else ""),
        "shares": int(t.shares),
        "amount": float(t.amount),
        "commission": float(t.commission),
        "stamp_tax": float(t.stamp_tax),
        "transfer_fee": float(t.transfer_fee),
        "slippage_cost": float(t.slippage_cost),
        "in_window": t.execution_time.date() <= ev_date,
    } for t in trades]

    return {
        "fold": fold_name, "label": label,
        "evaluation_date": str(ev_date),
        "snapshots": len(snaps),
        "periods": periods,
        "nav_end": nav_end,
        "total_return": total_return,
        "annual": annual,
        "benchmark_declared_annual": bench_d,
        "benchmark_actual_annual": bench_a,
        "benchmark_declared_cumulative": float(bench_declared["cumulative"]),
        "benchmark_actual_cumulative": float(bench_actual["cumulative"]),
        "excess_declared": annual - bench_d,
        "excess_actual": annual - bench_a,
        "turnover": turnover,
        "trades": {
            "total": len(trades), "filled": len(filled),
            "filled_in_window": len(filled_in),
            "filled_in_buffer": len(filled) - len(filled_in),
            "buy_filled": buy_n, "sell_filled": sell_n,
            "not_filled": len(not_filled),
            "not_filled_reasons": dict(reject_counter),
            "suppressed_orders": len(suppressed),
            "suppressed_reasons": dict(Counter(s.reason for s in suppressed)),
            "notional_buy": float(sum(t.amount for t in filled if t.side.value == "buy")),
            "notional_sell": float(sum(t.amount for t in filled if t.side.value == "sell")),
        },
        "fees": fees,
        "slippage_total": slippage_total,
        "exposure": {
            "mean_tradable_pct": float(daily_df["tradable_pct"].mean()),
            "mean_stale_pct": float(daily_df["stale_pct"].mean()),
            "mean_unlisted_pct": float(daily_df["unlisted_pct"].mean()),
            "mean_cash_pct": float(daily_df["cash_pct"].mean()),
            "mean_cash_abs": float(daily_df["cash"].mean()),
            "mean_available_cash_abs": float(daily_df["available_cash"].mean(skipna=True)),
            "mean_receivables_abs": float(daily_df["receivables"].mean()),
            "max_stale_pct": float(daily_df["stale_pct"].max()),
            "days_with_stale": int((daily_df["n_stale"] > 0).sum()),
            "days_with_unlisted": int((daily_df["n_unlisted"] > 0).sum()),
        },
        "peak_holdings_listed": int(peak_held),
        "peak_occupancy": int(peak_occ),
        "terminal": {
            "stale_or_delisted_count": len(delisted),
            "stale_or_delisted_mv": stale_mv_end,
            "cash_balance": float(sem.get("cash_balance", np.nan)),
            "receivables": float(sem.get("receivables_value", np.nan)),
            "unlisted_value": float(sem.get("unlisted_value", np.nan)),
            "unrealized_market_value": float(sem.get("unrealized_market_value", np.nan)),
            "nav_zeroed": nav_zeroed,
            "total_return_zeroed": zeroed_return,
            "annual_zeroed": annualized_from_total_return(zeroed_return, periods),
            "detail": [{"code": d["code"], "shares": d["shares"],
                        "market_value": d["market_value"],
                        "days_stale": d.get("days_stale")} for d in delisted],
        },
        "timings": timings,
        "_daily": daily_df,
        "_stale_rows": pd.DataFrame(stale_rows),
        "_trades": pd.DataFrame(trade_rows),
        "_positions": pd.DataFrame(pos_rows),
    }


# ------------------------------------------------- 送转 / 卖出重合事件扫描


def scan_corporate_events(snaps, trades) -> list[dict]:
    """检出「上次快照 → 本次快照」股数增加（送转），标记是否当日有卖出。"""
    by_date: dict = {}
    for s in snaps:
        by_date[s.date] = s
    dates = sorted(by_date)
    sells_by_day: dict = {}
    for t in trades:
        if t.status.value not in ("filled", "forced_exit"):
            continue
        if t.side.value != "sell":
            continue
        sells_by_day.setdefault(t.execution_time.date(), {})
        d = sells_by_day[t.execution_time.date()]
        d[t.instrument_id] = d.get(t.instrument_id, 0) + int(t.shares)

    events = []
    for prev_d, cur_d in zip(dates, dates[1:]):
        prev_snap, cur_snap = by_date[prev_d], by_date[cur_d]
        codes = set(prev_snap.positions) | set(cur_snap.positions)
        for code in codes:
            ps = prev_snap.positions.get(code)
            cs = cur_snap.positions.get(code)
            prev_sh = int(ps.shares) if ps is not None else 0
            cur_sh = int(cs.shares) if cs is not None else 0
            if prev_sh <= 0:
                continue
            sold = 0
            for d in dates:
                if prev_d < d <= cur_d:
                    sold += sells_by_day.get(d, {}).get(code, 0)
            ratio = (cur_sh + sold) / prev_sh - 1.0
            if ratio > 0.005:
                same_day_sell = any(sells_by_day.get(d, {}).get(code, 0) > 0
                                    for d in dates if prev_d < d <= cur_d)
                events.append({
                    "detect_window": f"{prev_d}->{cur_d}",
                    "code": code, "prev_shares": prev_sh, "cur_shares": cur_sh,
                    "sold_in_window": sold, "implied_ratio": round(ratio, 6),
                    "has_sell_in_window": bool(same_day_sell),
                    "ex_date_via_engine": None,
                })
    return events


def annotate_engine_ex_dates(events, context) -> None:
    ex_ref = {}
    provider = getattr(context, "actions", None)
    for event in (getattr(provider, "events", ()) or ()):
        if event.ex_date is not None and getattr(event, "share_ratio", None):
            ex_ref[(event.instrument_id, event.ex_date)] = float(event.share_ratio)
    for e in events:
        for (code, ex_date), ratio in ex_ref.items():
            if code == e["code"] and e["detect_window"].split("->")[0] < str(ex_date) \
                    <= e["detect_window"].split("->")[1]:
                e["ex_date_via_engine"] = str(ex_date)
                e["engine_share_ratio"] = ratio
                break


# ---------------------------------------------------------------------- main


def run_one(fold_name: str, preds_path: Path, label: str, out_dir: Path,
            save: bool = True) -> dict:
    t0 = time.perf_counter()
    cache, days, context, _fold, bench_d, bench_a = prep_context(fold_name, preds_path)
    t1 = time.perf_counter()
    outcome = run_engine(cache, context)
    t2 = time.perf_counter()
    timings = {"preprocess_sec": round(t1 - t0, 2), "engine_sec": round(t2 - t1, 2)}
    res = extract_metrics(fold_name, label, outcome, days, context, bench_d, bench_a, timings)
    t3 = time.perf_counter()
    timings["post_sec"] = round(t3 - t2, 2)
    timings["total_sec"] = round(t3 - t0, 2)

    snaps = [s for s in outcome.result.account_snapshots
             if s.date <= (outcome.evaluation_date or days[-1])]
    events = scan_corporate_events(snaps, list(outcome.result.trades))
    annotate_engine_ex_dates(events, context)
    res["corporate_events"] = events
    res["corporate_overlap_with_sell"] = [e for e in events if e["has_sell_in_window"]]

    # 引擎除权事件 × 实际持仓：判断送转是否真的作用到账户
    pos_df = res["_positions"]
    ex_rows = []
    for event in (getattr(context.actions, "events", ()) or ()):
        ratio = getattr(event, "share_ratio", None)
        ex_date = getattr(event, "ex_date", None)
        if not ratio or ex_date is None:
            continue
        code = event.instrument_id
        before = pos_df[(pos_df["code"] == code) & (pos_df["date"] < ex_date)]
        on_ex = pos_df[(pos_df["code"] == code) & (pos_df["date"] == ex_date)]
        ex_rows.append({
            "code": code, "ex_date": str(ex_date), "share_ratio": float(ratio),
            "held_before": int(before["shares"].iloc[-1]) if len(before) else 0,
            "held_last_date_before": str(before["date"].max()) if len(before) else None,
            "held_on_ex_date": int(on_ex["shares"].iloc[0]) if len(on_ex) else 0,
            "applies_to_account": bool(len(on_ex) > 0),
        })
    res["engine_share_events"] = ex_rows
    res["engine_share_events_applied"] = [e for e in ex_rows if e["applies_to_account"]]

    if save:
        out_dir.mkdir(parents=True, exist_ok=True)
        res["_daily"].to_parquet(out_dir / "daily_exposure.parquet", index=False)
        res["_trades"].to_parquet(out_dir / "trades.parquet", index=False)
        if len(res["_positions"]):
            res["_positions"].to_parquet(out_dir / "daily_positions.parquet", index=False)
        if len(res["_stale_rows"]):
            res["_stale_rows"].to_parquet(out_dir / "stale_positions.parquet", index=False)
        payload = {k: v for k, v in res.items() if not k.startswith("_")}
        (out_dir / "metrics.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")

    payload = {k: v for k, v in res.items() if not k.startswith("_")}
    return payload


def frozen_baseline(fold_name: str) -> float:
    bt = json.loads((REF_ROOT / fold_name / "backtest.json").read_text(encoding="utf-8"))
    return float(bt["primary"]["target"]["account_semantics"]["nav_total_return"])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline-only", action="store_true")
    args = ap.parse_args(argv)

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    report = {"baseline_check": [], "paths": [], "corporate_scan": {}}

    # ---- 步骤 1：真实分数经同一包装器核对冻结基线 ----
    print("\n===== BASELINE CHECK (real scores, no permutation) =====", flush=True)
    for fold_name in FOLDS:
        real = PREDS_ROOT / fold_name / "preds.npz"
        out_dir = OUT_ROOT / f"{fold_name}_real"
        res = run_one(fold_name, real, "real", out_dir)
        exp = frozen_baseline(fold_name)
        got = res["total_return"]
        diff = got - exp
        check = {
            "fold": fold_name, "preds": str(real),
            "rerun_nav_total_return": got, "frozen_baseline": exp,
            "abs_diff": abs(diff), "bitwise_match": diff == 0.0,
            "pass": abs(diff) < 1e-12,
        }
        report["baseline_check"].append(check)
        report["paths"].append(res)
        print(json.dumps(check, ensure_ascii=False, indent=1), flush=True)
        if not check["pass"]:
            print(f"!! 包装器与冻结基线不一致 [{fold_name}] diff={diff!r}，停止", flush=True)
            (OUT_ROOT / "perm6_report.json").write_text(
                json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
            return 2

    if args.baseline_only:
        (OUT_ROOT / "perm6_report.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
        print("BASELINE OK", flush=True)
        return 0

    # ---- 步骤 2：6 条置换路径 ----
    for fold_name in FOLDS:
        for seed in SEEDS:
            src = OUT_ROOT / f"{fold_name}_seed{seed}" / "preds_permuted.npz"
            if not src.is_file():
                raise FileNotFoundError(src)
            print(f"\n===== {fold_name} seed={seed} =====", flush=True)
            out_dir = OUT_ROOT / f"{fold_name}_seed{seed}"
            res = run_one(fold_name, src, f"{fold_name}_seed{seed}", out_dir)
            report["paths"].append(res)
            print(json.dumps({k: res[k] for k in
                              ("fold", "label", "total_return", "annual",
                               "excess_declared", "peak_occupancy", "timings")},
                             ensure_ascii=False, indent=1), flush=True)

    # ---- 步骤 3：送转 / 卖出重合扫描汇总 ----
    for res in report["paths"]:
        report["corporate_scan"][res["label"]] = {
            "n_share_detected_from_positions": len(res["corporate_events"]),
            "n_detected_overlap_with_sell": len(res["corporate_overlap_with_sell"]),
            "detected_from_positions": res["corporate_events"],
            "n_engine_share_events": len(res.get("engine_share_events", [])),
            "n_engine_share_events_applied": len(res.get("engine_share_events_applied", [])),
            "engine_share_events": res.get("engine_share_events", []),
            "engine_share_events_applied": res.get("engine_share_events_applied", []),
        }

    (OUT_ROOT / "perm6_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print("\nALL DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
