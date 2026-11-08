"""E 组四组连续账户（单一账户跑完 F1–F8，折边界只切信号、不重新注资）。

每组的当日分数与股票池先在折内构建并缓存为 parquet（避免重复扫描行情），
再一次性调用 ``walkforward_continuous.continuous_account``。

产物（``logs/egroup8_actual/continuous_<G>/``）：
- ``continuous_account.json``：引擎 payload（fold_slices / 基准跨度）
- ``daily_exposure.parquet``：逐日 NAV / 现金 / 名义股票市值 / 未上市权益，
  以及按当日行情判定的 tradable / stale / missing 拆分
- ``trades.parquet``：逐笔成交（含主窗/缓冲期标记）
- ``pool_daily.parquet``：当日 U0 / UD 规模（股票池可追溯）

用法：python tmp/egroup8_continuous.py --groups B0 E1 E2 E3
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT))

from scripts.research import egroup8_run as B  # noqa: E402
from scripts.research.walkforward_eval import (  # noqa: E402
    slice_window,
)
from scripts.research.walkforward_folds import ACCEPTANCE_FOLDS  # noqa: E402
from scripts.run_backtest import load_preds  # noqa: E402

OUT = Path("logs/egroup8_actual")
POOL_CACHE = OUT / "pool_cache"
BUDGET_MODE = "actual"


def _fold_frames(fold) -> pd.DataFrame:
    """构建某折的 U0/UD/残差与四组排名，结果按折缓存到 parquet。"""
    name = fold.name
    cache_path = POOL_CACHE / f"{name}.parquet"
    if cache_path.is_file():
        return pd.read_parquet(cache_path)
    POOL_CACHE.mkdir(parents=True, exist_ok=True)
    preds = load_preds(str(B.PREDS_ROOT / name / "preds.npz"))
    cache, _days = slice_window(preds, fold.test_start, fold.test_end)
    codes = sorted({str(c) for c in np.asarray(cache["codes"])})
    signal_dates = pd.to_datetime(np.asarray(cache["dates"])).normalize()
    market = B.load_market_frame(codes, signal_dates.min() - pd.Timedelta(days=120),
                                 signal_dates.max())
    tot_share = B.load_tot_share(codes, signal_dates.min() - pd.Timedelta(days=120),
                                 signal_dates.max())
    market_full = market.merge(tot_share, on=["date", "code"], how="inner")
    listing = B.build_listing_days(codes, np.sort(pd.unique(signal_dates)))
    frames = B.build_group_frames(cache, market_full, listing)
    out = frames["B0"].loc[:, ["date", "code", "exp_ret", "residual_score",
                               "in_u0", "in_ud"]].copy()
    out["fold"] = name
    out.to_parquet(cache_path, index=False)
    print(f"  [{name}] pool cache built rows={len(out)}", flush=True)
    return out


def build_day_maps(group: str):
    score_map: dict = {}
    rank_map: dict = {}
    buy_map: dict = {}
    pool_rows = []
    from backtest.cnn_adapter.residual_scoring import rank_within_universe

    score_col = "exp_ret" if group in ("B0", "E1") else "residual_score"
    eligible_col = "in_ud" if group in ("E1", "E3") else None
    for fold in ACCEPTANCE_FOLDS:
        base = _fold_frames(fold)
        # 排名与买入可选性按组重算：缓存只保留 U0/UD/分数等组无关列。
        frame = rank_within_universe(base, score_col, eligible_col)
        for d, sub in frame.groupby("date"):
            day = pd.Timestamp(d).date()
            score_map[day] = dict(zip(sub["code"].astype(str),
                                      sub[score_col].astype(float), strict=True))
            rank_map[day] = frozenset(sub.loc[sub["u0_rank"].notna(), "code"].astype(str))
            buy_map[day] = frozenset(sub.loc[sub["buy_eligible"], "code"].astype(str))
            pool_rows.append({"date": d, "fold": fold.name,
                              "n_u0": int(sub["in_u0"].sum()),
                              "n_ud": int(sub["in_ud"].sum()),
                              "n_buy_eligible": int(sub["buy_eligible"].sum())})
    return score_map, rank_map, buy_map, pd.DataFrame(pool_rows)


def _market_close_lookup(calendar, codes) -> dict:
    """当日原始收盘价表：{(date, code): close}，用于判定 tradable vs stale。"""
    cache = B.MARKET_CACHE  # 与逐折回测同源的原始日线缓存
    raw = pd.read_parquet(cache)
    raw["date"] = pd.to_datetime(raw["date"]).dt.normalize()
    lo, hi = pd.Timestamp(calendar[0]), pd.Timestamp(calendar[-1])
    raw = raw[(raw["date"] >= lo) & (raw["date"] <= hi)]
    return {(d.date(), c): float(p)
            for d, c, p in zip(raw["date"], raw["code"].astype(str), raw["raw_close"],
                               strict=True)}


def _save_products(group: str, out_dir: Path, outcome, calendar, codes) -> dict:
    """从引擎 outcome 落逐日暴露与逐笔成交，并返回摘要统计。"""
    closes = _market_close_lookup(calendar, codes)
    ev = outcome.evaluation_date or calendar[-1]
    snaps = list(outcome.result.account_snapshots)
    rows = []
    for s in snaps:
        nav = float(s.nav)
        trad = stale = missing = unl = 0.0
        for code, pos in s.positions.items():
            if pos.shares <= 0:
                continue
            mv = float(pos.market_value or 0.0)
            px = pos.price
            close = closes.get((s.date, code))
            if px is None or mv <= 0.0:
                missing += mv
            elif close is not None and abs(float(px) - close) < 1e-9:
                trad += mv
            else:
                stale += mv
        for ent in s.unlisted_entitlements.values():
            unl += float(ent.market_value)
        held = {c for c, p in s.positions.items() if p.shares > 0}
        occupied = held | {e.instrument_id for e in s.unlisted_entitlements.values()
                           if e.shares > 0}
        cash = float(s.cash) + float(s.receivables_value)
        rows.append({
            "date": s.date, "nav": nav,
            "tradable_mv": trad, "stale_mv": stale, "missing_mv": missing,
            "unlisted_mv": unl,
            "nominal_equity_mv": trad + stale + missing,
            "cash_plus_receivables": cash,
            "tradable_pct": trad / nav if nav else np.nan,
            "stale_pct": stale / nav if nav else np.nan,
            "missing_pct": missing / nav if nav else np.nan,
            "unlisted_pct": unl / nav if nav else np.nan,
            "nominal_equity_pct": (trad + stale + missing) / nav if nav else np.nan,
            "cash_pct": cash / nav if nav else np.nan,
            "n_held": len(held), "n_occupancy": len(occupied),
            "in_evaluation_window": s.date <= ev,
        })
    daily = pd.DataFrame(rows)
    daily.to_parquet(out_dir / "daily_exposure.parquet", index=False)

    trades = [{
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
        "in_window": t.execution_time.date() <= ev,
    } for t in outcome.result.trades]
    tdf = pd.DataFrame(trades)
    tdf.to_parquet(out_dir / "trades.parquet", index=False)

    filled = tdf[tdf["status"].isin(["filled", "forced_exit"])] if len(tdf) else tdf
    fees_col = filled["commission"] + filled["stamp_tax"] + filled["transfer_fee"] \
        if len(filled) else pd.Series(dtype=float)
    main = filled["in_window"] if len(filled) else pd.Series(dtype=bool)
    summary = {
        "daily_rows": int(len(daily)),
        "evaluation_date": str(ev),
        "peak_occupancy": int(daily["n_occupancy"].max()) if len(daily) else 0,
        "mean_tradable_pct": float(daily.loc[daily["in_evaluation_window"], "tradable_pct"].mean()),
        "mean_stale_pct": float(daily.loc[daily["in_evaluation_window"], "stale_pct"].mean()),
        "mean_missing_pct": float(daily.loc[daily["in_evaluation_window"], "missing_pct"].mean()),
        "mean_cash_pct": float(daily.loc[daily["in_evaluation_window"], "cash_pct"].mean()),
        "mean_unlisted_pct": float(daily.loc[daily["in_evaluation_window"], "unlisted_pct"].mean()),
        "mean_nominal_equity_pct": float(daily.loc[daily["in_evaluation_window"],
                                                   "nominal_equity_pct"].mean()),
        "fees_main": float(fees_col[main].sum()) if len(filled) else 0.0,
        "fees_buffer": float(fees_col[~main].sum()) if len(filled) else 0.0,
        "slippage_main": float(filled.loc[main, "slippage_cost"].sum()) if len(filled) else 0.0,
        "slippage_buffer": float(filled.loc[~main, "slippage_cost"].sum()) if len(filled) else 0.0,
        "buy_filled": int((filled["side"] == "buy").sum()) if len(filled) else 0,
        "sell_filled": int((filled["side"] == "sell").sum()) if len(filled) else 0,
        "not_filled": int(len(tdf) - len(filled)),
        "exposure_definition": (
            "tradable = 快照价等于当日原始收盘价；stale = 有价但不等于当日收盘；"
            "missing = 无价或市值非正；nominal_equity = 三者之和（不做可卖性推断）"),
    }
    return summary


def run_group(group: str) -> dict:
    import dataclasses

    import scripts.research.walkforward_continuous as wc
    from backtest.cnn_adapter import runner as PATCHED
    from backtest.cnn_adapter.predictions import CnnPredictionAdapter

    t0 = time.perf_counter()
    score_map, rank_map, buy_map, pool_daily = build_day_maps(group)
    print(f"[{group}] day maps ready ({len(score_map)} days, "
          f"{time.perf_counter()-t0:.0f}s)", flush=True)

    class _ScoredAdapter(CnnPredictionAdapter):
        def predictions_for_date(self, trading_date):
            base = super().predictions_for_date(trading_date)
            scores = score_map.get(trading_date, {})
            out = []
            for pred in base:
                value = scores.get(pred.instrument_id)
                if value is None:
                    continue
                out.append(dataclasses.replace(pred, value=value))
            return tuple(sorted(out, key=lambda p: (-p.value, p.instrument_id)))

    captured: dict = {}
    original_adapter = PATCHED.CnnPredictionAdapter
    original_run = wc.run_cnn_backtest

    def _run_with_pool(**kwargs):
        kwargs.setdefault("rank_universe_lookup", rank_map)
        kwargs.setdefault("buy_eligible_lookup", buy_map)
        kwargs.setdefault("buy_budget_denominator", BUDGET_MODE)
        outcome = original_run(**kwargs)
        captured["outcome"] = outcome
        return outcome

    PATCHED.CnnPredictionAdapter = _ScoredAdapter
    wc.run_cnn_backtest = _run_with_pool
    out_dir = OUT / f"continuous_{group}"
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        payload = wc.continuous_account(
            preds_paths=[str(B.PREDS_ROOT / fold.name / "preds.npz")
                         for fold in ACCEPTANCE_FOLDS],
            out_root=str(out_dir), mode="target",
            target_size=B.BUY_BAND, sell_buffer=B.SELL_BUFFER,
        )
    finally:
        PATCHED.CnnPredictionAdapter = original_adapter
        wc.run_cnn_backtest = original_run

    outcome = captured.get("outcome")
    if outcome is not None:
        calendar = [pd.Timestamp(d).date() for d in
                    sorted({s.date for s in outcome.result.account_snapshots})]
        codes = sorted({c for s in outcome.result.account_snapshots
                        for c in s.positions})
        summary = _save_products(group, out_dir, outcome, calendar, codes)
        payload["exposure_summary"] = summary
        print(f"[{group}] exposure {json.dumps(summary, ensure_ascii=False)}", flush=True)
    else:
        payload["exposure_summary"] = {"error": "outcome not captured"}
    pool_daily.to_parquet(out_dir / "pool_daily.parquet", index=False)
    payload["group"] = group
    payload["budget_denominator"] = BUDGET_MODE
    (out_dir / "continuous_account.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(f"[{group}] total_return={payload['total_return']:+.6f} "
          f"periods={payload['periods']} ({time.perf_counter()-t0:.0f}s)", flush=True)
    return payload


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--groups", nargs="*", default=["B0", "E1", "E2", "E3"])
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    started = time.time()
    for group in args.groups:
        run_group(group)
    print(f"CONTINUOUS DONE in {time.time()-started:.0f}s", flush=True)


if __name__ == "__main__":
    main()
