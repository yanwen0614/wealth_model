"""PV（面值退市风险过滤）连续账户：单一账户跑完 F1–F8。

与 E 组连续账户同构（``tmp/egroup8_continuous.py``）：折边界只切信号、不重新注资，
组合与现金跨折延续。四组：

- ``raw``              : 不注入任何股票池（D0 主档等价；rank 宇宙天然是全市场）；
- ``PV_allow``         : 市场交易日窗口 + 不可判定放行（主口径 A）；
- ``PV_deny``          : 市场交易日窗口 + 不可判定禁止（主口径 B）；
- ``PV_ownrows_allow`` : 自身最近 20 条有效收盘 + 放行（窗口口径敏感性）。

排名宇宙固定为**当日预测名单全集**，不叠加 U0/UD，也不叠加仓位新因素。

产物：``logs/parvalue_v2/continuous_<G>/``（continuous_account.json /
daily_exposure.parquet / trades.parquet / pool_daily.parquet）。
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
from scripts.research import parvalue_v2 as PV  # noqa: E402
from scripts.research.walkforward_folds import ACCEPTANCE_FOLDS  # noqa: E402

OUT = PV.OUT / "continuous"
POOL_CACHE = PV.OUT / "continuous_pool_cache"
BUDGET_MODE = "pre_filter"


def _fold_keys(fold) -> pd.DataFrame:
    """某折的全部 (signal_date, code) 键 + 当日预测全集成员标记。"""
    name = fold.name
    cache_path = POOL_CACHE / f"{name}.parquet"
    if cache_path.is_file():
        return pd.read_parquet(cache_path)
    POOL_CACHE.mkdir(parents=True, exist_ok=True)
    preds = B.load_preds(str(B.PREDS_ROOT / name / "preds.npz"))
    from scripts.research.walkforward_eval import slice_window
    cache, _days = slice_window(preds, fold.test_start, fold.test_end)
    dates = pd.to_datetime(np.asarray(cache["dates"])).normalize()
    codes = np.asarray(cache["codes"]).astype(str)
    scores = np.asarray(cache["exp_ret"], dtype=float)
    ok = np.isfinite(scores)
    out = pd.DataFrame({"date": pd.to_datetime(dates[ok]),
                        "code": codes[ok],
                        "exp_ret": scores[ok]})
    out["fold"] = name
    out.to_parquet(cache_path, index=False)
    print(f"  [{name}] keys built rows={len(out)}", flush=True)
    return out


def build_day_maps(group: str, calendar: np.ndarray, close_frame: pd.DataFrame):
    """返回 (score_map, rank_map, buy_map, pool_daily, status_counts)。"""
    score_map: dict = {}
    rank_map: dict = {}
    buy_map: dict = {}
    pool_rows = []
    status_counts: dict = {}

    spec = PV.GROUP_SPECS[group]
    for fold in ACCEPTANCE_FOLDS:
        keys = _fold_keys(fold)
        status_by_key = None
        if spec is not None:
            status = PV.build_status(close_frame, keys[["date", "code"]], spec, calendar)
            status_by_key = {
                (pd.Timestamp(d).date(), c): (s, bool(b))
                for d, c, s, b in zip(status["date"], status["code"],
                                      status["par_value_status"],
                                      status["par_value_buyable"], strict=True)
            }
            for s in status["par_value_status"]:
                status_counts[s] = status_counts.get(s, 0) + 1

        for day, sub in keys.groupby("date", sort=True):
            day_key = pd.Timestamp(day).date()
            codes = sub["code"].astype(str).tolist()
            score_map[day_key] = dict(zip(codes, sub["exp_ret"].astype(float),
                                          strict=True))
            rank_map[day_key] = frozenset(codes)
            if status_by_key is None:
                buy_map[day_key] = frozenset(codes)
                n_buyable = len(codes)
            else:
                buyable = [c for c in codes
                           if status_by_key.get((day_key, c), (None, True))[1]]
                buy_map[day_key] = frozenset(buyable)
                n_buyable = len(buyable)
            pool_rows.append({"date": pd.Timestamp(day), "fold": fold.name,
                              "n_universe": len(codes), "n_buy_eligible": n_buyable})
    return score_map, rank_map, buy_map, pd.DataFrame(pool_rows), status_counts


def _market_close_lookup(calendar, codes) -> dict:
    raw = pd.read_parquet(PV.PAR_VALUE_CLOSE_CACHE)
    raw["date"] = pd.to_datetime(raw["date"]).dt.normalize()
    lo, hi = pd.Timestamp(calendar[0]), pd.Timestamp(calendar[-1])
    raw = raw[(raw["date"] >= lo) & (raw["date"] <= hi)]
    return {(d.date(), c): float(p)
            for d, c, p in zip(raw["date"], raw["code"].astype(str),
                               raw["raw_close"], strict=True)}


def _save_products(group: str, out_dir: Path, outcome, calendar, codes) -> dict:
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
            "cash_pct": cash / nav if nav else np.nan,
            "nominal_equity_pct": (trad + stale + missing) / nav if nav else np.nan,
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

    win = daily[daily["in_evaluation_window"]]
    return {
        "daily_rows": int(len(daily)),
        "evaluation_date": str(ev),
        "peak_occupancy": int(daily["n_occupancy"].max()) if len(daily) else 0,
        "mean_tradable_pct": float(win["tradable_pct"].mean()),
        "mean_stale_pct": float(win["stale_pct"].mean()),
        "mean_missing_pct": float(win["missing_pct"].mean()),
        "mean_cash_pct": float(win["cash_pct"].mean()),
        "mean_unlisted_pct": float(win["unlisted_pct"].mean()),
        "mean_nominal_equity_pct": float(win["nominal_equity_pct"].mean()),
        "fees_main": float(fees_col[main].sum()) if len(filled) else 0.0,
        "fees_buffer": float(fees_col[~main].sum()) if len(filled) else 0.0,
        "slippage_main": float(filled.loc[main, "slippage_cost"].sum()) if len(filled) else 0.0,
        "slippage_buffer": float(filled.loc[~main, "slippage_cost"].sum()) if len(filled) else 0.0,
        "buy_filled": int((filled["side"] == "buy").sum()) if len(filled) else 0,
        "sell_filled": int((filled["side"] == "sell").sum()) if len(filled) else 0,
        "not_filled": int(len(tdf) - len(filled)) if len(tdf) else 0,
        "exposure_definition": (
            "tradable = 快照价等于当日原始收盘价；stale = 有价但不等于当日收盘；"
            "missing = 无价或市值非正；nominal_equity = 三者之和（不做可卖性推断）"),
    }


def run_group(group: str) -> dict:
    import dataclasses

    import scripts.research.walkforward_continuous as wc
    from backtest.cnn_adapter import runner as PATCHED
    from backtest.cnn_adapter.predictions import CnnPredictionAdapter

    calendar = PV.load_calendar()
    codes_needed = set()
    for fold in ACCEPTANCE_FOLDS:
        codes_needed |= set(_fold_keys(fold)["code"].astype(str))
    close_frame = PV.load_close_frame(sorted(codes_needed))

    t0 = time.perf_counter()
    score_map, rank_map, buy_map, pool_daily, counts = build_day_maps(
        group, calendar, close_frame)
    print(f"[{group}] day maps ready ({len(score_map)} days, "
          f"{time.perf_counter()-t0:.0f}s) status={counts}", flush=True)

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
    spec = PV.GROUP_SPECS[group]

    def _run_with_pool(**kwargs):
        kwargs["rank_universe_lookup"] = rank_map
        if spec is None:
            kwargs["buy_eligible_lookup"] = None
            kwargs["buy_budget_denominator"] = "actual"
        else:
            kwargs["buy_eligible_lookup"] = buy_map
            kwargs["buy_budget_denominator"] = BUDGET_MODE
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
        cal = [pd.Timestamp(d).date() for d in
               sorted({s.date for s in outcome.result.account_snapshots})]
        held = sorted({c for s in outcome.result.account_snapshots
                       for c in s.positions})
        summary = _save_products(group, out_dir, outcome, cal, held)
        payload["exposure_summary"] = summary
        print(f"[{group}] exposure {json.dumps(summary, ensure_ascii=False)}", flush=True)

    pool_daily.to_parquet(out_dir / "pool_daily.parquet", index=False)
    payload["group"] = group
    payload["budget_denominator"] = "actual" if spec is None else BUDGET_MODE
    payload["status_counts"] = counts
    payload["window_mode"] = None if spec is None else spec["window_mode"]
    payload["unverifiable_policy"] = None if spec is None else spec["policy"]
    (out_dir / "continuous_account.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(f"[{group}] total_return={payload['total_return']:+.6f} "
          f"periods={payload['periods']} ({time.perf_counter()-t0:.0f}s)", flush=True)
    return payload


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--groups", nargs="*", default=PV.GROUPS)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    started = time.time()
    for group in args.groups:
        run_group(group)
    print(f"CONTINUOUS DONE in {time.time()-started:.0f}s", flush=True)


if __name__ == "__main__":
    main()
