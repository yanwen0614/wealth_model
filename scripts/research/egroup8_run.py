"""E 组四组 × 全八折回测（F1–F8，共 4 组 × 8 折）。

四组定义见 ``docs/research/NEXT_EXPERIMENT_PLAN.md`` §6.2：
  B0 = U0 + 原分数 S
  E1 = UD + 原分数 S
  E2 = U0 + 残差 SR
  E3 = UD + 残差 SR
另加 ``raw`` 直通对照（不注入任何股票池与分数），用于逐折核对冻结 D0 基线。

交易语义（§6.2）：
- 所有组在 **U0** 上产生完整排名，``u0_rank <= 100`` 进入买入带，
  ``u0_rank > 600`` 触发卖出；
- UD 过滤只作用**新买入**，不强制卖出旧仓；
- 候选不足时持现金，不降低门槛补满 10 只 → ``buy_budget_denominator="pre_filter"``。

产物：``logs/egroup8/``，每折每组一个 json + 汇总 json。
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

from backtest.cnn_adapter.residual_scoring import (  # noqa: E402
    build_defensive_universe_ud,
    build_universe_u0,
    rank_within_universe,
    residualize_scores,
)
from config.defaults import DEFAULT_PARQUET  # noqa: E402
from scripts.research import perm6_run as M  # noqa: E402
from scripts.research.walkforward_eval import (  # noqa: E402
    DEFAULT_BENCHMARK,
    DEFAULT_INDEX_DIR_WIN,
    DEFAULT_RAW_MARKET_DIR,
    DEFAULT_STATUS_DB,
    build_fold_execution_context,
    load_index,
    slice_window,
)
from scripts.research.walkforward_folds import get_fold  # noqa: E402
from scripts.run_backtest import load_preds  # noqa: E402

PREDS_ROOT = Path("logs/walkforward_d0_fullcalendar")
FROZEN_BT = Path("logs/walkforward_d0_fullcalendar_bt")
OUT = Path("logs/egroup8")
INITIAL_CAPITAL = 1_000_000.0
RAW_AMOUNT_DIVISOR = 100000.0
FOLDS = [f"F{i}" for i in range(1, 9)]
GROUPS = ["raw", "B0", "E1", "E2", "E3"]
BUY_BAND = 100
SELL_BUFFER = 500

# 上市交易日数：从数据起点计算，不能用窗口起点（否则老股会被误判为新股）。
LISTING_CALENDAR_START = pd.Timestamp("2013-01-01")


MARKET_CACHE = Path("logs/egroup8/raw_market.parquet")
MARKET_CACHE_START = pd.Timestamp("2021-08-01")
MARKET_CACHE_END = pd.Timestamp("2025-11-30")


def load_market_frame(codes, start, end) -> pd.DataFrame:
    """原始日线（未复权价 + 成交额元）。全部折次共用一份缓存，避免重复扫描。"""
    if MARKET_CACHE.is_file():
        raw = pd.read_parquet(MARKET_CACHE)
        raw["date"] = pd.to_datetime(raw["date"]).dt.normalize()
        sub = raw[(raw["date"] >= pd.Timestamp(start)) & (raw["date"] <= pd.Timestamp(end))
                  & raw["code"].isin(set(codes))]
        print(f"  market cache hit rows={len(sub)}", flush=True)
        return sub.reset_index(drop=True)

    import glob

    files = sorted(glob.glob("Z:/dev/kline/day/*.parquet"))
    print(f"  building market cache from {len(files)} files...", flush=True)
    rows = []
    t0 = time.perf_counter()
    for i, path in enumerate(files, 1):
        try:
            frame = pd.read_parquet(path, columns=["code", "kline_time", "close", "amount"])
        except Exception:  # noqa: BLE001, S112 - 个别 parquet 损坏时跳过该标的
            continue
        frame = frame[(frame["kline_time"] >= MARKET_CACHE_START)
                      & (frame["kline_time"] <= MARKET_CACHE_END)]
        if len(frame):
            rows.append(frame)
        if i % 1000 == 0:
            print(f"    {i}/{len(files)} {time.perf_counter()-t0:.0f}s", flush=True)
    raw = pd.concat(rows, ignore_index=True)
    out = pd.DataFrame({
        "date": pd.to_datetime(raw["kline_time"]).dt.normalize(),
        "code": raw["code"].astype(str),
        "raw_close": raw["close"].astype(float),
        "amount": raw["amount"].astype(float) / RAW_AMOUNT_DIVISOR,
    })
    MARKET_CACHE.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(MARKET_CACHE, index=False)
    print(f"  market cache built rows={len(out)} -> {MARKET_CACHE}", flush=True)
    return out[(out["date"] >= pd.Timestamp(start)) & (out["date"] <= pd.Timestamp(end))
               & out["code"].isin(set(codes))].reset_index(drop=True)


LISTING_CACHE = Path("logs/egroup8/listing_days.parquet")


TOT_SHARE_CACHE = Path("logs/egroup8/tot_share.parquet")
_TOT_SHARE_MEM: dict = {}


def load_tot_share(codes, start, end) -> pd.DataFrame:
    """TOT_SHARE（万股）。全表只读一次，进程内复用。"""
    if "frame" not in _TOT_SHARE_MEM:
        if TOT_SHARE_CACHE.is_file():
            frame = pd.read_parquet(TOT_SHARE_CACHE)
        else:
            frame = pd.read_parquet(DEFAULT_PARQUET,
                                    columns=["code", "kline_time", "TOT_SHARE"])
            frame = pd.DataFrame({
                "date": pd.to_datetime(frame["kline_time"]).dt.normalize(),
                "code": frame["code"].astype(str),
                "tot_share": frame["TOT_SHARE"].astype(float),
            })
            TOT_SHARE_CACHE.parent.mkdir(parents=True, exist_ok=True)
            frame.to_parquet(TOT_SHARE_CACHE, index=False)
        frame["date"] = pd.to_datetime(frame["date"]).dt.normalize()
        _TOT_SHARE_MEM["frame"] = frame
    frame = _TOT_SHARE_MEM["frame"]
    return frame[(frame["code"].isin(set(codes)))
                 & (frame["date"] >= pd.Timestamp(start))
                 & (frame["date"] <= pd.Timestamp(end))].reset_index(drop=True)


def build_listing_days(codes, dates) -> pd.DataFrame:
    """每只股票截至 t 的上市市场交易日数（含当日）。

    口径：``stock_basic.listdate``（首次上市日）+ SSE 交易日历序号差 +1。
    不用行情首条记录推上市日（停牌/退市会污染），也不从窗口起点起算
    （否则老股会被误判为新股）。
    """
    import sqlite3

    con = sqlite3.connect(f"file:{DEFAULT_STATUS_DB}?mode=ro", uri=True)
    try:
        cal = pd.read_sql_query(
            "select distinct trade_date from trade_calendar where exchange='SSE' "
            "order by trade_date", con)
        basic = pd.read_sql_query("select market_code, listdate from stock_basic", con)
    finally:
        con.close()

    cal_days = pd.to_datetime(cal["trade_date"].astype(str)).sort_values().to_numpy()
    day_pos = {day: i for i, day in enumerate(cal_days)}
    list_pos = {}
    for code, raw in zip(basic["market_code"].astype(str), basic["listdate"]):
        try:
            stamp = pd.Timestamp(str(int(raw)))
        except (TypeError, ValueError):
            continue
        pos = day_pos.get(stamp)
        if pos is not None:
            list_pos[code] = pos

    wanted = sorted({pd.Timestamp(d).normalize() for d in dates})
    records = []
    for day in wanted:
        pos = day_pos.get(day)
        if pos is None:
            continue
        for code in codes:
            start = list_pos.get(code)
            if start is None or start > pos:
                continue
            records.append({"date": day, "code": code,
                            "listing_trade_days": float(pos - start + 1)})
    return pd.DataFrame(records, columns=["date", "code", "listing_trade_days"])


def build_group_frames(cache, market_full, listing) -> dict:
    dates = np.asarray(cache["dates"])
    codes = np.asarray(cache["codes"]).astype(str)
    scores = np.asarray(cache["exp_ret"], dtype=float)
    ok = np.isfinite(scores)
    preds_df = pd.DataFrame({
        "date": pd.to_datetime(dates[ok]).normalize(),
        "code": codes[ok],
        "exp_ret": scores[ok],
    })
    u0 = build_universe_u0(preds_df, market_full)
    ud = build_defensive_universe_ud(u0, market_full, listing)
    resid = residualize_scores(ud)
    return {
        "B0": rank_within_universe(resid, "exp_ret", None),
        "E1": rank_within_universe(resid, "exp_ret", "in_ud"),
        "E2": rank_within_universe(resid, "residual_score", None),
        "E3": rank_within_universe(resid, "residual_score", "in_ud"),
    }


def _lookups(frame, score_col):
    """返回 (rank_universe_lookup, buy_eligible_lookup)。

    排名宇宙始终是 U0（``u0_rank`` 非空的行），分数用组内分数列。
    ``rank_universe_lookup`` 只用于把适配器的排名限制在 U0；
    实际分数注入走 ``residual_scoring`` 产出的 score 映射（见 run_group）。
    """
    rank_universe = {pd.Timestamp(d).date(): frozenset(g.loc[g["u0_rank"].notna(), "code"])
                     for d, g in frame.groupby("date")}
    buy_eligible = {pd.Timestamp(d).date(): frozenset(g.loc[g["buy_eligible"], "code"])
                    for d, g in frame.groupby("date")}
    return rank_universe, buy_eligible


def run_group(*, group, cache, context, frames) -> dict:
    """跑一组：B0/E2 只用分数注入；E1/E3 另加买入可选性过滤。"""
    import dataclasses

    from backtest.cnn_adapter.predictions import CnnPredictionAdapter

    kwargs = {}
    if group != "raw":
        frame = frames[group]
        score_col = "exp_ret" if group in ("B0", "E1") else "residual_score"
        score_by_key = {
            (pd.Timestamp(d).date(), code): float(v)
            for d, code, v in zip(frame["date"], frame["code"], frame[score_col],
                                  strict=True)
        }

        class _ScoredAdapter(CnnPredictionAdapter):
            def predictions_for_date(self, trading_date):
                base = super().predictions_for_date(trading_date)
                out = []
                for pred in base:
                    value = score_by_key.get((trading_date, pred.instrument_id))
                    if value is None:
                        continue
                    out.append(dataclasses.replace(pred, value=value))
                return tuple(sorted(out, key=lambda p: (-p.value, p.instrument_id)))

        rank_universe, buy_eligible = _lookups(frame, score_col)
        kwargs = {
            "prediction_adapter_factory": _ScoredAdapter,
            "rank_universe_lookup": rank_universe,
            "buy_eligible_lookup": buy_eligible,
            "buy_budget_denominator": "pre_filter",
        }

    t0 = time.perf_counter()
    outcome = _run_with_adapter(cache=cache, context=context, group=group, **kwargs)
    elapsed = time.perf_counter() - t0
    return extract_metrics(group, outcome, elapsed)


def _run_with_adapter(*, cache, context, group, prediction_adapter_factory=None,
                      **kwargs):
    import backtest.cnn_adapter.runner as R

    original = R.CnnPredictionAdapter
    if prediction_adapter_factory is not None:
        R.CnnPredictionAdapter = prediction_adapter_factory
    try:
        return M._run_fold_backtest(
            cache, parquet=DEFAULT_PARQUET, mode="target", context=context,
            raw_market_dir=DEFAULT_RAW_MARKET_DIR, fee_mode="historical",
            target_size=BUY_BAND, sell_buffer=SELL_BUFFER, **kwargs)
    finally:
        R.CnnPredictionAdapter = original


def extract_metrics(group: str, outcome, elapsed: float) -> dict:
    ev = outcome.evaluation_date
    ev_date = ev or outcome.result.account_snapshots[-1].date
    snaps = [s for s in outcome.result.account_snapshots if s.date <= ev_date]
    sem = dict(outcome.account_semantics or {})

    nav_end = float(snaps[-1].nav)
    total_return = float(sem.get("nav_total_return", nav_end / INITIAL_CAPITAL - 1.0))
    periods = len(snaps) - 1

    trades = list(outcome.result.trades)
    filled = [t for t in trades if t.status.value in ("filled", "forced_exit")]
    filled_in = [t for t in filled if t.execution_time.date() <= ev_date]
    not_filled = [t for t in trades if t.status.value not in ("filled", "forced_exit")]

    # 日度暴露：占用 = code 并集（持仓 ∪ 未上市送转权益）。
    # 名义股票市值 = 全部持仓 market_value 合计（含陈旧 mark），与「当日有效报价」
    # 是两个不同口径；逐日 tradable/stale 拆分需要当日行情比对，独立折未落盘。
    daily = []
    peak_occ = 0
    for s in snaps:
        held = {c for c, p in s.positions.items() if p.shares > 0}
        unl = {e.instrument_id for e in s.unlisted_entitlements.values() if e.shares > 0}
        peak_occ = max(peak_occ, len(held | unl))
        nav = float(s.nav)
        mv = sum(float(p.market_value or 0.0) for p in s.positions.values())
        unlisted_mv = float(sum(float(e.market_value) for e in s.unlisted_entitlements.values()))
        cash = float(s.cash) + float(s.receivables_value)
        daily.append({"nav": nav, "mv": mv, "cash": cash, "unlisted_mv": unlisted_mv,
                      "n_held": len(held)})
    navs = np.array([d["nav"] for d in daily], dtype=float)
    avg_nav = float(navs.mean()) if len(navs) else 0.0
    amt = float(sum(abs(t.amount) for t in filled_in))
    # 费用/滑点按主窗与缓冲期分列：主窗 = execution_date <= 评估日。
    fees_main = float(sum(t.commission + t.stamp_tax + t.transfer_fee for t in filled_in))
    fees_buffer = float(sum(t.commission + t.stamp_tax + t.transfer_fee
                            for t in filled if t not in set(filled_in)))
    slip_main = float(sum(t.slippage_cost for t in filled_in))
    slip_buffer = float(sum(t.slippage_cost for t in filled if t not in set(filled_in)))

    # 陈旧/缺失：期末终值状态
    end_state = outcome.end_state or {}
    positions = (end_state.get("positions") or {}) if isinstance(end_state, dict) else {}
    delisted = list(sem.get("delisted_or_suspended", []))
    stale_mv_end = float(sum(float(d.get("market_value", 0.0)) for d in delisted))

    return {
        "group": group,
        "evaluation_date": str(ev_date),
        "snapshots": len(snaps),
        "periods": periods,
        "nav_end": nav_end,
        "total_return": total_return,
        "cash_pct_mean": float(np.mean([d["cash"] / d["nav"] for d in daily if d["nav"]])),
        # 名称严格对应口径：这是「全部持仓市值（含陈旧资产）占 NAV」的日均值，
        # 不等于「当日有效报价」或「可卖仓位」。日度 tradable/stale 拆分需
        # 逐日行情比对，独立折未落盘（见报告中「未取」）。
        "nominal_equity_pct_mean": float(np.mean([d["mv"] / d["nav"]
                                                  for d in daily if d["nav"]])),
        "stale_mv_end": stale_mv_end,
        "stale_pct_end": stale_mv_end / nav_end if nav_end else float("nan"),
        "peak_occupancy": peak_occ,
        "turnover_engine": amt / (2.0 * avg_nav) if avg_nav > 0 else 0.0,
        "traded_amount_in_window": amt,
        "avg_nav": avg_nav,
        "buy_filled": sum(1 for t in filled if t.side.value == "buy"),
        "sell_filled": sum(1 for t in filled if t.side.value == "sell"),
        "not_filled": len(not_filled),
        "not_filled_reasons": _counter(t.reason.value if t.reason is not None else "none"
                                       for t in not_filled),
        # 分列主窗 / 缓冲期；全运行值单独给，避免混用。
        "fees_main": fees_main,
        "fees_buffer": fees_buffer,
        "fees_full_run": fees_main + fees_buffer,
        "slippage_main": slip_main,
        "slippage_buffer": slip_buffer,
        "slippage_full_run": slip_main + slip_buffer,
        "cost_window_definition": (
            "main = execution_date <= evaluation_date; buffer = after; "
            "full_run = 全部 filled 成交（含期末清算缓冲期）"),
        "end_positions": len([p for p in positions.values()
                              if isinstance(p, dict) and p.get("shares", 0) > 0]),
        "engine_sec": round(elapsed, 2),
        "_buys": sorted((t.execution_time.date(), t.instrument_id)
                        for t in filled if t.side.value == "buy"),
        "config_hash": outcome.config_hash,
    }


def _counter(values) -> dict:
    out: dict = {}
    for v in values:
        out[str(v)] = out.get(str(v), 0) + 1
    return out


def run_fold(fold_name: str, groups) -> dict:
    fold = get_fold(fold_name)
    preds = load_preds(str(PREDS_ROOT / fold_name / "preds.npz"))
    cache, _days = slice_window(preds, fold.test_start, fold.test_end)
    index_dates, _ = load_index(DEFAULT_INDEX_DIR_WIN, DEFAULT_BENCHMARK)
    context = build_fold_execution_context(
        cache, fold_name=fold.name, index_dates=index_dates,
        raw_market_dir=DEFAULT_RAW_MARKET_DIR, status_db=DEFAULT_STATUS_DB,
        st_policy="roster", corporate_actions=True)

    codes = sorted({str(c) for c in np.asarray(cache["codes"])})
    signal_dates = pd.to_datetime(np.asarray(cache["dates"])).normalize()
    start = signal_dates.min() - pd.Timedelta(days=120)
    end = signal_dates.max()

    print(f"[{fold_name}] loading market data ({len(codes)} codes)...", flush=True)
    t_load = time.perf_counter()
    market = load_market_frame(codes, start, end)
    tot_share = load_tot_share(codes, start, end)
    market_full = market.merge(tot_share, on=["date", "code"], how="inner")
    listing = build_listing_days(codes, np.sort(pd.unique(signal_dates)))
    print(f"[{fold_name}] market {len(market)} tot_share {len(tot_share)} "
          f"merged {len(market_full)} listing {len(listing)} "
          f"({time.perf_counter()-t_load:.0f}s)", flush=True)

    frames = build_group_frames(cache, market_full, listing)
    b0 = frames["B0"]
    coverage = {
        "n_u0_rows": int(len(b0)),
        "n_signal_days": int(b0["date"].nunique()),
        "mean_u0_per_day": float(b0.groupby("date").size().mean()),
        "mean_ud_per_day": float(b0.groupby("date")["in_ud"].sum().mean()),
        "ud_share_of_u0": float(b0["in_ud"].mean()),
        "u0_coverage_vs_raw": float(len(b0) / max(len(np.isfinite(
            np.asarray(cache["exp_ret"], dtype=float))), 1)),
    }
    print(f"[{fold_name}] coverage {json.dumps(coverage)}", flush=True)

    results = {}
    for group in groups:
        print(f"[{fold_name}/{group}] running...", flush=True)
        results[group] = run_group(group=group, cache=cache, context=context, frames=frames)
        r = results[group]
        print(f"[{fold_name}/{group}] ret={r['total_return']:+.6f} "
              f"turn={r['turnover_engine']:.3f} peak={r['peak_occupancy']} "
              f"buys={r['buy_filled']} fees={r['fees']:.0f} {r['engine_sec']}s", flush=True)

    base = set(results.get("B0", {}).get("_buys", []))
    diffs = {}
    for group, res in results.items():
        cur = set(res["_buys"])
        diffs[group] = {
            "n_buys": len(res["_buys"]),
            "n_same_as_B0": len(cur & base),
            "n_only_this_group": len(cur - base),
            "n_only_in_B0": len(base - cur),
        }
    # 冻结基线核对
    ref_path = FROZEN_BT / fold_name / "backtest.json"
    frozen = json.loads(ref_path.read_text(encoding="utf-8")) if ref_path.is_file() else None
    frozen_ret = (frozen["primary"]["target"]["total_return"] if frozen else None)
    raw_ret = results.get("raw", {}).get("total_return")
    return {
        "fold": fold_name,
        "window": [str(signal_dates.min().date()), str(signal_dates.max().date())],
        "buy_band": BUY_BAND,
        "sell_threshold": BUY_BAND + SELL_BUFFER,
        "coverage": coverage,
        "groups": {g: {k: v for k, v in r.items() if not k.startswith("_")}
                   for g, r in results.items()},
        "new_buy_set_diff_vs_B0": diffs,
        "raw_vs_frozen": {
            "raw_total_return": raw_ret,
            "frozen_total_return": frozen_ret,
            "abs_diff": abs(raw_ret - frozen_ret) if raw_ret is not None
            and frozen_ret is not None else None,
            "bitwise_equal": (raw_ret == frozen_ret) if raw_ret is not None
            and frozen_ret is not None else None,
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", nargs="*", default=FOLDS)
    ap.add_argument("--groups", nargs="*", default=GROUPS)
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()

    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)
    started = time.time()
    for fold_name in args.folds:
        target = out_root / f"{fold_name}.json"
        if target.is_file():
            existing = json.loads(target.read_text(encoding="utf-8"))
            have = set(existing.get("groups", {}))
            if set(args.groups).issubset(have):
                print(f"[{fold_name}] skip (already has {sorted(have)})", flush=True)
                continue
        payload = run_fold(fold_name, args.groups)
        target.write_text(json.dumps(payload, ensure_ascii=False, indent=1, default=str),
                          encoding="utf-8")
        print(f"[{fold_name}] written {target} ({time.time()-started:.0f}s elapsed)",
              flush=True)
    print(f"ALL DONE in {time.time()-started:.0f}s", flush=True)


if __name__ == "__main__":
    main()
