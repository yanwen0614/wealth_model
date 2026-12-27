"""Reproducible research pipeline for B4060_p10 (5,215 stocks, 170-col PIT XGBoost).

Stages (run individually or via ``--stage all``):
  1. ``pit``      : Extract strictly T+1 consolidated YTD financial events (报表类型 == 1,
                    known_date = max(实际公告日期, 公告日期), trade_date > known_date)
                    from ``--status-db`` (default ``Z:/prd/quant_data_prd.db``).
  2. ``train``    : Train 3-seed GPU XGBoost ``E3_pit_exp`` (expanding from 2015-07-01)
                    and ``E6_pit_hy`` (half_year) on the prebuilt mmap PIT panel
                    (``--panel-dir``: ``X_f71`` 71 + ``X_extra`` 64 + ``X_pitfin`` 35,
                    open-to-open ``y10``) and blend ``B_40exp_60hy`` across
                    ``F1..F10 + F11 + F12 + F13_POST + OOD_1M``.
  3. ``backtest`` : Run parallel multi-process ``backtest-core`` evaluations (using the
                    merged ~60x warm cache on ``main``) with relative liquidity filter
                    (``cs_log_amt_20d >= min_amt_pct`` and ``raw_price >= min_price``),
                    ``cash_dividend_20pct_stress``, and optional C3 ledger union checks.

Note: Formal execution gates (``st_verification="unverifiable"`` closed-world roster,
full holding-period-differentiated dividend tax ledger) remain unresolved; see
``docs/research/walkforward_b4060_pit_5215_20261226.md`` for full disclosures.
"""
from __future__ import annotations

import argparse
import gc
import json
import sqlite3
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import date as _date
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

from data.labels import rank_ic
from scripts.research import walkforward_eval as wfe
from scripts.research.neighborhood_validation import DEFAULT_BENCHMARK, load_index, slice_window
from scripts.research.walkforward_folds import Fold, half_year_train_start
from scripts.research.walkforward_folds_v2 import FOLD_NAMES_V2, get_fold_v2_for_protocol

DEFAULT_NEW_PARQUET = (
    "Z:/prd/train_data/v14_panel_latest/"
    "train_data_v1_F61-f61148bf_20240101-20261218_ef9c359ab1d2.parquet"
)
DEFAULT_RAW_MARKET_DIR = "Z:/prd/kline/day"
DEFAULT_STATUS_DB = "Z:/prd/quant_data_prd.db"
DEFAULT_INDEX_DIR = "Z:/prd/kline_index/day"
DEFAULT_OUT_ROOT = "logs/b4060_p10_repro"

PIT_RATIO_COLS = [
    "pit_roe_ann", "pit_roa_ann", "pit_net_margin", "pit_gross_margin",
    "pit_debt_to_assets", "pit_ocf_to_assets_ann", "pit_ocf_to_rev",
    "pit_rev_yoy", "pit_np_yoy", "pit_roe_yoy_diff", "pit_nm_yoy_diff",
    "pit_ocfa_yoy_diff", "pit_gm_yoy_diff",
]

EXTRA_FOLDS = {
    "F11": Fold("F11", "2015-07-01", "2025-03-31", "2025-04-01", "2025-09-30", "2025-10-01", "2026-03-31"),
    "F12": Fold("F12", "2015-07-01", "2025-09-30", "2025-10-01", "2026-03-31", "2026-04-01", "2026-09-30"),
    "F13_POST": Fold("F13_POST", "2015-07-01", "2026-03-31", "2026-04-01", "2026-09-30", "2026-10-08", "2026-12-18"),
    "OOD_1M": Fold("OOD_1M", "2015-07-01", "2026-04-30", "2026-05-01", "2026-11-02", "2026-11-19", "2026-12-18"),
}
ALL_FOLDS = [*FOLD_NAMES_V2, "F11", "F12", "F13_POST", "OOD_1M"]


def _daily_centered_rank(values: np.ndarray, dates: np.ndarray) -> np.ndarray:
    df = pd.DataFrame({"d": dates, "v": values})
    r = df.groupby("d", sort=False)["v"].rank(pct=True, method="average") - 0.5
    return r.to_numpy(dtype=np.float32)


def _mean_ic(preds: np.ndarray, y: np.ndarray, dates: np.ndarray) -> float:
    ok = np.isfinite(preds) & np.isfinite(y)
    if not np.any(ok):
        return float("nan")
    df = pd.DataFrame({"d": dates[ok], "p": preds[ok], "y": y[ok]})
    ics = [rank_ic(g["p"].to_numpy(), g["y"].to_numpy()) for _, g in df.groupby("d", sort=False) if len(g) >= 20]
    return float(np.mean(ics)) if ics else float("nan")


def _safe_slice(dates: np.ndarray, s: str, e: str, guard: int = 11) -> np.ndarray:
    i0 = int(np.searchsorted(dates, np.datetime64(s, "D"), side="left"))
    i1 = int(np.searchsorted(dates, np.datetime64(e, "D"), side="right"))
    sd = dates[i0:i1]
    uniq = np.unique(sd)
    if len(uniq) <= guard:
        return np.zeros(0, dtype=np.int64)
    return i0 + np.flatnonzero(sd < uniq[-guard])


def _get_fold(name: str, proto: str) -> Fold:
    if name in EXTRA_FOLDS:
        f = EXTRA_FOLDS[name]
        if proto == "half_year":
            return Fold(f.name, half_year_train_start(f.train_end), f.train_end,
                        f.val_start, f.val_end, f.test_start, f.test_end)
        return f
    return get_fold_v2_for_protocol(name, proto)


def build_pit_events(status_db: str, out_path: Path) -> Path:
    """Extract strictly T+1 consolidated YTD financial events from SQLite."""
    t0 = time.perf_counter()

    def _parse_ymd(s: pd.Series) -> pd.Series:
        return pd.to_datetime(s.astype("Int64").astype(str), format="%Y%m%d", errors="coerce")

    def _load(con: sqlite3.Connection, table: str, cols: list[str]) -> pd.DataFrame:
        sql = f"SELECT {', '.join(cols)}, 报表类型 FROM {table} WHERE 报表类型 IN (1, '1')"
        df = pd.read_sql_query(sql, con).drop(columns=["报表类型"])
        df = df.rename(columns={"证券代码": "code", "报告期": "period_raw",
                                "公告日期": "ann_raw", "实际公告日期": "act_ann_raw"})
        df["period"] = pd.to_numeric(df["period_raw"], errors="coerce")
        df = df.dropna(subset=["code", "period"])
        df["period"] = df["period"].astype(np.int64)
        ann = _parse_ymd(pd.to_numeric(df["ann_raw"], errors="coerce"))
        act = _parse_ymd(pd.to_numeric(df["act_ann_raw"], errors="coerce"))
        df["known_date"] = pd.concat([ann, act], axis=1).max(axis=1)
        df = df.dropna(subset=["known_date"]).drop(columns=["period_raw", "ann_raw", "act_ann_raw"])
        df = df.sort_values(["code", "period", "known_date"]).drop_duplicates(
            ["code", "period", "known_date"], keep="last"
        )
        return df[(df["period"] % 10000).isin([331, 630, 930, 1231])].copy()

    def _div(a: pd.Series, b: pd.Series, eps: float = 1e-6) -> np.ndarray:
        return np.where(np.isfinite(b) & (np.abs(b) > eps), a / b, np.nan)

    con = sqlite3.connect(f"file:{status_db}?mode=ro", uri=True)
    try:
        inc = _load(con, "income", ["证券代码", "报告期", "公告日期", "实际公告日期", "营业收入", "营业成本", "净利润"])
        bs = _load(con, "balance_sheet", ["证券代码", "报告期", "公告日期", "实际公告日期", "资产总计", "负债合计", "股东权益合计"])
        cf = _load(con, "cash_flow", ["证券代码", "报告期", "公告日期", "实际公告日期", "经营活动产生的现金流量净额"])
    finally:
        con.close()

    inc_f = inc.drop_duplicates(["code", "period"], keep="first").rename(
        columns={"营业收入": "rev", "营业成本": "cost", "净利润": "np_total", "known_date": "kd_inc"}
    )
    bs_f = bs.drop_duplicates(["code", "period"], keep="first").rename(
        columns={"资产总计": "assets", "负债合计": "liab", "股东权益合计": "equity", "known_date": "kd_bs"}
    )
    cf_f = cf.drop_duplicates(["code", "period"], keep="first").rename(
        columns={"经营活动产生的现金流量净额": "ocf", "known_date": "kd_cf"}
    )
    ev = inc_f.merge(bs_f, on=["code", "period"], how="inner").merge(cf_f, on=["code", "period"], how="left")
    ev["known_date"] = ev[["kd_inc", "kd_bs", "kd_cf"]].max(axis=1)
    ev = ev.dropna(subset=["known_date"]).drop(columns=["kd_inc", "kd_bs", "kd_cf"])

    mult = 12.0 / ((ev["period"] // 100) % 100).astype(np.float64)
    ev["pit_roe_ann"] = _div(ev["np_total"] * mult, ev["equity"])
    ev["pit_roa_ann"] = _div(ev["np_total"] * mult, ev["assets"])
    ev["pit_net_margin"] = _div(ev["np_total"], ev["rev"])
    ev["pit_gross_margin"] = _div(ev["rev"] - ev["cost"], ev["rev"])
    ev["pit_debt_to_assets"] = _div(ev["liab"], ev["assets"])
    ev["pit_ocf_to_assets_ann"] = _div(ev["ocf"] * mult, ev["assets"])
    ev["pit_ocf_to_rev"] = _div(ev["ocf"], ev["rev"])

    prev = ev[["code", "period", "known_date", "rev", "np_total",
               "pit_roe_ann", "pit_net_margin", "pit_ocf_to_assets_ann", "pit_gross_margin"]].copy()
    prev["period"] = prev["period"] + 10000
    prev = prev.rename(columns={
        "known_date": "prev_kd", "rev": "prev_rev", "np_total": "prev_np",
        "pit_roe_ann": "prev_roe", "pit_net_margin": "prev_nm",
        "pit_ocf_to_assets_ann": "prev_ocfa", "pit_gross_margin": "prev_gm",
    })
    ev = ev.merge(prev, on=["code", "period"], how="left")
    ok_p = ev["prev_kd"].notna() & (ev["prev_kd"] <= ev["known_date"])
    ev["pit_rev_yoy"] = np.where(ok_p & (ev["prev_rev"].abs() > 1e-3), (ev["rev"] - ev["prev_rev"]) / ev["prev_rev"].abs(), np.nan)
    ev["pit_np_yoy"] = np.where(ok_p & (ev["prev_np"].abs() > 1e-3), (ev["np_total"] - ev["prev_np"]) / ev["prev_np"].abs(), np.nan)
    ev["pit_roe_yoy_diff"] = np.where(ok_p, ev["pit_roe_ann"] - ev["prev_roe"], np.nan)
    ev["pit_nm_yoy_diff"] = np.where(ok_p, ev["pit_net_margin"] - ev["prev_nm"], np.nan)
    ev["pit_ocfa_yoy_diff"] = np.where(ok_p, ev["pit_ocf_to_assets_ann"] - ev["prev_ocfa"], np.nan)
    ev["pit_gm_yoy_diff"] = np.where(ok_p, ev["pit_gross_margin"] - ev["prev_gm"], np.nan)
    ev["pit_np_ann"] = ev["np_total"] * mult
    ev["pit_equity"] = ev["equity"]
    ev["pit_rev_ann"] = ev["rev"] * mult
    ev["pit_assets"] = ev["assets"]
    ev["pit_ocf_ann"] = ev["ocf"] * mult
    for col in PIT_RATIO_COLS:
        ev[col] = np.clip(ev[col].astype(np.float64), -10.0, 10.0)
    keep = ["code", "period", "known_date", "pit_np_ann", "pit_equity", "pit_rev_ann", "pit_assets", "pit_ocf_ann", *PIT_RATIO_COLS]
    ev = ev[keep].sort_values(["code", "known_date", "period"]).drop_duplicates(["code", "known_date"], keep="last").reset_index(drop=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ev.to_parquet(out_path, index=False)
    print(f"[pit] Saved {out_path}: {len(ev):,} events, {ev['code'].nunique()} codes ({time.perf_counter()-t0:.1f}s)", flush=True)
    return out_path


def _load_170(panel_dir: Path, rows: np.ndarray) -> np.ndarray:
    return np.hstack([
        np.asarray(np.load(panel_dir / "X_f71.npy", mmap_mode="r")[rows], dtype=np.float32),
        np.asarray(np.load(panel_dir / "X_extra.npy", mmap_mode="r")[rows], dtype=np.float32),
        np.asarray(np.load(panel_dir / "X_pitfin.npy", mmap_mode="r")[rows], dtype=np.float32),
    ])


def _fit_xgb_seeds(dtr: xgb.QuantileDMatrix, dva: xgb.QuantileDMatrix, dte: xgb.DMatrix,
                   seeds: tuple[int, ...] = (42, 123, 2024)) -> np.ndarray:
    out = np.zeros(dte.num_row(), dtype=np.float64)
    for seed in seeds:
        params = {
            "objective": "reg:squarederror", "eval_metric": "rmse",
            "tree_method": "hist", "device": "cuda", "max_bin": 128,
            "learning_rate": 0.05, "max_depth": 6, "subsample": 0.8,
            "colsample_bytree": 0.75, "reg_lambda": 15.0,
            "min_child_weight": 50.0, "seed": seed,
        }
        bst = xgb.train(params, dtr, num_boost_round=550, evals=[(dva, "val")],
                        early_stopping_rounds=30, verbose_eval=False)
        out += bst.predict(dte, iteration_range=(0, bst.best_iteration + 1)).astype(np.float64)
        del bst
    return out / len(seeds)


def train_and_blend(panel_dir: Path, out_root: Path, folds: list[str],
                    w_exp: float = 0.40, w_hy: float = 0.60) -> None:
    """Train E3_pit_exp & E6_pit_hy and blend into B_40exp_60hy predictions."""
    dates = np.load(panel_dir / "dates.npy")
    codes = np.load(panel_dir / "codes.npy")
    y10_m = np.load(panel_dir / "y10.npy", mmap_mode="r")
    preds_dir = out_root / "preds"

    for fn in folds:
        p_exp = preds_dir / "E3_pit_exp" / f"{fn}.npz"
        p_hy = preds_dir / "E6_pit_hy" / f"{fn}.npz"
        p_bld = preds_dir / "B_40exp_60hy" / f"{fn}.npz"
        if p_exp.exists() and p_hy.exists() and p_bld.exists():
            continue
        t0 = time.perf_counter()
        f_exp = _get_fold(fn, "expanding")
        i0 = int(np.searchsorted(dates, np.datetime64(f_exp.test_start, "D"), side="left"))
        i1 = int(np.searchsorted(dates, np.datetime64(f_exp.test_end, "D"), side="right"))
        te_rows = np.arange(i0, i1, dtype=np.int64)
        d_te, c_te = dates[te_rows], codes[te_rows]
        y_te = np.asarray(y10_m[te_rows], dtype=np.float64)
        dte = xgb.DMatrix(_load_170(panel_dir, te_rows))

        for arm, proto, op in (("E3_pit_exp", "expanding", p_exp), ("E6_pit_hy", "half_year", p_hy)):
            if op.exists():
                continue
            op.parent.mkdir(parents=True, exist_ok=True)
            fold = _get_fold(fn, proto)
            tr_idx = _safe_slice(dates, fold.train_start, fold.train_end, 11)
            va_idx = _safe_slice(dates, fold.val_start, fold.val_end, 11)
            y_tr = np.asarray(y10_m[tr_idx], dtype=np.float32)
            ok_tr = np.isfinite(y_tr)
            tr_idx = tr_idx[ok_tr]
            y_tr_r = _daily_centered_rank(y_tr[ok_tr], dates[tr_idx])
            y_va = np.asarray(y10_m[va_idx], dtype=np.float32)
            ok_va = np.isfinite(y_va)
            va_idx = va_idx[ok_va]
            y_va_r = _daily_centered_rank(y_va[ok_va], dates[va_idx])
            x_tr, x_va = _load_170(panel_dir, tr_idx), _load_170(panel_dir, va_idx)
            dtr = xgb.QuantileDMatrix(x_tr, label=y_tr_r, max_bin=128)
            dva = xgb.QuantileDMatrix(x_va, label=y_va_r, ref=dtr, max_bin=128)
            del x_tr, x_va, y_tr_r, y_va_r
            gc.collect()
            pred = _fit_xgb_seeds(dtr, dva, dte)
            score = _daily_centered_rank(pred, d_te).astype(np.float64) * 0.05
            np.savez(op, exp_ret=score, true_ret=y_te, dates=d_te.astype("datetime64[us]"), codes=c_te)
            del dtr, dva
            gc.collect()

        del dte
        p_bld.parent.mkdir(parents=True, exist_ok=True)
        se = _daily_centered_rank(np.load(p_exp)["exp_ret"], d_te).astype(np.float64)
        sh = _daily_centered_rank(np.load(p_hy)["exp_ret"], d_te).astype(np.float64)
        sb = _daily_centered_rank(w_exp * se + w_hy * sh, d_te).astype(np.float64) * 0.05
        np.savez(p_bld, exp_ret=sb, true_ret=y_te, dates=d_te.astype("datetime64[us]"), codes=c_te)
        print(f"[train] {fn} done in {time.perf_counter()-t0:.1f}s | "
              f"blend IC={_mean_ic(sb, y_te, d_te):.4f}", flush=True)


def _bt_worker(args: tuple) -> tuple[str, dict]:
    (fn, panel_dir_s, preds_dir_s, out_dir_s, raw_dir, status_db, index_dir,
     dummy_pq, min_amt_pct, min_price, threshold, write_ledger, tax_policy) = args
    fold = _get_fold(fn, "expanding")
    panel_dir = Path(panel_dir_s)
    meta = json.loads((panel_dir / "meta.json").read_text(encoding="utf-8"))
    dates_all = np.load(panel_dir / "dates.npy", mmap_mode="r")
    codes_all = np.load(panel_dir / "codes.npy", mmap_mode="r")
    x_ext_m = np.load(panel_dir / "X_extra.npy", mmap_mode="r")

    db = np.load(Path(preds_dir_s) / "B_40exp_60hy" / f"{fn}.npz", allow_pickle=True)
    cache, days = slice_window({k: db[k] for k in ("exp_ret", "true_ret", "dates", "codes")},
                               fold.test_start, fold.test_end)
    idx_d, idx_c = load_index(index_dir, DEFAULT_BENCHMARK)
    b_dec = wfe.benchmark_window(idx_d, idx_c, fold.test_start, fold.test_end)
    b_act = wfe.benchmark_window(idx_d, idx_c, str(days[0]), str(days[-1]))
    ctx = wfe.build_fold_execution_context(
        cache, fold_name=fn, index_dates=idx_d, raw_market_dir=raw_dir,
        status_db=status_db, st_policy="roster", corporate_actions=True,
        dividend_tax_policy=tax_policy,
    )
    i_amt = meta["extra_cols"].index("cs_log_amt_20d")
    i_pr = meta["extra_cols"].index("log_raw_price")
    j0 = int(np.searchsorted(dates_all, np.datetime64(str(days[0]), "D"), side="left"))
    j1 = int(np.searchsorted(dates_all, np.datetime64(str(days[-1]), "D"), side="right"))
    amt_pct = np.asarray(x_ext_m[j0:j1, i_amt], dtype=np.float64)
    pr_val = np.exp(np.asarray(x_ext_m[j0:j1, i_pr], dtype=np.float64))
    ok = (amt_pct >= min_amt_pct) & (pr_val >= min_price)
    allowed: dict[_date, set[str]] = {}
    for ds, c, flag in zip(np.asarray(dates_all[j0:j1]).astype(str), np.asarray(codes_all[j0:j1]).astype(str), ok, strict=True):
        if flag:
            allowed.setdefault(_date.fromisoformat(ds), set()).add(c)
    af = {k: frozenset(v) for k, v in allowed.items()}

    def _liq_lookup(day: _date) -> frozenset[str]:
        return af.get(day, frozenset())

    ledger_path = None
    if write_ledger and fn in FOLD_NAMES_V2:
        ld = Path(out_dir_s) / fn
        ld.mkdir(parents=True, exist_ok=True)
        ledger_path = ld / "ledger.jsonl"

    params = {"target_size": 100, "sell_buffer": threshold - 100, "buy_eligible_lookup": _liq_lookup}
    pb = "raw"
    try:
        o = wfe._run_fold_backtest(cache, parquet=dummy_pq, mode="target", context=ctx,
                                   raw_market_dir=raw_dir, fee_mode="historical",
                                   ledger_path=ledger_path, **params)
    except ValueError as exc:
        if "valid range" not in str(exc):
            raise
        pb = "adjusted_fallback"
        o = wfe._run_fold_backtest(cache, parquet=dummy_pq, mode="target", context=None,
                                   raw_market_dir=raw_dir, fee_mode="historical",
                                   ledger_path=ledger_path, **params)
    r = wfe._record(dict(o.account_evaluation), benchmark_declared=b_dec,
                    benchmark_actual=b_act, periods=len(days) - 1,
                    semantics=o.account_semantics, end_state=o.end_state, **params)
    c3_ok = None
    if ledger_path is not None and ledger_path.exists():
        c3 = subprocess.run(
            [sys.executable, "-m", "scripts.research.c3_union_from_ledger", "--ledger", str(ledger_path)],
            capture_output=True, text=True, check=False,
        )
        c3_ok = c3.returncode == 0 and "union > 10 的状态数=0" in c3.stdout
    return fn, {
        "total_return": float(r["total_return"]), "annual": float(r["annual"]),
        "bench_cum": float(b_dec["cumulative"]), "excess": float(r["excess"]),
        "sharpe": float(r["sharpe"]), "mdd": float(r["max_drawdown"]),
        "stale": int(r.get("stale_mark_count", 0)), "price_basis": pb,
        "c3_ok": c3_ok, "pass": bool(r["total_return"] >= 0 and r["excess"] > 0),
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="B4060_p10 5,215-stock PIT XGBoost walkforward pipeline")
    p.add_argument("--stage", choices=("pit", "train", "backtest", "all"), default="backtest")
    p.add_argument("--panel-dir", default="tmp/new_data_20261226/panel_cache")
    p.add_argument("--preds-dir", default=None, help="Defaults to <out-root>/preds")
    p.add_argument("--out-root", default=DEFAULT_OUT_ROOT)
    p.add_argument("--status-db", default=DEFAULT_STATUS_DB)
    p.add_argument("--raw-market-dir", default=DEFAULT_RAW_MARKET_DIR)
    p.add_argument("--index-dir", default=DEFAULT_INDEX_DIR)
    p.add_argument("--new-parquet", default=DEFAULT_NEW_PARQUET)
    p.add_argument("--threshold", type=int, default=1000, help="Exit rank threshold (1000 or 1200)")
    p.add_argument("--min-amt-pct", type=float, default=0.10, help="Drop bottom p of daily amt_20d")
    p.add_argument("--min-price", type=float, default=2.0, help="Minimum raw price (RMB)")
    p.add_argument("--tax-policy", choices=("pretax", "cash_dividend_20pct_stress"),
                   default="cash_dividend_20pct_stress")
    p.add_argument("--folds", nargs="+", default=ALL_FOLDS)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--write-ledger", action="store_true")
    args = p.parse_args(argv)

    out_root = Path(args.out_root)
    panel_dir = Path(args.panel_dir)
    preds_dir = Path(args.preds_dir) if args.preds_dir else (out_root / "preds")
    out_root.mkdir(parents=True, exist_ok=True)

    if args.stage in ("pit", "all"):
        build_pit_events(args.status_db, out_root / "pit_financial_events.parquet")
    if args.stage in ("train", "all"):
        train_and_blend(panel_dir, out_root, args.folds)
    if args.stage in ("backtest", "all"):
        tasks = [
            (fn, str(panel_dir), str(preds_dir), str(out_root), args.raw_market_dir,
             args.status_db, args.index_dir, args.new_parquet, args.min_amt_pct,
             args.min_price, args.threshold, args.write_ledger, args.tax_policy)
            for fn in args.folds
        ]
        results: dict[str, dict] = {}
        with ProcessPoolExecutor(max_workers=min(args.workers, len(tasks))) as pool:
            futs = [pool.submit(_bt_worker, t) for t in tasks]
            for fut in as_completed(futs):
                fn, r = fut.result()
                results[fn] = r
                print(f"  [{fn}] cum={r['total_return']*100:+6.2f}% vs {r['bench_cum']*100:+6.2f}% | "
                      f"exc={r['excess']*100:+6.1f}pp mdd={r['mdd']*100:4.1f}% st={r['stale']} "
                      f"{r['price_basis']} {'PASS' if r['pass'] else 'FAIL'}", flush=True)
        out_json = out_root / f"summary_p{int(args.min_amt_pct*100)}_t{args.threshold}.json"
        out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
        v2_rows = [results[f] for f in FOLD_NAMES_V2 if f in results]
        if v2_rows:
            print(f"\nSummary ({out_json}): {sum(r['pass'] for r in v2_rows)}/{len(v2_rows)} PASS | "
                  f"pos_exc={sum(r['excess']>0 for r in v2_rows)}/{len(v2_rows)} | "
                  f"med_ann={np.median([r['annual'] for r in v2_rows])*100:+.1f}% | "
                  f"med_exc={np.median([r['excess'] for r in v2_rows])*100:+.1f}pp | "
                  f"stale={sum(r['stale'] for r in v2_rows)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
