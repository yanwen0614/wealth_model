"""Tier 2E: Macro, leverage, rates/ERP, style, industry & block-trading evaluation.

Tests whether adding five ready-made exogenous data sources (strictly read-only
from ``Z:/prd/``, pure CPU, zero GPU usage) genuinely improves out-of-sample
predictability of ``cash_rank_t``, ``p10ew_pos10``, ``hs300_pos10``, and
``B4060 Top100`` timing / hurdle targets beyond ``DAILY_BASE_FEATURES``.

Sources & causality rules:
  1. ``margin``    : ``margin_summary`` (SSE+SZSE), reconciled against
                     ``margin_detail`` (A-share equity sum); 2026 gaps patched
                     via ``margin_detail`` multiplicative ratio scaling (no
                     silent zero-fill). Strictly T+1 lagged (``shift(1)``).
  2. ``rates_erp`` : ``treasury_yield`` (% units), aligned ``asof backward``
                     to SSE trading dates with explicit ffill gap audit;
                     ``pit_erp = cs_pit_ep_med - y10/100``.
  3. ``style_idx`` : ``Z:/prd/kline_index/day/*.parquet`` (<= t close; bad
                     ``close <= 0`` bars replaced with NaN and ffilled).
  4. ``industry``  : ``industry_daily`` (``801%`` indices, 31 SW L1) + static
                     defensive/cyclical map from ``industry_base_info``.
  5. ``block``     : ``block_trading`` (excluding ``记录类型='touch'``) joined
                     to raw unadjusted ``kline/day`` close; strictly T+1 lagged
                     (``shift(1)``) with ffill on tail gap dates.

All stages write under ``logs/cash_policy_20261226/`` without touching
``config/defaults.py``, ``train.py``, or ``backtest/cnn_adapter/``.
"""
from __future__ import annotations

import argparse
import json
import math
import sqlite3
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import xgboost as xgb
from scipy.stats import norm, spearmanr
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.preprocessing import StandardScaler

from scripts.research.eval_cash_policy_b4060 import (
    DAILY_BASE_FEATURES,
    DAILY_PORTFOLIO_EXTRA_FEATURES,
    DEFAULT_INDEX_DIR,
    DEFAULT_NEW_PARQUET,
    DEFAULT_OUT_DIR,
    DEFAULT_PANEL_DIR,
    DEFAULT_PREDS_ROOT,
    DEFAULT_RAW_MARKET_DIR,
    DEFAULT_STATUS_DB,
    GUARD_DAYS,
    R_CASH_ANN,
    R_HURDLE_10D,
    _apply_hysteresis,
    _safe_auc,
    _safe_brier,
    _summarize_vs_baseline,
    _tier2ac_worker,
)
from scripts.research.walkforward_b4060_pit import ALL_FOLDS, _get_fold
from scripts.research.walkforward_folds_v2 import FOLD_NAMES_V2

FEATURE_GROUPS: dict[str, list[str]] = {
    "margin": [
        "mg_bal_chg_5d",
        "mg_bal_chg_20d",
        "mg_bal_chg_60d",
        "mg_bal_z252",
        "mg_buy_to_amt",
        "mg_net_buy_to_amt",
        "mg_short_ratio",
        "mg_short_ratio_chg20d",
    ],
    "rates_erp": [
        "ty_y10",
        "ty_y2",
        "ty_m3",
        "ty_s_10_1",
        "ty_s_10_2",
        "ty_s_10_m3",
        "ty_s_30_10",
        "ty_y10_chg20",
        "ty_y10_chg60",
        "ty_s_10_2_chg20",
        "pit_erp",
        "pit_erp_z252",
        "pit_erp_z504",
        "pit_erp_chg20",
        "pit_erp_chg60",
    ],
    "style_idx": [
        "st_sz_1000_50_5d",
        "st_sz_1000_50_20d",
        "st_sz_1000_50_60d",
        "st_gz_2000_300_5d",
        "st_gz_2000_300_20d",
        "st_gz_2000_300_60d",
        "st_div_cyb_20d",
        "st_div_cyb_60d",
        "st_val_gro_20d",
        "st_val_gro_60d",
        "st_eq_bond_20d",
        "st_eq_bond_60d",
    ],
    "industry": [
        "ind_above_ma20",
        "ind_above_ma60",
        "ind_l1_above_ma20",
        "ind_l1_above_ma60",
        "ind_l1_ret_disp",
        "ind_l1_corr_20d",
        "ind_def_cyc_20d",
    ],
    "block": [
        "blk_wdisc_1d",
        "blk_wdisc_20d",
        "blk_edisc_20d",
        "blk_amt_ratio_1d",
        "blk_amt_ratio_20d",
    ],
}

ALL_NEW_FEATURES = [c for cols in FEATURE_GROUPS.values() for c in cols]

FEATURE_SETS: dict[str, list[str]] = {
    "BASE": list(DAILY_BASE_FEATURES),
    "P_margin": [*DAILY_BASE_FEATURES, *FEATURE_GROUPS["margin"]],
    "P_rates_erp": [*DAILY_BASE_FEATURES, *FEATURE_GROUPS["rates_erp"]],
    "P_style_idx": [*DAILY_BASE_FEATURES, *FEATURE_GROUPS["style_idx"]],
    "P_industry": [*DAILY_BASE_FEATURES, *FEATURE_GROUPS["industry"]],
    "P_block": [*DAILY_BASE_FEATURES, *FEATURE_GROUPS["block"]],
    "P_ALL_5": [*DAILY_BASE_FEATURES, *ALL_NEW_FEATURES],
    "NEW_ONLY": list(ALL_NEW_FEATURES),
}


def _rolling_z(s: pd.Series, window: int, min_periods: int = 60) -> pd.Series:
    mu = s.rolling(window, min_periods=min_periods).mean()
    sd = s.rolling(window, min_periods=min_periods).std()
    return (s - mu) / sd.replace(0.0, np.nan)


def _norm_ymd(s: pd.Series) -> pd.Series:
    return pd.to_datetime(s.astype(str).str.slice(0, 8), format="%Y%m%d", errors="coerce").dt.strftime("%Y-%m-%d")


def _load_index_clean(index_dir: Path, code: str) -> tuple[pd.DataFrame, int]:
    tbl = pq.read_table(index_dir / f"{code}.parquet", columns=["kline_time", "close", "amount"])
    df = pd.DataFrame(
        {
            "date": pd.to_datetime(tbl.column("kline_time").to_numpy()).strftime("%Y-%m-%d"),
            "close": np.asarray(tbl.column("close").to_numpy(), dtype=np.float64),
            "amount": np.asarray(tbl.column("amount").to_numpy(), dtype=np.float64),
        }
    ).sort_values("date").drop_duplicates("date", keep="last").reset_index(drop=True)
    bad = int((~np.isfinite(df["close"]) | (df["close"] <= 0.0)).sum())
    df.loc[df["close"] <= 0.0, "close"] = np.nan
    df["close"] = df["close"].ffill()
    df["amount"] = df["amount"].where(df["amount"] > 0.0, np.nan)
    return df, bad


def _build_market_turnover(index_dir: Path, cal_dates: list[str]) -> pd.Series:
    sh, _ = _load_index_clean(index_dir, "000001.SH")
    sz, _ = _load_index_clean(index_dir, "399001.SZ")
    m = pd.DataFrame({"date": cal_dates})
    m = m.merge(sh[["date", "amount"]].rename(columns={"amount": "amt_sh"}), on="date", how="left")
    m = m.merge(sz[["date", "amount"]].rename(columns={"amount": "amt_sz"}), on="date", how="left")
    # Z:/prd kline_index/day stores amount scaled by 1e5 relative to RMB
    # (verified vs 600519.SH shares*close and margin_summary RMB buy volume).
    tot = (m["amt_sh"].fillna(0.0) + m["amt_sz"].fillna(0.0)) / 1e5
    return tot.where(tot > 0.0, np.nan).ffill()


def _build_margin_features(
    con: sqlite3.Connection,
    cal_dates: list[str],
    mkt_amt: pd.Series,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    ms = pd.read_sql_query(
        "SELECT 交易日期, 市场, 融资融券余额, 融资买入金额, 融券余额, 融资偿还金额 "
        "FROM margin_summary WHERE 市场 IN ('SSE', 'SZSE')",
        con,
    )
    ms["date"] = _norm_ymd(ms["交易日期"])
    ms_cnt = ms.groupby("date")["市场"].nunique()
    ms_d = (
        ms.groupby("date")[["融资融券余额", "融资买入金额", "融券余额", "融资偿还金额"]]
        .sum(min_count=2)
        .rename(
            columns={
                "融资融券余额": "s_rzrq",
                "融资买入金额": "s_buy",
                "融券余额": "s_rq",
                "融资偿还金额": "s_repay",
            }
        )
    )
    ms_d["n_mkt"] = ms_cnt
    ms_d = ms_d[ms_d["n_mkt"] == 2].drop(columns=["n_mkt"])

    md = pd.read_sql_query(
        "SELECT 交易日期, COUNT(*) AS n_codes, SUM(融资融券余额) AS d_rzrq, SUM(融资买入金额) AS d_buy, "
        "SUM(融券余额) AS d_rq, SUM(融资偿还金额) AS d_repay "
        "FROM margin_detail GROUP BY 交易日期",
        con,
    )
    md["date"] = _norm_ymd(md["交易日期"])
    md = md.drop(columns=["交易日期"]).set_index("date").sort_index()
    # Drop partial-market margin_detail days (e.g. 2026-07-30 / 2026-09-17 missing SZSE).
    med_nc = md["n_codes"].rolling(60, min_periods=10, center=False).median().bfill()
    partial_mask = md["n_codes"] < 0.80 * med_nc
    dropped_partial_dates = md.index[partial_mask].tolist()
    md = md.loc[~partial_mask].drop(columns=["n_codes"])

    panel = pd.DataFrame({"date": cal_dates}).set_index("date").join(ms_d, how="left").join(md, how="left")
    panel["mkt_amt"] = mkt_amt.to_numpy(dtype=np.float64)

    # Reconcile overlap before patching.
    ov = panel.dropna(subset=["s_rzrq", "d_rzrq"]).copy()
    ov_s_chg = ov["s_rzrq"].pct_change(1)
    ov_d_chg = ov["d_rzrq"].pct_change(1)
    ok_chg = np.isfinite(ov_s_chg) & np.isfinite(ov_d_chg)
    chg_corr = float(np.corrcoef(ov_s_chg[ok_chg], ov_d_chg[ok_chg])[0, 1]) if ok_chg.sum() > 10 else float("nan")
    rel_gap = (ov["s_rzrq"] - ov["d_rzrq"]).abs() / ov["s_rzrq"]
    # Also check buy ratio overlap correlation.
    ok_b = ov["s_buy"].notna() & ov["d_buy"].notna() & (ov["s_buy"] > 0) & (ov["d_buy"] > 0)
    buy_corr = float(np.corrcoef(ov.loc[ok_b, "s_buy"], ov.loc[ok_b, "d_buy"])[0, 1]) if ok_b.sum() > 10 else float("nan")

    # Patch missing SSE/SZSE margin_summary days using margin_detail multiplicative ratio scaling.
    missing_summary_dates = panel.index[panel["s_rzrq"].isna()].tolist()
    patched_dates: list[str] = []
    ffilled_dates: list[str] = []
    for col_s, col_d in (("s_rzrq", "d_rzrq"), ("s_rq", "d_rq"), ("s_buy", "d_buy"), ("s_repay", "d_repay")):
        vals = panel[col_s].to_numpy(dtype=np.float64).copy()
        dvals = panel[col_d].to_numpy(dtype=np.float64)
        for i in range(len(vals)):
            if math.isfinite(vals[i]):
                continue
            if i > 0 and math.isfinite(vals[i - 1]) and math.isfinite(dvals[i]) and math.isfinite(dvals[i - 1]) and dvals[i - 1] > 0.0:
                vals[i] = vals[i - 1] * (dvals[i] / dvals[i - 1])
                if col_s == "s_rzrq":
                    patched_dates.append(str(panel.index[i]))
            elif i > 0 and math.isfinite(vals[i - 1]):
                vals[i] = vals[i - 1]
                if col_s == "s_rzrq":
                    ffilled_dates.append(str(panel.index[i]))
        panel[col_s] = vals

    # Compute raw features on date t, then apply STRICT T+1 lag (shift(1)) for 15:00 CST signal availability.
    bal = panel["s_rzrq"]
    net_buy = panel["s_buy"] - panel["s_repay"]
    short_ratio = panel["s_rq"] / bal.replace(0.0, np.nan)
    raw = pd.DataFrame(
        {
            "mg_bal_chg_5d": bal.pct_change(5),
            "mg_bal_chg_20d": bal.pct_change(20),
            "mg_bal_chg_60d": bal.pct_change(60),
            "mg_bal_z252": _rolling_z(bal, 252, min_periods=60),
            "mg_buy_to_amt": (panel["s_buy"] / panel["mkt_amt"]).clip(0.0, 0.5),
            "mg_net_buy_to_amt": (net_buy / panel["mkt_amt"]).clip(-0.2, 0.2),
            "mg_short_ratio": short_ratio.clip(0.0, 0.2),
            "mg_short_ratio_chg20d": short_ratio.diff(20),
        },
        index=panel.index,
    )
    lagged = raw.shift(1).reset_index()
    audit = {
        "overlap_days": int(len(ov)),
        "summary_vs_detail_bal_rel_diff_med": float(rel_gap.median()),
        "summary_vs_detail_bal_rel_diff_max": float(rel_gap.max()),
        "summary_vs_detail_bal_1d_chg_corr": chg_corr,
        "summary_vs_detail_buy_corr": buy_corr,
        "missing_summary_days_in_panel": int(len(missing_summary_dates)),
        "dropped_partial_detail_dates": dropped_partial_dates,
        "patched_via_detail_ratio_count": int(len(patched_dates)),
        "patched_dates_sample": patched_dates[:15],
        "patched_dates_last5": patched_dates[-5:],
        "ffilled_days_without_detail": int(len(ffilled_dates)),
        "t_plus_1_lag_applied": True,
        "mkt_amt_median_trillion": float(panel["mkt_amt"].median() / 1e12),
        "mg_buy_to_amt_median": float(raw["mg_buy_to_amt"].median()),
        "note": "margin_summary includes exchange ETFs (~5% above A-share margin_detail); missing summary days patched multiplicatively via margin_detail ratio, zero silent zero-fill.",
    }
    return lagged, audit


def _build_rates_erp_features(
    con: sqlite3.Connection,
    cal_dates: list[str],
    cs_pit_ep_med: pd.Series,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    ty = pd.read_sql_query(
        "SELECT 交易日期, 期限, 收益率 FROM treasury_yield WHERE 期限 IN ('m3', 'y1', 'y2', 'y10', 'y30')",
        con,
    )
    ty["date"] = _norm_ymd(ty["交易日期"])
    ty["val"] = pd.to_numeric(ty["收益率"], errors="coerce")
    piv = ty.pivot_table(index="date", columns="期限", values="val", aggfunc="last").sort_index()
    # Keep strictly <= max panel date and align asof backward onto SSE calendar (drops Saturday interbank prints).
    cal_dt = pd.DataFrame({"date_dt": pd.to_datetime(cal_dates), "date": cal_dates}).sort_values("date_dt")
    piv_r = piv.reset_index()
    piv_r["date_dt"] = pd.to_datetime(piv_r["date"])
    piv_r = piv_r.drop(columns=["date"]).sort_values("date_dt")
    aligned = pd.merge_asof(cal_dt, piv_r, on="date_dt", direction="backward")
    exact_dates = set(piv.index.tolist())
    miss_2026 = [d for d in cal_dates if d >= "2026-01-01" and d not in exact_dates]
    miss_all = [d for d in cal_dates if d not in exact_dates]
    for col in ("m3", "y1", "y2", "y10", "y30"):
        aligned[col] = aligned[col].ffill()

    y10 = aligned["y10"]
    y2 = aligned["y2"]
    y1 = aligned["y1"]
    m3 = aligned["m3"]
    y30 = aligned["y30"]
    s10_2 = y10 - y2
    pit_erp = cs_pit_ep_med.reset_index(drop=True) - (y10 / 100.0)
    out = pd.DataFrame(
        {
            "date": aligned["date"],
            "ty_y10": y10,
            "ty_y2": y2,
            "ty_m3": m3,
            "ty_s_10_1": y10 - y1,
            "ty_s_10_2": s10_2,
            "ty_s_10_m3": y10 - m3,
            "ty_s_30_10": y30 - y10,
            "ty_y10_chg20": y10.diff(20),
            "ty_y10_chg60": y10.diff(60),
            "ty_s_10_2_chg20": s10_2.diff(20),
            "pit_erp": pit_erp,
            "pit_erp_z252": _rolling_z(pit_erp, 252, min_periods=60),
            "pit_erp_z504": _rolling_z(pit_erp, 504, min_periods=120),
            "pit_erp_chg20": pit_erp.diff(20),
            "pit_erp_chg60": pit_erp.diff(60),
        }
    )
    audit = {
        "missing_exact_sse_days_all": int(len(miss_all)),
        "missing_exact_sse_days_2026": int(len(miss_2026)),
        "missing_2026_sample": miss_2026[:15],
        "ty_y10_range_pct": [float(y10.min()), float(y10.max())],
        "pit_erp_range_dec": [float(pit_erp.min()), float(pit_erp.max())],
        "pit_erp_median_dec": float(pit_erp.median()),
        "alignment": "merge_asof backward + explicit ffill; avoids interbank Saturday non-trading dates.",
    }
    return out, audit


def _build_style_index_features(index_dir: Path, cal_dates: list[str]) -> tuple[pd.DataFrame, dict[str, Any]]:
    codes = ["000852.SH", "000016.SH", "399303.SZ", "000300.SH", "000015.SH", "399006.SZ", "399373.SZ", "399372.SZ", "000012.SH"]
    closes: dict[str, pd.Series] = {}
    bad_bars: dict[str, int] = {}
    base = pd.DataFrame({"date": cal_dates})
    for c in codes:
        df_c, bad = _load_index_clean(index_dir, c)
        bad_bars[c] = bad
        m = base.merge(df_c[["date", "close"]], on="date", how="left")["close"].ffill()
        closes[c] = m

    def _rel(a: str, b: str, w: int) -> pd.Series:
        return closes[a].pct_change(w) - closes[b].pct_change(w)

    out = pd.DataFrame(
        {
            "date": cal_dates,
            "st_sz_1000_50_5d": _rel("000852.SH", "000016.SH", 5),
            "st_sz_1000_50_20d": _rel("000852.SH", "000016.SH", 20),
            "st_sz_1000_50_60d": _rel("000852.SH", "000016.SH", 60),
            "st_gz_2000_300_5d": _rel("399303.SZ", "000300.SH", 5),
            "st_gz_2000_300_20d": _rel("399303.SZ", "000300.SH", 20),
            "st_gz_2000_300_60d": _rel("399303.SZ", "000300.SH", 60),
            "st_div_cyb_20d": _rel("000015.SH", "399006.SZ", 20),
            "st_div_cyb_60d": _rel("000015.SH", "399006.SZ", 60),
            "st_val_gro_20d": _rel("399373.SZ", "399372.SZ", 20),
            "st_val_gro_60d": _rel("399373.SZ", "399372.SZ", 60),
            "st_eq_bond_20d": _rel("000300.SH", "000012.SH", 20),
            "st_eq_bond_60d": _rel("000300.SH", "000012.SH", 60),
        }
    )
    r_bond = closes["000012.SH"].pct_change().dropna()
    audit = {
        "bad_close_le0_bars_fixed": bad_bars,
        "bond_000012_ann_vol": float(r_bond.std() * math.sqrt(242.0)),
        "bond_000012_note": "000012.SH official name not found in index_constituents; curve exhibits bond-index vol (~0.7%/yr).",
    }
    return out, audit


def _build_industry_features(con: sqlite3.Connection, cal_dates: list[str]) -> tuple[pd.DataFrame, dict[str, Any]]:
    ib = pd.read_sql_query("SELECT 行业指数代码, 行业指数简称 FROM industry_base_info", con)
    name_map = {f"{str(c).strip()}.SI": str(n).strip() for c, n in zip(ib["行业指数代码"], ib["行业指数简称"])}
    ind = pd.read_sql_query(
        "SELECT 行业指数代码, 交易日期, 收盘价 FROM industry_daily WHERE 行业指数代码 LIKE '801%'",
        con,
    )
    ind["date"] = _norm_ymd(ind["交易日期"])
    ind["close"] = pd.to_numeric(ind["收盘价"], errors="coerce")
    ind.loc[ind["close"] <= 0.0, "close"] = np.nan
    piv = ind.pivot_table(index="date", columns="行业指数代码", values="close", aggfunc="last").sort_index()
    piv = piv.reindex(cal_dates).ffill()

    ma20 = piv.rolling(20, min_periods=15).mean()
    ma60 = piv.rolling(60, min_periods=40).mean()
    ind_above_ma20 = (piv > ma20).where(ma20.notna()).mean(axis=1)
    ind_above_ma60 = (piv > ma60).where(ma60.notna()).mean(axis=1)

    l1_cols = sorted(c for c in piv.columns if len(c) == 9 and c.startswith("801") and c.endswith("0.SI"))
    piv_l1 = piv[l1_cols]
    ma20_l1 = piv_l1.rolling(20, min_periods=15).mean()
    ma60_l1 = piv_l1.rolling(60, min_periods=40).mean()
    l1_above_ma20 = (piv_l1 > ma20_l1).where(ma20_l1.notna()).mean(axis=1)
    l1_above_ma60 = (piv_l1 > ma60_l1).where(ma60_l1.notna()).mean(axis=1)

    rets_l1 = piv_l1.pct_change(1)
    disp_l1 = rets_l1.std(axis=1)

    # Rolling 20d average pairwise correlation across 31 SW L1 indices.
    corr_vals = np.full(len(rets_l1), np.nan)
    r_np = rets_l1.to_numpy(dtype=np.float64)
    n_c = r_np.shape[1]
    for i in range(19, len(r_np)):
        win = r_np[i - 19 : i + 1]
        ok_c = np.sum(np.isfinite(win), axis=0) >= 15
        if ok_c.sum() < 10:
            continue
        sub = win[:, ok_c]
        sub = np.where(np.isfinite(sub), sub, np.nanmean(sub, axis=0))
        sd = np.std(sub, axis=0)
        keep = sd > 1e-10
        if keep.sum() < 10:
            continue
        cm = np.corrcoef(sub[:, keep], rowvar=False)
        k = cm.shape[0]
        corr_vals[i] = float((np.sum(cm) - k) / (k * (k - 1)))

    # Defensive vs Cyclical SW L1 spread (static current classification — explicitly disclosed!).
    def_kw = ("公用事业", "银行", "食品饮料", "医药生物", "农林牧渔", "交通运输", "通信")
    cyc_kw = ("煤炭", "有色金属", "钢铁", "基础化工", "石油石化", "建筑材料", "房地产", "机械设备", "汽车")
    def_cols = [c for c in l1_cols if any(k in name_map.get(c, "") for k in def_kw)]
    cyc_cols = [c for c in l1_cols if any(k in name_map.get(c, "") for k in cyc_kw)]
    r20_l1 = piv_l1.pct_change(20)
    def_cyc_20d = r20_l1[def_cols].mean(axis=1) - r20_l1[cyc_cols].mean(axis=1)

    out = pd.DataFrame(
        {
            "date": cal_dates,
            "ind_above_ma20": ind_above_ma20.to_numpy(dtype=np.float64),
            "ind_above_ma60": ind_above_ma60.to_numpy(dtype=np.float64),
            "ind_l1_above_ma20": l1_above_ma20.to_numpy(dtype=np.float64),
            "ind_l1_above_ma60": l1_above_ma60.to_numpy(dtype=np.float64),
            "ind_l1_ret_disp": disp_l1.to_numpy(dtype=np.float64),
            "ind_l1_corr_20d": corr_vals,
            "ind_def_cyc_20d": def_cyc_20d.to_numpy(dtype=np.float64),
        }
    )
    audit = {
        "n_indices_801": int(piv.shape[1]),
        "n_l1_indices": int(n_c),
        "defensive_l1": {c: name_map.get(c, "?") for c in def_cols},
        "cyclical_l1": {c: name_map.get(c, "?") for c in cyc_cols},
        "l1_corr_20d_median": float(np.nanmedian(corr_vals)),
        "note": "Uses static Shenwan 2021 classification names for defensive vs cyclical spread (disclosed classification-revision caveat).",
    }
    return out, audit


def _read_code_close_map(args: tuple[str, str, set[str]]) -> tuple[str, dict[str, float]]:
    code, raw_dir_s, req_dates = args
    p = Path(raw_dir_s) / f"{code}.parquet"
    if not p.exists():
        return code, {}
    tbl = pq.read_table(p, columns=["kline_time", "close"])
    ds = pd.to_datetime(tbl.column("kline_time").to_numpy()).strftime("%Y-%m-%d").tolist()
    cs = tbl.column("close").to_numpy()
    out: dict[str, float] = {}
    for d, v in zip(ds, cs):
        if d in req_dates and v is not None and math.isfinite(float(v)) and float(v) > 0.0:
            out[d] = float(v)
    return code, out


def _build_block_trading_features(
    con: sqlite3.Connection,
    raw_dir: Path,
    cal_dates: list[str],
    mkt_amt: pd.Series,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    bt = pd.read_sql_query(
        "SELECT 交易日期, 证券代码, 成交价格, 成交金额 FROM block_trading "
        "WHERE (记录类型 IS NULL OR 记录类型 != 'touch') AND 交易日期 >= '20150601'",
        con,
    )
    bt["date"] = _norm_ymd(bt["交易日期"])
    bt["code"] = bt["证券代码"].astype(str)
    bt["price"] = pd.to_numeric(bt["成交价格"], errors="coerce")
    bt["amt"] = pd.to_numeric(bt["成交金额"], errors="coerce")
    bt = bt.dropna(subset=["date", "price", "amt"])
    bt = bt[(bt["price"] > 0.0) & (bt["amt"] > 0.0)]
    bt_raw_rows = int(len(bt))

    # Build per-code needed date sets and fetch unadjusted raw close in parallel.
    needed: dict[str, set[str]] = {}
    for code, d in zip(bt["code"].tolist(), bt["date"].tolist()):
        needed.setdefault(code, set()).add(d)
    close_lookup: dict[tuple[str, str], float] = {}
    raw_dir_s = str(raw_dir)
    tasks = [(c, raw_dir_s, ds) for c, ds in needed.items()]
    with ThreadPoolExecutor(max_workers=8) as pool:
        for code, cmap in pool.map(_read_code_close_map, tasks):
            for d, px in cmap.items():
                close_lookup[(code, d)] = px

    raw_px = np.array([close_lookup.get((c, d), float("nan")) for c, d in zip(bt["code"].tolist(), bt["date"].tolist())], dtype=np.float64)
    bt["raw_close"] = raw_px
    matched = int(np.isfinite(raw_px).sum())
    bt["disc"] = (bt["price"] / bt["raw_close"] - 1.0).clip(-0.35, 0.35)
    bt_m = bt[np.isfinite(bt["disc"])].copy()
    bt_m["w_disc"] = bt_m["disc"] * bt_m["amt"]

    # Check if block_trading amt is in yuan or ten-thousand yuan via sanity ratio vs total market amt.
    daily_b = bt_m.groupby("date").agg(w_disc_sum=("w_disc", "sum"), amt_sum=("amt", "sum"), eq_disc=("disc", "mean"))
    daily_b["wdisc"] = daily_b["w_disc_sum"] / daily_b["amt_sum"]
    panel = pd.DataFrame({"date": cal_dates}).set_index("date").join(daily_b[["wdisc", "eq_disc", "amt_sum"]], how="left")
    panel["mkt_amt"] = mkt_amt.to_numpy(dtype=np.float64)
    # Detect unit scale (1e4 if amt_sum median < 1e7, else yuan).
    raw_ratio_med = float((panel["amt_sum"] / panel["mkt_amt"]).median())
    amt_scale = 1e4 if raw_ratio_med < 1e-4 else 1.0
    panel["amt_ratio"] = ((panel["amt_sum"] * amt_scale) / panel["mkt_amt"]).clip(0.0, 0.2)

    miss_2026 = [d for d in cal_dates if d >= "2026-01-01" and not math.isfinite(panel.loc[d, "wdisc"])]
    panel["wdisc_ff"] = panel["wdisc"].ffill()
    panel["eq_disc_ff"] = panel["eq_disc"].ffill()
    panel["amt_ratio_ff"] = panel["amt_ratio"].ffill()
    raw_out = pd.DataFrame(
        {
            "blk_wdisc_1d": panel["wdisc_ff"],
            "blk_wdisc_20d": panel["wdisc_ff"].rolling(20, min_periods=10).mean(),
            "blk_edisc_20d": panel["eq_disc_ff"].rolling(20, min_periods=10).mean(),
            "blk_amt_ratio_1d": panel["amt_ratio_ff"],
            "blk_amt_ratio_20d": panel["amt_ratio_ff"].rolling(20, min_periods=10).mean(),
        },
        index=panel.index,
    )
    # Conservative T+1 lag (block trading prints post-close).
    lagged = raw_out.shift(1).reset_index()
    audit = {
        "real_rows_ge_20150601": bt_raw_rows,
        "joined_raw_close_rows": matched,
        "join_match_rate": float(matched / max(1, bt_raw_rows)),
        "detected_amt_scale": amt_scale,
        "amt_ratio_median": float(panel["amt_ratio"].median()),
        "wdisc_median": float(panel["wdisc"].median()),
        "missing_dates_2026": miss_2026,
        "t_plus_1_lag_applied": True,
    }
    return lagged, audit


def run_build(args: argparse.Namespace) -> None:
    t0 = time.perf_counter()
    out_dir = Path(args.out_dir)
    daily_df = pd.read_parquet(out_dir / "daily_panel.parquet")
    cr_df = pd.read_parquet(out_dir / "cash_rank_daily.parquet")
    cal_dates = daily_df["date"].tolist()
    index_dir = Path(args.index_dir)
    mkt_amt = _build_market_turnover(index_dir, cal_dates)

    con = sqlite3.connect(f"file:{args.status_db}?mode=ro", uri=True)
    con.execute("PRAGMA query_only=ON")
    try:
        mg_df, mg_aud = _build_margin_features(con, cal_dates, mkt_amt)
        ty_df, ty_aud = _build_rates_erp_features(con, cal_dates, daily_df["cs_pit_ep_med"])
        ind_df, ind_aud = _build_industry_features(con, cal_dates)
        blk_df, blk_aud = _build_block_trading_features(con, Path(args.raw_market_dir), cal_dates, mkt_amt)
    finally:
        con.close()
    st_df, st_aud = _build_style_index_features(index_dir, cal_dates)

    merged = (
        daily_df.merge(cr_df[["date", "cash_rank_t", "cash_rank_hurdle_t", "top10_y10_mean"]], on="date", how="left")
        .merge(mg_df, on="date", how="left")
        .merge(ty_df, on="date", how="left")
        .merge(st_df, on="date", how="left")
        .merge(ind_df, on="date", how="left")
        .merge(blk_df, on="date", how="left")
    )
    # Check missing rates on new features during F1..F13_POST (2020-10-01 .. 2026-12-18).
    te_mask = merged["date"] >= "2020-10-01"
    null_rates_te = {c: float(merged.loc[te_mask, c].isna().mean()) for c in ALL_NEW_FEATURES}
    out_pq = out_dir / "tier2e_panel.parquet"
    merged.to_parquet(out_pq, index=False)
    audit = {
        "n_dates": int(len(merged)),
        "n_new_features": int(len(ALL_NEW_FEATURES)),
        "group_sizes": {k: len(v) for k, v in FEATURE_GROUPS.items()},
        "null_rates_2020_2026": null_rates_te,
        "margin": mg_aud,
        "rates_erp": ty_aud,
        "style_idx": st_aud,
        "industry": ind_aud,
        "block": blk_aud,
    }
    (out_dir / "tier2e_data_audit.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[tier2e-build] Saved {out_pq} ({merged.shape}) in {time.perf_counter()-t0:.1f}s", flush=True)
    print(f"  margin: ov={mg_aud['overlap_days']} 1d_chg_corr={mg_aud['summary_vs_detail_bal_1d_chg_corr']:.4f} patched={mg_aud['patched_via_detail_ratio_count']} ffilled={mg_aud['ffilled_days_without_detail']}", flush=True)
    print(f"  rates_erp: miss2026={ty_aud['missing_exact_sse_days_2026']} pit_erp_med={ty_aud['pit_erp_median_dec']:.4f}", flush=True)
    print(f"  style_idx: bad_bars={ {k:v for k,v in st_aud['bad_close_le0_bars_fixed'].items() if v} }", flush=True)
    print(f"  industry: n_801={ind_aud['n_indices_801']} n_L1={ind_aud['n_l1_indices']} corr20_med={ind_aud['l1_corr_20d_median']:.3f}", flush=True)
    print(f"  block: join={blk_aud['join_match_rate']*100:.1f}% scale={blk_aud['detected_amt_scale']} wdisc_med={blk_aud['wdisc_median']*100:+.2f}% miss2026={blk_aud['missing_dates_2026']}", flush=True)


def _eval_nonov_stats(
    pred: np.ndarray,
    y_true: np.ndarray,
    is_cls: bool,
) -> dict[str, float]:
    ok = np.isfinite(pred) & np.isfinite(y_true)
    cp, cy = pred[ok], y_true[ok]
    res: dict[str, float] = {"n_ov": float(len(cy))}
    if len(cy) < 20:
        return res
    if is_cls:
        res["ov_auc"] = _safe_auc(cy, cp)
        res["ov_brier"] = _safe_brier(cy, cp)
        res["ov_brier_base"] = float(np.var(cy))
        res["ov_ic"] = float(spearmanr(cp, cy)[0])
        np_p, np_y = cp[::10], cy[::10]
        n1, n0 = float(np.sum(np_y == 1)), float(np.sum(np_y == 0))
        res["n_no"] = float(len(np_y))
        if n1 >= 5 and n0 >= 5:
            auc_no = _safe_auc(np_y, np_p)
            se = math.sqrt((n1 + n0 + 1.0) / (12.0 * n1 * n0))
            z = (auc_no - 0.5) / se
            res["no_auc"] = auc_no
            res["no_auc_se"] = se
            res["no_auc_z"] = z
            res["no_auc_p"] = float(2.0 * norm.sf(abs(z)))
        rho, pval = spearmanr(np_p, np_y)
        res["no_ic"] = float(rho) if math.isfinite(rho) else float("nan")
        res["no_ic_p"] = float(pval) if math.isfinite(pval) else float("nan")
    else:
        res["ov_ic"] = float(spearmanr(cp, cy)[0])
        res["ov_mae"] = float(mean_absolute_error(cy, cp))
        res["ov_mae_base"] = float(mean_absolute_error(cy, np.full_like(cy, np.mean(cy))))
        res["ov_rmse"] = float(root_mean_squared_error(cy, cp))
        res["ov_rmse_base"] = float(root_mean_squared_error(cy, np.full_like(cy, np.mean(cy))))
        np_p, np_y = cp[::10], cy[::10]
        rho, pval = spearmanr(np_p, np_y)
        res["n_no"] = float(len(np_y))
        res["no_ic"] = float(rho) if math.isfinite(rho) else float("nan")
        res["no_ic_p"] = float(pval) if math.isfinite(pval) else float("nan")
        res["no_mae"] = float(mean_absolute_error(np_y, np_p))
        res["no_mae_base"] = float(mean_absolute_error(np_y, np.full_like(np_y, np.mean(np_y))))
        res["pred_max"] = float(np.max(cp))
        res["pred_pct_gt_65"] = float(np.mean(cp > 0.65))
        res["pred_pct_gt_70"] = float(np.mean(cp > 0.70))
        res["pred_pct_gt_95"] = float(np.mean(cp > 0.95))
    return res


def _fit_predict_fold(
    X_tr_raw: np.ndarray,
    y_tr: np.ndarray,
    X_te_raw: np.ndarray,
    model_kind: str,
    reg_strength: float,
) -> tuple[np.ndarray, np.ndarray]:
    med = np.nanmedian(X_tr_raw, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    X_tr = np.where(np.isfinite(X_tr_raw), X_tr_raw, med)
    X_te = np.where(np.isfinite(X_te_raw), X_te_raw, med)
    if model_kind == "ridge":
        sc = StandardScaler().fit(X_tr)
        reg = Ridge(alpha=reg_strength).fit(sc.transform(X_tr), y_tr)
        te_p = np.clip(reg.predict(sc.transform(X_te)), 0.0, 1.0)
        mid = len(y_tr) // 2
        if mid >= 40:
            tr_p = np.full(len(y_tr), np.nan)
            sa = StandardScaler().fit(X_tr[:mid])
            tr_p[mid:] = np.clip(Ridge(alpha=reg_strength).fit(sa.transform(X_tr[:mid]), y_tr[:mid]).predict(sa.transform(X_tr[mid:])), 0.0, 1.0)
            sb = StandardScaler().fit(X_tr[mid:])
            tr_p[:mid] = np.clip(Ridge(alpha=reg_strength).fit(sb.transform(X_tr[mid:]), y_tr[mid:]).predict(sb.transform(X_tr[:mid])), 0.0, 1.0)
        else:
            tr_p = np.clip(reg.predict(sc.transform(X_tr)), 0.0, 1.0)
        return tr_p, te_p
    if model_kind == "logreg":
        sc = StandardScaler().fit(X_tr)
        clf = LogisticRegression(C=reg_strength, max_iter=1000, random_state=42).fit(sc.transform(X_tr), y_tr.astype(int))
        te_p = clf.predict_proba(sc.transform(X_te))[:, 1]
        mid = len(y_tr) // 2
        if mid >= 40 and len(np.unique(y_tr[:mid])) >= 2 and len(np.unique(y_tr[mid:])) >= 2:
            tr_p = np.full(len(y_tr), np.nan)
            sa = StandardScaler().fit(X_tr[:mid])
            tr_p[mid:] = LogisticRegression(C=reg_strength, max_iter=1000, random_state=42).fit(sa.transform(X_tr[:mid]), y_tr[:mid].astype(int)).predict_proba(sa.transform(X_tr[mid:]))[:, 1]
            sb = StandardScaler().fit(X_tr[mid:])
            tr_p[:mid] = LogisticRegression(C=reg_strength, max_iter=1000, random_state=42).fit(sb.transform(X_tr[mid:]), y_tr[mid:].astype(int)).predict_proba(sb.transform(X_tr[:mid]))[:, 1]
        else:
            tr_p = clf.predict_proba(sc.transform(X_tr))[:, 1]
        return tr_p, te_p
    if model_kind == "xgb_reg":
        reg = xgb.XGBRegressor(
            n_estimators=60, max_depth=2, learning_rate=0.05, subsample=0.8, colsample_bytree=0.7,
            reg_lambda=20.0, min_child_weight=20.0, tree_method="hist", device="cpu", n_jobs=4, random_state=42,
        ).fit(X_tr, y_tr)
        return np.clip(reg.predict(X_tr), 0.0, 1.0), np.clip(reg.predict(X_te), 0.0, 1.0)
    if model_kind == "xgb_reg_5s":
        seeds = (42, 123, 2024, 7, 99)
        tr_sum = np.zeros(len(y_tr), dtype=np.float64)
        te_sum = np.zeros(X_te.shape[0], dtype=np.float64)
        for sd in seeds:
            reg = xgb.XGBRegressor(
                n_estimators=60, max_depth=2, learning_rate=0.05, subsample=0.8, colsample_bytree=0.7,
                reg_lambda=20.0, min_child_weight=20.0, tree_method="hist", device="cpu", n_jobs=4, random_state=sd,
            ).fit(X_tr, y_tr)
            tr_sum += np.clip(reg.predict(X_tr), 0.0, 1.0)
            te_sum += np.clip(reg.predict(X_te), 0.0, 1.0)
        return tr_sum / len(seeds), te_sum / len(seeds)
    if model_kind == "xgb_cls":
        clf = xgb.XGBClassifier(
            n_estimators=60, max_depth=2, learning_rate=0.05, subsample=0.8, colsample_bytree=0.7,
            reg_lambda=20.0, min_child_weight=20.0, tree_method="hist", device="cpu", n_jobs=4,
            eval_metric="logloss", random_state=42,
        ).fit(X_tr, y_tr.astype(int))
        return clf.predict_proba(X_tr)[:, 1], clf.predict_proba(X_te)[:, 1]
    raise ValueError(model_kind)


def run_ablate(args: argparse.Namespace) -> None:
    t0 = time.perf_counter()
    out_dir = Path(args.out_dir)
    df = pd.read_parquet(out_dir / "tier2e_panel.parquet")
    dates_s = df["date"].to_numpy(dtype=str)

    targets: dict[str, tuple[np.ndarray, bool, bool]] = {
        "cash_rank": (df["cash_rank_t"].to_numpy(dtype=np.float64), False, False),
        "p10ew_pos10": (np.where(np.isfinite(df["y_p10ew_10d"]), (df["y_p10ew_10d"] > 0.0).astype(float), np.nan), True, False),
        "hs300_pos10": (np.where(np.isfinite(df["y_hs300_10d"]), (df["y_hs300_10d"] > 0.0).astype(float), np.nan), True, False),
        "t100_pos10": (np.where(np.isfinite(df["y_top100_10d"]), (df["y_top100_10d"] > 0.0).astype(float), np.nan), True, True),
        "t100_hurdle": (np.where(np.isfinite(df["y_top100_10d"]), (df["y_top100_10d"] > R_HURDLE_10D).astype(float), np.nan), True, True),
    }

    ablation: dict[str, dict[str, Any]] = {}
    preds_for_bt: dict[str, dict[str, Any]] = {}

    for tname, (y_arr, is_cls, is_port) in targets.items():
        if is_cls:
            model_specs = [
                ("lr", "logreg", 0.05, "expanding"),
                ("lr_2y", "logreg", 0.05, "roll2y"),
                ("xgb", "xgb_cls", 0.0, "expanding"),
            ]
        else:
            model_specs = [
                ("ridge", "ridge", 100.0, "expanding"),
                ("ridge_2y", "ridge", 100.0, "roll2y"),
                ("xgb", "xgb_reg", 0.0, "expanding"),
            ]
        for fs_name, base_cols in FEATURE_SETS.items():
            cols = [*base_cols, *DAILY_PORTFOLIO_EXTRA_FEATURES] if is_port else base_cols
            Xm = df[cols].to_numpy(dtype=np.float64)
            # Also add strong-reg variant for P_ALL_5 and 5-seed XGB for cash_rank key sets.
            run_specs = list(model_specs)
            if fs_name == "P_ALL_5":
                run_specs.append(("ridge_s" if not is_cls else "lr_s", "ridge" if not is_cls else "logreg", 500.0 if not is_cls else 0.01, "expanding"))
            if tname == "cash_rank" and fs_name in ("BASE", "P_style_idx", "P_rates_erp", "P_ALL_5", "NEW_ONLY"):
                run_specs.append(("xgb5", "xgb_reg_5s", 0.0, "expanding"))
            for mtag, mkind, reg_s, win in run_specs:
                key = f"{tname}__{fs_name}__{mtag}"
                per_fold: dict[str, dict[str, Any]] = {}
                cat_p, cat_y = [], []
                for fn in ALL_FOLDS:
                    f = _get_fold(fn, "expanding")
                    tr_pool = np.flatnonzero(dates_s <= f.val_end)[:-GUARD_DAYS]
                    if win == "roll2y":
                        tr_pool = tr_pool[-504:]
                    tr_ok = tr_pool[np.isfinite(y_arr[tr_pool])]
                    te_idx = np.flatnonzero((dates_s >= f.test_start) & (dates_s <= f.test_end))
                    if len(tr_ok) < 60 or (is_cls and len(np.unique(y_arr[tr_ok])) < 2):
                        per_fold[fn] = {"dates": dates_s[te_idx].tolist(), "pred": [0.5] * len(te_idx), "active": False, "q20": 0.0, "q40": 0.0, "q80": 1.0, "q90": 1.0}
                        continue
                    tr_p, te_p = _fit_predict_fold(Xm[tr_ok], y_arr[tr_ok], Xm[te_idx], mkind, reg_s)
                    vtp = tr_p[np.isfinite(tr_p)]
                    q20, q40, q80, q90 = [float(np.percentile(vtp, q)) for q in (20, 40, 80, 90)]
                    per_fold[fn] = {"dates": dates_s[te_idx].tolist(), "pred": [float(v) for v in te_p], "active": True, "q20": q20, "q40": q40, "q80": q80, "q90": q90}
                    if fn != "OOD_1M":
                        cat_p.append(te_p)
                        cat_y.append(y_arr[te_idx])
                stats = _eval_nonov_stats(np.concatenate(cat_p), np.concatenate(cat_y), is_cls)
                stats["n_features"] = len(cols)
                stats["target"] = tname
                stats["feature_set"] = fs_name
                stats["model"] = mtag
                ablation[key] = stats
                # Keep predictions needed for real backtest-core stage.
                if (tname == "cash_rank" and mtag in ("ridge", "ridge_s", "xgb5")) or (tname == "t100_hurdle" and mtag in ("lr", "lr_s")):
                    preds_for_bt[key] = {"kind": "cash_rank_xgb" if (tname == "cash_rank" and mtag == "xgb5") else ("cash_rank" if tname == "cash_rank" else "port_hurdle"), "folds": per_fold}

    (out_dir / "tier2e_ablation.json").write_text(json.dumps(ablation, indent=2), encoding="utf-8")
    (out_dir / "tier2e_preds.json").write_text(json.dumps(preds_for_bt), encoding="utf-8")
    print(f"[tier2e-ablate] Done {len(ablation)} models in {time.perf_counter()-t0:.1f}s", flush=True)
    for tname in ("cash_rank", "p10ew_pos10", "hs300_pos10", "t100_pos10", "t100_hurdle"):
        print(f"\n=== {tname} (strict non-overlapping 10d OOS) ===")
        for key, st in ablation.items():
            if st["target"] != tname:
                continue
            if tname == "cash_rank":
                print(
                    f"  {st['feature_set']:12s} {st['model']:8s} p={st['n_features']:2d} "
                    f"noIC={st.get('no_ic', float('nan')):+.3f}(p={st.get('no_ic_p', float('nan')):.3f}) "
                    f"ovIC={st.get('ov_ic', float('nan')):+.3f} "
                    f"MAE={st.get('ov_mae', float('nan')):.3f}(b {st.get('ov_mae_base', float('nan')):.3f}) "
                    f"RMSE={st.get('ov_rmse', float('nan')):.3f}(b {st.get('ov_rmse_base', float('nan')):.3f}) "
                    f"max={st.get('pred_max', float('nan')):.3f} >65={st.get('pred_pct_gt_65', 0)*100:4.1f}%"
                )
            else:
                print(
                    f"  {st['feature_set']:12s} {st['model']:8s} p={st['n_features']:2d} "
                    f"noAUC={st.get('no_auc', float('nan')):.3f}(z={st.get('no_auc_z', float('nan')):+.2f},p={st.get('no_auc_p', float('nan')):.3f}) "
                    f"ovAUC={st.get('ov_auc', float('nan')):.3f} "
                    f"Brier={st.get('ov_brier', float('nan')):.3f}(b {st.get('ov_brier_base', float('nan')):.3f})"
                )


def _build_bt_maps(preds_for_bt: dict[str, dict[str, Any]], *, include_thresh_grid_for: list[str] | None = None) -> dict[str, dict[str, dict[str, Any]]]:
    arms_by_fold: dict[str, dict[str, dict[str, Any]]] = {fn: {} for fn in ALL_FOLDS}
    for fn in ALL_FOLDS:
        arms_by_fold[fn]["baseline"] = {"action_mode": "baseline", "exposure_map": {}}
    grid_set = set(include_thresh_grid_for or [])
    for key, payload in preds_for_bt.items():
        for fn in ALL_FOLDS:
            fp = payload["folds"][fn]
            ds = fp["dates"]
            ps = np.asarray(fp["pred"], dtype=np.float64)
            if payload["kind"] == "cash_rank_xgb":
                if not fp["active"]:
                    for suf, am in (
                        ("q80_pause", "pause_buy"),
                        ("q80_flat", "max_exposure"),
                        ("q90_flat", "max_exposure"),
                        ("q80h_q90f", "max_exposure"),
                        ("gt56_flat", "max_exposure"),
                        ("gt58_flat", "max_exposure"),
                        ("gt60_flat", "max_exposure"),
                    ):
                        arms_by_fold[fn][f"{key}__{suf}"] = {"action_mode": am, "exposure_map": {}}
                    continue
                q80, q90 = fp["q80"], fp["q90"]
                arms_by_fold[fn][f"{key}__q80_pause"] = {"action_mode": "pause_buy", "exposure_map": {d: (0.0 if p >= q80 else 1.0) for d, p in zip(ds, ps)}}
                arms_by_fold[fn][f"{key}__q80_flat"] = {"action_mode": "max_exposure", "exposure_map": {d: (0.0 if p >= q80 else 1.0) for d, p in zip(ds, ps)}}
                arms_by_fold[fn][f"{key}__q90_flat"] = {"action_mode": "max_exposure", "exposure_map": {d: (0.0 if p >= q90 else 1.0) for d, p in zip(ds, ps)}}
                arms_by_fold[fn][f"{key}__q80h_q90f"] = {"action_mode": "max_exposure", "exposure_map": {d: (0.0 if p >= q90 else (0.5 if p >= q80 else 1.0)) for d, p in zip(ds, ps)}}
                for th in (56, 58, 60):
                    arms_by_fold[fn][f"{key}__gt{th}_flat"] = {"action_mode": "max_exposure", "exposure_map": {d: (0.0 if p > th / 100.0 else 1.0) for d, p in zip(ds, ps)}}
            elif payload["kind"] == "cash_rank":
                if not fp["active"]:
                    for suf, am in (("gt65_flat", "max_exposure"), ("hyst_flat", "max_exposure"), ("q80h_q90f", "max_exposure")):
                        arms_by_fold[fn][f"{key}__{suf}"] = {"action_mode": am, "exposure_map": {}}
                    if key in grid_set:
                        for th in (55, 60, 70, 75):
                            arms_by_fold[fn][f"{key}__gt{th}_flat"] = {"action_mode": "max_exposure", "exposure_map": {}}
                    continue
                arms_by_fold[fn][f"{key}__gt65_flat"] = {"action_mode": "max_exposure", "exposure_map": {d: (0.0 if p > 0.65 else 1.0) for d, p in zip(ds, ps)}}
                arms_by_fold[fn][f"{key}__hyst_flat"] = {"action_mode": "max_exposure", "exposure_map": dict(zip(ds, _apply_hysteresis(ps, buy_thr=0.60, sell_thr=0.70, low_exp=0.0)))}
                q80, q90 = fp["q80"], fp["q90"]
                arms_by_fold[fn][f"{key}__q80h_q90f"] = {"action_mode": "max_exposure", "exposure_map": {d: (0.0 if p >= q90 else (0.5 if p >= q80 else 1.0)) for d, p in zip(ds, ps)}}
                if key in grid_set:
                    for th in (55, 60, 70, 75):
                        arms_by_fold[fn][f"{key}__gt{th}_flat"] = {"action_mode": "max_exposure", "exposure_map": {d: (0.0 if p > th / 100.0 else 1.0) for d, p in zip(ds, ps)}}
            else:
                if not fp["active"]:
                    for suf, am in (("p50_pause", "pause_buy"), ("soft_q", "max_exposure")):
                        arms_by_fold[fn][f"{key}__{suf}"] = {"action_mode": am, "exposure_map": {}}
                    continue
                q20, q40 = fp["q20"], fp["q40"]
                arms_by_fold[fn][f"{key}__p50_pause"] = {"action_mode": "pause_buy", "exposure_map": {d: (0.0 if p < 0.50 else 1.0) for d, p in zip(ds, ps)}}
                arms_by_fold[fn][f"{key}__soft_q"] = {"action_mode": "max_exposure", "exposure_map": {d: (0.0 if p < q20 else (0.5 if p < q40 else 1.0)) for d, p in zip(ds, ps)}}
    return arms_by_fold


def run_backtest(args: argparse.Namespace) -> None:
    t0 = time.perf_counter()
    out_dir = Path(args.out_dir)
    preds_all = json.loads((out_dir / "tier2e_preds.json").read_text(encoding="utf-8"))
    # Focused, complete Tier 2E arm selection:
    # - Ridge cash_rank: BASE + 5 single + P_ALL_5 (default/strong) + NEW_ONLY -> gt65_flat, hyst_flat, q80h_q90f (BASE/P_style/P_ALL_5)
    # - LogReg t100_hurdle: BASE + 5 single + P_ALL_5 (default/strong) + NEW_ONLY -> p50_pause
    # - XGB5 cash_rank: P_style_idx & P_ALL_5 (full 7 modes), BASE/P_rates_erp/NEW_ONLY (3 modes)
    keep_keys = [
        k for k in preds_all
        if any(k.endswith(f"__{s}") for s in ("ridge", "lr", "ridge_s", "lr_s", "xgb5"))
    ]
    sub_preds = {k: preds_all[k] for k in keep_keys}
    raw_maps = _build_bt_maps(sub_preds)
    arms_by_fold: dict[str, dict[str, dict[str, Any]]] = {}
    for fn in ALL_FOLDS:
        fm: dict[str, dict[str, Any]] = {"baseline": raw_maps[fn]["baseline"]}
        for arm_name, cfg in raw_maps[fn].items():
            if arm_name == "baseline":
                continue
            if arm_name.startswith("t100_hurdle__") and arm_name.endswith("__p50_pause"):
                fm[arm_name] = cfg
            elif arm_name.startswith("cash_rank__") and "__xgb5__" not in arm_name:
                if arm_name.endswith(("__gt65_flat", "__hyst_flat")) or (
                    arm_name.endswith("__q80h_q90f") and any(s in arm_name for s in ("__BASE__", "__P_style_idx__", "__P_ALL_5__"))
                ):
                    fm[arm_name] = cfg
            elif arm_name.startswith("cash_rank__") and "__xgb5__" in arm_name:
                if any(s in arm_name for s in ("__P_style_idx__", "__P_ALL_5__")):
                    fm[arm_name] = cfg
                elif arm_name.endswith(("__q80_pause", "__q80_flat", "__gt58_flat")):
                    fm[arm_name] = cfg
        arms_by_fold[fn] = fm
    n_arms = len(arms_by_fold[FOLD_NAMES_V2[0]])
    print(f"[tier2e-bt] Running {n_arms} arms x {len(ALL_FOLDS)} folds (thr=1000, workers={args.workers})", flush=True)

    tasks = [
        (fn, arms_by_fold[fn], args.panel_dir, args.preds_root, args.raw_market_dir, args.status_db, args.index_dir, args.new_parquet, 1000)
        for fn in ALL_FOLDS
    ]
    by_fold: dict[str, dict[str, dict[str, Any]]] = {}
    with ProcessPoolExecutor(max_workers=min(args.workers, len(tasks))) as pool:
        for fut in as_completed([pool.submit(_tier2ac_worker, t) for t in tasks]):
            fn, res = fut.result()
            by_fold[fn] = res
            print(f"[tier2e-bt] {fn:9s} finished {len(res)} arms", flush=True)

    arm_names = sorted(by_fold[FOLD_NAMES_V2[0]].keys())
    by_arm = {name: {fn: by_fold[fn][name] for fn in ALL_FOLDS} for name in arm_names}
    base = by_arm["baseline"]
    summaries = {name: _summarize_vs_baseline(by_arm[name], base) for name in arm_names}
    for name, s in summaries.items():
        memo_add = s["avg_cash_ratio"] * R_CASH_ANN
        s["memo_repo_1p1_med_ann_est"] = s["med_ann"] + memo_add
        s["memo_repo_1p1_d_ann_vs_base"] = memo_add - summaries["baseline"]["avg_cash_ratio"] * R_CASH_ANN

    # Identify >=9/10 winners (plus top BASE comparators) for thr=1200 + threshold monotonicity grid.
    winners = sorted(name for name, s in summaries.items() if name != "baseline" and s["pass"] >= 9)
    print(f"\n[tier2e-bt] Winners >=9/10 at thr=1000 ({len(winners)}): {winners}", flush=True)
    for name in arm_names:
        s = summaries[name]
        print(
            f"  {name:46s} {s['pass']:2d}/10({s['d_pass']:+d}) pe={s['pos_exc']:2d} "
            f"ann={s['med_ann']*100:+5.1f}% exc={s['med_exc']*100:+5.1f}p mdd={s['med_mdd']*100:4.1f}% "
            f"sh={s['med_sharpe']:+.2f} exp={s['avg_exposure']*100:4.1f}% "
            f"ex23={s['sum_delta_ex_f2f3']*100:+5.1f}p ex7={s['sum_delta_ex_f7']*100:+5.1f}p "
            f"F11={s['extra_folds']['F11']['cum']*100:+5.1f}% F12={s['extra_folds']['F12']['cum']*100:+5.1f}% "
            f"F13={s['extra_folds']['F13_POST']['cum']*100:+5.1f}% OOD={s['extra_folds']['OOD_1M']['cum']*100:+5.1f}%",
            flush=True,
        )

    verify_out: dict[str, Any] = {"winners_t1000": winners, "thr1200": {}, "thresh_grid_t1000": {}, "trigger_counts": {}}
    # Compute per-fold trigger counts for all cash_rank winners (ridge & xgb5).
    all_win_cr = sorted({w.rsplit("__", 1)[0] for w in winners if w.startswith("cash_rank__")})
    for gk in all_win_cr:
        tc: dict[str, dict[str, int]] = {}
        ths = (54, 56, 58, 60, 62) if "__xgb5" in gk else (55, 60, 65, 70, 75)
        for fn in ALL_FOLDS:
            p = np.asarray(preds_all[gk]["folds"][fn]["pred"], dtype=np.float64)
            tc[fn] = {f"gt_{th}": int((p > th / 100.0).sum()) for th in ths}
            tc[fn]["n_days"] = len(p)
        verify_out["trigger_counts"][gk] = tc
    grid_keys = sorted(k for k in all_win_cr if "__xgb5" not in k)

    if winners:
        # Run thr=1200 on all winners (single context build per fold!).
        full_maps_1200 = _build_bt_maps(sub_preds)
        keep_1200 = {"baseline", *winners}
        tasks_12 = [
            (fn, {k: v for k, v in full_maps_1200[fn].items() if k in keep_1200}, args.panel_dir, args.preds_root, args.raw_market_dir, args.status_db, args.index_dir, args.new_parquet, 1200)
            for fn in ALL_FOLDS
        ]
        bf12: dict[str, dict[str, dict[str, Any]]] = {}
        with ProcessPoolExecutor(max_workers=min(args.workers, len(tasks_12))) as pool:
            for fut in as_completed([pool.submit(_tier2ac_worker, t) for t in tasks_12]):
                fn, res = fut.result()
                bf12[fn] = res
        names12 = sorted(bf12[FOLD_NAMES_V2[0]].keys())
        by12 = {a: {fn: bf12[fn][a] for fn in ALL_FOLDS} for a in names12}
        verify_out["thr1200"] = {
            "by_arm": by12,
            "summaries_v2": {a: _summarize_vs_baseline(by12[a], by12["baseline"]) for a in names12},
        }

    if grid_keys:
        g_preds = {k: preds_all[k] for k in grid_keys}
        g_maps = _build_bt_maps(g_preds, include_thresh_grid_for=grid_keys)
        tasks_g = [
            (fn, {k: v for k, v in g_maps[fn].items() if k == "baseline" or any(k.startswith(f"{gk}__gt") for gk in grid_keys)}, args.panel_dir, args.preds_root, args.raw_market_dir, args.status_db, args.index_dir, args.new_parquet, 1000)
            for fn in ALL_FOLDS
        ]
        bfg: dict[str, dict[str, dict[str, Any]]] = {}
        with ProcessPoolExecutor(max_workers=min(args.workers, len(tasks_g))) as pool:
            for fut in as_completed([pool.submit(_tier2ac_worker, t) for t in tasks_g]):
                fn, res = fut.result()
                bfg[fn] = res
        namesg = sorted(bfg[FOLD_NAMES_V2[0]].keys())
        byg = {a: {fn: bfg[fn][a] for fn in ALL_FOLDS} for a in namesg}
        verify_out["thresh_grid_t1000"] = {
            "by_arm": byg,
            "summaries_v2": {a: _summarize_vs_baseline(byg[a], byg["baseline"]) for a in namesg},
        }

    out = {"by_arm": by_arm, "summaries_v2": summaries, "verify": verify_out}
    (out_dir / "tier2e_summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[tier2e-bt] Complete in {time.perf_counter()-t0:.1f}s -> {out_dir / 'tier2e_summary.json'}", flush=True)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Tier 2E exogenous features cash-policy evaluation")
    p.add_argument("--stage", choices=("build", "ablate", "backtest", "all"), required=True)
    p.add_argument("--panel-dir", default=DEFAULT_PANEL_DIR)
    p.add_argument("--preds-root", default=DEFAULT_PREDS_ROOT)
    p.add_argument("--raw-market-dir", default=DEFAULT_RAW_MARKET_DIR)
    p.add_argument("--status-db", default=DEFAULT_STATUS_DB)
    p.add_argument("--index-dir", default=DEFAULT_INDEX_DIR)
    p.add_argument("--new-parquet", default=DEFAULT_NEW_PARQUET)
    p.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args(argv)
    if args.stage in ("build", "all"):
        run_build(args)
    if args.stage in ("ablate", "all"):
        run_ablate(args)
    if args.stage in ("backtest", "all"):
        run_backtest(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
