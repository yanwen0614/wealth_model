"""Low-correlation index/dividend overlay evaluation against ``B4060_robust_v2``.

Stages
------
``curves``
    Re-run the real ``backtest-core`` end-to-end baseline for the two
    ``cautious_min`` (``exp_min``) ramps ``q20_q90_f00`` and ``q60_q90_f00``
    across all 4 grids (``w40/w50 x t1000/t1200``) and all 14 folds, saving
    daily NAV/exposure curves from ``_run_arm_on_fold(..., return_curve=True)``.
    Parity against ``logs/dual_radar_fusion_20261227/folds/*.json`` is checked
    for total return / annual / MDD / Sharpe / excess / avg exposure.

``substrategy``
    Build fixed-rule low-frequency index strategies from
    ``Z:/prd/kline_index/day`` (close-to-close, price-index basis). Signals use
    only index closes up to ``t``; rebalances execute at that close and only
    affect returns from ``t+1`` onward. No parameter is fitted on the
    evaluation folds; the rule is a fixed equal-weight / top-2 momentum rotation
    over a fixed dividend + low-volatility index basket.

``combine``
    Compute Pearson/Spearman daily-return correlations between each baseline
    curve and each index strategy, then evaluate fixed-ratio portfolios
    (baseline + overlay, daily or monthly rebalancing) and cash-mix fairness
    controls on the same 14 folds / 4 grids. Baseline curves are re-checked
    against ``logs/dual_radar_fusion_20261227/folds/*.json`` before use.

Only ``.venv`` Python is used (``uv`` is not invoked). Curves/logs are written
to ``logs/substrategy_20261227/`` (gitignored); the compact result JSON is
written to ``docs/research/substrategy_lowcorr_20261227.json``.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import date as _date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from backtest_core.evaluation import metrics as core_metrics

from scripts.research import walkforward_eval as wfe
from scripts.research.eval_cash_policy_b4060 import _run_arm_on_fold
from scripts.research.neighborhood_validation import DEFAULT_BENCHMARK, load_index, slice_window
from scripts.research.walkforward_b4060_pit import (
    ALL_FOLDS,
    DEFAULT_INDEX_DIR,
    DEFAULT_NEW_PARQUET,
    DEFAULT_RAW_MARKET_DIR,
    DEFAULT_STATUS_DB,
    _get_fold,
)
from scripts.research.walkforward_b4060_robust import (
    DEFAULT_OUT_ROOT,
    DEFAULT_PANEL_DIR,
    SEEDS_10,
    TAX_POLICY,
    _blend_rank_score,
    _build_liq_map,
    _load_seed_preds,
)
from scripts.research.walkforward_folds_v2 import FOLD_NAMES_V2

DEFAULT_DUAL_DIR = "logs/dual_radar_fusion_20261227"
DEFAULT_OUT_DIR = "logs/substrategy_20261227"
DEFAULT_INDEX_KLINE_DIR = DEFAULT_INDEX_DIR
DEFAULT_RESULT_JSON = "docs/research/substrategy_lowcorr_20261227.json"

ALL_GRIDS: tuple[tuple[str, float, int], ...] = (
    ("w40_t1000", 0.40, 1000),
    ("w40_t1200", 0.40, 1200),
    ("w50_t1000", 0.50, 1000),
    ("w50_t1200", 0.50, 1200),
)
GRID_TAGS: tuple[str, ...] = tuple(g[0] for g in ALL_GRIDS)
RAMPS: tuple[str, ...] = ("q20_q90_f00", "q60_q90_f00")
DEFAULT_RAMP = "q20_q90_f00"
BALANCED_RAMP = "q60_q90_f00"
INITIAL_CAPITAL = 1_000_000.0
TD_PER_YEAR = 242
RISK_FREE = 0.02
NON_OVERLAP_FOLDS: tuple[str, ...] = (*FOLD_NAMES_V2, "F11", "F12", "F13_POST")
PORTFOLIO_MAIN_WEIGHTS: tuple[float, ...] = (0.9, 0.8, 0.7)
COST_LEVELS: tuple[float, ...] = (0.0005, 0.001)

# Fixed basket of long-history dividend / low-volatility indices (code, name).
# Chosen from the index-name table before evaluating fold returns; no membership
# or rule parameter is fitted on the 2020-10..2026-12 evaluation folds.
PRIMARY_BASKET: tuple[tuple[str, str], ...] = (
    ("000015.SH", "红利指数"),
    ("000149.SH", "上证180红利"),
    ("000151.SH", "上国红利"),
    ("000152.SH", "上证央企红利"),
    ("399321.SZ", "国证红利"),
    ("399324.SZ", "深证红利"),
    ("399411.SZ", "红利100"),
    ("399672.SZ", "深红利50"),
    ("399645.SZ", "100低波"),
    ("399661.SZ", "深证低波"),
)
SUBSTRATEGY_VARIANTS: tuple[str, ...] = (
    "div_lowvol_ew",
    "div_lowvol_rot2",
    "div_lowvol_ew_ma200",
    "div_lowvol_rot2_ma200",
    "hs300_buyhold",
)
SIM_START = "2015-06-01"


# ---------------------------------------------------------------------------
# Stage 1: baseline curves
# ---------------------------------------------------------------------------


def _curve_fold_worker(args: tuple[Any, ...]) -> tuple[str, dict[str, Any]]:
    fn, out_dir_s, dual_dir_s, robust_root_s, panel_dir_s, raw_dir, status_db, index_dir, dummy_pq = args
    out_dir = Path(out_dir_s)
    ckpt_dir = out_dir / "curves"
    ckpt_path = ckpt_dir / f"{fn}.json"
    if ckpt_path.exists():
        return fn, json.loads(ckpt_path.read_text(encoding="utf-8"))

    t0 = time.perf_counter()
    dual_dir = Path(dual_dir_s)
    sig_all = json.loads((dual_dir / "dual_radar_signals.json").read_text(encoding="utf-8"))
    fold_exps = sig_all["exposures"][fn]

    robust_root = Path(robust_root_s)
    panel_dir = Path(panel_dir_s)
    fold = _get_fold(fn, "expanding")
    fi = np.load(robust_root / "fold_index" / f"{fn}.npz", allow_pickle=True)
    d_te, c_te, y_te = fi["dates"], fi["codes"], fi["true_ret"]

    p_exp = _load_seed_preds(robust_root, "exp_fix100", fn, SEEDS_10)
    p_hy = _load_seed_preds(robust_root, "hy_fix60", fn, SEEDS_10)
    sc_w40 = _blend_rank_score(p_exp, p_hy, d_te, 0.40)
    sc_w50 = _blend_rank_score(p_exp, p_hy, d_te, 0.50)
    c_w40, days = slice_window(
        {"exp_ret": sc_w40, "true_ret": y_te, "dates": d_te, "codes": c_te},
        fold.test_start,
        fold.test_end,
    )
    c_w50, _ = slice_window(
        {"exp_ret": sc_w50, "true_ret": y_te, "dates": d_te, "codes": c_te},
        fold.test_start,
        fold.test_end,
    )
    caches = {"w40": c_w40, "w50": c_w50}

    idx_d, idx_c = load_index(index_dir, DEFAULT_BENCHMARK)
    b_dec = wfe.benchmark_window(idx_d, idx_c, fold.test_start, fold.test_end)
    b_act = wfe.benchmark_window(idx_d, idx_c, str(days[0]), str(days[-1]))

    # Mirror eval_dual_radar_fusion._fold_worker: context is always built from
    # c_w50 (execution calendar/roster depends only on dates/codes).
    ctx = wfe.build_fold_execution_context(
        c_w50,
        fold_name=fn,
        index_dates=idx_d,
        raw_market_dir=raw_dir,
        status_db=status_db,
        st_policy="roster",
        corporate_actions=True,
        dividend_tax_policy=TAX_POLICY,
    )
    liq_map = _build_liq_map(panel_dir, days, 0.10, 2.0)

    def _liq_fn(day: _date) -> frozenset[str]:
        return liq_map.get(day, frozenset())

    results: dict[str, Any] = {}
    for gtag, wexp, thr in ALL_GRIDS:
        cache = caches["w40" if wexp == 0.40 else "w50"]
        for rname in RAMPS:
            raw_m = fold_exps[rname]["exp_min"]
            emap = {_date.fromisoformat(d): float(v) for d, v in raw_m.items()}
            key = f"exp_min__{rname}__{gtag}"
            spec: dict[str, Any] = {
                "name": key,
                "threshold": thr,
                "action_mode": "max_exposure",
                "exposure_lookup": emap,
            }
            r = _run_arm_on_fold(
                cache=cache,
                context=ctx,
                dummy_pq=dummy_pq,
                raw_market_dir=raw_dir,
                b_dec=b_dec,
                b_act=b_act,
                n_days=len(days),
                liq_lookup=_liq_fn,
                arm_spec=spec,
                return_curve=True,
            )
            results[key] = {
                "total_return": float(r["total_return"]),
                "annual": float(r["annual"]),
                "bench_cum": float(b_dec["cumulative"]),
                "excess": float(r["excess"]),
                "sharpe": float(r["sharpe"]),
                "mdd": float(r["mdd"]),
                "stale": int(r["stale"]),
                "turnover": float(r.get("turnover", float("nan"))),
                "avg_exposure": float(r.get("avg_exposure", 1.0)),
                "price_basis": str(r["price_basis"]),
                "pass": bool(r["pass"]),
                "curve": r["curve"],
            }

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    tmp_p = ckpt_path.with_suffix(".tmp")
    tmp_p.write_text(json.dumps(results), encoding="utf-8")
    tmp_p.replace(ckpt_path)
    print(f"[curves] {fn:8s} done ({len(results)} curves, {time.perf_counter()-t0:.1f}s)", flush=True)
    return fn, results


def _parity_check(by_fold: dict[str, dict[str, Any]], dual_dir: Path) -> dict[str, Any]:
    keys = ("total_return", "annual", "mdd", "sharpe", "excess", "avg_exposure")
    max_diff = {k: 0.0 for k in keys}
    n = 0
    mismatches: list[dict[str, Any]] = []
    for fn in ALL_FOLDS:
        ref_path = dual_dir / "folds" / f"{fn}.json"
        ref = json.loads(ref_path.read_text(encoding="utf-8"))
        for gtag in GRID_TAGS:
            for rname in RAMPS:
                key = f"exp_min__{rname}__{gtag}"
                got = by_fold[fn][key]
                exp = ref[key]
                n += 1
                for k in keys:
                    d = abs(float(got[k]) - float(exp[k]))
                    max_diff[k] = max(max_diff[k], d)
                    if d > 1e-12:
                        mismatches.append({"fold": fn, "key": key, "metric": k, "diff": d})
    return {"n_curves": n, "max_diff": max_diff, "mismatches": mismatches[:20]}


def _load_curve_folds(out_dir: Path) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for fn in ALL_FOLDS:
        p = out_dir / "curves" / f"{fn}.json"
        if not p.exists():
            raise FileNotFoundError(f"missing curve checkpoint: {p}")
        out[fn] = json.loads(p.read_text(encoding="utf-8"))
    return out


def _run_curves(args: argparse.Namespace) -> None:
    t0 = time.perf_counter()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dual_dir = Path(args.dual_dir)
    tasks = [
        (
            fn,
            str(out_dir),
            str(dual_dir),
            args.robust_root,
            args.panel_dir,
            args.raw_market_dir,
            args.status_db,
            args.index_dir,
            args.new_parquet,
        )
        for fn in ALL_FOLDS
    ]
    by_fold: dict[str, dict[str, Any]] = {}
    if args.workers <= 1:
        for t in tasks:
            fn, res = _curve_fold_worker(t)
            by_fold[fn] = res
    else:
        with ProcessPoolExecutor(max_workers=min(args.workers, len(tasks))) as pool:
            futs = [pool.submit(_curve_fold_worker, t) for t in tasks]
            for fut in as_completed(futs):
                fn, res = fut.result()
                by_fold[fn] = res

    parity = _parity_check(by_fold, dual_dir)
    summary = {
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "parity": parity,
        "folds": sorted(by_fold),
    }
    (out_dir / "curves_parity.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[curves] DONE in {summary['elapsed_sec']}s parity={parity['max_diff']} mismatches={len(parity['mismatches'])}")


# ---------------------------------------------------------------------------
# Stage 2: index/dividend substrategy returns
# ---------------------------------------------------------------------------


def _read_index_close(kline_dir: Path, code: str, calendar: pd.DatetimeIndex) -> pd.Series:
    path = kline_dir / f"{code}.parquet"
    if not path.exists():
        raise FileNotFoundError(f"missing index parquet: {path}")
    table = pq.read_table(path, columns=["kline_time", "close"])
    dates = pd.to_datetime(table.column("kline_time").to_numpy()).normalize()
    close = np.asarray(table.column("close").to_numpy(), dtype=np.float64)
    s = pd.Series(close, index=pd.DatetimeIndex(dates)).sort_index()
    s = s[~s.index.duplicated(keep="last")]
    return s.reindex(calendar)


def _month_end_mask(dates: pd.DatetimeIndex) -> np.ndarray:
    last_days = pd.Series(dates, index=dates).groupby(dates.to_period("M")).max().to_numpy()
    return dates.isin(pd.DatetimeIndex(last_days))


def _target_weights_at(
    i: int,
    closes: np.ndarray,
    hs_close: np.ndarray,
    base_mode: str,
    trend_filter: bool,
) -> np.ndarray:
    n_assets = closes.shape[1]
    row = closes[i]
    valid = np.isfinite(row) & (row > 0)
    ew = np.zeros(n_assets, dtype=np.float64)
    if valid.any():
        ew[valid] = 1.0 / valid.sum()

    if trend_filter:
        if i >= 199 and np.isfinite(hs_close[i - 199 : i + 1]).all():
            ma200 = float(np.mean(hs_close[i - 199 : i + 1]))
            if not (hs_close[i] >= ma200):
                return np.zeros(n_assets, dtype=np.float64)

    if base_mode == "ew":
        return ew

    # top-2 risk-adjusted 12-month momentum (252d return / 252d vol)
    scores = np.full(n_assets, -np.inf, dtype=np.float64)
    if i >= 252:
        for j in range(n_assets):
            if not valid[j]:
                continue
            window = closes[i - 252 : i + 1, j]
            if window.shape[0] != 253 or not np.isfinite(window).all() or window[0] <= 0:
                continue
            logr = np.diff(np.log(window))
            vol = float(np.std(logr, ddof=0) * math.sqrt(252.0))
            if vol <= 1e-12:
                continue
            mom = float(window[-1] / window[0] - 1.0)
            scores[j] = mom / vol
    order = np.argsort(-scores, kind="mergesort")
    picks = [int(j) for j in order[:2] if np.isfinite(scores[j])]
    if len(picks) < 2:
        return ew
    out = np.zeros(n_assets, dtype=np.float64)
    out[picks] = 0.5
    return out


def _build_substrategy(args: argparse.Namespace) -> dict[str, Any]:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    kline_dir = Path(args.index_kline_dir)
    # Calendar from 000300.SH raw dates
    table = pq.read_table(kline_dir / f"{DEFAULT_BENCHMARK}.parquet", columns=["kline_time", "close"])
    cal_dates = pd.to_datetime(table.column("kline_time").to_numpy()).normalize()
    calendar = pd.DatetimeIndex(np.sort(pd.unique(cal_dates)))
    hs_close = _read_index_close(kline_dir, DEFAULT_BENCHMARK, calendar).to_numpy(dtype=np.float64)

    universe_codes = [c for c, _ in PRIMARY_BASKET]
    universe_names = dict(PRIMARY_BASKET)
    closes_df = pd.DataFrame(
        {code: _read_index_close(kline_dir, code, calendar) for code in universe_codes},
        index=calendar,
    )
    missing_counts = {c: int(closes_df[c].isna().sum()) for c in universe_codes}
    # Any interior gap is carried forward; leading gaps (before index start) stay NaN.
    closes_df = closes_df.ffill(limit=5)
    closes = closes_df.to_numpy(dtype=np.float64)
    rets = closes_df.pct_change().to_numpy(dtype=np.float64)
    rets = np.where(np.isfinite(rets), rets, 0.0)
    raw_hs_ret = np.r_[np.nan, np.diff(hs_close) / hs_close[:-1]]
    hs_ret = np.where(np.isfinite(raw_hs_ret), raw_hs_ret, 0.0)
    hs_ret[0] = 0.0

    sig_mask = _month_end_mask(calendar)
    n_dates = len(calendar)
    n_assets = len(universe_codes)

    specs: dict[str, tuple[str, bool]] = {
        "div_lowvol_ew": ("ew", False),
        "div_lowvol_rot2": ("rot2", False),
        "div_lowvol_ew_ma200": ("ew", True),
        "div_lowvol_rot2_ma200": ("rot2", True),
    }

    target_by_variant: dict[str, np.ndarray] = {}
    for name, (base_mode, trend_filter) in specs.items():
        tgt = np.full((n_dates, n_assets), np.nan, dtype=np.float64)
        for i in np.where(sig_mask)[0]:
            tgt[i] = _target_weights_at(int(i), closes, hs_close, base_mode, trend_filter)
        target_by_variant[name] = tgt

    start_idx = int(np.searchsorted(calendar.to_numpy(), np.datetime64(SIM_START, "D"), side="left"))
    out_cols: dict[str, np.ndarray] = {}
    summary_variants: dict[str, dict[str, Any]] = {}

    for name, tgt in target_by_variant.items():
        prev_sigs = np.where(sig_mask[:start_idx])[0]
        if len(prev_sigs) == 0:
            raise ValueError("no month-end signal before SIM_START")
        w = tgt[prev_sigs[-1]].copy()
        n = n_dates - start_idx
        gross = np.zeros(n, dtype=np.float64)
        turn = np.zeros(n, dtype=np.float64)
        inv = np.zeros(n, dtype=np.float64)
        for k, i in enumerate(range(start_idx, n_dates)):
            r = rets[i]
            g = float(np.dot(w, r))
            inv[k] = float(w.sum())
            denom = 1.0 + g
            wd = w * (1.0 + r) / denom if denom > 1e-12 else w.copy()
            t = 0.0
            if sig_mask[i]:
                new_w = tgt[i]
                t = float(np.abs(new_w - wd).sum())
                w = new_w.copy()
            else:
                w = wd
            gross[k] = g
            turn[k] = t
        out_cols[f"{name}_gross"] = gross
        out_cols[f"{name}_turn"] = turn
        out_cols[f"{name}_inv"] = inv
        for c in COST_LEVELS:
            tag = f"{int(round(c * 10000))}bp"
            out_cols[f"{name}_net_{tag}"] = gross - c * turn
        rebal_turns = turn[turn > 0]
        summary_variants[name] = {
            "rule": specs.get(name, ("buyhold", False))[0],
            "trend_filter_ma200": specs.get(name, ("buyhold", False))[1],
            "avg_invested_all": float(np.mean(inv)),
            "avg_invested_last_eval": float(np.mean(inv[calendar[start_idx:] >= pd.Timestamp("2020-10-01")])),
            "n_rebalances": int(rebal_turns.size),
            "avg_one_side_turnover_per_rebal": float(np.mean(rebal_turns) / 2.0) if rebal_turns.size else 0.0,
            "ann_turnover_one_side": float(np.sum(turn) / 2.0 / (n / TD_PER_YEAR)) if n else 0.0,
        }

    # 000300 buy-and-hold reference on the same dates
    out_cols["hs300_buyhold_gross"] = hs_ret[start_idx:]
    out_cols["hs300_buyhold_turn"] = np.zeros(n_dates - start_idx, dtype=np.float64)
    out_cols["hs300_buyhold_inv"] = np.ones(n_dates - start_idx, dtype=np.float64)
    for c in COST_LEVELS:
        tag = f"{int(round(c * 10000))}bp"
        out_cols[f"hs300_buyhold_net_{tag}"] = out_cols["hs300_buyhold_gross"]
    summary_variants["hs300_buyhold"] = {
        "rule": "buyhold_000300",
        "trend_filter_ma200": False,
        "avg_invested_all": 1.0,
        "avg_invested_last_eval": 1.0,
        "n_rebalances": 0,
        "avg_one_side_turnover_per_rebal": 0.0,
        "ann_turnover_one_side": 0.0,
    }

    out_df = pd.DataFrame({"date": calendar[start_idx:].strftime("%Y-%m-%d")})
    for k, v in out_cols.items():
        out_df[k] = v
    csv_path = out_dir / "substrategy_returns.csv"
    out_df.to_csv(csv_path, index=False, float_format="%.10g")

    meta = {
        "calendar": "000300.SH trading dates",
        "basket": [{"code": c, "name": universe_names[c]} for c in universe_codes],
        "missing_close_counts": missing_counts,
        "sim_start": SIM_START,
        "eval_prices": "close-to-close price index (no dividend reinvestment)",
        "variants": summary_variants,
        "csv": str(csv_path),
        "rows": int(len(out_df)),
        "first_date": str(out_df["date"].iloc[0]),
        "last_date": str(out_df["date"].iloc[-1]),
    }
    (out_dir / "substrategy_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[substrategy] saved {csv_path} ({len(out_df)} rows, {len(PRIMARY_BASKET)} indices)")
    for name, s in summary_variants.items():
        print(f"  {name:22s} inv={s['avg_invested_last_eval']:.3f} turn1={s['avg_one_side_turnover_per_rebal']:.3f} ann_turn={s['ann_turnover_one_side']:.2f}")
    return meta


# ---------------------------------------------------------------------------
# Stage 3: correlations + fixed-ratio portfolios
# ---------------------------------------------------------------------------


def _curve_daily_returns(curve: dict[str, Any]) -> tuple[list[str], np.ndarray]:
    nav = np.asarray(curve["nav"], dtype=np.float64)
    r = np.empty(len(nav), dtype=np.float64)
    r[0] = nav[0] / INITIAL_CAPITAL - 1.0 if len(nav) else 0.0
    if len(nav) > 1:
        r[1:] = nav[1:] / nav[:-1] - 1.0
    return list(curve["dates"]), r


def _metrics_from_returns(r: np.ndarray, bench_ann: float) -> dict[str, Any]:
    r = np.asarray(r, dtype=np.float64)
    nav = np.cumprod(1.0 + r)
    total = float(nav[-1] - 1.0)
    periods = len(r) - 1
    annual = float((1.0 + total) ** (TD_PER_YEAR / periods) - 1.0) if periods > 0 else 0.0
    sharpe = float(core_metrics.sharpe_ratio(r.tolist(), RISK_FREE, TD_PER_YEAR, 1)) if len(r) > 1 else 0.0
    mdd = float(core_metrics.max_drawdown(nav.tolist())) if len(r) else 0.0
    vol = float(np.std(r, ddof=1) * math.sqrt(TD_PER_YEAR)) if len(r) > 1 else 0.0
    excess = annual - bench_ann
    return {
        "total_return": total,
        "annual": annual,
        "excess": excess,
        "sharpe": sharpe,
        "mdd": mdd,
        "vol": vol,
        "pass": bool(total >= 0.0 and excess > 0.0),
    }


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 3 or np.std(a) < 1e-15 or np.std(b) < 1e-15:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 3:
        return float("nan")
    ra = pd.Series(a).rank(method="average").to_numpy()
    rb = pd.Series(b).rank(method="average").to_numpy()
    return _pearson(ra, rb)


def _summarize_rows(rows_by_fold: dict[str, dict[str, Any]]) -> dict[str, Any]:
    rows = [rows_by_fold[f] for f in FOLD_NAMES_V2]
    turns = [r["turnover"] for r in rows if np.isfinite(r.get("turnover", float("nan")))]
    worst_fold = min(ALL_FOLDS, key=lambda f: rows_by_fold[f]["total_return"])
    return {
        "pass": int(sum(r["pass"] for r in rows)),
        "pe": int(sum(r["excess"] > 0 for r in rows)),
        "ann": float(np.median([r["annual"] for r in rows])),
        "exc": float(np.median([r["excess"] for r in rows])),
        "mdd": float(np.median([r["mdd"] for r in rows])),
        "sharpe": float(np.median([r["sharpe"] for r in rows])),
        "exp": float(np.mean([r["avg_exposure"] for r in rows])),
        "vol": float(np.median([r["vol"] for r in rows])),
        "turn": float(np.mean(turns)) if turns else float("nan"),
        "stale": int(sum(r.get("stale", 0) for r in rows)),
        "worst_fold": worst_fold,
        "worst_return": float(rows_by_fold[worst_fold]["total_return"]),
        "F7": float(rows_by_fold["F7"]["total_return"]),
        "F7_mdd": float(rows_by_fold["F7"]["mdd"]),
        "F11": float(rows_by_fold["F11"]["total_return"]),
        "F12": float(rows_by_fold["F12"]["total_return"]),
        "F12_mdd": float(rows_by_fold["F12"]["mdd"]),
        "F13_POST": float(rows_by_fold["F13_POST"]["total_return"]),
        "OOD_1M": float(rows_by_fold["OOD_1M"]["total_return"]),
    }


def _avg_summaries(items: list[dict[str, Any]]) -> dict[str, Any]:
    keys = ("pass", "pe", "ann", "exc", "mdd", "sharpe", "exp", "vol", "turn",
            "F7", "F7_mdd", "F11", "F12", "F12_mdd", "F13_POST", "OOD_1M")
    out: dict[str, Any] = {k: float(np.mean([it[k] for it in items])) for k in keys}
    out["stale"] = int(sum(it["stale"] for it in items))
    worst_item = min(items, key=lambda it: it["worst_return"])
    out["worst_fold"] = worst_item["worst_fold"]
    out["worst_return"] = float(worst_item["worst_return"])
    out["worst_return_grid_mean"] = float(np.mean([it["worst_return"] for it in items]))
    return out


def _combine_monthly(r_main: np.ndarray, r_sub: np.ndarray, dates: list[str], w_main: float) -> np.ndarray:
    v_main = w_main
    v_sub = 1.0 - w_main
    prev_tot = 1.0
    out = np.zeros(len(dates), dtype=np.float64)
    month_key = [d[:7] for d in dates]
    last_of_month = {
        month_key[i] for i in range(len(dates))
        if i == len(dates) - 1 or month_key[i + 1] != month_key[i]
    }
    for i in range(len(dates)):
        v_main *= 1.0 + r_main[i]
        v_sub *= 1.0 + r_sub[i]
        tot = v_main + v_sub
        out[i] = tot / prev_tot - 1.0
        prev_tot = tot
        if month_key[i] in last_of_month:
            v_main = w_main * tot
            v_sub = (1.0 - w_main) * tot
    return out


def _run_combine(args: argparse.Namespace) -> dict[str, Any]:
    t0 = time.perf_counter()
    out_dir = Path(args.out_dir)
    dual_dir = Path(args.dual_dir)
    by_fold = _load_curve_folds(out_dir)
    parity = _parity_check(by_fold, dual_dir)
    if parity["mismatches"]:
        raise ValueError(f"curve parity mismatch: {parity['mismatches'][:3]}")

    sub_path = out_dir / "substrategy_returns.csv"
    if not sub_path.exists():
        raise FileNotFoundError(f"run substrategy stage first: {sub_path}")
    sub_df = pd.read_csv(sub_path).set_index("date")
    sub_meta = json.loads((out_dir / "substrategy_meta.json").read_text(encoding="utf-8"))
    dual_summary = json.loads((dual_dir / "summary.json").read_text(encoding="utf-8"))

    # Benchmark annual per fold from dual radar folds JSON (annual - excess).
    bench_ann: dict[str, float] = {}
    for fn in ALL_FOLDS:
        ref = json.loads((dual_dir / "folds" / f"{fn}.json").read_text(encoding="utf-8"))
        key0 = f"exp_min__{DEFAULT_RAMP}__{GRID_TAGS[0]}"
        bench_ann[fn] = float(ref[key0]["annual"]) - float(ref[key0]["excess"])

    # Build per-fold daily returns for each curve and overlay.
    fold_main: dict[tuple[str, str, str], dict[str, Any]] = {}
    fold_sub: dict[tuple[str, str], np.ndarray] = {}
    metric_selfcheck_max = {"total_return": 0.0, "annual": 0.0, "mdd": 0.0, "sharpe": 0.0}
    for fn in ALL_FOLDS:
        for gtag in GRID_TAGS:
            for rname in RAMPS:
                key = f"exp_min__{rname}__{gtag}"
                c = by_fold[fn][key]
                dates, r_main = _curve_daily_returns(c["curve"])
                m = _metrics_from_returns(r_main, bench_ann[fn])
                for k, cur in metric_selfcheck_max.items():
                    metric_selfcheck_max[k] = max(cur, abs(float(m[k]) - float(c[k])))
                exp_daily = np.asarray(c["curve"]["exposure"], dtype=np.float64)
                fold_main[(fn, rname, gtag)] = {
                    "dates": dates,
                    "r": r_main,
                    "metrics": m,
                    "avg_exposure": float(np.mean(exp_daily)) if exp_daily.size else 0.0,
                    "turnover": float(c.get("turnover", float("nan"))),
                    "stale": int(c.get("stale", 0)),
                    "mdd": float(c["mdd"]),
                }
    # Align overlay returns to each fold's curve dates (same dates across grids/ramps within a fold).
    for fn in ALL_FOLDS:
        dates = fold_main[(fn, DEFAULT_RAMP, GRID_TAGS[0])]["dates"]
        for variant in SUBSTRATEGY_VARIANTS:
            missing = [d for d in dates if d not in sub_df.index]
            if missing:
                raise ValueError(f"{fn} dates missing from substrategy CSV: {missing[:5]}")
            r_sub = sub_df.loc[dates, f"{variant}_gross"].to_numpy(dtype=np.float64)
            # Baseline curve starts with initial capital at day-1 close (r[0]=0); a
            # sleeve entered at day-1 close earns no day-1 return either.
            r_sub = r_sub.copy()
            r_sub[0] = 0.0
            fold_sub[(fn, variant)] = r_sub

    # Correlations: per-fold and pooled unique-date (F1..F12 + F13_POST).
    def _corr_block(variant: str) -> dict[str, Any]:
        per_config: dict[str, Any] = {}
        pooled_by_config: dict[str, dict[str, Any]] = {}
        for rname in RAMPS:
            for gtag in GRID_TAGS:
                cfg = f"{rname}__{gtag}"
                pears: list[float] = []
                sprs: list[float] = []
                for fn in ALL_FOLDS:
                    fm = fold_main[(fn, rname, gtag)]
                    rs = fold_sub[(fn, variant)]
                    rm = fm["r"][1:] if len(fm["r"]) > 1 else fm["r"]
                    rsub_a = rs[1:] if len(rs) > 1 else rs
                    pears.append(_pearson(rm, rsub_a))
                    sprs.append(_spearman(rm, rsub_a))
                # pooled dedup: prefer F1..F12 then F13_POST; OOD_1M overlaps F13_POST
                seen: dict[str, tuple[float, float]] = {}
                for fn in NON_OVERLAP_FOLDS:
                    fm = fold_main[(fn, rname, gtag)]
                    rs = fold_sub[(fn, variant)]
                    for d, a, b in zip(fm["dates"][1:], fm["r"][1:], rs[1:]):
                        if d not in seen:
                            seen[d] = (float(a), float(b))
                arr = np.array(list(seen.values()), dtype=np.float64)
                pooled_by_config[cfg] = {
                    "pearson": _pearson(arr[:, 0], arr[:, 1]),
                    "spearman": _spearman(arr[:, 0], arr[:, 1]),
                    "n_days": int(len(arr)),
                }
                per_config[cfg] = {
                    "pearson_mean_fold": float(np.nanmean(pears)),
                    "pearson_min_fold": float(np.nanmin(pears)),
                    "pearson_max_fold": float(np.nanmax(pears)),
                    "spearman_mean_fold": float(np.nanmean(sprs)),
                    "pooled_pearson": pooled_by_config[cfg]["pearson"],
                    "pooled_spearman": pooled_by_config[cfg]["spearman"],
                }
        pooled_p = [v["pearson"] for v in pooled_by_config.values()]
        pooled_s = [v["spearman"] for v in pooled_by_config.values()]
        return {
            "by_config": per_config,
            "pooled_pearson_min": float(np.nanmin(pooled_p)),
            "pooled_pearson_max": float(np.nanmax(pooled_p)),
            "pooled_pearson_mean": float(np.nanmean(pooled_p)),
            "pooled_spearman_min": float(np.nanmin(pooled_s)),
            "pooled_spearman_max": float(np.nanmax(pooled_s)),
            "pooled_spearman_mean": float(np.nanmean(pooled_s)),
            "target_lt_0_4_all_configs": bool(all(v < 0.4 for v in pooled_p)),
        }

    corr: dict[str, Any] = {}
    for variant in SUBSTRATEGY_VARIANTS:
        corr[variant] = _corr_block(variant)

    def _grid_summary(rows_by_fold: dict[str, dict[str, Any]]) -> dict[str, Any]:
        return _summarize_rows(rows_by_fold)

    # Organize: base[ramp] -> by_grid / summary_4grid
    result: dict[str, Any] = {
        "meta": {
            "dual_dir": str(dual_dir),
            "out_dir": str(out_dir),
            "basket": sub_meta["basket"],
            "substrategy_variants": list(SUBSTRATEGY_VARIANTS),
            "ramps": list(RAMPS),
            "grids": list(GRID_TAGS),
            "portfolio_weights_main": list(PORTFOLIO_MAIN_WEIGHTS),
            "cost_levels_one_way": list(COST_LEVELS),
            "price_basis": "main strategy: backtest-core raw-price end-to-end; overlay: index close-to-close price-index (no dividends, no fees in gross)",
            "rebalance_rules": {
                "overlay": "month-end close signal -> weights applied from next trading day (T+1); equal weight or top-2 risk-adjusted 12m momentum; optional MA200 trend filter on 000300",
                "portfolio_daily": "constant fixed ratio rebalanced every trading day, zero extra cost",
                "portfolio_monthly": "fixed ratio reset at each month-end close, drift inside month",
            },
        },
        "curve_parity": parity,
        "metric_selfcheck_max_abs_diff": metric_selfcheck_max,
        "substrategy_meta": sub_meta["variants"],
        "correlation": corr,
        "baseline": {},
        "portfolios": {},
        "cash_controls": {},
        "overlay_only": {},
    }

    for rname in RAMPS:
        base_by_grid: dict[str, Any] = {}
        base_rows_all_grids: list[dict[str, Any]] = []
        for gtag in GRID_TAGS:
            rows: dict[str, dict[str, Any]] = {}
            for fn in ALL_FOLDS:
                fm = fold_main[(fn, rname, gtag)]
                m = dict(fm["metrics"])
                m["avg_exposure"] = fm["avg_exposure"]
                m["turnover"] = fm["turnover"]
                m["stale"] = fm["stale"]
                rows[fn] = m
            s = _grid_summary(rows)
            base_by_grid[gtag] = s
            base_rows_all_grids.append(s)
        base_summary = _avg_summaries(base_rows_all_grids)
        result["baseline"][rname] = {
            "summary_4grid": base_summary,
            "by_grid": base_by_grid,
        }
        ref_sig = dual_summary["by_ramp_f1_10"][rname]["exp_min"]
        result.setdefault("baseline_selfcheck_vs_dual_summary", {})[rname] = {
            k: abs(float(base_summary[k]) - float(ref_sig[k]))
            for k in ("pass", "pe", "ann", "exc", "mdd", "sharpe", "exp", "turn", "F7", "F11", "F12", "F13_POST", "OOD_1M")
        }

        # Overlay-only
        ov_by_grid: dict[str, Any] = {}
        ov_all: list[dict[str, Any]] = []
        for gtag in GRID_TAGS:
            # overlay metrics are grid-independent; compute once per grid tag for structure consistency
            rows_ov: dict[str, dict[str, Any]] = {}
            for fn in ALL_FOLDS:
                dates = fold_main[(fn, rname, gtag)]["dates"]
                # r_sub in fold_sub already has r0=0 aligned to this fold's dates
                rs = fold_sub[(fn, "div_lowvol_ew")]
                m = _metrics_from_returns(rs, bench_ann[fn])
                inv = sub_df.loc[dates, "div_lowvol_ew_inv"].to_numpy(dtype=np.float64)
                m["avg_exposure"] = float(np.mean(inv))
                m["turnover"] = 0.0
                m["stale"] = 0
                rows_ov[fn] = m
            s = _grid_summary(rows_ov)
            ov_by_grid[gtag] = s
            ov_all.append(s)
        result["overlay_only"][rname] = {"div_lowvol_ew": _avg_summaries(ov_all)}
        for variant in SUBSTRATEGY_VARIANTS:
            variant_ov: list[dict[str, Any]] = []
            for gtag in GRID_TAGS:
                rows_ov = {}
                for fn in ALL_FOLDS:
                    dates = fold_main[(fn, rname, gtag)]["dates"]
                    rs = fold_sub[(fn, variant)]
                    m = _metrics_from_returns(rs, bench_ann[fn])
                    inv = sub_df.loc[dates, f"{variant}_inv"].to_numpy(dtype=np.float64)
                    m["avg_exposure"] = float(np.mean(inv))
                    m["turnover"] = 0.0
                    m["stale"] = 0
                    rows_ov[fn] = m
                variant_ov.append(_grid_summary(rows_ov))
            result["overlay_only"][rname][variant] = _avg_summaries(variant_ov)

        # Portfolios: each variant x weight x rebal mode; primary cost=gross, plus net5 sensitivity
        for variant in SUBSTRATEGY_VARIANTS:
            variant_out: dict[str, Any] = {}
            for w_main in PORTFOLIO_MAIN_WEIGHTS:
                wkey = f"m{int(round(w_main * 100))}_s{int(round((1 - w_main) * 100))}"
                variant_out[wkey] = {}
                for rebal in ("daily", "monthly"):
                    for cost_tag, sub_col_suffix in (("gross", "gross"), ("net5bp", "net_5bp")):
                        if cost_tag == "net5bp" and rebal != "daily":
                            continue
                        grid_summaries: list[dict[str, Any]] = []
                        by_grid: dict[str, Any] = {}
                        for gtag in GRID_TAGS:
                            rows_pf: dict[str, dict[str, Any]] = {}
                            for fn in ALL_FOLDS:
                                fm = fold_main[(fn, rname, gtag)]
                                dates = fm["dates"]
                                r_main = fm["r"]
                                if cost_tag == "gross":
                                    r_sub = fold_sub[(fn, variant)].copy()
                                else:
                                    r_sub = sub_df.loc[dates, f"{variant}_net_5bp"].to_numpy(dtype=np.float64).copy()
                                    r_sub[0] = 0.0
                                if rebal == "daily":
                                    r_p = w_main * r_main + (1.0 - w_main) * r_sub
                                else:
                                    r_p = _combine_monthly(r_main, r_sub, dates, w_main)
                                m = _metrics_from_returns(r_p, bench_ann[fn])
                                inv = sub_df.loc[dates, f"{variant}_inv"].to_numpy(dtype=np.float64)
                                m["avg_exposure"] = float(w_main * fm["avg_exposure"] + (1.0 - w_main) * np.mean(inv))
                                m["turnover"] = fm["turnover"]
                                m["stale"] = fm["stale"]
                                rows_pf[fn] = m
                            s = _grid_summary(rows_pf)
                            by_grid[gtag] = s
                            grid_summaries.append(s)
                        key = f"{rebal}__{cost_tag}"
                        variant_out[wkey][key] = {
                            "summary_4grid": _avg_summaries(grid_summaries),
                            "by_grid": by_grid,
                        }
            result["portfolios"].setdefault(rname, {})[variant] = variant_out

        # Cash-mix controls: w*main + (1-w)*cash (0% and 1.1% repo)
        for w_main in PORTFOLIO_MAIN_WEIGHTS:
            wkey = f"m{int(round(w_main * 100))}_s{int(round((1 - w_main) * 100))}"
            for cash_tag, cash_daily in (
                ("cash0", 0.0),
                ("cash1p1", (1.011) ** (1.0 / TD_PER_YEAR) - 1.0),
            ):
                grid_summaries_c = []
                for gtag in GRID_TAGS:
                    rows_c: dict[str, dict[str, Any]] = {}
                    for fn in ALL_FOLDS:
                        fm = fold_main[(fn, rname, gtag)]
                        r_c = w_main * fm["r"] + (1.0 - w_main) * cash_daily
                        m = _metrics_from_returns(r_c, bench_ann[fn])
                        m["avg_exposure"] = float(w_main * fm["avg_exposure"])
                        m["turnover"] = fm["turnover"]
                        m["stale"] = fm["stale"]
                        rows_c[fn] = m
                    grid_summaries_c.append(_grid_summary(rows_c))
                result["cash_controls"].setdefault(rname, {}).setdefault(wkey, {})[cash_tag] = _avg_summaries(grid_summaries_c)

    result["elapsed_sec"] = round(time.perf_counter() - t0, 1)
    result = _compact(result)
    res_path = Path(args.result_json)
    res_path.parent.mkdir(parents=True, exist_ok=True)
    res_path.write_text(json.dumps(result, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(f"[combine] wrote {res_path}")
    _print_report_tables(result)
    return result


def _compact(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _compact(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_compact(v) for v in obj]
    if isinstance(obj, float):
        if not math.isfinite(obj):
            return None
        return round(obj, 6)
    if isinstance(obj, (np.floating,)):
        val = float(obj)
        return round(val, 6) if math.isfinite(val) else None
    if isinstance(obj, (np.integer,)):
        return int(obj)
    return obj


def _print_report_tables(result: dict[str, Any]) -> None:
    print("\n=== Curve parity ===")
    print(json.dumps(result["curve_parity"], indent=1))
    print("\n=== Correlation (pooled unique days) ===")
    for variant, blocker in result["correlation"].items():
        print(f"{variant:24s} pearson[{blocker['pooled_pearson_min']:+.3f},{blocker['pooled_pearson_max']:+.3f}] "
              f"spearman[{blocker['pooled_spearman_min']:+.3f},{blocker['pooled_spearman_max']:+.3f}] "
              f"all<0.4={blocker['target_lt_0_4_all_configs']}")
    for rname in RAMPS:
        print(f"\n=== ramp {rname} ===")
        b = result["baseline"][rname]["summary_4grid"]
        print(f"baseline: pass={b['pass']:.2f} ann={b['ann']*100:+.1f}% sh={b['sharpe']:+.2f} mdd={b['mdd']*100:.1f}% "
              f"exp={b['exp']*100:.1f}% vol={b['vol']*100:.1f}% worst={b['worst_return']*100:+.1f}% "
              f"F7={b['F7']*100:+.1f}% F7mdd={b['F7_mdd']*100:.1f}% F12={b['F12']*100:+.1f}% F12mdd={b['F12_mdd']*100:.1f}% "
              f"F13={b['F13_POST']*100:+.1f}% OOD={b['OOD_1M']*100:+.1f}%")
        for variant in ("div_lowvol_ew", "div_lowvol_rot2", "div_lowvol_ew_ma200", "div_lowvol_rot2_ma200"):
            ov = result["overlay_only"][rname][variant]
            print(f"overlay {variant:22s}: ann={ov['ann']*100:+.1f}% sh={ov['sharpe']:+.2f} mdd={ov['mdd']*100:.1f}% "
                  f"vol={ov['vol']*100:.1f}% exp={ov['exp']*100:.1f}%")
            for wkey in ("m90_s10", "m80_s20", "m70_s30"):
                s = result["portfolios"][rname][variant][wkey]["daily__gross"]["summary_4grid"]
                print(f"  {wkey}: pass={s['pass']:.2f} ann={s['ann']*100:+.1f}% sh={s['sharpe']:+.2f} "
                      f"mdd={s['mdd']*100:.1f}% exp={s['exp']*100:.1f}% vol={s['vol']*100:.1f}% "
                      f"worst={s['worst_return']*100:+.1f}% F7={s['F7']*100:+.1f}% F7mdd={s['F7_mdd']*100:.1f}% "
                      f"F12={s['F12']*100:+.1f}% F12mdd={s['F12_mdd']*100:.1f}% "
                      f"F13={s['F13_POST']*100:+.1f}% OOD={s['OOD_1M']*100:+.1f}%")
            for wkey in ("m80_s20",):
                c = result["cash_controls"][rname][wkey]["cash0"]
                print(f"  {wkey} cash0: pass={c['pass']:.2f} ann={c['ann']*100:+.1f}% sh={c['sharpe']:+.2f} "
                      f"mdd={c['mdd']*100:.1f}% exp={c['exp']*100:.1f}% vol={c['vol']*100:.1f}%")


def main() -> int:
    p = argparse.ArgumentParser(description="Low-correlation index overlay vs B4060_robust_v2")
    p.add_argument("--stage", choices=("curves", "substrategy", "combine", "all"), default="all")
    p.add_argument("--dual-dir", default=DEFAULT_DUAL_DIR)
    p.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    p.add_argument("--robust-root", default=DEFAULT_OUT_ROOT)
    p.add_argument("--panel-dir", default=DEFAULT_PANEL_DIR)
    p.add_argument("--raw-market-dir", default=DEFAULT_RAW_MARKET_DIR)
    p.add_argument("--status-db", default=DEFAULT_STATUS_DB)
    p.add_argument("--index-dir", default=DEFAULT_INDEX_DIR)
    p.add_argument("--index-kline-dir", default=DEFAULT_INDEX_KLINE_DIR)
    p.add_argument("--new-parquet", default=DEFAULT_NEW_PARQUET)
    p.add_argument("--result-json", default=DEFAULT_RESULT_JSON)
    p.add_argument("--workers", type=int, default=2)
    args = p.parse_args()

    if args.stage in ("curves", "all"):
        _run_curves(args)
    if args.stage in ("substrategy", "all"):
        _build_substrategy(args)
    if args.stage in ("combine", "all"):
        _run_combine(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
