"""Stability-focused upgrade pipeline for B4060_p10 (anti-luck, <=10 stocks).

Addresses the exact sources of variance diagnosed by ``hparam_validate_b4060.py``
and ``eval_cash_policy_tier2e.py``:
  1. Multi-seed + multi-depth ensemble (10 seeds across ``depth in {5, 6}``,
     ``min_child_weight=150``, ``reg_lambda=30``) to cut 3-seed variance.
  2. Eliminates ``E6_pit_hy`` early-stopping collapse to 1-10 trees (compares
     ``hy_es40`` vs heavily regularized fixed ``hy_fix60`` / ``hy_fix100``).
  3. Compares ``exp_es40`` vs fixed ``exp_fix100`` (no noisy val-RMSE stopping).
  4. Tests smooth/soft exposure sizing using the validated ``Tier 2E``
     ``cash_rank_t`` signal (``P_style_idx`` & ``P_ALL_5`` ``xgb5``) with
     strictly ``<= val_end`` quantiles (no hard ``gt58`` cliff).

Evaluates across ALL 14 windows (``F1..F10 + F11 + F12 + F13_POST + OOD_1M``)
with ``fee_mode="historical"``, ``cash_dividend_20pct_stress``, ``<=10`` slots,
disjoint seed-subset spread, 7-point wide threshold plateau (``700..1300``),
liquidity plateau, blend-weight plateau, and optional C3 ledger check.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import date as _date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb

from data.labels import rank_ic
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
from scripts.research.walkforward_folds_v2 import FOLD_NAMES_V2

DEFAULT_PANEL_DIR = "tmp/new_data_20261226/panel_cache"
DEFAULT_TIER2E_PREDS = "logs/research_cache_20261226/tier2e_preds.json"
DEFAULT_OUT_ROOT = "logs/b4060_robust_20261226"
TAX_POLICY = "cash_dividend_20pct_stress"
GUARD_DAYS = 11

SEEDS_10: tuple[int, ...] = (42, 123, 2024, 7, 99, 777, 11, 29, 53, 89)
WIDE_THRS: tuple[int, ...] = (700, 800, 900, 1000, 1100, 1200, 1300)
NARROW_THRS: tuple[int, ...] = (990, 995, 998, 1000, 1002, 1005, 1010)
MID_THRS: tuple[int, ...] = (950, 975, 990, 1000, 1010, 1025, 1050)


def _daily_centered_rank(values: np.ndarray, dates: np.ndarray, method: str = "average") -> np.ndarray:
    s = pd.Series(values, dtype=np.float64)
    r = s.groupby(dates, sort=False).rank(pct=True, method=method) - 0.5
    return r.to_numpy(dtype=np.float32)


def _mean_ic(preds: np.ndarray, y: np.ndarray, dates: np.ndarray) -> float:
    ok = np.isfinite(preds) & np.isfinite(y)
    if not np.any(ok):
        return float("nan")
    df = pd.DataFrame({"d": dates[ok], "p": preds[ok], "y": y[ok]})
    ics = [rank_ic(g["p"].to_numpy(), g["y"].to_numpy()) for _, g in df.groupby("d", sort=False) if len(g) >= 20]
    return float(np.mean(ics)) if ics else float("nan")


def _safe_bounds(dates: np.ndarray, start: str, end: str, guard: int = GUARD_DAYS) -> tuple[int, int]:
    """Return contiguous slice bounds ``[i0, j1)`` strictly purged by ``guard`` dates."""
    i0 = int(np.searchsorted(dates, np.datetime64(start, "D"), side="left"))
    i1 = int(np.searchsorted(dates, np.datetime64(end, "D"), side="right"))
    sd = dates[i0:i1]
    uniq = np.unique(sd)
    if len(uniq) <= guard:
        return i0, i0
    cut = uniq[-guard]
    j1 = int(np.searchsorted(dates, cut, side="left"))
    return i0, max(i0, min(i1, j1))


def _load_170_contiguous(panel_dir: Path, a: int, b: int, mask: np.ndarray | None = None) -> np.ndarray:
    x1 = np.load(panel_dir / "X_f71.npy", mmap_mode="r")[a:b]
    x2 = np.load(panel_dir / "X_extra.npy", mmap_mode="r")[a:b]
    x3 = np.load(panel_dir / "X_pitfin.npy", mmap_mode="r")[a:b]
    if mask is not None:
        n = int(np.count_nonzero(mask))
        out = np.empty((n, x1.shape[1] + x2.shape[1] + x3.shape[1]), dtype=np.float32)
        c1, c2 = x1.shape[1], x1.shape[1] + x2.shape[1]
        out[:, :c1] = x1[mask]
        out[:, c1:c2] = x2[mask]
        out[:, c2:] = x3[mask]
        return out
    out = np.empty((b - a, x1.shape[1] + x2.shape[1] + x3.shape[1]), dtype=np.float32)
    c1, c2 = x1.shape[1], x1.shape[1] + x2.shape[1]
    out[:, :c1] = x1
    out[:, c1:c2] = x2
    out[:, c2:] = x3
    return out


def _fit_xgb_seed(
    dtr: xgb.QuantileDMatrix,
    dva: xgb.QuantileDMatrix | None,
    dte: xgb.DMatrix,
    *,
    seed: int,
    max_depth: int,
    lr: float,
    num_round: int,
    es_rounds: int | None,
    mcw: float,
    reg_lambda: float,
    subsample: float,
    colsample: float,
    max_bin: int = 128,
) -> tuple[np.ndarray, int]:
    params: dict[str, Any] = {
        "objective": "reg:squarederror",
        "eval_metric": "rmse",
        "tree_method": "hist",
        "device": "cuda",
        "max_bin": max_bin,
        "learning_rate": lr,
        "max_depth": max_depth,
        "subsample": subsample,
        "colsample_bytree": colsample,
        "reg_lambda": reg_lambda,
        "min_child_weight": mcw,
        "seed": seed,
    }
    if es_rounds is not None and dva is not None:
        bst = xgb.train(
            params,
            dtr,
            num_boost_round=num_round,
            evals=[(dva, "val")],
            early_stopping_rounds=es_rounds,
            verbose_eval=False,
        )
        best_it = int(bst.best_iteration + 1)
        pred = bst.predict(dte, iteration_range=(0, best_it)).astype(np.float32)
    else:
        bst = xgb.train(params, dtr, num_boost_round=num_round, verbose_eval=False)
        best_it = int(num_round)
        pred = bst.predict(dte).astype(np.float32)
    del bst
    return pred, best_it


def _save_seed_preds(out_dir: Path, arm: str, fn: str, preds_by_seed: dict[int, np.ndarray]) -> None:
    d = out_dir / "raw_preds" / arm / fn
    d.mkdir(parents=True, exist_ok=True)
    for s, arr in preds_by_seed.items():
        np.save(d / f"s{s}.npy", arr.astype(np.float32))


def _load_seed_preds(out_dir: Path, arm: str, fn: str, seeds: tuple[int, ...]) -> np.ndarray:
    d = out_dir / "raw_preds" / arm / fn
    acc = np.zeros_like(np.load(d / f"s{seeds[0]}.npy"), dtype=np.float64)
    for s in seeds:
        acc += np.load(d / f"s{s}.npy").astype(np.float64)
    return acc / len(seeds)


def train_robust(panel_dir: Path, out_root: Path, folds: list[str], seeds: tuple[int, ...] = SEEDS_10) -> None:
    """Train 10-seed depth={5,6} mcw=150 reg_lambda=30 expanding & stabilized half_year arms."""
    t_all = time.perf_counter()
    dates = np.load(panel_dir / "dates.npy")
    codes = np.load(panel_dir / "codes.npy")
    y10_all = np.load(panel_dir / "y10.npy").astype(np.float32)

    # Precompute daily centered rank label ONCE across the entire panel (~2-4s).
    t_lbl = time.perf_counter()
    ok_all = np.isfinite(y10_all)
    y_rank_all = np.full(len(y10_all), np.nan, dtype=np.float32)
    y_rank_all[ok_all] = _daily_centered_rank(y10_all[ok_all], dates[ok_all])
    print(f"[train] Precomputed full-panel y10 daily centered rank in {time.perf_counter()-t_lbl:.1f}s", flush=True)

    meta_path = out_root / "train_meta.json"
    meta: dict[str, Any] = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}

    # Alternate depths across the 10 seeds so every disjoint 3-seed/5-seed group stays mixed where possible.
    # Seeds 0,2,4,6,8 -> depth 5; seeds 1,3,5,7,9 -> depth 6 (balanced 5+5).
    def _depth_for(idx: int) -> int:
        return 5 if idx % 2 == 0 else 6

    for fn in folds:
        f_exp = _get_fold(fn, "expanding")
        f_hy = _get_fold(fn, "half_year")
        te_a = int(np.searchsorted(dates, np.datetime64(f_exp.test_start, "D"), side="left"))
        te_b = int(np.searchsorted(dates, np.datetime64(f_exp.test_end, "D"), side="right"))
        d_te = dates[te_a:te_b]
        c_te = codes[te_a:te_b]
        y_te = y10_all[te_a:te_b].astype(np.float64)

        arm_names = ("exp_es40", "exp_fix100", "hy_es40", "hy_fix60", "hy_fix100")
        need_exp = any(not (out_root / "raw_preds" / a / fn / f"s{seeds[-1]}.npy").exists() for a in ("exp_es40", "exp_fix100"))
        need_hy = any(not (out_root / "raw_preds" / a / fn / f"s{seeds[-1]}.npy").exists() for a in ("hy_es40", "hy_fix60", "hy_fix100"))
        if not need_exp and not need_hy:
            continue

        fold_meta: dict[str, Any] = meta.get(fn, {})
        t_f = time.perf_counter()
        x_te = _load_170_contiguous(panel_dir, te_a, te_b)
        dte = xgb.DMatrix(x_te)
        del x_te

        # Save test index metadata once per fold for backtest loading.
        idx_dir = out_root / "fold_index"
        idx_dir.mkdir(parents=True, exist_ok=True)
        np.savez(idx_dir / f"{fn}.npz", dates=d_te.astype("datetime64[us]"), codes=c_te, true_ret=y_te)

        # ---- Half-year arms (fast ~10s data + ~15-30s total for 30 models!) ----
        if need_hy:
            t_d = time.perf_counter()
            tr_a, tr_b = _safe_bounds(dates, f_hy.train_start, f_hy.train_end, GUARD_DAYS)
            va_a, va_b = _safe_bounds(dates, f_hy.val_start, f_hy.val_end, GUARD_DAYS)
            m_tr = ok_all[tr_a:tr_b]
            m_va = ok_all[va_a:va_b]
            x_tr = _load_170_contiguous(panel_dir, tr_a, tr_b, m_tr)
            y_tr = y_rank_all[tr_a:tr_b][m_tr]
            x_va = _load_170_contiguous(panel_dir, va_a, va_b, m_va)
            y_va = y_rank_all[va_a:va_b][m_va]
            dtr = xgb.QuantileDMatrix(x_tr, label=y_tr, max_bin=128)
            dva = xgb.QuantileDMatrix(x_va, label=y_va, ref=dtr, max_bin=128)
            del x_tr, y_tr, x_va, y_va
            data_sec = time.perf_counter() - t_d

            hy_cfgs = [
                ("hy_es40", 0.03, 350, 40),
                ("hy_fix60", 0.03, 60, None),
                ("hy_fix100", 0.03, 100, None),
            ]
            for arm, lr, n_rd, es_rd in hy_cfgs:
                t_a = time.perf_counter()
                preds: dict[int, np.ndarray] = {}
                iters: list[int] = []
                for idx, s in enumerate(seeds):
                    pr, it = _fit_xgb_seed(
                        dtr, dva, dte,
                        seed=s, max_depth=_depth_for(idx), lr=lr, num_round=n_rd,
                        es_rounds=es_rd, mcw=150.0, reg_lambda=30.0,
                        subsample=0.8, colsample=0.6, max_bin=128,
                    )
                    preds[s] = pr
                    iters.append(it)
                _save_seed_preds(out_root, arm, fn, preds)
                ens = np.mean(np.stack(list(preds.values()), axis=0), axis=0)
                fold_meta[arm] = {
                    "iters": iters,
                    "fit_sec": round(time.perf_counter() - t_a, 2),
                    "data_sec": round(data_sec, 2),
                    "n_unique": int(len(np.unique(ens))),
                    "n_rows": int(len(ens)),
                    "ic": round(_mean_ic(ens, y_te, d_te), 5),
                }
            del dtr, dva
            gc.collect()

        # ---- Expanding arms (single shared QDM per fold!) ----
        if need_exp:
            t_d = time.perf_counter()
            tr_a, tr_b = _safe_bounds(dates, f_exp.train_start, f_exp.train_end, GUARD_DAYS)
            va_a, va_b = _safe_bounds(dates, f_exp.val_start, f_exp.val_end, GUARD_DAYS)
            m_tr = ok_all[tr_a:tr_b]
            m_va = ok_all[va_a:va_b]
            x_tr = _load_170_contiguous(panel_dir, tr_a, tr_b, m_tr)
            y_tr = y_rank_all[tr_a:tr_b][m_tr]
            x_va = _load_170_contiguous(panel_dir, va_a, va_b, m_va)
            y_va = y_rank_all[va_a:va_b][m_va]
            dtr = xgb.QuantileDMatrix(x_tr, label=y_tr, max_bin=128)
            dva = xgb.QuantileDMatrix(x_va, label=y_va, ref=dtr, max_bin=128)
            del x_tr, y_tr, x_va, y_va
            data_sec = time.perf_counter() - t_d

            exp_cfgs = [
                ("exp_es40", 0.04, 450, 40),
                ("exp_fix100", 0.04, 100, None),
            ]
            for arm, lr, n_rd, es_rd in exp_cfgs:
                t_a = time.perf_counter()
                preds = {}
                iters = []
                for idx, s in enumerate(seeds):
                    pr, it = _fit_xgb_seed(
                        dtr, dva, dte,
                        seed=s, max_depth=_depth_for(idx), lr=lr, num_round=n_rd,
                        es_rounds=es_rd, mcw=150.0, reg_lambda=30.0,
                        subsample=0.8, colsample=0.75, max_bin=128,
                    )
                    preds[s] = pr
                    iters.append(it)
                _save_seed_preds(out_root, arm, fn, preds)
                ens = np.mean(np.stack(list(preds.values()), axis=0), axis=0)
                fold_meta[arm] = {
                    "iters": iters,
                    "fit_sec": round(time.perf_counter() - t_a, 2),
                    "data_sec": round(data_sec, 2),
                    "n_unique": int(len(np.unique(ens))),
                    "n_rows": int(len(ens)),
                    "ic": round(_mean_ic(ens, y_te, d_te), 5),
                }
            del dtr, dva
            gc.collect()

        del dte
        gc.collect()
        meta[fn] = fold_meta
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        parts = [f"{a}=IC:{fold_meta[a]['ic']:.4f}/u:{fold_meta[a]['n_unique']*100//fold_meta[a]['n_rows']}%" for a in arm_names if a in fold_meta]
        print(f"[train] {fn:9s} ({time.perf_counter()-t_f:5.1f}s) | " + " ".join(parts), flush=True)

    print(f"[train] All folds complete in {(time.perf_counter()-t_all)/60:.1f}m", flush=True)


def _blend_rank_score(exp_pred: np.ndarray, hy_pred: np.ndarray, d_te: np.ndarray, w_exp: float) -> np.ndarray:
    re = _daily_centered_rank(exp_pred, d_te).astype(np.float64)
    rh = _daily_centered_rank(hy_pred, d_te).astype(np.float64)
    return _daily_centered_rank(w_exp * re + (1.0 - w_exp) * rh, d_te).astype(np.float64) * 0.05


def _build_soft_exposure_maps(
    tier2e_preds_path: Path,
    model_key: str,
    fold: str,
) -> dict[str, tuple[str, dict[_date, float]]]:
    """Build strictly causal exposure maps from ``Tier 2E`` ``cash_rank_t`` predictions."""
    if not tier2e_preds_path.exists():
        return {}
    all_p = json.loads(tier2e_preds_path.read_text(encoding="utf-8"))
    if model_key not in all_p:
        return {}
    fp = all_p[model_key]["folds"].get(fold)
    if not fp or not fp.get("active", True):
        return {}
    dates_l = [_date.fromisoformat(s) for s in fp["dates"]]
    preds = np.asarray(fp["pred"], dtype=np.float64)
    # Use training-period quantiles strictly (<= val_end): tier2e_preds stores q20/q40/q80/q90.
    q20 = float(fp["q20"])
    q40 = float(fp["q40"])
    q80 = float(fp["q80"])
    q90 = float(fp["q90"])
    q60 = 0.5 * (q40 + q80)

    def _ramp(p: float, lo: float, hi: float, floor: float) -> float:
        if hi <= lo:
            return floor if p >= hi else 1.0
        if p <= lo:
            return 1.0
        if p >= hi:
            return floor
        return 1.0 - (1.0 - floor) * ((p - lo) / (hi - lo))

    return {
        "pause_q80": ("pause_buy", {d: (0.0 if p >= q80 else 1.0) for d, p in zip(dates_l, preds, strict=True)}),
        "pause_q90": ("pause_buy", {d: (0.0 if p >= q90 else 1.0) for d, p in zip(dates_l, preds, strict=True)}),
        "ramp_q40_q90_f40": ("max_exposure", {d: _ramp(p, q40, q90, 0.40) for d, p in zip(dates_l, preds, strict=True)}),
        "ramp_q40_q90_f50": ("max_exposure", {d: _ramp(p, q40, q90, 0.50) for d, p in zip(dates_l, preds, strict=True)}),
        "ramp_q60_q90_f40": ("max_exposure", {d: _ramp(p, q60, q90, 0.40) for d, p in zip(dates_l, preds, strict=True)}),
        "ramp_q60_q90_f50": ("max_exposure", {d: _ramp(p, q60, q90, 0.50) for d, p in zip(dates_l, preds, strict=True)}),
        "ramp_q20_q90_f50": ("max_exposure", {d: _ramp(p, q20, q90, 0.50) for d, p in zip(dates_l, preds, strict=True)}),
    }


def _avg_rank_ties(vals: np.ndarray) -> np.ndarray:
    order = np.argsort(vals, kind="mergesort")
    ranks = np.empty(len(vals), dtype=np.float64)
    i = 0
    while i < len(vals):
        j = i
        while j + 1 < len(vals) and vals[order[j + 1]] == vals[order[i]]:
            j += 1
        avg = 0.5 * (i + j) + 1.0
        ranks[order[i : j + 1]] = avg
        i = j + 1
    return ranks


def _spearman_avg(a: np.ndarray, b: np.ndarray) -> float | None:
    if np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return None
    ra, rb = _avg_rank_ties(a), _avg_rank_ties(b)
    c = float(np.corrcoef(ra, rb)[0, 1])
    return c if math.isfinite(c) else None


def _run_one_bt(
    *,
    name: str,
    cache: dict[str, Any],
    context: Any,
    dummy_pq: str,
    raw_dir: str,
    b_dec: dict[str, Any],
    b_act: dict[str, Any],
    n_days: int,
    liq_fn: Any,
    thr: int,
    action_mode: str = "baseline",
    exposure_map: dict[_date, float] | None = None,
    ledger_path: Path | None = None,
) -> dict[str, Any]:
    if action_mode != "baseline" and exposure_map is not None:
        r = _run_arm_on_fold(
            cache=cache,
            context=context,
            dummy_pq=dummy_pq,
            raw_market_dir=raw_dir,
            b_dec=b_dec,
            b_act=b_act,
            n_days=n_days,
            liq_lookup=liq_fn,
            arm_spec={
                "name": name,
                "threshold": thr,
                "action_mode": action_mode,
                "exposure_lookup": exposure_map,
            },
        )
        return {
            "total_return": float(r["total_return"]),
            "annual": float(r["annual"]),
            "bench_cum": float(b_dec["cumulative"]),
            "excess": float(r["excess"]),
            "sharpe": float(r["sharpe"]),
            "mdd": float(r["mdd"]),
            "stale": int(r["stale"]),
            "price_basis": str(r["price_basis"]),
            "avg_exposure": float(r.get("avg_exposure", 1.0)),
            "c3_ok": None,
            "pass": bool(r["pass"]),
        }
    params: dict[str, Any] = {"target_size": 100, "sell_buffer": thr - 100, "buy_eligible_lookup": liq_fn}
    pb = "raw"
    try:
        o = wfe._run_fold_backtest(
            cache, parquet=dummy_pq, mode="target", context=context,
            raw_market_dir=raw_dir, fee_mode="historical",
            ledger_path=ledger_path, **params,
        )
    except ValueError as exc:
        if "valid range" not in str(exc):
            raise
        pb = "adjusted_fallback"
        o = wfe._run_fold_backtest(
            cache, parquet=dummy_pq, mode="target", context=None,
            raw_market_dir=raw_dir, fee_mode="historical",
            ledger_path=ledger_path, **params,
        )
    r = wfe._record(
        dict(o.account_evaluation), benchmark_declared=b_dec,
        benchmark_actual=b_act, periods=n_days - 1,
        semantics=o.account_semantics, end_state=o.end_state, **params,
    )
    c3_ok = None
    if ledger_path is not None and ledger_path.exists():
        c3 = subprocess.run(
            [sys.executable, "-m", "scripts.research.c3_union_from_ledger", "--ledger", str(ledger_path)],
            capture_output=True, text=True, check=False,
        )
        c3_ok = c3.returncode == 0 and "union > 10 的状态数=0" in c3.stdout
    return {
        "total_return": float(r["total_return"]),
        "annual": float(r["annual"]),
        "bench_cum": float(b_dec["cumulative"]),
        "excess": float(r["excess"]),
        "sharpe": float(r["sharpe"]),
        "mdd": float(r["max_drawdown"]),
        "stale": int(r.get("stale_mark_count", 0)),
        "price_basis": pb,
        "c3_ok": c3_ok,
        "pass": bool(r["total_return"] >= 0 and r["excess"] > 0),
    }


def _build_liq_map(panel_dir: Path, days: np.ndarray, min_amt_pct: float, min_price: float) -> dict[_date, frozenset[str]]:
    meta = json.loads((panel_dir / "meta.json").read_text(encoding="utf-8"))
    dates_all = np.load(panel_dir / "dates.npy", mmap_mode="r")
    codes_all = np.load(panel_dir / "codes.npy", mmap_mode="r")
    x_ext_m = np.load(panel_dir / "X_extra.npy", mmap_mode="r")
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
    return {k: frozenset(v) for k, v in allowed.items()}


def _bt_worker(args: tuple[Any, ...]) -> tuple[str, dict[str, dict[str, Any]]]:
    (fn, out_root_s, panel_dir_s, tier2e_preds_s, raw_dir, status_db, index_dir, dummy_pq, write_ledger) = args
    out_root = Path(out_root_s)
    panel_dir = Path(panel_dir_s)
    fold = _get_fold(fn, "expanding")
    fi = np.load(out_root / "fold_index" / f"{fn}.npz", allow_pickle=True)
    d_te = fi["dates"]
    c_te = fi["codes"]
    y_te = fi["true_ret"]

    def _mk_cache(score: np.ndarray) -> tuple[dict[str, Any], np.ndarray]:
        return slice_window(
            {"exp_ret": score, "true_ret": y_te, "dates": d_te, "codes": c_te},
            fold.test_start, fold.test_end,
        )

    # Build execution context ONCE per fold and reuse across ALL evaluations!
    base_exp = _load_seed_preds(out_root, "exp_es40", fn, SEEDS_10)
    base_hy = _load_seed_preds(out_root, "hy_fix60", fn, SEEDS_10)
    sample_cache, days = _mk_cache(_blend_rank_score(base_exp, base_hy, d_te, 0.50))
    idx_d, idx_c = load_index(index_dir, DEFAULT_BENCHMARK)
    b_dec = wfe.benchmark_window(idx_d, idx_c, fold.test_start, fold.test_end)
    b_act = wfe.benchmark_window(idx_d, idx_c, str(days[0]), str(days[-1]))
    ctx = wfe.build_fold_execution_context(
        sample_cache, fold_name=fn, index_dates=idx_d, raw_market_dir=raw_dir,
        status_db=status_db, st_policy="roster", corporate_actions=True,
        dividend_tax_policy=TAX_POLICY,
    )
    liq_cache: dict[tuple[float, float], dict[_date, frozenset[str]]] = {}

    def _liq_fn(p: float, mp: float) -> Any:
        key = (p, mp)
        if key not in liq_cache:
            liq_cache[key] = _build_liq_map(panel_dir, days, p, mp)
        m = liq_cache[key]
        return lambda day: m.get(day, frozenset())

    liq10 = _liq_fn(0.10, 2.0)
    results: dict[str, dict[str, Any]] = {}

    def _eval(name: str, score: np.ndarray, thr: int = 1000, p: float = 0.10, mp: float = 2.0,
              am: str = "baseline", emap: dict[_date, float] | None = None, ledger: Path | None = None) -> None:
        cache, _ = _mk_cache(score)
        results[name] = _run_one_bt(
            name=name, cache=cache, context=ctx, dummy_pq=dummy_pq, raw_dir=raw_dir,
            b_dec=b_dec, b_act=b_act, n_days=len(days),
            liq_fn=liq10 if (p == 0.10 and mp == 2.0) else _liq_fn(p, mp),
            thr=thr, action_mode=am, exposure_map=emap, ledger_path=ledger,
        )

    # 1) Compare arm pairings (10-seed full ensemble, w_exp=0.50 & 0.40, t1000 & t1200)
    combos = [
        ("r_es_hy_es", "exp_es40", "hy_es40"),
        ("r_es_hy_f60", "exp_es40", "hy_fix60"),
        ("r_es_hy_f100", "exp_es40", "hy_fix100"),
        ("r_f100_hy_es", "exp_fix100", "hy_es40"),
        ("r_f100_hy_f60", "exp_fix100", "hy_fix60"),
        ("r_f100_hy_f100", "exp_fix100", "hy_fix100"),
    ]
    pred_mem: dict[str, np.ndarray] = {}
    for arm in ("exp_es40", "exp_fix100", "hy_es40", "hy_fix60", "hy_fix100"):
        pred_mem[arm] = _load_seed_preds(out_root, arm, fn, SEEDS_10)

    for cname, ea, ha in combos:
        sc50 = _blend_rank_score(pred_mem[ea], pred_mem[ha], d_te, 0.50)
        sc40 = _blend_rank_score(pred_mem[ea], pred_mem[ha], d_te, 0.40)
        _eval(f"{cname}_w50_t1000", sc50, 1000)
        _eval(f"{cname}_w50_t1200", sc50, 1200)
        _eval(f"{cname}_w40_t1000", sc40, 1000)

    # Primary balanced candidate (fixed no-ES-collapse hy_fix60 + exp_es40, w=0.50)
    prim_score = _blend_rank_score(pred_mem["exp_es40"], pred_mem["hy_fix60"], d_te, 0.50)
    fix_score = _blend_rank_score(pred_mem["exp_fix100"], pred_mem["hy_fix60"], d_te, 0.50)

    # 2) Disjoint 3-seed & 5-seed subset spread test (anti-luck proof!)
    subsets = {
        "s3_a": SEEDS_10[0:3],
        "s3_b": SEEDS_10[3:6],
        "s3_c": SEEDS_10[6:9],
        "s5_a": SEEDS_10[0:5],
        "s5_b": SEEDS_10[5:10],
    }
    for sname, sgrp in subsets.items():
        pe = _load_seed_preds(out_root, "exp_es40", fn, sgrp)
        ph = _load_seed_preds(out_root, "hy_fix60", fn, sgrp)
        _eval(f"seed_es_f60_{sname}_t1000", _blend_rank_score(pe, ph, d_te, 0.50), 1000)
        pe2 = _load_seed_preds(out_root, "exp_fix100", fn, sgrp)
        _eval(f"seed_f100_f60_{sname}_t1000", _blend_rank_score(pe2, ph, d_te, 0.50), 1000)

    # 3) Wide exit-threshold plateau (700..1300) + narrow/mid #7/#8/#9 for primary & all-fixed
    for tag, sc in (("es_f60", prim_score), ("f100_f60", fix_score)):
        for thr in WIDE_THRS:
            if thr in (1000, 1200):
                continue
            _eval(f"wthr_{tag}_{thr}", sc, thr)
        for thr in MID_THRS:
            if thr in (1000,):
                continue
            _eval(f"mthr_{tag}_{thr}", sc, thr)
        for thr in NARROW_THRS:
            if thr in (1000,):
                continue
            _eval(f"nthr_{tag}_{thr}", sc, thr)

    # 4) Blend-weight plateau (0.30..0.70) & liquidity 2D plateau on primary
    for w in (0.30, 0.60, 0.70):
        _eval(f"wexp_{int(w*100)}_t1000", _blend_rank_score(pred_mem["exp_es40"], pred_mem["hy_fix60"], d_te, w), 1000)
    for p in (0.06, 0.08, 0.10, 0.12):
        for mp in (1.5, 2.0, 3.0):
            if p == 0.10 and mp == 2.0:
                continue
            _eval(f"liq_p{int(p*100):02d}_pr{int(mp*10)}", prim_score, 1000, p=p, mp=mp)

    # 5) Smooth / soft cash sizing using validated Tier 2E signals (<= val_end quantiles, NO gt58 cliff!)
    t2e_path = Path(tier2e_preds_s)
    for mtag, mkey in (("style", "cash_rank__P_style_idx__xgb5"), ("all5", "cash_rank__P_ALL_5__xgb5")):
        smaps = _build_soft_exposure_maps(t2e_path, mkey, fn)
        for sname, (am, emap) in smaps.items():
            _eval(f"soft_{mtag}_{sname}_t1000", prim_score, 1000, am=am, emap=emap)
            _eval(f"soft_{mtag}_{sname}_t1200", prim_score, 1200, am=am, emap=emap)

    # Optional C3 ledger check on primary balanced candidate
    if write_ledger and fn in FOLD_NAMES_V2:
        ld = out_root / "c3_ledger" / fn
        ld.mkdir(parents=True, exist_ok=True)
        _eval("c3_es_f60_w50_t1000", prim_score, 1000, ledger=ld / "ledger.jsonl")

    return fn, results


def _summarize_arm(by_arm: dict[str, dict[str, Any]]) -> dict[str, Any]:
    rows = [by_arm[f] for f in FOLD_NAMES_V2 if f in by_arm]
    if not rows:
        return {}
    return {
        "pass": int(sum(r["pass"] for r in rows)),
        "pos_exc": int(sum(r["excess"] > 0 for r in rows)),
        "med_ann": float(np.median([r["annual"] for r in rows])),
        "med_exc": float(np.median([r["excess"] for r in rows])),
        "med_mdd": float(np.median([r["mdd"] for r in rows])),
        "med_sharpe": float(np.median([r["sharpe"] for r in rows])),
        "stale": int(sum(r["stale"] for r in rows)),
        "pass_map": "".join("P" if r["pass"] else "." for r in rows),
        "F11": round(by_arm["F11"]["total_return"] * 100, 2) if "F11" in by_arm else None,
        "F12": round(by_arm["F12"]["total_return"] * 100, 2) if "F12" in by_arm else None,
        "F13_POST": round(by_arm["F13_POST"]["total_return"] * 100, 2) if "F13_POST" in by_arm else None,
        "OOD_1M": round(by_arm["OOD_1M"]["total_return"] * 100, 2) if "OOD_1M" in by_arm else None,
    }


def _compute_multiscale_stability(
    by_arm_all: dict[str, dict[str, dict[str, Any]]],
    tag: str,
    base_key: str,
    t1200_key: str,
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for scale, thrs, prefix in (
        ("narrow", NARROW_THRS, f"nthr_{tag}_"),
        ("mid", MID_THRS, f"mthr_{tag}_"),
        ("wide", WIDE_THRS, f"wthr_{tag}_"),
    ):
        mat = []
        for fn in FOLD_NAMES_V2:
            row = []
            for thr in thrs:
                k = base_key if thr == 1000 else (t1200_key if (thr == 1200 and t1200_key in by_arm_all) else f"{prefix}{thr}")
                row.append(float(by_arm_all[k][fn]["excess"]))
            mat.append(row)
        arr = np.asarray(mat, dtype=np.float64)  # (10, 7)
        c_idx = thrs.index(1000)
        # #7 inner 5 points sign match
        same_sign = int(sum(np.all(np.sign(arr[i, 1:6]) == np.sign(arr[i, c_idx])) for i in range(arr.shape[0])))
        # #8 leave-one-out average-rank Spearman
        rhos: list[float] = []
        undef = 0
        for i in range(arr.shape[0]):
            mean_other = np.mean(np.delete(arr, i, axis=0), axis=0)
            rho = _spearman_avg(arr[i], mean_other)
            if rho is None:
                undef += 1
            else:
                rhos.append(rho)
        # #9 max range across inner 5 points
        max_rng = float(np.max(np.ptp(arr[:, 1:6], axis=1)))
        out[scale] = {
            "thrs": list(thrs),
            "c7_same_sign": f"{same_sign}/10",
            "c8_undef_folds": undef,
            "c8_defined_mean_rho": round(float(np.mean(rhos)), 4) if rhos else None,
            "c9_max_inner_range_pp": round(max_rng * 100, 2),
        }
    return out


def run_backtest(args: argparse.Namespace) -> None:
    out_root = Path(args.out_root)
    bt_cache_dir = out_root / "fold_bt_cache"
    bt_cache_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    by_fold: dict[str, dict[str, dict[str, Any]]] = {}
    todo_folds: list[str] = []
    for fn in args.folds:
        cf = bt_cache_dir / f"{fn}.json"
        if cf.exists() and not args.write_ledger:
            by_fold[fn] = json.loads(cf.read_text(encoding="utf-8"))
        else:
            todo_folds.append(fn)
    tasks = [
        (fn, str(out_root), args.panel_dir, args.tier2e_preds,
         args.raw_market_dir, args.status_db, args.index_dir, args.new_parquet, args.write_ledger)
        for fn in todo_folds
    ]
    if tasks:
        with ProcessPoolExecutor(max_workers=min(args.workers, len(tasks))) as pool:
            for fut in as_completed([pool.submit(_bt_worker, t) for t in tasks]):
                fn, res = fut.result()
                by_fold[fn] = res
                (bt_cache_dir / f"{fn}.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
                p = res["r_es_hy_f60_w50_t1000"]
                print(
                    f"[bt] {fn:9s} ({len(res)} evals) | es_f60_w50={p['total_return']*100:+6.2f}% "
                    f"exc={p['excess']*100:+6.1f}pp st={p['stale']} {p['price_basis']} {'P' if p['pass'] else 'F'}",
                    flush=True,
                )
    arm_keys = sorted({k for fn in args.folds for k in by_fold[fn]})
    by_arm = {k: {fn: by_fold[fn][k] for fn in args.folds if k in by_fold[fn]} for k in arm_keys}
    summaries = {k: _summarize_arm(v) for k, v in by_arm.items()}

    # Compute multiscale stability & seed spread stats
    ms = {}
    if all(f in by_fold for f in FOLD_NAMES_V2):
        ms["es_f60"] = _compute_multiscale_stability(by_arm, "es_f60", "r_es_hy_f60_w50_t1000", "r_es_hy_f60_w50_t1200")
        ms["f100_f60"] = _compute_multiscale_stability(by_arm, "f100_f60", "r_f100_hy_f60_w50_t1000", "r_f100_hy_f60_w50_t1200")

    payload = {
        "summaries": summaries,
        "multiscale_stability": ms,
        "by_arm": by_arm,
    }
    out_json = out_root / "robust_summary.json"
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\n[bt] Done in {time.perf_counter()-t0:.1f}s -> {out_json}", flush=True)
    for k in sorted(summaries):
        if k.startswith(("r_", "seed_es_f60_", "soft_style_", "soft_all5_", "wexp_")):
            s = summaries[k]
            print(
                f"  {k:34s} {s['pass']:2d}/10 {s['pass_map']} pe={s['pos_exc']:2d} "
                f"ann={s['med_ann']*100:+5.1f}% exc={s['med_exc']*100:+5.1f}pp mdd={s['med_mdd']*100:4.1f}% "
                f"F11={s['F11']} F12={s['F12']} F13={s['F13_POST']} OOD={s['OOD_1M']}",
                flush=True,
            )


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="B4060_robust anti-luck upgrade pipeline")
    p.add_argument("--stage", choices=("train", "backtest", "all"), default="all")
    p.add_argument("--panel-dir", default=DEFAULT_PANEL_DIR)
    p.add_argument("--tier2e-preds", default=DEFAULT_TIER2E_PREDS)
    p.add_argument("--out-root", default=DEFAULT_OUT_ROOT)
    p.add_argument("--raw-market-dir", default=DEFAULT_RAW_MARKET_DIR)
    p.add_argument("--status-db", default=DEFAULT_STATUS_DB)
    p.add_argument("--index-dir", default=DEFAULT_INDEX_DIR)
    p.add_argument("--new-parquet", default=DEFAULT_NEW_PARQUET)
    p.add_argument("--folds", nargs="+", default=ALL_FOLDS)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--write-ledger", action="store_true")
    args = p.parse_args(argv)

    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    if args.stage in ("train", "all"):
        train_robust(Path(args.panel_dir), out_root, args.folds)
    if args.stage in ("backtest", "all"):
        run_backtest(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
