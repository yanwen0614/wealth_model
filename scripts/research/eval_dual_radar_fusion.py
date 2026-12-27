"""Leak-free dual-radar exposure fusion backtest on B4060_robust (10-seed fixed trees).

Combines three complementary, already-trained timing signals without touching the
10-seed B4060_robust stock picker (``exp_fix100 + hy_fix60``):
  - ``r1_t2e``    : legacy ``P_style_idx__xgb_d2_t2e`` (in-sample baseline anchor)
  - ``r1_def_es`` : ``P_style_idx__xgb_d2_def_es`` (shallow d=2 + ES + purged 5-fold OOF quantiles)
  - ``r1_gru60``  : ``P_style_idx__gru_l60_2l_h64`` (2-layer GRU L=60, purged OOF quantiles)
  - ``r2_c_attn`` : ``C_attn_lam050`` continuous cross-sectional margin
                    ``c_z_top100 = (cash_score - median(top100_stocks)) / std(all_stocks)``

Strict causality (zero lookahead):
  - ``r1_t2e``, ``r1_def_es``, ``r1_gru60`` keep their native ``<= val_end`` quantiles
    when used standalone or in exposure-space fusion (``exp_avg_*``, ``exp_min``).
  - ``C_attn_lam050`` only stores test-fold predictions (no train-OOF history), so for
    every fold ``k``, its mean/std/quantiles are fitted strictly on deduplicated dates
    ``< fold_k.test_start``. On ``F1`` (0 prior dates), ``r2_c_attn`` abstains (1.0) and
    every blend falls back cleanly to ``r1_def_es``.
  - Score-space blends (``score_*``) standardize all participating signals and calibrate
    combined quantiles strictly on the exact same ``date < fold_k.test_start`` window.
  - Because ``F13_POST`` and ``OOD_1M`` overlap, filtering strictly by date ensures
    ``OOD_1M`` (``2026-11-19..2026-12-18``) never sees ``2026-11-19+`` rows.

Results report both ``F1..F10`` (with ``F1`` fallback) and strictly live ``F2..F10``,
plus ``F11``, ``F12``, ``F13_POST``, ``OOD_1M`` across all 4 grids
(``w40/w50 x t1000/t1200``) x 3 smooth ramps (``q20_q90_f50``, ``q20_q90_f00``,
``q60_q90_f00``).
"""
from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import date as _date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from scripts.research import walkforward_eval as wfe
from scripts.research.eval_cash_policy_b4060 import _run_arm_on_fold
from scripts.research.eval_robust_soft_floor import _make_ramp_map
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
    DEFAULT_TIER2E_PREDS,
    SEEDS_10,
    TAX_POLICY,
    _blend_rank_score,
    _build_liq_map,
    _load_seed_preds,
)
from scripts.research.walkforward_folds_v2 import FOLD_NAMES_V2

DEFAULT_DEEP_GPU_PREDS = "logs/research_cache_20261227/cash_deep_gpu/preds.json"
DEFAULT_C_ATTN_DIR = "logs/research_cache_20261227/cash_joint_rank/C_attn_lam050"
DEFAULT_OUT_DIR = "logs/dual_radar_fusion_20261227"

ALL_GRIDS: tuple[tuple[str, float, int], ...] = (
    ("w40_t1000", 0.40, 1000),
    ("w40_t1200", 0.40, 1200),
    ("w50_t1000", 0.50, 1000),
    ("w50_t1200", 0.50, 1200),
)

RAMPS: tuple[tuple[str, str, str, float], ...] = (
    ("q20_q90_f50", "q20", "q90", 0.50),
    ("q20_q90_f00", "q20", "q90", 0.00),
    ("q60_q90_f00", "q60", "q90", 0.00),
)

SIGNAL_NAMES: tuple[str, ...] = (
    "r1_t2e",
    "r1_def_es",
    "r1_gru60",
    "r2_c_attn",
    "exp_avg_50_50",
    "exp_min",
    "exp_tri_equal",
    "score_50_50",
    "score_70_30",
    "score_tri_equal",
)

NON_OVERLAP_FOLDS: tuple[str, ...] = (*FOLD_NAMES_V2, "F11", "F12", "F13_POST")


def _extract_c_attn_margin(
    c_attn_dir: Path,
    robust_root: Path,
    folds: tuple[str, ...] = ALL_FOLDS,
) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    fi_dir = robust_root / "fold_index"
    for fn in folds:
        d = np.load(c_attn_dir / f"{fn}.npz", allow_pickle=True)
        fi = np.load(fi_dir / f"{fn}.npz", allow_pickle=True)
        sp = np.asarray(d["stock_pred"], dtype=np.float64)
        c_dates = [str(x)[:10] for x in d["cash_dates"]]
        c_scores = np.asarray(d["cash_score"], dtype=np.float64)
        d_te = np.array([str(x)[:10] for x in fi["dates"]])
        if len(sp) != len(d_te):
            raise ValueError(f"Length mismatch on {fn}: stock_pred={len(sp)} vs fold_index={len(d_te)}")
        c_map = dict(zip(c_dates, c_scores, strict=True))
        order = np.argsort(d_te, kind="mergesort")
        d_sorted = d_te[order]
        sp_sorted = sp[order]
        uniq, starts = np.unique(d_sorted, return_index=True)
        ends = np.append(starts[1:], len(d_sorted))

        dates_out: list[str] = []
        z_top100_out: list[float] = []
        cash_pct_out: list[float] = []
        cash_score_out: list[float] = []
        for dt, a, b in zip(uniq, starts, ends, strict=True):
            dt_s = str(dt)
            if dt_s not in c_map:
                continue
            sc_d = sp_sorted[a:b]
            cs = float(c_map[dt_s])
            top_k = min(100, len(sc_d))
            top_med = float(np.median(np.partition(sc_d, -top_k)[-top_k:]))
            std_d = float(np.std(sc_d))
            if not np.isfinite(std_d) or std_d < 1e-12:
                raise ValueError(f"Degenerate cross-sectional std on {fn} {dt_s}: {std_d}")
            dates_out.append(dt_s)
            z_top100_out.append(float((cs - top_med) / std_d))
            cash_pct_out.append(float(np.mean(sc_d <= cs)))
            cash_score_out.append(cs)
        out[fn] = {
            "dates": dates_out,
            "c_z_top100": z_top100_out,
            "c_cash_pct": cash_pct_out,
            "c_score": cash_score_out,
        }
    return out


def _native_q(fp: dict[str, Any]) -> dict[str, float]:
    q20 = float(fp["q20"])
    q40 = float(fp["q40"])
    q80 = float(fp["q80"])
    q90 = float(fp["q90"])
    q60 = float(fp["q60"]) if "q60" in fp else 0.5 * (q40 + q80)
    return {"q20": q20, "q60": q60, "q90": q90}


def _dedup_history(
    series_by_fold: dict[str, tuple[list[str], list[float]]],
    cutoff_exclusive: str,
) -> np.ndarray:
    seen: dict[str, float] = {}
    for fn in NON_OVERLAP_FOLDS:
        ds, vs = series_by_fold[fn]
        for dt, v in zip(ds, vs, strict=True):
            if dt < cutoff_exclusive and dt not in seen:
                seen[dt] = float(v)
    if not seen:
        return np.empty(0, dtype=np.float64)
    assert max(seen.keys()) < cutoff_exclusive
    return np.array([seen[k] for k in sorted(seen.keys())], dtype=np.float64)


def _quantiles_from_arr(arr: np.ndarray) -> dict[str, float]:
    return {
        "q20": float(np.quantile(arr, 0.20)),
        "q60": float(np.quantile(arr, 0.60)),
        "q90": float(np.quantile(arr, 0.90)),
    }


def _build_signals(args: argparse.Namespace) -> dict[str, Any]:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    robust_root = Path(args.robust_root)
    t2e_all = json.loads(Path(args.tier2e_preds).read_text(encoding="utf-8"))
    dg_all = json.loads(Path(args.deep_gpu_preds).read_text(encoding="utf-8"))

    t2e_f = t2e_all["cash_rank__P_style_idx__xgb5"]["folds"]
    r1_f = dg_all["P_style_idx__xgb_d2_def_es"]["folds"]
    g60_f = dg_all["P_style_idx__gru_l60_2l_h64"]["folds"]
    c_raw = _extract_c_attn_margin(Path(args.c_attn_dir), robust_root, ALL_FOLDS)

    s_r1 = {fn: (list(r1_f[fn]["dates"]), [float(v) for v in r1_f[fn]["pred"]]) for fn in ALL_FOLDS}
    s_g60 = {fn: (list(g60_f[fn]["dates"]), [float(v) for v in g60_f[fn]["pred"]]) for fn in ALL_FOLDS}
    s_r2 = {fn: (list(c_raw[fn]["dates"]), [float(v) for v in c_raw[fn]["c_z_top100"]]) for fn in ALL_FOLDS}

    # Build aligned daily table for diagnostics + check zero NaN/Inf
    diag_rows: list[dict[str, Any]] = []
    per_fold_exposures: dict[str, dict[str, dict[str, dict[str, float]]]] = {}
    causal_meta: dict[str, Any] = {}

    for fn in ALL_FOLDS:
        fold = _get_fold(fn, "expanding")
        cutoff = fold.test_start
        ds_r1, vs_r1 = s_r1[fn]
        map_t2e = dict(zip(t2e_f[fn]["dates"], [float(v) for v in t2e_f[fn]["pred"]], strict=True))
        map_r1 = dict(zip(ds_r1, vs_r1, strict=True))
        map_g60 = dict(zip(*s_g60[fn], strict=True))
        map_r2 = dict(zip(*s_r2[fn], strict=True))
        common_ds = sorted(set(ds_r1) & set(map_t2e) & set(map_g60) & set(map_r2))
        if len(common_ds) != len(ds_r1):
            raise ValueError(f"Date mismatch on {fn}: common={len(common_ds)} vs r1={len(ds_r1)}")

        arr_t2e = np.array([map_t2e[d] for d in common_ds], dtype=np.float64)
        arr_r1 = np.array([map_r1[d] for d in common_ds], dtype=np.float64)
        arr_g60 = np.array([map_g60[d] for d in common_ds], dtype=np.float64)
        arr_r2 = np.array([map_r2[d] for d in common_ds], dtype=np.float64)
        for name, arr in (("t2e", arr_t2e), ("r1", arr_r1), ("g60", arr_g60), ("r2", arr_r2)):
            if not np.all(np.isfinite(arr)):
                raise ValueError(f"Non-finite values in {name} on {fn}")

        for i, d in enumerate(common_ds):
            diag_rows.append(
                {
                    "fold": fn,
                    "date": d,
                    "r1_t2e": float(arr_t2e[i]),
                    "r1_def_es": float(arr_r1[i]),
                    "r1_gru60": float(arr_g60[i]),
                    "r2_c_z_top100": float(arr_r2[i]),
                }
            )

        hist_r1 = _dedup_history(s_r1, cutoff)
        hist_g60 = _dedup_history(s_g60, cutoff)
        hist_r2 = _dedup_history(s_r2, cutoff)
        assert len(hist_r1) == len(hist_g60) == len(hist_r2)
        n_past = int(len(hist_r1))

        qt_t2e = _native_q(t2e_f[fn])
        qt_r1 = _native_q(r1_f[fn])
        qt_g60 = _native_q(g60_f[fn])

        dates_obj = [_date.fromisoformat(d) for d in common_ds]
        fold_exps: dict[str, dict[str, dict[str, float]]] = {}

        if n_past == 0:
            causal_meta[fn] = {"n_past": 0, "fallback_to_r1_def_es": True}
            for rname, qlo_k, qhi_k, fl in RAMPS:
                e_t2e = _make_ramp_map(dates_obj, arr_t2e, qt_t2e[qlo_k], qt_t2e[qhi_k], fl)
                e_r1 = _make_ramp_map(dates_obj, arr_r1, qt_r1[qlo_k], qt_r1[qhi_k], fl)
                e_g60 = _make_ramp_map(dates_obj, arr_g60, qt_g60[qlo_k], qt_g60[qhi_k], fl)
                e_abstain = dict.fromkeys(dates_obj, 1.0)
                fold_exps[rname] = {
                    "r1_t2e": {str(d): v for d, v in e_t2e.items()},
                    "r1_def_es": {str(d): v for d, v in e_r1.items()},
                    "r1_gru60": {str(d): v for d, v in e_g60.items()},
                    "r2_c_attn": {str(d): v for d, v in e_abstain.items()},
                    "exp_avg_50_50": {str(d): v for d, v in e_r1.items()},
                    "exp_min": {str(d): v for d, v in e_r1.items()},
                    "exp_tri_equal": {
                        str(d): 0.5 * e_r1[d] + 0.5 * e_g60[d] for d in dates_obj
                    },
                    "score_50_50": {str(d): v for d, v in e_r1.items()},
                    "score_70_30": {str(d): v for d, v in e_r1.items()},
                    "score_tri_equal": {str(d): v for d, v in e_r1.items()},
                }
        else:
            qt_r2 = _quantiles_from_arr(hist_r2)
            mu1, sd1 = float(np.mean(hist_r1)), float(np.std(hist_r1)) + 1e-12
            mu2, sd2 = float(np.mean(hist_r2)), float(np.std(hist_r2)) + 1e-12
            mug, sdg = float(np.mean(hist_g60)), float(np.std(hist_g60)) + 1e-12

            hz1 = (hist_r1 - mu1) / sd1
            hz2 = (hist_r2 - mu2) / sd2
            hzg = (hist_g60 - mug) / sdg
            z1 = (arr_r1 - mu1) / sd1
            z2 = (arr_r2 - mu2) / sd2
            zg = (arr_g60 - mug) / sdg

            hz_50 = 0.5 * hz1 + 0.5 * hz2
            hz_70 = 0.7 * hz1 + 0.3 * hz2
            hz_tri = (hz1 + hz2 + hzg) / 3.0
            z_50 = 0.5 * z1 + 0.5 * z2
            z_70 = 0.7 * z1 + 0.3 * z2
            z_tri = (z1 + z2 + zg) / 3.0

            q_z50 = _quantiles_from_arr(hz_50)
            q_z70 = _quantiles_from_arr(hz_70)
            q_ztri = _quantiles_from_arr(hz_tri)

            causal_meta[fn] = {
                "n_past": n_past,
                "cutoff_exclusive": cutoff,
                "r2_q": qt_r2,
                "r1_mu_sd": [round(mu1, 5), round(sd1, 5)],
                "r2_mu_sd": [round(mu2, 5), round(sd2, 5)],
                "g60_mu_sd": [round(mug, 5), round(sdg, 5)],
            }
            for rname, qlo_k, qhi_k, fl in RAMPS:
                e_t2e = _make_ramp_map(dates_obj, arr_t2e, qt_t2e[qlo_k], qt_t2e[qhi_k], fl)
                e_r1 = _make_ramp_map(dates_obj, arr_r1, qt_r1[qlo_k], qt_r1[qhi_k], fl)
                e_g60 = _make_ramp_map(dates_obj, arr_g60, qt_g60[qlo_k], qt_g60[qhi_k], fl)
                e_r2 = _make_ramp_map(dates_obj, arr_r2, qt_r2[qlo_k], qt_r2[qhi_k], fl)
                e_z50 = _make_ramp_map(dates_obj, z_50, q_z50[qlo_k], q_z50[qhi_k], fl)
                e_z70 = _make_ramp_map(dates_obj, z_70, q_z70[qlo_k], q_z70[qhi_k], fl)
                e_ztri = _make_ramp_map(dates_obj, z_tri, q_ztri[qlo_k], q_ztri[qhi_k], fl)
                fold_exps[rname] = {
                    "r1_t2e": {str(d): v for d, v in e_t2e.items()},
                    "r1_def_es": {str(d): v for d, v in e_r1.items()},
                    "r1_gru60": {str(d): v for d, v in e_g60.items()},
                    "r2_c_attn": {str(d): v for d, v in e_r2.items()},
                    "exp_avg_50_50": {
                        str(d): 0.5 * e_r1[d] + 0.5 * e_r2[d] for d in dates_obj
                    },
                    "exp_min": {
                        str(d): min(e_r1[d], e_r2[d]) for d in dates_obj
                    },
                    "exp_tri_equal": {
                        str(d): (e_r1[d] + e_r2[d] + e_g60[d]) / 3.0 for d in dates_obj
                    },
                    "score_50_50": {str(d): v for d, v in e_z50.items()},
                    "score_70_30": {str(d): v for d, v in e_z70.items()},
                    "score_tri_equal": {str(d): v for d, v in e_ztri.items()},
                }
        per_fold_exposures[fn] = fold_exps

    df = pd.DataFrame(diag_rows)
    corr = df[["r1_t2e", "r1_def_es", "r1_gru60", "r2_c_z_top100"]].corr(method="spearman")
    print(f"[build] Aligned {len(df)} rows across {df['fold'].nunique()} folds.")
    print("[build] Spearman correlation across all 14 folds:")
    print(corr.round(4).to_string())
    print("\n[build] Per-fold causal past-day counts (strict date < test_start):")
    for fn in ALL_FOLDS:
        m = causal_meta[fn]
        print(f"  {fn:8s}: n_past={m['n_past']:4d}" + (f" r2_q={m['r2_q']}" if m["n_past"] else " (fallback->r1_def_es)"))

    payload = {
        "causal_meta": causal_meta,
        "spearman_corr": corr.round(4).to_dict(),
        "exposures": per_fold_exposures,
    }
    out_path = out_dir / "dual_radar_signals.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[build] Saved {out_path}")
    return payload


def _fold_worker(args: tuple[Any, ...]) -> tuple[str, dict[str, dict[str, Any]]]:
    fn, out_dir_s, robust_root_s, panel_dir_s, raw_dir, status_db, index_dir, dummy_pq = args
    out_dir = Path(out_dir_s)
    ckpt_dir = out_dir / "folds"
    ckpt_path = ckpt_dir / f"{fn}.json"
    if ckpt_path.exists():
        return fn, json.loads(ckpt_path.read_text(encoding="utf-8"))

    t0 = time.perf_counter()
    sig_all = json.loads((out_dir / "dual_radar_signals.json").read_text(encoding="utf-8"))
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

    results: dict[str, dict[str, Any]] = {}

    def _eval(key: str, cache: dict[str, Any], thr: int, am: str, emap: dict[_date, float] | None) -> None:
        spec: dict[str, Any] = {"name": key, "threshold": thr, "action_mode": am}
        if emap is not None:
            spec["exposure_lookup"] = emap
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
        }

    for gtag, wexp, thr in ALL_GRIDS:
        cache = caches["w40" if wexp == 0.40 else "w50"]
        _eval(f"base__{gtag}", cache, thr, "baseline", None)
        for rname, _, _, _ in RAMPS:
            for sname in SIGNAL_NAMES:
                raw_m = fold_exps[rname][sname]
                emap = {_date.fromisoformat(d): float(v) for d, v in raw_m.items()}
                _eval(f"{sname}__{rname}__{gtag}", cache, thr, "max_exposure", emap)

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    tmp_p = ckpt_path.with_suffix(".tmp")
    tmp_p.write_text(json.dumps(results), encoding="utf-8")
    tmp_p.replace(ckpt_path)
    print(f"[bt] {fn:8s} done ({len(results)} evals, {time.perf_counter()-t0:.1f}s)", flush=True)
    return fn, results


def _summarize_folds(arm_rows: dict[str, dict[str, Any]], folds_eval: tuple[str, ...]) -> dict[str, Any]:
    rows = [arm_rows[f] for f in folds_eval]
    turns = [r["turnover"] for r in rows if np.isfinite(r["turnover"])]
    return {
        "pass": int(sum(r["pass"] for r in rows)),
        "pe": int(sum(r["excess"] > 0 for r in rows)),
        "ann": float(np.median([r["annual"] for r in rows])),
        "exc": float(np.median([r["excess"] for r in rows])),
        "mdd": float(np.median([r["mdd"] for r in rows])),
        "sharpe": float(np.median([r["sharpe"] for r in rows])),
        "exp": float(np.mean([r["avg_exposure"] for r in rows])),
        "turn": float(np.mean(turns)) if turns else float("nan"),
        "stale": int(sum(r["stale"] for r in rows)),
        "F7": float(arm_rows["F7"]["total_return"]),
        "F11": float(arm_rows["F11"]["total_return"]),
        "F12": float(arm_rows["F12"]["total_return"]),
        "F13_POST": float(arm_rows["F13_POST"]["total_return"]),
        "OOD_1M": float(arm_rows["OOD_1M"]["total_return"]),
    }


def _avg_summaries(items: list[dict[str, Any]]) -> dict[str, float]:
    keys = ("pass", "pe", "ann", "exc", "mdd", "sharpe", "exp", "turn", "F7", "F11", "F12", "F13_POST", "OOD_1M")
    out = {k: float(np.mean([it[k] for it in items])) for k in keys}
    out["stale"] = int(sum(it["stale"] for it in items))
    return out


def _run_backtest(args: argparse.Namespace) -> None:
    t0 = time.perf_counter()
    out_dir = Path(args.out_dir)
    if not (out_dir / "dual_radar_signals.json").exists():
        _build_signals(args)

    tasks = [
        (
            fn,
            str(out_dir),
            args.robust_root,
            args.panel_dir,
            args.raw_market_dir,
            args.status_db,
            args.index_dir,
            args.new_parquet,
        )
        for fn in ALL_FOLDS
    ]
    by_fold: dict[str, dict[str, dict[str, Any]]] = {}
    if args.workers <= 1:
        for t in tasks:
            fn, res = _fold_worker(t)
            by_fold[fn] = res
    else:
        with ProcessPoolExecutor(max_workers=min(args.workers, len(tasks))) as pool:
            futs = [pool.submit(_fold_worker, t) for t in tasks]
            for fut in as_completed(futs):
                fn, res = fut.result()
                by_fold[fn] = res

    f2_10 = tuple(f for f in FOLD_NAMES_V2 if f != "F1")
    grid_f1_10: dict[str, dict[str, Any]] = {}
    grid_f2_10: dict[str, dict[str, Any]] = {}
    for gtag, _, _ in ALL_GRIDS:
        grid_f1_10[f"base__{gtag}"] = _summarize_folds({fn: by_fold[fn][f"base__{gtag}"] for fn in ALL_FOLDS}, FOLD_NAMES_V2)
        grid_f2_10[f"base__{gtag}"] = _summarize_folds({fn: by_fold[fn][f"base__{gtag}"] for fn in ALL_FOLDS}, f2_10)
        for rname, _, _, _ in RAMPS:
            for sname in SIGNAL_NAMES:
                k = f"{sname}__{rname}__{gtag}"
                grid_f1_10[k] = _summarize_folds({fn: by_fold[fn][k] for fn in ALL_FOLDS}, FOLD_NAMES_V2)
                grid_f2_10[k] = _summarize_folds({fn: by_fold[fn][k] for fn in ALL_FOLDS}, f2_10)

    # 12-grid mean (4 grids x 3 ramps) per signal
    mean12_f1_10: dict[str, dict[str, float]] = {}
    mean12_f2_10: dict[str, dict[str, float]] = {}
    mean12_f1_10["base"] = _avg_summaries([grid_f1_10[f"base__{g}"] for g, _, _ in ALL_GRIDS])
    mean12_f2_10["base"] = _avg_summaries([grid_f2_10[f"base__{g}"] for g, _, _ in ALL_GRIDS])
    by_ramp_f1_10: dict[str, dict[str, dict[str, float]]] = {}
    for rname, _, _, _ in RAMPS:
        by_ramp_f1_10[rname] = {"base": mean12_f1_10["base"]}
        for sname in SIGNAL_NAMES:
            by_ramp_f1_10[rname][sname] = _avg_summaries(
                [grid_f1_10[f"{sname}__{rname}__{g}"] for g, _, _ in ALL_GRIDS]
            )
    for sname in SIGNAL_NAMES:
        mean12_f1_10[sname] = _avg_summaries(
            [grid_f1_10[f"{sname}__{r}__{g}"] for r, _, _, _ in RAMPS for g, _, _ in ALL_GRIDS]
        )
        mean12_f2_10[sname] = _avg_summaries(
            [grid_f2_10[f"{sname}__{r}__{g}"] for r, _, _, _ in RAMPS for g, _, _ in ALL_GRIDS]
        )

    # Parity check against soft_floor_ladder.json
    parity_diff = None
    sfl_path = Path(args.robust_root) / "soft_floor_ladder.json"
    if sfl_path.exists():
        sfl = json.loads(sfl_path.read_text(encoding="utf-8"))
        diffs: list[float] = []
        for gtag, _, _ in ALL_GRIDS:
            for fn in ALL_FOLDS:
                if f"base_{gtag}" in sfl.get("by_fold", {}).get(fn, {}):
                    diffs.append(
                        abs(by_fold[fn][f"base__{gtag}"]["total_return"] - sfl["by_fold"][fn][f"base_{gtag}"]["total_return"])
                    )
                k_old = f"style_q60_q90_f00_{gtag}"
                if k_old in sfl.get("by_fold", {}).get(fn, {}):
                    diffs.append(
                        abs(
                            by_fold[fn][f"r1_t2e__q60_q90_f00__{gtag}"]["total_return"]
                            - sfl["by_fold"][fn][k_old]["total_return"]
                        )
                    )
        if diffs:
            parity_diff = float(max(diffs))

    summary = {
        "status_db": args.status_db,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "parity_max_diff_vs_soft_floor_ladder": parity_diff,
        "mean12_f1_10": mean12_f1_10,
        "mean12_f2_10": mean12_f2_10,
        "by_ramp_f1_10": by_ramp_f1_10,
        "grid_f1_10": grid_f1_10,
        "grid_f2_10": grid_f2_10,
    }
    sum_path = out_dir / "summary.json"
    sum_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"\n[bt] DONE in {summary['elapsed_sec']:.1f}s | parity_max_diff={parity_diff}")
    print("\n=== 12-GRID MEAN (F1..F10, F1 fallback to r1_def_es) ===")
    hdr = f"{'signal':18s} {'pass':>5s} {'pe':>4s} {'ann':>7s} {'exc':>7s} {'mdd':>6s} {'sh':>6s} {'exp':>6s} {'turn':>5s} {'F7':>6s} {'F11':>6s} {'F12':>6s} {'F13':>6s} {'OOD':>6s} {'st':>3s}"
    print(hdr)
    for k in ("base", *SIGNAL_NAMES):
        s = mean12_f1_10[k]
        print(
            f"{k:18s} {s['pass']:5.2f} {s['pe']:4.2f} {s['ann']*100:+6.1f}% {s['exc']*100:+6.1f}p "
            f"{s['mdd']*100:5.1f}% {s['sharpe']:+5.2f} {s['exp']*100:5.1f}% {s['turn']:5.2f} "
            f"{s['F7']*100:+5.1f}% {s['F11']*100:+5.1f}% {s['F12']*100:+5.1f}% {s['F13_POST']*100:+5.1f}% {s['OOD_1M']*100:+5.1f}% {int(s['stale']):3d}"
        )


def main() -> int:
    p = argparse.ArgumentParser(description="Leak-free dual-radar exposure fusion backtest on B4060_robust")
    p.add_argument("--stage", choices=("build", "backtest", "all"), default="all")
    p.add_argument("--robust-root", default=DEFAULT_OUT_ROOT)
    p.add_argument("--panel-dir", default=DEFAULT_PANEL_DIR)
    p.add_argument("--tier2e-preds", default=DEFAULT_TIER2E_PREDS)
    p.add_argument("--deep-gpu-preds", default=DEFAULT_DEEP_GPU_PREDS)
    p.add_argument("--c-attn-dir", default=DEFAULT_C_ATTN_DIR)
    p.add_argument("--raw-market-dir", default=DEFAULT_RAW_MARKET_DIR)
    p.add_argument("--status-db", default=DEFAULT_STATUS_DB)
    p.add_argument("--index-dir", default=DEFAULT_INDEX_DIR)
    p.add_argument("--new-parquet", default=DEFAULT_NEW_PARQUET)
    p.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    p.add_argument("--workers", type=int, default=3)
    args = p.parse_args()

    if args.stage in ("build", "all"):
        _build_signals(args)
    if args.stage in ("backtest", "all"):
        _run_backtest(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
