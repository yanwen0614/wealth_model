"""Dual-radar exposure fusion backtest with train-period OOF calibration for radar 2.

Same leak-free backtest grid as ``eval_dual_radar_fusion.py`` (14 folds
``F1..OOD_1M`` x 4 grids ``w40/w50 x t1000/t1200`` x 3 ramps
``q20_q90_f50 / q20_q90_f00 / q60_q90_f00``), but radar 2 (``C_attn_lam050``)
exposure thresholds are calibrated strictly from the train-period expanding-window
OOF series produced by ``train_radar2_oof.py``:

  - For fold ``k``, history is restricted to OOF dates before the guarded end of
    ``fold.val_end`` (``guard=11``). No test-fold prediction distribution is used
    to calibrate any threshold or score normalization.
  - Radar 1 (``r1_t2e``, ``r1_def_es``, ``r1_gru60``) and baseline arms are
    calibration-independent. Their exposure maps are asserted identical to the
    published dual-radar signals; their cached fold results are reused for speed.
    All radar-2-dependent signals across every fold/grid/ramp are recomputed with
    real ``backtest-core`` runs.
  - Optional ``--verify-fold`` recomputes all arms of one fold from scratch and
    checks unchanged-arm parity against the cached baseline fold record.
"""
from __future__ import annotations

import argparse
import json
import shutil
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import date as _date
from pathlib import Path
from typing import Any

import numpy as np

from scripts.research import walkforward_eval as wfe
from scripts.research.eval_cash_policy_b4060 import _run_arm_on_fold
from scripts.research.eval_dual_radar_fusion import (
    ALL_FOLDS,
    ALL_GRIDS,
    NON_OVERLAP_FOLDS,
    RAMPS,
    SIGNAL_NAMES,
    _avg_summaries,
    _extract_c_attn_margin,
    _native_q,
    _quantiles_from_arr,
    _summarize_folds,
)
from scripts.research.eval_robust_soft_floor import _make_ramp_map
from scripts.research.neighborhood_validation import DEFAULT_BENCHMARK, load_index, slice_window
from scripts.research.walkforward_b4060_pit import (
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

DEFAULT_OOF_ROOT = "logs/p0_radar2_oof_20261227"
DEFAULT_BASE_DUAL_DIR = "logs/dual_radar_fusion_20261227"
DEFAULT_DEEP_GPU_PREDS = "logs/research_cache_20261227/cash_deep_gpu/preds.json"
DEFAULT_C_ATTN_DIR = "logs/research_cache_20261227/cash_joint_rank/C_attn_lam050"
DEFAULT_OUT_DIR = "logs/p0_radar2_oof_20261227"

UNCHANGED_SIGNALS: tuple[str, ...] = ("r1_t2e", "r1_def_es", "r1_gru60")
CHANGED_SIGNALS: tuple[str, ...] = tuple(s for s in SIGNAL_NAMES if s not in UNCHANGED_SIGNALS)


def _dedup_hist_map(
    series_by_fold: dict[str, tuple[list[str], list[float]]],
    cutoff_exclusive: str,
) -> dict[str, float]:
    seen: dict[str, float] = {}
    for fn in NON_OVERLAP_FOLDS:
        ds, vs = series_by_fold[fn]
        for dt, v in zip(ds, vs, strict=True):
            if dt < cutoff_exclusive and dt not in seen:
                seen[dt] = float(v)
    return seen


def _hist_r2_from_calibration(cal: dict[str, Any], fn: str) -> tuple[np.ndarray, np.ndarray]:
    fm = cal["fold_calibration"][fn]
    cut_ex = str(fm["history_cut_exclusive"])
    dates = np.asarray(cal["oof_series_dates"], dtype="U10")
    vals = np.asarray(cal["oof_series_values"], dtype=np.float64)
    mask = dates < cut_ex
    hd, hv = dates[mask], vals[mask]
    if len(hv) != int(fm["n_history_days"]):
        raise ValueError(f"{fn}: calibration history count mismatch {len(hv)} vs {fm['n_history_days']}")
    if len(hv) == 0 or str(hd[-1]) >= cut_ex:
        raise ValueError(f"{fn}: invalid OOF history window")
    if str(hd[-1]) > str(fm["val_end"]):
        raise ValueError(f"{fn}: OOF history date exceeds fold val_end")
    return hd, hv


def _build_signals(args: argparse.Namespace) -> dict[str, Any]:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    robust_root = Path(args.robust_root)
    t2e_all = json.loads(Path(args.tier2e_preds).read_text(encoding="utf-8"))
    dg_all = json.loads(Path(args.deep_gpu_preds).read_text(encoding="utf-8"))
    cal = json.loads((Path(args.oof_root) / "calibration.json").read_text(encoding="utf-8"))

    t2e_f = t2e_all["cash_rank__P_style_idx__xgb5"]["folds"]
    r1_f = dg_all["P_style_idx__xgb_d2_def_es"]["folds"]
    g60_f = dg_all["P_style_idx__gru_l60_2l_h64"]["folds"]
    c_raw = _extract_c_attn_margin(Path(args.c_attn_dir), robust_root, ALL_FOLDS)

    s_r1 = {fn: (list(r1_f[fn]["dates"]), [float(v) for v in r1_f[fn]["pred"]]) for fn in ALL_FOLDS}
    s_g60 = {fn: (list(g60_f[fn]["dates"]), [float(v) for v in g60_f[fn]["pred"]]) for fn in ALL_FOLDS}
    s_r2 = {fn: (list(c_raw[fn]["dates"]), [float(v) for v in c_raw[fn]["c_z_top100"]]) for fn in ALL_FOLDS}

    per_fold_exposures: dict[str, dict[str, dict[str, dict[str, float]]]] = {}
    causal_meta: dict[str, Any] = {}
    diag_rows: list[dict[str, Any]] = []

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

        map_hist_r1 = _dedup_hist_map(s_r1, cutoff)
        map_hist_g60 = _dedup_hist_map(s_g60, cutoff)
        hist_dates_r2, hist_r2 = _hist_r2_from_calibration(cal, fn)
        map_hist_r2 = {
            str(dt): float(v) for dt, v in zip(hist_dates_r2, hist_r2, strict=True)
        }
        common_hist_ds = sorted(set(map_hist_r1) & set(map_hist_g60) & set(map_hist_r2))
        fm = cal["fold_calibration"][fn]
        if str(fm["history_end"]) > str(fold.val_end):
            raise ValueError(f"{fn}: OOF history end {fm['history_end']} > val_end {fold.val_end}")
        if int(fm["min_pred_gap_trading_days"]) < 11:
            raise ValueError(f"{fn}: OOF model prediction gap below guard")

        qt_t2e = _native_q(t2e_f[fn])
        qt_r1 = _native_q(r1_f[fn])
        qt_g60 = _native_q(g60_f[fn])
        qt_r2 = _quantiles_from_arr(hist_r2)
        for k in ("q20", "q60", "q90"):
            if abs(float(qt_r2[k]) - float(fm["quantiles"][k[1:]])) > 1e-9:
                raise ValueError(f"{fn}: quantile mismatch {k}")

        dates_obj = [_date.fromisoformat(d) for d in common_ds]
        fold_exps: dict[str, dict[str, dict[str, float]]] = {}
        score_mode = "hist_available" if len(common_hist_ds) >= 20 else "fallback_to_r1"

        if score_mode == "hist_available":
            hist_r1_al = np.array([map_hist_r1[d] for d in common_hist_ds], dtype=np.float64)
            hist_g60_al = np.array([map_hist_g60[d] for d in common_hist_ds], dtype=np.float64)
            hist_r2_al = np.array([map_hist_r2[d] for d in common_hist_ds], dtype=np.float64)
            mu1, sd1 = float(np.mean(hist_r1_al)), float(np.std(hist_r1_al)) + 1e-12
            mu2, sd2 = float(np.mean(hist_r2_al)), float(np.std(hist_r2_al)) + 1e-12
            mug, sdg = float(np.mean(hist_g60_al)), float(np.std(hist_g60_al)) + 1e-12
            hz1 = (hist_r1_al - mu1) / sd1
            hz2 = (hist_r2_al - mu2) / sd2
            hzg = (hist_g60_al - mug) / sdg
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
                "n_past_r1": int(len(map_hist_r1)),
                "n_past_g60": int(len(map_hist_g60)),
                "n_past_r2_oof": int(len(hist_r2)),
                "n_score_history_common": int(len(common_hist_ds)),
                "cutoff_exclusive": cutoff,
                "oof_history_cut_exclusive": str(fm["history_cut_exclusive"]),
                "oof_history_range": [str(fm["history_start"]), str(fm["history_end"])],
                "oof_blocks_used": fm["blocks_used"],
                "oof_min_pred_gap_trading_days": int(fm["min_pred_gap_trading_days"]),
                "oof_max_model_info_cutoff": str(fm["max_model_info_cutoff"]),
                "r2_q": qt_r2,
                "r1_mu_sd": [round(mu1, 5), round(sd1, 5)],
                "r2_mu_sd": [round(mu2, 5), round(sd2, 5)],
                "g60_mu_sd": [round(mug, 5), round(sdg, 5)],
                "score_mode": score_mode,
            }
        else:
            causal_meta[fn] = {
                "n_past_r1": int(len(map_hist_r1)),
                "n_past_g60": int(len(map_hist_g60)),
                "n_past_r2_oof": int(len(hist_r2)),
                "n_score_history_common": int(len(common_hist_ds)),
                "cutoff_exclusive": cutoff,
                "oof_history_cut_exclusive": str(fm["history_cut_exclusive"]),
                "oof_history_range": [str(fm["history_start"]), str(fm["history_end"])],
                "oof_blocks_used": fm["blocks_used"],
                "oof_min_pred_gap_trading_days": int(fm["min_pred_gap_trading_days"]),
                "oof_max_model_info_cutoff": str(fm["max_model_info_cutoff"]),
                "r2_q": qt_r2,
                "score_mode": score_mode,
            }

        for rname, qlo_k, qhi_k, fl in RAMPS:
            e_t2e = _make_ramp_map(dates_obj, arr_t2e, qt_t2e[qlo_k], qt_t2e[qhi_k], fl)
            e_r1 = _make_ramp_map(dates_obj, arr_r1, qt_r1[qlo_k], qt_r1[qhi_k], fl)
            e_g60 = _make_ramp_map(dates_obj, arr_g60, qt_g60[qlo_k], qt_g60[qhi_k], fl)
            e_r2 = _make_ramp_map(dates_obj, arr_r2, qt_r2[qlo_k], qt_r2[qhi_k], fl)
            exps: dict[str, dict[str, float]] = {
                "r1_t2e": {str(d): v for d, v in e_t2e.items()},
                "r1_def_es": {str(d): v for d, v in e_r1.items()},
                "r1_gru60": {str(d): v for d, v in e_g60.items()},
                "r2_c_attn": {str(d): v for d, v in e_r2.items()},
                "exp_avg_50_50": {str(d): 0.5 * e_r1[d] + 0.5 * e_r2[d] for d in dates_obj},
                "exp_min": {str(d): min(e_r1[d], e_r2[d]) for d in dates_obj},
                "exp_tri_equal": {str(d): (e_r1[d] + e_r2[d] + e_g60[d]) / 3.0 for d in dates_obj},
            }
            if score_mode == "hist_available":
                e_z50 = _make_ramp_map(dates_obj, z_50, q_z50[qlo_k], q_z50[qhi_k], fl)
                e_z70 = _make_ramp_map(dates_obj, z_70, q_z70[qlo_k], q_z70[qhi_k], fl)
                e_ztri = _make_ramp_map(dates_obj, z_tri, q_ztri[qlo_k], q_ztri[qhi_k], fl)
                exps["score_50_50"] = {str(d): v for d, v in e_z50.items()}
                exps["score_70_30"] = {str(d): v for d, v in e_z70.items()}
                exps["score_tri_equal"] = {str(d): v for d, v in e_ztri.items()}
            else:
                exps["score_50_50"] = dict(exps["r1_def_es"])
                exps["score_70_30"] = dict(exps["r1_def_es"])
                exps["score_tri_equal"] = dict(exps["r1_def_es"])
            fold_exps[rname] = exps
        per_fold_exposures[fn] = fold_exps

    # Prove unchanged exposure maps are byte-for-byte equal to the published signals.
    old_sig_path = Path(args.base_dual_dir) / "dual_radar_signals.json"
    unchanged_max_diff = 0.0
    if old_sig_path.exists():
        old_sig = json.loads(old_sig_path.read_text(encoding="utf-8"))
        for fn in ALL_FOLDS:
            for rname, _, _, _ in RAMPS:
                for sname in UNCHANGED_SIGNALS:
                    old_m = old_sig["exposures"][fn][rname][sname]
                    new_m = per_fold_exposures[fn][rname][sname]
                    if set(old_m) != set(new_m):
                        raise ValueError(f"Exposure key mismatch {fn}/{rname}/{sname}")
                    for d, ov in old_m.items():
                        unchanged_max_diff = max(unchanged_max_diff, abs(float(ov) - float(new_m[d])))
        if unchanged_max_diff != 0.0:
            raise ValueError(f"Unchanged exposure maps drifted: max_diff={unchanged_max_diff}")

    payload = {
        "causal_meta": causal_meta,
        "unchanged_exposure_max_diff_vs_baseline": float(unchanged_max_diff),
        "exposures": per_fold_exposures,
    }
    out_path = out_dir / "dual_radar_signals.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[oof-build] saved {out_path}; unchanged_exposure_max_diff={unchanged_max_diff}")
    for fn in ALL_FOLDS:
        m = causal_meta[fn]
        print(
            f"  {fn:9s} r2_oof={m['n_past_r2_oof']:4d} ({m['oof_history_range'][0]}..{m['oof_history_range'][1]}) "
            f"q20={m['r2_q']['q20']:+.3f} q60={m['r2_q']['q60']:+.3f} q90={m['r2_q']['q90']:+.3f} "
            f"mode={m['score_mode']}"
        )
    return payload


def _fold_worker(args: tuple[Any, ...]) -> tuple[str, dict[str, dict[str, Any]]]:
    (
        fn,
        out_dir_s,
        robust_root_s,
        panel_dir_s,
        raw_dir,
        status_db,
        index_dir,
        dummy_pq,
        baseline_folds_dir_s,
        compute_all,
    ) = args
    out_dir = Path(out_dir_s)
    ckpt_dir = out_dir / "folds"
    ckpt_path = ckpt_dir / f"{fn}.json"
    results: dict[str, dict[str, Any]] = {}
    if ckpt_path.exists() and not compute_all:
        results = json.loads(ckpt_path.read_text(encoding="utf-8"))

    sig_all = json.loads((out_dir / "dual_radar_signals.json").read_text(encoding="utf-8"))
    fold_exps = sig_all["exposures"][fn]

    needed: list[str] = []
    base_cache: dict[str, Any] = {}
    if not compute_all:
        old_fn = Path(baseline_folds_dir_s) / f"{fn}.json"
        if old_fn.exists():
            base_cache = json.loads(old_fn.read_text(encoding="utf-8"))
        for gtag, _, _ in ALL_GRIDS:
            k_base = f"base__{gtag}"
            if k_base in base_cache and k_base not in results:
                results[k_base] = base_cache[k_base]
            elif k_base not in results:
                needed.append(k_base)
            for rname, _, _, _ in RAMPS:
                for sname in UNCHANGED_SIGNALS:
                    k = f"{sname}__{rname}__{gtag}"
                    if k in base_cache and k not in results:
                        results[k] = base_cache[k]
                    elif k not in results:
                        needed.append(k)
                for sname in CHANGED_SIGNALS:
                    k = f"{sname}__{rname}__{gtag}"
                    if k not in results:
                        needed.append(k)
    else:
        for gtag, _, _ in ALL_GRIDS:
            needed.append(f"base__{gtag}")
            for rname, _, _, _ in RAMPS:
                for sname in SIGNAL_NAMES:
                    needed.append(f"{sname}__{rname}__{gtag}")

    if not needed:
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        if not ckpt_path.exists():
            ckpt_path.write_text(json.dumps(results), encoding="utf-8")
        return fn, results

    t0 = time.perf_counter()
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

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    done_new = 0

    def _save() -> None:
        tmp_p = ckpt_path.with_suffix(".tmp")
        tmp_p.write_text(json.dumps(results), encoding="utf-8")
        tmp_p.replace(ckpt_path)

    needed_set = set(needed)
    for gtag, wexp, thr in ALL_GRIDS:
        cache = caches["w40" if wexp == 0.40 else "w50"]
        k_base = f"base__{gtag}"
        if k_base in needed_set:
            _eval(k_base, cache, thr, "baseline", None)
            done_new += 1
            if done_new % 8 == 0:
                _save()
        for rname, _, _, _ in RAMPS:
            for sname in SIGNAL_NAMES:
                k = f"{sname}__{rname}__{gtag}"
                if k not in needed_set:
                    continue
                raw_m = fold_exps[rname][sname]
                emap = {_date.fromisoformat(d): float(v) for d, v in raw_m.items()}
                _eval(k, cache, thr, "max_exposure", emap)
                done_new += 1
                if done_new % 8 == 0:
                    _save()
        _save()

    _save()
    print(f"[oof-bt] {fn:8s} done ({done_new} new evals, {len(results)} total, {time.perf_counter()-t0:.1f}s)", flush=True)
    return fn, results


def _run_backtest(args: argparse.Namespace) -> None:
    t0 = time.perf_counter()
    out_dir = Path(args.out_dir)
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
            str(Path(args.base_dual_dir) / "folds"),
            False,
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
        grid_f1_10[f"base__{gtag}"] = _summarize_folds(
            {fn: by_fold[fn][f"base__{gtag}"] for fn in ALL_FOLDS}, FOLD_NAMES_V2
        )
        grid_f2_10[f"base__{gtag}"] = _summarize_folds(
            {fn: by_fold[fn][f"base__{gtag}"] for fn in ALL_FOLDS}, f2_10
        )
        for rname, _, _, _ in RAMPS:
            for sname in SIGNAL_NAMES:
                k = f"{sname}__{rname}__{gtag}"
                grid_f1_10[k] = _summarize_folds({fn: by_fold[fn][k] for fn in ALL_FOLDS}, FOLD_NAMES_V2)
                grid_f2_10[k] = _summarize_folds({fn: by_fold[fn][k] for fn in ALL_FOLDS}, f2_10)

    mean12_f1_10: dict[str, dict[str, float]] = {
        "base": _avg_summaries([grid_f1_10[f"base__{g}"] for g, _, _ in ALL_GRIDS])
    }
    mean12_f2_10: dict[str, dict[str, float]] = {
        "base": _avg_summaries([grid_f2_10[f"base__{g}"] for g, _, _ in ALL_GRIDS])
    }
    by_ramp_f1_10: dict[str, dict[str, dict[str, float]]] = {}
    by_ramp_f2_10: dict[str, dict[str, dict[str, float]]] = {}
    for rname, _, _, _ in RAMPS:
        by_ramp_f1_10[rname] = {"base": mean12_f1_10["base"]}
        by_ramp_f2_10[rname] = {"base": mean12_f2_10["base"]}
        for sname in SIGNAL_NAMES:
            by_ramp_f1_10[rname][sname] = _avg_summaries(
                [grid_f1_10[f"{sname}__{rname}__{g}"] for g, _, _ in ALL_GRIDS]
            )
            by_ramp_f2_10[rname][sname] = _avg_summaries(
                [grid_f2_10[f"{sname}__{rname}__{g}"] for g, _, _ in ALL_GRIDS]
            )
    for sname in SIGNAL_NAMES:
        mean12_f1_10[sname] = _avg_summaries(
            [grid_f1_10[f"{sname}__{r}__{g}"] for r, _, _, _ in RAMPS for g, _, _ in ALL_GRIDS]
        )
        mean12_f2_10[sname] = _avg_summaries(
            [grid_f2_10[f"{sname}__{r}__{g}"] for r, _, _, _ in RAMPS for g, _, _ in ALL_GRIDS]
        )

    old_sum_path = Path(args.base_dual_dir) / "summary.json"
    delta_mean12: dict[str, Any] = {}
    if old_sum_path.exists():
        old_sum = json.loads(old_sum_path.read_text(encoding="utf-8"))
        for sname in ("base", *SIGNAL_NAMES):
            om = old_sum["mean12_f1_10"][sname]
            nm = mean12_f1_10[sname]
            delta_mean12[sname] = {
                k: float(nm[k] - om[k])
                for k in ("pass", "ann", "exc", "mdd", "sharpe", "exp", "F7", "F11", "F12", "F13_POST", "OOD_1M")
            }
        base_grid_delta = max(
            abs(grid_f1_10[f"base__{g}"][k] - old_sum["grid_f1_10"][f"base__{g}"][k])
            for g, _, _ in ALL_GRIDS
            for k in ("pass", "ann", "exc", "mdd", "sharpe", "exp", "F7", "F11", "F12", "F13_POST", "OOD_1M")
        )
    else:
        base_grid_delta = None

    signals = json.loads((out_dir / "dual_radar_signals.json").read_text(encoding="utf-8"))
    summary = {
        "status_db": args.status_db,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "workers": args.workers,
        "oof_calibration_note": "radar2 thresholds from train-period expanding OOF <= val_end guard=11",
        "unchanged_exposure_max_diff_vs_baseline": signals["unchanged_exposure_max_diff_vs_baseline"],
        "base_grid_delta_vs_baseline_summary": base_grid_delta,
        "causal_meta": signals["causal_meta"],
        "mean12_f1_10": mean12_f1_10,
        "mean12_f2_10": mean12_f2_10,
        "by_ramp_f1_10": by_ramp_f1_10,
        "by_ramp_f2_10": by_ramp_f2_10,
        "grid_f1_10": grid_f1_10,
        "grid_f2_10": grid_f2_10,
        "delta_vs_baseline_mean12_f1_10": delta_mean12,
        "per_fold_signal": {
            fn: {
                "base__w40_t1000": by_fold[fn]["base__w40_t1000"],
                "exp_min__q20_q90_f00__w40_t1000": by_fold[fn]["exp_min__q20_q90_f00__w40_t1000"],
                "exp_min__q60_q90_f00__w40_t1000": by_fold[fn]["exp_min__q60_q90_f00__w40_t1000"],
                "r2_c_attn__q20_q90_f00__w40_t1000": by_fold[fn]["r2_c_attn__q20_q90_f00__w40_t1000"],
                "r2_c_attn__q60_q90_f00__w40_t1000": by_fold[fn]["r2_c_attn__q60_q90_f00__w40_t1000"],
                "r1_def_es__q20_q90_f00__w40_t1000": by_fold[fn]["r1_def_es__q20_q90_f00__w40_t1000"],
            }
            for fn in ALL_FOLDS
        },
    }
    sum_path = out_dir / "oof_summary.json"
    sum_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"\n[oof-bt] DONE in {summary['elapsed_sec']:.1f}s | base_grid_delta={base_grid_delta}")
    print("\n=== 12-GRID MEAN (F1..F10) ===")
    hdr = (
        f"{'signal':18s} {'pass':>5s} {'pe':>4s} {'ann':>7s} {'exc':>7s} {'mdd':>6s} {'sh':>6s} "
        f"{'exp':>6s} {'turn':>5s} {'F7':>6s} {'F11':>6s} {'F12':>6s} {'F13':>6s} {'OOD':>6s}"
    )
    print(hdr)
    for k in ("base", *SIGNAL_NAMES):
        s = mean12_f1_10[k]
        print(
            f"{k:18s} {s['pass']:5.2f} {s['pe']:4.2f} {s['ann']*100:+6.1f}% {s['exc']*100:+6.1f}p "
            f"{s['mdd']*100:5.1f}% {s['sharpe']:+5.2f} {s['exp']*100:5.1f}% {s['turn']:5.2f} "
            f"{s['F7']*100:+5.1f}% {s['F11']*100:+5.1f}% {s['F12']*100:+5.1f}% "
            f"{s['F13_POST']*100:+5.1f}% {s['OOD_1M']*100:+5.1f}%"
        )
    print("\n=== 12-GRID MEAN (F2..F10) ===")
    for k in ("base", *SIGNAL_NAMES):
        s = mean12_f2_10[k]
        print(
            f"{k:18s} {s['pass']:5.2f} {s['pe']:4.2f} {s['ann']*100:+6.1f}% {s['exc']*100:+6.1f}p "
            f"{s['mdd']*100:5.1f}% {s['sharpe']:+5.2f} {s['exp']*100:5.1f}% {s['turn']:5.2f} "
            f"{s['F7']*100:+5.1f}% {s['F11']*100:+5.1f}% {s['F12']*100:+5.1f}% "
            f"{s['F13_POST']*100:+5.1f}% {s['OOD_1M']*100:+5.1f}%"
        )


def _verify_fold(args: argparse.Namespace, fn: str) -> dict[str, Any]:
    vdir = Path(args.out_dir) / "verify_parity"
    vdir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(Path(args.out_dir) / "dual_radar_signals.json", vdir / "dual_radar_signals.json")
    task = (
        fn,
        str(vdir),
        args.robust_root,
        args.panel_dir,
        args.raw_market_dir,
        args.status_db,
        args.index_dir,
        args.new_parquet,
        str(Path(args.base_dual_dir) / "folds"),
        True,
    )
    _fn, results = _fold_worker(task)
    old = json.loads((Path(args.base_dual_dir) / "folds" / f"{fn}.json").read_text(encoding="utf-8"))
    diffs_unchanged: dict[str, float] = {}
    for gtag, _, _ in ALL_GRIDS:
        k = f"base__{gtag}"
        diffs_unchanged[k] = abs(results[k]["total_return"] - old[k]["total_return"])
        for rname, _, _, _ in RAMPS:
            for sname in UNCHANGED_SIGNALS:
                kk = f"{sname}__{rname}__{gtag}"
                diffs_unchanged[kk] = abs(results[kk]["total_return"] - old[kk]["total_return"])
    max_unchanged = max(diffs_unchanged.values()) if diffs_unchanged else 0.0
    max_all = max(abs(results[k]["total_return"] - old[k]["total_return"]) for k in old if k in results)
    out = {
        "fold": fn,
        "unchanged_keys_checked": len(diffs_unchanged),
        "unchanged_max_diff": float(max_unchanged),
        "all_keys_checked": int(len(set(old) & set(results))),
        "all_keys_max_diff_incl_changed_calibration": float(max_all),
    }
    print(json.dumps(out, indent=2), flush=True)
    return out


def main() -> int:
    p = argparse.ArgumentParser(description="Dual-radar OOF-calibrated radar2 fusion backtest")
    p.add_argument("--stage", choices=("build", "backtest", "all", "verify"), default="all")
    p.add_argument("--robust-root", default=DEFAULT_OUT_ROOT)
    p.add_argument("--panel-dir", default=DEFAULT_PANEL_DIR)
    p.add_argument("--tier2e-preds", default=DEFAULT_TIER2E_PREDS)
    p.add_argument("--deep-gpu-preds", default=DEFAULT_DEEP_GPU_PREDS)
    p.add_argument("--c-attn-dir", default=DEFAULT_C_ATTN_DIR)
    p.add_argument("--oof-root", default=DEFAULT_OOF_ROOT)
    p.add_argument("--base-dual-dir", default=DEFAULT_BASE_DUAL_DIR)
    p.add_argument("--raw-market-dir", default=DEFAULT_RAW_MARKET_DIR)
    p.add_argument("--status-db", default=DEFAULT_STATUS_DB)
    p.add_argument("--index-dir", default=DEFAULT_INDEX_DIR)
    p.add_argument("--new-parquet", default=DEFAULT_NEW_PARQUET)
    p.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--verify-fold", default=None)
    args = p.parse_args()

    if args.stage in ("build", "all"):
        _build_signals(args)
    if args.stage in ("backtest", "all"):
        _run_backtest(args)
    if args.stage == "verify":
        if not args.verify_fold:
            raise ValueError("--verify-fold is required for --stage verify")
        _verify_fold(args, args.verify_fold)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
