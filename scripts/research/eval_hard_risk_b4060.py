"""Causal account-level hard-risk overlay on B4060_robust_v2 dual-radar exposure.

Builds on the leak-free ``exp_min = min(exp_r1_def_es, exp_r2_c_attn)``
exposure maps from ``eval_dual_radar_fusion.py`` and adds a strictly causal
drawdown stop / cooldown state machine that reads only ``account.nav`` on the
current or prior signal dates. The overlay is combined with the original
smooth exposure ramp by taking ``min(ramp_exposure, dd_target)`` so the base
position-sizing ladder is never bypassed.

Stages:
  - ``prereg``: freeze the finite pre-registered grid and screen gates.
  - ``parity``: verify (a) unmodified baseline path equals cached dual-radar
    results and (b) ``dd_stack`` with no ramp equals legacy ``nav_drawdown``.
  - ``screen``: evaluate the pre-registered grid on key folds (F7/F8/F12/
    F13_POST), default + balanced ramps, primary grid ``w40_t1000``.
  - ``screen-summary``: summarize screen and apply pre-registered shortlist.
  - ``final``: evaluate selected configs on all 14 folds x 4 grids x 3 ramps.
  - ``final-summary``: same-scale comparison against cached baseline folds.

All backtests run the real ``backtest-core`` with ``fee_mode="historical"``,
``dividend_tax_policy="cash_dividend_20pct_stress"``, ``st_policy="roster"``.
Outputs go to the worktree ``logs/p2_hard_risk_20261227/`` directory.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import date as _date
from pathlib import Path
from typing import Any

import numpy as np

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
    SEEDS_10,
    TAX_POLICY,
    _blend_rank_score,
    _build_liq_map,
    _load_seed_preds,
)
from scripts.research.walkforward_folds_v2 import FOLD_NAMES_V2

DEFAULT_SIGNALS = "logs/dual_radar_fusion_20261227/dual_radar_signals.json"
DEFAULT_BASELINE_DIR = "logs/dual_radar_fusion_20261227"
DEFAULT_OUT_DIR = "logs/p2_hard_risk_20261227"
DEFAULT_PANEL_DIR = "tmp/new_data_20261226/panel_cache"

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
SCREEN_FOLDS: tuple[str, ...] = ("F7", "F8", "F12", "F13_POST")
SCREEN_RAMPS: tuple[str, ...] = ("q20_q90_f00", "q60_q90_f00")
SCREEN_GRID = "w40_t1000"
THRESHOLDS: tuple[float, ...] = (0.08, 0.12, 0.15)
COOLDOWNS: tuple[int, ...] = (5, 10, 20)
ACTIONS: tuple[str, ...] = ("flat", "half", "pause")
RECOVERIES: tuple[tuple[str, float | None], ...] = (("reset", None), ("rebound", 0.5))

# Pre-registered screen gates (per ramp, on SCREEN_GRID / SCREEN_FOLDS).
SCREEN_MIN_MDD_DROP_F7 = 0.05
SCREEN_MIN_MDD_DROP_F12 = 0.05
SCREEN_MAX_F8_RET_LOSS = 0.05
SCREEN_TOP_K = 3


def _config_name(thr: float, cd: int, action: str, recovery: str) -> str:
    rec = "reset" if recovery == "reset" else "reb50"
    return f"dd{int(round(thr * 100)):02d}_cd{cd}_{action}_{rec}"


def build_grid() -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for thr in THRESHOLDS:
        for cd in COOLDOWNS:
            for action in ACTIONS:
                for recovery, frac in RECOVERIES:
                    out.append(
                        {
                            "name": _config_name(thr, cd, action, recovery),
                            "dd_threshold": float(thr),
                            "dd_cooldown": int(cd),
                            "dd_action": action,
                            "dd_recovery": recovery,
                            "dd_rebound_frac": frac,
                        }
                    )
    return out


def _arm_spec(
    cfg: dict[str, Any],
    emap: dict[_date, float] | None,
    threshold: int = 1000,
) -> dict[str, Any]:
    spec: dict[str, Any] = {
        "name": str(cfg["name"]),
        "threshold": int(threshold),
        "action_mode": "dd_stack",
        "dd_threshold": float(cfg["dd_threshold"]),
        "dd_cooldown": int(cfg["dd_cooldown"]),
        "dd_action": str(cfg["dd_action"]),
        "dd_recovery": str(cfg["dd_recovery"]),
    }
    if cfg.get("dd_rebound_frac") is not None:
        spec["dd_rebound_frac"] = float(cfg["dd_rebound_frac"])
    if emap is not None:
        spec["exposure_lookup"] = emap
    return spec


def _compact_result(r: dict[str, Any], *, keep_curve: bool = False) -> dict[str, Any]:
    out: dict[str, Any] = {
        "total_return": float(r["total_return"]),
        "annual": float(r["annual"]),
        "bench_cum": float(r["bench_cum"]),
        "excess": float(r["excess"]),
        "sharpe": float(r["sharpe"]),
        "mdd": float(r["mdd"]),
        "stale": int(r["stale"]),
        "turnover": float(r.get("turnover", float("nan"))),
        "avg_exposure": float(r.get("avg_exposure", 1.0)),
        "avg_cash_ratio": float(r.get("avg_cash_ratio", float("nan"))),
        "avg_n_pos": float(r.get("avg_n_pos", float("nan"))),
        "pct_days_low_exp": float(r.get("pct_days_low_exp", float("nan"))),
        "pct_days_flat": float(r.get("pct_days_flat", float("nan"))),
        "price_basis": str(r["price_basis"]),
        "pass": bool(r["pass"]),
    }
    if keep_curve and "curve" in r:
        out["curve"] = r["curve"]
    return out


def _load_preds(robust_root: Path, fn: str) -> tuple[dict[str, Any], dict[str, Any], np.ndarray, np.ndarray]:
    fi = np.load(robust_root / "fold_index" / f"{fn}.npz", allow_pickle=True)
    d_te, c_te, y_te = fi["dates"], fi["codes"], fi["true_ret"]
    p_exp = _load_seed_preds(robust_root, "exp_fix100", fn, SEEDS_10)
    p_hy = _load_seed_preds(robust_root, "hy_fix60", fn, SEEDS_10)
    sc_w40 = _blend_rank_score(p_exp, p_hy, d_te, 0.40)
    sc_w50 = _blend_rank_score(p_exp, p_hy, d_te, 0.50)
    c_w40, days = slice_window(
        {"exp_ret": sc_w40, "true_ret": y_te, "dates": d_te, "codes": c_te},
        _get_fold(fn, "expanding").test_start,
        _get_fold(fn, "expanding").test_end,
    )
    c_w50, _ = slice_window(
        {"exp_ret": sc_w50, "true_ret": y_te, "dates": d_te, "codes": c_te},
        _get_fold(fn, "expanding").test_start,
        _get_fold(fn, "expanding").test_end,
    )
    return c_w40, c_w50, days, d_te


def _fold_context(
    fn: str,
    panel_dir: str,
    raw_dir: str,
    status_db: str,
    index_dir: str,
    c_w50: dict[str, Any],
    days: np.ndarray,
) -> tuple[Any, dict[str, Any], dict[str, Any], Any]:
    fold = _get_fold(fn, "expanding")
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
    liq_map = _build_liq_map(Path(panel_dir), days, 0.10, 2.0)
    return ctx, b_dec, b_act, liq_map


def _eval_one(
    arm_spec: dict[str, Any],
    cache: dict[str, Any],
    ctx: Any,
    b_dec: dict[str, Any],
    b_act: dict[str, Any],
    liq_map: dict[_date, frozenset[str]],
    days: np.ndarray,
    raw_dir: str,
    dummy_pq: str,
    *,
    return_curve: bool = False,
) -> dict[str, Any]:
    r = _run_arm_on_fold(
        cache=cache,
        context=ctx,
        dummy_pq=dummy_pq,
        raw_market_dir=raw_dir,
        b_dec=b_dec,
        b_act=b_act,
        n_days=len(days),
        liq_lookup=lambda d, m=liq_map: m.get(d, frozenset()),
        arm_spec=arm_spec,
        return_curve=return_curve,
    )
    return _compact_result(r, keep_curve=return_curve)


def _merge_checkpoint(path: Path, new: dict[str, dict[str, Any]], wanted: list[str]) -> dict[str, dict[str, Any]]:
    existing: dict[str, dict[str, Any]] = {}
    if path.exists():
        existing = json.loads(path.read_text(encoding="utf-8"))
    existing.update(new)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(existing), encoding="utf-8")
    tmp.replace(path)
    return {k: existing[k] for k in wanted if k in existing}


def _screen_fold_worker(args: tuple[Any, ...]) -> tuple[str, dict[str, dict[str, Any]]]:
    (
        fn,
        out_dir_s,
        signals_path_s,
        _baseline_dir_s,
        robust_root_s,
        panel_dir_s,
        raw_dir,
        status_db,
        index_dir,
        dummy_pq,
        force,
    ) = args
    out_dir = Path(out_dir_s)
    ckpt_path = out_dir / "screen" / "folds" / f"{fn}.json"
    grid = build_grid()
    wanted = [f"{cfg['name']}__{r}" for cfg in grid for r in SCREEN_RAMPS]
    wanted += [f"base__{r}" for r in SCREEN_RAMPS]
    wanted += ["parity_old_navdd", "parity_new_ddstack"]

    if ckpt_path.exists() and not force:
        existing = json.loads(ckpt_path.read_text(encoding="utf-8"))
        if all(k in existing for k in wanted):
            return fn, {k: existing[k] for k in wanted}

    t0 = time.perf_counter()
    robust_root = Path(robust_root_s)
    signals = json.loads(Path(signals_path_s).read_text(encoding="utf-8"))
    fold_exps = signals["exposures"][fn]
    c_w40, c_w50, days, _ = _load_preds(robust_root, fn)
    ctx, b_dec, b_act, liq_map = _fold_context(
        fn, panel_dir_s, raw_dir, status_db, index_dir, c_w50, days
    )
    cache = c_w40

    results: dict[str, dict[str, Any]] = {}
    for rname in SCREEN_RAMPS:
        raw_map = fold_exps[rname]["exp_min"]
        emap = {_date.fromisoformat(d): float(v) for d, v in raw_map.items()}
        results[f"base__{rname}"] = _eval_one(
            {"name": f"base__{rname}", "threshold": 1000, "action_mode": "max_exposure", "exposure_lookup": emap},
            cache, ctx, b_dec, b_act, liq_map, days, raw_dir, dummy_pq,
        )
        for cfg in grid:
            key = f"{cfg['name']}__{rname}"
            results[key] = _eval_one(
                _arm_spec(cfg, emap), cache, ctx, b_dec, b_act, liq_map, days, raw_dir, dummy_pq
            )

    dd_base = {
        "dd_threshold": 0.12,
        "dd_cooldown": 10,
        "dd_action": "half",
        "dd_recovery": "reset",
    }
    results["parity_old_navdd"] = _eval_one(
        {"name": "parity_old_navdd", "threshold": 1000, "action_mode": "nav_drawdown", **dd_base},
        cache, ctx, b_dec, b_act, liq_map, days, raw_dir, dummy_pq,
    )
    results["parity_new_ddstack"] = _eval_one(
        {"name": "parity_new_ddstack", "threshold": 1000, "action_mode": "dd_stack", **dd_base},
        cache, ctx, b_dec, b_act, liq_map, days, raw_dir, dummy_pq,
    )
    _merge_checkpoint(ckpt_path, results, wanted)
    print(f"[screen] {fn:9s} done: {len(results)} evals in {time.perf_counter()-t0:.1f}s", flush=True)
    return fn, {k: results[k] for k in wanted}


def _final_fold_worker(args: tuple[Any, ...]) -> tuple[str, dict[str, dict[str, Any]]]:
    (
        fn,
        out_dir_s,
        signals_path_s,
        robust_root_s,
        panel_dir_s,
        raw_dir,
        status_db,
        index_dir,
        dummy_pq,
        config_names,
        force,
    ) = args
    out_dir = Path(out_dir_s)
    ckpt_path = out_dir / "final" / "folds" / f"{fn}.json"
    grid_by_name = {c["name"]: c for c in build_grid()}
    configs = [grid_by_name[n] for n in config_names]
    wanted = [
        f"{cfg['name']}__{rname}__{gtag}"
        for cfg in configs
        for rname, _, _, _ in RAMPS
        for gtag, _, _ in ALL_GRIDS
    ]
    if ckpt_path.exists() and not force:
        existing = json.loads(ckpt_path.read_text(encoding="utf-8"))
        if all(k in existing for k in wanted):
            return fn, {k: existing[k] for k in wanted}

    t0 = time.perf_counter()
    robust_root = Path(robust_root_s)
    signals = json.loads(Path(signals_path_s).read_text(encoding="utf-8"))
    fold_exps = signals["exposures"][fn]
    c_w40, c_w50, days, _ = _load_preds(robust_root, fn)
    caches = {"w40": c_w40, "w50": c_w50}
    ctx, b_dec, b_act, liq_map = _fold_context(
        fn, panel_dir_s, raw_dir, status_db, index_dir, c_w50, days
    )
    keep_curve = fn in SCREEN_FOLDS
    emap_cache: dict[tuple[str, str], dict[_date, float]] = {}
    results: dict[str, dict[str, Any]] = {}
    for gtag, wexp, thr in ALL_GRIDS:
        cache = caches["w40" if wexp == 0.40 else "w50"]
        for rname, _, _, _ in RAMPS:
            emap = emap_cache.get((rname, gtag))
            if emap is None:
                emap = {
                    _date.fromisoformat(d): float(v)
                    for d, v in fold_exps[rname]["exp_min"].items()
                }
                emap_cache[(rname, gtag)] = emap
            for cfg in configs:
                key = f"{cfg['name']}__{rname}__{gtag}"
                results[key] = _eval_one(
                    _arm_spec(cfg, emap, thr),
                    cache, ctx, b_dec, b_act, liq_map, days, raw_dir, dummy_pq,
                    return_curve=keep_curve,
                )
    _merge_checkpoint(ckpt_path, results, wanted)
    print(
        f"[final] {fn:9s} done: {len(results)} evals in {time.perf_counter()-t0:.1f}s",
        flush=True,
    )
    return fn, {k: results[k] for k in wanted}


def _summarize_fold_set(
    arm_rows: dict[str, dict[str, Any]],
    folds: tuple[str, ...],
    fold_names: tuple[str, ...],
) -> dict[str, Any]:
    rows = [arm_rows[f] for f in fold_names if f in arm_rows]
    turns = [r["turnover"] for r in rows if np.isfinite(r["turnover"])]
    returns = {f: float(arm_rows[f]["total_return"]) for f in folds if f in arm_rows}
    return {
        "pass": int(sum(bool(r["pass"]) for r in rows)),
        "pass_map": "".join("P" if r["pass"] else "." for r in rows),
        "pe": int(sum(r["excess"] > 0 for r in rows)),
        "ann": float(np.median([r["annual"] for r in rows])),
        "exc": float(np.median([r["excess"] for r in rows])),
        "mdd": float(np.median([r["mdd"] for r in rows])),
        "sharpe": float(np.median([r["sharpe"] for r in rows])),
        "exp": float(np.mean([r["avg_exposure"] for r in rows])),
        "turn": float(np.mean(turns)) if turns else float("nan"),
        "stale": int(sum(r["stale"] for r in rows)),
        "worst_fold": float(min(returns.values())) if returns else float("nan"),
        "worst_fold_name": min(returns, key=returns.get) if returns else "",
        "F7": float(arm_rows["F7"]["total_return"]),
        "F7_mdd": float(arm_rows["F7"]["mdd"]),
        "F8": float(arm_rows["F8"]["total_return"]),
        "F8_mdd": float(arm_rows["F8"]["mdd"]),
        "F11": float(arm_rows["F11"]["total_return"]),
        "F12": float(arm_rows["F12"]["total_return"]),
        "F12_mdd": float(arm_rows["F12"]["mdd"]),
        "F13_POST": float(arm_rows["F13_POST"]["total_return"]),
        "OOD_1M": float(arm_rows["OOD_1M"]["total_return"]),
    }


def _avg_summaries(items: list[dict[str, Any]]) -> dict[str, Any]:
    keys = (
        "pass", "pe", "ann", "exc", "mdd", "sharpe", "exp", "turn",
        "worst_fold", "F7", "F7_mdd", "F8", "F8_mdd", "F11",
        "F12", "F12_mdd", "F13_POST", "OOD_1M",
    )
    out: dict[str, Any] = {k: float(np.mean([it[k] for it in items])) for k in keys}
    out["stale"] = int(sum(int(it["stale"]) for it in items))
    out["worst_fold_min"] = float(min(it["worst_fold"] for it in items))
    out["F7_mdd_max"] = float(max(it["F7_mdd"] for it in items))
    out["F12_mdd_max"] = float(max(it["F12_mdd"] for it in items))
    return out


def _load_screen(out_dir: Path) -> dict[str, dict[str, dict[str, Any]]]:
    by_fold: dict[str, dict[str, dict[str, Any]]] = {}
    for fn in SCREEN_FOLDS:
        p = out_dir / "screen" / "folds" / f"{fn}.json"
        if not p.exists():
            raise FileNotFoundError(f"Missing screen checkpoint: {p}")
        by_fold[fn] = json.loads(p.read_text(encoding="utf-8"))
    return by_fold


def cmd_prereg(args: argparse.Namespace) -> int:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sig_path = Path(args.signals)
    payload = {
        "date": "2026-12-27",
        "signals_sha256": hashlib.sha256(sig_path.read_bytes()).hexdigest(),
        "configs": build_grid(),
        "grid_points": {
            "thresholds": list(THRESHOLDS),
            "cooldowns": list(COOLDOWNS),
            "actions": list(ACTIONS),
            "recoveries": [{"mode": m, "rebound_frac": f} for m, f in RECOVERIES],
        },
        "screen": {
            "grid_tag": SCREEN_GRID,
            "folds": list(SCREEN_FOLDS),
            "ramps": list(SCREEN_RAMPS),
            "gate_per_ramp": {
                "F7_mdd_drop_min": SCREEN_MIN_MDD_DROP_F7,
                "F12_mdd_drop_min": SCREEN_MIN_MDD_DROP_F12,
                "F8_total_return_drop_max": SCREEN_MAX_F8_RET_LOSS,
            },
            "shortlist_rule": (
                "Config must pass gate on both default q20_q90_f00 and balanced "
                "q60_q90_f00 on w40_t1000. Rank by mean of F7/F12 MDD reduction; "
                f"take top {SCREEN_TOP_K}. If fewer than 2 pass, top up to 2 with "
                "the best fallback rankers (non-worse F7/F12 MDD and F8 loss <= "
                "gate on both ramps)."
            ),
        },
        "final_acceptance": {
            "folds": list(ALL_FOLDS),
            "grids": [g for g, _, _ in ALL_GRIDS],
            "ramps": [r for r, _, _, _ in RAMPS],
            "criteria": [
                "F7 and F12 peak MDD materially below same-ramp baseline (>=5-10pp, or balanced F7<=25%)",
                "4-grid mean pass drop <=0.5 folds and worst fold not worse",
                "F8 rebound retains most of baseline return (explicit values)",
            ],
        },
        "semantics": (
            "Causal drawdown state reads account.nav only on signal dates; "
            "final target exposure = min(ramp_exposure, dd_action_exposure); "
            "flat sells all positions, half trims to min(0.5, ramp), pause blocks "
            "new buys while still trimming to ramp; state resets per fold at first "
            "observed NAV."
        ),
    }
    path = out_dir / "prereg_grid.json"
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[prereg] wrote {path} ({len(payload['configs'])} configs)")
    return 0


def cmd_parity(args: argparse.Namespace) -> int:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fn = "F7"
    signals = json.loads(Path(args.signals).read_text(encoding="utf-8"))
    fold_exps = signals["exposures"][fn]
    c_w40, c_w50, days, _ = _load_preds(Path(args.robust_root), fn)
    ctx, b_dec, b_act, liq_map = _fold_context(
        fn, args.panel_dir, args.raw_market_dir, args.status_db, args.index_dir, c_w50, days
    )
    res: dict[str, dict[str, Any]] = {}
    for rname in SCREEN_RAMPS:
        emap = {_date.fromisoformat(d): float(v) for d, v in fold_exps[rname]["exp_min"].items()}
        res[f"base__{rname}"] = _eval_one(
            {"name": f"base__{rname}", "threshold": 1000, "action_mode": "max_exposure", "exposure_lookup": emap},
            c_w40, ctx, b_dec, b_act, liq_map, days, args.raw_market_dir, args.new_parquet,
        )
    dd_base = {
        "dd_threshold": 0.12,
        "dd_cooldown": 10,
        "dd_action": "half",
        "dd_recovery": "reset",
    }
    res["old_navdd"] = _eval_one(
        {"name": "old_navdd", "threshold": 1000, "action_mode": "nav_drawdown", **dd_base},
        c_w40, ctx, b_dec, b_act, liq_map, days, args.raw_market_dir, args.new_parquet,
    )
    res["new_ddstack"] = _eval_one(
        {"name": "new_ddstack", "threshold": 1000, "action_mode": "dd_stack", **dd_base},
        c_w40, ctx, b_dec, b_act, liq_map, days, args.raw_market_dir, args.new_parquet,
    )
    cached = json.loads((Path(args.baseline_dir) / "folds" / f"{fn}.json").read_text(encoding="utf-8"))
    diffs: dict[str, float] = {}
    for rname in SCREEN_RAMPS:
        k_cached = f"exp_min__{rname}__{SCREEN_GRID}"
        diffs[f"base_{rname}"] = abs(
            res[f"base__{rname}"]["total_return"] - cached[k_cached]["total_return"]
        )
        diffs[f"base_{rname}_mdd"] = abs(
            res[f"base__{rname}"]["mdd"] - cached[k_cached]["mdd"]
        )
    diffs["old_vs_new_dd_return"] = abs(
        res["old_navdd"]["total_return"] - res["new_ddstack"]["total_return"]
    )
    diffs["old_vs_new_dd_mdd"] = abs(res["old_navdd"]["mdd"] - res["new_ddstack"]["mdd"])
    payload = {"fold": fn, "results": res, "max_diff": float(max(diffs.values())), "diffs": diffs}
    path = out_dir / "parity.json"
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[parity] max_diff={payload['max_diff']:.3e} -> {path}")
    return 0


def cmd_screen(args: argparse.Namespace) -> int:
    out_dir = Path(args.out_dir)
    if not (out_dir / "prereg_grid.json").exists():
        cmd_prereg(args)
    folds = tuple(args.folds.split(",")) if args.folds else SCREEN_FOLDS
    tasks = [
        (
            fn,
            str(out_dir),
            args.signals,
            args.baseline_dir,
            args.robust_root,
            args.panel_dir,
            args.raw_market_dir,
            args.status_db,
            args.index_dir,
            args.new_parquet,
            bool(args.force),
        )
        for fn in folds
    ]
    if args.workers <= 1:
        for t in tasks:
            _screen_fold_worker(t)
    else:
        with ProcessPoolExecutor(max_workers=min(args.workers, len(tasks))) as pool:
            futs = [pool.submit(_screen_fold_worker, t) for t in tasks]
            for fut in as_completed(futs):
                fut.result()
    return 0


def cmd_screen_summary(args: argparse.Namespace) -> int:
    out_dir = Path(args.out_dir)
    by_fold = _load_screen(out_dir)
    cached = {
        fn: json.loads((Path(args.baseline_dir) / "folds" / f"{fn}.json").read_text(encoding="utf-8"))
        for fn in SCREEN_FOLDS
    }
    rows: list[dict[str, Any]] = []
    baseline: dict[str, dict[str, float]] = {}
    for rname in SCREEN_RAMPS:
        base_full = {fn: cached[fn][f"exp_min__{rname}__{SCREEN_GRID}"] for fn in SCREEN_FOLDS}
        baseline[rname] = {
            "F7_mdd": float(base_full["F7"]["mdd"]),
            "F12_mdd": float(base_full["F12"]["mdd"]),
            "F8": float(base_full["F8"]["total_return"]),
            "F13_POST": float(base_full["F13_POST"]["total_return"]),
        }
    for cfg in build_grid():
        name = cfg["name"]
        rec: dict[str, Any] = {"name": name, "ramps": {}}
        all_gate = True
        score_terms: list[float] = []
        for rname in SCREEN_RAMPS:
            arm = {fn: by_fold[fn][f"{name}__{rname}"] for fn in SCREEN_FOLDS}
            b = baseline[rname]
            d7 = b["F7_mdd"] - arm["F7"]["mdd"]
            d12 = b["F12_mdd"] - arm["F12"]["mdd"]
            d8 = arm["F8"]["total_return"] - b["F8"]
            gate = (
                d7 >= SCREEN_MIN_MDD_DROP_F7
                and d12 >= SCREEN_MIN_MDD_DROP_F12
                and d8 >= -SCREEN_MAX_F8_RET_LOSS
            )
            all_gate = all_gate and gate
            score_terms.extend([d7, d12])
            rec["ramps"][rname] = {
                "F7": float(arm["F7"]["total_return"]),
                "F7_mdd": float(arm["F7"]["mdd"]),
                "d_F7_mdd": float(d7),
                "F12": float(arm["F12"]["total_return"]),
                "F12_mdd": float(arm["F12"]["mdd"]),
                "d_F12_mdd": float(d12),
                "F8": float(arm["F8"]["total_return"]),
                "d_F8": float(d8),
                "F13_POST": float(arm["F13_POST"]["total_return"]),
                "stale": int(sum(arm[fn]["stale"] for fn in SCREEN_FOLDS)),
                "gate": bool(gate),
            }
        rec["score"] = float(np.mean(score_terms))
        rec["all_gate"] = bool(all_gate)
        rows.append(rec)

    passing = sorted([r for r in rows if r["all_gate"]], key=lambda r: -r["score"])
    fallback = sorted(
        [
            r for r in rows
            if not r["all_gate"]
            and r["ramps"]["q20_q90_f00"]["d_F7_mdd"] >= 0.0
            and r["ramps"]["q20_q90_f00"]["d_F12_mdd"] >= 0.0
            and r["ramps"]["q60_q90_f00"]["d_F7_mdd"] >= 0.0
            and r["ramps"]["q60_q90_f00"]["d_F12_mdd"] >= 0.0
            and r["ramps"]["q20_q90_f00"]["d_F8"] >= -SCREEN_MAX_F8_RET_LOSS
            and r["ramps"]["q60_q90_f00"]["d_F8"] >= -SCREEN_MAX_F8_RET_LOSS
        ],
        key=lambda r: -r["score"],
    )
    pick_from = passing if len(passing) >= 1 else fallback
    shortlist = [r["name"] for r in pick_from[:SCREEN_TOP_K]]
    if len(passing) < 2:
        for r in fallback:
            if r["name"] not in shortlist:
                shortlist.append(r["name"])
            if len(shortlist) >= 2:
                break
    payload = {
        "baseline": baseline,
        "configs": rows,
        "all_gate_count": len(passing),
        "shortlist": shortlist,
    }
    path = out_dir / "screen_summary.json"
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\n=== SCREEN ({SCREEN_GRID}, gates both ramps) ===")
    print(
        f"{'config':26s} {'gate':4s} {'score':>7s} | "
        f"{'dF7d':>6s} {'dF12d':>6s} {'dF8':>6s} | {'dF7d':>6s} {'dF12d':>6s} {'dF8':>6s}"
    )
    for r in sorted(rows, key=lambda x: -x["score"])[:20]:
        a = r["ramps"]["q20_q90_f00"]
        b = r["ramps"]["q60_q90_f00"]
        print(
            f"{r['name']:26s} {str(r['all_gate']):4s} {r['score']:7.3f} | "
            f"{a['d_F7_mdd']:+6.3f} {a['d_F12_mdd']:+6.3f} {a['d_F8']:+6.3f} | "
            f"{b['d_F7_mdd']:+6.3f} {b['d_F12_mdd']:+6.3f} {b['d_F8']:+6.3f}"
        )
    print(f"[screen-summary] passing={len(passing)} shortlist={shortlist} -> {path}")
    return 0


def cmd_final(args: argparse.Namespace) -> int:
    out_dir = Path(args.out_dir)
    if not args.configs:
        raise SystemExit("--configs is required for final stage")
    config_names = [s.strip() for s in args.configs.split(",") if s.strip()]
    known = {c["name"] for c in build_grid()}
    for n in config_names:
        if n not in known:
            raise SystemExit(f"Unknown config: {n}")
    folds = tuple(args.folds.split(",")) if args.folds else ALL_FOLDS
    tasks = [
        (
            fn,
            str(out_dir),
            args.signals,
            args.robust_root,
            args.panel_dir,
            args.raw_market_dir,
            args.status_db,
            args.index_dir,
            args.new_parquet,
            config_names,
            bool(args.force),
        )
        for fn in folds
    ]
    if args.workers <= 1:
        for t in tasks:
            _final_fold_worker(t)
    else:
        with ProcessPoolExecutor(max_workers=min(args.workers, len(tasks))) as pool:
            futs = [pool.submit(_final_fold_worker, t) for t in tasks]
            for fut in as_completed(futs):
                fut.result()
    return 0


def cmd_final_summary(args: argparse.Namespace) -> int:
    out_dir = Path(args.out_dir)
    if not args.configs:
        raise SystemExit("--configs is required for final-summary")
    config_names = [s.strip() for s in args.configs.split(",") if s.strip()]
    by_fold: dict[str, dict[str, dict[str, Any]]] = {}
    for fn in ALL_FOLDS:
        p = out_dir / "final" / "folds" / f"{fn}.json"
        if not p.exists():
            raise FileNotFoundError(f"Missing final checkpoint: {p}")
        by_fold[fn] = json.loads(p.read_text(encoding="utf-8"))
    cached: dict[str, dict[str, Any]] = {
        fn: json.loads(
            (Path(args.baseline_dir) / "folds" / f"{fn}.json").read_text(encoding="utf-8")
        )
        for fn in ALL_FOLDS
    }
    f2_10 = tuple(f for f in FOLD_NAMES_V2 if f != "F1")

    summary: dict[str, Any] = {"baseline": {}, "configs": {}}

    def summarize_arm(arm_rows: dict[str, dict[str, Any]]) -> dict[str, Any]:
        return {
            "F1_10": _summarize_fold_set(arm_rows, tuple(FOLD_NAMES_V2), tuple(FOLD_NAMES_V2)),
            "F2_10": _summarize_fold_set(arm_rows, f2_10, f2_10),
        }

    # Baseline per ramp x grid from cached dual-radar folds.
    for rname, _, _, _ in RAMPS:
        per_grid = {}
        for gtag, _, _ in ALL_GRIDS:
            arm_rows = {fn: cached[fn][f"exp_min__{rname}__{gtag}"] for fn in ALL_FOLDS}
            per_grid[gtag] = summarize_arm(arm_rows)
        summary["baseline"][rname] = {
            "by_grid": per_grid,
            "grid_mean_F1_10": _avg_summaries([per_grid[g]["F1_10"] for g, _, _ in ALL_GRIDS]),
            "grid_mean_F2_10": _avg_summaries([per_grid[g]["F2_10"] for g, _, _ in ALL_GRIDS]),
        }
    summary["baseline"]["mean12_F1_10"] = _avg_summaries(
        [summary["baseline"][r]["grid_mean_F1_10"] for r, _, _, _ in RAMPS]
    )

    for cname in config_names:
        c_out: dict[str, Any] = {}
        for rname, _, _, _ in RAMPS:
            per_grid = {}
            for gtag, _, _ in ALL_GRIDS:
                arm_rows = {
                    fn: by_fold[fn][f"{cname}__{rname}__{gtag}"] for fn in ALL_FOLDS
                }
                per_grid[gtag] = summarize_arm(arm_rows)
            c_out[rname] = {
                "by_grid": per_grid,
                "grid_mean_F1_10": _avg_summaries([per_grid[g]["F1_10"] for g, _, _ in ALL_GRIDS]),
                "grid_mean_F2_10": _avg_summaries([per_grid[g]["F2_10"] for g, _, _ in ALL_GRIDS]),
            }
        c_out["mean12_F1_10"] = _avg_summaries(
            [c_out[r]["grid_mean_F1_10"] for r, _, _, _ in RAMPS]
        )
        summary["configs"][cname] = c_out

    path = out_dir / "final_summary.json"
    path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    def print_block(label: str, block: dict[str, Any], ramp: str) -> None:
        s = block.get("grid_mean_F1_10", block)
        print(
            f"{label:34s} {ramp:12s} pass={s['pass']:5.2f} ann={s['ann']*100:+6.1f}% "
            f"sh={s['sharpe']:+5.2f} exp={s['exp']*100:5.1f}% "
            f"worst={s['worst_fold']*100:+6.2f}%({s['worst_fold_min']*100:+6.2f}%) "
            f"F7mdd={s['F7_mdd']*100:5.1f}% F12mdd={s['F12_mdd']*100:5.1f}% "
            f"F8={s['F8']*100:+6.1f}% F13={s['F13_POST']*100:+6.1f}% "
            f"OOD={s['OOD_1M']*100:+6.1f}% turn={s['turn']:4.2f} stale={s['stale']}"
        )

    print("\n=== FINAL SAME-SCALE (4-grid mean, F1..F10 stats; F7/F12/F8/F13/OOD means) ===")
    for rname, _, _, _ in RAMPS:
        print_block("BASELINE exp_min", summary["baseline"][rname], rname)
    for cname in config_names:
        for rname, _, _, _ in RAMPS:
            print_block(cname, summary["configs"][cname][rname], rname)
        print_block(cname + " [12-grid mean]", summary["configs"][cname]["mean12_F1_10"], "mean12")
    print(f"[final-summary] wrote {path}")
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description="Causal account-level hard-risk overlay on B4060_robust_v2")
    p.add_argument(
        "--stage",
        choices=("prereg", "parity", "screen", "screen-summary", "final", "final-summary"),
        required=True,
    )
    p.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    p.add_argument("--signals", default=DEFAULT_SIGNALS)
    p.add_argument("--baseline-dir", default=DEFAULT_BASELINE_DIR)
    p.add_argument("--robust-root", default=DEFAULT_OUT_ROOT)
    p.add_argument("--panel-dir", default=DEFAULT_PANEL_DIR)
    p.add_argument("--raw-market-dir", default=DEFAULT_RAW_MARKET_DIR)
    p.add_argument("--status-db", default=DEFAULT_STATUS_DB)
    p.add_argument("--index-dir", default=DEFAULT_INDEX_DIR)
    p.add_argument("--new-parquet", default=DEFAULT_NEW_PARQUET)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--folds", default="")
    p.add_argument("--configs", default="")
    p.add_argument("--force", action="store_true")
    args = p.parse_args()

    if args.stage == "prereg":
        return cmd_prereg(args)
    if args.stage == "parity":
        return cmd_parity(args)
    if args.stage == "screen":
        return cmd_screen(args)
    if args.stage == "screen-summary":
        return cmd_screen_summary(args)
    if args.stage == "final":
        return cmd_final(args)
    if args.stage == "final-summary":
        return cmd_final_summary(args)
    raise AssertionError(args.stage)


if __name__ == "__main__":
    raise SystemExit(main())
