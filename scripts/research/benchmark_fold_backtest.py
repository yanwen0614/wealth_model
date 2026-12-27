"""Fold-level timing and parity benchmark for the dual-radar backtest.

Builds the same raw-price fold context as ``eval_dual_radar_fusion._fold_worker``
once, then runs selected arms (or all 124 arms with ``--all-arms``) in-process
to measure cold/warm arm cost and compare results against the existing fold JSON.

Examples:
  # single arm cold + warm timing, parity vs stored fold JSON
  python -m scripts.research.benchmark_fold_backtest --fold F6 \\
      --arm base__w40_t1000 --repeats 2

  # optional cProfile on the first warm repetition
  python -m scripts.research.benchmark_fold_backtest --fold F6 \\
      --arm base__w40_t1000 --profile --profile-out tmp/f6_warm.prof

  # full fold verification (124 arms) with result JSON output
  python -m scripts.research.benchmark_fold_backtest --fold F6 --all-arms \\
      --out logs/p3_f6_speedup_20261227/f6_after.json
"""
from __future__ import annotations

import argparse
import cProfile
import json
import pstats
import time
from datetime import date as _date
from pathlib import Path
from typing import Any

import numpy as np

from scripts.research import walkforward_eval as wfe
from scripts.research.eval_cash_policy_b4060 import _run_arm_on_fold
from scripts.research.eval_dual_radar_fusion import (
    ALL_GRIDS,
    DEFAULT_OUT_DIR,
    RAMPS,
    SIGNAL_NAMES,
)
from scripts.research.neighborhood_validation import (
    DEFAULT_BENCHMARK,
    load_index,
    slice_window,
)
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
    SEEDS_10,
    TAX_POLICY,
    _blend_rank_score,
    _build_liq_map,
    _load_seed_preds,
)


def _all_arm_keys() -> list[str]:
    keys: list[str] = []
    for gtag, _, _ in ALL_GRIDS:
        keys.append(f"base__{gtag}")
        for rname, _, _, _ in RAMPS:
            for sname in SIGNAL_NAMES:
                keys.append(f"{sname}__{rname}__{gtag}")
    return keys


def _plan_a_arm_keys(signal: str = "exp_min") -> list[str]:
    """4 base grids + one signal across all 3 ramps x 4 grids = 16 arms."""
    keys = [f"base__{gtag}" for gtag, _, _ in ALL_GRIDS]
    for gtag, _, _ in ALL_GRIDS:
        for rname, _, _, _ in RAMPS:
            keys.append(f"{signal}__{rname}__{gtag}")
    return keys


def _build_setup(args: argparse.Namespace, fn: str) -> dict[str, Any]:
    out_dir = Path(args.dual_out_dir)
    robust_root = Path(args.robust_root)
    panel_dir = Path(args.panel_dir)
    sig_all = json.loads((out_dir / "dual_radar_signals.json").read_text(encoding="utf-8"))
    fold_exps = sig_all["exposures"][fn]
    fold = _get_fold(fn, "expanding")
    fi = np.load(robust_root / "fold_index" / f"{fn}.npz", allow_pickle=True)
    d_te, c_te, y_te = fi["dates"], fi["codes"], fi["true_ret"]
    p_exp = _load_seed_preds(robust_root, "exp_fix100", fn, SEEDS_10)
    p_hy = _load_seed_preds(robust_root, "hy_fix60", fn, SEEDS_10)
    sc_w40 = _blend_rank_score(p_exp, p_hy, d_te, 0.40)
    sc_w50 = _blend_rank_score(p_exp, p_hy, d_te, 0.50)
    c_w40, days = slice_window(
        {"exp_ret": sc_w40, "true_ret": y_te, "dates": d_te, "codes": c_te},
        fold.test_start, fold.test_end,
    )
    c_w50, _ = slice_window(
        {"exp_ret": sc_w50, "true_ret": y_te, "dates": d_te, "codes": c_te},
        fold.test_start, fold.test_end,
    )
    idx_d, idx_c = load_index(args.index_dir, DEFAULT_BENCHMARK)
    b_dec = wfe.benchmark_window(idx_d, idx_c, fold.test_start, fold.test_end)
    b_act = wfe.benchmark_window(idx_d, idx_c, str(days[0]), str(days[-1]))
    t0 = time.perf_counter()
    ctx = wfe.build_fold_execution_context(
        c_w50,
        fold_name=fn,
        index_dates=idx_d,
        raw_market_dir=args.raw_market_dir,
        status_db=args.status_db,
        st_policy="roster",
        corporate_actions=True,
        dividend_tax_policy=TAX_POLICY,
    )
    context_sec = time.perf_counter() - t0
    liq_map = _build_liq_map(panel_dir, days, 0.10, 2.0)

    def _liq_fn(day: _date) -> frozenset[str]:
        return liq_map.get(day, frozenset())

    return {
        "fold": fold,
        "fold_exps": fold_exps,
        "caches": {"w40": c_w40, "w50": c_w50},
        "days": days,
        "b_dec": b_dec,
        "b_act": b_act,
        "ctx": ctx,
        "liq_fn": _liq_fn,
        "context_sec": context_sec,
    }


def _arm_spec(key: str, setup: dict[str, Any]) -> tuple[dict[str, Any], str]:
    if key.startswith("base__"):
        gtag = key.split("__", 1)[1]
        cache_tag = "w40" if gtag.startswith("w40") else "w50"
        thr = 1000 if gtag.endswith("t1000") else 1200
        spec = {"name": key, "threshold": thr, "action_mode": "baseline"}
    else:
        parts = key.split("__")
        if len(parts) != 3:
            raise ValueError(f"unsupported arm key: {key!r}")
        sname, rname, gtag = parts
        cache_tag = "w40" if gtag.startswith("w40") else "w50"
        thr = 1000 if gtag.endswith("t1000") else 1200
        raw_m = setup["fold_exps"][rname][sname]
        emap = {_date.fromisoformat(d): float(v) for d, v in raw_m.items()}
        spec = {
            "name": key,
            "threshold": thr,
            "action_mode": "max_exposure",
            "exposure_lookup": emap,
        }
    return spec, cache_tag


def _run_one(key: str, setup: dict[str, Any], args: argparse.Namespace,
             profile: cProfile.Profile | None = None) -> tuple[dict[str, Any], float]:
    spec, cache_tag = _arm_spec(key, setup)
    t0 = time.perf_counter()
    if profile is not None:
        profile.enable()
    try:
        r = _run_arm_on_fold(
            cache=setup["caches"][cache_tag],
            context=setup["ctx"],
            dummy_pq=args.new_parquet,
            raw_market_dir=args.raw_market_dir,
            b_dec=setup["b_dec"],
            b_act=setup["b_act"],
            n_days=len(setup["days"]),
            liq_lookup=setup["liq_fn"],
            arm_spec=spec,
        )
    finally:
        if profile is not None:
            profile.disable()
    elapsed = time.perf_counter() - t0
    out = {
        "total_return": float(r["total_return"]),
        "annual": float(r["annual"]),
        "bench_cum": float(r["bench_cum"]),
        "excess": float(r["excess"]),
        "sharpe": float(r["sharpe"]),
        "mdd": float(r["mdd"]),
        "stale": int(r["stale"]),
        "turnover": float(r.get("turnover", float("nan"))),
        "avg_exposure": float(r.get("avg_exposure", 1.0)),
        "price_basis": str(r["price_basis"]),
        "pass": bool(r["pass"]),
    }
    return out, elapsed


def main() -> int:
    p = argparse.ArgumentParser(description="Fold-level backtest timing/parity benchmark")
    p.add_argument("--fold", default="F6")
    p.add_argument("--arm", action="append", default=None,
                   help="arm key (repeatable); ignored when --all-arms is set")
    p.add_argument("--all-arms", action="store_true")
    p.add_argument("--plan-a", action="store_true",
                   help="4 base grids + exp_min 3 ramps x 4 grids (16 arms)")
    p.add_argument("--plan-a-signal", default="exp_min")
    p.add_argument("--repeats", type=int, default=1,
                   help="number of warm repeats after the cold run per arm")
    p.add_argument("--profile", action="store_true")
    p.add_argument("--profile-out", default="")
    p.add_argument("--out", default="")
    p.add_argument("--dual-out-dir", default=DEFAULT_OUT_DIR)
    p.add_argument("--robust-root", default=DEFAULT_OUT_ROOT)
    p.add_argument("--panel-dir", default=DEFAULT_PANEL_DIR)
    p.add_argument("--raw-market-dir", default=DEFAULT_RAW_MARKET_DIR)
    p.add_argument("--status-db", default=DEFAULT_STATUS_DB)
    p.add_argument("--index-dir", default=DEFAULT_INDEX_DIR)
    p.add_argument("--new-parquet", default=DEFAULT_NEW_PARQUET)
    args = p.parse_args()

    fn = args.fold
    setup = _build_setup(args, fn)
    print(f"[bench] {fn} n_days={len(setup['days'])} context_build={setup['context_sec']:.2f}s "
          f"events={len(setup['ctx'].actions.events)}", flush=True)

    baseline_path = Path(args.dual_out_dir) / "folds" / f"{fn}.json"
    baseline = json.loads(baseline_path.read_text(encoding="utf-8")) if baseline_path.exists() else {}

    t_all = time.perf_counter()
    results: dict[str, dict[str, Any]] = {}
    timings: dict[str, list[float]] = {}

    if args.all_arms or args.plan_a:
        keys = _plan_a_arm_keys(args.plan_a_signal) if args.plan_a else _all_arm_keys()
        for i, key in enumerate(keys):
            out, elapsed = _run_one(key, setup, args)
            results[key] = out
            timings[key] = [elapsed]
            if i == 0 or (i + 1) % 20 == 0 or i + 1 == len(keys):
                print(f"[bench] {i + 1}/{len(keys)} {key} {elapsed:.2f}s", flush=True)
    else:
        if not args.arm:
            raise SystemExit("--arm is required unless --all-arms is set")
        for idx, key in enumerate(args.arm):
            out, cold = _run_one(key, setup, args)
            results[key] = out
            timings[key] = [cold]
            print(f"[bench] {key} cold={cold:.2f}s total_return={out['total_return']!r}", flush=True)
            for rep in range(max(args.repeats, 0)):
                profile = None
                if args.profile and idx == 0 and rep == 0:
                    profile = cProfile.Profile()
                out, warm = _run_one(key, setup, args, profile=profile)
                timings[key].append(warm)
                results[key] = out
                print(f"[bench] {key} warm{rep}={warm:.2f}s total_return={out['total_return']!r}",
                      flush=True)
                if profile is not None:
                    prof_out = args.profile_out or f"tmp/{fn}_warm.prof"
                    profile.dump_stats(prof_out)
                    pstats.Stats(profile).sort_stats("cumulative").print_stats(35)
                    print(f"[bench] profile saved to {prof_out}", flush=True)

    diffs: dict[str, float] = {}
    field_diffs: dict[str, float] = {}
    for key, out in results.items():
        if key not in baseline:
            continue
        diffs[key] = abs(float(out["total_return"]) - float(baseline[key]["total_return"]))
        for field, value in out.items():
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                base_value = baseline[key].get(field)
                if isinstance(base_value, (int, float)) and not isinstance(base_value, bool):
                    delta = abs(float(value) - float(base_value))
                    field_diffs[field] = max(field_diffs.get(field, 0.0), delta)
    max_diff = max(diffs.values()) if diffs else None
    field_max_diff = max(field_diffs.values()) if field_diffs else None
    elapsed_all = time.perf_counter() - t_all
    summary = {
        "fold": fn,
        "context_build_sec": round(setup["context_sec"], 3),
        "arms_sec": round(elapsed_all, 3),
        "n_arms": len(results),
        "timings_sec": {k: [round(x, 3) for x in v] for k, v in timings.items()},
        "max_diff_vs_fold_json": max_diff,
        "field_max_diffs": field_diffs,
        "field_max_diff_all": field_max_diff,
        "stale_sum": int(sum(int(v["stale"]) for v in results.values())),
        "n_compared": len(diffs),
        "results": results,
    }
    print(f"[bench] DONE arms={len(results)} arms_sec={elapsed_all:.2f}s "
          f"context_sec={setup['context_sec']:.2f}s max_diff={max_diff} "
          f"field_max_diff={field_max_diff} stale_sum={summary['stale_sum']} "
          f"compared={len(diffs)}", flush=True)
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"[bench] wrote {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
