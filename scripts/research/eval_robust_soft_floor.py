"""Compare smooth Tier-2E exposure floors (100% -> 50% -> 30% -> 20% -> 0%) on B4060_robust.

Zero retraining: reuses saved 10-seed fixed-tree predictions (``exp_fix100`` +
``hy_fix60``) from ``logs/b4060_robust_20261226/raw_preds/`` and strictly causal
``<= val_end`` quantiles from ``logs/research_cache_20261226/tier2e_preds.json``.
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
    DEFAULT_TIER2E_PREDS,
    SEEDS_10,
    TAX_POLICY,
    _blend_rank_score,
    _build_liq_map,
    _load_seed_preds,
)
from scripts.research.walkforward_folds_v2 import FOLD_NAMES_V2


def _make_ramp_map(
    dates_l: list[_date],
    preds: np.ndarray,
    lo: float,
    hi: float,
    floor: float,
) -> dict[_date, float]:
    out: dict[_date, float] = {}
    for d, p in zip(dates_l, preds, strict=True):
        if hi <= lo:
            val = floor if p >= hi else 1.0
        elif p <= lo:
            val = 1.0
        elif p >= hi:
            val = floor
        else:
            val = 1.0 - (1.0 - floor) * ((p - lo) / (hi - lo))
        out[d] = float(val)
    return out


def _fold_worker(args: tuple[Any, ...]) -> tuple[str, dict[str, dict[str, Any]]]:
    fn, out_root_s, panel_dir_s, t2e_path_s, raw_dir, status_db, index_dir, dummy_pq = args
    out_root = Path(out_root_s)
    panel_dir = Path(panel_dir_s)
    fold = _get_fold(fn, "expanding")
    fi = np.load(out_root / "fold_index" / f"{fn}.npz", allow_pickle=True)
    d_te, c_te, y_te = fi["dates"], fi["codes"], fi["true_ret"]

    p_exp = _load_seed_preds(out_root, "exp_fix100", fn, SEEDS_10)
    p_hy = _load_seed_preds(out_root, "hy_fix60", fn, SEEDS_10)
    sc_w40 = _blend_rank_score(p_exp, p_hy, d_te, 0.40)
    sc_w50 = _blend_rank_score(p_exp, p_hy, d_te, 0.50)

    c_w40, days = slice_window({"exp_ret": sc_w40, "true_ret": y_te, "dates": d_te, "codes": c_te}, fold.test_start, fold.test_end)
    c_w50, _ = slice_window({"exp_ret": sc_w50, "true_ret": y_te, "dates": d_te, "codes": c_te}, fold.test_start, fold.test_end)

    idx_d, idx_c = load_index(index_dir, DEFAULT_BENCHMARK)
    b_dec = wfe.benchmark_window(idx_d, idx_c, fold.test_start, fold.test_end)
    b_act = wfe.benchmark_window(idx_d, idx_c, str(days[0]), str(days[-1]))
    ctx = wfe.build_fold_execution_context(
        c_w50, fold_name=fn, index_dates=idx_d, raw_market_dir=raw_dir,
        status_db=status_db, st_policy="roster", corporate_actions=True,
        dividend_tax_policy=TAX_POLICY,
    )
    liq_map = _build_liq_map(panel_dir, days, 0.10, 2.0)

    def _liq_fn(day: _date) -> frozenset[str]:
        return liq_map.get(day, frozenset())

    t2e_all = json.loads(Path(t2e_path_s).read_text(encoding="utf-8"))
    results: dict[str, dict[str, Any]] = {}

    def _run(name: str, cache: dict[str, Any], thr: int, am: str, emap: dict[_date, float] | None) -> None:
        spec: dict[str, Any] = {"name": name, "threshold": thr, "action_mode": am}
        if emap is not None:
            spec["exposure_lookup"] = emap
        r = _run_arm_on_fold(
            cache=cache, context=ctx, dummy_pq=dummy_pq, raw_market_dir=raw_dir,
            b_dec=b_dec, b_act=b_act, n_days=len(days), liq_lookup=_liq_fn, arm_spec=spec,
        )
        results[name] = {
            "total_return": float(r["total_return"]),
            "annual": float(r["annual"]),
            "bench_cum": float(b_dec["cumulative"]),
            "excess": float(r["excess"]),
            "sharpe": float(r["sharpe"]),
            "mdd": float(r["mdd"]),
            "stale": int(r["stale"]),
            "price_basis": str(r["price_basis"]),
            "avg_exposure": float(r.get("avg_exposure", 1.0)),
            "pass": bool(r["pass"]),
        }

    # Test both w_exp=0.40 and 0.50, both thr=1000 and 1200, across full floor ladder down to 0%!
    for wtag, cache in (("w40", c_w40), ("w50", c_w50)):
        for thr in (1000, 1200):
            _run(f"base_{wtag}_t{thr}", cache, thr, "baseline", None)

    for mtag, mkey in (("style", "cash_rank__P_style_idx__xgb5"), ("all5", "cash_rank__P_ALL_5__xgb5")):
        fp = t2e_all[mkey]["folds"][fn]
        dates_l = [_date.fromisoformat(s) for s in fp["dates"]]
        preds = np.asarray(fp["pred"], dtype=np.float64)
        q20, q40, q80, q90 = float(fp["q20"]), float(fp["q40"]), float(fp["q80"]), float(fp["q90"])
        q60 = 0.5 * (q40 + q80)
        ramps = [
            ("q20_q90_f50", q20, q90, 0.50),
            ("q20_q90_f30", q20, q90, 0.30),
            ("q20_q90_f20", q20, q90, 0.20),
            ("q20_q90_f00", q20, q90, 0.00),
            ("q40_q90_f30", q40, q90, 0.30),
            ("q40_q90_f00", q40, q90, 0.00),
            ("q60_q90_f00", q60, q90, 0.00),
        ]
        # Primary focus: f100_f60 w50 & w40, both t1000 & t1200
        for rname, lo, hi, fl in ramps:
            emap = _make_ramp_map(dates_l, preds, lo, hi, fl)
            for wtag, cache in (("w40", c_w40), ("w50", c_w50)):
                for thr in (1000, 1200):
                    _run(f"{mtag}_{rname}_{wtag}_t{thr}", cache, thr, "max_exposure", emap)
    return fn, results


def _summarize(arm_rows: dict[str, dict[str, Any]]) -> dict[str, Any]:
    rows = [arm_rows[f] for f in FOLD_NAMES_V2]
    return {
        "pass": int(sum(r["pass"] for r in rows)),
        "pos_exc": int(sum(r["excess"] > 0 for r in rows)),
        "med_ann": float(np.median([r["annual"] for r in rows])),
        "med_exc": float(np.median([r["excess"] for r in rows])),
        "med_mdd": float(np.median([r["mdd"] for r in rows])),
        "med_sharpe": float(np.median([r["sharpe"] for r in rows])),
        "avg_exp": float(np.mean([r["avg_exposure"] for r in rows])),
        "stale": int(sum(r["stale"] for r in rows)),
        "pass_map": "".join("P" if r["pass"] else "." for r in rows),
        "F11": round(arm_rows["F11"]["total_return"] * 100, 2),
        "F12": round(arm_rows["F12"]["total_return"] * 100, 2),
        "F13_POST": round(arm_rows["F13_POST"]["total_return"] * 100, 2),
        "OOD_1M": round(arm_rows["OOD_1M"]["total_return"] * 100, 2),
    }


def main() -> int:
    p = argparse.ArgumentParser(description="Smooth exposure floor ladder (50% -> 0%) on B4060_robust f100_f60")
    p.add_argument("--out-root", default=DEFAULT_OUT_ROOT)
    p.add_argument("--panel-dir", default=DEFAULT_PANEL_DIR)
    p.add_argument("--tier2e-preds", default=DEFAULT_TIER2E_PREDS)
    p.add_argument("--raw-market-dir", default=DEFAULT_RAW_MARKET_DIR)
    p.add_argument("--status-db", default=DEFAULT_STATUS_DB)
    p.add_argument("--index-dir", default=DEFAULT_INDEX_DIR)
    p.add_argument("--new-parquet", default=DEFAULT_NEW_PARQUET)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()

    t0 = time.perf_counter()
    tasks = [
        (fn, args.out_root, args.panel_dir, args.tier2e_preds,
         args.raw_market_dir, args.status_db, args.index_dir, args.new_parquet)
        for fn in ALL_FOLDS
    ]
    by_fold: dict[str, dict[str, dict[str, Any]]] = {}
    with ProcessPoolExecutor(max_workers=min(args.workers, len(tasks))) as pool:
        for fut in as_completed([pool.submit(_fold_worker, t) for t in tasks]):
            fn, res = fut.result()
            by_fold[fn] = res
            print(f"[floor] {fn:9s} done ({len(res)} evals)", flush=True)

    keys = sorted(by_fold[FOLD_NAMES_V2[0]].keys())
    by_arm = {k: {fn: by_fold[fn][k] for fn in ALL_FOLDS} for k in keys}
    summaries = {k: _summarize(by_arm[k]) for k in keys}
    out_path = Path(args.out_root) / "soft_floor_ladder.json"
    out_path.write_text(json.dumps({"summaries": summaries, "by_arm": by_arm}, indent=2), encoding="utf-8")
    print(f"\n[floor] Done in {time.perf_counter()-t0:.1f}s -> {out_path}", flush=True)
    for k in keys:
        s = summaries[k]
        print(
            f"  {k:32s} {s['pass']:2d}/10 {s['pass_map']} pe={s['pos_exc']:2d} "
            f"ann={s['med_ann']*100:+5.1f}% exc={s['med_exc']*100:+5.1f}pp "
            f"mdd={s['med_mdd']*100:4.1f}% sh={s['med_sharpe']:+.2f} exp={s['avg_exp']*100:4.1f}% "
            f"F11={s['F11']:+5.1f} F12={s['F12']:+5.1f} F13={s['F13_POST']:+5.1f} OOD={s['OOD_1M']:+5.1f}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
