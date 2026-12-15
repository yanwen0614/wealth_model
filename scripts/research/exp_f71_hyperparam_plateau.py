"""Hyperparameter & seed robustness plateau on real backtest-core for F71 + past_only_v1 XGBoost."""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

from scripts.research import walkforward_eval as wfe
from scripts.research.neighborhood_validation import (
    DEFAULT_BENCHMARK,
    DEFAULT_INDEX_DIR_POSIX,
    DEFAULT_INDEX_DIR_WIN,
    load_index,
    slice_window,
)
from scripts.research.walkforward_folds_v2 import FOLD_NAMES_V2, get_fold_v2_for_protocol

CACHE_PATH = Path("logs/f71_pastonly_cache_2019_2026.npz")
OUT_ROOT = Path("logs/exp_f71_hyperparam_plateau")

# Variants around baseline xgb_f71_exp (depth=6, seed=42, decay=None). The seed
# trio is the only requirement for seed_ens_3; the rest are optional plateau arms.
ALL_VARIANTS = [
    ("depth4_s42", 4, 42, None),
    ("depth6_s42", 6, 42, None),
    ("depth8_s42", 8, 42, None),
    ("depth6_s123", 6, 123, None),
    ("depth6_s2024", 6, 2024, None),
    ("depth6_decay547", 6, 42, 547.0),
    ("depth6_decay365", 6, 42, 365.0),
]
SEED_VARIANTS = ("depth6_s42", "depth6_s123", "depth6_s2024")


def _daily_centered_rank(values: np.ndarray, dates: np.ndarray) -> np.ndarray:
    df = pd.DataFrame({"date": dates, "val": values})
    ranks = df.groupby("date", sort=False)["val"].rank(pct=True, method="average") - 0.5
    return ranks.to_numpy(dtype=np.float32)


def _safe_label_mask(dates: np.ndarray, start_date: str, end_date: str, horizon_guard: int = 11) -> np.ndarray:
    s_dt = np.datetime64(start_date)
    e_dt = np.datetime64(end_date)
    in_win = (dates >= s_dt) & (dates <= e_dt)
    uniq = np.sort(np.unique(dates[in_win]))
    if len(uniq) <= horizon_guard:
        return np.zeros(len(dates), dtype=bool)
    cutoff = uniq[-horizon_guard]
    return in_win & (dates < cutoff)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument(
        "--variants", nargs="+", choices=[v[0] for v in ALL_VARIANTS],
        default=[v[0] for v in ALL_VARIANTS],
        help="Subset of variants to train; seed_ens_3 is built only if all three seeds are included.",
    )
    args = parser.parse_args()
    selected = set(args.variants)
    variants = [v for v in ALL_VARIANTS if v[0] in selected]
    build_ensemble = all(name in selected for name in SEED_VARIANTS)

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    cache = np.load(CACHE_PATH, allow_pickle=True)
    x_all = cache["x"]
    y_all = cache["y"]
    dates_all = cache["dates"]
    codes_all = cache["codes"]
    print(f"Loaded {len(y_all)} rows x {x_all.shape[1]} cols in {time.perf_counter()-t0:.1f}s", flush=True)

    preds_dir = OUT_ROOT / "preds"
    preds_dir.mkdir(parents=True, exist_ok=True)

    for fold_name in FOLD_NAMES_V2:
        fold = get_fold_v2_for_protocol(fold_name, "half_year")
        m_tr = _safe_label_mask(dates_all, "2019-10-01", fold.train_end) & np.isfinite(y_all)
        m_va = _safe_label_mask(dates_all, fold.val_start, fold.val_end) & np.isfinite(y_all)
        m_te = (dates_all >= np.datetime64(fold.test_start)) & (dates_all <= np.datetime64(fold.test_end))

        x_tr, d_tr, y_tr_raw = x_all[m_tr], dates_all[m_tr], y_all[m_tr]
        x_va, d_va, y_va_raw = x_all[m_va], dates_all[m_va], y_all[m_va]
        x_te, d_te, y_te_raw, c_te = x_all[m_te], dates_all[m_te], y_all[m_te], codes_all[m_te]

        y_tr_r = _daily_centered_rank(y_tr_raw, d_tr)
        y_va_r = _daily_centered_rank(y_va_raw, d_va)
        max_tr_date = d_tr.max()
        age_days = (max_tr_date - d_tr).astype("timedelta64[D]").astype(np.float32)

        for vname, depth, seed, half_life in variants:
            out_npz = preds_dir / vname / f"{fold_name}.npz"
            if out_npz.exists():
                continue
            out_npz.parent.mkdir(parents=True, exist_ok=True)
            w = np.power(0.5, age_days / half_life).astype(np.float32) if half_life is not None else None
            mdl = xgb.XGBRegressor(
                n_estimators=700, learning_rate=0.04, max_depth=depth,
                subsample=0.8, colsample_bytree=0.8, reg_lambda=15.0, min_child_weight=50,
                tree_method="hist", device="cuda", early_stopping_rounds=40,
                random_state=seed, n_jobs=4,
            )
            mdl.fit(x_tr, y_tr_r, sample_weight=w, eval_set=[(x_va, y_va_r)], verbose=False)
            pred = mdl.predict(x_te).astype(np.float64)
            r_pred = _daily_centered_rank(pred, d_te).astype(np.float64) * 0.05
            np.savez(out_npz, exp_ret=r_pred, true_ret=y_te_raw.astype(np.float64), dates=d_te, codes=c_te)

        # Also build 3-seed ensemble (42, 123, 2024)
        ens_npz = preds_dir / "seed_ens_3" / f"{fold_name}.npz"
        if build_ensemble and not ens_npz.exists():
            ens_npz.parent.mkdir(parents=True, exist_ok=True)
            s42 = np.load(preds_dir / "depth6_s42" / f"{fold_name}.npz")["exp_ret"]
            s123 = np.load(preds_dir / "depth6_s123" / f"{fold_name}.npz")["exp_ret"]
            s2024 = np.load(preds_dir / "depth6_s2024" / f"{fold_name}.npz")["exp_ret"]
            r_ens = _daily_centered_rank(s42 + s123 + s2024, d_te).astype(np.float64) * 0.05
            np.savez(ens_npz, exp_ret=r_ens, true_ret=y_te_raw.astype(np.float64), dates=d_te, codes=c_te)

        trained = f"{len(variants)} XGB variant(s)" + (" + seed_ens_3" if build_ensemble else "")
        print(f"[{fold_name}] trained {trained}", flush=True)

    all_vnames = [v[0] for v in variants] + (["seed_ens_3"] if build_ensemble else [])
    bt_dir = OUT_ROOT / "fold_bt"
    bt_dir.mkdir(parents=True, exist_ok=True)

    def _bt_fold(fold_name: str) -> tuple[str, dict]:
        bt_file = bt_dir / f"{fold_name}.json"
        if bt_file.exists():
            return fold_name, json.loads(bt_file.read_text(encoding="utf-8"))
        fold = get_fold_v2_for_protocol(fold_name, "half_year")
        first_d = np.load(preds_dir / all_vnames[0] / f"{fold_name}.npz", allow_pickle=True)
        base_cache, days = slice_window({k: first_d[k] for k in ("exp_ret", "true_ret", "dates", "codes")}, fold.test_start, fold.test_end)
        index_dir = DEFAULT_INDEX_DIR_WIN if sys.platform == "win32" else DEFAULT_INDEX_DIR_POSIX
        index_dates, index_close = load_index(index_dir, DEFAULT_BENCHMARK)
        actual_lo, actual_hi = str(days[0]), str(days[-1])
        bench_declared = wfe.benchmark_window(index_dates, index_close, fold.test_start, fold.test_end)
        bench_actual = wfe.benchmark_window(index_dates, index_close, actual_lo, actual_hi)
        periods = int(len(days)) - 1
        ctx = wfe.build_fold_execution_context(
            base_cache, fold_name=fold_name, index_dates=index_dates,
            raw_market_dir=wfe.DEFAULT_RAW_MARKET_DIR, status_db=wfe.DEFAULT_STATUS_DB,
            st_policy="roster", corporate_actions=True, dividend_tax_policy=wfe.DEFAULT_DIVIDEND_TAX_POLICY,
        )
        res = {}
        for vname in all_vnames:
            d = np.load(preds_dir / vname / f"{fold_name}.npz", allow_pickle=True)
            cache_v, _ = slice_window({k: d[k] for k in ("exp_ret", "true_ret", "dates", "codes")}, fold.test_start, fold.test_end)
            res[vname] = {}
            for cfg_name, params in (("thr600", {"target_size": 100, "sell_buffer": 500}), ("thr800", {"target_size": 100, "sell_buffer": 700})):
                outcome = wfe._run_fold_backtest(
                    cache_v, parquet=wfe.DEFAULT_PARQUET, mode="target", context=ctx,
                    raw_market_dir=wfe.DEFAULT_RAW_MARKET_DIR, fee_mode="historical", **params,
                )
                row = wfe._record(
                    dict(outcome.account_evaluation), benchmark_declared=bench_declared,
                    benchmark_actual=bench_actual, periods=periods,
                    semantics=outcome.account_semantics, end_state=outcome.end_state, **params,
                )
                res[vname][cfg_name] = {
                    "annual": float(row["annual"]),
                    "excess": float(row["excess"]),
                    "sharpe": float(row["sharpe"]),
                    "mdd": float(row["max_drawdown"]),
                    "stale": int(row.get("stale_mark_count", 0)),
                    "pass": bool(row["annual"] >= 0 and row["excess"] > 0),
                }
        bt_file.write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(f"  [BT] {fold_name} done", flush=True)
        return fold_name, res

    bt_all = {}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for f, r in pool.map(_bt_fold, FOLD_NAMES_V2):
            bt_all[f] = r

    (OUT_ROOT / "summary_hyperparam_plateau.json").write_text(json.dumps(bt_all, indent=2), encoding="utf-8")
    print("\n=== F71 XGBOOST HYPERPARAMETER & SEED PLATEAU (REAL BACKTEST-CORE) ===")
    for cfg in ("thr600", "thr800"):
        print(f"\n--- {cfg} ---")
        for vname in all_vnames:
            rows = [bt_all[f][vname][cfg] for f in FOLD_NAMES_V2]
            passes = sum(1 for r in rows if r["pass"])
            pos_exc = sum(1 for r in rows if r["excess"] > 0)
            anns = [r["annual"] for r in rows]
            excs = [r["excess"] for r in rows]
            mdds = [r["mdd"] for r in rows]
            st = sum(r["stale"] for r in rows)
            print(f"  {vname:16s}: {passes:2d}/10 pass | pos_exc={pos_exc:2d}/10 | "
                  f"med_ann={np.median(anns)*100:+6.2f}% | med_exc={np.median(excs)*100:+6.2f}pp | "
                  f"med_mdd={np.median(mdds)*100:5.2f}% | stale={st}")


if __name__ == "__main__":
    main()
