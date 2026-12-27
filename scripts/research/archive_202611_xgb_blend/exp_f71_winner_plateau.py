"""Pure F71 + past_only_v1 winner: broad parameter plateau on real backtest-core.

Covers, on `F1..F10` (v2 half_year) plus post-v2 `F11..F12` dev windows:
  * exit-threshold plateau `thr in 400..1200`
  * `target_size` plateau at `thr=800`
  * small-weight XGB+CNN simplex (1.00/0.00 .. 0.80/0.20)
  * execution/risk/tax stress: fixed_nav, stop_05_10 / stop_08_15 / stop_10_20,
    board_cap 3 / 2, 20% cash-dividend tax stress

All signals are 100% pure F71 (zero financial features) built with `past_only_v1`
membership. The XGB winner is read from `logs/exp_f71_hyperparam_plateau/preds/`
(seed_ens_3 by default); the F71 CNN is read from
`logs/walkforward_v2_halfyear_f71_pastonly_fc/`.

Every fold result is cached to `logs/exp_f71_winner_plateau/fold_bt/{fold}.json`
and reused on re-run, so the script is idempotent and resumable.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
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
from scripts.research.walkforward_folds import Fold
from scripts.research.walkforward_folds_v2 import FOLD_NAMES_V2, get_fold_v2_for_protocol

CACHE_PATH = Path("logs/f71_pastonly_cache_2019_2026.npz")
HP_ROOT = Path("logs/exp_f71_hyperparam_plateau/preds")
CNN_FC_ROOT = Path("logs/walkforward_v2_halfyear_f71_pastonly_fc")
OUT_ROOT = Path("logs/exp_f71_winner_plateau")

POST_V2_FOLDS = {
    "F11": Fold("F11", "2019-10-01", "2025-03-31", "2025-04-01", "2025-09-30", "2025-10-01", "2026-03-31"),
    "F12": Fold("F12", "2019-10-01", "2025-09-30", "2025-10-01", "2026-03-31", "2026-04-01", "2026-09-30"),
}

THRESHOLDS = (400, 500, 600, 700, 750, 790, 795, 798, 800, 802, 805, 810, 850, 900, 1000, 1100, 1200)
TARGET_SIZES = (30, 50, 80, 100, 120, 150, 200)
WEIGHTS = ((1.00, 0.00), (0.95, 0.05), (0.90, 0.10), (0.85, 0.15), (0.80, 0.20))


def _daily_centered_rank(values: np.ndarray, dates: np.ndarray) -> np.ndarray:
    df = pd.DataFrame({"date": dates, "val": values})
    ranks = df.groupby("date", sort=False)["val"].rank(pct=True, method="average") - 0.5
    return ranks.to_numpy(dtype=np.float64)


def _safe_label_mask(dates: np.ndarray, start_date: str, end_date: str, horizon_guard: int = 11) -> np.ndarray:
    s_dt = np.datetime64(start_date)
    e_dt = np.datetime64(end_date)
    in_win = (dates >= s_dt) & (dates <= e_dt)
    uniq = np.sort(np.unique(dates[in_win]))
    if len(uniq) <= horizon_guard:
        return np.zeros(len(dates), dtype=bool)
    cutoff = uniq[-horizon_guard]
    return in_win & (dates < cutoff)


def _train_seed_ens_for_post_v2(fold_name: str) -> Path:
    """Train the 3-seed depth-6 F71 XGB ensemble for an F11/F12 dev window."""
    out_npz = OUT_ROOT / "post_v2_preds" / f"{fold_name}.npz"
    if out_npz.exists():
        return out_npz
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    fold = POST_V2_FOLDS[fold_name]
    cache = np.load(CACHE_PATH, allow_pickle=True)
    x_all, y_all = cache["x"], cache["y"]
    dates_all, codes_all = cache["dates"], cache["codes"]

    m_tr = _safe_label_mask(dates_all, "2019-10-01", fold.train_end) & np.isfinite(y_all)
    m_va = _safe_label_mask(dates_all, fold.val_start, fold.val_end) & np.isfinite(y_all)
    m_te = (dates_all >= np.datetime64(fold.test_start)) & (dates_all <= np.datetime64(fold.test_end))

    x_tr, d_tr = x_all[m_tr], dates_all[m_tr]
    x_va, d_va, y_va_raw = x_all[m_va], dates_all[m_va], y_all[m_va]
    x_te, d_te, y_te_raw, c_te = x_all[m_te], dates_all[m_te], y_all[m_te], codes_all[m_te]

    y_tr_r = _daily_centered_rank(y_all[m_tr], d_tr)
    y_va_r = _daily_centered_rank(y_va_raw, d_va)

    scores = []
    for seed in (42, 123, 2024):
        mdl = xgb.XGBRegressor(
            n_estimators=700, learning_rate=0.04, max_depth=6,
            subsample=0.8, colsample_bytree=0.8, reg_lambda=15.0, min_child_weight=50,
            tree_method="hist", device="cuda", early_stopping_rounds=40,
            random_state=seed, n_jobs=4,
        )
        mdl.fit(x_tr, y_tr_r, eval_set=[(x_va, y_va_r)], verbose=False)
        scores.append(mdl.predict(x_te).astype(np.float64))
    r_ens = _daily_centered_rank(np.sum(scores, axis=0), d_te).astype(np.float64) * 0.05
    np.savez(out_npz, exp_ret=r_ens, true_ret=y_te_raw.astype(np.float64), dates=d_te, codes=c_te)
    return out_npz


def _load_winner(fold_name: str, winner: str) -> dict:
    if fold_name in FOLD_NAMES_V2:
        d = np.load(HP_ROOT / winner / f"{fold_name}.npz", allow_pickle=True)
    else:
        d = np.load(_train_seed_ens_for_post_v2(fold_name), allow_pickle=True)
    return {k: d[k] for k in ("exp_ret", "true_ret", "dates", "codes")}


def _eval_fold(fold_name: str, winner: str) -> tuple[str, dict]:
    bt_file = OUT_ROOT / "fold_bt" / f"{fold_name}.json"
    if bt_file.exists():
        return fold_name, json.loads(bt_file.read_text(encoding="utf-8"))

    ft0 = time.perf_counter()
    fold = POST_V2_FOLDS[fold_name] if fold_name in POST_V2_FOLDS else get_fold_v2_for_protocol(fold_name, "half_year")

    xgb_d = _load_winner(fold_name, winner)
    df_x = pd.DataFrame({
        "date": xgb_d["dates"], "code": xgb_d["codes"].astype(str),
        "xgb": xgb_d["exp_ret"], "y": xgb_d["true_ret"]})

    # CNN is only available for the v2 half_year folds (F1..F10) *and* only when
    # its predictions were produced. Pure-F71 threshold/target/stress configs do
    # not need CNN; degrade to XGB-only instead of failing on a missing file.
    cnn_preds = CNN_FC_ROOT / fold_name / "preds.npz"
    has_cnn = fold_name in FOLD_NAMES_V2 and cnn_preds.exists()
    if has_cnn:
        cnn_d = np.load(cnn_preds, allow_pickle=True)
        df_c = pd.DataFrame({
            "date": cnn_d["dates"], "code": cnn_d["codes"].astype(str), "cnn": cnn_d["exp_ret"]})
        m = df_x.merge(df_c, on=["date", "code"], how="inner")
    else:
        m = df_x

    dates = m["date"].to_numpy()
    codes = m["code"].to_numpy(dtype="<U9")
    y_true = m["y"].to_numpy(dtype=np.float64)
    rx = _daily_centered_rank(m["xgb"].to_numpy(dtype=np.float64), dates)
    rc = _daily_centered_rank(m["cnn"].to_numpy(dtype=np.float64), dates) if has_cnn else None

    def _mk(score: np.ndarray) -> tuple[dict, np.ndarray]:
        return slice_window(
            {"exp_ret": score, "true_ret": y_true, "dates": dates, "codes": codes},
            fold.test_start, fold.test_end)

    base_cache, days = _mk(rx * 0.05)
    index_dir = DEFAULT_INDEX_DIR_WIN if sys.platform == "win32" else DEFAULT_INDEX_DIR_POSIX
    index_dates, index_close = load_index(index_dir, DEFAULT_BENCHMARK)
    actual_lo, actual_hi = str(days[0]), str(days[-1])
    bench_declared = wfe.benchmark_window(index_dates, index_close, fold.test_start, fold.test_end)
    bench_actual = wfe.benchmark_window(index_dates, index_close, actual_lo, actual_hi)
    periods = int(len(days)) - 1

    ctx_pretax = wfe.build_fold_execution_context(
        base_cache, fold_name=fold_name, index_dates=index_dates,
        raw_market_dir=wfe.DEFAULT_RAW_MARKET_DIR, status_db=wfe.DEFAULT_STATUS_DB,
        st_policy="roster", corporate_actions=True, dividend_tax_policy=wfe.DEFAULT_DIVIDEND_TAX_POLICY,
    )
    ctx_tax = wfe.build_fold_execution_context(
        base_cache, fold_name=fold_name, index_dates=index_dates,
        raw_market_dir=wfe.DEFAULT_RAW_MARKET_DIR, status_db=wfe.DEFAULT_STATUS_DB,
        st_policy="roster", corporate_actions=True, dividend_tax_policy="cash_dividend_20pct_stress",
    )

    def _run(cache: dict, ctx: wfe.FoldExecutionContext | None, **params) -> dict:
        price_basis = "raw"
        try:
            outcome = wfe._run_fold_backtest(
                cache, parquet=wfe.DEFAULT_PARQUET, mode="target", context=ctx,
                raw_market_dir=wfe.DEFAULT_RAW_MARKET_DIR, fee_mode="historical", **params)
        except ValueError as exc:
            if "valid range" not in str(exc):
                raise
            price_basis = "adjusted_fallback"
            outcome = wfe._run_fold_backtest(
                cache, parquet=wfe.DEFAULT_PARQUET, mode="target", context=None,
                raw_market_dir=wfe.DEFAULT_RAW_MARKET_DIR, fee_mode="historical", **params)
        row = wfe._record(
            dict(outcome.account_evaluation), benchmark_declared=bench_declared,
            benchmark_actual=bench_actual, periods=periods,
            semantics=outcome.account_semantics, end_state=outcome.end_state, **params)
        return {
            "annual": float(row["annual"]),
            "total_return": float(row["total_return"]),
            "excess": float(row["excess"]),
            "sharpe": float(row["sharpe"]),
            "mdd": float(row["max_drawdown"]),
            "turnover": float(row["turnover"]),
            "stale": int(row.get("stale_mark_count", 0)),
            "price_basis": price_basis,
            "pass": bool(row["annual"] >= 0 and row["excess"] > 0),
        }

    out: dict[str, dict] = {}

    # 1. Exit-threshold plateau (target_size=100, sell_buffer=thr-100)
    for thr in THRESHOLDS:
        out[f"thr{thr}"] = _run(base_cache, ctx_pretax, target_size=100, sell_buffer=thr - 100)

    # 2. target_size plateau at thr=800
    for ts in TARGET_SIZES:
        out[f"ts{ts}_thr800"] = _run(base_cache, ctx_pretax, target_size=ts, sell_buffer=800 - ts)

    # 3. Small-weight XGB+CNN simplex at thr=800 (skip on post-v2 folds)
    if has_cnn:
        for wx, wc in WEIGHTS:
            score = (wx * rx + wc * rc) * 0.05
            cache_w, _ = _mk(score)
            out[f"w_{int(wx*100)}_{int(wc*100)}"] = _run(cache_w, ctx_pretax, target_size=100, sell_buffer=700)

    # 4. Execution / risk / tax stress at thr=800
    out["thr800_fixed_nav"] = _run(base_cache, ctx_pretax, target_size=100, sell_buffer=700, buy_budget_denominator="fixed_nav")
    out["thr800_stop05_10"] = _run(base_cache, ctx_pretax, target_size=100, sell_buffer=700, stop_half=0.05, stop_full=0.10)
    out["thr800_stop08_15"] = _run(base_cache, ctx_pretax, target_size=100, sell_buffer=700, stop_half=0.08, stop_full=0.15)
    out["thr800_stop10_20"] = _run(base_cache, ctx_pretax, target_size=100, sell_buffer=700, stop_half=0.10, stop_full=0.20)
    out["thr800_board_cap3"] = _run(base_cache, ctx_pretax, target_size=100, sell_buffer=700, board_cap=3)
    out["thr800_board_cap2"] = _run(base_cache, ctx_pretax, target_size=100, sell_buffer=700, board_cap=2)
    out["thr800_tax20"] = _run(base_cache, ctx_tax, target_size=100, sell_buffer=700)

    bt_file.parent.mkdir(parents=True, exist_ok=True)
    bt_file.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"  [BT] {fold_name} ({len(out)} configs) in {time.perf_counter()-ft0:.1f}s", flush=True)
    return fold_name, out


def _summarize(results: dict[str, dict], folds: list[str], label: str) -> None:
    cfg_names = list(results[folds[0]].keys())
    print(f"\n=== {label} ===")
    print("config             | pass  | pos_exc | med_ann | med_exc  | med_mdd | mean_sharpe | stale | basis")
    for name in cfg_names:
        rows = [results[f][name] for f in folds if name in results[f]]
        if len(rows) != len(folds):
            continue
        passes = sum(1 for r in rows if r["pass"])
        pos_exc = sum(1 for r in rows if r["excess"] > 0)
        anns = [r["annual"] for r in rows]
        excs = [r["excess"] for r in rows]
        mdds = [r["mdd"] for r in rows]
        shps = [r["sharpe"] for r in rows]
        st = sum(r["stale"] for r in rows)
        bases = sorted({r["price_basis"] for r in rows})
        print(f"{name:18s} | {passes:2d}/{len(folds)} | {pos_exc:2d}/{len(folds)}   | "
              f"{np.median(anns)*100:+6.2f}% | {np.median(excs)*100:+6.2f}pp | "
              f"{np.median(mdds)*100:6.2f}% | {np.mean(shps):+10.2f} | {st:5d} | {'/'.join(bases)}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--winner", choices=("seed_ens_3", "depth6_s42", "depth6_s123", "depth6_s2024"),
                        default="seed_ens_3")
    parser.add_argument("--folds", nargs="+", default=None,
                        help="Subset of folds, e.g. F1 F11 (default: F1..F10 then F11 F12)")
    args = parser.parse_args()

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    all_folds = args.folds or (list(FOLD_NAMES_V2) + ["F11", "F12"])

    results: dict[str, dict] = {}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(_eval_fold, f, args.winner) for f in all_folds]
        for fut in as_completed(futs):
            f, res = fut.result()
            results[f] = res

    out_file = OUT_ROOT / f"summary_{args.winner}.json"
    out_file.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nWinner={args.winner} finished {len(results)} folds in {time.perf_counter()-t0:.1f}s -> {out_file}")

    v2 = [f for f in FOLD_NAMES_V2 if f in results]
    if v2:
        _summarize(results, v2, f"F1-F10 plateau (winner={args.winner})")
    for pf in ("F11", "F12"):
        if pf in results:
            _summarize(results, [pf], f"{pf} post-v2 dev")


if __name__ == "__main__":
    main()
