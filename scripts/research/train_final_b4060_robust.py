"""Train and export the final B4060_robust full-history model bundle (<= 2026-12-18).

Saves reusable booster artifacts (no retraining needed for daily shadow inference):
  - ``exp_fix100/s<seed>.ubj`` : 10 GPU XGBoost boosters (``depth in {5, 6}``,
                                 ``mcw=150``, ``reg_lambda=30``, ``lr=0.04``,
                                 fixed 100 rounds) on ``2015-07-01 .. cutoff``
                                 strictly purged by ``guard=11`` trading days.
  - ``hy_fix60/s<seed>.ubj``   : 10 GPU XGBoost boosters (``depth in {5, 6}``,
                                 ``mcw=150``, ``reg_lambda=30``, ``lr=0.03``,
                                 fixed 60 rounds, ``colsample=0.6``) on the
                                 latest 6 calendar months ending ``cutoff``
                                 (strictly purged by ``guard=11``).
  - ``cash_rank_style_xgb5/s<seed>.ubj`` : 5 CPU ``XGBRegressor`` boosters
                                 (``max_depth=2``, ``n_estimators=60``,
                                 ``lr=0.05``, ``reg_lambda=20``, ``mcw=20``)
                                 trained on ``Tier 2E`` ``P_style_idx`` (46 cols)
                                 predicting reverse-repo ``cash_rank_t``.
  - ``manifest.json``          : feature names, training bounds, SHA-256 digests,
                                 fitted ``cash_rank`` quantiles, exposure policy,
                                 liquidity/price filter, and honest gate status.

Immediately reloads every booster from disk and runs a diagnostic inference
check on the latest trading date (default ``2026-12-18``).
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb

from scripts.research.eval_cash_policy_tier2e import FEATURE_SETS
from scripts.research.walkforward_b4060_robust import (
    DEFAULT_PANEL_DIR,
    GUARD_DAYS,
    SEEDS_10,
    _daily_centered_rank,
    _load_170_contiguous,
    _safe_bounds,
)
from scripts.research.walkforward_folds import half_year_train_start

DEFAULT_TIER2E_PANEL = "logs/research_cache_20261226/tier2e_panel.parquet"
DEFAULT_OUT_DIR = "logs/final_model_b4060_robust_20261226"
CASH_SEEDS_5: tuple[int, ...] = (42, 123, 2024, 7, 99)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _depth_for(idx: int) -> int:
    return 5 if idx % 2 == 0 else 6


def _train_stock_group(
    panel_dir: Path,
    dates: np.ndarray,
    ok_all: np.ndarray,
    y_rank_all: np.ndarray,
    *,
    train_start: str,
    train_end: str,
    out_dir: Path,
    group_name: str,
    lr: float,
    num_round: int,
    colsample: float,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    tr_a, tr_b = _safe_bounds(dates, train_start, train_end, GUARD_DAYS)
    m_tr = ok_all[tr_a:tr_b]
    x_tr = _load_170_contiguous(panel_dir, tr_a, tr_b, m_tr)
    y_tr = y_rank_all[tr_a:tr_b][m_tr]
    dtr = xgb.QuantileDMatrix(x_tr, label=y_tr, max_bin=128)
    n_rows = int(len(y_tr))
    eff_start = str(dates[tr_a + int(np.flatnonzero(m_tr)[0])])
    eff_end = str(dates[tr_a + int(np.flatnonzero(m_tr)[-1])])
    del x_tr, y_tr

    grp_dir = out_dir / group_name
    grp_dir.mkdir(parents=True, exist_ok=True)
    files: dict[str, str] = {}
    for idx, s in enumerate(SEEDS_10):
        params: dict[str, Any] = {
            "objective": "reg:squarederror",
            "eval_metric": "rmse",
            "tree_method": "hist",
            "device": "cuda",
            "max_bin": 128,
            "learning_rate": lr,
            "max_depth": _depth_for(idx),
            "subsample": 0.8,
            "colsample_bytree": colsample,
            "reg_lambda": 30.0,
            "min_child_weight": 150.0,
            "seed": s,
        }
        bst = xgb.train(params, dtr, num_boost_round=num_round, verbose_eval=False)
        mp = grp_dir / f"s{s}.ubj"
        bst.save_model(str(mp))
        files[mp.relative_to(out_dir).as_posix()] = _sha256(mp)
        del bst
    del dtr
    gc.collect()
    elapsed = time.perf_counter() - t0
    print(
        f"[final] {group_name}: rows={n_rows:,} ({eff_start}..{eff_end}), "
        f"{len(SEEDS_10)} boosters saved ({elapsed:.1f}s)",
        flush=True,
    )
    return {
        "train_start_req": train_start,
        "train_end_req": train_end,
        "effective_label_start": eff_start,
        "effective_label_end": eff_end,
        "n_rows": n_rows,
        "lr": lr,
        "num_round": num_round,
        "colsample_bytree": colsample,
        "min_child_weight": 150.0,
        "reg_lambda": 30.0,
        "max_bin": 128,
        "seeds": list(SEEDS_10),
        "depths": [_depth_for(i) for i in range(len(SEEDS_10))],
        "elapsed_sec": round(elapsed, 2),
        "files_sha256": files,
    }


def _train_cash_rank_style(
    t2e_panel_path: Path,
    cutoff: str,
    out_dir: Path,
) -> dict[str, Any]:
    df = pd.read_parquet(t2e_panel_path).sort_values("date").reset_index(drop=True)
    feat_cols = list(FEATURE_SETS["P_style_idx"])
    dates_s = df["date"].astype(str).to_numpy()
    tr_pool = np.flatnonzero(dates_s <= cutoff)
    if len(tr_pool) <= GUARD_DAYS:
        raise ValueError("Not enough rows in tier2e_panel for guard purge")
    tr_pool = tr_pool[:-GUARD_DAYS]
    y_all = df["cash_rank_t"].to_numpy(dtype=np.float64)
    tr_ok = tr_pool[np.isfinite(y_all[tr_pool])]
    X_raw = df[feat_cols].to_numpy(dtype=np.float64)
    X_tr_raw = X_raw[tr_ok]
    medians = np.nanmedian(X_tr_raw, axis=0)
    medians = np.where(np.isfinite(medians), medians, 0.0)
    X_tr = np.where(np.isfinite(X_tr_raw), X_tr_raw, medians).astype(np.float32)
    y_tr = y_all[tr_ok].astype(np.float32)

    grp_dir = out_dir / "cash_rank_style_xgb5"
    grp_dir.mkdir(parents=True, exist_ok=True)
    files: dict[str, str] = {}
    tr_pred_sum = np.zeros(len(y_tr), dtype=np.float64)
    for sd in CASH_SEEDS_5:
        reg = xgb.XGBRegressor(
            n_estimators=60,
            max_depth=2,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.7,
            reg_lambda=20.0,
            min_child_weight=20.0,
            tree_method="hist",
            device="cpu",
            n_jobs=4,
            random_state=sd,
        )
        reg.fit(X_tr, y_tr)
        mp = grp_dir / f"s{sd}.ubj"
        reg.get_booster().save_model(str(mp))
        files[mp.relative_to(out_dir).as_posix()] = _sha256(mp)
        tr_pred_sum += reg.predict(X_tr).astype(np.float64)
    tr_pred = tr_pred_sum / len(CASH_SEEDS_5)
    quantiles = {str(q): float(np.percentile(tr_pred, q)) for q in (20, 40, 60, 80, 90)}
    # Also compute purged inner-OOF predictions to avoid overly narrow in-sample quantiles.
    oof_preds = np.full(len(y_tr), np.nan, dtype=np.float64)
    mid = len(y_tr) // 2
    for tr_sl, va_sl in ((slice(0, mid), slice(mid, len(y_tr))), (slice(mid, len(y_tr)), slice(0, mid))):
        p_sum = np.zeros(len(y_tr[va_sl]), dtype=np.float64)
        for sd in CASH_SEEDS_5:
            m = xgb.XGBRegressor(
                n_estimators=60, max_depth=2, learning_rate=0.05, subsample=0.8,
                colsample_bytree=0.7, reg_lambda=20.0, min_child_weight=20.0,
                tree_method="hist", device="cpu", n_jobs=4, random_state=sd,
            )
            m.fit(X_tr[tr_sl], y_tr[tr_sl])
            p_sum += m.predict(X_tr[va_sl]).astype(np.float64)
        oof_preds[va_sl] = p_sum / len(CASH_SEEDS_5)
    oof_quantiles = {str(q): float(np.percentile(oof_preds[np.isfinite(oof_preds)], q)) for q in (20, 40, 60, 80, 90)}
    print(
        f"[final] cash_rank_style_xgb5: rows={len(y_tr):,} ({dates_s[tr_ok[0]]}..{dates_s[tr_ok[-1]]}), "
        f"q20={oof_quantiles['20']:.4f} q90={oof_quantiles['90']:.4f}",
        flush=True,
    )
    return {
        "feature_cols": feat_cols,
        "feature_medians": [float(v) for v in medians],
        "effective_label_start": str(dates_s[tr_ok[0]]),
        "effective_label_end": str(dates_s[tr_ok[-1]]),
        "n_rows": int(len(y_tr)),
        "seeds": list(CASH_SEEDS_5),
        "train_insample_quantiles": quantiles,
        "train_oof_quantiles": oof_quantiles,
        "files_sha256": files,
    }


def _reload_and_smoke(
    out_dir: Path,
    manifest: dict[str, Any],
    panel_dir: Path,
    t2e_panel_path: Path,
    smoke_date: str,
) -> dict[str, Any]:
    meta = json.loads((panel_dir / "meta.json").read_text(encoding="utf-8"))
    dates = np.load(panel_dir / "dates.npy", mmap_mode="r")
    codes = np.load(panel_dir / "codes.npy", mmap_mode="r")
    x_ext_m = np.load(panel_dir / "X_extra.npy", mmap_mode="r")
    target_d = np.datetime64(smoke_date, "D")
    a = int(np.searchsorted(dates, target_d, side="left"))
    b = int(np.searchsorted(dates, target_d, side="right"))
    if b <= a:
        raise ValueError(f"smoke_date {smoke_date} not found in panel_dir")
    x_day = _load_170_contiguous(panel_dir, a, b)
    dmat = xgb.DMatrix(x_day)
    c_day = np.asarray(codes[a:b]).astype(str)

    def _pred_group(grp: str) -> np.ndarray:
        acc = np.zeros(len(c_day), dtype=np.float64)
        for s in SEEDS_10:
            bst = xgb.Booster()
            bst.load_model(str(out_dir / grp / f"s{s}.ubj"))
            acc += bst.predict(dmat).astype(np.float64)
        return acc / len(SEEDS_10)

    pe = _pred_group("exp_fix100")
    ph = _pred_group("hy_fix60")
    d_arr = np.full(len(c_day), target_d)
    w_exp = float(manifest["strategy"]["w_exp"])
    re = _daily_centered_rank(pe, d_arr).astype(np.float64)
    rh = _daily_centered_rank(ph, d_arr).astype(np.float64)
    blend = w_exp * re + (1.0 - w_exp) * rh
    score = _daily_centered_rank(blend, d_arr).astype(np.float64) * 0.05

    i_amt = meta["extra_cols"].index("cs_log_amt_20d")
    i_pr = meta["extra_cols"].index("log_raw_price")
    amt_pct = np.asarray(x_ext_m[a:b, i_amt], dtype=np.float64)
    pr_val = np.exp(np.asarray(x_ext_m[a:b, i_pr], dtype=np.float64))
    min_amt = float(manifest["strategy"]["min_amt_pct"])
    min_pr = float(manifest["strategy"]["min_price"])
    elig = (amt_pct >= min_amt) & (pr_val >= min_pr)

    order = np.argsort(-score, kind="mergesort")
    top_elig = []
    for idx in order:
        if elig[idx]:
            top_elig.append({
                "rank_all": int(np.where(order == idx)[0][0] + 1),
                "code": str(c_day[idx]),
                "score": round(float(score[idx]), 6),
                "amt_pct_20d": round(float(amt_pct[idx]), 4),
                "raw_vwap_rmb": round(float(pr_val[idx]), 2),
            })
            if len(top_elig) >= 15:
                break

    # Reload cash_rank_style_xgb5 and score latest date
    df_t2e = pd.read_parquet(t2e_panel_path)
    row = df_t2e[df_t2e["date"].astype(str) == smoke_date]
    cr_info: dict[str, Any] = {}
    if len(row) == 1:
        fcols = manifest["cash_rank_style_xgb5"]["feature_cols"]
        meds = np.asarray(manifest["cash_rank_style_xgb5"]["feature_medians"], dtype=np.float64)
        xv = row[fcols].to_numpy(dtype=np.float64)
        xv = np.where(np.isfinite(xv), xv, meds).astype(np.float32)
        cdm = xgb.DMatrix(xv)
        p_sum = 0.0
        for sd in CASH_SEEDS_5:
            bst = xgb.Booster()
            bst.load_model(str(out_dir / "cash_rank_style_xgb5" / f"s{sd}.ubj"))
            p_sum += float(bst.predict(cdm)[0])
        cr_pred = p_sum / len(CASH_SEEDS_5)
        pol = manifest["strategy"]["exposure_policy"]
        oq = manifest["cash_rank_style_xgb5"]["train_oof_quantiles"]
        lo, hi, fl = float(oq[pol["lo_q"]]), float(oq[pol["hi_q"]]), float(pol["floor"])
        if not pol["enabled"]:
            rec_exp = 1.0
        elif cr_pred <= lo:
            rec_exp = 1.0
        elif cr_pred >= hi:
            rec_exp = fl
        else:
            rec_exp = 1.0 - (1.0 - fl) * ((cr_pred - lo) / (hi - lo))
        cr_info = {
            "date": smoke_date,
            "pred_cash_rank": round(cr_pred, 4),
            "q_lo": round(lo, 4),
            "q_hi": round(hi, 4),
            "recommended_exposure": round(rec_exp, 4),
        }
    return {
        "smoke_date": smoke_date,
        "n_stocks": int(len(c_day)),
        "n_eligible": int(np.count_nonzero(elig)),
        "top15_eligible": top_elig,
        "cash_rank_diagnostic": cr_info,
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Train final full-history B4060_robust model bundle")
    p.add_argument("--panel-dir", default=DEFAULT_PANEL_DIR)
    p.add_argument("--tier2e-panel", default=DEFAULT_TIER2E_PANEL)
    p.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    p.add_argument("--cutoff", default="2026-12-18")
    p.add_argument("--w-exp", type=float, default=0.40)
    p.add_argument("--threshold", type=int, default=1000)
    p.add_argument("--enable-soft-ramp", action="store_true")
    p.add_argument("--ramp-lo-q", default="20")
    p.add_argument("--ramp-hi-q", default="90")
    p.add_argument("--ramp-floor", type=float, default=0.50)
    args = p.parse_args(argv)

    panel_dir = Path(args.panel_dir)
    t2e_path = Path(args.tier2e_panel)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    meta_panel = json.loads((panel_dir / "meta.json").read_text(encoding="utf-8"))
    feat_170 = [*meta_panel["f71_cols"], *meta_panel["extra_cols"], *meta_panel["pit_cols"]]
    dates = np.load(panel_dir / "dates.npy")
    y10_all = np.load(panel_dir / "y10.npy").astype(np.float32)
    ok_all = np.isfinite(y10_all)
    y_rank_all = np.full(len(y10_all), np.nan, dtype=np.float32)
    y_rank_all[ok_all] = _daily_centered_rank(y10_all[ok_all], dates[ok_all])

    hy_start = half_year_train_start(args.cutoff)
    exp_meta = _train_stock_group(
        panel_dir, dates, ok_all, y_rank_all,
        train_start="2015-07-01", train_end=args.cutoff, out_dir=out_dir,
        group_name="exp_fix100", lr=0.04, num_round=100, colsample=0.75,
    )
    hy_meta = _train_stock_group(
        panel_dir, dates, ok_all, y_rank_all,
        train_start=hy_start, train_end=args.cutoff, out_dir=out_dir,
        group_name="hy_fix60", lr=0.03, num_round=60, colsample=0.60,
    )
    cr_meta = _train_cash_rank_style(t2e_path, args.cutoff, out_dir)

    manifest: dict[str, Any] = {
        "model_name": "B4060_robust_final_20261226",
        "data_cutoff": args.cutoff,
        "guard_days": GUARD_DAYS,
        "feature_count": len(feat_170),
        "feature_cols_170": feat_170,
        "strategy": {
            "w_exp": args.w_exp,
            "w_hy": round(1.0 - args.w_exp, 4),
            "target_size": 100,
            "max_holdings": 10,
            "exit_rank_threshold": args.threshold,
            "min_amt_pct": 0.10,
            "min_price": 2.0,
            "exposure_policy": {
                "enabled": bool(args.enable_soft_ramp),
                "model": "cash_rank_style_xgb5",
                "lo_q": str(args.ramp_lo_q),
                "hi_q": str(args.ramp_hi_q),
                "floor": float(args.ramp_floor),
            },
        },
        "exp_fix100": exp_meta,
        "hy_fix60": hy_meta,
        "cash_rank_style_xgb5": cr_meta,
        "honest_status": {
            "formal_acceptance": False,
            "open_gates": [
                "st_verification=unverifiable (sparse history_status)",
                "full holding-period dividend tax ledger pending (validated with 20% static stress)",
                "criterion #8 leave-one-out Spearman < 0.50",
                "F12 adjusted_fallback due to raw open=0.0",
                "requires post-2026-12-18 unseen forward validation",
            ],
        },
    }
    smoke = _reload_and_smoke(out_dir, manifest, panel_dir, t2e_path, args.cutoff)
    manifest["latest_day_smoke"] = smoke
    mpath = out_dir / "manifest.json"
    mpath.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[final] Saved manifest -> {mpath}", flush=True)
    print(f"[final] Smoke {smoke['smoke_date']}: n_stocks={smoke['n_stocks']}, n_eligible={smoke['n_eligible']}", flush=True)
    if smoke["cash_rank_diagnostic"]:
        print(f"[final] Cash rank diagnostic: {smoke['cash_rank_diagnostic']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
