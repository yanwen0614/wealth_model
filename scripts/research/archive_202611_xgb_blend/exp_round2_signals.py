"""Round 2 signal deep-dive: F80 expanding + recency decay + tail weighting + HGB + 3-way ensemble."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import HistGradientBoostingRegressor

from data.labels import rank_ic
from scripts.research.walkforward_folds_v2 import FOLD_NAMES_V2, get_fold_v2_for_protocol

CACHE_PATH = Path("logs/f80_cache_2019_2025.npz")
CNN_PREDS_ROOT = Path("D:/code/cnn_full_20260905/cnn/logs/walkforward_v2_halfyear_fullcalendar")
DEFAULT_OUT_ROOT = Path("logs/exp_round2_signals")


def _daily_centered_rank(values: np.ndarray, dates: np.ndarray) -> np.ndarray:
    df = pd.DataFrame({"date": dates, "val": values})
    ranks = df.groupby("date", sort=False)["val"].rank(pct=True, method="average") - 0.5
    return ranks.to_numpy(dtype=np.float32)


def _mean_daily_rank_ic(preds: np.ndarray, true_ret: np.ndarray, dates: np.ndarray) -> float:
    valid = np.isfinite(preds) & np.isfinite(true_ret)
    if not np.any(valid):
        return float("nan")
    df = pd.DataFrame({"date": dates[valid], "pred": preds[valid], "ret": true_ret[valid]})
    ics = []
    for _, grp in df.groupby("date", sort=False):
        if len(grp) >= 10:
            ics.append(rank_ic(grp["pred"].to_numpy(), grp["ret"].to_numpy()))
    return float(np.mean(ics)) if ics else float("nan")


def _safe_label_mask(dates: np.ndarray, start_date: str, end_date: str, horizon_guard: int = 11) -> np.ndarray:
    s_dt = np.datetime64(start_date)
    e_dt = np.datetime64(end_date)
    in_win = (dates >= s_dt) & (dates <= e_dt)
    uniq = np.sort(np.unique(dates[in_win]))
    if len(uniq) <= horizon_guard:
        return np.zeros(len(dates), dtype=bool)
    cutoff = uniq[-horizon_guard]
    return in_win & (dates < cutoff)


def _run_bt_one(fold_name: str, arm_name: str, preds_path: Path, out_dir: Path) -> tuple[str, str, dict]:
    cmd = [
        sys.executable, "-m", "scripts.research.walkforward_eval",
        "--fold-set", "v2",
        "--train_protocol", "half_year",
        "--fold", fold_name,
        "--preds", str(preds_path),
        "--backtest", "--target-only",
        "--out-root", str(out_dir),
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    bt_json = json.loads((out_dir / fold_name / "backtest.json").read_text(encoding="utf-8"))
    primary = bt_json["primary"]["target"]
    return fold_name, arm_name, {
        "annual": float(primary["annual"]),
        "excess": float(primary["excess"]),
        "sharpe": float(primary.get("sharpe", float("nan"))),
        "mdd": float(primary.get("max_drawdown", float("nan"))),
        "pass": bool(primary["annual"] >= 0 and primary["excess"] > 0),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--folds", nargs="+", default=list(FOLD_NAMES_V2))
    parser.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--bt-workers", type=int, default=5)
    args = parser.parse_args()

    t0 = time.perf_counter()
    print(f"Loading cache {CACHE_PATH}...", flush=True)
    cache = np.load(CACHE_PATH, allow_pickle=True)
    x_all = cache["x"]
    y_all = cache["y"]
    dates_all = cache["dates"]
    codes_all = cache["codes"]
    print(f"Loaded {len(y_all)} rows in {time.perf_counter() - t0:.1f}s", flush=True)

    args.out_root.mkdir(parents=True, exist_ok=True)
    bt_tasks = []
    fold_meta = {}

    for fold_name in args.folds:
        ft0 = time.perf_counter()
        fold = get_fold_v2_for_protocol(fold_name, "half_year")

        m_tr_exp = _safe_label_mask(dates_all, "2019-10-01", fold.train_end) & np.isfinite(y_all)
        m_va = _safe_label_mask(dates_all, fold.val_start, fold.val_end) & np.isfinite(y_all)
        m_te = (dates_all >= np.datetime64(fold.test_start)) & (dates_all <= np.datetime64(fold.test_end))

        x_tr = x_all[m_tr_exp]
        d_tr = dates_all[m_tr_exp]
        y_tr_r = _daily_centered_rank(y_all[m_tr_exp], d_tr)

        x_va = x_all[m_va]
        y_va_r = _daily_centered_rank(y_all[m_va], dates_all[m_va])
        x_te = x_all[m_te]

        # Recency decay: half-life = 1.5 years (547 days)
        max_tr_date = d_tr.max()
        age_days = (max_tr_date - d_tr).astype("timedelta64[D]").astype(np.float32)
        w_decay = np.power(0.5, age_days / 547.0).astype(np.float32)
        # Tail emphasis: 2x weight on top/bottom 15% of daily cross-section
        w_tail = w_decay * np.where(np.abs(y_tr_r) >= 0.35, 2.0, 1.0).astype(np.float32)

        # 1. XGB F80 expanding (unweighted)
        m_xgb_exp = xgb.XGBRegressor(
            n_estimators=700, learning_rate=0.04, max_depth=6,
            subsample=0.8, colsample_bytree=0.8, reg_lambda=15.0, min_child_weight=50,
            tree_method="hist", device="cuda", early_stopping_rounds=40,
            random_state=args.seed, n_jobs=4,
        )
        m_xgb_exp.fit(x_tr, y_tr_r, eval_set=[(x_va, y_va_r)], verbose=False)
        p_xgb_exp = m_xgb_exp.predict(x_te).astype(np.float64)

        # 2. XGB F80 expanding + recency decay + tail emphasis
        m_xgb_dt = xgb.XGBRegressor(
            n_estimators=700, learning_rate=0.04, max_depth=6,
            subsample=0.8, colsample_bytree=0.8, reg_lambda=15.0, min_child_weight=50,
            tree_method="hist", device="cuda", early_stopping_rounds=40,
            random_state=args.seed + 1, n_jobs=4,
        )
        m_xgb_dt.fit(x_tr, y_tr_r, sample_weight=w_tail, eval_set=[(x_va, y_va_r)], verbose=False)
        p_xgb_dt = m_xgb_dt.predict(x_te).astype(np.float64)

        # 3. HistGradientBoostingRegressor (leaf-wise) + recency decay
        m_hgb = HistGradientBoostingRegressor(
            max_iter=300, learning_rate=0.05, max_leaf_nodes=63,
            min_samples_leaf=100, l2_regularization=10.0,
            early_stopping=True, validation_fraction=None,
            random_state=args.seed,
        )
        # Fit on combined? No, HGB early_stopping="auto" uses internal 10% split; disable internal ES or pass fixed n_iter=200
        m_hgb = HistGradientBoostingRegressor(
            max_iter=200, learning_rate=0.05, max_leaf_nodes=63,
            min_samples_leaf=100, l2_regularization=10.0,
            early_stopping=False, random_state=args.seed,
        )
        m_hgb.fit(x_tr, y_tr_r, sample_weight=w_decay)
        p_hgb = m_hgb.predict(x_te).astype(np.float64)

        # Align with CNN preds
        cnn_data = np.load(CNN_PREDS_ROOT / fold_name / "preds.npz", allow_pickle=True)
        cnn_df = pd.DataFrame({
            "date": cnn_data["dates"],
            "code": cnn_data["codes"].astype(str),
            "cnn_ret": cnn_data["exp_ret"],
            "cnn_true": cnn_data["true_ret"],
        })
        te_df = pd.DataFrame({
            "date": dates_all[m_te],
            "code": codes_all[m_te].astype(str),
            "xgb_exp": p_xgb_exp,
            "xgb_dt": p_xgb_dt,
            "hgb_decay": p_hgb,
        })
        merged = cnn_df.merge(te_df, on=["date", "code"], how="inner")
        m_dates = merged["date"].to_numpy()
        m_codes = merged["code"].to_numpy(dtype="<U9")
        m_true = merged["cnn_true"].to_numpy(dtype=np.float64)

        r_cnn = _daily_centered_rank(merged["cnn_ret"].to_numpy(dtype=np.float64), m_dates).astype(np.float64)
        r_xgb_exp = _daily_centered_rank(merged["xgb_exp"].to_numpy(dtype=np.float64), m_dates).astype(np.float64)
        r_xgb_dt = _daily_centered_rank(merged["xgb_dt"].to_numpy(dtype=np.float64), m_dates).astype(np.float64)
        r_hgb = _daily_centered_rank(merged["hgb_decay"].to_numpy(dtype=np.float64), m_dates).astype(np.float64)

        arms = {
            "xgb_f80_exp": r_xgb_exp * 0.05,
            "xgb_f80_dt": r_xgb_dt * 0.05,
            "hgb_f80_decay": r_hgb * 0.05,
            "ens_trees_only": (0.5 * r_xgb_dt + 0.5 * r_hgb) * 0.05,
            "ens_3way_433": (0.4 * r_xgb_dt + 0.3 * r_hgb + 0.3 * r_cnn) * 0.05,
            "ens_xgb_cnn_5050": (0.5 * r_xgb_dt + 0.5 * r_cnn) * 0.05,
        }

        fold_meta[fold_name] = {"arms": {}}
        for arm_name, scores in arms.items():
            arm_dir = args.out_root / arm_name / fold_name
            arm_dir.mkdir(parents=True, exist_ok=True)
            preds_path = arm_dir / "preds.npz"
            np.savez(preds_path, exp_ret=scores, true_ret=m_true, dates=m_dates, codes=m_codes)
            te_ic = _mean_daily_rank_ic(scores, m_true, m_dates)
            fold_meta[fold_name]["arms"][arm_name] = {"test_ic": te_ic}
            bt_tasks.append((fold_name, arm_name, preds_path, args.out_root / arm_name))

        print(f"[{fold_name}] trained 3 models in {time.perf_counter()-ft0:.1f}s | "
              + " ".join(f"{k}={v['test_ic']:.4f}" for k, v in fold_meta[fold_name]["arms"].items()), flush=True)

    print(f"\nRunning {len(bt_tasks)} backtests with {args.bt_workers} parallel workers...", flush=True)
    bt_t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=args.bt_workers) as pool:
        futs = [pool.submit(_run_bt_one, f, a, p, d) for f, a, p, d in bt_tasks]
        for fut in as_completed(futs):
            fold_name, arm_name, res = fut.result()
            fold_meta[fold_name]["arms"][arm_name].update(res)
    print(f"All {len(bt_tasks)} backtests finished in {time.perf_counter() - bt_t0:.1f}s", flush=True)

    summary_path = args.out_root / "summary_round2.json"
    summary_path.write_text(json.dumps(fold_meta, indent=2), encoding="utf-8")

    arm_names = list(fold_meta[args.folds[0]]["arms"].keys())
    print(f"\n=== ROUND 2 SUMMARY ({summary_path}) ===")
    for arm_name in arm_names:
        passes = sum(1 for f in args.folds if fold_meta[f]["arms"][arm_name]["pass"])
        anns = [fold_meta[f]["arms"][arm_name]["annual"] for f in args.folds]
        excs = [fold_meta[f]["arms"][arm_name]["excess"] for f in args.folds]
        ics = [fold_meta[f]["arms"][arm_name]["test_ic"] for f in args.folds]
        print(f"  {arm_name:18s}: {passes:2d}/{len(args.folds)} pass | "
              f"med_ann={np.median(anns)*100:+6.2f}% | med_exc={np.median(excs)*100:+6.2f}pp | "
              f"mean_ic={np.mean(ics):.4f}")


if __name__ == "__main__":
    main()
