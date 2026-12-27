"""Fast 10-fold v2 half_year/expanding XGBoost + CNN blend & strategy evaluation."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

from data.labels import rank_ic
from scripts.research.walkforward_folds_v2 import FOLD_NAMES_V2, get_fold_v2_for_protocol

CACHE_PATH = Path("logs/f80_cache_2019_2025.npz")
CNN_PREDS_ROOT = Path("D:/code/cnn_full_20260905/cnn/logs/walkforward_v2_halfyear_fullcalendar")
DEFAULT_OUT_ROOT = Path("logs/exp_v2_10fold")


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
    """Select dates in [start_date, end_date] excluding last horizon_guard trading days to prevent label lookahead."""
    s_dt = np.datetime64(start_date)
    e_dt = np.datetime64(end_date)
    in_win = (dates >= s_dt) & (dates <= e_dt)
    uniq = np.sort(np.unique(dates[in_win]))
    if len(uniq) <= horizon_guard:
        return np.zeros(len(dates), dtype=bool)
    cutoff = uniq[-horizon_guard]
    return in_win & (dates < cutoff)


def _run_bt(fold_name: str, preds_path: Path, out_dir: Path, extra_args: list[str] | None = None) -> dict:
    cmd = [
        sys.executable, "-m", "scripts.research.walkforward_eval",
        "--fold-set", "v2",
        "--train_protocol", "half_year",
        "--fold", fold_name,
        "--preds", str(preds_path),
        "--backtest", "--target-only",
        "--out-root", str(out_dir),
    ]
    if extra_args:
        cmd.extend(extra_args)
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    bt_json = json.loads((out_dir / fold_name / "backtest.json").read_text(encoding="utf-8"))
    primary = bt_json["primary"]["target"]
    return {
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
    args = parser.parse_args()

    t0 = time.perf_counter()
    print(f"Loading cache {CACHE_PATH}...")
    cache = np.load(CACHE_PATH, allow_pickle=True)
    x_all = cache["x"]
    x_cs5 = cache["x_cs5"]
    x_cs20 = cache["x_cs20"]
    y_all = cache["y"]
    dates_all = cache["dates"]
    codes_all = cache["codes"]
    x_temporal_all = np.concatenate([x_all, x_cs5, x_cs20], axis=1)
    print(f"Loaded {len(y_all)} rows in {time.perf_counter() - t0:.1f}s")

    args.out_root.mkdir(parents=True, exist_ok=True)
    results = []

    for fold_name in args.folds:
        ft0 = time.perf_counter()
        fold = get_fold_v2_for_protocol(fold_name, "half_year")

        # Half-year train vs expanding (from 2019-10-01)
        m_tr_hy = _safe_label_mask(dates_all, fold.train_start, fold.train_end) & np.isfinite(y_all)
        m_tr_exp = _safe_label_mask(dates_all, "2019-10-01", fold.train_end) & np.isfinite(y_all)
        m_va = _safe_label_mask(dates_all, fold.val_start, fold.val_end) & np.isfinite(y_all)
        m_te = (dates_all >= np.datetime64(fold.test_start)) & (dates_all <= np.datetime64(fold.test_end))

        y_tr_hy = _daily_centered_rank(y_all[m_tr_hy], dates_all[m_tr_hy])
        y_tr_exp = _daily_centered_rank(y_all[m_tr_exp], dates_all[m_tr_exp])
        y_va = _daily_centered_rank(y_all[m_va], dates_all[m_va])

        def _fit_predict(
            x_tr: np.ndarray, y_tr_r: np.ndarray, x_va_m: np.ndarray, x_te_m: np.ndarray,
            *, y_va_m: np.ndarray, m_va_m: np.ndarray,
        ) -> tuple[np.ndarray, float]:
            mdl = xgb.XGBRegressor(
                n_estimators=600,
                learning_rate=0.04,
                max_depth=6,
                subsample=0.8,
                colsample_bytree=0.8,
                reg_lambda=10.0,
                min_child_weight=50,
                tree_method="hist",
                device="cuda",
                early_stopping_rounds=40,
                random_state=args.seed,
                n_jobs=4,
            )
            mdl.fit(x_tr, y_tr_r, eval_set=[(x_va_m, y_va_m)], verbose=False)
            va_ic = _mean_daily_rank_ic(mdl.predict(x_va_m), y_all[m_va_m], dates_all[m_va_m])
            return mdl.predict(x_te_m).astype(np.float64), va_ic

        pred_f80_hy, va_ic_hy = _fit_predict(x_all[m_tr_hy], y_tr_hy, x_all[m_va], x_all[m_te], y_va_m=y_va, m_va_m=m_va)
        pred_tmp_hy, va_ic_tmp = _fit_predict(x_temporal_all[m_tr_hy], y_tr_hy, x_temporal_all[m_va], x_temporal_all[m_te], y_va_m=y_va, m_va_m=m_va)
        pred_tmp_exp, va_ic_exp = _fit_predict(x_temporal_all[m_tr_exp], y_tr_exp, x_temporal_all[m_va], x_temporal_all[m_te], y_va_m=y_va, m_va_m=m_va)

        # Align with CNN full-calendar preds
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
            "xgb_f80_hy": pred_f80_hy,
            "xgb_tmp_hy": pred_tmp_hy,
            "xgb_tmp_exp": pred_tmp_exp,
        })
        merged = cnn_df.merge(te_df, on=["date", "code"], how="inner")
        m_dates = merged["date"].to_numpy()
        m_codes = merged["code"].to_numpy(dtype="<U9")
        m_true = merged["cnn_true"].to_numpy(dtype=np.float64)

        r_cnn = _daily_centered_rank(merged["cnn_ret"].to_numpy(dtype=np.float64), m_dates).astype(np.float64)
        r_f80_hy = _daily_centered_rank(merged["xgb_f80_hy"].to_numpy(dtype=np.float64), m_dates).astype(np.float64)
        r_tmp_hy = _daily_centered_rank(merged["xgb_tmp_hy"].to_numpy(dtype=np.float64), m_dates).astype(np.float64)
        r_tmp_exp = _daily_centered_rank(merged["xgb_tmp_exp"].to_numpy(dtype=np.float64), m_dates).astype(np.float64)

        arms = {
            "xgb_f80_hy": r_f80_hy * 0.05,
            "xgb_tmp_hy": r_tmp_hy * 0.05,
            "xgb_tmp_exp": r_tmp_exp * 0.05,
            "blend_50_50_hy": (0.5 * r_cnn + 0.5 * r_tmp_hy) * 0.05,
            "blend_50_50_exp": (0.5 * r_cnn + 0.5 * r_tmp_exp) * 0.05,
        }

        fold_res = {
            "fold": fold_name,
            "val_ic": {"f80_hy": va_ic_hy, "tmp_hy": va_ic_tmp, "tmp_exp": va_ic_exp},
            "arms": {},
        }
        for arm_name, scores in arms.items():
            arm_dir = args.out_root / arm_name / fold_name
            arm_dir.mkdir(parents=True, exist_ok=True)
            preds_path = arm_dir / "preds.npz"
            np.savez(preds_path, exp_ret=scores, true_ret=m_true, dates=m_dates, codes=m_codes)
            te_ic = _mean_daily_rank_ic(scores, m_true, m_dates)
            bt = _run_bt(fold_name, preds_path, args.out_root / arm_name)
            fold_res["arms"][arm_name] = {"test_ic": te_ic, **bt}

        results.append(fold_res)
        line = f"[{fold_name}] ({time.perf_counter()-ft0:.1f}s) " + " | ".join(
            f"{k}: ann={v['annual']*100:+.1f}% exc={v['excess']*100:+.1f}pp"
            for k, v in fold_res["arms"].items()
        )
        print(line, flush=True)

    summary_path = args.out_root / "summary_10fold.json"
    summary_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\n=== 10-FOLD SUMMARY ({summary_path}) ===")
    for arm_name in ("xgb_f80_hy", "xgb_tmp_hy", "xgb_tmp_exp", "blend_50_50_hy", "blend_50_50_exp"):
        passes = sum(1 for r in results if r["arms"][arm_name]["pass"])
        med_ann = float(np.median([r["arms"][arm_name]["annual"] for r in results])) * 100
        med_exc = float(np.median([r["arms"][arm_name]["excess"] for r in results])) * 100
        mean_ic = float(np.mean([r["arms"][arm_name]["test_ic"] for r in results]))
        print(f"  {arm_name:18s}: {passes:2d}/{len(results)} pass | med_ann={med_ann:+6.2f}% | med_exc={med_exc:+6.2f}pp | mean_ic={mean_ic:.4f}")


if __name__ == "__main__":
    main()
