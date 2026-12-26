"""F80 XGBoost (centered-rank target) + CNN-Transformer blend experiment on v2 half_year."""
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

from config.defaults import DEFAULT_PARQUET
from data.dataset import ParquetDataConfig, ParquetDataset
from data.labels import rank_ic
from scripts.research.walkforward_folds_v2 import FOLD_NAMES_V2, get_fold_v2_for_protocol

CNN_PREDS_ROOT = Path("D:/code/cnn_full_20260905/cnn/logs/walkforward_v2_halfyear_fullcalendar")
CNN_BT_ROOT = Path("D:/code/cnn_full_20260905/cnn/logs/walkforward_v2_halfyear")
DEFAULT_OUT_ROOT = Path("logs/exp_xgb_cnn_blend")


def _extract_xy(ds: ParquetDataset) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract last-step (N, F) features, future_ret, dates, and codes from ParquetDataset."""
    n = len(ds.index)
    if n == 0:
        raise ValueError("Empty dataset")
    seq_len = ds.config.seq_len
    first_code = ds.index[0][0]
    n_feat = ds.groups[first_code]["features"].shape[1]

    x = np.empty((n, n_feat), dtype=np.float32)
    y = np.empty(n, dtype=np.float64)
    dates = np.empty(n, dtype="datetime64[us]")
    codes = np.empty(n, dtype=object)

    for i, (code, s) in enumerate(ds.index):
        g = ds.groups[code]
        pos = s + seq_len - 1
        x[i] = g["features"][pos]
        y[i] = g["future_ret"][pos]
        dates[i] = g["kline_time"][pos]
        codes[i] = code

    return x, y, dates, codes.astype("<U9")


def _daily_centered_rank(values: np.ndarray, dates: np.ndarray) -> np.ndarray:
    """Convert values to daily cross-sectional centered percentile rank in [-0.5, 0.5]."""
    df = pd.DataFrame({"date": dates, "val": values})
    ranks = df.groupby("date", sort=False)["val"].rank(pct=True, method="average") - 0.5
    return ranks.to_numpy(dtype=np.float32)


def _mean_daily_rank_ic(preds: np.ndarray, true_ret: np.ndarray, dates: np.ndarray) -> float:
    """Compute mean daily cross-sectional RankIC over dates with finite labels."""
    valid = np.isfinite(preds) & np.isfinite(true_ret)
    if not np.any(valid):
        return float("nan")
    df = pd.DataFrame({
        "date": dates[valid],
        "pred": preds[valid],
        "ret": true_ret[valid],
    })
    ics = []
    for _, grp in df.groupby("date", sort=False):
        if len(grp) >= 10:
            ics.append(rank_ic(grp["pred"].to_numpy(), grp["ret"].to_numpy()))
    return float(np.mean(ics)) if ics else float("nan")


def _build_dataset(start_date: str, end_date: str, *, role: str, require_labels: bool) -> ParquetDataset:
    cfg = ParquetDataConfig(
        parquet_path=DEFAULT_PARQUET,
        seq_len=60,
        horizon=10,
        normalize="relative",
        label_mode="excess",
        cs_rank=True,
        mkt_factors=True,
        start_date=start_date,
        end_date=end_date,
        role=role,
        require_labels=require_labels,
        cache_enabled=False,
    )
    return ParquetDataset(cfg)


def _run_fold(fold_name: str, out_root: Path, *, seed: int = 42, run_bt: bool = True) -> dict:
    t0 = time.perf_counter()
    fold = get_fold_v2_for_protocol(fold_name, "half_year")
    print(f"\n=== [{fold_name}] train={fold.train_start}~{fold.train_end}, "
          f"val={fold.val_start}~{fold.val_end}, test={fold.test_start}~{fold.test_end} ===")

    train_ds = _build_dataset(fold.train_start, fold.train_end, role="training", require_labels=True)
    val_ds = _build_dataset(fold.val_start, fold.val_end, role="validation", require_labels=True)
    test_ds = _build_dataset(fold.test_start, fold.test_end, role="evaluation", require_labels=False)

    x_tr, y_tr, d_tr, _ = _extract_xy(train_ds)
    x_va, y_va, d_va, _ = _extract_xy(val_ds)
    x_te, y_te, d_te, c_te = _extract_xy(test_ds)

    y_tr_rank = _daily_centered_rank(y_tr, d_tr)
    y_va_rank = _daily_centered_rank(y_va, d_va)

    model = xgb.XGBRegressor(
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
        random_state=seed,
        n_jobs=4,
    )
    model.fit(
        x_tr, y_tr_rank,
        eval_set=[(x_va, y_va_rank)],
        verbose=False,
    )
    xgb_val_pred = model.predict(x_va)
    xgb_test_pred = model.predict(x_te)

    val_ic = _mean_daily_rank_ic(xgb_val_pred, y_va, d_va)
    xgb_test_ic = _mean_daily_rank_ic(xgb_test_pred, y_te, d_te)

    # Align with existing CNN full-calendar preds
    cnn_npz_path = CNN_PREDS_ROOT / fold_name / "preds.npz"
    cnn_data = np.load(cnn_npz_path, allow_pickle=True)
    cnn_df = pd.DataFrame({
        "date": cnn_data["dates"],
        "code": cnn_data["codes"].astype(str),
        "cnn_ret": cnn_data["exp_ret"],
        "cnn_true": cnn_data["true_ret"],
    })
    xgb_df = pd.DataFrame({
        "date": d_te,
        "code": c_te.astype(str),
        "xgb_ret": xgb_test_pred.astype(np.float64),
    })
    merged = cnn_df.merge(xgb_df, on=["date", "code"], how="inner")
    if len(merged) != len(cnn_df):
        print(f"  [warn] {fold_name}: merged={len(merged)} vs cnn={len(cnn_df)}")

    m_dates = merged["date"].to_numpy()
    m_codes = merged["code"].to_numpy(dtype="<U9")
    m_true = merged["cnn_true"].to_numpy(dtype=np.float64)
    cnn_raw = merged["cnn_ret"].to_numpy(dtype=np.float64)
    xgb_raw = merged["xgb_ret"].to_numpy(dtype=np.float64)

    cnn_ic = _mean_daily_rank_ic(cnn_raw, m_true, m_dates)
    cnn_rank = _daily_centered_rank(cnn_raw, m_dates).astype(np.float64)
    xgb_rank = _daily_centered_rank(xgb_raw, m_dates).astype(np.float64)

    arms = {
        "xgb_only": xgb_rank * 0.05,
        "blend_50_50": (0.5 * cnn_rank + 0.5 * xgb_rank) * 0.05,
        "blend_30_70": (0.3 * cnn_rank + 0.7 * xgb_rank) * 0.05,
    }

    arm_metrics = {}
    for arm_name, scores in arms.items():
        arm_ic = _mean_daily_rank_ic(scores, m_true, m_dates)
        arm_dir = out_root / arm_name / fold_name
        arm_dir.mkdir(parents=True, exist_ok=True)
        preds_path = arm_dir / "preds.npz"
        np.savez(preds_path, exp_ret=scores, true_ret=m_true, dates=m_dates, codes=m_codes)
        bt_res = {}
        if run_bt:
            cmd = [
                sys.executable, "-m", "scripts.research.walkforward_eval",
                "--fold-set", "v2",
                "--train_protocol", "half_year",
                "--fold", fold_name,
                "--preds", str(preds_path),
                "--backtest", "--target-only",
                "--out-root", str(out_root / arm_name),
            ]
            subprocess.run(cmd, check=True)
            bt_json = json.loads((arm_dir / "backtest.json").read_text(encoding="utf-8"))
            primary = bt_json["primary"]["target"]
            bt_res = {
                "annual": primary["annual"],
                "excess": primary["excess"],
                "mdd": primary.get("max_drawdown"),
                "pass": bool(primary["annual"] >= 0 and primary["excess"] > 0),
            }
        arm_metrics[arm_name] = {"test_ic": arm_ic, **bt_res}

    elapsed = time.perf_counter() - t0
    print(f"  [{fold_name}] done in {elapsed:.1f}s | val_ic={val_ic:.4f} | "
          f"cnn_ic={cnn_ic:.4f} xgb_ic={xgb_test_ic:.4f}")
    return {
        "fold": fold_name,
        "best_iteration": int(model.best_iteration),
        "val_ic": val_ic,
        "cnn_test_ic": cnn_ic,
        "xgb_test_ic": xgb_test_ic,
        "arms": arm_metrics,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--folds", nargs="+", default=list(FOLD_NAMES_V2))
    parser.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-bt", action="store_true")
    args = parser.parse_args()

    args.out_root.mkdir(parents=True, exist_ok=True)
    results = []
    for fold_name in args.folds:
        res = _run_fold(fold_name, args.out_root, seed=args.seed, run_bt=not args.no_bt)
        results.append(res)

    summary_path = args.out_root / "summary.json"
    summary_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved summary to {summary_path}")

    for arm_name in ("xgb_only", "blend_50_50", "blend_30_70"):
        passes = sum(1 for r in results if r["arms"][arm_name].get("pass"))
        print(f"Arm {arm_name}: {passes}/{len(results)} pass")


if __name__ == "__main__":
    main()
