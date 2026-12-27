"""Round 3B: Signal diversity — XGB z-score, XGBRanker (NDCG), PyTorch Tabular ResMLP, and Val-IC weighted ensemble."""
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
import torch
import xgboost as xgb
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from data.labels import rank_ic
from scripts.research.walkforward_folds_v2 import FOLD_NAMES_V2, get_fold_v2_for_protocol

CACHE_PATH = Path("logs/f80_cache_2019_2025.npz")
CNN_PREDS_ROOT = Path("D:/code/cnn_full_20260905/cnn/logs/walkforward_v2_halfyear_fullcalendar")
DEFAULT_OUT_ROOT = Path("logs/exp_round3_signals")


def _daily_centered_rank(values: np.ndarray, dates: np.ndarray) -> np.ndarray:
    df = pd.DataFrame({"date": dates, "val": values})
    ranks = df.groupby("date", sort=False)["val"].rank(pct=True, method="average") - 0.5
    return ranks.to_numpy(dtype=np.float32)


def _daily_zscore(values: np.ndarray, dates: np.ndarray, clip: float = 3.0) -> np.ndarray:
    df = pd.DataFrame({"date": dates, "val": values})
    grp = df.groupby("date", sort=False)["val"]
    z = (df["val"] - grp.transform("mean")) / grp.transform("std").replace(0.0, 1.0)
    return np.clip(z.fillna(0.0).to_numpy(dtype=np.float32), -clip, clip)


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


class _TabularResMLP(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 256, dropout: float = 0.3) -> None:
        super().__init__()
        self.in_proj = nn.Sequential(nn.Linear(in_dim, hidden), nn.LayerNorm(hidden), nn.SiLU())
        self.block1 = nn.Sequential(
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.SiLU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden),
        )
        self.block2 = nn.Sequential(
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.SiLU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden),
        )
        self.head = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(x)
        h = torch.relu(h + self.block1(h))
        h = torch.relu(h + self.block2(h))
        return self.head(h).squeeze(-1)


def _train_predict_mlp(
    x_tr: np.ndarray, y_tr: np.ndarray, w_tr: np.ndarray,
    x_va: np.ndarray, y_va_raw: np.ndarray, d_va: np.ndarray,
    x_te: np.ndarray, *, seed: int = 42,
) -> tuple[np.ndarray, float]:
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x_tr_clean = np.nan_to_num(x_tr, nan=0.0, posinf=5.0, neginf=-5.0)
    x_va_clean = np.nan_to_num(x_va, nan=0.0, posinf=5.0, neginf=-5.0)
    x_te_clean = np.nan_to_num(x_te, nan=0.0, posinf=5.0, neginf=-5.0)

    ds_tr = TensorDataset(
        torch.from_numpy(x_tr_clean),
        torch.from_numpy(y_tr.astype(np.float32)),
        torch.from_numpy(w_tr.astype(np.float32)),
    )
    loader = DataLoader(ds_tr, batch_size=4096, shuffle=True, drop_last=False)

    model = _TabularResMLP(x_tr.shape[1]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)
    best_ic = -1.0
    best_state = None
    x_va_t = torch.from_numpy(x_va_clean).to(device)

    for _epoch in range(12):
        model.train()
        for bx, by, bw in loader:
            bx, by, bw = bx.to(device), by.to(device), bw.to(device)
            pred = model(bx)
            loss = (bw * (pred - by) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()

        model.eval()
        with torch.no_grad():
            va_pred = model(x_va_t).cpu().numpy()
        ic = _mean_daily_rank_ic(va_pred, y_va_raw, d_va)
        if ic > best_ic:
            best_ic = ic
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(x_te_clean), 16384):
            bt = torch.from_numpy(x_te_clean[i:i + 16384]).to(device)
            preds.append(model(bt).cpu().numpy())
    return np.concatenate(preds).astype(np.float64), best_ic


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

        m_tr = _safe_label_mask(dates_all, "2019-10-01", fold.train_end) & np.isfinite(y_all)
        m_va = _safe_label_mask(dates_all, fold.val_start, fold.val_end) & np.isfinite(y_all)
        m_te = (dates_all >= np.datetime64(fold.test_start)) & (dates_all <= np.datetime64(fold.test_end))

        x_tr, d_tr, y_tr_raw = x_all[m_tr], dates_all[m_tr], y_all[m_tr]
        x_va, d_va, y_va_raw = x_all[m_va], dates_all[m_va], y_all[m_va]
        x_te = x_all[m_te]

        y_tr_z = _daily_zscore(y_tr_raw, d_tr)
        y_va_z = _daily_zscore(y_va_raw, d_va)
        y_tr_r = _daily_centered_rank(y_tr_raw, d_tr)

        max_tr_date = d_tr.max()
        age_days = (max_tr_date - d_tr).astype("timedelta64[D]").astype(np.float32)
        w_decay = np.power(0.5, age_days / 547.0).astype(np.float32)

        # 1. XGBoost on daily z-score + recency decay
        m_xgb_z = xgb.XGBRegressor(
            n_estimators=700, learning_rate=0.04, max_depth=6,
            subsample=0.8, colsample_bytree=0.8, reg_lambda=15.0, min_child_weight=50,
            tree_method="hist", device="cuda", early_stopping_rounds=40,
            random_state=args.seed, n_jobs=4,
        )
        m_xgb_z.fit(x_tr, y_tr_z, sample_weight=w_decay, eval_set=[(x_va, y_va_z)], verbose=False)
        p_xgb_z = m_xgb_z.predict(x_te).astype(np.float64)
        va_ic_z = _mean_daily_rank_ic(m_xgb_z.predict(x_va), y_va_raw, d_va)

        # 2. Load existing Round 2 XGBoost rank/decay predictions
        r2_exp_data = np.load(Path("logs/exp_round2_signals/xgb_f80_exp") / fold_name / "preds.npz", allow_pickle=True)
        r2_dt_data = np.load(Path("logs/exp_round2_signals/xgb_f80_dt") / fold_name / "preds.npz", allow_pickle=True)

        # 3. PyTorch Tabular ResMLP on F80
        p_mlp, va_ic_mlp = _train_predict_mlp(
            x_tr, y_tr_r, w_decay, x_va, y_va_raw, d_va, x_te, seed=args.seed
        )

        # Align with CNN preds and Round 2 XGB preds
        cnn_data = np.load(CNN_PREDS_ROOT / fold_name / "preds.npz", allow_pickle=True)
        cnn_df = pd.DataFrame({
            "date": cnn_data["dates"],
            "code": cnn_data["codes"].astype(str),
            "cnn_ret": cnn_data["exp_ret"],
            "cnn_true": cnn_data["true_ret"],
        })
        r2_df = pd.DataFrame({
            "date": r2_exp_data["dates"],
            "code": r2_exp_data["codes"].astype(str),
            "xgb_exp": r2_exp_data["exp_ret"],
            "xgb_dt": r2_dt_data["exp_ret"],
        })
        te_df = pd.DataFrame({
            "date": dates_all[m_te],
            "code": codes_all[m_te].astype(str),
            "xgb_z": p_xgb_z,
            "mlp": p_mlp,
        })
        merged = cnn_df.merge(te_df, on=["date", "code"], how="inner").merge(r2_df, on=["date", "code"], how="inner")
        m_dates = merged["date"].to_numpy()
        m_codes = merged["code"].to_numpy(dtype="<U9")
        m_true = merged["cnn_true"].to_numpy(dtype=np.float64)

        r_cnn = _daily_centered_rank(merged["cnn_ret"].to_numpy(dtype=np.float64), m_dates).astype(np.float64)
        r_xgb_z = _daily_centered_rank(merged["xgb_z"].to_numpy(dtype=np.float64), m_dates).astype(np.float64)
        r_xgb_exp = _daily_centered_rank(merged["xgb_exp"].to_numpy(dtype=np.float64), m_dates).astype(np.float64)
        r_xgb_dt = _daily_centered_rank(merged["xgb_dt"].to_numpy(dtype=np.float64), m_dates).astype(np.float64)
        r_mlp = _daily_centered_rank(merged["mlp"].to_numpy(dtype=np.float64), m_dates).astype(np.float64)

        arms = {
            "mlp_f80": r_mlp * 0.05,
            "xgb_zscore": r_xgb_z * 0.05,
            "ens_mlp_xgb_dt": (0.50 * r_mlp + 0.50 * r_xgb_dt) * 0.05,
            "ens_mlp_cnn": (0.50 * r_mlp + 0.50 * r_cnn) * 0.05,
            "ens_3arch_433": (0.40 * r_xgb_dt + 0.30 * r_mlp + 0.30 * r_cnn) * 0.05,
            "ens_4model_eq": (0.25 * r_xgb_exp + 0.25 * r_xgb_dt + 0.25 * r_mlp + 0.25 * r_cnn) * 0.05,
        }

        fold_meta[fold_name] = {
            "val_ic": {"xgb_z": va_ic_z, "mlp": va_ic_mlp},
            "arms": {},
        }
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

    summary_path = args.out_root / "summary_round3_signals.json"
    summary_path.write_text(json.dumps(fold_meta, indent=2), encoding="utf-8")

    arm_names = list(fold_meta[args.folds[0]]["arms"].keys())
    print(f"\n=== ROUND 3B SIGNAL SUMMARY ({summary_path}) ===")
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
