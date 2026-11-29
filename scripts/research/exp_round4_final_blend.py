"""Round 4: Test clean multi-architecture ensembles (ResMLP + XGB_exp + HGB + CNN) and wider exit buffer (600/800) across all 10 folds."""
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

from data.labels import rank_ic
from scripts.research.walkforward_folds_v2 import FOLD_NAMES_V2

CNN_ROOT = Path("D:/code/cnn_full_20260905/cnn/logs/walkforward_v2_halfyear_fullcalendar")
R2_ROOT = Path("logs/exp_round2_signals")
R3_ROOT = Path("logs/exp_round3_signals")
OUT_ROOT = Path("logs/exp_round4_blend")


def _daily_centered_rank(values: np.ndarray, dates: np.ndarray) -> np.ndarray:
    df = pd.DataFrame({"date": dates, "val": values})
    ranks = df.groupby("date", sort=False)["val"].rank(pct=True, method="average") - 0.5
    return ranks.to_numpy(dtype=np.float64)


def _mean_ic(preds: np.ndarray, true_ret: np.ndarray, dates: np.ndarray) -> float:
    valid = np.isfinite(preds) & np.isfinite(true_ret)
    if not np.any(valid):
        return float("nan")
    df = pd.DataFrame({"d": dates[valid], "p": preds[valid], "y": true_ret[valid]})
    ics = [rank_ic(g["p"].to_numpy(), g["y"].to_numpy()) for _, g in df.groupby("d", sort=False) if len(g) >= 10]
    return float(np.mean(ics)) if ics else float("nan")


def _run_bt(arm: str, fold: str) -> tuple[str, str, list[dict]]:
    arm_dir = OUT_ROOT / arm
    preds_path = arm_dir / fold / "preds.npz"
    bt_path = arm_dir / fold / "backtest.json"
    if not bt_path.exists():
        cmd = [
            sys.executable, "-m", "scripts.research.walkforward_eval",
            "--fold-set", "v2",
            "--train_protocol", "half_year",
            "--fold", fold,
            "--preds", str(preds_path),
            "--backtest",
            "--thresholds", "600", "800",
            "--primary-threshold", "600",
            "--out-root", str(arm_dir),
        ]
        for attempt in range(3):
            res = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
            if res.returncode == 0 and bt_path.exists():
                break
            if attempt == 2:
                raise RuntimeError(f"{arm}/{fold} failed: {res.stderr[-400:]}")
            time.sleep(2.0 * (attempt + 1))

    bt_json = json.loads(bt_path.read_text(encoding="utf-8"))
    return fold, arm, bt_json["grid"]["target"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    ic_map: dict[str, dict[str, float]] = {f: {} for f in FOLD_NAMES_V2}
    tasks = []

    for fold in FOLD_NAMES_V2:
        cnn_d = np.load(CNN_ROOT / fold / "preds.npz", allow_pickle=True)
        xgb_d = np.load(R2_ROOT / "xgb_f80_exp" / fold / "preds.npz", allow_pickle=True)
        hgb_d = np.load(R2_ROOT / "hgb_f80_decay" / fold / "preds.npz", allow_pickle=True)
        mlp_d = np.load(R3_ROOT / "mlp_f80" / fold / "preds.npz", allow_pickle=True)

        df_c = pd.DataFrame({"date": cnn_d["dates"], "code": cnn_d["codes"].astype(str), "cnn": cnn_d["exp_ret"], "y": cnn_d["true_ret"]})
        df_x = pd.DataFrame({"date": xgb_d["dates"], "code": xgb_d["codes"].astype(str), "xgb": xgb_d["exp_ret"]})
        df_h = pd.DataFrame({"date": hgb_d["dates"], "code": hgb_d["codes"].astype(str), "hgb": hgb_d["exp_ret"]})
        df_m = pd.DataFrame({"date": mlp_d["dates"], "code": mlp_d["codes"].astype(str), "mlp": mlp_d["exp_ret"]})

        m = df_c.merge(df_x, on=["date", "code"]).merge(df_h, on=["date", "code"]).merge(df_m, on=["date", "code"])
        dates = m["date"].to_numpy()
        codes = m["code"].to_numpy(dtype="<U9")
        y_true = m["y"].to_numpy(dtype=np.float64)

        rc = _daily_centered_rank(m["cnn"].to_numpy(dtype=np.float64), dates)
        rx = _daily_centered_rank(m["xgb"].to_numpy(dtype=np.float64), dates)
        rh = _daily_centered_rank(m["hgb"].to_numpy(dtype=np.float64), dates)
        rm = _daily_centered_rank(m["mlp"].to_numpy(dtype=np.float64), dates)

        arms = {
            "ens_mlp_xgbexp": (0.50 * rm + 0.50 * rx) * 0.05,
            "ens_mlp_xgbexp_cnn": ((rm + rx + rc) / 3.0) * 0.05,
            "ens_4arch_clean": (0.30 * rm + 0.25 * rx + 0.20 * rh + 0.25 * rc) * 0.05,
            "ens_mlp_heavy_cnn": (0.45 * rm + 0.25 * rx + 0.30 * rc) * 0.05,
        }
        for arm_name, scores in arms.items():
            arm_dir = OUT_ROOT / arm_name / fold
            arm_dir.mkdir(parents=True, exist_ok=True)
            preds_path = arm_dir / "preds.npz"
            np.savez(preds_path, exp_ret=scores, true_ret=y_true, dates=dates, codes=codes)
            ic_map[fold][arm_name] = _mean_ic(scores, y_true, dates)
            tasks.append((arm_name, fold))

    print(f"Prepared {len(tasks)} blend preds. Running backtests with {args.workers} workers...", flush=True)
    t0 = time.perf_counter()
    bt_map: dict[str, dict[str, list[dict]]] = {}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(_run_bt, a, f) for a, f in tasks]
        done = 0
        for fut in as_completed(futs):
            fold, arm, rows = fut.result()
            bt_map.setdefault(arm, {})[fold] = rows
            done += 1
            if done % 8 == 0 or done == len(tasks):
                print(f"  progress: {done}/{len(tasks)} ({time.perf_counter()-t0:.1f}s)", flush=True)

    summary = {"ic": ic_map, "bt": bt_map}
    (OUT_ROOT / "summary_round4.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== ROUND 4 SUMMARY ===")
    for arm in sorted(bt_map):
        mean_ic = float(np.mean([ic_map[f][arm] for f in FOLD_NAMES_V2]))
        print(f"Arm: {arm} (mean_ic={mean_ic:.4f})")
        for idx, thr in enumerate((600, 800)):
            passes = 0
            anns, excs, mdds = [], [], []
            for f in FOLD_NAMES_V2:
                r = bt_map[arm][f][idx]
                ann, exc, mdd = r["annual"], r["excess"], r["max_drawdown"]
                anns.append(ann); excs.append(exc); mdds.append(mdd)
                if ann >= 0 and exc > 0:
                    passes += 1
            print(f"  thr={thr}: {passes:2d}/10 pass | med_ann={np.median(anns)*100:+6.2f}% | "
                  f"med_exc={np.median(excs)*100:+6.2f}pp | med_mdd={np.median(mdds)*100:5.2f}%")


if __name__ == "__main__":
    main()
