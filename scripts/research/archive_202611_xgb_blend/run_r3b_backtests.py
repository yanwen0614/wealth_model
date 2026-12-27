"""Run all remaining Round 3B backtests from saved preds.npz with retry and summary."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from data.labels import rank_ic
from scripts.research.walkforward_folds_v2 import FOLD_NAMES_V2

ROOT = Path("logs/exp_round3_signals")
ARMS = ("mlp_f80", "xgb_zscore", "ens_mlp_xgb_dt", "ens_mlp_cnn", "ens_3arch_433", "ens_4model_eq")


def _mean_ic(preds_path: Path) -> float:
    d = np.load(preds_path, allow_pickle=True)
    p, y, dt = d["exp_ret"], d["true_ret"], d["dates"]
    valid = np.isfinite(p) & np.isfinite(y)
    if not np.any(valid):
        return float("nan")
    import pandas as pd
    df = pd.DataFrame({"d": dt[valid], "p": p[valid], "y": y[valid]})
    ics = [rank_ic(g["p"].to_numpy(), g["y"].to_numpy()) for _, g in df.groupby("d", sort=False) if len(g) >= 10]
    return float(np.mean(ics)) if ics else float("nan")


def _run_one(arm: str, fold: str) -> tuple[str, str, dict]:
    arm_dir = ROOT / arm
    preds_path = arm_dir / fold / "preds.npz"
    bt_path = arm_dir / fold / "backtest.json"
    if not bt_path.exists():
        cmd = [
            sys.executable, "-m", "scripts.research.walkforward_eval",
            "--fold-set", "v2",
            "--train_protocol", "half_year",
            "--fold", fold,
            "--preds", str(preds_path),
            "--backtest", "--target-only",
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
    primary = bt_json["primary"]["target"]
    return fold, arm, {
        "test_ic": _mean_ic(preds_path),
        "annual": float(primary["annual"]),
        "excess": float(primary["excess"]),
        "sharpe": float(primary.get("sharpe", float("nan"))),
        "mdd": float(primary.get("max_drawdown", float("nan"))),
        "pass": bool(primary["annual"] >= 0 and primary["excess"] > 0),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()

    t0 = time.perf_counter()
    tasks = [(arm, fold) for arm in ARMS for fold in FOLD_NAMES_V2]
    print(f"Running {len(tasks)} backtests with {args.workers} workers...", flush=True)

    fold_meta: dict[str, dict] = {f: {"arms": {}} for f in FOLD_NAMES_V2}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(_run_one, a, f) for a, f in tasks]
        done = 0
        for fut in as_completed(futs):
            fold, arm, res = fut.result()
            fold_meta[fold]["arms"][arm] = res
            done += 1
            if done % 10 == 0 or done == len(tasks):
                print(f"  progress: {done}/{len(tasks)} ({time.perf_counter()-t0:.1f}s)", flush=True)

    summary_path = ROOT / "summary_round3_signals.json"
    summary_path.write_text(json.dumps(fold_meta, indent=2), encoding="utf-8")

    print(f"\n=== ROUND 3B SUMMARY ({summary_path}) ===")
    for arm in ARMS:
        passes = sum(1 for f in FOLD_NAMES_V2 if fold_meta[f]["arms"][arm]["pass"])
        anns = [fold_meta[f]["arms"][arm]["annual"] for f in FOLD_NAMES_V2]
        excs = [fold_meta[f]["arms"][arm]["excess"] for f in FOLD_NAMES_V2]
        ics = [fold_meta[f]["arms"][arm]["test_ic"] for f in FOLD_NAMES_V2]
        mdds = [fold_meta[f]["arms"][arm]["mdd"] for f in FOLD_NAMES_V2]
        print(f"  {arm:16s}: {passes:2d}/10 pass | med_ann={np.median(anns)*100:+6.2f}% | "
              f"med_exc={np.median(excs)*100:+6.2f}pp | med_mdd={np.median(mdds)*100:5.2f}% | mean_ic={np.mean(ics):.4f}")


if __name__ == "__main__":
    main()
