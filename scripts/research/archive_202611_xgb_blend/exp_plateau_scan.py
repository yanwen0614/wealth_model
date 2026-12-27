"""Parameter plateau verification across broad threshold grid 400..1200 for ens_mlp_xgbexp_cnn."""
from __future__ import annotations

import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from scripts.research.walkforward_folds_v2 import FOLD_NAMES_V2

PREDS_ROOT = Path("logs/exp_round4_blend/ens_mlp_xgbexp_cnn")
EXISTING_7THR = Path("logs/exp_round4_blend/ens_mlp_xgbexp_cnn_7thr")
EXISTING_600 = Path("logs/exp_round4_blend/ens_mlp_xgbexp_cnn")
OUT_ROOT = Path("logs/exp_plateau_scan")

SCAN_THRS = [400, 500, 700, 750, 850, 900, 1000, 1100, 1200]


def _run_fold(fold: str) -> str:
    preds_path = PREDS_ROOT / fold / "preds.npz"
    bt_path = OUT_ROOT / fold / "backtest.json"
    if not bt_path.exists():
        cmd = [
            sys.executable, "-m", "scripts.research.walkforward_eval",
            "--fold-set", "v2",
            "--train_protocol", "half_year",
            "--fold", fold,
            "--preds", str(preds_path),
            "--backtest",
            "--thresholds", *[str(t) for t in SCAN_THRS],
            "--primary-threshold", "850",
            "--out-root", str(OUT_ROOT),
        ]
        for attempt in range(3):
            res = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
            if res.returncode == 0 and bt_path.exists():
                break
            if attempt == 2:
                raise RuntimeError(f"{fold} failed: {res.stderr[-400:]}")
            time.sleep(2.0 * (attempt + 1))
    return fold


def main() -> None:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    print(f"Scanning thresholds {SCAN_THRS} across F1..F10...", flush=True)
    with ThreadPoolExecutor(max_workers=3) as pool:
        futs = [pool.submit(_run_fold, f) for f in FOLD_NAMES_V2]
        for fut in as_completed(futs):
            f = fut.result()
            print(f"  done {f} ({time.perf_counter()-t0:.1f}s)", flush=True)

    # Merge existing thr=600 and thr=790..810 with newly scanned thresholds
    grid: dict[int, dict[str, dict]] = {}
    for f in FOLD_NAMES_V2:
        d600 = json.loads((EXISTING_600 / f / "backtest.json").read_text(encoding="utf-8"))
        for r in d600["grid"]["target"]:
            thr = int(r["target_size"] + r["sell_buffer"])
            grid.setdefault(thr, {})[f] = r

        d7 = json.loads((EXISTING_7THR / f / "backtest.json").read_text(encoding="utf-8"))
        for r in d7["grid"]["target"]:
            thr = int(r["target_size"] + r["sell_buffer"])
            grid.setdefault(thr, {})[f] = r

        d_scan = json.loads((OUT_ROOT / f / "backtest.json").read_text(encoding="utf-8"))
        for r in d_scan["grid"]["target"]:
            thr = int(r["target_size"] + r["sell_buffer"])
            grid.setdefault(thr, {})[f] = r

    all_thrs = sorted(grid.keys())
    (OUT_ROOT / "merged_plateau_grid.json").write_text(json.dumps(grid, indent=2), encoding="utf-8")

    print("\n=== FULL 18-POINT PARAMETER PLATEAU (ens_mlp_xgbexp_cnn, target_size=100) ===")
    print("thr  | pass  | pos_exc | med_ann | med_exc  | ex_best_exc | med_mdd | mean_sharpe | stale_folds")
    for thr in all_thrs:
        rows = [grid[thr][f] for f in FOLD_NAMES_V2]
        passes = sum(1 for r in rows if r["annual"] >= 0 and r["excess"] > 0)
        pos_exc = sum(1 for r in rows if r["excess"] > 0)
        anns = [r["annual"] for r in rows]
        excs = sorted([r["excess"] for r in rows])
        ex_best = float(np.mean(excs[:-1])) * 100
        mdds = [r["max_drawdown"] for r in rows]
        shps = [r["sharpe"] for r in rows]
        stale_f = sum(1 for r in rows if r.get("stale_mark_count", 0) > 0)
        print(
            f"{thr:4d} | {passes:2d}/10 | {pos_exc:2d}/10   | {np.median(anns)*100:+6.2f}% | "
            f"{np.median(excs)*100:+6.2f}pp | {ex_best:+9.2f}pp | {np.median(mdds)*100:6.2f}% | "
            f"{np.mean(shps):+10.2f} | {stale_f}"
        )


if __name__ == "__main__":
    main()
