"""Run official 7-point neighborhood stability & v2 §5 summary audit on ens_mlp_xgbexp_cnn (thr=800)."""
from __future__ import annotations

import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from scripts.research.walkforward_folds_v2 import FOLD_NAMES_V2

PREDS_ROOT = Path("logs/exp_round4_blend/ens_mlp_xgbexp_cnn")
OUT_ROOT = Path("logs/exp_round4_blend/ens_mlp_xgbexp_cnn_7thr")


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
            "--thresholds", "790", "795", "798", "800", "802", "805", "810",
            "--primary-threshold", "800",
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
    with ThreadPoolExecutor(max_workers=3) as pool:
        futs = [pool.submit(_run_fold, f) for f in FOLD_NAMES_V2]
        for fut in as_completed(futs):
            f = fut.result()
            print(f"  done {f} ({time.perf_counter()-t0:.1f}s)", flush=True)

    # Check stale marks on all folds
    for f in FOLD_NAMES_V2:
        d = json.loads((OUT_ROOT / f / "backtest.json").read_text(encoding="utf-8"))
        sem = d.get("account_semantics", {})
        stale_cnt = sem.get("stale_mark_count", 0)
        if stale_cnt:
            print(f"  [stale] {f}: stale_mark_count={stale_cnt}, stale_marks={sem.get('stale_marks')}")

    # Run official v2 --summary
    cmd_sum = [
        sys.executable, "-m", "scripts.research.walkforward_eval",
        "--summary",
        "--fold-set", "v2",
        "--train_protocol", "half_year",
        "--thresholds", "790", "795", "798", "800", "802", "805", "810",
        "--primary-threshold", "800",
        "--out-root", str(OUT_ROOT),
    ]
    subprocess.run(cmd_sum, check=True)


if __name__ == "__main__":
    main()
