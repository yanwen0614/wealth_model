"""Round 3A: Test tighter exit thresholds (150/200/300/600) and --st-filter on Round 2 best signals."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from scripts.research.walkforward_folds_v2 import FOLD_NAMES_V2

ROUND2_ROOT = Path("logs/exp_round2_signals")
DEFAULT_OUT_ROOT = Path("logs/exp_round3_exec")


def _run_one(arm: str, fold: str, st_filter: bool, out_root: Path) -> tuple[str, str, list[dict]]:
    preds_path = ROUND2_ROOT / arm / fold / "preds.npz"
    tag = f"{arm}_st" if st_filter else arm
    out_dir = out_root / tag
    cmd = [
        sys.executable, "-m", "scripts.research.walkforward_eval",
        "--fold-set", "v2",
        "--train_protocol", "half_year",
        "--fold", fold,
        "--preds", str(preds_path),
        "--backtest",
        "--thresholds", "150", "200", "300", "600",
        "--primary-threshold", "200",
        "--out-root", str(out_dir),
    ]
    if st_filter:
        cmd.append("--st-filter")
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    bt = json.loads((out_dir / fold / "backtest.json").read_text(encoding="utf-8"))
    rows = bt["grid"]["target"]
    return tag, fold, rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    args = parser.parse_args()

    t0 = time.perf_counter()
    args.out_root.mkdir(parents=True, exist_ok=True)
    tasks = []
    for arm in ("ens_xgb_cnn_5050", "ens_trees_only"):
        for st_filter in (False, True):
            for fold in FOLD_NAMES_V2:
                tasks.append((arm, fold, st_filter))

    print(f"Running {len(tasks)} multi-threshold backtests with {args.workers} workers...", flush=True)
    results: dict[str, dict[str, list[dict]]] = {}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(_run_one, a, f, s, args.out_root) for a, f, s in tasks]
        for fut in as_completed(futs):
            tag, fold, rows = fut.result()
            results.setdefault(tag, {})[fold] = rows

    print(f"Finished in {time.perf_counter() - t0:.1f}s\n", flush=True)
    summary_path = args.out_root / "summary_round3_exec.json"
    summary_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    for tag, fold_map in sorted(results.items()):
        print(f"=== {tag} ===")
        thresholds = [r["target_size"] + r["sell_buffer"] for r in fold_map["F1"]]
        for idx, thr in enumerate(thresholds):
            passes = 0
            anns, excs, mdds = [], [], []
            for f in FOLD_NAMES_V2:
                r = fold_map[f][idx]
                ann = r["annual"]
                exc = r["excess"]
                mdds.append(r["max_drawdown"])
                anns.append(ann)
                excs.append(exc)
                if ann >= 0 and exc > 0:
                    passes += 1
            print(f"  thr={thr:3d}: {passes:2d}/10 pass | med_ann={np.median(anns)*100:+6.2f}% | "
                  f"med_exc={np.median(excs)*100:+6.2f}pp | med_mdd={np.median(mdds)*100:5.2f}%")


if __name__ == "__main__":
    main()
