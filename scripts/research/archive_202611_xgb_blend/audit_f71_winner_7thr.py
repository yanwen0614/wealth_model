"""Official 7-point threshold neighborhood + v2 §5 summary + C3 ledger union audit
on the pure-F71 winner (`seed_ens_3`).

Runs, per fold F1..F10:
  1. ``walkforward_eval --backtest`` on an explicit 7-threshold grid with
     ``--write-ledger`` so the primary (thr=800) point drops a ``ledger.jsonl``.
     ``--target-only`` is deliberately NOT passed: ``--summary`` later requires
     ``evaluation_scope == "full_grid"`` (rolling fields must exist).
  2. ``walkforward_eval --summary`` over the produced backtest.json files.
  3. ``c3_union_from_ledger`` on each fold's ledger to confirm the occupied-union
     peak (criterion #3) is <= 10 with ``validity == "ok"``.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from scripts.research.walkforward_folds_v2 import FOLD_NAMES_V2

PREDS_ROOT = Path("logs/exp_f71_hyperparam_plateau/preds/seed_ens_3")
OUT_ROOT = Path("logs/exp_f71_winner_7thr")
THRESHOLDS = ["790", "795", "798", "800", "802", "805", "810"]
PRIMARY_THRESHOLD = "800"


def _run_fold(fold: str) -> str:
    preds_path = PREDS_ROOT / f"{fold}.npz"
    bt_path = OUT_ROOT / fold / "backtest.json"
    if bt_path.exists():
        return fold
    cmd = [
        sys.executable, "-m", "scripts.research.walkforward_eval",
        "--fold-set", "v2",
        "--train_protocol", "half_year",
        "--fold", fold,
        "--preds", str(preds_path),
        "--backtest",
        "--thresholds", *THRESHOLDS,
        "--primary-threshold", PRIMARY_THRESHOLD,
        "--write-ledger",
        "--out-root", str(OUT_ROOT),
    ]
    for attempt in range(3):
        res = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
        if res.returncode == 0 and bt_path.exists():
            return fold
        if attempt == 2:
            raise RuntimeError(f"{fold} failed: {res.stderr[-800:]}")
        time.sleep(2.0 * (attempt + 1))
    return fold


def _c3_fold(fold: str) -> dict:
    ledger = OUT_ROOT / fold / "ledger.jsonl"
    c3 = subprocess.run(
        [sys.executable, "-m", "scripts.research.c3_union_from_ledger", "--ledger", str(ledger)],
        capture_output=True, text=True)
    return {"fold": fold, "returncode": c3.returncode, "stdout": c3.stdout, "stderr": c3.stderr}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--skip-backtest", action="store_true")
    args = parser.parse_args()

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    if not args.skip_backtest:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futs = [pool.submit(_run_fold, f) for f in FOLD_NAMES_V2]
            for fut in as_completed(futs):
                f = fut.result()
                print(f"  [7thr] done {f} ({time.perf_counter()-t0:.1f}s)", flush=True)

    # Stale marks across all folds (from primary target row semantics)
    stale_report = {}
    for f in FOLD_NAMES_V2:
        d = json.loads((OUT_ROOT / f / "backtest.json").read_text(encoding="utf-8"))
        prim = d.get("primary", {}).get("target", {})
        sem = prim.get("account_semantics", {})
        stale_report[f] = {
            "stale_mark_count": int(sem.get("stale_mark_count", 0)),
            "stale_marks": sem.get("stale_marks"),
            "price_basis": d.get("price_basis"),
            "st_verification": d.get("st_verification"),
            "formal_acceptance": d.get("formal_acceptance"),
        }

    # Official v2 §5 summary (#1-#9)
    cmd_sum = [
        sys.executable, "-m", "scripts.research.walkforward_eval",
        "--summary",
        "--fold-set", "v2",
        "--train_protocol", "half_year",
        "--thresholds", *THRESHOLDS,
        "--primary-threshold", PRIMARY_THRESHOLD,
        "--out-root", str(OUT_ROOT),
    ]
    sum_res = subprocess.run(cmd_sum, capture_output=True, text=True)
    print(sum_res.stdout, flush=True)
    if sum_res.returncode != 0:
        print(sum_res.stderr[-1500:], file=sys.stderr, flush=True)
        raise RuntimeError("walkforward_eval --summary failed")

    # C3 occupied-union audit from ledger.jsonl
    c3_rows = {}
    for f in FOLD_NAMES_V2:
        c3_rows[f] = _c3_fold(f)

    report = {
        "out_root": str(OUT_ROOT),
        "thresholds": [int(t) for t in THRESHOLDS],
        "primary_threshold": int(PRIMARY_THRESHOLD),
        "stale": stale_report,
        "summary_stdout": sum_res.stdout,
        "c3": c3_rows,
    }
    out_file = OUT_ROOT / "audit_report.json"
    out_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nAudit report -> {out_file}")

    print("\n=== C3 occupied-union peak per fold ===")
    for f in FOLD_NAMES_V2:
        rc = c3_rows[f]["returncode"]
        line = next((ln for ln in c3_rows[f]["stdout"].splitlines()
                     if "peak_union" in ln or "validity" in ln), "")
        print(f"  {f}: rc={rc} | {line.strip()}")


if __name__ == "__main__":
    main()
