"""P4 F12 raw kline open=0 / invalid-row audit (read-only, column-pruned).

Scans ``Z:/prd/kline/day/*.parquet`` with only the required OHLCV columns and
classifies rows that would make ``raw_market_inputs`` fail validation (notably
``open=0.0`` -> "open is outside its valid range"). Writes a compact JSON and
an anomaly CSV under logs/p4_gates_20261227/.
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import date
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from scripts.research.neighborhood_validation import DEFAULT_BENCHMARK, load_index, slice_window
from scripts.research.walkforward_actions import build_execution_calendar
from scripts.research.walkforward_b4060_pit import _get_fold

COLS = ["code", "kline_time", "open", "high", "low", "close", "volume", "amount"]


def _f12_window() -> dict:
    """Reproduce the F12 fold execution window (signal + terminal buffer)."""
    fold = _get_fold("F12", "expanding")
    fi = np.load("logs/b4060_robust_20261226/fold_index/F12.npz", allow_pickle=True)
    _, days = slice_window(
        {"exp_ret": np.zeros(len(fi["dates"])), "true_ret": fi["true_ret"],
         "dates": fi["dates"], "codes": fi["codes"]},
        fold.test_start, fold.test_end,
    )
    idx_raw, _ = load_index("Z:/prd/kline_index/day", DEFAULT_BENCHMARK)
    idx_s = [x if isinstance(x, str) else str(np.datetime64(x, "D")) for x in idx_raw]
    cal = build_execution_calendar(
        idx_s, signal_start=date.fromisoformat(str(days[0])),
        signal_end=date.fromisoformat(str(days[-1])), buffer_days=3,
    )
    return {
        "signal_start": str(days[0]), "signal_end": str(days[-1]),
        "execution_end": str(cal[-1]), "calendar_start": str(cal[0]),
        "universe_codes": sorted({str(c) for c in np.unique(np.asarray(fi["codes"]))}),
    }


def _scan_file(args: tuple[str, str, str, str]) -> dict:
    path_s, _start_s, _end_s, cutoff_s = args
    path = Path(path_s)
    t0 = time.perf_counter()
    raw = path.read_bytes()
    table = pq.read_table(pa.BufferReader(raw), columns=COLS)
    code = str(table.column("code")[0].as_py()) if table.num_rows else path.stem
    days = np.asarray([str(x)[:10] for x in table.column("kline_time").to_pylist()])
    op = np.asarray(table.column("open").to_numpy(zero_copy_only=False), dtype=np.float64)
    hi = np.asarray(table.column("high").to_numpy(zero_copy_only=False), dtype=np.float64)
    lo = np.asarray(table.column("low").to_numpy(zero_copy_only=False), dtype=np.float64)
    cl = np.asarray(table.column("close").to_numpy(zero_copy_only=False), dtype=np.float64)
    vol = np.asarray(table.column("volume").to_numpy(zero_copy_only=False), dtype=np.float64)
    amt = np.asarray(table.column("amount").to_numpy(zero_copy_only=False), dtype=np.float64)

    def finite_ok(x):
        return np.isfinite(x)

    open_zero = (op == 0.0)
    open_bad = (~finite_ok(op)) | (op <= 0.0)
    ohlc_bad = ((~finite_ok(hi)) | (hi <= 0.0) | (~finite_ok(lo)) | (lo <= 0.0)
                | (~finite_ok(cl)) | (cl <= 0.0))
    # only evaluate consistency where all OHLC present positive
    ok_all = finite_ok(op) & (op > 0) & finite_ok(hi) & (hi > 0) & finite_ok(lo) & (lo > 0) & finite_ok(cl) & (cl > 0)
    range_bad = ok_all & ((hi < np.maximum.reduce([op, cl, lo])) | (lo > np.minimum.reduce([op, cl, hi])))
    vol_bad = (~finite_ok(vol)) | (vol < 0) | (np.abs(vol - np.round(vol)) > 1e-6)
    vol_mod = finite_ok(vol) & (vol >= 0) & (np.abs(vol - np.round(vol)) <= 1e-6) & (np.round(vol).astype(np.int64) % 100 != 0)
    amt_bad = (~finite_ok(amt)) | (amt < 0)
    zero_vol_pos_amt = finite_ok(vol) & (vol == 0) & finite_ok(amt) & (amt > 0)
    vwap_bad = np.zeros(len(days), dtype=bool)
    pos_vol = finite_ok(vol) & (vol > 0) & ok_all & finite_ok(amt)
    if pos_vol.any():
        # raw volume is in shares*100? input divides volume by 100 and amount by 1e5;
        # ratio amount/volume is scale-invariant for VWAP: (amt/1e5)/(vol/100)=amt/(vol*1000)
        vwap = amt[pos_vol] / (vol[pos_vol] * 1000.0)
        vwap_bad[pos_vol] = (vwap < lo[pos_vol] - 0.01) | (vwap > hi[pos_vol] + 0.01)

    cutoff_mask = days <= cutoff_s
    kind_masks = {
        "open_zero": open_zero, "open_nonpositive_or_nan": open_bad & ~open_zero,
        "ohlc_invalid": ohlc_bad, "ohlc_range_bad": range_bad,
        "volume_invalid": vol_bad, "volume_not_div100": vol_mod,
        "amount_invalid": amt_bad, "zero_vol_positive_amount": zero_vol_pos_amt,
        "vwap_outside_ohlc": vwap_bad,
    }
    anomalies = []
    for kind, mask in kind_masks.items():
        idxs = np.flatnonzero(cutoff_mask & mask)
        for i in idxs:
            anomalies.append({
                "code": code, "date": days[i], "kind": kind,
                "open": float(op[i]), "high": float(hi[i]), "low": float(lo[i]),
                "close": float(cl[i]), "volume": float(vol[i]), "amount": float(amt[i]),
            })
    return {"code": code, "file": str(path), "rows": int(table.num_rows),
            "anomalies": anomalies, "seconds": round(time.perf_counter() - t0, 3)}


def run(raw_dir: str, start: str, end: str, cutoff: str, workers: int,
        max_files: int | None = None, universe: set[str] | None = None,
        codes: list[str] | None = None) -> dict:
    files = sorted(Path(raw_dir).glob("*.parquet"))
    if codes:
        wanted = set(codes)
        files = [p for p in files if p.name.split(".")[0] in wanted or p.stem in wanted]
    if max_files:
        files = files[:max_files]
    tasks = [(str(p), start, end, cutoff) for p in files]
    all_anomalies: list[dict] = []
    file_secs = []
    per_code_files = 0
    t0 = time.perf_counter()
    if workers <= 1:
        for i, task in enumerate(tasks):
            res = _scan_file(task)
            all_anomalies.extend(res["anomalies"])
            file_secs.append(res["seconds"])
            per_code_files += 1
            if (i + 1) % 500 == 0:
                print(f"[f12] {i+1}/{len(tasks)} files {time.perf_counter()-t0:.1f}s", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futs = [pool.submit(_scan_file, task) for task in tasks]
            done = 0
            for fut in as_completed(futs):
                res = fut.result()
                all_anomalies.extend(res["anomalies"])
                file_secs.append(res["seconds"])
                per_code_files += 1
                done += 1
                if done % 500 == 0:
                    print(f"[f12] {done}/{len(tasks)} files {time.perf_counter()-t0:.1f}s", flush=True)
    for a in all_anomalies:
        a["in_2025_10_2026_09"] = bool(start <= a["date"] <= end)
        a["in_f12_universe"] = bool(universe and a["code"] in universe)
    in_main = [a for a in all_anomalies if a["in_2025_10_2026_09"]]
    open_zero_main = [a for a in in_main if a["kind"] == "open_zero"]
    open_zero_all = [a for a in all_anomalies if a["kind"] == "open_zero"]
    by_kind_main: dict[str, int] = {}
    by_kind_all: dict[str, int] = {}
    for a in in_main:
        by_kind_main[a["kind"]] = by_kind_main.get(a["kind"], 0) + 1
    for a in all_anomalies:
        by_kind_all[a["kind"]] = by_kind_all.get(a["kind"], 0) + 1
    codes_main = sorted({a["code"] for a in in_main})
    codes_open_zero_main = sorted({a["code"] for a in open_zero_main})
    codes_universe_affected = (sorted(set(codes_main) & universe) if universe else [])
    return {
        "raw_dir": raw_dir,
        "scan_range": [start, end], "cutoff": cutoff,
        "files_scanned": len(tasks),
        "rows": "not_aggregated",
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "per_file_seconds_mean": round(float(np.mean(file_secs)), 3) if file_secs else None,
        "anomalies_in_scan_range": len(in_main),
        "anomalies_in_scan_range_by_kind": by_kind_main,
        "open_zero_rows_in_scan_range": len(open_zero_main),
        "open_zero_codes_in_scan_range": codes_open_zero_main,
        "open_zero_samples": open_zero_main[:100],
        "anomalies_up_to_cutoff_all_time": len(all_anomalies),
        "anomalies_up_to_cutoff_by_kind": by_kind_all,
        "open_zero_rows_up_to_cutoff": len(open_zero_all),
        "codes_affected_in_scan_range": len(codes_main),
        "codes_affected_in_f12_universe": codes_universe_affected,
        "f12_universe_size": len(universe) if universe else None,
        "anomaly_samples": in_main[:200],
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="P4 F12 raw kline open=0 / invalid-row audit")
    p.add_argument("--raw-dir", default="Z:/prd/kline/day")
    p.add_argument("--start", default="2025-10-01")
    p.add_argument("--end", default="2026-09-30")
    p.add_argument("--cutoff", default="2026-10-12")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--max-files", type=int, default=None)
    p.add_argument("--codes", default=None, help="comma-separated codes for smoke test")
    p.add_argument("--out", default="logs/p4_gates_20261227/f12_open_audit.json")
    p.add_argument("--csv-out", default="logs/p4_gates_20261227/f12_open_anomalies.csv")
    args = p.parse_args(argv)
    win = _f12_window()
    universe = set(win["universe_codes"])
    cutoff = args.cutoff or win["execution_end"]
    codes = [c.strip() for c in args.codes.split(",")] if args.codes else None
    result = run(args.raw_dir, args.start, args.end, cutoff, args.workers,
                 args.max_files, universe, codes)
    result["f12_window"] = {k: v for k, v in win.items() if k != "universe_codes"}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    csv_path = Path(args.csv_out)
    rows = result["anomaly_samples"]
    if rows:
        with csv_path.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    print("wrote", out, "| in_scan_range=", result["anomalies_in_scan_range"],
          "open_zero_in_range=", result["open_zero_rows_in_scan_range"],
          "open_zero_up_to_cutoff=", result["open_zero_rows_up_to_cutoff"],
          "elapsed=", result["elapsed_sec"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
