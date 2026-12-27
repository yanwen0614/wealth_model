"""Stratified sample selection for the 2024-2026 snapshot L2 probe.

Draws 400 securities (size tercile x liquidity tercile, ~44/45 per cell) from the
5,215-code PIT panel cache, restricted to codes with a ``Z:/dev/snapshot`` dir.
Size/liquidity scores are per-code medians over F8-OOD_1M (2024-04-01..2026-12-18),
using panel_cache X_extra ``log_mktcap`` and ``log_amt_20d``.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_PANEL = Path("tmp/new_data_20261226/panel_cache")
DEFAULT_SNAP = Path("Z:/dev/snapshot")
DEFAULT_OUT = Path("logs/snapshot_probe_20261227")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel-dir", default=str(DEFAULT_PANEL))
    ap.add_argument("--snap-dir", default=str(DEFAULT_SNAP))
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT))
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--seed", type=int, default=20261227)
    ap.add_argument("--start", default="2024-04-01")
    ap.add_argument("--end", default="2026-12-18")
    args = ap.parse_args()

    panel = Path(args.panel_dir)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    meta = json.loads((panel / "meta.json").read_text(encoding="utf-8"))
    ex_cols = meta["extra_cols"]
    i_mc = ex_cols.index("log_mktcap")
    i_amt = ex_cols.index("log_amt_20d")

    dates = np.load(panel / "dates.npy")
    codes = np.load(panel / "codes.npy")
    i0 = int(np.searchsorted(dates, np.datetime64(args.start, "D"), side="left"))
    i1 = int(np.searchsorted(dates, np.datetime64(args.end, "D"), side="right"))
    x_ext = np.load(panel / "X_extra.npy", mmap_mode="r")
    sub = np.asarray(x_ext[i0:i1, [i_mc, i_amt]], dtype=np.float64)
    df = pd.DataFrame({"code": np.asarray(codes[i0:i1]).astype(str),
                       "log_mktcap": sub[:, 0], "log_amt_20d": sub[:, 1],
                       "date": np.asarray(dates[i0:i1])})
    per = df.groupby("code", sort=True).agg(
        median_log_mktcap=("log_mktcap", "median"),
        median_log_amt_20d=("log_amt_20d", "median"),
        n_panel_days=("date", "nunique"),
    ).reset_index()

    snap_codes = {d for d in os.listdir(args.snap_dir)
                  if os.path.isdir(os.path.join(args.snap_dir, d)) and len(d) == 9 and d[6] == "."}
    per = per[per["code"].isin(snap_codes)].dropna(subset=["median_log_mktcap", "median_log_amt_20d"]).copy()
    per = per.sort_values("code").reset_index(drop=True)

    # Balanced tercile x tercile strata on median market cap and median amount.
    per["size_tercile"] = pd.qcut(per["median_log_mktcap"], 3, labels=["small", "mid", "large"])
    per["liq_tercile"] = pd.qcut(per["median_log_amt_20d"], 3, labels=["low_liq", "mid_liq", "high_liq"])
    per["stratum"] = per["size_tercile"].astype(str) + "__" + per["liq_tercile"].astype(str)

    rng = np.random.default_rng(args.seed)
    strata = sorted(per["stratum"].unique())
    n_total = min(args.n, len(per))
    base = n_total // len(strata)
    rem = n_total - base * len(strata)
    alloc = {s: base + (1 if i < rem else 0) for i, s in enumerate(strata)}
    picked = []
    for s in strata:
        g = per[per["stratum"] == s].sort_values("code")
        k = min(alloc[s], len(g))
        idx = rng.choice(len(g), size=k, replace=False)
        picked.append(g.iloc[np.sort(idx)])
    sample = pd.concat(picked, ignore_index=True)
    sample["code_rank"] = np.arange(len(sample))

    sample.to_csv(out / "sample_codes.csv", index=False)
    (out / "sample_codes.txt").write_text("\n".join(sample["code"].tolist()) + "\n", encoding="utf-8")
    summary = {
        "n_requested": args.n, "n_selected": int(len(sample)), "seed": args.seed,
        "start": args.start, "end": args.end,
        "candidate_codes": int(len(per)),
        "date_window": [args.start, args.end],
        "by_stratum": {s: int((sample["stratum"] == s).sum()) for s in strata},
        "size_tercile_edges_log_mktcap": [float(x) for x in
                                          per["median_log_mktcap"].quantile([0, 1/3, 2/3, 1]).tolist()],
        "liq_tercile_edges_log_amt_20d": [float(x) for x in
                                          per["median_log_amt_20d"].quantile([0, 1/3, 2/3, 1]).tolist()],
        "median_log_mktcap_range": [float(sample["median_log_mktcap"].min()),
                                     float(sample["median_log_mktcap"].max())],
        "median_log_amt_20d_range": [float(sample["median_log_amt_20d"].min()),
                                      float(sample["median_log_amt_20d"].max())],
    }
    (out / "sample_meta.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
