"""Descriptive sample-proxy liquidity stress metrics from snap_daily_400.parquet.

Does not read raw snapshots; uses the 400-code sample daily panel only. This is a
sample proxy (not full-market) for F7/F12-style liquidity stress description.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_OUT = Path("logs/snapshot_probe_20261227")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--snap-file", default=str(DEFAULT_OUT / "snap_daily_400.parquet"))
    ap.add_argument("--out", default=str(DEFAULT_OUT / "liquidity_sample_proxy.json"))
    args = ap.parse_args()

    df = pd.read_parquet(args.snap_file)
    df["code"] = df["code"].astype(str)
    # limit flags: -1 invalid (pre_close<=0 etc), 0/1 otherwise
    for c in ("hit_high", "hit_low", "close_at_high", "close_at_low"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    valid = (df["pre_close"] > 0) & (df["n_T0"] > 0)
    d = df[valid].copy()
    d["broken_up"] = ((d["hit_high"] == 1) & (d["close_at_high"] != 1)).astype(float)
    d["sealed_down"] = (d["close_at_low"] == 1).astype(float)
    d["sealed_up"] = (d["close_at_high"] == 1).astype(float)
    daily = d.groupby("date").agg(
        n_stocks=("code", "nunique"),
        mean_ret=("ret_snap", "mean"),
        limit_up_touch_ratio=("hit_high", lambda s: float((s == 1).mean())),
        limit_down_touch_ratio=("hit_low", lambda s: float((s == 1).mean())),
        sealed_up_ratio=("sealed_up", "mean"),
        sealed_down_ratio=("sealed_down", "mean"),
        broken_up_ratio=("broken_up", "mean"),
        broken_vs_touch=("broken_up", lambda s: float(s.sum()) / max(float((d.loc[s.index, "hit_high"] == 1).sum()), 1.0)),
        spread_mean=("spread_mean", "mean"),
        spread_p90=("spread_mean", lambda s: float(np.nanpercentile(s.dropna(), 90)) if s.notna().any() else np.nan),
        rv_mean=("rv3s", "mean"),
        obi_l5_mean=("obi_l5_mean", "mean"),
        tail_ret_mean=("tail_ret", "mean"),
    ).reset_index()
    daily["spread_ma20"] = daily["spread_mean"].rolling(20, min_periods=5).mean()
    daily["spread_shock_ratio"] = daily["spread_mean"] / daily["spread_ma20"]
    daily["next_day_mean_ret"] = daily["mean_ret"].shift(-1)
    # Spearman correlation with next-day sample equal-weight return
    corr = {}
    for col in ["sealed_down_ratio", "broken_up_ratio", "limit_up_touch_ratio",
                "spread_mean", "spread_shock_ratio", "rv_mean", "obi_l5_mean"]:
        x = daily[[col, "next_day_mean_ret"]].dropna()
        corr[col] = round(float(x[col].corr(x["next_day_mean_ret"], method="spearman")), 4) if len(x) > 5 else None
    windows = {"F7": ("20240102", "20240331"), "F12": ("20260401", "20260930"),
               "F8_OOD1M": ("20240401", "20261216")}
    summary = {}
    for name, (lo, hi) in windows.items():
        w = daily[(daily["date"] >= int(lo)) & (daily["date"] <= int(hi))]
        if len(w) == 0:
            summary[name] = {"n_days": 0}
            continue
        top_events = w.sort_values("spread_shock_ratio", ascending=False).head(3)
        summary[name] = {
            "n_days": int(len(w)),
            "mean_sealed_down_ratio": round(float(w["sealed_down_ratio"].mean()), 5),
            "max_sealed_down_ratio": round(float(w["sealed_down_ratio"].max()), 5),
            "mean_broken_up_ratio": round(float(w["broken_up_ratio"].mean()), 5),
            "max_broken_up_ratio": round(float(w["broken_up_ratio"].max()), 5),
            "max_spread_shock_ratio": round(float(w["spread_shock_ratio"].max()), 4),
            "worst_spread_shock_dates": [
                {"date": int(r.date), "spread_shock_ratio": round(float(r.spread_shock_ratio), 4),
                 "sealed_down_ratio": round(float(r.sealed_down_ratio), 4),
                 "broken_up_ratio": round(float(r.broken_up_ratio), 4),
                 "next_day_mean_ret": None if pd.isna(r.next_day_mean_ret) else round(float(r.next_day_mean_ret), 4)}
                for r in top_events.itertuples()
            ],
            "max_sealed_down_date": int(w.loc[w["sealed_down_ratio"].idxmax(), "date"]),
            "max_broken_up_date": int(w.loc[w["broken_up_ratio"].idxmax(), "date"]),
        }
    out = {
        "scope": "400-code stratified sample proxy only (not full market; 2024-01-02..2026-12-16)",
        "n_codes": int(d["code"].nunique()),
        "n_days": int(len(daily)),
        "spearman_next_day_sample_mean_ret": corr,
        "windows": summary,
        "daily_csv": str(Path(args.out).with_name("liquidity_sample_daily.csv")),
    }
    daily.to_csv(Path(args.out).with_name("liquidity_sample_daily.csv"), index=False)
    Path(args.out).write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
