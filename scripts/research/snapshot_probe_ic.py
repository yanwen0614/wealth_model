"""Incremental IC probe for daily snapshot features vs B4060_robust_v2, range F8-OOD_1M.

Range (explicit): 2024-04-01 .. 2026-12-18 only. Sub-periods for stability:
  P1 = F8-F10 (2024-04-01 .. 2025-09-30)
  P2 = F11-F13_POST (2025-10-01 .. 2026-12-18)
  P3 = OOD_1M (2026-11-19 .. 2026-12-18, OOD_1M fold raw preds)
  Full = P1 + P2 (non-overlapping folds F8,F9,F10,F11,F12,F13_POST)

Forward returns are open-to-open T+1 style, aligned with panel y5/y10/y20:
  H5_y / H10_y / H20_y = panel y5 / y10 / y20 (verified open[t+1+h]/open[t+1]-1);
  H1_cc/H3_cc/H5_cc/H10_cc = close-to-close future returns from panel ret_1d;
  H5_oo/H10_oo = open-to-open reconstructed from ret_1d + gap_1d (should match y5/y10).

IC definitions (daily cross-section, sample stocks only):
  raw IC     : Spearman(feature, future_return)
  partial IC : partial Spearman(feature, future_return | baseline_score), where the
               baseline score is the B4060_robust_v2 10-seed ensemble
               (0.4*exp_fix100 + 0.6*hy_fix60, daily rank within probe pool).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_OUT = Path("logs/snapshot_probe_20261227")
DEFAULT_PANEL = Path("tmp/new_data_20261226/panel_cache")
DEFAULT_PREDS = Path("logs/b4060_robust_20261226")

SEEDS = (42, 123, 2024, 7, 99, 777, 11, 29, 53, 89)
FOLDS_FULL = ("F8", "F9", "F10", "F11", "F12", "F13_POST")
FOLD_OOD = "OOD_1M"
P1_RANGE = ("2024-04-01", "2025-09-30")
P2_RANGE = ("2025-10-01", "2026-12-18")
P3_RANGE = ("2026-11-19", "2026-12-18")
FULL_RANGE = ("2024-04-01", "2026-12-18")

HORIZONS = ["H1_cc", "H3_cc", "H5_cc", "H10_cc",
            "H1_oo", "H3_oo", "H5_oo", "H10_oo", "H5_y", "H10_y",
            "H1_oc", "H3_oc", "H5_oc", "H10_oc", "H20_y"]
GATE_HORIZONS = ["H1_cc", "H3_cc", "H5_cc", "H10_cc", "H5_y", "H10_y"]
EXEC_HORIZONS = ["H1_oo", "H3_oo", "H5_oo", "H10_oo", "H5_y", "H10_y",
                 "H1_oc", "H3_oc", "H5_oc", "H10_oc"]
GATE_MIN_FULL_PARTIAL = 0.010
GATE_MIN_FULL_T = 2.5
MIN_STOCKS_PER_DAY = 30

FEATURE_COLS = [
    "obi_l1_mean", "obi_l5_mean", "obi_l5_last", "obi_l5_std", "obi_val1_mean",
    "spread_mean", "spread_last", "spread_std", "spread_max", "spread_preclose_mean",
    "depth_log_mean", "depth_churn",
    "avg_trade_amount_log", "avg_trade_volume_log",
    "rv3s", "skew_intraday", "updown_vol_ratio", "signed_vol_ratio",
    "amount_log", "trade_count_log",
    "tail_ret", "tail_vol_share", "tail_obi_mean", "tail_spread_mean", "rv_tail",
    "close_auction_obi", "close_auction_vol_share", "close_auction_spread",
    "auction_ret", "auction_obi", "auction_spread", "auction_vol_share",
    "auction_trade_amount_log", "auction_num_trades_log",
]


def _date_int(arr: np.ndarray) -> np.ndarray:
    return pd.to_datetime(pd.Series(arr)).dt.strftime("%Y%m%d").astype(int).to_numpy()


def load_labels_and_extra(panel_dir: Path, sample_codes: list[str]) -> pd.DataFrame:
    """Load panel_cache sample rows and build wide forward-return labels."""
    dates = np.load(panel_dir / "dates.npy")
    codes = np.load(panel_dir / "codes.npy")
    meta = json.loads((panel_dir / "meta.json").read_text(encoding="utf-8"))
    ex = meta["extra_cols"]
    i_ret = ex.index("ret_1d"); i_gap = ex.index("gap_1d")
    i_amtr = ex.index("cs_log_amt_20d"); i_mc = ex.index("log_mktcap"); i_cmc = ex.index("cs_log_mktcap")
    i_lpr = ex.index("log_raw_price"); i_lamt = ex.index("log_amt_20d")
    i_turn = ex.index("turnover_1d"); i_illiq = ex.index("cs_illiq_20d")
    cols = [i_ret, i_gap, i_amtr, i_mc, i_cmc, i_lpr, i_lamt, i_turn, i_illiq]
    sample_set = np.array(sorted(sample_codes))
    i0 = int(np.searchsorted(dates, np.datetime64("2024-01-01", "D"), side="left"))
    i1 = len(dates)
    d_s = dates[i0:i1]
    c_s = codes[i0:i1]
    # codes is fixed-length unicode array; direct np.isin is fine (~11M rows sliced)
    m = np.isin(c_s, sample_set)
    rows_idx = np.flatnonzero(m)
    # convert to global indices for X_extra fancy read (contiguous range is large, read columns then index)
    x_ext = np.load(panel_dir / "X_extra.npy", mmap_mode="r")
    x_slice = np.asarray(x_ext[i0:i1, cols], dtype=np.float32)
    y5 = np.load(panel_dir / "y5.npy", mmap_mode="r")[i0:i1]
    y10 = np.load(panel_dir / "y10.npy", mmap_mode="r")[i0:i1]
    y20 = np.load(panel_dir / "y20.npy", mmap_mode="r")[i0:i1]
    df = pd.DataFrame({
        "date": _date_int(d_s[rows_idx]),
        "code": np.asarray(c_s[rows_idx]).astype(str),
        "ret_1d": x_slice[rows_idx, 0].astype(np.float64),
        "gap_1d": x_slice[rows_idx, 1].astype(np.float64),
        "cs_log_amt_20d": x_slice[rows_idx, 2],
        "log_mktcap": x_slice[rows_idx, 3],
        "cs_log_mktcap": x_slice[rows_idx, 4],
        "log_raw_price": x_slice[rows_idx, 5],
        "log_amt_20d": x_slice[rows_idx, 6],
        "turnover_1d": x_slice[rows_idx, 7],
        "cs_illiq_20d": x_slice[rows_idx, 8],
        "y5": np.asarray(y5[rows_idx], dtype=np.float64),
        "y10": np.asarray(y10[rows_idx], dtype=np.float64),
        "y20": np.asarray(y20[rows_idx], dtype=np.float64),
    })
    del x_slice
    # wide pivots (dates x codes) for future return construction
    df = df.sort_values(["code", "date"])
    wide_ret = df.pivot(index="date", columns="code", values="ret_1d").sort_index()
    wide_gap = df.pivot(index="date", columns="code", values="gap_1d").sort_index()
    dates_u = wide_ret.index.to_numpy()
    R = wide_ret.to_numpy(dtype=np.float64)
    G = wide_gap.to_numpy(dtype=np.float64)
    nD, nC = R.shape
    labels = {}
    # close-to-close future H1,H3,H5,H10: prod_{u=t+1..t+h}(1+ret[u]) - 1
    for h in (1, 3, 5, 10):
        arr = np.full((nD, nC), np.nan)
        if nD > h:
            prod = np.ones((nD - h, nC))
            for u in range(1, h + 1):
                prod *= (1.0 + R[u:nD - h + u])
            arr[:nD - h] = prod - 1.0
        labels[f"H{h}_cc"] = arr
    # open-to-open from ret_1d + gap_1d for h=1,3,5,10:
    # open[t+1+h]/open[t+1]-1 = prod_{u=t+1..t+h}(1+ret[u])*(1+gap[t+h+1])/(1+gap[t+1])-1
    for h in (1, 3, 5, 10):
        arr = np.full((nD, nC), np.nan)
        if nD > h + 1:
            prod = np.ones((nD - h - 1, nC))
            for u in range(1, h + 1):
                prod *= (1.0 + R[u:nD - h - 1 + u])
            arr[:nD - h - 1] = prod * (1.0 + G[h + 1:nD]) / (1.0 + G[1:nD - h]) - 1.0
        labels[f"H{h}_oo"] = arr
    # executable open-to-close: buy at t+1 open, sell at t+h close:
    # close[t+h]/open[t+1]-1 = prod_{u=t+1..t+h}(1+ret[u])/(1+gap[t+1])-1
    for h in (1, 3, 5, 10):
        arr = np.full((nD, nC), np.nan)
        if nD > h:
            prod = np.ones((nD - h, nC))
            for u in range(1, h + 1):
                prod *= (1.0 + R[u:nD - h + u])
            arr[:nD - h] = prod / (1.0 + G[1:nD - h + 1]) - 1.0
        labels[f"H{h}_oc"] = arr

    # long label frame
    long_parts = []
    date_flat = np.repeat(dates_u, nC)
    code_flat = np.tile(wide_ret.columns.to_numpy(), nD)
    base_cols = ["ret_1d", "gap_1d", "cs_log_amt_20d", "log_mktcap", "cs_log_mktcap",
                 "log_raw_price", "log_amt_20d", "turnover_1d", "cs_illiq_20d"]
    out = df[["date", "code"] + base_cols + ["y5", "y10", "y20"]].copy()
    # merge reconstructed labels on date/code using pivot long construction
    lab_df = pd.DataFrame({"date": date_flat, "code": code_flat})
    for name, arr in labels.items():
        lab_df[name] = arr.reshape(-1)
    out = out.merge(lab_df, on=["date", "code"], how="left", validate="one_to_one")
    out = out.rename(columns={"y5": "H5_y", "y10": "H10_y", "y20": "H20_y"})
    return out


def load_baseline_scores(preds_root: Path, sample_codes: list[str], folds: tuple[str, ...]) -> pd.DataFrame:
    sample_set = set(sample_codes)
    parts = []
    for fn in folds:
        fi = np.load(preds_root / "fold_index" / f"{fn}.npz", allow_pickle=True)
        d = fi["dates"]
        c = np.asarray(fi["codes"]).astype(str)
        mask = np.isin(c, np.array(sorted(sample_set)))
        if not mask.any():
            continue
        d_sub = _date_int(d[mask])
        c_sub = c[mask]

        def _ens(arm: str) -> np.ndarray:
            acc = np.zeros(int(mask.sum()), dtype=np.float64)
            for s in SEEDS:
                a = np.load(preds_root / "raw_preds" / arm / fn / f"s{s}.npy")
                acc += a[mask].astype(np.float64)
            return acc / len(SEEDS)

        pe = _ens("exp_fix100"); ph = _ens("hy_fix60")
        tdf = pd.DataFrame({"date": d_sub, "re": pe, "rh": ph})
        re = tdf.groupby("date")["re"].rank(pct=True) - 0.5
        rh = tdf.groupby("date")["rh"].rank(pct=True) - 0.5
        blend = 0.4 * re.to_numpy() + 0.6 * rh.to_numpy()
        sc = pd.DataFrame({"date": d_sub, "blend": blend})
        sc["base_score"] = sc.groupby("date")["blend"].rank(pct=True) - 0.5
        parts.append(pd.DataFrame({"date": d_sub, "code": c_sub, "base_score": sc["base_score"].to_numpy(),
                                   "fold": fn}))
    return pd.concat(parts, ignore_index=True)


def _daily_ic_stats(panel: pd.DataFrame, feature_cols: list[str], horizons: list[str],
                    min_stocks: int) -> dict:
    """Compute daily raw & partial Spearman IC stats per feature x horizon."""
    stats = {h: {f: {"raw": [], "partial": [], "dates": []} for f in feature_cols}
             for h in horizons}
    base_ic = {h: [] for h in horizons}
    n_days_used = {h: 0 for h in horizons}
    for date, g in panel.groupby("date", sort=True):
        if len(g) < min_stocks:
            continue
        f_rank = g[feature_cols].rank(pct=True, method="average").to_numpy(dtype=np.float64)
        y_rank = g[horizons].rank(pct=True, method="average").to_numpy(dtype=np.float64)
        b_rank = g["base_score"].rank(pct=True, method="average").to_numpy(dtype=np.float64)
        n = len(g)
        for k, h in enumerate(horizons):
            y = y_rank[:, k]
            vis_y = np.isfinite(y) & np.isfinite(b_rank)
            if vis_y.sum() < min_stocks:
                continue
            n_days_used[h] += 1
            # baseline raw IC
            yc = y[vis_y] - y[vis_y].mean(); bc = b_rank[vis_y] - b_rank[vis_y].mean()
            den_b = np.sqrt(np.sum(yc ** 2) * np.sum(bc ** 2))
            base_ic[h].append(float(np.sum(yc * bc) / den_b) if den_b > 0 else np.nan)
            for j, f in enumerate(feature_cols):
                x = f_rank[:, j]
                m = vis_y & np.isfinite(x)
                if m.sum() < min_stocks:
                    continue
                xv = x[m]; yv = y[m]; bv = b_rank[m]
                xc = xv - xv.mean(); yc = yv - yv.mean(); bc = bv - bv.mean()
                xx = np.sum(xc ** 2); yy = np.sum(yc ** 2); bb = np.sum(bc ** 2)
                xy = np.sum(xc * yc); xb = np.sum(xc * bc); yb = np.sum(yc * bc)
                if xx <= 0 or yy <= 0:
                    continue
                raw = xy / np.sqrt(xx * yy)
                if bb > 0:
                    xr = xx - xb * xb / bb
                    yr = yy - yb * yb / bb
                    if xr > 0 and yr > 0:
                        partial = (xy - xb * yb / bb) / np.sqrt(xr * yr)
                    else:
                        partial = np.nan
                else:
                    partial = np.nan
                if np.isfinite(raw):
                    stats[h][f]["raw"].append(float(raw))
                if np.isfinite(partial):
                    stats[h][f]["partial"].append(float(partial))
                stats[h][f]["dates"].append(int(date))
    out = {"n_days": n_days_used, "base_ic": {}, "features": {}}
    for h in horizons:
        b = np.array(base_ic[h], dtype=np.float64)
        out["base_ic"][h] = _summ(b)
    for h in horizons:
        out["features"][h] = {}
        for f in feature_cols:
            r = np.array(stats[h][f]["raw"], dtype=np.float64)
            p = np.array(stats[h][f]["partial"], dtype=np.float64)
            out["features"][h][f] = {"raw": _summ(r), "partial": _summ(p)}
    out["min_days_horizon"] = {h: int(n_days_used[h]) for h in horizons}
    return out


def _summ(a: np.ndarray) -> dict:
    a = a[np.isfinite(a)]
    if len(a) == 0:
        return {"mean": None, "t": None, "std": None, "pos_frac": None, "n": 0}
    mean = float(a.mean())
    std = float(a.std(ddof=1)) if len(a) > 1 else 0.0
    t = mean / (std / np.sqrt(len(a))) if std > 0 else None
    return {"mean": round(mean, 6), "t": round(t, 4) if t is not None else None,
            "std": round(std, 6), "pos_frac": round(float((a > 0).mean()), 4), "n": int(len(a))}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--snap-file", default=str(DEFAULT_OUT / "snap_daily_400.parquet"))
    ap.add_argument("--codes-file", default=str(DEFAULT_OUT / "sample_codes.txt"))
    ap.add_argument("--panel-dir", default=str(DEFAULT_PANEL))
    ap.add_argument("--preds-root", default=str(DEFAULT_PREDS))
    ap.add_argument("--out", default=str(DEFAULT_OUT / "ic_probe_result.json"))
    ap.add_argument("--min-stocks", type=int, default=MIN_STOCKS_PER_DAY)
    args = ap.parse_args()

    sample_codes = [x.strip() for x in Path(args.codes_file).read_text(encoding="utf-8").splitlines() if x.strip()]
    snap = pd.read_parquet(args.snap_file)
    snap["code"] = snap["code"].astype(str)
    snap = snap[snap["code"].isin(set(sample_codes))]
    feat_cols = [c for c in FEATURE_COLS if c in snap.columns]
    print(f"[ic] snap rows={len(snap)} codes={snap['code'].nunique()} features={len(feat_cols)}", flush=True)
    panel = load_labels_and_extra(Path(args.panel_dir), sample_codes)
    print(f"[ic] panel sample rows={len(panel)}", flush=True)
    base_full = load_baseline_scores(Path(args.preds_root), sample_codes, FOLDS_FULL)
    base_ood = load_baseline_scores(Path(args.preds_root), sample_codes, (FOLD_OOD,))
    print(f"[ic] baseline full rows={len(base_full)} ood rows={len(base_ood)}", flush=True)
    merged = panel.merge(snap, on=["date", "code"], how="inner", validate="one_to_one")
    merged = merged[(merged["date"] >= int(FULL_RANGE[0].replace("-", ""))) &
                    (merged["date"] <= int(FULL_RANGE[1].replace("-", "")))]
    if "n_T0" in merged.columns:
        merged = merged[merged["n_T0"] >= 100]
    merged = merged.merge(base_full[["date", "code", "base_score", "fold"]], on=["date", "code"], how="left",
                          validate="one_to_one")
    print(f"[ic] merged rows={len(merged)} dates={merged['date'].nunique()} missing_base={int(merged['base_score'].isna().sum())}", flush=True)

    horizon_list = [h for h in HORIZONS if h in merged.columns]
    # build period frames
    p1_lo, p1_hi = int(P1_RANGE[0].replace("-", "")), int(P1_RANGE[1].replace("-", ""))
    p2_lo, p2_hi = int(P2_RANGE[0].replace("-", "")), int(P2_RANGE[1].replace("-", ""))
    p3_lo, p3_hi = int(P3_RANGE[0].replace("-", "")), int(P3_RANGE[1].replace("-", ""))
    merged_full = merged[merged["base_score"].notna()].copy()
    merged_ood = merged[(merged["date"] >= p3_lo) & (merged["date"] <= p3_hi)].drop(columns=["base_score", "fold"]).merge(
        base_ood[["date", "code", "base_score"]], on=["date", "code"], how="inner", validate="one_to_one")
    period_frames = {
        "full_F8_OOD1M": merged_full,
        "P1_F8_F10": merged_full[(merged_full["date"] >= p1_lo) & (merged_full["date"] <= p1_hi)],
        "P2_F11_F13POST": merged_full[(merged_full["date"] >= p2_lo) & (merged_full["date"] <= p2_hi)],
        "P3_OOD_1M": merged_ood,
    }
    result = {"range": {"full": FULL_RANGE, "P1": P1_RANGE, "P2": P2_RANGE, "P3": P3_RANGE},
              "gate": {"horizons": GATE_HORIZONS, "min_full_partial_ic": GATE_MIN_FULL_PARTIAL,
                       "min_full_t": GATE_MIN_FULL_T, "require_positive_subperiods": ["P1_F8_F10", "P2_F11_F13POST", "P3_OOD_1M"],
                       "min_stocks_per_day": args.min_stocks},
              "data_counts": {"snap_rows": int(len(snap)), "merged_rows": int(len(merged_full)),
                              "n_dates_full": int(merged_full["date"].nunique()),
                              "n_codes": int(merged_full["code"].nunique())},
              "periods": {}}
    for pname, frame in period_frames.items():
        print(f"[ic] period {pname}: rows={len(frame)} dates={frame['date'].nunique()}", flush=True)
        stats = _daily_ic_stats(frame, feat_cols, horizon_list, args.min_stocks)
        result["periods"][pname] = stats
    # gate evaluation
    passes = []
    best = []
    for f in feat_cols:
        for h in GATE_HORIZONS:
            if h not in horizon_list:
                continue
            full = result["periods"]["full_F8_OOD1M"]["features"][h][f]["partial"]
            p1 = result["periods"]["P1_F8_F10"]["features"][h][f]["partial"]
            p2 = result["periods"]["P2_F11_F13POST"]["features"][h][f]["partial"]
            p3 = result["periods"]["P3_OOD_1M"]["features"][h][f]["partial"]
            vals = [full["mean"], p1["mean"], p2["mean"], p3["mean"]]
            key = {"feature": f, "horizon": h, "full_mean": full["mean"], "full_t": full["t"],
                   "p1_mean": p1["mean"], "p2_mean": p2["mean"], "p3_mean": p3["mean"]}
            if all(v is not None for v in vals):
                ok = (full["mean"] >= GATE_MIN_FULL_PARTIAL and (full["t"] is not None and full["t"] >= GATE_MIN_FULL_T)
                      and p1["mean"] > 0 and p2["mean"] > 0 and p3["mean"] > 0)
                if ok:
                    passes.append(key)
                min_sub = min(p1["mean"], p2["mean"], p3["mean"])
                best.append((min_sub, full["mean"], key))
    best.sort(key=lambda x: (-x[0], -x[1]))
    result["gate_results"] = {"passed": passes, "n_passed": len(passes),
                              "top_by_min_subperiod_partial": [b[2] for b in best[:10]]}
    result["verdict"] = "PASS_FEATURE_SIGNAL" if passes else "FALSIFIED_NO_STABLE_POSITIVE_INCREMENTAL_IC"
    # executable-horizon diagnostic (open-to-open / open-to-close, no overnight t->t+1)
    exec_passes = []
    exec_rows = []
    for f in feat_cols:
        for h in EXEC_HORIZONS:
            if h not in horizon_list:
                continue
            full = result["periods"]["full_F8_OOD1M"]["features"][h][f]["partial"]
            p1 = result["periods"]["P1_F8_F10"]["features"][h][f]["partial"]
            p2 = result["periods"]["P2_F11_F13POST"]["features"][h][f]["partial"]
            p3 = result["periods"]["P3_OOD_1M"]["features"][h][f]["partial"]
            vals = [full["mean"], p1["mean"], p2["mean"], p3["mean"]]
            row = {"feature": f, "horizon": h, "full_mean": full["mean"], "full_t": full["t"],
                   "p1_mean": p1["mean"], "p2_mean": p2["mean"], "p3_mean": p3["mean"],
                   "raw_full_mean": result["periods"]["full_F8_OOD1M"]["features"][h][f]["raw"]["mean"]}
            if all(v is not None for v in vals):
                ok = (full["mean"] >= GATE_MIN_FULL_PARTIAL and (full["t"] is not None and full["t"] >= GATE_MIN_FULL_T)
                      and p1["mean"] > 0 and p2["mean"] > 0 and p3["mean"] > 0)
                row["passes_gate"] = bool(ok)
                if ok:
                    exec_passes.append(row)
                exec_rows.append(row)
    exec_rows.sort(key=lambda r: (-(r["full_mean"] if r["full_mean"] is not None else -99), -r["full_t"] if r["full_t"] is not None else 0))
    result["executable_check"] = {
        "definition": {
            "oo": "buy t+1 open, sell t+1+h open (open[t+1+h]/open[t+1]-1, h=1,3,5,10), fees before cost; H5_y/H10_y are identical panel y5/y10",
            "oc": "buy t+1 open, sell t+h close (close[t+h]/open[t+1]-1, h=1,3,5,10), fees before cost",
            "signal_timing": "features known at t close (15:00); entry at t+1 open; no t->t+1 overnight captured",
        },
        "horizons": EXEC_HORIZONS,
        "n_passed": len(exec_passes),
        "passed": exec_passes,
        "top_rows": exec_rows[:20],
        "verdict": "PASS_EXECUTABLE" if exec_passes else "FALSIFIED_NO_EXECUTABLE_INCREMENTAL_IC",
    }
    # print concise summary
    print(f"[ic] verdict={result['verdict']} n_passed={len(passes)}", flush=True)
    print(f"[ic] executable verdict={result['executable_check']['verdict']} n_passed={len(exec_passes)}", flush=True)
    for r in exec_rows[:10]:
        print("  exec top:", json.dumps(r, ensure_ascii=False), flush=True)
    for b in best[:8]:
        print("  top:", json.dumps(b[2], ensure_ascii=False), flush=True)
    for f in feat_cols:
        if any(p["feature"] == f for p in passes):
            print("  PASS:", f, flush=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[ic] wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
