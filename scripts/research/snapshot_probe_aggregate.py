"""Aggregate 3-second L2 snapshots into daily micro-structure features.

Reads one security-year parquet at a time with selected columns only, aggregates each
trading day causally (all fields are known at/after the 15:00 close of day t), and
writes compact daily Parquet parts. No future-day information is used.

Units verified from raw data and panel_cache cross-check:
  * prices are integers in 1e-6 CNY (e.g. pre_close 9390000 -> 9.39 CNY);
  * total_value_trade * 1e-5 -> CNY (matches panel 20d amount magnitude);
  * total_volume_trade / 100 -> shares.
"""
from __future__ import annotations

import argparse
import json
import os
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

DEFAULT_SNAP = Path("Z:/dev/snapshot")
DEFAULT_OUT = Path("logs/snapshot_probe_20261227")

COLS = [
    "orig_time", "trading_phase_code", "last_price", "close_price", "open_price",
    "high_price", "low_price", "pre_close_price", "high_limited", "low_limited",
    "num_trades", "total_volume_trade", "total_value_trade",
    "bid_price1", "bid_volume1", "bid_price2", "bid_volume2", "bid_price3", "bid_volume3",
    "bid_price4", "bid_volume4", "bid_price5", "bid_volume5",
    "offer_price1", "offer_volume1", "offer_price2", "offer_volume2", "offer_price3", "offer_volume3",
    "offer_price4", "offer_volume4", "offer_price5", "offer_volume5",
]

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


def _nmean(a: np.ndarray) -> float:
    a = a[np.isfinite(a)]
    return float(a.mean()) if len(a) else np.nan


def _nstd(a: np.ndarray) -> float:
    a = a[np.isfinite(a)]
    return float(a.std()) if len(a) else np.nan


def _nmax(a: np.ndarray) -> float:
    a = a[np.isfinite(a)]
    return float(a.max()) if len(a) else np.nan


def agg_year(path: Path) -> pd.DataFrame:
    """Aggregate one security-year snapshot file into daily rows."""
    tb = pq.read_table(path, columns=COLS)
    ot = tb["orig_time"].to_numpy().astype(np.int64, copy=False)
    date = ot // 1000000000
    sec = ((ot // 1000) % 1000000).astype(np.int32)
    ph = np.asarray(tb["trading_phase_code"].to_numpy(zero_copy_only=False)).astype("U8")
    arr = {c: tb[c].to_numpy().astype(np.float64, copy=False) for c in COLS
           if c not in ("orig_time", "trading_phase_code")}
    del tb
    last = arr["last_price"]; close = arr["close_price"]; high = arr["high_price"]; low = arr["low_price"]
    pre = arr["pre_close_price"]; hlim = arr["high_limited"]; llim = arr["low_limited"]
    nt = arr["num_trades"]; vol = arr["total_volume_trade"]; amt = arr["total_value_trade"]
    bp = [arr[f"bid_price{k}"] for k in range(1, 6)]
    bv = [arr[f"bid_volume{k}"] for k in range(1, 6)]
    op = [arr[f"offer_price{k}"] for k in range(1, 6)]
    ov = [arr[f"offer_volume{k}"] for k in range(1, 6)]
    # Shenzhen: S0/O0/B0/T0/C0/E0. Shanghai: S 10/C111/T111/U111/E110.
    # SH has no B0; its post-auction matched price/volume appears on first T111 row (09:25).
    mT = (ph == "T0") | (ph == "T111")
    mB = ph == "B0"
    mC = (ph == "C0") | (ph == "U111")
    mE = (ph == "E0") | (ph == "E110")
    # continuous sessions 09:30-11:30 & 13:00-14:57 (SH T111 also carries 09:25 pre-open and lunch rows)
    in_session = ((sec >= 93000) & (sec < 113000)) | ((sec >= 130000) & (sec < 145700))
    mTc = mT & in_session
    mAu = mB | ((ph == "T111") & (sec <= 92959))
    rows = []
    b = np.flatnonzero(np.r_[True, date[1:] != date[:-1], True])
    with warnings.catch_warnings(), np.errstate(invalid="ignore", divide="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)
        for i0, i1 in zip(b[:-1], b[1:]):
            sl = slice(i0, i1)
            d = int(date[i0])
            T = np.flatnonzero(mTc[sl])
            C = np.flatnonzero(mC[sl])
            E = np.flatnonzero(mE[sl])
            rec: dict[str, float] = {"date": d}
            pre_v = pre[sl][0]
            rec["pre_close"] = pre_v / 1e6
            # final row: last E0 row when present else last row of the day
            efinal = int(E[-1]) if len(E) else (i1 - i0 - 1)
            close_f = close[sl][efinal]
            if not close_f > 0:
                close_f = last[sl][efinal]
            high_f = high[sl][efinal]
            low_f = low[sl][efinal]
            if not high_f > 0:
                hh = high[sl][high[sl] > 0]
                high_f = float(hh.max()) if len(hh) else np.nan
            if not low_f > 0:
                ll = low[sl][low[sl] > 0]
                low_f = float(ll.min()) if len(ll) else np.nan
            vol_f = vol[sl][efinal]; amt_f = amt[sl][efinal]; nt_f = nt[sl][efinal]
            hlim_v = hlim[sl][0]; llim_v = llim[sl][0]
            rec.update({
                "close": close_f / 1e6, "high": high_f / 1e6, "low": low_f / 1e6,
                "high_limit": hlim_v / 1e6, "low_limit": llim_v / 1e6,
                "amount_yuan": amt_f * 1e-5, "volume_shares": vol_f / 100.0, "num_trades": nt_f,
                "ret_snap": close_f / pre_v - 1 if pre_v > 0 else np.nan,
                "hit_high": float(high_f >= hlim_v) if (hlim_v > 0 and np.isfinite(high_f)) else np.nan,
                "hit_low": float(low_f <= llim_v) if (llim_v > 0 and np.isfinite(low_f)) else np.nan,
                "close_at_high": float(close_f >= hlim_v) if hlim_v > 0 else np.nan,
                "close_at_low": float(close_f <= llim_v) if llim_v > 0 else np.nan,
                "n_T0": len(T),
            })
            if len(T):
                l1 = last[sl][T]; b1 = bp[0][sl][T]; o1 = op[0][sl][T]
                bv1 = bv[0][sl][T]; ov1 = ov[0][sl][T]
                B5 = sum(bv[k][sl][T] for k in range(5))
                O5 = sum(ov[k][sl][T] for k in range(5))
                valid = (b1 > 0) & (o1 > 0)
                mid = np.where(valid, (b1 + o1) / 2.0, np.where(l1 > 0, l1, np.nan))
                den1 = bv1 + ov1; den5 = B5 + O5
                obi1 = np.where(den1 > 0, (bv1 - ov1) / den1, np.nan)
                obi5 = np.where(den5 > 0, (B5 - O5) / den5, np.nan)
                spr = np.where(valid, (o1 - b1) / mid, np.nan)
                spr = np.where((spr >= 0) & (spr < 0.2), spr, np.nan)
                preT = pre[sl][T]
                spr_pre = np.where(valid & (preT > 0), (o1 - b1) / np.where(preT > 0, preT, np.nan), np.nan)
                spr_pre = np.where((spr_pre >= 0) & (spr_pre < 0.2), spr_pre, np.nan)
                val1 = np.where((bv1 * b1 + ov1 * o1) > 0,
                                (bv1 * b1 - ov1 * o1) / (bv1 * b1 + ov1 * o1), np.nan)
                depth = np.log1p(B5 + O5)
                lm = np.log(mid)
                dm_all = np.diff(lm)
                dm_all = dm_all[np.isfinite(dm_all) & (np.abs(dm_all) < 0.2)]
                rv = float(np.sqrt(np.mean(dm_all ** 2))) if len(dm_all) else np.nan
                m2 = float(np.mean(dm_all ** 2)) if len(dm_all) else np.nan
                skew = float(np.mean(dm_all ** 3) / (m2 ** 1.5 + 1e-12)) if len(dm_all) > 2 else np.nan
                up = float(np.sqrt(np.mean(dm_all[dm_all > 0] ** 2))) if np.any(dm_all > 0) else 0.0
                dn = float(np.sqrt(np.mean(dm_all[dm_all < 0] ** 2))) if np.any(dm_all < 0) else 0.0
                updown = np.log((up + 1e-8) / (dn + 1e-8))
                volT = vol[sl][T]
                dvol = np.maximum(np.diff(volT, prepend=volT[0]), 0.0)
                lm_f = np.where(np.isfinite(lm), lm, 0.0)
                sgn = np.nan_to_num(np.sign(np.diff(lm_f, prepend=lm_f[0])))
                signed = float(np.sum(sgn * dvol) / max(np.sum(dvol), 1e-12))
                depth_diff = np.abs(np.diff(depth))
                churn = float(np.mean(depth_diff) / (np.mean(depth) + 1e-9)) if len(depth_diff) else np.nan
                rec.update({
                    "obi_l1_mean": _nmean(obi1), "obi_l5_mean": _nmean(obi5),
                    "obi_l5_last": float(obi5[-1]), "obi_l5_std": _nstd(obi5),
                    "obi_val1_mean": _nmean(val1),
                    "spread_mean": _nmean(spr), "spread_last": float(spr[-1]),
                    "spread_std": _nstd(spr), "spread_max": _nmax(spr),
                    "spread_preclose_mean": _nmean(spr_pre),
                    "depth_log_mean": _nmean(depth), "depth_churn": churn,
                    "avg_trade_amount_log": float(np.log1p(amt_f * 1e-5 / max(nt_f, 1))),
                    "avg_trade_volume_log": float(np.log1p((vol_f / 100.0) / max(nt_f, 1))),
                    "rv3s": rv, "skew_intraday": skew, "updown_vol_ratio": updown,
                    "signed_vol_ratio": signed, "amount_log": float(np.log1p(amt_f * 1e-5)),
                    "trade_count_log": float(np.log1p(nt_f)),
                })
            else:
                rec.update({k: np.nan for k in FEATURE_COLS[:20]})

            # tail 14:50->close: continuous snapshots >=14:50 plus closing auction
            ti = np.flatnonzero((mTc[sl] & (sec[sl] >= 145000)) | mC[sl])
            pre_tail = np.flatnonzero(mTc[sl] & (sec[sl] < 145000))
            if len(ti) and len(pre_tail):
                idx_last_pre = pre_tail[-1]
                b1p = bp[0][sl][idx_last_pre]; o1p = op[0][sl][idx_last_pre]; l1p = last[sl][idx_last_pre]
                p0 = (b1p + o1p) / 2.0 if (b1p > 0 and o1p > 0) else l1p
                vol_1450 = vol[sl][idx_last_pre]
                lq = last[sl][ti]; b1q = bp[0][sl][ti]; o1q = op[0][sl][ti]
                B5q = sum(bv[k][sl][ti] for k in range(5))
                O5q = sum(ov[k][sl][ti] for k in range(5))
                denq = B5q + O5q
                obiq = np.where(denq > 0, (B5q - O5q) / denq, np.nan)
                midq = np.where((b1q > 0) & (o1q > 0), (b1q + o1q) / 2.0, np.where(lq > 0, lq, np.nan))
                sprq = np.where((b1q > 0) & (o1q > 0), (o1q - b1q) / midq, np.nan)
                sprq = np.where((sprq >= 0) & (sprq < 0.2), sprq, np.nan)
                lmq = np.log(midq)
                dmq = np.diff(lmq)
                dmq = dmq[np.isfinite(dmq) & (np.abs(dmq) < 0.2)]
                rec.update({
                    "tail_ret": float(close_f / p0 - 1) if p0 and p0 > 0 else np.nan,
                    "tail_vol_share": float((vol_f - vol_1450) / vol_f) if vol_f > 0 else np.nan,
                    "tail_obi_mean": _nmean(obiq), "tail_spread_mean": _nmean(sprq),
                    "rv_tail": float(np.sqrt(np.mean(dmq ** 2))) if len(dmq) else 0.0,
                })
            else:
                rec.update({"tail_ret": np.nan, "tail_vol_share": np.nan, "tail_obi_mean": np.nan,
                            "tail_spread_mean": np.nan, "rv_tail": np.nan})

            # closing auction C0 (14:57-15:00)
            if len(C):
                b1c = bp[0][sl][C]; o1c = op[0][sl][C]
                B5c = sum(bv[k][sl][C] for k in range(5))
                O5c = sum(ov[k][sl][C] for k in range(5))
                den = B5c + O5c
                ca_obi = np.where(den > 0, (B5c - O5c) / den, np.nan)
                ca_spr = np.where((b1c > 0) & (o1c > 0),
                                  (o1c - b1c) / ((b1c + o1c) / 2.0), np.nan)
                ca_spr = np.where((ca_spr >= 0) & (ca_spr < 0.2), ca_spr, np.nan)
                vol_c_start = vol[sl][C[-1]]
                rec.update({
                    "close_auction_obi": _nmean(ca_obi),
                    "close_auction_vol_share": float((vol_f - vol_c_start) / vol_f) if vol_f > 0 else np.nan,
                    "close_auction_spread": _nmean(ca_spr),
                })
            else:
                rec.update({"close_auction_obi": np.nan, "close_auction_vol_share": np.nan,
                            "close_auction_spread": np.nan})

            # opening call auction: first matched row around 09:25 (SZ B0, SH T111)
            bi = np.flatnonzero(mAu[sl] & (sec[sl] <= 92959))
            if len(bi):
                b0 = bi[0]
                au_last = last[sl][b0]
                au_b1 = bp[0][sl][b0]; au_o1 = op[0][sl][b0]
                au_B5 = sum(bv[k][sl][b0] for k in range(5))
                au_O5 = sum(ov[k][sl][b0] for k in range(5))
                den = au_B5 + au_O5
                au_nt = nt[sl][b0]
                rec.update({
                    "auction_ret": float(au_last / pre_v - 1) if (pre_v > 0 and au_last > 0) else np.nan,
                    "auction_obi": float((au_B5 - au_O5) / den) if den > 0 else np.nan,
                    "auction_spread": float((au_o1 - au_b1) / ((au_o1 + au_b1) / 2.0))
                    if (au_b1 > 0 and au_o1 > 0) else np.nan,
                    "auction_vol_share": float(vol[sl][b0] / vol_f) if vol_f > 0 else np.nan,
                    "auction_trade_amount_log": float(np.log1p(amt[sl][b0] * 1e-5 / max(au_nt, 1))) if au_nt > 0 else np.nan,
                    "auction_num_trades_log": float(np.log1p(au_nt)),
                })
            else:
                rec.update({"auction_ret": np.nan, "auction_obi": np.nan, "auction_spread": np.nan,
                            "auction_vol_share": np.nan, "auction_trade_amount_log": np.nan,
                            "auction_num_trades_log": np.nan})
            rows.append(rec)
    df = pd.DataFrame(rows)
    df = df.replace([np.inf, -np.inf], np.nan)
    return df


def agg_code(code: str, snap_dir: Path) -> pd.DataFrame:
    parts = []
    for yr in ("2024", "2025", "2026"):
        p = snap_dir / code / f"{yr}.parquet"
        if p.exists():
            d = agg_year(p)
            d["code"] = code
            parts.append(d)
    if not parts:
        return pd.DataFrame()
    out = pd.concat(parts, ignore_index=True).sort_values("date")
    out = out.drop_duplicates("date", keep="last")
    cols = ["date", "code"] + [c for c in out.columns if c not in ("date", "code")]
    return out[cols]


def _worker(args: tuple[int, list[str], str, str, bool]) -> dict:
    rank, codes, snap_dir_s, out_dir_s, resume = args
    snap_dir = Path(snap_dir_s); out_dir = Path(out_dir_s)
    cache_dir = out_dir / "by_code"; cache_dir.mkdir(parents=True, exist_ok=True)
    err_path = out_dir / f"agg_errors_w{rank}.jsonl"
    if not resume and err_path.exists():
        err_path.unlink()
    t0 = time.perf_counter()
    n_written = 0; n_skipped = 0; n_rows = 0; errors = []
    for j, code in enumerate(codes):
        cache_path = cache_dir / f"{code}.parquet"
        if resume and cache_path.exists():
            try:
                old = pd.read_parquet(cache_path)
                if len(old) > 0 and {"date", "code"}.issubset(old.columns) and str(old["code"].iloc[0]) == code:
                    bad = False
                    if "n_T0" in old.columns and float(old["n_T0"].fillna(0).max()) <= 0:
                        bad = True
                    if "obi_l5_mean" in old.columns and float(old["obi_l5_mean"].isna().mean()) > 0.9:
                        bad = True
                    if not bad:
                        n_skipped += 1
                        n_rows += len(old)
                        if (j + 1) % 10 == 0:
                            print(f"[w{rank}] {j+1}/{len(codes)} written={n_written} skipped={n_skipped} elapsed={time.perf_counter()-t0:.1f}s", flush=True)
                        continue
            except Exception:  # noqa: BLE001, S110
                pass
        try:
            df = agg_code(code, snap_dir)
            if len(df) == 0:
                raise RuntimeError("empty aggregation result")
            tmp = cache_path.with_suffix(".parquet.tmp")
            df.to_parquet(tmp, index=False, compression="snappy")
            os.replace(tmp, cache_path)
            n_written += 1
            n_rows += len(df)
        except Exception as exc:  # noqa: BLE001
            rec = {"code": code, "error": repr(exc), "time": time.strftime("%Y-%m-%d %H:%M:%S")}
            errors.append(rec)
            with err_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            print(f"[w{rank}] ERROR {code}: {exc!r}", flush=True)
        if (j + 1) % 10 == 0:
            print(f"[w{rank}] {j+1}/{len(codes)} written={n_written} skipped={n_skipped} errors={len(errors)} elapsed={time.perf_counter()-t0:.1f}s", flush=True)
    return {"rank": rank, "n_codes": len(codes), "written": n_written, "skipped": n_skipped,
            "n_rows": n_rows, "sec": round(time.perf_counter() - t0, 1), "errors": errors}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--codes-file", default=str(DEFAULT_OUT / "sample_codes.txt"))
    ap.add_argument("--snap-dir", default=str(DEFAULT_SNAP))
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT))
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--name", default="snap_daily_400")
    ap.add_argument("--no-resume", action="store_true", help="ignore existing by_code/*.parquet and recompute")
    args = ap.parse_args()
    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    codes = [x.strip() for x in Path(args.codes_file).read_text(encoding="utf-8").splitlines() if x.strip()]
    if args.limit:
        codes = codes[:args.limit]
    nw = max(1, min(args.workers, len(codes)))
    chunks = [codes[i::nw] for i in range(nw)]
    resume = not args.no_resume
    t0 = time.perf_counter()
    print(f"[agg] codes={len(codes)} workers={nw} resume={resume} -> {out_dir}", flush=True)
    stats = []
    if nw == 1:
        stats.append(_worker((0, chunks[0], args.snap_dir, args.out_dir, resume)))
    else:
        with ProcessPoolExecutor(max_workers=nw) as ex:
            for r in ex.map(_worker, [(i, chunks[i], args.snap_dir, args.out_dir, resume) for i in range(nw)]):
                stats.append(r)
    # combine per-code cache files (atomic per-code outputs survive interruption)
    cache_dir = out_dir / "by_code"
    frames = []; missing = []
    for code in codes:
        p = cache_dir / f"{code}.parquet"
        if not p.exists():
            missing.append(code); continue
        try:
            frames.append(pd.read_parquet(p))
        except Exception as exc:  # noqa: BLE001
            missing.append(code)
            print(f"[agg] combine ERROR {code}: {exc!r}", flush=True)
    if not frames:
        raise RuntimeError("no per-code parquet files found in cache dir")
    all_df = pd.concat(frames, ignore_index=True).sort_values(["date", "code"]).reset_index(drop=True)
    all_df = all_df.drop_duplicates(["date", "code"], keep="last")
    out_path = out_dir / f"{args.name}.parquet"
    all_df.to_parquet(out_path, index=False, compression="snappy")
    feat_present = [c for c in FEATURE_COLS if c in all_df.columns]
    nan_frac = {c: round(float(all_df[c].isna().mean()), 5) for c in feat_present}
    summary = {
        "name": args.name, "n_expected_codes": len(codes),
        "n_codes": int(all_df["code"].nunique()),
        "missing_codes": missing,
        "n_rows": int(len(all_df)), "date_min": int(all_df["date"].min()),
        "date_max": int(all_df["date"].max()), "n_dates": int(all_df["date"].nunique()),
        "date_min_iso": str(pd.to_datetime(str(int(all_df["date"].min()))).date()),
        "date_max_iso": str(pd.to_datetime(str(int(all_df["date"].max()))).date()),
        "n_features": len(feat_present), "feature_cols": feat_present,
        "feature_nan_frac": nan_frac,
        "rows_per_code_median": float(all_df.groupby("code").size().median()),
        "rows_per_code_min": int(all_df.groupby("code").size().min()),
        "rows_per_code_max": int(all_df.groupby("code").size().max()),
        "workers": nw, "resume": resume,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "worker_stats": stats,
    }
    (out_dir / f"{args.name}_meta.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k not in ("feature_cols", "feature_nan_frac", "worker_stats")}, indent=2), flush=True)
    print("[agg] feature_nan_frac:", json.dumps(nan_frac), flush=True)


if __name__ == "__main__":
    main()
