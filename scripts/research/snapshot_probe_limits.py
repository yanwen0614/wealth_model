"""P4 cross-check: snapshot high_limited/low_limited vs history_status limit records.

Snapshot semantics verified from raw rows:
  * high_limited / low_limited are daily limit *prices* in 1e-6 CNY (constant per day);
  * high_price / low_price on the final E0 snapshot equal the full-day high/low;
  * hit_high = (day high >= high_limit), hit_low = (day low <= low_limit);
  * close_at_high / close_at_low use the final close vs limit price.

History_status is a sparse event table (not a full daily roster). The script reports
coverage, agreement and mismatch samples explicitly, plus ST rows vs snapshot-implied
limit percentage.
"""
from __future__ import annotations

import argparse
import json
import os
import sqlite3
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

DEFAULT_SNAP = Path("Z:/dev/snapshot")
DEFAULT_OUT = Path("logs/snapshot_probe_20261227")
DEFAULT_DB = Path("Z:/prd/quant_data_prd.db")

LIM_COLS = [
    "orig_time", "high_price", "low_price", "close_price", "last_price",
    "pre_close_price", "high_limited", "low_limited",
]


def scan_code_limits(code: str, snap_dir: Path) -> pd.DataFrame:
    """Read minimal columns for one code across years; return daily limit flags."""
    rows = []
    for yr in ("2024", "2025", "2026"):
        p = snap_dir / code / f"{yr}.parquet"
        if not p.exists():
            continue
        tb = pq.read_table(p, columns=LIM_COLS)
        ot = tb["orig_time"].to_numpy().astype(np.int64, copy=False)
        date = ot // 1000000000
        # rows are chronological; guard with sort if needed
        if len(ot) > 1 and np.any(date[1:] < date[:-1]):
            order = np.argsort(ot, kind="stable")
            ot = ot[order]; date = date[order]
            for c in LIM_COLS[1:]:
                tb_c = tb[c].to_numpy().astype(np.int64, copy=False)[order]
                if c == LIM_COLS[1]:
                    vals = {c: tb_c}
                else:
                    vals[c] = tb_c
        else:
            vals = {c: tb[c].to_numpy().astype(np.int64, copy=False) for c in LIM_COLS[1:]}
        b = np.flatnonzero(np.r_[True, date[1:] != date[:-1], True])
        i0s = b[:-1]; i1s = b[1:]
        last_idx = i1s - 1
        d_u = date[i0s]
        pre = vals["pre_close_price"][last_idx]
        hl = vals["high_limited"][last_idx]
        ll = vals["low_limited"][last_idx]
        hi = vals["high_price"][last_idx]
        lo = vals["low_price"][last_idx]
        cl = vals["close_price"][last_idx]
        lp = vals["last_price"][last_idx]
        cl = np.where(cl > 0, cl, lp)
        df = pd.DataFrame({
            "date": d_u.astype(np.int64), "code": code,
            "n_snap": (i1s - i0s).astype(np.int32),
            "pre_close_raw": pre, "high_limit_raw": hl, "low_limit_raw": ll,
            "high_raw": hi, "low_raw": lo, "close_raw": cl,
        })
        rows.append(df)
    if not rows:
        return pd.DataFrame()
    return pd.concat(rows, ignore_index=True).drop_duplicates("date", keep="last")


def _worker(args: tuple[int, list[str], str, str, bool]) -> dict:
    rank, codes, snap_dir_s, out_dir_s, resume = args
    snap_dir = Path(snap_dir_s)
    out_dir = Path(out_dir_s)
    cache_dir = out_dir / "limits_by_code"
    cache_dir.mkdir(parents=True, exist_ok=True)
    err_path = out_dir / f"limit_errors_w{rank}.jsonl"
    if not resume and err_path.exists():
        err_path.unlink()
    errors = []
    n_written = 0; n_skipped = 0; n_rows = 0; n_empty = 0
    t0 = time.perf_counter()
    for j, code in enumerate(codes):
        cp = cache_dir / f"{code}.parquet"
        if resume and cp.exists():
            try:
                old = pd.read_parquet(cp)
                if len(old) > 0 and {"date", "code", "pre_close_raw", "high_limit_raw"}.issubset(old.columns) \
                        and str(old["code"].iloc[0]) == code:
                    n_skipped += 1; n_rows += len(old)
                    if (j + 1) % 100 == 0:
                        print(f"[limits w{rank}] {j+1}/{len(codes)} written={n_written} skipped={n_skipped} empty={n_empty} errors={len(errors)} elapsed={time.perf_counter()-t0:.1f}s", flush=True)
                    continue
            except Exception:  # noqa: BLE001
                pass
        try:
            d = scan_code_limits(code, snap_dir)
            if len(d):
                tmp = cp.with_suffix(".parquet.tmp")
                d.to_parquet(tmp, index=False, compression="snappy")
                os.replace(tmp, cp)
                n_written += 1; n_rows += len(d)
            else:
                n_empty += 1
        except Exception as exc:  # noqa: BLE001
            rec = {"code": code, "error": repr(exc), "time": time.strftime("%Y-%m-%d %H:%M:%S")}
            errors.append(rec)
            with err_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            print(f"[limits w{rank}] ERROR {code}: {exc!r}", flush=True)
        if (j + 1) % 100 == 0:
            print(f"[limits w{rank}] {j+1}/{len(codes)} written={n_written} skipped={n_skipped} empty={n_empty} errors={len(errors)} elapsed={time.perf_counter()-t0:.1f}s", flush=True)
    return {"rank": rank, "n_codes": len(codes), "written": n_written, "skipped": n_skipped,
            "empty": n_empty, "n_rows": n_rows, "sec": round(time.perf_counter() - t0, 1), "errors": errors}


def crosscheck(snap_daily: pd.DataFrame, db_path: Path) -> dict:
    s = snap_daily.copy()
    s["date"] = s["date"].astype(np.int64)
    s["code"] = s["code"].astype(str)
    pre = s["pre_close_raw"].to_numpy(dtype=np.float64)
    hl = s["high_limit_raw"].to_numpy(dtype=np.float64)
    ll = s["low_limit_raw"].to_numpy(dtype=np.float64)
    hi = s["high_raw"].to_numpy(dtype=np.float64)
    lo = s["low_raw"].to_numpy(dtype=np.float64)
    cl = s["close_raw"].to_numpy(dtype=np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        up_pct = np.where(pre > 0, hl / pre - 1.0, np.nan)
        # store down-limit magnitude as positive percentage to match history_status 跌停幅度
        dn_pct = np.where(pre > 0, 1.0 - ll / pre, np.nan)
    s["implied_up_pct"] = up_pct
    s["implied_dn_pct"] = dn_pct
    s["hit_high"] = np.where((pre > 0) & (hl > 0), (hi >= hl).astype(int), -1)
    s["hit_low"] = np.where((pre > 0) & (ll > 0), (lo <= ll).astype(int), -1)
    s["close_at_high"] = np.where((pre > 0) & (hl > 0), (cl >= hl).astype(int), -1)
    s["close_at_low"] = np.where((pre > 0) & (ll > 0), (cl <= ll).astype(int), -1)
    s["valid_limit"] = (pre > 0) & (hl > 0) & (ll > 0) & (hi > 0) & (lo > 0)
    yr = (s["date"] // 10000).astype(int)
    s["year"] = yr

    # implied limit pct distribution
    v = s["valid_limit"].to_numpy()
    upv = up_pct[v]
    dnv = dn_pct[v]
    def _pct_dist(a: np.ndarray) -> dict:
        out = {}
        for name, lo_, hi_ in [("<=5.5%", -1, 0.055), ("(5.5%,10.5%]", 0.055, 0.105),
                               ("(10.5%,20.5%]", 0.105, 0.205), ("(20.5%,31%]", 0.205, 0.31),
                               ("(31%,50%]", 0.31, 0.50), (">50%", 0.50, 99)]:
            out[name] = int(((a >= lo_) & (a <= hi_)).sum())
        out["finite"] = int(np.isfinite(a).sum())
        return out

    con = sqlite3.connect(str(db_path))
    hs = pd.read_sql_query(
        "select 证券代码 as code, 交易日期 as date, 是否ST as is_st, 是否除权除息 as is_xr, "
        "是否退市风险警示 as is_rt, 是否停牌 as is_halt, 涨停幅度 as up_lim, 跌停幅度 as dn_lim, "
        "记录类型 as rec_type from history_status where 交易日期 between 20240101 and 20261231",
        con)
    con.close()
    hs["code"] = hs["code"].astype(str); hs["date"] = hs["date"].astype(int)
    db_summary = {
        "rows_2024_2026": int(len(hs)), "unique_codes": int(hs["code"].nunique()),
        "by_year": {str(int(y)): int(n) for y, n in hs.groupby(hs["date"] // 10000).size().items()},
        "rec_type_counts": {str(k): int(v_) for k, v_ in hs["rec_type"].fillna("NULL").value_counts().items()},
        "has_limit_pct_nonnull": int(hs["up_lim"].notna().sum()),
        "limit_pct_values": {str(k): int(v_) for k, v_ in hs["up_lim"].dropna().value_counts().items()},
        "touch_by_year": {str(int(y)): int(n) for y, n in hs[hs["rec_type"] == "touch"].groupby(
            hs.loc[hs["rec_type"] == "touch", "date"] // 10000).size().items()},
        "st_rows": int((hs["is_st"] == 1).sum()),
        "halt_rows": int((hs["is_halt"] == 1).sum()),
        "xr_rows": int((hs["is_xr"] == 1).sum()),
    }

    # join snapshot daily with history_status
    key = ["code", "date"]
    snap_keys = s[key + ["year", "implied_up_pct", "implied_dn_pct", "hit_high", "hit_low",
                         "close_at_high", "close_at_low", "valid_limit", "pre_close_raw",
                         "high_limit_raw", "low_limit_raw", "high_raw", "low_raw", "close_raw"]]
    j = snap_keys.merge(hs, on=key, how="left", indicator=True)
    has_row = j["_merge"] == "both"
    touch = j["rec_type"] == "touch"
    ev_up = (j["hit_high"] == 1) & j["valid_limit"]
    ev_dn = (j["hit_low"] == 1) & j["valid_limit"]

    def _event_stats(mask: pd.Series) -> dict:
        sub = j[mask]
        n = int(len(sub))
        return {
            "events": n,
            "by_year": {str(int(y)): int(c) for y, c in sub.groupby("year").size().items()},
            "has_history_status_row": int((sub["_merge"] == "both").sum()),
            "has_touch_row": int((sub["rec_type"] == "touch").sum()),
            "has_any_limit_pct": int(sub["up_lim"].notna().sum()),
            "has_st_row": int((sub["is_st"] == 1).sum()),
            "has_halt_row": int((sub["is_halt"] == 1).sum()),
        }

    # DB touch rows vs snapshot
    touch_rows = hs[hs["rec_type"] == "touch"].copy()
    touch_rows["year"] = (touch_rows["date"] // 10000).astype(int)
    tj = touch_rows.merge(
        s[key + ["year", "implied_up_pct", "implied_dn_pct", "hit_high", "hit_low",
                 "close_at_high", "close_at_low", "valid_limit", "pre_close_raw",
                 "high_limit_raw", "low_limit_raw", "high_raw", "low_raw", "close_raw"]],
        on=key, how="left", suffixes=("", "_snap"))
    in_snap_range = tj["year_snap"].notna()
    in_cov = in_snap_range & tj["valid_limit"].fillna(False)
    # pct agreement: compare DB up_lim/dn_lim to snapshot implied pct (tolerance 0.006) and price ticks
    abs_up = (tj["implied_up_pct"] - tj["up_lim"]).abs()
    abs_dn = (tj["implied_dn_pct"] - tj["dn_lim"]).abs()
    touch_cov = tj[in_cov].copy()
    tol = 0.006
    pct_match = ((abs_up[in_cov] <= tol) & (abs_dn[in_cov] <= tol))
    hit_any = ((touch_cov["hit_high"] == 1) | (touch_cov["hit_low"] == 1))
    db_touch_stats = {
        "touch_rows_total": int(len(touch_rows)),
        "touch_by_year": {str(int(y)): int(c) for y, c in touch_rows.groupby("year").size().items()},
        "snapshot_covers_date_range": [int(s["date"].min()), int(s["date"].max())],
        "touch_in_snapshot_range": int(in_snap_range.sum()),
        "touch_outside_snapshot_range": int((~in_snap_range).sum()),
        "touch_in_snapshot_valid_limit": int(in_cov.sum()),
        "touch_confirmed_hit_high_or_low": int(hit_any.sum()),
        "touch_confirmed_hit_high": int((touch_cov["hit_high"] == 1).sum()),
        "touch_confirmed_hit_low": int((touch_cov["hit_low"] == 1).sum()),
        "touch_confirmed_close_at_limit": int(((touch_cov["close_at_high"] == 1) | (touch_cov["close_at_low"] == 1)).sum()),
        "touch_not_confirmed": int((~hit_any).sum()),
        "limit_pct_match_tol_0.006": int(pct_match.sum()),
        "limit_pct_mismatch_tol_0.006": int((~pct_match).sum()),
    }
    mism = touch_cov.loc[~pct_match.to_numpy()] if len(touch_cov) else touch_cov
    if len(mism):
        db_touch_stats["limit_pct_mismatch_samples"] = mism[
            ["code", "date", "up_lim", "dn_lim", "implied_up_pct", "implied_dn_pct",
             "pre_close_raw", "high_limit_raw", "low_limit_raw"]].head(10).round(4).to_dict("records")
    not_conf = touch_cov.loc[~hit_any.to_numpy()] if len(touch_cov) else touch_cov
    if len(not_conf):
        db_touch_stats["touch_not_confirmed_samples"] = not_conf[
            ["code", "date", "up_lim", "dn_lim", "hit_high", "hit_low", "high_raw", "low_raw",
             "high_limit_raw", "low_limit_raw"]].head(10).to_dict("records")

    # ST rows vs implied limit pct (5% expected on main board ST; some boards differ)
    st = j[j["is_st"] == 1]
    st_cov = st[st["valid_limit"].fillna(False)]
    def _bin5(x: float) -> str:
        if not np.isfinite(x):
            return "nan"
        if abs(x - 0.05) <= 0.008:
            return "5pct"
        if abs(x - 0.10) <= 0.008:
            return "10pct"
        if abs(x - 0.20) <= 0.008:
            return "20pct"
        if abs(x - 0.30) <= 0.01:
            return "30pct"
        return "other"
    st_stats = {
        "st_rows_total": int(len(st)),
        "st_rows_by_year": {str(int(y)): int(c) for y, c in st.groupby("year").size().items()},
        "st_rows_with_snapshot_day": int(len(st_cov)),
        "implied_limit_pct_bins": {k: int(v_) for k, v_ in st_cov["implied_up_pct"].map(_bin5).value_counts().items()},
    }
    # DB 999.0 sentinel rows (no-limit / anomaly marker) vs snapshot implied limit pct
    s999 = hs[hs["up_lim"] == 999.0]
    s999j = s999.merge(s[key + ["implied_up_pct", "valid_limit", "pre_close_raw", "high_limit_raw"]],
                       on=key, how="left")
    s999_cov = s999j[s999j["valid_limit"].fillna(False)]
    limits_999_stats = {
        "db_rows_value_999": int(len(s999)),
        "rows_with_snapshot_day": int(len(s999_cov)),
        "implied_up_pct_bins": {k: int(v_) for k, v_ in s999_cov["implied_up_pct"].map(_bin5).value_counts().items()},
    }

    # samples of snapshot hit events missed by DB
    miss_up = j[ev_up & ~touch]
    miss_dn = j[ev_dn & ~touch]
    samples = {
        "snapshot_hit_high_missing_touch": miss_up[["code", "date", "implied_up_pct", "hit_high",
                                                     "close_at_high", "high_raw", "high_limit_raw"]].head(10).to_dict("records"),
        "snapshot_hit_low_missing_touch": miss_dn[["code", "date", "implied_dn_pct", "hit_low",
                                                    "close_at_low", "low_raw", "low_limit_raw"]].head(10).to_dict("records"),
    }
    out = {
        "snapshot_daily_coverage": {
            "n_stock_days": int(len(s)), "n_codes": int(s["code"].nunique()),
            "n_dates": int(s["date"].nunique()),
            "date_range": [int(s["date"].min()), int(s["date"].max())],
            "by_year": {str(int(y)): int(c) for y, c in s.groupby("year").size().items()},
            "valid_limit_rows": int(v.sum()),
            "implied_up_pct_distribution": _pct_dist(upv),
            "implied_dn_pct_distribution": _pct_dist(dnv),
            "hit_high_events": int(ev_up.sum()),
            "hit_low_events": int(ev_dn.sum()),
            "close_at_high_events": int(((s["close_at_high"] == 1) & v).sum()),
            "close_at_low_events": int(((s["close_at_low"] == 1) & v).sum()),
            "hit_high_by_year": {str(int(y)): int(c) for y, c in s[(s["hit_high"] == 1) & s["valid_limit"]].groupby("year").size().items()},
            "hit_low_by_year": {str(int(y)): int(c) for y, c in s[(s["hit_low"] == 1) & s["valid_limit"]].groupby("year").size().items()},
        },
        "history_status_2024_2026": db_summary,
        "snapshot_hits_vs_history_status": {
            "hit_high": _event_stats(ev_up),
            "hit_low": _event_stats(ev_dn),
        },
        "history_status_touch_vs_snapshot": db_touch_stats,
        "history_status_st_vs_snapshot_implied_limit": st_stats,
        "history_status_999_rows_vs_snapshot": limits_999_stats,
        "samples": samples,
    }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--snap-dir", default=str(DEFAULT_SNAP))
    ap.add_argument("--codes-file", default="")
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--skip-scan", action="store_true")
    ap.add_argument("--no-resume", action="store_true")
    ap.add_argument("--daily-file", default="")
    ap.add_argument("--db", default=str(DEFAULT_DB))
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    daily_path = Path(args.daily_file) if args.daily_file else out_dir / "snap_limits_daily.parquet"
    if not args.skip_scan:
        if args.codes_file:
            codes = [x.strip() for x in Path(args.codes_file).read_text(encoding="utf-8").splitlines() if x.strip()]
        else:
            codes = sorted(d for d in os.listdir(args.snap_dir)
                           if os.path.isdir(os.path.join(args.snap_dir, d)) and len(d) == 9 and d[6] == ".")
        if args.limit:
            codes = codes[:args.limit]
        nw = max(1, min(args.workers, len(codes)))
        chunks = [codes[i::nw] for i in range(nw)]
        resume = not args.no_resume
        t0 = time.perf_counter()
        print(f"[limits] scan codes={len(codes)} workers={nw} resume={resume}", flush=True)
        stats = []
        if nw == 1:
            stats.append(_worker((0, chunks[0], args.snap_dir, args.out_dir, resume)))
        else:
            with ProcessPoolExecutor(max_workers=nw) as ex:
                for res in ex.map(_worker, [(i, chunks[i], args.snap_dir, args.out_dir, resume) for i in range(nw)]):
                    stats.append(res)
        cache_dir = out_dir / "limits_by_code"
        frames = []; missing = []
        for code in codes:
            p = cache_dir / f"{code}.parquet"
            if not p.exists():
                missing.append(code); continue
            try:
                frames.append(pd.read_parquet(p))
            except Exception as exc:  # noqa: BLE001
                missing.append(code)
                print(f"[limits] combine ERROR {code}: {exc!r}", flush=True)
        if not frames:
            raise RuntimeError("no per-code daily limit parquet files found")
        daily = pd.concat(frames, ignore_index=True)
        daily = daily.drop_duplicates(["date", "code"], keep="last").sort_values(["date", "code"]).reset_index(drop=True)
        daily.to_parquet(daily_path, index=False, compression="snappy")
        scan_meta = {"n_expected_codes": len(codes), "n_codes": int(daily["code"].nunique()),
                     "missing_codes": missing, "n_rows": int(len(daily)),
                     "date_min": int(daily["date"].min()), "date_max": int(daily["date"].max()),
                     "workers": nw, "resume": resume,
                     "elapsed_sec": round(time.perf_counter() - t0, 1),
                     "worker_stats": stats}
        (out_dir / "snap_limits_scan_meta.json").write_text(json.dumps(scan_meta, indent=2), encoding="utf-8")
        print("[limits] scan done", json.dumps({k: v for k, v in scan_meta.items() if k not in ("worker_stats", "missing_codes")}), flush=True)
        print(f"[limits] missing_codes={len(missing)}", flush=True)
    else:
        scan_meta = None
    daily = pd.read_parquet(daily_path)
    print(f"[limits] crosscheck rows={len(daily)}", flush=True)
    res = crosscheck(daily, Path(args.db))
    if scan_meta is not None:
        res["scan_meta"] = scan_meta
    out_path = Path(args.out) if args.out else out_dir / "limit_crosscheck_result.json"
    out_path.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[limits] wrote {out_path}", flush=True)
    print(json.dumps(res["snapshot_hits_vs_history_status"], indent=2), flush=True)
    print(json.dumps(res["history_status_touch_vs_snapshot"], indent=2), flush=True)


if __name__ == "__main__":
    main()
