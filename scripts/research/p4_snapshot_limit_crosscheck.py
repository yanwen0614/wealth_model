"""P4 snapshot limit-price vs history_status cross-check (read-only).

Snapshot files ``Z:/dev/snapshot/<code>/<year>.parquet`` store daily limit prices
in ``high_limited`` / ``low_limited`` (scaled 1e6, constant intraday on valid
continuous/close rows), with ``pre_close_price`` (scaled 1e6). Per day we pick
the first valid continuous/close row (positive limit prices), verify intraday
constancy across all valid rows, derive the limit rates, and compare with
``Z:/prd/quant_data_prd.db::history_status`` rows for 2024-2026.

``--mode sample`` scans a deterministic stratified subset (default 400 codes);
``--mode full`` scans all 5,293 snapshot codes. The output records the exact
coverage mode; sample results are never reported as full-market.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

STANDARD_RATES = (0.05, 0.10, 0.20, 0.30)
SENTINEL_MIN = 10**10
COLS = ["orig_time", "high_limited", "low_limited", "pre_close_price"]


def _classify(rate: float) -> tuple[str, float]:
    for target in STANDARD_RATES:
        if abs(rate - target) <= 0.012:
            return f"{int(round(target * 100))}pct", target
    return "other", rate


def _scan_stock_year(args: tuple[str, str, dict[str, tuple]]) -> dict:
    code, year_s, hs_for_code = args
    path = Path("Z:/dev/snapshot") / code / f"{year_s}.parquet"
    if not path.exists():
        return {"code": code, "year": year_s, "missing": True}
    t0 = time.perf_counter()
    table = pq.read_table(path, columns=COLS)
    ot = table.column("orig_time").to_numpy()
    hi = table.column("high_limited").to_numpy().astype(np.int64)
    lo = table.column("low_limited").to_numpy().astype(np.int64)
    pc = table.column("pre_close_price").to_numpy().astype(np.int64)
    day = (ot // 10**9).astype(np.int64)
    n = len(day)
    if n == 0:
        return {"code": code, "year": year_s, "rows": 0}
    starts = np.r_[0, np.flatnonzero(np.diff(day) != 0) + 1]
    days = day[starts]
    stats = {
        "rows": int(n), "days": int(len(days)),
        "intraday_nonconst_days": 0, "invalid_price_days": 0,
        "intraday_nonconst_samples": [],
        "regime_counts": {}, "asymmetry_days": 0,
        "other_rate_samples": [], "hs_any": 0, "hs_event": 0, "hs_touch": 0,
        "hs_explicit_up": 0, "hs_explicit_down": 0,
        "explicit_match": 0, "explicit_mismatch": 0, "explicit_mismatch_samples": [],
        "explicit_999_match": 0, "explicit_999_mismatch": 0,
        "nonstandard_expected_rows": 0, "nonstandard_found_rows": 0,
        "nonstandard_missing_samples": [],
        "pct5_days": 0, "pct5_hs_st1": 0, "pct5_hs_any": 0, "pct5_hs_st0": 0,
        "hs_st1_days": 0, "hs_st1_regimes": {}, "hs_limit_only_rows": 0,
        "valid_price_days": 0,
        "min_day": int(days.min()), "max_day": int(days.max()),
    }
    ends = np.r_[starts[1:], n]

    def add_sample(key: str, value: dict) -> None:
        if len(stats[key]) < 10:
            stats[key].append(value)

    for day_v, s, e in zip(days, starts, ends, strict=True):
        d = int(day_v)
        row = hs_for_code.get(d)
        if row is not None:
            stats["hs_any"] += 1
            if row["record_type"] is None:
                stats["hs_event"] += 1
            elif row["record_type"] == "touch":
                stats["hs_touch"] += 1
            if row["up"] is not None or row["down"] is not None:
                stats["hs_limit_only_rows"] += 1
            if row["st"] == 1:
                stats["hs_st1_days"] += 1
        h_s, l_s, p_s = hi[s:e], lo[s:e], pc[s:e]
        valid_idx = np.flatnonzero((h_s > 0) & (l_s > 0) & (p_s > 0))
        if valid_idx.size == 0:
            stats["invalid_price_days"] += 1
            if row is not None and row["st"] == 1:
                stats["hs_st1_regimes"]["invalid_day"] = stats["hs_st1_regimes"].get("invalid_day", 0) + 1
            continue
        stats["valid_price_days"] += 1
        vh, vl, vp = h_s[valid_idx], l_s[valid_idx], p_s[valid_idx]
        if len(np.unique(vh)) > 1 or len(np.unique(vl)) > 1 or len(np.unique(vp)) > 1:
            stats["intraday_nonconst_days"] += 1
            add_sample("intraday_nonconst_samples", {
                "code": code, "date": d, "hi_values": sorted({int(x) for x in np.unique(vh)})[:4],
                "lo_values": sorted({int(x) for x in np.unique(vl)})[:4],
                "pc_values": sorted({int(x) for x in np.unique(vp)})[:4]})
        h, l, p = int(vh[0]), int(vl[0]), int(vp[0])
        if h >= SENTINEL_MIN or l >= SENTINEL_MIN:
            regime = "no_limit_999"
            stats["regime_counts"][regime] = stats["regime_counts"].get(regime, 0) + 1
            if row is not None and row["up"] == 999.0 and row["down"] == 999.0:
                stats["explicit_999_match"] += 1
            elif row is not None and (row["up"] is not None or row["down"] is not None):
                stats["explicit_999_mismatch"] += 1
        else:
            ru = h / p - 1.0
            rd = 1.0 - l / p
            reg_u, _ = _classify(ru)
            reg_d, _ = _classify(rd)
            regime = reg_u if reg_u == reg_d else "other"
            if reg_u != reg_d:
                stats["asymmetry_days"] += 1
            stats["regime_counts"][regime] = stats["regime_counts"].get(regime, 0) + 1
            if regime == "other":
                add_sample("other_rate_samples", {
                    "code": code, "date": d, "up_rate": round(ru, 4), "down_rate": round(rd, 4),
                    "high": h, "low": l, "pre_close": p})
            if row is not None:
                for recorded, actual, name in ((row["up"], ru, "up"), (row["down"], rd, "down")):
                    if recorded is None:
                        continue
                    if recorded == 999.0:
                        if regime != "no_limit_999":
                            stats["explicit_mismatch"] += 1
                            add_sample("explicit_mismatch_samples", {
                                "code": code, "date": d, "side": name, "recorded": recorded,
                                "snapshot_rate": round(actual, 4), "regime": regime})
                        continue
                    stats["hs_explicit_up" if name == "up" else "hs_explicit_down"] += 1
                    if abs(float(recorded) - actual) <= 0.012:
                        stats["explicit_match"] += 1
                    else:
                        stats["explicit_mismatch"] += 1
                        add_sample("explicit_mismatch_samples", {
                            "code": code, "date": d, "side": name, "recorded": recorded,
                            "snapshot_rate": round(actual, 4), "regime": regime})
            # abnormal-mask contract: limit rate not in {0.1,0.2,0.05} requires an event row
            if regime not in ("10pct", "20pct", "5pct"):
                stats["nonstandard_expected_rows"] += 1
                if row is not None:
                    stats["nonstandard_found_rows"] += 1
                else:
                    add_sample("nonstandard_missing_samples", {
                        "code": code, "date": d, "regime": regime,
                        "high": h, "low": l, "pre_close": p})
            if regime == "5pct":
                stats["pct5_days"] += 1
                if row is not None:
                    stats["pct5_hs_any"] += 1
                    if row["st"] == 1:
                        stats["pct5_hs_st1"] += 1
                    elif row["st"] == 0:
                        stats["pct5_hs_st0"] += 1
        if row is not None and row["st"] == 1:
            stats["hs_st1_regimes"][regime] = stats["hs_st1_regimes"].get(regime, 0) + 1
    stats["code"] = code; stats["year"] = year_s
    stats["seconds"] = round(time.perf_counter() - t0, 3)
    return stats


def _load_history_status(db_path: str) -> tuple[dict[str, dict[int, dict]], dict]:
    con = sqlite3.connect(f"file:{Path(db_path).as_posix()}?mode=ro", uri=True)
    con.execute("PRAGMA query_only=ON")
    try:
        rows = con.execute(
            "select 证券代码, 交易日期, 是否ST, 是否除权除息, 是否停牌, 涨停幅度, 跌停幅度, 记录类型 "
            "from history_status where 交易日期 between 20240101 and 20261231"
        ).fetchall()
    finally:
        con.close()
    by_code: dict[str, dict[int, dict]] = {}
    dup = 0
    for code, d, st, ex, susp, up, down, rtype in rows:
        code_s = str(code); day_i = int(d)
        if day_i in by_code.setdefault(code_s, {}):
            dup += 1
            # prefer event row over touch if both exist
            prev = by_code[code_s][day_i]
            if prev["record_type"] == "touch" and rtype is None:
                pass
            else:
                continue
        by_code[code_s][day_i] = {
            "st": int(st) if st is not None else None,
            "ex": int(ex) if ex is not None else None,
            "susp": int(susp) if susp is not None else None,
            "up": None if up is None else float(up),
            "down": None if down is None else float(down),
            "record_type": rtype if rtype in (None, "touch") else str(rtype),
        }
    return by_code, {"rows_2024_2026": len(rows), "codes_2024_2026": len(by_code),
                     "duplicate_code_days": dup}


def run(mode: str, sample_size: int, workers: int, db_path: str,
        explicit_codes: list[str] | None = None) -> dict:
    root = Path("Z:/dev/snapshot")
    all_dirs = sorted([p for p in root.iterdir() if p.is_dir()])
    all_codes = [p.name for p in all_dirs]
    if explicit_codes:
        codes = sorted(explicit_codes)
        coverage_mode = "explicit_codes"
    elif mode == "full":
        codes = all_codes
        coverage_mode = "full_market"
    else:
        buckets: dict[str, list[str]] = {}
        for c in all_codes:
            buckets.setdefault(c[-3:], []).append(c)
        per = max(1, sample_size // max(1, len(buckets)))
        codes = []
        for suf in sorted(buckets):
            ranked = sorted(buckets[suf], key=lambda c: hashlib.md5(c.encode()).hexdigest())
            codes.extend(ranked[:per])
        seen = set(codes)
        rest = sorted([c for c in all_codes if c not in seen],
                      key=lambda c: hashlib.md5(c.encode()).hexdigest())
        codes.extend(rest[: max(0, sample_size - len(codes))])
        codes = sorted(codes)
        coverage_mode = "sample_hash_stratified"
    hs_by_code, hs_meta = _load_history_status(db_path)
    tasks = []
    for code in codes:
        hs_code = hs_by_code.get(code, {})
        for year in ("2024", "2025", "2026"):
            if (root / code / f"{year}.parquet").exists():
                tasks.append((code, year, hs_code))
    print(f"[snap] mode={coverage_mode} codes={len(codes)} tasks={len(tasks)} workers={workers}",
          flush=True)
    t0 = time.perf_counter()
    agg = {
        "rows": 0, "days": 0, "valid_price_days": 0, "intraday_nonconst_days": 0,
        "invalid_price_days": 0, "asymmetry_days": 0, "regime_counts": {},
        "hs_any": 0, "hs_event": 0, "hs_touch": 0,
        "hs_explicit_up": 0, "hs_explicit_down": 0, "explicit_match": 0,
        "explicit_mismatch": 0, "explicit_999_match": 0, "explicit_999_mismatch": 0,
        "nonstandard_expected_rows": 0, "nonstandard_found_rows": 0,
        "pct5_days": 0, "pct5_hs_st1": 0, "pct5_hs_any": 0, "pct5_hs_st0": 0,
        "hs_st1_days": 0, "hs_limit_only_rows": 0,
    }
    hs_st1_regimes: dict[str, int] = {}
    sample_keys = (
        "explicit_mismatch_samples", "nonstandard_missing_samples", "other_rate_samples",
        "intraday_nonconst_samples",
    )
    samples: dict[str, list] = {k: [] for k in sample_keys}
    per_code_summary = {}
    date_min, date_max = None, None
    done = 0
    results = []
    if workers <= 1:
        for task in tasks:
            results.append(_scan_stock_year(task)); done += 1
            if done % 200 == 0:
                print(f"[snap] {done}/{len(tasks)} {time.perf_counter()-t0:.1f}s", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futs = [pool.submit(_scan_stock_year, t) for t in tasks]
            for fut in as_completed(futs):
                results.append(fut.result()); done += 1
                if done % 200 == 0:
                    print(f"[snap] {done}/{len(tasks)} {time.perf_counter()-t0:.1f}s", flush=True)
    for r in results:
        if r.get("missing"):
            continue
        per_code_summary.setdefault(r["code"], {"years": [], "days": 0})
        per_code_summary[r["code"]]["years"].append(r["year"])
        per_code_summary[r["code"]]["days"] += r.get("days", 0)
        if r.get("min_day") is not None:
            date_min = r["min_day"] if date_min is None else min(date_min, r["min_day"])
            date_max = r["max_day"] if date_max is None else max(date_max, r["max_day"])
        for k, value in list(agg.items()):
            v = r.get(k, 0)
            if isinstance(value, dict):
                for kk, vv in v.items():
                    value[kk] = value.get(kk, 0) + vv
            else:
                agg[k] = value + v
        for kk, vv in r.get("hs_st1_regimes", {}).items():
            hs_st1_regimes[kk] = hs_st1_regimes.get(kk, 0) + vv
        for k, bucket in samples.items():
            if len(bucket) < 30:
                bucket.extend(r.get(k, [])[: 30 - len(bucket)])
    return {
        "coverage_mode": coverage_mode,
        "codes_scanned": len(per_code_summary),
        "codes_universe": len(all_codes),
        "files_scanned": sum(len(v["years"]) for v in per_code_summary.values()),
        "sample_codes": codes[:20] if coverage_mode != "full_market" else None,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "history_status_2024_2026": hs_meta,
        "date_range": [date_min, date_max],
        "aggregate": agg,
        "hs_st1_regimes": hs_st1_regimes,
        "samples": samples,
        "per_code_days_min_max": [
            min((v["days"] for v in per_code_summary.values()), default=0),
            max((v["days"] for v in per_code_summary.values()), default=0),
        ] if per_code_summary else [0, 0],
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="P4 snapshot high/low_limited vs history_status cross-check")
    p.add_argument("--mode", choices=("sample", "full"), default="sample")
    p.add_argument("--sample-size", type=int, default=400)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--db", default="Z:/prd/quant_data_prd.db")
    p.add_argument("--codes", default=None, help="comma-separated codes smoke test")
    p.add_argument("--out", default=None)
    args = p.parse_args(argv)
    explicit = [c.strip() for c in args.codes.split(",")] if args.codes else None
    out_s = args.out or f"logs/p4_gates_20261227/snapshot_limit_crosscheck_{args.mode}.json"
    result = run(args.mode, args.sample_size, args.workers, args.db, explicit)
    out = Path(out_s)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print("wrote", out, "| mode=", result["coverage_mode"], "codes=", result["codes_scanned"],
          "files=", result["files_scanned"], "elapsed=", result["elapsed_sec"])
    print("aggregate:", result["aggregate"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
