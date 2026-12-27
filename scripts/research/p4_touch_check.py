"""P4 touch-row verification against snapshot daily limit prices (light follow-up).

Uses the same deterministic 400-code sample selection as
``p4_snapshot_limit_crosscheck.py --mode sample --sample-size 400`` (unless
``--codes`` is supplied). Only codes that have ``history_status`` touch rows in
2024-2026 are read from the snapshot, plus their snapshot high/low/close prices
to check whether the day actually hit the limit.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

STANDARD_RATES = (0.05, 0.10, 0.20, 0.30)
SENTINEL_MIN = 10**10
COLS = ["orig_time", "high_limited", "low_limited", "pre_close_price",
        "high_price", "low_price", "close_price"]


def _classify(rate: float) -> tuple[str, float]:
    for target in STANDARD_RATES:
        if abs(rate - target) <= 0.012:
            return f"{int(round(target * 100))}pct", target
    return "other", rate


def _sample_codes(root: Path, sample_size: int) -> list[str]:
    all_codes = sorted(p.name for p in root.iterdir() if p.is_dir())
    buckets: dict[str, list[str]] = {}
    for c in all_codes:
        buckets.setdefault(c[-3:], []).append(c)
    per = max(1, sample_size // max(1, len(buckets)))
    codes: list[str] = []
    for suf in sorted(buckets):
        ranked = sorted(buckets[suf], key=lambda c: hashlib.md5(c.encode()).hexdigest())
        codes.extend(ranked[:per])
    seen = set(codes)
    rest = sorted([c for c in all_codes if c not in seen],
                  key=lambda c: hashlib.md5(c.encode()).hexdigest())
    codes.extend(rest[: max(0, sample_size - len(codes))])
    return sorted(codes)


def _daily_limits_for_code(root: Path, code: str, dates: set[int]) -> dict[int, dict]:
    out: dict[int, dict] = {}
    years = sorted({str(d // 10000) for d in dates})
    for year in years:
        p = root / code / f"{year}.parquet"
        if not p.exists():
            continue
        t = pq.read_table(p, columns=COLS)
        ot = t.column("orig_time").to_numpy()
        day = (ot // 10**9).astype(np.int64)
        hi_l = t.column("high_limited").to_numpy().astype(np.int64)
        lo_l = t.column("low_limited").to_numpy().astype(np.int64)
        pc = t.column("pre_close_price").to_numpy().astype(np.int64)
        hi_p = t.column("high_price").to_numpy().astype(np.int64)
        lo_p = t.column("low_price").to_numpy().astype(np.int64)
        cl_p = t.column("close_price").to_numpy().astype(np.int64)
        for d in sorted(dates & {int(x) for x in np.unique(day)}):
            m = day == d
            h_s, l_s, p_s = hi_l[m], lo_l[m], pc[m]
            valid = np.flatnonzero((h_s > 0) & (l_s > 0) & (p_s > 0))
            if valid.size == 0:
                out[d] = {"valid": False}
                continue
            h, l, p = int(h_s[valid[0]]), int(l_s[valid[0]]), int(p_s[valid[0]])
            hp = hi_p[m][valid]; lp = lo_p[m][valid]; cp = cl_p[m][valid]
            hp = hp[hp > 0]; lp = lp[lp > 0]; cp = cp[cp > 0]
            day_high = int(hp.max()) if hp.size else None
            day_low = int(lp.min()) if lp.size else None
            day_close = int(cp[-1]) if cp.size else None
            if h >= SENTINEL_MIN or l >= SENTINEL_MIN:
                regime = "no_limit_999"; ru = rd = None
            else:
                ru = h / p - 1.0; rd = 1.0 - l / p
                reg_u, _ = _classify(ru); reg_d, _ = _classify(rd)
                regime = reg_u if reg_u == reg_d else "other"
            out[d] = {
                "valid": True, "regime": regime, "rate_up": round(ru, 4) if ru is not None else None,
                "rate_down": round(rd, 4) if rd is not None else None,
                "high_limited": h, "low_limited": l, "pre_close": p,
                "day_high": day_high, "day_low": day_low, "day_close": day_close,
                "hit_high": bool(day_high is not None and day_high >= h and h < SENTINEL_MIN),
                "hit_low": bool(day_low is not None and day_low <= l and l < SENTINEL_MIN),
                "close_at_high": bool(day_close is not None and day_close == h and h < SENTINEL_MIN),
                "close_at_low": bool(day_close is not None and day_close == l and l < SENTINEL_MIN),
            }
    return out


def run(root_s: str, db_path: str, sample_size: int, explicit_codes: list[str] | None) -> dict:
    root = Path(root_s)
    codes = sorted(explicit_codes) if explicit_codes else _sample_codes(root, sample_size)
    code_set = set(codes)
    con = sqlite3.connect(f"file:{Path(db_path).as_posix()}?mode=ro", uri=True)
    con.execute("PRAGMA query_only=ON")
    try:
        rows = con.execute(
            "select 证券代码, 交易日期, 是否ST, 涨停幅度, 跌停幅度, 记录类型 "
            "from history_status where 记录类型='touch' and 交易日期 between 20240101 and 20261231"
        ).fetchall()
    finally:
        con.close()
    touches = [r for r in rows if str(r[0]) in code_set]
    by_code: dict[str, set[int]] = {}
    for code, d, *_ in touches:
        by_code.setdefault(str(code), set()).add(int(d))
    daily_by_code = {code: _daily_limits_for_code(root, code, dates)
                     for code, dates in by_code.items()}
    details = []
    for code, d, st, up, down, _rtype in touches:
        info = daily_by_code.get(str(code), {}).get(int(d))
        if info is None:
            details.append({"code": str(code), "date": int(d), "snapshot_row": False})
            continue
        if not info.get("valid"):
            details.append({"code": str(code), "date": int(d), "snapshot_row": True,
                            "valid_limit": False, "recorded_up": up, "recorded_down": down})
            continue
        match = None
        if up is not None and down is not None:
            if float(up) == 999.0:
                match = info["regime"] == "no_limit_999"
            elif info["rate_up"] is not None:
                match = (abs(float(up) - info["rate_up"]) <= 0.012
                         and abs(float(down) - info["rate_down"]) <= 0.012)
        details.append({
            "code": str(code), "date": int(d), "snapshot_row": True, "valid_limit": True,
            "recorded_up": up, "recorded_down": down, "regime": info["regime"],
            "rate_up": info["rate_up"], "rate_down": info["rate_down"],
            "limit_rate_match": match, "hit_high": info["hit_high"],
            "hit_low": info["hit_low"], "close_at_high": info["close_at_high"],
            "close_at_low": info["close_at_low"],
            "day_high": info["day_high"], "day_low": info["day_low"],
            "day_close": info["day_close"], "high_limited": info["high_limited"],
            "low_limited": info["low_limited"], "pre_close": info["pre_close"],
        })
    valid = [x for x in details if x.get("valid_limit")]
    return {
        "sample_codes": len(codes), "touch_rows_in_sample": len(touches),
        "touch_codes_with_rows": len(by_code),
        "touch_rows_snapshot_valid": len(valid),
        "touch_limit_rate_match": sum(1 for x in valid if x.get("limit_rate_match") is True),
        "touch_limit_rate_mismatch": sum(1 for x in valid if x.get("limit_rate_match") is False),
        "touch_limit_rate_unknown": sum(1 for x in valid if x.get("limit_rate_match") is None),
        "touch_confirmed_hit_high_or_low": sum(
            1 for x in valid if x.get("hit_high") or x.get("hit_low")),
        "touch_confirmed_hit_high": sum(1 for x in valid if x.get("hit_high")),
        "touch_confirmed_hit_low": sum(1 for x in valid if x.get("hit_low")),
        "touch_confirmed_close_at_limit": sum(
            1 for x in valid if x.get("close_at_high") or x.get("close_at_low")),
        "details": details,
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="P4 touch-row vs snapshot verification")
    p.add_argument("--root", default="Z:/dev/snapshot")
    p.add_argument("--db", default="Z:/prd/quant_data_prd.db")
    p.add_argument("--sample-size", type=int, default=400)
    p.add_argument("--codes", default=None)
    p.add_argument("--out", default="logs/p4_gates_20261227/touch_check.json")
    args = p.parse_args(argv)
    explicit = [c.strip() for c in args.codes.split(",")] if args.codes else None
    res = run(args.root, args.db, args.sample_size, explicit)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    summary = {k: v for k, v in res.items() if k != "details"}
    print(json.dumps(summary, ensure_ascii=False))
    print("wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
