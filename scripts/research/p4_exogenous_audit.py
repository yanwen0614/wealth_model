"""P4 exogenous-source tracking audit for Z:/prd (read-only, light)."""
from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path

TABLES = (
    "treasury_yield", "margin_summary", "margin_detail", "fund_share",
    "option_basic_info", "option_data", "option_mon_ctr_specs", "option_std_ctr_specs",
    "etf_data", "etf_pcf", "etf_pcf_constituent", "fund_iopv",
    "industry_daily", "block_trading", "index_constituents",
)

DIRS = (
    "option_data", "etf_data", "history_status", "treasury_yield", "factor_index",
    "kline_index", "kline", "dev", "db_snapshot", "model_features",
)


def _table_rows_from_parquet(path: Path) -> int | None:
    try:
        import pyarrow.parquet as pq
        return int(pq.ParquetFile(path).metadata.num_rows)
    except Exception:  # noqa: BLE001
        return None


def run(z_root: str, db_path: str) -> dict:
    root = Path(z_root)
    con = sqlite3.connect(f"file:{Path(db_path).as_posix()}?mode=ro", uri=True)
    con.execute("PRAGMA query_only=ON")
    tables: dict[str, dict] = {}
    try:
        all_tables = [r[0] for r in con.execute(
            "select name from sqlite_master where type='table' order by name").fetchall()]
        for t in TABLES:
            if t not in all_tables:
                tables[t] = {"exists": False}
                continue
            n = con.execute(f'select count(*) from "{t}"').fetchone()[0]
            info = {"exists": True, "rows": int(n)}
            cols = [r[1] for r in con.execute(f'pragma table_info("{t}")').fetchall()]
            date_col = next((c for c in ("交易日期", "公告日期", "trade_date") if c in cols), None)
            code_col = next((c for c in ("证券代码", "ETF代码", "行业指数代码", "index_code") if c in cols), None)
            if n and date_col:
                info["min_date"] = con.execute(f'select min("{date_col}") from "{t}"').fetchone()[0]
                info["max_date"] = con.execute(f'select max("{date_col}") from "{t}"').fetchone()[0]
            if n and code_col:
                info["distinct_codes"] = int(con.execute(f'select count(distinct "{code_col}") from "{t}"').fetchone()[0])
                if t == "fund_share":
                    info["suffix_counts"] = dict(con.execute(
                        'select substr("ETF代码",-3), count(distinct "ETF代码") from fund_share group by 1').fetchall())
            if t == "treasury_yield" and n:
                info["terms"] = [r[0] for r in con.execute(
                    "select distinct 期限 from treasury_yield order by 1").fetchall()]
            tables[t] = info
        metadata = {}
        if "metadata" in all_tables:
            for name, updated, cnt in con.execute(
                    "select table_name,last_updated,record_count from metadata"):
                if name in set(TABLES) | {"etf_data", "option_data"}:
                    metadata[name] = {"last_updated": updated, "record_count": cnt}
    finally:
        con.close()

    dirs: dict[str, dict] = {}
    for d in DIRS:
        p = root / d
        if not p.exists():
            dirs[d] = {"exists": False}
            continue
        try:
            entries = list(p.iterdir())
        except Exception as exc:  # noqa: BLE001
            dirs[d] = {"exists": True, "error": str(exc)}
            continue
        dirs[d] = {"exists": True, "immediate_entries": len(entries),
                   "sample": [x.name for x in sorted(entries)[:5]]}
    kline_index = root / "kline_index" / "day"
    kline_day = root / "kline" / "day"
    idx_names = sorted(p.name for p in kline_index.glob("*.parquet")) if kline_index.is_dir() else []
    kday_names = sorted(p.name for p in kline_day.glob("*.parquet")) if kline_day.is_dir() else []
    etf_prefix = ("510", "511", "512", "513", "515", "516", "517", "518", "588", "159")
    snapshots = {}
    db_snapshot = root / "db_snapshot"
    if db_snapshot.is_dir():
        for p in sorted(db_snapshot.glob("*.parquet")):
            snapshots[p.name] = _table_rows_from_parquet(p)
    keywords = ["future", "futures", "期货", "option", "期权", "shibor", "dr007", "north", "hsgt",
                "北向", "iopv", "pcr", "implied"]
    direct_entries = [p.name for p in root.iterdir()]
    return {
        "db_tables": tables,
        "metadata": metadata,
        "directories": dirs,
        "db_snapshot_parquet_rows": snapshots,
        "kline_index_count": len(idx_names),
        "kline_day_count": len(kday_names),
        "kline_index_etf_like": [x for x in idx_names if x[:3] in etf_prefix][:20],
        "kline_day_etf_like_count": len([x for x in kday_names if x[:3] in etf_prefix]),
        "prd_top_level_matching_keywords": [x for x in direct_entries if any(k in x.lower() for k in keywords)],
        "blocking_for_exogenous_timing": True,
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="P4 exogenous-source tracking audit")
    p.add_argument("--z-root", default="Z:/prd")
    p.add_argument("--db", default="Z:/prd/quant_data_prd.db")
    p.add_argument("--out", default="logs/p4_gates_20261227/exogenous_audit.json")
    args = p.parse_args(argv)
    result = run(args.z_root, args.db)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print("wrote", out)
    for t in ("treasury_yield", "margin_summary", "margin_detail", "fund_share", "option_data",
              "etf_data", "fund_iopv", "block_trading", "industry_daily"):
        print(t, result["db_tables"].get(t))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
