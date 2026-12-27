"""P4 gate audit: dividend-tax ledger data gap and approximate holding-period recompute.

Read-only audit for the 14 `B4060_robust_v2` windows:
  1. Inventories implemented dividend events in each fold execution calendar
     (cash / share / mixed / missing pay date) and rights-issue announcements.
  2. Runs the offline approximate `holding_period_tax.py` recompute on the
     existing `c3_ledger` F1..F10 ledgers (es_f60_w50_t1000) to quantify the
     difference between static 20% withholding and holding-period brackets.
  3. Emits a compact JSON under ``--out`` (default logs/p4_gates_20261227/).

This is a data-gap / approximate recompute audit, not a formal after-tax account.
The statutory path (`tax_ledger`/`tax_cash_policy`/`tax_ca_runner`) needs a frozen
CA snapshot, caller-asserted source facts and source coverage not present for these
14 folds; see docs/research/p4_gates_boundary_20261227.md.
"""
from __future__ import annotations

import argparse
import json
import sqlite3
from datetime import date
from pathlib import Path

import numpy as np

from scripts.research import holding_period_tax as hpt
from scripts.research.neighborhood_validation import DEFAULT_BENCHMARK, load_index, slice_window
from scripts.research.walkforward_actions import build_execution_calendar
from scripts.research.walkforward_b4060_pit import ALL_FOLDS, _get_fold
from scripts.research.walkforward_folds_v2 import FOLD_NAMES_V2


def run(db_path: str, ledger_root: str, fold_index_root: str, ledger_index_dir: str) -> dict:
    con = sqlite3.connect(f"file:{Path(db_path).as_posix()}?mode=ro", uri=True)
    con.execute("PRAGMA query_only=ON")
    try:
        idx_raw, _ = load_index(ledger_index_dir, DEFAULT_BENCHMARK)
        idx_s = [x if isinstance(x, str) else str(np.datetime64(x, "D")) for x in idx_raw]
        fold_events = {}
        union_codes: set[str] = set()
        for fn in ALL_FOLDS:
            fold = _get_fold(fn, "expanding")
            fi = np.load(Path(fold_index_root) / f"{fn}.npz", allow_pickle=True)
            _, days = slice_window(
                {"exp_ret": np.zeros(len(fi["dates"])), "true_ret": fi["true_ret"],
                 "dates": fi["dates"], "codes": fi["codes"]},
                fold.test_start, fold.test_end,
            )
            cal = build_execution_calendar(
                idx_s, signal_start=date.fromisoformat(str(days[0])),
                signal_end=date.fromisoformat(str(days[-1])), buffer_days=3,
            )
            start_i = int(cal[0].strftime("%Y%m%d"))
            end_i = int(cal[-1].strftime("%Y%m%d"))
            rows = con.execute(
                "select 证券代码, 股权登记日, 除权除息日, 派息日, 每股派息税前, 每股送转, "
                "每股送股比例, 每股转增比例 from dividend "
                "where 方案进度='3' and 除权除息日 between ? and ?",
                (start_i, end_i),
            ).fetchall()
            codes = set()
            n_cash = n_share = n_mixed = n_miss_pay = n_miss_pay_cash = 0
            sum_cash_ps = 0.0
            for code, _rec, _ex, pay, cash, total, bonus, cap in rows:
                codes.add(str(code))
                cash_v = float(cash or 0.0)
                share = ((total or 0.0) > 0) or ((bonus or 0.0) > 0) or ((cap or 0.0) > 0)
                if cash_v > 0:
                    n_cash += 1
                    sum_cash_ps += cash_v
                    if pay is None or int(pay) == 0:
                        n_miss_pay_cash += 1
                if share:
                    n_share += 1
                if cash_v > 0 and share:
                    n_mixed += 1
                if pay is None or int(pay) == 0:
                    n_miss_pay += 1
            ri = con.execute(
                "select count(*), count(distinct 证券代码) from right_issue "
                "where 方案进度='3' and 公告日期 between ? and ?",
                (start_i, end_i),
            ).fetchone()
            fold_events[fn] = {
                "window": [str(cal[0]), str(cal[-1])],
                "test": [fold.test_start, fold.test_end],
                "div_events": len(rows),
                "div_cash_events": n_cash,
                "div_share_events": n_share,
                "div_mixed_events": n_mixed,
                "div_missing_pay": n_miss_pay,
                "div_missing_pay_cash": n_miss_pay_cash,
                "div_codes": len(codes),
                "sum_cash_per_share": sum_cash_ps,
                "right_issue_announced": int(ri[0]),
                "right_issue_codes": int(ri[1]),
            }
            union_codes |= codes
        # Global schema-level missingness across applicable implemented dividends.
        glob = con.execute(
            "select count(*), "
            "sum(case when 除权除息日 is null or 除权除息日=0 then 1 else 0 end), "
            "sum(case when 派息日 is null or 派息日=0 then 1 else 0 end), "
            "sum(case when (coalesce(每股送转,0)>0 or coalesce(每股送股比例,0)>0 or coalesce(每股转增比例,0)>0) then 1 else 0 end), "
            "sum(case when coalesce(每股派息税前,0)>0 and (coalesce(每股送转,0)>0 or coalesce(每股送股比例,0)>0 or coalesce(每股转增比例,0)>0) then 1 else 0 end) "
            "from dividend where 方案进度='3' and 除权除息日>=20150909"
        ).fetchone()
        rights_glob = con.execute(
            "select count(*), count(distinct 证券代码) from right_issue where 方案进度='3'"
        ).fetchone()
    finally:
        con.close()

    ledger_rows = []
    tot_gross = tot_flat = tot_hp = 0.0
    tot_events = 0
    tot_codes: set[str] = set()
    for fn in FOLD_NAMES_V2:
        lp = Path(ledger_root) / fn / "ledger.jsonl"
        if not lp.is_file():
            continue
        r = hpt.analyze_fold(ledger_path=lp, db_path=db_path)
        codes = sorted({e["code"] for e in r["events"]})
        ledger_rows.append({
            "fold": fn, "window": r["window"], "n_events": len(r["events"]),
            "gross": r["gross"], "withheld_20flat": r["withheld_20flat"],
            "withheld_hp": r["withheld_holding_period"], "delta": r["delta_vs_20flat"],
            "weighted_rate": r["weighted_rate"], "codes": codes,
            "by_bracket": {k: {"gross": v["gross"], "withheld": v["withheld"],
                               "share_pct": v["share_pct"]}
                           for k, v in r["by_bracket"].items()},
            "isolated_events": len(r.get("isolated_events", [])),
        })
        tot_gross += r["gross"]; tot_flat += r["withheld_20flat"]
        tot_hp += r["withheld_holding_period"]; tot_events += len(r["events"])
        tot_codes |= set(codes)

    return {
        "fold_db_events": fold_events,
        "union_div_codes_14fold": len(union_codes),
        "db_global_implemented_20150909_plus": {
            "events": int(glob[0]), "missing_ex_date": int(glob[1] or 0),
            "missing_pay_date": int(glob[2] or 0), "share_events": int(glob[3] or 0),
            "mixed_cash_share_events": int(glob[4] or 0),
        },
        "db_right_issue_implemented": {
            "rows": int(rights_glob[0]), "codes": int(rights_glob[1]),
            "schema_missing_record_ex_date": True,
        },
        "existing_c3_ledger_m10": {
            "arm": "es_f60_w50_t1000 (existing c3_ledger, F1..F10 only; not exp_min v2)",
            "is_formal_after_tax_budget": False,
            "approximation": hpt.APPROXIMATION,
            "folds": ledger_rows,
            "totals": {
                "events": tot_events, "gross": tot_gross,
                "withheld_20flat": tot_flat, "withheld_hp": tot_hp,
                "delta": tot_hp - tot_flat,
                "weighted_rate": (tot_hp / tot_gross) if tot_gross else 0.0,
                "codes": len(tot_codes),
            },
        },
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="P4 tax-ledger gap and approximate holding-period audit")
    p.add_argument("--db", default="Z:/prd/quant_data_prd.db")
    p.add_argument("--ledger-root", default="logs/b4060_robust_20261226/c3_ledger")
    p.add_argument("--fold-index-root", default="logs/b4060_robust_20261226/fold_index")
    p.add_argument("--index-dir", default="Z:/prd/kline_index/day")
    p.add_argument("--out", default="logs/p4_gates_20261227/tax_gap_audit.json")
    args = p.parse_args(argv)
    result = run(args.db, args.ledger_root, args.fold_index_root, args.index_dir)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {out}")
    t = result["existing_c3_ledger_m10"]["totals"]
    print("approx c3_ledger F1..F10:", t)
    print("14-fold union dividend codes:", result["union_div_codes_14fold"],
          "global:", result["db_global_implemented_20150909_plus"],
          "rights:", result["db_right_issue_implemented"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
