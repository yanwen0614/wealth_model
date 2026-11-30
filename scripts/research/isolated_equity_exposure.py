"""八折隔离权益冲突的「完整生命周期」持仓暴露核查。

只读：不修改任何生产代码路径，只复用现有回测上下文与快照。

核查口径（review 2026-11-06 明确要求，不能只看除权日）：
- 权利按**登记日**确定（登记日 = 除权日前一交易日，A 股惯例），
  登记日持有即享有权益，即使除权日前已卖出；
- 追踪除权 → 应收 → 支付 → 上市 全区间；
- 「事件日期在窗口内但从未持有」才可明确排除。

输出 `logs/isolated_equity_exposure/exposure.json` 与终端表格。
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from dataclasses import replace
from datetime import date, timedelta
from pathlib import Path
from typing import Any

from backtest_core.contracts.config import ExecutionConfig

from scripts.research.neighborhood_validation import load_index, slice_window
from scripts.research.walkforward_eval import (
    DEFAULT_BENCHMARK,
    DEFAULT_INDEX_DIR_POSIX,
    DEFAULT_INDEX_DIR_WIN,
    DEFAULT_PARQUET,
    DEFAULT_RAW_MARKET_DIR,
    DEFAULT_STATUS_DB,
    _run_fold_backtest,
    build_fold_execution_context,
    load_preds,
)
from scripts.research.walkforward_folds import get_fold

FOLDS = [f"F{i}" for i in range(1, 9)]
PRIMARY_TARGET = (100, 500)

# 未上市权益的常见滞留天数上界（登记日之后多少天内都算生命周期覆盖）。
# 送转股份通常 T+1 上市；现金分红支付更晚，取 30 个日历日作宽松上界，
# 并在结果中显式标注该假设，避免把「未持有」误判成「无暴露」。
CASH_PAYMENT_HORIZON_DAYS = 30


def _registration_day(ex_date: date, calendar: list[date]) -> date | None:
    """登记日 = 除权日前最后一个交易日。"""
    prior = [day for day in calendar if day < ex_date]
    return prior[-1] if prior else None


def _build_holdings_index(snapshots) -> dict[str, dict[date, float]]:
    """code -> {date: shares}（只保留 shares > 0 的日）。"""
    held: dict[str, dict[date, float]] = defaultdict(dict)
    for snap in snapshots:
        for code, position in snap.positions.items():
            if float(position.shares) > 0:
                held[str(code)][snap.date] = float(position.shares)
    return dict(held)


def classify_event(event: dict[str, Any], held: dict[date, float],
                   calendar: list[date]) -> dict[str, Any]:
    """按完整生命周期给单条隔离事件定性。"""
    code = str(event.get("code"))
    ex_date_raw = event.get("ex_date")
    ex_date = date.fromisoformat(str(ex_date_raw)) if ex_date_raw else None
    row: dict[str, Any] = {
        "code": code,
        "ex_date": str(ex_date_raw),
        "dividend_object": event.get("dividend_object"),
        "table_total": event.get("table_total"),
        "cash_pretax_per_share": event.get("cash_pretax_per_share"),
        "observed_multiplier": event.get("observed_multiplier"),
        "factor_implied_total": event.get("factor_implied_total"),
        "isolation_reason": event.get("isolation_reason"),
    }
    if ex_date is None or not held:
        row["verdict"] = "no_position_ever"
        row["exposure"] = "none"
        return row

    reg_day = _registration_day(ex_date, calendar)
    held_days = sorted(held)
    row["registration_day"] = reg_day.isoformat() if reg_day else None
    row["first_held_day"] = held_days[0].isoformat() if held_days else None
    row["last_held_day"] = held_days[-1].isoformat() if held_days else None

    shares_on_reg = float(held.get(reg_day, 0.0)) if reg_day else 0.0
    shares_on_ex = float(held.get(ex_date, 0.0))
    # 生命周期窗口：登记日 → 现金支付宽松上界
    window_end = (ex_date + timedelta(days=CASH_PAYMENT_HORIZON_DAYS)) if ex_date else ex_date
    held_in_window = [
        day for day in held_days
        if ex_date and (reg_day is None or day >= reg_day) and day <= window_end
    ]

    row["shares_on_registration_day"] = shares_on_reg
    row["shares_on_ex_date"] = shares_on_ex
    row["held_days_in_lifecycle"] = len(held_in_window)
    row["cash_pretax_entitlement"] = (
        round(shares_on_reg * float(event.get("cash_pretax_per_share") or 0.0), 2)
        if shares_on_reg else 0.0
    )
    share_ratio = event.get("table_total")
    row["share_entitlement_upper"] = (
        round(shares_on_reg * float(share_ratio), 4)
        if shares_on_reg and share_ratio else 0.0
    )

    if shares_on_reg > 0:
        row["verdict"] = "entitled_on_registration"
        row["exposure"] = "EXPOSED"
    elif shares_on_ex > 0:
        row["verdict"] = "held_on_ex_date_only"
        row["exposure"] = "EXPOSED"
    elif held_in_window:
        row["verdict"] = "held_in_lifecycle_window"
        row["exposure"] = "EXPOSED"
    else:
        row["verdict"] = "not_held_in_lifecycle"
        row["exposure"] = "none"
    return row


def audit_fold(fold_name: str, *, parquet: str, raw_market_dir: str,
               status_db: str, index_dir: str) -> dict[str, Any] | None:
    preds_path = Path("logs/walkforward_d0") / fold_name / "preds.npz"
    if not preds_path.exists():
        print(f"[{fold_name}] 缺 preds，跳过", flush=True)
        return None
    fold = get_fold(fold_name)
    preds = load_preds(str(preds_path))
    cache, _days = slice_window(preds, fold.test_start, fold.test_end)
    index_dates, _ = load_index(index_dir, DEFAULT_BENCHMARK)
    context = build_fold_execution_context(
        cache, fold_name=fold_name, index_dates=index_dates,
        raw_market_dir=raw_market_dir, status_db=status_db,
        st_policy="roster", corporate_actions=True,
    )
    events = list((context.diagnostics.get("actions") or {}).get("isolated_events") or [])
    print(f"[{fold_name}] 隔离事件 {len(events)} 条，跑主档回测取快照...", flush=True)

    context = replace(context, execution_config=ExecutionConfig(final_liquidation="mark"))
    outcome = _run_fold_backtest(
        cache, parquet=parquet, mode="target", context=context,
        raw_market_dir=raw_market_dir, fee_mode="historical",
        target_size=PRIMARY_TARGET[0], sell_buffer=PRIMARY_TARGET[1],
    )
    snapshots = [s for s in outcome.result.account_snapshots
                 if outcome.evaluation_date is None or s.date <= outcome.evaluation_date]
    held = _build_holdings_index(snapshots)
    calendar = list(context.calendar)

    rows = []
    for event in events:
        code = str(event.get("code"))
        rows.append(classify_event(event, held.get(code, {}), calendar))

    exposed = [r for r in rows if r["exposure"] == "EXPOSED"]
    verdicts = defaultdict(int)
    for r in rows:
        verdicts[r["verdict"]] += 1
    print(f"[{fold_name}] 隔离 {len(rows)} | 有暴露 {len(exposed)} | {dict(verdicts)}", flush=True)
    return {
        "fold": fold_name,
        "isolated_count": len(rows),
        "exposed_count": len(exposed),
        "verdicts": dict(verdicts),
        "snapshot_count": len(snapshots),
        "rows": rows,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet", default=DEFAULT_PARQUET)
    ap.add_argument("--out-root", default="logs/isolated_equity_exposure")
    ap.add_argument("--folds", nargs="*", default=FOLDS)
    ap.add_argument("--raw-market-dir", default=DEFAULT_RAW_MARKET_DIR)
    ap.add_argument("--status-db", default=DEFAULT_STATUS_DB)
    ap.add_argument("--index-dir", default=None)
    args = ap.parse_args()

    import sys
    index_dir = args.index_dir or (
        DEFAULT_INDEX_DIR_WIN if sys.platform == "win32" else DEFAULT_INDEX_DIR_POSIX)
    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    results = []
    for fold_name in args.folds:
        result = audit_fold(
            fold_name, parquet=args.parquet, raw_market_dir=args.raw_market_dir,
            status_db=args.status_db, index_dir=index_dir)
        if result:
            results.append(result)

    total_isolated = sum(r["isolated_count"] for r in results)
    total_exposed = sum(r["exposed_count"] for r in results)
    payload = {
        "assumption_registration_day": "除权日前最后一个交易日",
        "assumption_cash_payment_horizon_days": CASH_PAYMENT_HORIZON_DAYS,
        "total_isolated": total_isolated,
        "total_exposed": total_exposed,
        "folds": results,
    }
    (out_root / "exposure.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== 汇总 ===")
    print(f"隔离事件 {total_isolated} 条，生命周期内有持仓暴露 {total_exposed} 条")
    for r in results:
        print(f"  {r['fold']}: {r['isolated_count']} 隔离 / {r['exposed_count']} 暴露 "
              f"{r['verdicts']}")
    print(f"\n写入 {out_root / 'exposure.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
