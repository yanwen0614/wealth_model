"""fixed_nav 建仓预算单因素实验 × 全八折（只回测，不重训）。

预注册（跑前冻结，见 docs/research/entry_budget_fixed_nav_20261108.md）：

- 对照组 ``actual``：``budget = available_cash / len(candidates)``（当前冻结主档）。
- 处理组 ``fixed_nav``：``budget = min(nav/max_holdings, available_cash/slots)``。

其余全部冻结不动：同一 preds.npz、同一 BUY_BAND/SELL_BUFFER、同一费用/滑点/
执行日历/公司行动/ST 政策、同一 ``st_policy=roster``。

产物：``logs/entry_budget/``。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.research import egroup8_run as E  # noqa: E402
from scripts.research.walkforward_eval import (  # noqa: E402
    build_fold_execution_context,
    load_index,
    slice_window,
)

OUT = Path("logs/entry_budget")
PREDS_ROOT = Path("logs/walkforward_d0_fullcalendar")
FROZEN_BT = Path("logs/walkforward_d0_fullcalendar_bt")

GROUPS = {
    "baseline_actual": "actual",
    "fixed_nav": "fixed_nav",
}


def run_group(*, group, cache, context):
    kwargs = {}
    mode = GROUPS[group]
    if mode != "actual":
        kwargs["buy_budget_denominator"] = mode
    t0 = time.perf_counter()
    outcome = E._run_with_adapter(cache=cache, context=context, group=group, **kwargs)
    return E.extract_metrics(group, outcome, time.perf_counter() - t0)


def run_fold(fold_name: str) -> dict:
    fold = E.get_fold(fold_name)
    preds = E.load_preds(str(PREDS_ROOT / fold_name / "preds.npz"))
    cache, _days = slice_window(preds, fold.test_start, fold.test_end)
    index_dates, _ = load_index(E.DEFAULT_INDEX_DIR_WIN, E.DEFAULT_BENCHMARK)
    context = build_fold_execution_context(
        cache, fold_name=fold.name, index_dates=index_dates,
        raw_market_dir=E.DEFAULT_RAW_MARKET_DIR, status_db=E.DEFAULT_STATUS_DB,
        st_policy="roster", corporate_actions=True)

    results = {}
    for group in GROUPS:
        print(f"[{fold_name}/{group}] running...", flush=True)
        r = run_group(group=group, cache=cache, context=context)
        results[group] = r
        print(f"[{fold_name}/{group}] ret={r['total_return']:+.6f} "
              f"buys={r['buy_filled']} fees={r['fees_main']:.0f} "
              f"{r['engine_sec']}s", flush=True)

    ref_path = FROZEN_BT / fold_name / "backtest.json"
    frozen = json.loads(ref_path.read_text(encoding="utf-8")) if ref_path.is_file() else None
    frozen_ret = frozen["primary"]["target"]["total_return"] if frozen else None

    return {
        "fold": fold_name,
        "window": [str(fold.test_start), str(fold.test_end)],
        "frozen_d0_return": frozen_ret,
        "frozen_match": (
            None if frozen_ret is None
            else bool(abs(results["baseline_actual"]["total_return"] - frozen_ret) < 1e-12)
        ),
        "groups": {g: {k: v for k, v in r.items() if not k.startswith("_")}
                   for g, r in results.items()},
        "buys": {g: sorted(r.get("_buys", [])) for g, r in results.items()},
    }


def _json_default(value):
    if hasattr(value, "isoformat"):
        return value.isoformat()
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    return str(value)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fold", default=None, help="单折，如 F5；缺省全八折")
    parser.add_argument("--out-root", default=str(OUT))
    args = parser.parse_args()

    out = Path(args.out_root)
    out.mkdir(parents=True, exist_ok=True)

    folds = [args.fold] if args.fold else list(E.FOLDS)
    payload = {}
    for fold_name in folds:
        t0 = time.time()
        payload[fold_name] = run_fold(fold_name)
        (out / f"{fold_name}.json").write_text(
            json.dumps(payload[fold_name], ensure_ascii=False, indent=1, default=_json_default), encoding="utf-8")
        print(f"[{fold_name}] done {time.time()-t0:.1f}s", flush=True)

    rows = []
    for fold_name, data in payload.items():
        for group, r in data["groups"].items():
            rows.append({
                "fold": fold_name,
                "group": group,
                "total_return": r["total_return"],
                "fees_main": r["fees_main"],
                "buy_filled": r["buy_filled"],
                "sell_filled": r["sell_filled"],
                "peak_occupancy": r.get("peak_occupancy"),
                "avg_cash_pct": r.get("avg_cash_pct"),
            })
    frame = pd.DataFrame(rows)
    frame.to_csv(out / "matrix.csv", index=False, encoding="utf-8")
    print(frame.to_string(index=False))


if __name__ == "__main__":
    main()
