"""面值退市风险过滤（PV）× 全八折回测。

口径矩阵（同一折内串行）：

- ``raw``               : 无注入，逐位核对冻结 D0 基线；
- ``PV_allow``          : 市场交易日窗口 + 不可判定放行（**主口径 A**）；
- ``PV_deny``           : 市场交易日窗口 + 不可判定禁止（**主口径 B**）；
- ``PV_ownrows_allow``  : 自身最近 20 条有效收盘 + 放行（窗口口径敏感性）。

冻结规则（``backtest/cnn_adapter/par_value_filter.py``）：20 个市场交易日窗口内
收盘 <1.0 元的天数 >= 15 → 禁止新买入；有效观测 <15 → 不可判定，按政策放行
（乐观假设）或禁止（保守假设）。「连续 15 日」被计数规则严格包含，不另设条件。

只过滤新买入；不改变排名、不强制卖出；预算分母 ``pre_filter``。
PIT：只用归属日及之前原始收盘价，不用未来行情与最终退市结果。

产物：``logs/parvalue_v2/``，每折一个 json。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT))

from backtest.cnn_adapter.par_value_filter import (  # noqa: E402
    WINDOW_MODE_MARKET,
    WINDOW_MODE_OWN_ROWS,
    build_par_value_status,
    par_value_buy_lookup,
)
from scripts.research import egroup8_run as E  # noqa: E402
from scripts.research.walkforward_eval import (  # noqa: E402
    build_fold_execution_context,
    load_index,
    slice_window,
)

PREDS_ROOT = E.PREDS_ROOT
FROZEN_BT = E.FROZEN_BT
OUT = Path("logs/parvalue_v2")
INITIAL_CAPITAL = E.INITIAL_CAPITAL
FOLDS = [f"F{i}" for i in range(1, 9)]
BUY_BAND = E.BUY_BAND
SELL_BUFFER = E.SELL_BUFFER

GROUP_SPECS = {
    "raw": None,
    "PV_allow": {"window_mode": WINDOW_MODE_MARKET, "policy": "allow"},
    "PV_deny": {"window_mode": WINDOW_MODE_MARKET, "policy": "deny"},
    "PV_ownrows_allow": {"window_mode": WINDOW_MODE_OWN_ROWS, "policy": "allow"},
}
GROUPS = list(GROUP_SPECS)

PAR_VALUE_CLOSE_CACHE = (
    Path(__file__).resolve().parents[2] / "tmp" / "raw_close_2021_2025.parquet")


def load_close_frame(codes) -> pd.DataFrame:
    if not PAR_VALUE_CLOSE_CACHE.is_file():
        raise FileNotFoundError(
            f"缺少面值过滤收盘价缓存 {PAR_VALUE_CLOSE_CACHE}；"
            "用 tmp/build_close_cache.py 生成（原始价，非复权）")
    frame = pd.read_parquet(PAR_VALUE_CLOSE_CACHE)
    frame["date"] = pd.to_datetime(frame["date"]).dt.normalize()
    frame["code"] = frame["code"].astype(str)
    frame = frame[frame["code"].isin(set(codes))]
    print(f"  close cache hit rows={len(frame)}", flush=True)
    return frame


def load_calendar() -> np.ndarray:
    index_dates, _ = load_index(E.DEFAULT_INDEX_DIR_WIN, E.DEFAULT_BENCHMARK)
    return np.sort(pd.to_datetime(pd.Series(list(index_dates)))
                   .dt.normalize().to_numpy())


def build_status(closes, keys, spec, calendar):
    return build_par_value_status(
        closes, keys, window_mode=spec["window_mode"],
        unverifiable_policy=spec["policy"], calendar=calendar)


def run_group(*, group, cache, context, statuses):
    spec = GROUP_SPECS[group]
    kwargs: dict = {}
    if spec is not None:
        kwargs = {
            "buy_eligible_lookup": par_value_buy_lookup(statuses[group]),
            "buy_budget_denominator": "pre_filter",
        }
    t0 = time.perf_counter()
    outcome = E._run_with_adapter(cache=cache, context=context, group=group, **kwargs)
    return E.extract_metrics(group, outcome, time.perf_counter() - t0)


def run_fold(fold_name: str, groups) -> dict:
    fold = E.get_fold(fold_name)
    preds = E.load_preds(str(PREDS_ROOT / fold_name / "preds.npz"))
    cache, _days = slice_window(preds, fold.test_start, fold.test_end)
    index_dates, _ = load_index(E.DEFAULT_INDEX_DIR_WIN, E.DEFAULT_BENCHMARK)
    context = build_fold_execution_context(
        cache, fold_name=fold.name, index_dates=index_dates,
        raw_market_dir=E.DEFAULT_RAW_MARKET_DIR, status_db=E.DEFAULT_STATUS_DB,
        st_policy="roster", corporate_actions=True)

    calendar = np.sort(pd.to_datetime(pd.Series(list(index_dates)))
                       .dt.normalize().to_numpy())
    signal_dates = np.sort(pd.unique(
        pd.to_datetime(np.asarray(cache["dates"])).normalize()))
    codes = sorted({str(c) for c in np.asarray(cache["codes"])})
    closes = load_close_frame(codes)
    keys = pd.MultiIndex.from_product(
        [signal_dates, codes], names=["date", "code"]).to_frame(index=False)

    statuses: dict = {}
    window_summary: dict = {}
    for group in groups:
        spec = GROUP_SPECS[group]
        if spec is None:
            continue
        t0 = time.perf_counter()
        st = build_status(closes, keys, spec, calendar)
        statuses[group] = st
        counts = st["par_value_status"].value_counts().to_dict()
        window_summary[group] = {
            "window_mode": spec["window_mode"],
            "unverifiable_policy": spec["policy"],
            "n_keys": int(len(st)),
            "status_counts": {k: int(v) for k, v in counts.items()},
            "share_at_risk": float((st["par_value_status"] == "at_risk").mean()),
            "share_unverifiable": float(
                (st["par_value_status"] == "unverifiable").mean()),
            "build_sec": round(time.perf_counter() - t0, 1),
        }
        print(f"[{fold_name}/{group}] status {counts} "
              f"({window_summary[group]['build_sec']}s)", flush=True)

    results = {}
    for group in groups:
        print(f"[{fold_name}/{group}] running...", flush=True)
        results[group] = run_group(group=group, cache=cache, context=context,
                                   statuses=statuses)
        r = results[group]
        print(f"[{fold_name}/{group}] ret={r['total_return']:+.6f} "
              f"buys={r['buy_filled']} fees={r['fees_main']:.0f} "
              f"{r['engine_sec']}s", flush=True)

    raw_buys = set(results["raw"]["_buys"])
    blocked = {}
    for group in groups:
        if GROUP_SPECS[group] is not None:
            blocked[group] = sorted(raw_buys - set(results[group]["_buys"]))

    ref_path = FROZEN_BT / fold_name / "backtest.json"
    frozen = json.loads(ref_path.read_text(encoding="utf-8")) if ref_path.is_file() else None
    frozen_ret = frozen["primary"]["target"]["total_return"] if frozen else None
    raw_ret = results["raw"]["total_return"]

    return {
        "fold": fold_name,
        "window": [str(pd.Timestamp(signal_dates.min()).date()),
                   str(pd.Timestamp(signal_dates.max()).date())],
        "buy_band": BUY_BAND,
        "sell_threshold": BUY_BAND + SELL_BUFFER,
        "groups": {g: {k: v for k, v in r.items() if not k.startswith("_")}
                   for g, r in results.items()},
        "status_definitions": window_summary,
        "blocked_buys": blocked,
        "raw_buys_total": len(raw_buys),
        "raw_vs_frozen": {
            "raw_total_return": raw_ret,
            "frozen_total_return": frozen_ret,
            "abs_diff": (abs(raw_ret - frozen_ret)
                         if frozen_ret is not None else None),
            "bitwise_equal": (raw_ret == frozen_ret)
            if frozen_ret is not None else None,
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", nargs="*", default=FOLDS)
    ap.add_argument("--groups", nargs="*", default=GROUPS)
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()

    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)
    started = time.time()
    for fold_name in args.folds:
        target = out_root / f"{fold_name}.json"
        if target.is_file():
            existing = json.loads(target.read_text(encoding="utf-8"))
            have = set(existing.get("groups", {}))
            if set(args.groups).issubset(have):
                print(f"[{fold_name}] skip (already has {sorted(have)})", flush=True)
                continue
        payload = run_fold(fold_name, args.groups)
        target.write_text(json.dumps(payload, ensure_ascii=False, indent=1,
                                     default=str), encoding="utf-8")
        print(f"[{fold_name}] written {target} ({time.time()-started:.0f}s elapsed)",
              flush=True)
    print(f"ALL DONE in {time.time()-started:.0f}s", flush=True)


if __name__ == "__main__":
    main()
