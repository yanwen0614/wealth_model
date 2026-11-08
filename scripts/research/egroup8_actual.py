"""E 组主口径（W0 / actual 预算分母）四组 × 八折 + 连续账户。

与 ``egroup8_run.py`` 的唯一差别是 ``buy_budget_denominator="actual"``：
现金 ÷「截空槽后实际合格新候选数」，被股票池排除者不占预算、份额流向实际成交者。
这是 E 主结果口径；``egroup8/`` 下的 pre_filter 矩阵单列为预算政策敏感性。

用法：
  python tmp/egroup8_actual.py --folds F1 --groups B0 E2      # 等价性核验
  python tmp/egroup8_actual.py --folds F1 F2 ... --groups E1 E3
  python tmp/egroup8_actual.py --continuous B0                # 单组连续账户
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

from scripts.research import egroup8_run as B  # noqa: E402  复用数据加载与指标提取
from scripts.research.walkforward_eval import (  # noqa: E402
    DEFAULT_BENCHMARK,
    DEFAULT_INDEX_DIR_WIN,
    DEFAULT_RAW_MARKET_DIR,
    DEFAULT_STATUS_DB,
    build_fold_execution_context,
    load_index,
    slice_window,
)
from scripts.research.walkforward_folds import ACCEPTANCE_FOLDS, get_fold  # noqa: E402
from scripts.run_backtest import load_preds  # noqa: E402

OUT = Path("logs/egroup8_actual")
BUDGET_MODE = "actual"


def run_group_actual(*, group, cache, context, frames) -> dict:
    import dataclasses

    from backtest.cnn_adapter.predictions import CnnPredictionAdapter

    kwargs = {}
    if group != "raw":
        frame = frames[group]
        score_col = "exp_ret" if group in ("B0", "E1") else "residual_score"
        score_by_key = {
            (pd.Timestamp(d).date(), code): float(v)
            for d, code, v in zip(frame["date"], frame["code"], frame[score_col],
                                  strict=True)
        }

        class _ScoredAdapter(CnnPredictionAdapter):
            def predictions_for_date(self, trading_date):
                base = super().predictions_for_date(trading_date)
                out = []
                for pred in base:
                    value = score_by_key.get((trading_date, pred.instrument_id))
                    if value is None:
                        continue
                    out.append(dataclasses.replace(pred, value=value))
                return tuple(sorted(out, key=lambda p: (-p.value, p.instrument_id)))

        rank_universe, buy_eligible = B._lookups(frame, score_col)
        kwargs = {
            "prediction_adapter_factory": _ScoredAdapter,
            "rank_universe_lookup": rank_universe,
            "buy_eligible_lookup": buy_eligible,
            "buy_budget_denominator": BUDGET_MODE,
        }
    t0 = time.perf_counter()
    outcome = B._run_with_adapter(cache=cache, context=context, group=group, **kwargs)
    elapsed = time.perf_counter() - t0
    return B.extract_metrics(group, outcome, elapsed)


def run_fold_actual(fold_name: str, groups) -> dict:
    fold = get_fold(fold_name)
    preds = load_preds(str(B.PREDS_ROOT / fold_name / "preds.npz"))
    cache, _days = slice_window(preds, fold.test_start, fold.test_end)
    index_dates, _ = load_index(DEFAULT_INDEX_DIR_WIN, DEFAULT_BENCHMARK)
    context = build_fold_execution_context(
        cache, fold_name=fold.name, index_dates=index_dates,
        raw_market_dir=DEFAULT_RAW_MARKET_DIR, status_db=DEFAULT_STATUS_DB,
        st_policy="roster", corporate_actions=True)

    codes = sorted({str(c) for c in np.asarray(cache["codes"])})
    signal_dates = pd.to_datetime(np.asarray(cache["dates"])).normalize()
    start = signal_dates.min() - pd.Timedelta(days=120)
    end = signal_dates.max()
    market = B.load_market_frame(codes, start, end)
    tot_share = B.load_tot_share(codes, start, end)
    market_full = market.merge(tot_share, on=["date", "code"], how="inner")
    listing = B.build_listing_days(codes, np.sort(pd.unique(signal_dates)))

    frames = B.build_group_frames(cache, market_full, listing)
    b0 = frames["B0"]
    coverage = {
        "n_u0_rows": int(len(b0)),
        "n_signal_days": int(b0["date"].nunique()),
        "mean_u0_per_day": float(b0.groupby("date").size().mean()),
        "mean_ud_per_day": float(b0.groupby("date")["in_ud"].sum().mean()),
        "ud_share_of_u0": float(b0["in_ud"].mean()),
        "u0_coverage_vs_raw": float(len(b0) / max(len(np.isfinite(
            np.asarray(cache["exp_ret"], dtype=float))), 1)),
    }
    print(f"[{fold_name}] coverage {json.dumps(coverage)}", flush=True)

    results = {}
    for group in groups:
        print(f"[{fold_name}/{group}/actual] running...", flush=True)
        results[group] = run_group_actual(group=group, cache=cache, context=context,
                                          frames=frames)
        r = results[group]
        print(f"[{fold_name}/{group}] ret={r['total_return']:+.6f} "
              f"turn={r['turnover_engine']:.3f} peak={r['peak_occupancy']} "
              f"buys={r['buy_filled']} fees={r['fees']:.0f} {r['engine_sec']}s", flush=True)

    ref_path = B.FROZEN_BT / fold_name / "backtest.json"
    frozen = json.loads(ref_path.read_text(encoding="utf-8")) if ref_path.is_file() else None
    frozen_ret = (frozen["primary"]["target"]["total_return"] if frozen else None)
    raw_ret = results.get("raw", {}).get("total_return")
    return {
        "fold": fold_name,
        "budget_denominator": BUDGET_MODE,
        "window": [str(signal_dates.min().date()), str(signal_dates.max().date())],
        "coverage": coverage,
        "groups": {g: {k: v for k, v in r.items() if not k.startswith("_")}
                   for g, r in results.items()},
        "raw_vs_frozen": {
            "raw_total_return": raw_ret,
            "frozen_total_return": frozen_ret,
            "abs_diff": abs(raw_ret - frozen_ret) if raw_ret is not None
            and frozen_ret is not None else None,
            "bitwise_equal": (raw_ret == frozen_ret) if raw_ret is not None
            and frozen_ret is not None else None,
        },
    }


# ------------------------------------------------------------- 连续账户


def run_continuous(group: str) -> dict:
    """单组单一连续账户：F1–F8 一次引擎调用，折边界只切信号、不重新注资。"""
    import dataclasses

    import scripts.research.walkforward_continuous as wc
    from backtest.cnn_adapter import runner as PATCHED
    from backtest.cnn_adapter.predictions import CnnPredictionAdapter

    # 1) 先按折构造组内分数与股票池
    per_date_score: dict = {}
    per_date_rank: dict = {}
    per_date_buy: dict = {}
    coverage = {}
    for fold in ACCEPTANCE_FOLDS:
        name = fold.name
        preds = load_preds(str(B.PREDS_ROOT / name / "preds.npz"))
        cache, _days = slice_window(preds, fold.test_start, fold.test_end)
        codes = sorted({str(c) for c in np.asarray(cache["codes"])})
        signal_dates = pd.to_datetime(np.asarray(cache["dates"])).normalize()
        market = B.load_market_frame(codes, signal_dates.min() - pd.Timedelta(days=120),
                                     signal_dates.max())
        tot_share = B.load_tot_share(codes, signal_dates.min() - pd.Timedelta(days=120),
                                     signal_dates.max())
        market_full = market.merge(tot_share, on=["date", "code"], how="inner")
        listing = B.build_listing_days(codes, np.sort(pd.unique(signal_dates)))
        frames = B.build_group_frames(cache, market_full, listing)
        frame = frames[group]
        score_col = "exp_ret" if group in ("B0", "E1") else "residual_score"
        for d, sub in frame.groupby("date"):
            day = pd.Timestamp(d).date()
            per_date_score[day] = dict(zip(sub["code"], sub[score_col].astype(float),
                                           strict=True))
            per_date_rank[day] = frozenset(sub.loc[sub["u0_rank"].notna(), "code"])
            per_date_buy[day] = frozenset(sub.loc[sub["buy_eligible"], "code"])
        coverage[name] = {
            "n_u0_rows": int(len(frame)),
            "mean_ud_per_day": float(frame.groupby("date")["in_ud"].sum().mean()),
        }
        print(f"[cont/{group}/{name}] frames ready", flush=True)

    class _ScoredAdapter(CnnPredictionAdapter):
        def predictions_for_date(self, trading_date):
            base = super().predictions_for_date(trading_date)
            scores = per_date_score.get(trading_date, {})
            out = []
            for pred in base:
                value = scores.get(pred.instrument_id)
                if value is None:
                    continue
                out.append(dataclasses.replace(pred, value=value))
            return tuple(sorted(out, key=lambda p: (-p.value, p.instrument_id)))

    original_adapter = PATCHED.CnnPredictionAdapter
    original_run = wc.run_cnn_backtest

    def _run_with_pool(**kwargs):
        kwargs.setdefault("rank_universe_lookup", per_date_rank)
        kwargs.setdefault("buy_eligible_lookup", per_date_buy)
        kwargs.setdefault("buy_budget_denominator", BUDGET_MODE)
        return original_run(**kwargs)

    PATCHED.CnnPredictionAdapter = _ScoredAdapter
    wc.run_cnn_backtest = _run_with_pool
    try:
        payload = wc.continuous_account(
            preds_paths=[str(B.PREDS_ROOT / fold.name / "preds.npz")
                         for fold in ACCEPTANCE_FOLDS],
            out_root=str(OUT / f"continuous_{group}"),
            mode="target", target_size=B.BUY_BAND, sell_buffer=B.SELL_BUFFER,
        )
    finally:
        PATCHED.CnnPredictionAdapter = original_adapter
        wc.run_cnn_backtest = original_run
    payload["group"] = group
    payload["budget_denominator"] = BUDGET_MODE
    payload["coverage"] = coverage
    (OUT / f"continuous_{group}").mkdir(parents=True, exist_ok=True)
    print(f"[cont/{group}] total_return={payload['total_return']:+.6f} "
          f"periods={payload['periods']}", flush=True)
    return payload


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", nargs="*", default=[])
    ap.add_argument("--groups", nargs="*", default=["B0", "E1", "E2", "E3"])
    ap.add_argument("--continuous", nargs="*", default=None)
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    started = time.time()
    if args.continuous is not None:
        for group in args.continuous:
            run_continuous(group)
        print(f"CONTINUOUS DONE in {time.time()-started:.0f}s", flush=True)
        return

    for fold_name in args.folds:
        target = OUT / f"{fold_name}.json"
        existing = {}
        if target.is_file():
            existing = json.loads(target.read_text(encoding="utf-8"))
            if set(args.groups).issubset(set(existing.get("groups", {}))):
                print(f"[{fold_name}] skip (already complete)", flush=True)
                continue
        payload = run_fold_actual(fold_name, args.groups)
        # 合并已有组，避免覆盖先前跑出的结果。
        if existing.get("groups"):
            merged = dict(existing["groups"])
            merged.update(payload["groups"])
            existing["groups"] = merged
            existing["coverage"] = payload["coverage"]
            existing["raw_vs_frozen"] = payload["raw_vs_frozen"]
            existing["budget_denominator"] = BUDGET_MODE
            payload = existing
        target.write_text(json.dumps(payload, ensure_ascii=False, indent=1, default=str),
                          encoding="utf-8")
        print(f"[{fold_name}] written {target} ({time.time()-started:.0f}s)", flush=True)
    print(f"ALL DONE in {time.time()-started:.0f}s", flush=True)


if __name__ == "__main__":
    main()
