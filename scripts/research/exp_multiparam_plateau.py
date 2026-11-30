"""Multi-parameter plateau verification (target_size, ensemble weights, budget, board_cap, stop_loss, tax_stress) reusing FoldExecutionContext per fold."""
from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.research import walkforward_eval as wfe
from scripts.research.neighborhood_validation import (
    DEFAULT_BENCHMARK,
    DEFAULT_INDEX_DIR_POSIX,
    DEFAULT_INDEX_DIR_WIN,
    load_index,
    slice_window,
)
from scripts.research.walkforward_folds_v2 import FOLD_NAMES_V2, get_fold_v2_for_protocol

CNN_ROOT = Path("D:/code/cnn_full_20260905/cnn/logs/walkforward_v2_halfyear_fullcalendar")
R2_ROOT = Path("logs/exp_round2_signals")
R3_ROOT = Path("logs/exp_round3_signals")
OUT_ROOT = Path("logs/exp_multiparam_plateau")


def _daily_centered_rank(values: np.ndarray, dates: np.ndarray) -> np.ndarray:
    df = pd.DataFrame({"date": dates, "val": values})
    ranks = df.groupby("date", sort=False)["val"].rank(pct=True, method="average") - 0.5
    return ranks.to_numpy(dtype=np.float64)


def _eval_fold(fold_name: str) -> tuple[str, dict[str, dict]]:
    ft0 = time.perf_counter()
    fold = get_fold_v2_for_protocol(fold_name, "half_year")

    # Load base signals and align
    cnn_d = np.load(CNN_ROOT / fold_name / "preds.npz", allow_pickle=True)
    xgb_d = np.load(R2_ROOT / "xgb_f80_exp" / fold_name / "preds.npz", allow_pickle=True)
    mlp_d = np.load(R3_ROOT / "mlp_f80" / fold_name / "preds.npz", allow_pickle=True)

    df_c = pd.DataFrame({"date": cnn_d["dates"], "code": cnn_d["codes"].astype(str), "cnn": cnn_d["exp_ret"], "y": cnn_d["true_ret"]})
    df_x = pd.DataFrame({"date": xgb_d["dates"], "code": xgb_d["codes"].astype(str), "xgb": xgb_d["exp_ret"]})
    df_m = pd.DataFrame({"date": mlp_d["dates"], "code": mlp_d["codes"].astype(str), "mlp": mlp_d["exp_ret"]})

    m = df_c.merge(df_x, on=["date", "code"]).merge(df_m, on=["date", "code"])
    dates = m["date"].to_numpy()
    codes = m["code"].to_numpy(dtype="<U9")
    y_true = m["y"].to_numpy(dtype=np.float64)

    rc = _daily_centered_rank(m["cnn"].to_numpy(dtype=np.float64), dates)
    rx = _daily_centered_rank(m["xgb"].to_numpy(dtype=np.float64), dates)
    rm = _daily_centered_rank(m["mlp"].to_numpy(dtype=np.float64), dates)

    def _make_cache(wm: float, wx: float, wc: float) -> tuple[dict, np.ndarray]:
        preds = {
            "exp_ret": (wm * rm + wx * rx + wc * rc) * 0.05,
            "true_ret": y_true,
            "dates": dates,
            "codes": codes,
        }
        return slice_window(preds, fold.test_start, fold.test_end)

    base_cache, days = _make_cache(1 / 3, 1 / 3, 1 / 3)
    index_dir = DEFAULT_INDEX_DIR_WIN if sys.platform == "win32" else DEFAULT_INDEX_DIR_POSIX
    index_dates, index_close = load_index(index_dir, DEFAULT_BENCHMARK)
    actual_lo, actual_hi = str(days[0]), str(days[-1])
    bench_declared = wfe.benchmark_window(index_dates, index_close, fold.test_start, fold.test_end)
    bench_actual = wfe.benchmark_window(index_dates, index_close, actual_lo, actual_hi)
    periods = int(len(days)) - 1

    # Build raw execution context ONCE for pretax and ONCE for 20% tax stress
    ctx_pretax = wfe.build_fold_execution_context(
        base_cache, fold_name=fold_name, index_dates=index_dates,
        raw_market_dir=wfe.DEFAULT_RAW_MARKET_DIR, status_db=wfe.DEFAULT_STATUS_DB,
        st_policy="roster", corporate_actions=True, dividend_tax_policy=wfe.DEFAULT_DIVIDEND_TAX_POLICY,
    )
    ctx_tax = wfe.build_fold_execution_context(
        base_cache, fold_name=fold_name, index_dates=index_dates,
        raw_market_dir=wfe.DEFAULT_RAW_MARKET_DIR, status_db=wfe.DEFAULT_STATUS_DB,
        st_policy="roster", corporate_actions=True, dividend_tax_policy="cash_dividend_20pct_stress",
    )

    def _run_cfg(cache: dict, ctx: wfe.FoldExecutionContext, **params) -> dict:
        outcome = wfe._run_fold_backtest(
            cache, parquet=wfe.DEFAULT_PARQUET, mode="target", context=ctx,
            raw_market_dir=wfe.DEFAULT_RAW_MARKET_DIR, fee_mode="historical", **params,
        )
        row = wfe._record(
            dict(outcome.account_evaluation), benchmark_declared=bench_declared,
            benchmark_actual=bench_actual, periods=periods,
            semantics=outcome.account_semantics, end_state=outcome.end_state, **params,
        )
        return {
            "annual": float(row["annual"]),
            "excess": float(row["excess"]),
            "sharpe": float(row["sharpe"]),
            "mdd": float(row["max_drawdown"]),
            "turnover": float(row["turnover"]),
            "stale": int(row.get("stale_mark_count", 0)),
            "pass": bool(row["annual"] >= 0 and row["excess"] > 0),
        }

    out: dict[str, dict] = {}

    # 1. target_size plateau at fixed threshold=800
    for ts in (30, 50, 80, 100, 120, 150, 200):
        out[f"ts_{ts}_thr800"] = _run_cfg(base_cache, ctx_pretax, target_size=ts, sell_buffer=800 - ts)

    # 2. Ensemble weights simplex plateau around (1/3, 1/3, 1/3) at target_size=100, sell_buffer=700
    weight_configs = {
        "w_40_30_30": (0.40, 0.30, 0.30),
        "w_30_40_30": (0.30, 0.40, 0.30),
        "w_30_30_40": (0.30, 0.30, 0.40),
        "w_50_25_25": (0.50, 0.25, 0.25),
        "w_25_50_25": (0.25, 0.50, 0.25),
        "w_25_25_50": (0.25, 0.25, 0.50),
        "w_45_25_30": (0.45, 0.25, 0.30),
        "w_35_35_30": (0.35, 0.35, 0.30),
    }
    for name, (wm, wx, wc) in weight_configs.items():
        c, _ = _make_cache(wm, wx, wc)
        out[name] = _run_cfg(c, ctx_pretax, target_size=100, sell_buffer=700)

    # 3. Budget denominator, board_cap, stop_loss, tax stress at target_size=100, sell_buffer=700
    out["budget_fixed_nav"] = _run_cfg(base_cache, ctx_pretax, target_size=100, sell_buffer=700, buy_budget_denominator="fixed_nav")
    out["board_cap_3"] = _run_cfg(base_cache, ctx_pretax, target_size=100, sell_buffer=700, board_cap=3)
    out["stop_05_10"] = _run_cfg(base_cache, ctx_pretax, target_size=100, sell_buffer=700, stop_half=0.05, stop_full=0.10)
    out["stop_08_15"] = _run_cfg(base_cache, ctx_pretax, target_size=100, sell_buffer=700, stop_half=0.08, stop_full=0.15)
    out["stop_10_20"] = _run_cfg(base_cache, ctx_pretax, target_size=100, sell_buffer=700, stop_half=0.10, stop_full=0.20)
    out["tax_20pct_stress"] = _run_cfg(base_cache, ctx_tax, target_size=100, sell_buffer=700)

    print(f"  done {fold_name} ({len(out)} configs) in {time.perf_counter()-ft0:.1f}s", flush=True)
    return fold_name, out


def main() -> None:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    results: dict[str, dict[str, dict]] = {}
    with ThreadPoolExecutor(max_workers=2) as pool:
        futs = [pool.submit(_eval_fold, f) for f in FOLD_NAMES_V2]
        for fut in as_completed(futs):
            f, res = fut.result()
            results[f] = res

    out_file = OUT_ROOT / "multiparam_plateau.json"
    out_file.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nFinished all {len(results)} folds in {time.perf_counter()-t0:.1f}s -> {out_file}")

    cfg_names = list(results["F1"].keys())
    print("\n=== MULTI-PARAMETER PLATEAU SUMMARY (F1..F10) ===")
    print("config             | pass  | pos_exc | med_ann | med_exc  | med_mdd | mean_sharpe | stale")
    for name in cfg_names:
        rows = [results[f][name] for f in FOLD_NAMES_V2]
        passes = sum(1 for r in rows if r["pass"])
        pos_exc = sum(1 for r in rows if r["excess"] > 0)
        anns = [r["annual"] for r in rows]
        excs = [r["excess"] for r in rows]
        mdds = [r["mdd"] for r in rows]
        shps = [r["sharpe"] for r in rows]
        st = sum(r["stale"] for r in rows)
        print(
            f"{name:18s} | {passes:2d}/10 | {pos_exc:2d}/10   | {np.median(anns)*100:+6.2f}% | "
            f"{np.median(excs)*100:+6.2f}pp | {np.median(mdds)*100:6.2f}% | {np.mean(shps):+10.2f} | {st}"
        )


if __name__ == "__main__":
    main()
