"""Train & full-calendar infer F71 + past_only_v1 CNN-Transformer across F1..F10, then evaluate pure F71 blends on real backtest-core."""
from __future__ import annotations

import json
import subprocess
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

CNN_TRAIN_ROOT = Path("logs/walkforward_v2_halfyear_f71_pastonly")
CNN_FC_ROOT = Path("logs/walkforward_v2_halfyear_f71_pastonly_fc")
F71_EXP_ROOT = Path("logs/exp_f71_pastonly")
OUT_ROOT = Path("logs/exp_f71_pure_pipeline")


def _daily_centered_rank(values: np.ndarray, dates: np.ndarray) -> np.ndarray:
    df = pd.DataFrame({"date": dates, "val": values})
    ranks = df.groupby("date", sort=False)["val"].rank(pct=True, method="average") - 0.5
    return ranks.to_numpy(dtype=np.float64)


def _train_and_infer_cnn() -> None:
    for fold in FOLD_NAMES_V2:
        ckpt = CNN_TRAIN_ROOT / fold / "run_s42" / "best_model.pth"
        preds = CNN_FC_ROOT / fold / "preds.npz"
        if not ckpt.is_file():
            t0 = time.perf_counter()
            print(f"\n>>> Training F71 + past_only_v1 CNN-Transformer for {fold}...", flush=True)
            cmd_tr = [
                sys.executable, "-u", "-m", "scripts.research.walkforward_train",
                "--fold", fold,
                "--fold-set", "v2",
                "--train_protocol", "half_year",
                "--no-financial-features",
                "--context-membership", "past_only_v1",
                "--no_cache",
                "--batch_size", "1024",
                "--num_workers", "2",
                "--lr", "1.2e-3",
                "--patience", "5",
                "--loss_on_device",
                "--out-root", str(CNN_TRAIN_ROOT),
            ]
            subprocess.run(cmd_tr, check=True)
            print(f"<<< {fold} CNN train done in {time.perf_counter()-t0:.1f}s", flush=True)
        else:
            print(f">>> Reusing existing F71 CNN checkpoint for {fold}", flush=True)

        if not preds.is_file():
            t0 = time.perf_counter()
            print(f">>> Full-calendar inference F71 CNN for {fold}...", flush=True)
            cmd_fc = [
                sys.executable, "-u", "-m", "scripts.research.walkforward_fullcalendar",
                "--fold-set", "v2",
                "--train_protocol", "half_year",
                "--folds", fold,
                "--old-root", str(CNN_TRAIN_ROOT),
                "--out-root", str(CNN_FC_ROOT),
                "--batch_size", "1024",
            ]
            subprocess.run(cmd_fc, check=True)
            print(f"<<< {fold} CNN infer done in {time.perf_counter()-t0:.1f}s", flush=True)
        else:
            print(f">>> Reusing existing F71 CNN fullcalendar preds for {fold}", flush=True)


def _eval_fold_pure_f71(fold_name: str) -> tuple[str, dict]:
    bt_cache = OUT_ROOT / "fold_bt" / f"{fold_name}.json"
    if bt_cache.exists():
        return fold_name, json.loads(bt_cache.read_text(encoding="utf-8"))

    ft0 = time.perf_counter()
    fold = get_fold_v2_for_protocol(fold_name, "half_year")

    cnn_d = np.load(CNN_FC_ROOT / fold_name / "preds.npz", allow_pickle=True)
    xgb_d = np.load(F71_EXP_ROOT / "xgb_f71_exp" / fold_name / "preds.npz", allow_pickle=True)
    mlp_d = np.load(F71_EXP_ROOT / "mlp_f71" / fold_name / "preds.npz", allow_pickle=True)

    df_c = pd.DataFrame({"date": cnn_d["dates"], "code": cnn_d["codes"].astype(str), "cnn": cnn_d["exp_ret"], "y": cnn_d["true_ret"]})
    df_x = pd.DataFrame({"date": xgb_d["dates"], "code": xgb_d["codes"].astype(str), "xgb": xgb_d["exp_ret"]})
    df_m = pd.DataFrame({"date": mlp_d["dates"], "code": mlp_d["codes"].astype(str), "mlp": mlp_d["exp_ret"]})

    m = df_c.merge(df_x, on=["date", "code"], how="inner").merge(df_m, on=["date", "code"], how="inner")
    dates = m["date"].to_numpy()
    codes = m["code"].to_numpy(dtype="<U9")
    y_true = m["y"].to_numpy(dtype=np.float64)

    rc = _daily_centered_rank(m["cnn"].to_numpy(dtype=np.float64), dates)
    rx = _daily_centered_rank(m["xgb"].to_numpy(dtype=np.float64), dates)
    rm = _daily_centered_rank(m["mlp"].to_numpy(dtype=np.float64), dates)

    arms = {
        "cnn_f71": rc * 0.05,
        "ens_xgb71_cnn71_5050": (0.50 * rx + 0.50 * rc) * 0.05,
        "ens_xgb71_cnn71_7030": (0.70 * rx + 0.30 * rc) * 0.05,
        "ens_3arch_f71_eq": ((rm + rx + rc) / 3.0) * 0.05,
    }

    first_preds = {"exp_ret": arms["cnn_f71"], "true_ret": y_true, "dates": dates, "codes": codes}
    base_cache, days = slice_window(first_preds, fold.test_start, fold.test_end)
    index_dir = DEFAULT_INDEX_DIR_WIN if sys.platform == "win32" else DEFAULT_INDEX_DIR_POSIX
    index_dates, index_close = load_index(index_dir, DEFAULT_BENCHMARK)
    actual_lo, actual_hi = str(days[0]), str(days[-1])
    bench_declared = wfe.benchmark_window(index_dates, index_close, fold.test_start, fold.test_end)
    bench_actual = wfe.benchmark_window(index_dates, index_close, actual_lo, actual_hi)
    periods = int(len(days)) - 1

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

    configs = {
        "thr600": (ctx_pretax, {"target_size": 100, "sell_buffer": 500}),
        "thr700": (ctx_pretax, {"target_size": 100, "sell_buffer": 600}),
        "thr800": (ctx_pretax, {"target_size": 100, "sell_buffer": 700}),
        "thr900": (ctx_pretax, {"target_size": 100, "sell_buffer": 800}),
        "thr1000": (ctx_pretax, {"target_size": 100, "sell_buffer": 900}),
        "thr800_stop08_15": (ctx_pretax, {"target_size": 100, "sell_buffer": 700, "stop_half": 0.08, "stop_full": 0.15}),
        "thr800_fixed_nav": (ctx_pretax, {"target_size": 100, "sell_buffer": 700, "buy_budget_denominator": "fixed_nav"}),
        "thr800_board_cap3": (ctx_pretax, {"target_size": 100, "sell_buffer": 700, "board_cap": 3}),
        "thr800_tax20": (ctx_tax, {"target_size": 100, "sell_buffer": 700}),
    }

    fold_res = {}
    for arm_name, scores in arms.items():
        arm_dir = OUT_ROOT / arm_name / fold_name
        arm_dir.mkdir(parents=True, exist_ok=True)
        np.savez(arm_dir / "preds.npz", exp_ret=scores, true_ret=y_true, dates=dates, codes=codes)
        cache_a, _ = slice_window({"exp_ret": scores, "true_ret": y_true, "dates": dates, "codes": codes}, fold.test_start, fold.test_end)
        arm_res = {}
        for cfg_name, (ctx, params) in configs.items():
            outcome = wfe._run_fold_backtest(
                cache_a, parquet=wfe.DEFAULT_PARQUET, mode="target", context=ctx,
                raw_market_dir=wfe.DEFAULT_RAW_MARKET_DIR, fee_mode="historical", **params,
            )
            row = wfe._record(
                dict(outcome.account_evaluation), benchmark_declared=bench_declared,
                benchmark_actual=bench_actual, periods=periods,
                semantics=outcome.account_semantics, end_state=outcome.end_state, **params,
            )
            arm_res[cfg_name] = {
                "annual": float(row["annual"]),
                "total_return": float(row["total_return"]),
                "excess": float(row["excess"]),
                "sharpe": float(row["sharpe"]),
                "mdd": float(row["max_drawdown"]),
                "stale": int(row.get("stale_mark_count", 0)),
                "pass": bool(row["annual"] >= 0 and row["excess"] > 0),
            }
        fold_res[arm_name] = arm_res

    bt_cache.parent.mkdir(parents=True, exist_ok=True)
    bt_cache.write_text(json.dumps(fold_res, indent=2), encoding="utf-8")
    print(f"  [BT] {fold_name} pure F71 (4 arms x 9 configs) in {time.perf_counter()-ft0:.1f}s", flush=True)
    return fold_name, fold_res


def main() -> None:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    _train_and_infer_cnn()

    print("\nRunning pure F71 + past_only_v1 real backtest-core evaluations...", flush=True)
    bt_all = {}
    with ThreadPoolExecutor(max_workers=2) as pool:
        futs = [pool.submit(_eval_fold_pure_f71, f) for f in FOLD_NAMES_V2]
        for fut in as_completed(futs):
            f, res = fut.result()
            bt_all[f] = res

    (OUT_ROOT / "summary_pure_f71.json").write_text(json.dumps(bt_all, indent=2), encoding="utf-8")
    print("\n=== 100% PURE F71 + past_only_v1 SUMMARY (ZERO FINANCIAL LOOKAHEAD, ZERO FUTURE MEMBERSHIP) ===")
    arms = list(bt_all["F1"].keys())
    cfgs = list(bt_all["F1"][arms[0]].keys())
    for arm in arms:
        print(f"\nArm: {arm}")
        for cfg in cfgs:
            rows = [bt_all[f][arm][cfg] for f in FOLD_NAMES_V2]
            passes = sum(1 for r in rows if r["pass"])
            pos_exc = sum(1 for r in rows if r["excess"] > 0)
            anns = [r["annual"] for r in rows]
            excs = [r["excess"] for r in rows]
            mdds = [r["mdd"] for r in rows]
            st = sum(r["stale"] for r in rows)
            print(f"  {cfg:18s}: {passes:2d}/10 pass | pos_exc={pos_exc:2d}/10 | "
                  f"med_ann={np.median(anns)*100:+6.2f}% | med_exc={np.median(excs)*100:+6.2f}pp | "
                  f"med_mdd={np.median(mdds)*100:5.2f}% | stale={st}")


if __name__ == "__main__":
    main()
