"""Look-ahead ablation & post-v2 evaluation: F71 (zero financial features) + past_only_v1 across F1..F12.

.. note::
   This script's ``ens_mlp71_xgb71_cnn`` arm mixes the **old F80 CNN** predictions
   (``--cnn-preds-root``, default ``logs/walkforward_v2_halfyear_fullcalendar``) into
   an otherwise pure-F71 signal. That arm is an ablation/对照 only and is **not**
   part of the fully look-ahead-free pure-F71 chain. The pure-F71 CNN-Transformer
   lives in ``run_f71_cnn_pipeline.py`` (``--no-financial-features
   --context-membership past_only_v1``).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import xgboost as xgb
from torch import nn

from data.labels import rank_ic
from scripts.research import walkforward_eval as wfe
from scripts.research.neighborhood_validation import (
    DEFAULT_BENCHMARK,
    DEFAULT_INDEX_DIR_POSIX,
    DEFAULT_INDEX_DIR_WIN,
    load_index,
    slice_window,
)
from scripts.research.walkforward_folds import Fold
from scripts.research.walkforward_folds_v2 import FOLD_NAMES_V2, get_fold_v2_for_protocol

CACHE_PATH = Path("logs/f71_pastonly_cache_2019_2026.npz")
# Old F80 CNN predictions (not look-ahead-free); overridable via --cnn-preds-root.
CNN_PREDS_ROOT = Path("logs/walkforward_v2_halfyear_fullcalendar")
OUT_ROOT = Path("logs/exp_f71_pastonly")

POST_V2_FOLDS = {
    "F11": Fold("F11", "2019-10-01", "2025-03-31", "2025-04-01", "2025-09-30", "2025-10-01", "2026-03-31"),
    "F12": Fold("F12", "2019-10-01", "2025-09-30", "2025-10-01", "2026-03-31", "2026-04-01", "2026-09-30"),
}


def _daily_centered_rank(values: np.ndarray, dates: np.ndarray) -> np.ndarray:
    df = pd.DataFrame({"date": dates, "val": values})
    ranks = df.groupby("date", sort=False)["val"].rank(pct=True, method="average") - 0.5
    return ranks.to_numpy(dtype=np.float32)


def _mean_ic(preds: np.ndarray, true_ret: np.ndarray, dates: np.ndarray) -> float:
    valid = np.isfinite(preds) & np.isfinite(true_ret)
    if not np.any(valid):
        return float("nan")
    df = pd.DataFrame({"d": dates[valid], "p": preds[valid], "y": true_ret[valid]})
    ics = [rank_ic(g["p"].to_numpy(), g["y"].to_numpy()) for _, g in df.groupby("d", sort=False) if len(g) >= 10]
    return float(np.mean(ics)) if ics else float("nan")


def _safe_label_mask(dates: np.ndarray, start_date: str, end_date: str, horizon_guard: int = 11) -> np.ndarray:
    s_dt = np.datetime64(start_date)
    e_dt = np.datetime64(end_date)
    in_win = (dates >= s_dt) & (dates <= e_dt)
    uniq = np.sort(np.unique(dates[in_win]))
    if len(uniq) <= horizon_guard:
        return np.zeros(len(dates), dtype=bool)
    cutoff = uniq[-horizon_guard]
    return in_win & (dates < cutoff)


class _TabularResMLP(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 256, dropout: float = 0.3) -> None:
        super().__init__()
        self.in_proj = nn.Sequential(nn.Linear(in_dim, hidden), nn.LayerNorm(hidden), nn.SiLU())
        self.block1 = nn.Sequential(
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.SiLU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden),
        )
        self.block2 = nn.Sequential(
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.SiLU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden),
        )
        self.head = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(x)
        h = torch.relu(h + self.block1(h))
        h = torch.relu(h + self.block2(h))
        return self.head(h).squeeze(-1)


def _train_predict_mlp_gpu(
    x_tr: np.ndarray, y_tr: np.ndarray, w_tr: np.ndarray,
    x_va: np.ndarray, y_va_raw: np.ndarray, d_va: np.ndarray,
    x_te: np.ndarray, *, seed: int = 42,
) -> tuple[np.ndarray, float]:
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x_tr_t = torch.from_numpy(np.nan_to_num(x_tr, nan=0.0, posinf=5.0, neginf=-5.0)).to(device)
    y_tr_t = torch.from_numpy(y_tr.astype(np.float32)).to(device)
    w_tr_t = torch.from_numpy(w_tr.astype(np.float32)).to(device)
    x_va_t = torch.from_numpy(np.nan_to_num(x_va, nan=0.0, posinf=5.0, neginf=-5.0)).to(device)
    x_te_c = np.nan_to_num(x_te, nan=0.0, posinf=5.0, neginf=-5.0)

    model = _TabularResMLP(x_tr.shape[1]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)
    best_ic = -1.0
    best_state = None
    n_tr = x_tr_t.shape[0]
    bs = 8192

    for _epoch in range(12):
        model.train()
        perm = torch.randperm(n_tr, device=device)
        for start in range(0, n_tr, bs):
            idx = perm[start:start + bs]
            loss = (w_tr_t[idx] * (model(x_tr_t[idx]) - y_tr_t[idx]) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()

        model.eval()
        with torch.no_grad():
            va_preds = []
            for start in range(0, x_va_t.shape[0], 32768):
                va_preds.append(model(x_va_t[start:start + 32768]).cpu().numpy())
            va_pred = np.concatenate(va_preds)
        ic = _mean_ic(va_pred, y_va_raw, d_va)
        if ic > best_ic:
            best_ic = ic
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(x_te_c), 32768):
            preds.append(model(torch.from_numpy(x_te_c[i:i + 32768]).to(device)).cpu().numpy())
    del x_tr_t, y_tr_t, w_tr_t, x_va_t
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return np.concatenate(preds).astype(np.float64), best_ic


def _backtest_fold_all_arms(fold_name: str, fold: Fold, arms: list[str]) -> tuple[str, dict[str, dict[str, dict]]]:
    bt_cache_file = OUT_ROOT / "fold_bt" / f"{fold_name}.json"
    if bt_cache_file.exists():
        print(f"  [BT] {fold_name} reused cached fold result", flush=True)
        return fold_name, json.loads(bt_cache_file.read_text(encoding="utf-8"))

    ft0 = time.perf_counter()
    # Load first available arm to build FoldExecutionContext ONCE
    first_npz = np.load(OUT_ROOT / arms[0] / fold_name / "preds.npz", allow_pickle=True)
    first_preds = {k: first_npz[k] for k in ("exp_ret", "true_ret", "dates", "codes")}
    base_cache, days = slice_window(first_preds, fold.test_start, fold.test_end)

    index_dir = DEFAULT_INDEX_DIR_WIN if sys.platform == "win32" else DEFAULT_INDEX_DIR_POSIX
    index_dates, index_close = load_index(index_dir, DEFAULT_BENCHMARK)
    actual_lo, actual_hi = str(days[0]), str(days[-1])
    bench_declared = wfe.benchmark_window(index_dates, index_close, fold.test_start, fold.test_end)
    bench_actual = wfe.benchmark_window(index_dates, index_close, actual_lo, actual_hi)
    periods = int(len(days)) - 1

    ctx = wfe.build_fold_execution_context(
        base_cache, fold_name=fold_name, index_dates=index_dates,
        raw_market_dir=wfe.DEFAULT_RAW_MARKET_DIR, status_db=wfe.DEFAULT_STATUS_DB,
        st_policy="roster", corporate_actions=True, dividend_tax_policy=wfe.DEFAULT_DIVIDEND_TAX_POLICY,
    )

    fold_res: dict[str, dict[str, dict]] = {}
    for arm in arms:
        npz_d = np.load(OUT_ROOT / arm / fold_name / "preds.npz", allow_pickle=True)
        preds = {k: npz_d[k] for k in ("exp_ret", "true_ret", "dates", "codes")}
        cache, _ = slice_window(preds, fold.test_start, fold.test_end)
        arm_res: dict[str, dict] = {}
        configs = {
            "thr600": {"target_size": 100, "sell_buffer": 500},
            "thr800": {"target_size": 100, "sell_buffer": 700},
            "thr800_stop08_15": {"target_size": 100, "sell_buffer": 700, "stop_half": 0.08, "stop_full": 0.15},
        }
        for cfg_name, params in configs.items():
            price_basis_used = "raw"
            try:
                outcome = wfe._run_fold_backtest(
                    cache, parquet=wfe.DEFAULT_PARQUET, mode="target", context=ctx,
                    raw_market_dir=wfe.DEFAULT_RAW_MARKET_DIR, fee_mode="historical", **params,
                )
            except ValueError as exc:
                if "valid range" not in str(exc):
                    raise
                price_basis_used = "adjusted_fallback"
                outcome = wfe._run_fold_backtest(
                    cache, parquet=wfe.DEFAULT_PARQUET, mode="target", context=None,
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
                "price_basis": price_basis_used,
                "pass": bool(row["annual"] >= 0 and row["excess"] > 0),
            }
        fold_res[arm] = arm_res

    bt_cache_file.parent.mkdir(parents=True, exist_ok=True)
    bt_cache_file.write_text(json.dumps(fold_res, indent=2), encoding="utf-8")
    print(f"  [BT] {fold_name} ({len(arms)} arms x 3 configs) in {time.perf_counter()-ft0:.1f}s", flush=True)
    return fold_name, fold_res


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--cnn-preds-root", default=str(CNN_PREDS_ROOT),
        help="Old F80 CNN full-calendar preds root (default: %(default)s); "
             "used only by the ens_mlp71_xgb71_cnn 对照 arm, which is NOT look-ahead-free.",
    )
    args = parser.parse_args()

    cnn_preds_root = Path(args.cnn_preds_root)

    t0 = time.perf_counter()
    cache = np.load(CACHE_PATH, allow_pickle=True)
    x_all = cache["x"]
    y_all = cache["y"]
    dates_all = cache["dates"]
    codes_all = cache["codes"]
    print(f"Loaded {len(y_all)} rows x {x_all.shape[1]} cols in {time.perf_counter()-t0:.1f}s", flush=True)

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    all_folds = list(FOLD_NAMES_V2) + ["F11", "F12"]
    ic_map: dict[str, dict[str, float]] = {}

    for fold_name in all_folds:
        fold = POST_V2_FOLDS[fold_name] if fold_name in POST_V2_FOLDS else get_fold_v2_for_protocol(fold_name, "half_year")
        expected_arms = ["xgb_f71_exp", "mlp_f71", "ens_mlp71_xgb71"]
        if fold_name in FOLD_NAMES_V2:
            expected_arms.append("ens_mlp71_xgb71_cnn")

        # Skip training if all preds.npz for this fold are already saved
        if all((OUT_ROOT / a / fold_name / "preds.npz").exists() for a in expected_arms):
            ic_map[fold_name] = {}
            for a in expected_arms:
                d = np.load(OUT_ROOT / a / fold_name / "preds.npz", allow_pickle=True)
                ic_map[fold_name][a] = _mean_ic(d["exp_ret"], d["true_ret"], d["dates"])
            print(f"[{fold_name}] reused existing F71 preds | " + " ".join(f"{k}={v:.4f}" for k, v in ic_map[fold_name].items()), flush=True)
            continue

        ft0 = time.perf_counter()
        m_tr = _safe_label_mask(dates_all, "2019-10-01", fold.train_end) & np.isfinite(y_all)
        m_va = _safe_label_mask(dates_all, fold.val_start, fold.val_end) & np.isfinite(y_all)
        m_te = (dates_all >= np.datetime64(fold.test_start)) & (dates_all <= np.datetime64(fold.test_end))

        x_tr, d_tr, y_tr_raw = x_all[m_tr], dates_all[m_tr], y_all[m_tr]
        x_va, d_va, y_va_raw = x_all[m_va], dates_all[m_va], y_all[m_va]
        x_te, d_te, y_te_raw, c_te = x_all[m_te], dates_all[m_te], y_all[m_te], codes_all[m_te]

        y_tr_r = _daily_centered_rank(y_tr_raw, d_tr)
        y_va_r = _daily_centered_rank(y_va_raw, d_va)

        max_tr_date = d_tr.max()
        age_days = (max_tr_date - d_tr).astype("timedelta64[D]").astype(np.float32)
        w_decay = np.power(0.5, age_days / 547.0).astype(np.float32)

        m_xgb = xgb.XGBRegressor(
            n_estimators=700, learning_rate=0.04, max_depth=6,
            subsample=0.8, colsample_bytree=0.8, reg_lambda=15.0, min_child_weight=50,
            tree_method="hist", device="cuda", early_stopping_rounds=40,
            random_state=args.seed, n_jobs=4,
        )
        m_xgb.fit(x_tr, y_tr_r, eval_set=[(x_va, y_va_r)], verbose=False)
        p_xgb = m_xgb.predict(x_te).astype(np.float64)

        p_mlp, _ = _train_predict_mlp_gpu(x_tr, y_tr_r, w_decay, x_va, y_va_raw, d_va, x_te, seed=args.seed)

        r_xgb = _daily_centered_rank(p_xgb, d_te).astype(np.float64)
        r_mlp = _daily_centered_rank(p_mlp, d_te).astype(np.float64)

        arms_to_save = {
            "xgb_f71_exp": r_xgb * 0.05,
            "mlp_f71": r_mlp * 0.05,
            "ens_mlp71_xgb71": (0.5 * r_mlp + 0.5 * r_xgb) * 0.05,
        }
        ic_map[fold_name] = {}
        for arm_name, scores in arms_to_save.items():
            arm_dir = OUT_ROOT / arm_name / fold_name
            arm_dir.mkdir(parents=True, exist_ok=True)
            np.savez(arm_dir / "preds.npz", exp_ret=scores, true_ret=y_te_raw.astype(np.float64), dates=d_te, codes=c_te)
            ic_map[fold_name][arm_name] = _mean_ic(scores, y_te_raw, d_te)

        if fold_name in FOLD_NAMES_V2:
            cnn_d = np.load(cnn_preds_root / fold_name / "preds.npz", allow_pickle=True)
            df_c = pd.DataFrame({"date": cnn_d["dates"], "code": cnn_d["codes"].astype(str), "cnn": cnn_d["exp_ret"], "y": cnn_d["true_ret"]})
            df_t = pd.DataFrame({"date": d_te, "code": c_te.astype(str), "mlp": p_mlp, "xgb": p_xgb})
            m = df_c.merge(df_t, on=["date", "code"], how="inner")
            md = m["date"].to_numpy()
            mc = m["code"].to_numpy(dtype="<U9")
            my = m["y"].to_numpy(dtype=np.float64)
            rc = _daily_centered_rank(m["cnn"].to_numpy(dtype=np.float64), md).astype(np.float64)
            rm = _daily_centered_rank(m["mlp"].to_numpy(dtype=np.float64), md).astype(np.float64)
            rx = _daily_centered_rank(m["xgb"].to_numpy(dtype=np.float64), md).astype(np.float64)
            s_3 = ((rm + rx + rc) / 3.0) * 0.05
            arm_dir = OUT_ROOT / "ens_mlp71_xgb71_cnn" / fold_name
            arm_dir.mkdir(parents=True, exist_ok=True)
            np.savez(arm_dir / "preds.npz", exp_ret=s_3, true_ret=my, dates=md, codes=mc)
            ic_map[fold_name]["ens_mlp71_xgb71_cnn"] = _mean_ic(s_3, my, md)

        print(f"[{fold_name}] trained F71 models in {time.perf_counter()-ft0:.1f}s | "
              + " ".join(f"{k}={v:.4f}" for k, v in ic_map[fold_name].items()), flush=True)

    print("\nRunning real backtest-core evaluations (reusing FoldExecutionContext per fold)...", flush=True)
    bt_map: dict[str, dict[str, dict[str, dict]]] = {}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = []
        for f in all_folds:
            fold = POST_V2_FOLDS[f] if f in POST_V2_FOLDS else get_fold_v2_for_protocol(f, "half_year")
            arms = ["xgb_f71_exp", "mlp_f71", "ens_mlp71_xgb71"] + (["ens_mlp71_xgb71_cnn"] if f in FOLD_NAMES_V2 else [])
            futs.append(pool.submit(_backtest_fold_all_arms, f, fold, arms))
        for fut in as_completed(futs):
            f, res = fut.result()
            for arm, cfg_map in res.items():
                bt_map.setdefault(arm, {})[f] = cfg_map

    out_json = OUT_ROOT / "summary_f71_pastonly_bt.json"
    out_json.write_text(json.dumps({"ic": ic_map, "bt": bt_map}, indent=2), encoding="utf-8")

    print(f"\n=== F71 + past_only_v1 REAL BACKTEST SUMMARY ({out_json}) ===")
    for arm in ("xgb_f71_exp", "mlp_f71", "ens_mlp71_xgb71", "ens_mlp71_xgb71_cnn"):
        folds_v2 = [f for f in FOLD_NAMES_V2 if f in bt_map[arm]]
        mean_ic = float(np.mean([ic_map[f][arm] for f in folds_v2]))
        print(f"\nArm: {arm} (F1-F10 mean_ic={mean_ic:.4f})")
        for cfg in ("thr600", "thr800", "thr800_stop08_15"):
            rows = [bt_map[arm][f][cfg] for f in folds_v2]
            passes = sum(1 for r in rows if r["pass"])
            pos_exc = sum(1 for r in rows if r["excess"] > 0)
            anns = [r["annual"] for r in rows]
            excs = [r["excess"] for r in rows]
            mdds = [r["mdd"] for r in rows]
            st = sum(r["stale"] for r in rows)
            print(f"  F1-F10 {cfg:16s}: {passes:2d}/10 pass | pos_exc={pos_exc:2d}/10 | "
                  f"med_ann={np.median(anns)*100:+6.2f}% | med_exc={np.median(excs)*100:+6.2f}pp | "
                  f"med_mdd={np.median(mdds)*100:5.2f}% | stale={st}")
        for pf in ("F11", "F12"):
            if pf in bt_map[arm]:
                for cfg in ("thr600", "thr800", "thr800_stop08_15"):
                    r = bt_map[arm][pf][cfg]
                    print(f"  {pf} (2025-10~2026-09 dev) {cfg:16s}: ann={r['annual']*100:+6.2f}% "
                          f"exc={r['excess']*100:+6.2f}pp mdd={r['mdd']*100:5.2f}% sharpe={r['sharpe']:+5.2f}")


if __name__ == "__main__":
    main()
