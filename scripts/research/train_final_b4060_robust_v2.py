"""Build and seal the updated latest baseline model bundle: ``B4060_robust_v2`` (28 models).

Combines the verified 10-seed fixed-tree stock picker from ``B4060_robust`` with the
upgraded dual-radar cautious-min exposure controller validated in
``docs/research/dual_radar_fusion_20261227.md``:
  - ``exp_fix100/`` (10 GPU ``.ubj`` boosters, reused verbatim & SHA-256 verified
    from ``logs/final_model_b4060_robust_20261226/``)
  - ``hy_fix60/``   (10 GPU ``.ubj`` boosters, reused verbatim & SHA-256 verified)
  - ``cash_rank_r1_def_es/`` (5 ``xgb_d2_def_es`` ``.ubj`` boosters + per-block
    medians, 5-block purged CV with early stopping & purged OOF quantiles)
  - ``cash_radar_c_attn/`` (3 ``C_attn_lam050`` ``.pt`` checkpoints + training
    normalization ``norm_stats.npz``, exact architecture & symmetric+BCE loss
    from ``eval_cash_joint_rank.py``)
  - ``manifest.json`` (SHA-256 digests, causal quantiles for both radars, default
    ``cautious_min`` policy ``q20_q90_f00`` + balanced ``q60_q90_f00`` preset for
    zero-retrain switching, and honest open-gate disclosures)

Immediately reloads all 28 artifacts from disk, verifies SHA-256 digests, and
runs a diagnostic inference smoke check on ``2026-12-18``.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import xgboost as xgb

from scripts.research.eval_cash_deep_gpu import _fit_transform_stats, _make_purged_blocks
from scripts.research.eval_cash_joint_rank import (
    P_STYLE_COLS,
    R_CASH_10D,
    CrossSectionalCashTransformer,
    PanelContext,
    _apply_norm,
    _fit_norm_stats,
    _sym_rank_loss,
    rank_ic,
)
from scripts.research.eval_cash_policy_tier2e import FEATURE_SETS
from scripts.research.eval_dual_radar_fusion import (
    DEFAULT_C_ATTN_DIR,
    NON_OVERLAP_FOLDS,
    _extract_c_attn_margin,
)
from scripts.research.walkforward_b4060_robust import (
    DEFAULT_PANEL_DIR,
    GUARD_DAYS,
    SEEDS_10,
    _daily_centered_rank,
    _load_170_contiguous,
)

DEFAULT_V1_BUNDLE = "logs/final_model_b4060_robust_20261226"
DEFAULT_TIER2E_PANEL = "logs/research_cache_20261226/tier2e_panel.parquet"
DEFAULT_OUT_DIR = "logs/final_model_b4060_robust_v2_20261227"
R1_SEEDS_5: tuple[int, ...] = (42, 123, 2024, 7, 99)
R2_SEEDS_3: tuple[int, ...] = (42, 123, 2024)
QUANTILES: tuple[int, ...] = (20, 40, 60, 80, 90)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _copy_verified_stock_pickers(v1_dir: Path, out_dir: Path) -> dict[str, Any]:
    v1_manifest = json.loads((v1_dir / "manifest.json").read_text(encoding="utf-8"))
    out_meta: dict[str, Any] = {}
    for grp in ("exp_fix100", "hy_fix60"):
        dst_grp = out_dir / grp
        dst_grp.mkdir(parents=True, exist_ok=True)
        expected = v1_manifest[grp]["files_sha256"]
        copied_sha: dict[str, str] = {}
        for rel, sha_exp in expected.items():
            src = v1_dir / rel
            dst = out_dir / rel
            shutil.copy2(src, dst)
            sha_got = _sha256(dst)
            if sha_got != sha_exp:
                raise ValueError(f"SHA-256 mismatch copying {rel}: got {sha_got} != {sha_exp}")
            copied_sha[rel] = sha_got
        grp_info = dict(v1_manifest[grp])
        grp_info["files_sha256"] = copied_sha
        grp_info["reused_from"] = v1_dir.as_posix()
        out_meta[grp] = grp_info
        print(f"[v2] {grp}: copied & SHA-256 verified {len(copied_sha)} boosters from {v1_dir.name}", flush=True)
    return out_meta


def _train_r1_def_es(t2e_panel_path: Path, cutoff: str, out_dir: Path) -> dict[str, Any]:
    t0 = time.perf_counter()
    df = pd.read_parquet(t2e_panel_path).sort_values("date").reset_index(drop=True)
    feat_cols = list(FEATURE_SETS["P_style_idx"])
    dates_s = df["date"].astype(str).to_numpy()
    tr_pool = np.flatnonzero(dates_s <= cutoff)
    if len(tr_pool) <= GUARD_DAYS:
        raise ValueError("Not enough rows in tier2e_panel for guard purge")
    tr_pool = tr_pool[:-GUARD_DAYS]
    y_all = df["cash_rank_t"].to_numpy(dtype=np.float64)
    y_ok = np.isfinite(y_all)
    tr_ok = tr_pool[y_ok[tr_pool]]
    X_raw = df[feat_cols].to_numpy(dtype=np.float64)

    blocks = _make_purged_blocks(tr_pool, y_ok, k=len(R1_SEEDS_5), guard=GUARD_DAYS)
    grp_dir = out_dir / "cash_rank_r1_def_es"
    grp_dir.mkdir(parents=True, exist_ok=True)
    oof = np.full(len(y_all), np.nan, dtype=np.float64)
    files: dict[str, str] = {}
    medians_per_block: list[list[float]] = []
    iters: list[int] = []

    for b_idx, (sd, (b_tr, b_va)) in enumerate(zip(R1_SEEDS_5, blocks, strict=True)):
        med = np.nanmedian(X_raw[b_tr], axis=0)
        med = np.where(np.isfinite(med), med, 0.0)
        medians_per_block.append([float(v) for v in med])
        X_imp = _fit_transform_stats(X_raw, b_tr, standardize=False)
        dtr = xgb.DMatrix(X_imp[b_tr], label=y_all[b_tr].astype(np.float32))
        dva = xgb.DMatrix(X_imp[b_va], label=y_all[b_va].astype(np.float32))
        params: dict[str, Any] = {
            "objective": "reg:squarederror",
            "eval_metric": "rmse",
            "tree_method": "hist",
            "device": "cuda" if torch.cuda.is_available() else "cpu",
            "max_depth": 2,
            "learning_rate": 0.05,
            "subsample": 1.0,
            "colsample_bytree": 1.0,
            "reg_lambda": 1.0,
            "min_child_weight": 1.0,
            "seed": sd,
        }
        bst = xgb.train(
            params,
            dtr,
            num_boost_round=250,
            evals=[(dva, "val")],
            early_stopping_rounds=25,
            verbose_eval=False,
        )
        best_it = int(bst.best_iteration + 1)
        iters.append(best_it)
        oof[b_va] = np.clip(bst.predict(dva, iteration_range=(0, best_it)), 0.0, 1.0)
        mp = grp_dir / f"s{sd}.ubj"
        bst.save_model(str(mp))
        files[mp.relative_to(out_dir).as_posix()] = _sha256(mp)
        del bst, dtr, dva
        print(f"[v2] r1_def_es block {b_idx+1}/5 seed={sd} best_it={best_it}", flush=True)

    oof_vals = oof[tr_ok]
    oof_ok = oof_vals[np.isfinite(oof_vals)]
    oof_q = {str(q): float(np.percentile(oof_ok, q)) for q in QUANTILES}
    oof_rmse = float(np.sqrt(np.mean((y_all[tr_ok][np.isfinite(oof_vals)] - oof_ok) ** 2)))
    elapsed = time.perf_counter() - t0
    print(
        f"[v2] cash_rank_r1_def_es: rows={len(tr_ok):,} ({dates_s[tr_ok[0]]}..{dates_s[tr_ok[-1]]}), "
        f"iters={iters}, oof_rmse={oof_rmse:.4f}, q20={oof_q['20']:.4f} q60={oof_q['60']:.4f} q90={oof_q['90']:.4f} ({elapsed:.1f}s)",
        flush=True,
    )
    return {
        "recipe": "xgb_d2_def_es (max_depth=2, default reg, lr=0.05, n_est<=250, es=25, 5-block purged CV)",
        "feature_cols": feat_cols,
        "medians_per_block": medians_per_block,
        "best_iterations": iters,
        "effective_label_start": str(dates_s[tr_ok[0]]),
        "effective_label_end": str(dates_s[tr_ok[-1]]),
        "n_rows": int(len(tr_ok)),
        "oof_count": int(len(oof_ok)),
        "oof_rmse": round(oof_rmse, 5),
        "seeds": list(R1_SEEDS_5),
        "purged_oof_quantiles": oof_q,
        "elapsed_sec": round(elapsed, 2),
        "files_sha256": files,
    }


def _train_r2_c_attn(
    panel_dir: Path,
    t2e_panel_path: Path,
    c_attn_cache_dir: Path,
    robust_root: Path,
    cutoff: str,
    out_dir: Path,
    *,
    d_model: int = 64,
    n_layers: int = 1,
    epochs: int = 12,
    n_sample: int = 512,
    batch_days: int = 16,
    lr: float = 1e-3,
    lam: float = 0.5,
) -> dict[str, Any]:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required to train final C_attn_lam050 radar checkpoints")
    device = torch.device("cuda")
    t0 = time.perf_counter()

    pc = PanelContext(panel_dir, t2e_panel_path)
    cut_dt = pd.Timestamp(cutoff)
    val_start_dt = (cut_dt - pd.DateOffset(months=6)).strftime("%Y-%m-%d")
    tr_end_dt = (cut_dt - pd.DateOffset(months=6) - pd.Timedelta(days=1)).strftime("%Y-%m-%d")

    tr_a = int(np.searchsorted(pc.dates, np.datetime64("2015-07-01", "D"), side="left"))
    tr_b_raw = int(np.searchsorted(pc.dates, np.datetime64(tr_end_dt, "D"), side="right"))
    tr_b = max(tr_a, tr_b_raw - GUARD_DAYS)
    va_a = int(np.searchsorted(pc.dates, np.datetime64(val_start_dt, "D"), side="left"))
    va_b_raw = int(np.searchsorted(pc.dates, np.datetime64(cutoff, "D"), side="right"))
    va_b = max(va_a, va_b_raw - GUARD_DAYS)

    tr_days = pc.range_day_indices(tr_a, tr_b, require_cash_label=True)
    va_days = pc.range_day_indices(va_a, va_b, require_cash_label=True)

    # Fit normalization strictly on training segment (before purged val).
    rng_np = np.random.default_rng(42)
    samp_idx = np.sort(rng_np.choice(np.arange(tr_a, tr_b), size=min(300_000, tr_b - tr_a), replace=False))
    xs_samp = np.empty((len(samp_idx), pc.n_stock_cols), dtype=np.float32)
    xs_samp[:, : pc.c1] = pc.x_f71[samp_idx]
    xs_samp[:, pc.c1 : pc.c2] = pc.x_extra[samp_idx]
    xs_samp[:, pc.c2 :] = pc.x_pitfin[samp_idx]
    q01_s, q99_s, mu_s, sd_s = _fit_norm_stats(xs_samp)
    del xs_samp
    q01_c, q99_c, mu_c, sd_c = _fit_norm_stats(pc.pstyle_by_day[tr_days])

    tr_buf_cap = 1024
    tr_xs: list[np.ndarray] = []
    tr_yr: list[np.ndarray] = []
    tr_y10: list[np.ndarray] = []
    tr_xc: list[np.ndarray] = []
    for d_i in tr_days:
        da, db = int(max(tr_a, pc.day_start[d_i])), int(min(tr_b, pc.day_end[d_i]))
        ok = np.flatnonzero(pc.ok_y[da:db])
        if len(ok) < 64:
            continue
        if len(ok) > tr_buf_cap:
            ok = np.sort(rng_np.choice(ok, size=tr_buf_cap, replace=False))
        x_d = np.empty((len(ok), pc.n_stock_cols), dtype=np.float32)
        x_d[:, : pc.c1] = pc.x_f71[da:db][ok]
        x_d[:, pc.c1 : pc.c2] = pc.x_extra[da:db][ok]
        x_d[:, pc.c2 :] = pc.x_pitfin[da:db][ok]
        tr_xs.append(_apply_norm(x_d, q01_s, q99_s, mu_s, sd_s).astype(np.float16))
        tr_yr.append(pc.y_rank[da:db][ok].astype(np.float16))
        tr_y10.append(pc.y10[da:db][ok].astype(np.float16))
        tr_xc.append(_apply_norm(pc.pstyle_by_day[d_i], q01_c, q99_c, mu_c, sd_c))

    va_xs: list[np.ndarray] = []
    va_yr: list[np.ndarray] = []
    va_y10: list[np.ndarray] = []
    va_xc: list[np.ndarray] = []
    for d_i in va_days:
        da, db = int(max(va_a, pc.day_start[d_i])), int(min(va_b, pc.day_end[d_i]))
        ok = np.flatnonzero(pc.ok_y[da:db])
        if len(ok) < 64:
            continue
        x_d = np.empty((len(ok), pc.n_stock_cols), dtype=np.float32)
        x_d[:, : pc.c1] = pc.x_f71[da:db][ok]
        x_d[:, pc.c1 : pc.c2] = pc.x_extra[da:db][ok]
        x_d[:, pc.c2 :] = pc.x_pitfin[da:db][ok]
        va_xs.append(_apply_norm(x_d, q01_s, q99_s, mu_s, sd_s).astype(np.float16))
        va_yr.append(pc.y_rank[da:db][ok])
        va_y10.append(pc.y10[da:db][ok])
        va_xc.append(_apply_norm(pc.pstyle_by_day[d_i], q01_c, q99_c, mu_c, sd_c))

    grp_dir = out_dir / "cash_radar_c_attn"
    grp_dir.mkdir(parents=True, exist_ok=True)
    norm_path = grp_dir / "norm_stats.npz"
    np.savez(
        norm_path,
        q01_s=q01_s,
        q99_s=q99_s,
        mu_s=mu_s,
        sd_s=sd_s,
        q01_c=q01_c,
        q99_c=q99_c,
        mu_c=mu_c,
        sd_c=sd_c,
    )
    files: dict[str, str] = {norm_path.relative_to(out_dir).as_posix(): _sha256(norm_path)}

    best_eps: list[int] = []
    val_metrics: list[dict[str, float]] = []
    n_tr_days = len(tr_xs)
    print(f"[v2] c_attn data ready: tr={n_tr_days}d va={len(va_xs)}d ({time.perf_counter()-t0:.1f}s)", flush=True)

    for seed in R2_SEEDS_3:
        torch.manual_seed(seed)
        np.random.seed(seed)
        rng = np.random.default_rng(seed)
        model = CrossSectionalCashTransformer(
            n_stock=pc.n_stock_cols,
            n_cash=len(P_STYLE_COLS),
            d_model=d_model,
            nhead=4,
            n_layers=n_layers,
            dropout=0.2,
        ).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.05)

        best_score = -1e9
        best_state: dict[str, torch.Tensor] | None = None
        best_ep = 0
        best_vm: dict[str, float] = {}

        for ep in range(1, epochs + 1):
            model.train()
            perm = rng.permutation(n_tr_days)
            for st in range(0, n_tr_days, batch_days):
                b_idx = perm[st : st + batch_days]
                bs = len(b_idx)
                xb = np.zeros((bs, n_sample, pc.n_stock_cols), dtype=np.float32)
                yrb = np.zeros((bs, n_sample), dtype=np.float32)
                zb = np.zeros((bs, n_sample), dtype=np.float32)
                mb = np.zeros((bs, n_sample), dtype=bool)
                cb = np.empty((bs, len(P_STYLE_COLS)), dtype=np.float32)
                for j, di in enumerate(b_idx):
                    xd = tr_xs[di]
                    nd = len(xd)
                    if nd >= n_sample:
                        pick = rng.choice(nd, size=n_sample, replace=False)
                        xb[j] = xd[pick]
                        yrb[j] = tr_yr[di][pick]
                        zb[j] = (tr_y10[di][pick] > R_CASH_10D).astype(np.float32)
                        mb[j] = True
                    else:
                        xb[j, :nd] = xd
                        yrb[j, :nd] = tr_yr[di]
                        zb[j, :nd] = (tr_y10[di] > R_CASH_10D).astype(np.float32)
                        mb[j, :nd] = True
                    cb[j] = tr_xc[di]

                tx = torch.from_numpy(xb).to(device, non_blocking=True)
                tc = torch.from_numpy(cb).to(device, non_blocking=True)
                tyr = torch.from_numpy(yrb).to(device, non_blocking=True)
                tz = torch.from_numpy(zb).to(device, non_blocking=True)
                tm = torch.from_numpy(mb).to(device, non_blocking=True)
                pad_mask = torch.cat([torch.zeros((bs, 1), dtype=torch.bool, device=device), ~tm], dim=1)

                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    s_sc, c_sc = model(tx, tc, key_padding_mask=pad_mask)
                    loss_rank = _sym_rank_loss(s_sc.float(), tyr, tm)
                    diff = 4.0 * (s_sc.float() - c_sc.float().unsqueeze(1))
                    bce = F.binary_cross_entropy_with_logits(diff[tm], tz[tm])
                    loss = loss_rank + lam * 0.25 * bce
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
            sched.step()

            if ep == 1 or ep % 2 == 0 or ep == epochs:
                model.eval()
                v_ics: list[float] = []
                v_bces: list[float] = []
                with torch.no_grad():
                    for xd, _, y10_d, xc_d in zip(va_xs, va_yr, va_y10, va_xc, strict=True):
                        tx = torch.from_numpy(xd.astype(np.float32)).unsqueeze(0).to(device)
                        tc = torch.from_numpy(xc_d).unsqueeze(0).to(device)
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                            s_sc, c_sc = model(tx, tc)
                        sn = s_sc.float().squeeze(0).cpu().numpy()
                        cn = float(c_sc.float().item())
                        v_ics.append(rank_ic(sn, y10_d))
                        z_d = (y10_d > R_CASH_10D).astype(np.float32)
                        df_t = torch.from_numpy(4.0 * (sn - cn))
                        v_bces.append(float(F.binary_cross_entropy_with_logits(df_t, torch.from_numpy(z_d)).item()))
                v_ic = float(np.nanmean(v_ics))
                v_bce = float(np.mean(v_bces))
                sel = v_ic - 0.05 * v_bce
                if sel > best_score:
                    best_score = sel
                    best_ep = ep
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                    best_vm = {"val_ic": round(v_ic, 5), "val_bce": round(v_bce, 5)}

        assert best_state is not None
        mp = grp_dir / f"s{seed}.pt"
        torch.save(best_state, mp)
        files[mp.relative_to(out_dir).as_posix()] = _sha256(mp)
        best_eps.append(best_ep)
        val_metrics.append(best_vm)
        print(f"[v2] c_attn seed={seed} best_ep={best_ep} val={best_vm}", flush=True)
        del model, opt, sched, best_state
        torch.cuda.empty_cache()

    del tr_xs, tr_yr, tr_y10, tr_xc, va_xs, va_yr, va_y10, va_xc, pc
    gc.collect()

    # Compute causal historical c_z_top100 quantiles from saved non-overlapping OOS test folds.
    c_raw = _extract_c_attn_margin(c_attn_cache_dir, robust_root, NON_OVERLAP_FOLDS)
    seen: dict[str, float] = {}
    for fn in NON_OVERLAP_FOLDS:
        for dt, v in zip(c_raw[fn]["dates"], c_raw[fn]["c_z_top100"], strict=True):
            if dt <= cutoff and dt not in seen:
                seen[dt] = float(v)
    hist_arr = np.array([seen[k] for k in sorted(seen.keys())], dtype=np.float64)
    c_quantiles = {str(q): float(np.quantile(hist_arr, q / 100.0)) for q in QUANTILES}
    elapsed = time.perf_counter() - t0
    print(
        f"[v2] cash_radar_c_attn: 3 checkpoints saved, causal_hist={len(hist_arr)}d, "
        f"q20={c_quantiles['20']:.3f} q60={c_quantiles['60']:.3f} q90={c_quantiles['90']:.3f} ({elapsed:.1f}s)",
        flush=True,
    )
    return {
        "recipe": "CrossSectionalCashTransformer (C_attn_lam050: d=64, nhead=4, L=1, sym_rank + 0.5*0.25*BCE)",
        "n_stock_cols": 170,
        "cash_feature_cols": list(P_STYLE_COLS),
        "d_model": d_model,
        "nhead": 4,
        "n_layers": n_layers,
        "lambda_cash": lam,
        "tau_cash_10d": R_CASH_10D,
        "seeds": list(R2_SEEDS_3),
        "epochs": epochs,
        "best_epochs": best_eps,
        "val_metrics": val_metrics,
        "train_end_req": tr_end_dt,
        "val_window_req": [val_start_dt, cutoff],
        "n_train_days": n_tr_days,
        "quantile_source": "deduplicated non-overlapping OOS test folds F1..F13_POST (<= cutoff); expand with train-OOF before live scaling",
        "quantile_history_days": int(len(hist_arr)),
        "causal_c_z_top100_quantiles": c_quantiles,
        "elapsed_sec": round(elapsed, 2),
        "files_sha256": files,
    }


def _ramp(val: float, lo: float, hi: float, fl: float) -> float:
    if hi <= lo:
        return fl if val >= hi else 1.0
    if val <= lo:
        return 1.0
    if val >= hi:
        return fl
    return float(1.0 - (1.0 - fl) * ((val - lo) / (hi - lo)))


def _reload_and_smoke(
    out_dir: Path,
    manifest: dict[str, Any],
    panel_dir: Path,
    t2e_panel_path: Path,
    smoke_date: str,
) -> dict[str, Any]:
    # 1. Verify SHA-256 of every tracked file in manifest
    checked = 0
    for sec in ("exp_fix100", "hy_fix60", "cash_rank_r1_def_es", "cash_radar_c_attn"):
        for rel, sha_exp in manifest[sec]["files_sha256"].items():
            got = _sha256(out_dir / rel)
            if got != sha_exp:
                raise ValueError(f"SHA-256 check failed for {rel}: {got} != {sha_exp}")
            checked += 1

    # 2. Reload all 20 stock boosters and predict smoke_date
    meta = json.loads((panel_dir / "meta.json").read_text(encoding="utf-8"))
    dates = np.load(panel_dir / "dates.npy", mmap_mode="r")
    codes = np.load(panel_dir / "codes.npy", mmap_mode="r")
    x_ext_m = np.load(panel_dir / "X_extra.npy", mmap_mode="r")
    target_d = np.datetime64(smoke_date, "D")
    a = int(np.searchsorted(dates, target_d, side="left"))
    b = int(np.searchsorted(dates, target_d, side="right"))
    if b <= a:
        raise ValueError(f"smoke_date {smoke_date} not found in panel_dir")
    x_day = _load_170_contiguous(panel_dir, a, b)
    dmat = xgb.DMatrix(x_day)
    c_day = np.asarray(codes[a:b]).astype(str)

    def _pred_stock_grp(grp: str) -> np.ndarray:
        acc = np.zeros(len(c_day), dtype=np.float64)
        for s in SEEDS_10:
            bst = xgb.Booster()
            bst.load_model(str(out_dir / grp / f"s{s}.ubj"))
            acc += bst.predict(dmat).astype(np.float64)
        return acc / len(SEEDS_10)

    pe = _pred_stock_grp("exp_fix100")
    ph = _pred_stock_grp("hy_fix60")
    d_arr = np.full(len(c_day), target_d)
    w_exp = float(manifest["strategy"]["w_exp"])
    blend = w_exp * _daily_centered_rank(pe, d_arr) + (1.0 - w_exp) * _daily_centered_rank(ph, d_arr)
    score = _daily_centered_rank(blend, d_arr).astype(np.float64) * 0.05

    i_amt = meta["extra_cols"].index("cs_log_amt_20d")
    i_pr = meta["extra_cols"].index("log_raw_price")
    amt_pct = np.asarray(x_ext_m[a:b, i_amt], dtype=np.float64)
    pr_val = np.exp(np.asarray(x_ext_m[a:b, i_pr], dtype=np.float64))
    elig = (amt_pct >= float(manifest["strategy"]["min_amt_pct"])) & (pr_val >= float(manifest["strategy"]["min_price"]))

    # 3. Reload all 5 r1_def_es boosters
    df_t2e = pd.read_parquet(t2e_panel_path)
    row = df_t2e[df_t2e["date"].astype(str) == smoke_date]
    if len(row) != 1:
        raise ValueError(f"Expected 1 row for {smoke_date} in tier2e_panel, got {len(row)}")
    r1_cols = manifest["cash_rank_r1_def_es"]["feature_cols"]
    xv_raw = row[r1_cols].to_numpy(dtype=np.float64)
    r1_preds: list[float] = []
    for sd, med in zip(R1_SEEDS_5, manifest["cash_rank_r1_def_es"]["medians_per_block"], strict=True):
        m_arr = np.asarray(med, dtype=np.float64)
        xv = np.where(np.isfinite(xv_raw), xv_raw, m_arr).astype(np.float32)
        bst = xgb.Booster()
        bst.load_model(str(out_dir / "cash_rank_r1_def_es" / f"s{sd}.ubj"))
        r1_preds.append(float(np.clip(bst.predict(xgb.DMatrix(xv))[0], 0.0, 1.0)))
    r1_pred = float(np.mean(r1_preds))

    # 4. Reload all 3 C_attn_lam050 PyTorch checkpoints
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ns = np.load(out_dir / "cash_radar_c_attn" / "norm_stats.npz")
    xs_n = _apply_norm(x_day, ns["q01_s"], ns["q99_s"], ns["mu_s"], ns["sd_s"])
    xc_raw = row[list(P_STYLE_COLS)].to_numpy(dtype=np.float32)
    xc_n = _apply_norm(xc_raw, ns["q01_c"], ns["q99_c"], ns["mu_c"], ns["sd_c"])
    tx = torch.from_numpy(xs_n).unsqueeze(0).to(device)
    tc = torch.from_numpy(xc_n).to(device)
    acc_s = np.zeros(len(c_day), dtype=np.float64)
    acc_c = 0.0
    for sd in R2_SEEDS_3:
        model = CrossSectionalCashTransformer(
            n_stock=170,
            n_cash=len(P_STYLE_COLS),
            d_model=int(manifest["cash_radar_c_attn"]["d_model"]),
            nhead=int(manifest["cash_radar_c_attn"]["nhead"]),
            n_layers=int(manifest["cash_radar_c_attn"]["n_layers"]),
            dropout=0.2,
        ).to(device)
        model.load_state_dict(torch.load(out_dir / "cash_radar_c_attn" / f"s{sd}.pt", map_location=device, weights_only=True))
        model.eval()
        with torch.no_grad():
            s_sc, c_sc = model(tx, tc)
        acc_s += s_sc.float().squeeze(0).cpu().numpy() / len(R2_SEEDS_3)
        acc_c += float(c_sc.float().item()) / len(R2_SEEDS_3)
    top_med = float(np.median(np.partition(acc_s, -min(100, len(acc_s)))[-min(100, len(acc_s)) :]))
    r2_c_z = float((acc_c - top_med) / (float(np.std(acc_s)) + 1e-12))

    # 5. Compute recommended exposures under both default (q20->0%) and balanced (q60->0%) presets
    q1 = manifest["cash_rank_r1_def_es"]["purged_oof_quantiles"]
    q2 = manifest["cash_radar_c_attn"]["causal_c_z_top100_quantiles"]
    presets: dict[str, Any] = {}
    for pname, lo_k, hi_k, fl in (("q20_q90_f00", "20", "90", 0.0), ("q60_q90_f00", "60", "90", 0.0), ("q20_q90_f50", "20", "90", 0.5)):
        e1 = _ramp(r1_pred, float(q1[lo_k]), float(q1[hi_k]), fl)
        e2 = _ramp(r2_c_z, float(q2[lo_k]), float(q2[hi_k]), fl)
        presets[pname] = {
            "r1_exp": round(e1, 4),
            "r2_exp": round(e2, 4),
            "cautious_min_exp": round(min(e1, e2), 4),
        }

    order = np.argsort(-score, kind="mergesort")
    top10_elig = [str(c_day[i]) for i in order if elig[i]][:10]
    smoke = {
        "smoke_date": smoke_date,
        "sha256_files_verified": checked,
        "model_files_loaded": 28,
        "n_stocks": int(len(c_day)),
        "n_eligible": int(elig.sum()),
        "top10_eligible_codes": top10_elig,
        "r1_pred_cash_rank": round(r1_pred, 5),
        "r2_c_z_top100": round(r2_c_z, 5),
        "presets": presets,
        "default_preset": manifest["strategy"]["exposure_policy"]["preset"],
        "recommended_exposure": presets[manifest["strategy"]["exposure_policy"]["preset"]]["cautious_min_exp"],
    }
    print(f"[v2] SMOKE OK: {json.dumps(smoke, ensure_ascii=False)}", flush=True)
    return smoke


def main() -> int:
    p = argparse.ArgumentParser(description="Seal updated latest baseline model bundle B4060_robust_v2 (28 models)")
    p.add_argument("--v1-bundle", default=DEFAULT_V1_BUNDLE)
    p.add_argument("--panel-dir", default=DEFAULT_PANEL_DIR)
    p.add_argument("--tier2e-panel", default=DEFAULT_TIER2E_PANEL)
    p.add_argument("--c-attn-cache-dir", default=DEFAULT_C_ATTN_DIR)
    p.add_argument("--robust-root", default="logs/b4060_robust_20261226")
    p.add_argument("--cutoff", default="2026-12-18")
    p.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    stock_meta = _copy_verified_stock_pickers(Path(args.v1_bundle), out_dir)
    r1_meta = _train_r1_def_es(Path(args.tier2e_panel), args.cutoff, out_dir)
    r2_meta = _train_r2_c_attn(
        Path(args.panel_dir),
        Path(args.tier2e_panel),
        Path(args.c_attn_cache_dir),
        Path(args.robust_root),
        args.cutoff,
        out_dir,
    )

    manifest: dict[str, Any] = {
        "bundle_name": "B4060_robust_v2",
        "created_date": "2026-12-27",
        "cutoff_date": args.cutoff,
        "guard_days": GUARD_DAYS,
        "total_model_files": 28,
        "strategy": {
            "stock_picker": "40% exp_fix100 (10 GPU trees) + 60% hy_fix60 (10 GPU trees)",
            "w_exp": 0.40,
            "target_size": 100,
            "sell_buffer": 900,
            "max_holdings": 10,
            "min_amt_pct": 0.10,
            "min_price": 2.0,
            "exposure_policy": {
                "mode": "cautious_min",
                "formula": "min(exp_r1_def_es, exp_r2_c_attn)",
                "preset": "q20_q90_f00",
                "lo_q": "20",
                "hi_q": "90",
                "floor": 0.0,
                "alternate_presets": {
                    "balanced": {"lo_q": "60", "hi_q": "90", "floor": 0.0},
                    "soft_floor_50": {"lo_q": "20", "hi_q": "90", "floor": 0.5},
                },
            },
        },
        "open_gates": [
            "st_verification=unverifiable",
            "holding_period_dividend_tax_ledger_pending (static 20% stress only)",
            "criterion_8_spearman_below_0.50",
            "F12_adjusted_fallback",
            "no_post_2026-12-18_forward_data",
            "c_attn_quantiles_from_oos_test_folds_not_train_oof",
        ],
        **stock_meta,
        "cash_rank_r1_def_es": r1_meta,
        "cash_radar_c_attn": r2_meta,
    }
    smoke = _reload_and_smoke(out_dir, manifest, Path(args.panel_dir), Path(args.tier2e_panel), args.cutoff)
    manifest["smoke_check"] = smoke
    manifest["total_elapsed_sec"] = round(time.perf_counter() - t0, 2)
    mp = out_dir / "manifest.json"
    mp.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[v2] SEALED {out_dir} in {manifest['total_elapsed_sec']:.1f}s -> {mp}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
