"""Heterogeneous stock-selection fusion research: clean-panel PyTorch ResMLP x XGBoost.

All training is strictly causal per fold:
  - training rows and labels only use ``<= fold.train_end`` with the last ``Guard=11``
    trading days purged (``_safe_bounds`` equivalent on unique trading dates);
  - normalization statistics, epoch selection, and validation IC come from an internal
    time split carved out of the end of the training window (last ``VAL_DAYS`` days,
    with another ``Guard=11`` days purged between train and internal validation);
  - the test fold is only used for offline diagnostic IC/correlation screening and for
    final inference, never for model/epoch/weight selection;
  - fusion weights are pre-registered (``0.10 / 0.20 / 0.30``) before any test result.

Stages:
  ``cache``    : build a deterministic per-day 512-stock raw sample cache of the 170-col
                 PIT panel (``logs/selection_hetero_20261227/day_cache_*.npy``);
  ``screen``   : train representative folds (``F1/F3/F7/F10/F13_POST``), evaluate
                 daily cross-sectional Rank correlation vs existing XGBoost blend and
                 offline RankIC of rank-space fusion; hard pre-gate with early stop;
  ``expand``   : (only after screen pass) train all 14 folds and save predictions;
  ``backtest`` : (only after screen pass) real ``backtest-core`` end-to-end evaluation
                 on ``B4060_robust_v2`` dual-radar ``cautious_min`` (``exp_min``) grids
                 (4 grids x 3 ramps x 14 folds) for pre-registered fusion weights.
"""
from __future__ import annotations

import argparse
import gc
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import date as _date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.stats import rankdata

from scripts.research.eval_cash_joint_rank import _apply_norm, _fit_norm_stats, _sym_rank_loss
from scripts.research.eval_cash_policy_b4060 import _run_arm_on_fold
from scripts.research.neighborhood_validation import DEFAULT_BENCHMARK, load_index, slice_window
from scripts.research.walkforward_b4060_pit import (
    ALL_FOLDS,
    DEFAULT_INDEX_DIR,
    DEFAULT_NEW_PARQUET,
    DEFAULT_RAW_MARKET_DIR,
    DEFAULT_STATUS_DB,
    _get_fold,
)
from scripts.research.walkforward_b4060_robust import (
    DEFAULT_PANEL_DIR,
    GUARD_DAYS,
    SEEDS_10,
    TAX_POLICY,
    _blend_rank_score,
    _build_liq_map,
    _daily_centered_rank,
    _load_seed_preds,
    _mean_ic,
)
from scripts.research.walkforward_folds_v2 import FOLD_NAMES_V2

DEFAULT_ROBUST_ROOT = "logs/b4060_robust_20261226"
DEFAULT_DUAL_DIR = "logs/dual_radar_fusion_20261227"
DEFAULT_OUT_DIR = "logs/selection_hetero_20261227"

N_FEATURES = 170
DAY_SAMPLE_K = 512
MAX_TRAIN_DAYS = 1200
VAL_DAYS = 110
NORM_FIT_DAYS = 200
EPOCHS = 12
BATCH_DAYS = 16
LR = 1e-3
WEIGHT_DECAY = 1e-2
SEEDS: tuple[int, ...] = (42, 123)
SCREEN_FOLDS: tuple[str, ...] = ("F1", "F3", "F7", "F10", "F13_POST")
FUSION_WEIGHTS: tuple[float, ...] = (0.10, 0.20, 0.30)
PRIMARY_WEIGHT = 0.20

ALL_GRIDS: tuple[tuple[str, float, int], ...] = (
    ("w40_t1000", 0.40, 1000),
    ("w40_t1200", 0.40, 1200),
    ("w50_t1000", 0.50, 1000),
    ("w50_t1200", 0.50, 1200),
)
RAMPS: tuple[str, ...] = ("q20_q90_f50", "q20_q90_f00", "q60_q90_f00")

CACHE_X = "day_cache_x.npy"
CACHE_Y10 = "day_cache_y10.npy"
CACHE_YR = "day_cache_yrank.npy"
CACHE_DATES = "day_cache_uniq_dates.npy"
CACHE_STARTS = "day_cache_starts.npy"
CACHE_COUNTS = "day_cache_counts.npy"
CACHE_META = "day_cache_meta.json"


class PanelResMLP(nn.Module):
    """Clean-panel residual MLP over the 170-column T+1 PIT feature panel."""

    def __init__(self, n_in: int = N_FEATURES, hidden: int = 256, n_blocks: int = 2, dropout: float = 0.15) -> None:
        super().__init__()
        self.inp = nn.Sequential(
            nn.Linear(n_in, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(dropout)
        )
        self.blocks = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(hidden, hidden),
                    nn.LayerNorm(hidden),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(hidden, hidden),
                    nn.LayerNorm(hidden),
                    nn.GELU(),
                    nn.Dropout(dropout),
                )
                for _ in range(n_blocks)
            ]
        )
        self.head = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.inp(x)
        for blk in self.blocks:
            h = h + blk(h)
        return self.head(h).squeeze(-1)


def _build_day_cache(panel_dir: Path, cache_dir: Path, k: int = DAY_SAMPLE_K, seed: int = 42) -> None:
    """Sample ``k`` finite-label stocks per trading day once (deterministic, sequential I/O)."""
    t0 = time.perf_counter()
    cache_dir.mkdir(parents=True, exist_ok=True)
    dates = np.load(panel_dir / "dates.npy")
    y10 = np.load(panel_dir / "y10.npy")
    uniq, starts, counts = np.unique(dates, return_index=True, return_counts=True)
    n_days = len(uniq)
    x_mm1 = np.load(panel_dir / "X_f71.npy", mmap_mode="r")
    x_mm2 = np.load(panel_dir / "X_extra.npy", mmap_mode="r")
    x_mm3 = np.load(panel_dir / "X_pitfin.npy", mmap_mode="r")
    c1, c2 = x_mm1.shape[1], x_mm1.shape[1] + x_mm2.shape[1]
    if c2 + x_mm3.shape[1] != N_FEATURES:
        raise ValueError(f"Expected {N_FEATURES} features, got {c2 + x_mm3.shape[1]}")

    x_out = np.empty((n_days, k, N_FEATURES), dtype=np.float16)
    y10_out = np.empty((n_days, k), dtype=np.float32)
    yr_out = np.empty((n_days, k), dtype=np.float32)
    rng = np.random.default_rng(seed)
    for di in range(n_days):
        a = int(starts[di])
        b = a + int(counts[di])
        yv = np.asarray(y10[a:b], dtype=np.float64)
        ok = np.isfinite(yv)
        ok_rows = np.flatnonzero(ok)
        if len(ok_rows) < k:
            # Trailing panel days have not yet realized 10-day labels; leave NaN placeholders.
            x_out[di] = 0
            y10_out[di] = np.nan
            yr_out[di] = np.nan
            continue
        sel_local = np.sort(rng.choice(len(ok_rows), size=k, replace=False))
        chosen = ok_rows[sel_local]
        y_ok = yv[ok_rows]
        ranks_ok = pd.Series(y_ok).rank(pct=True, method="average").to_numpy(dtype=np.float32) - 0.5
        y_sel = y_ok[sel_local]
        y_rank = ranks_ok[sel_local]
        day_x = np.empty((k, N_FEATURES), dtype=np.float32)
        day1 = np.asarray(x_mm1[a:b], dtype=np.float32)
        day2 = np.asarray(x_mm2[a:b], dtype=np.float32)
        day3 = np.asarray(x_mm3[a:b], dtype=np.float32)
        day_x[:, :c1] = day1[chosen]
        day_x[:, c1:c2] = day2[chosen]
        day_x[:, c2:] = day3[chosen]
        x_out[di] = day_x.astype(np.float16)
        y10_out[di] = y_sel.astype(np.float32)
        yr_out[di] = y_rank
        if (di + 1) % 500 == 0 or di + 1 == n_days:
            print(
                f"[cache] day {di + 1}/{n_days} elapsed={time.perf_counter() - t0:.1f}s",
                flush=True,
            )
    np.save(cache_dir / CACHE_X, x_out)
    np.save(cache_dir / CACHE_Y10, y10_out)
    np.save(cache_dir / CACHE_YR, yr_out)
    np.save(cache_dir / CACHE_DATES, uniq.astype("datetime64[D]"))
    np.save(cache_dir / CACHE_STARTS, starts.astype(np.int64))
    np.save(cache_dir / CACHE_COUNTS, counts.astype(np.int64))
    meta = {
        "k": k,
        "seed": seed,
        "n_days": int(n_days),
        "n_rows_panel": int(len(dates)),
        "date_min": str(uniq[0])[:10],
        "date_max": str(uniq[-1])[:10],
        "note": "per-day finite-y10 uniform sample; y_rank is full-day daily centered percentile rank",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    (cache_dir / CACHE_META).write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[cache] saved to {cache_dir} ({meta['elapsed_sec']}s)", flush=True)


def _ensure_cache(panel_dir: Path, cache_dir: Path) -> dict[str, Any]:
    meta_p = cache_dir / CACHE_META
    if not (meta_p.exists() and (cache_dir / CACHE_X).exists()):
        _build_day_cache(panel_dir, cache_dir)
    return json.loads(meta_p.read_text(encoding="utf-8"))


def _fold_day_plan(uniq: np.ndarray, fn: str) -> dict[str, Any]:
    fold = _get_fold(fn, "expanding")
    i0 = int(np.searchsorted(uniq, np.datetime64(fold.train_start, "D"), side="left"))
    i1 = int(np.searchsorted(uniq, np.datetime64(fold.train_end, "D"), side="right"))
    pool_days = np.arange(i0, i1, dtype=np.int64)
    if len(pool_days) <= GUARD_DAYS + 20:
        raise ValueError(f"Fold {fn} training window too short: {len(pool_days)} days")
    pool_days = pool_days[:-GUARD_DAYS]
    n = len(pool_days)
    vn = min(VAL_DAYS, max(20, n // 5))
    val_days = pool_days[n - vn :]
    train_candidates = pool_days[: max(0, n - vn - GUARD_DAYS)]
    if len(train_candidates) < 20:
        raise ValueError(f"Fold {fn} internal train split too short: {len(train_candidates)} days")
    if len(train_candidates) > MAX_TRAIN_DAYS:
        pick = np.unique(np.round(np.linspace(0, len(train_candidates) - 1, MAX_TRAIN_DAYS)).astype(np.int64))
        train_days = train_candidates[pick]
    else:
        train_days = train_candidates
    te_i0 = int(np.searchsorted(uniq, np.datetime64(fold.test_start, "D"), side="left"))
    te_i1 = int(np.searchsorted(uniq, np.datetime64(fold.test_end, "D"), side="right"))
    return {
        "fold": fold,
        "train_days": train_days,
        "val_days": val_days,
        "test_day_i0": te_i0,
        "test_day_i1": te_i1,
        "n_train_candidates": int(len(train_candidates)),
    }


def _load_fold_arrays(cache_dir: Path, fn: str) -> dict[str, Any]:
    """Load sampled days for one fold, normalize strictly on internal train days."""
    uniq = np.load(cache_dir / CACHE_DATES)
    plan = _fold_day_plan(uniq, fn)
    x_mm = np.load(cache_dir / CACHE_X, mmap_mode="r")
    y10_all = np.load(cache_dir / CACHE_Y10, mmap_mode="r")
    yr_all = np.load(cache_dir / CACHE_YR, mmap_mode="r")
    train_days = plan["train_days"]
    val_days = plan["val_days"]
    # Fit normalization on an evenly spaced subset of internal train days only.
    if len(train_days) > NORM_FIT_DAYS:
        fit_pick = np.unique(np.round(np.linspace(0, len(train_days) - 1, NORM_FIT_DAYS)).astype(np.int64))
        fit_days = train_days[fit_pick]
    else:
        fit_days = train_days
    x_fit = np.asarray(x_mm[fit_days], dtype=np.float32).reshape(-1, N_FEATURES)
    q01, q99, mu, sd = _fit_norm_stats(x_fit)
    del x_fit
    gc.collect()

    def _norm_days(day_ids: np.ndarray) -> np.ndarray:
        out = np.empty((len(day_ids), x_mm.shape[1], N_FEATURES), dtype=np.float16)
        chunk = 120
        for st in range(0, len(day_ids), chunk):
            xx = np.asarray(x_mm[day_ids[st : st + chunk]], dtype=np.float32)
            xn = _apply_norm(xx, q01, q99, mu, sd)
            out[st : st + len(xx)] = xn.astype(np.float16)
        return out

    x_tr = _norm_days(train_days)
    x_va = _norm_days(val_days)
    yr_tr = np.asarray(yr_all[train_days], dtype=np.float32)
    yr_va = np.asarray(yr_all[val_days], dtype=np.float32)
    y10_va = np.asarray(y10_all[val_days], dtype=np.float32)
    return {
        "plan": plan,
        "x_tr": x_tr,
        "yr_tr": yr_tr,
        "x_va": x_va,
        "yr_va": yr_va,
        "y10_va": y10_va,
        "norm_stats": (q01, q99, mu, sd),
    }


def _val_mean_ic(pred_days: list[np.ndarray], y_days: np.ndarray) -> float:
    ics: list[float] = []
    for p, y in zip(pred_days, np.asarray(y_days), strict=True):
        ok = np.isfinite(y) & np.isfinite(p)
        if int(ok.sum()) < 20:
            continue
        rp = rankdata(p[ok])
        ry = rankdata(y[ok])
        if float(rp.std()) < 1e-9 or float(ry.std()) < 1e-9:
            continue
        ics.append(float(np.corrcoef(rp, ry)[0, 1]))
    return float(np.mean(ics)) if ics else float("nan")


def _predict_panel_rows(
    model: nn.Module,
    panel_dir: Path,
    q01: np.ndarray,
    q99: np.ndarray,
    mu: np.ndarray,
    sd: np.ndarray,
    row_a: int,
    row_b: int,
    device: torch.device,
    chunk_rows: int = 40000,
) -> np.ndarray:
    model.eval()
    x_mm1 = np.load(panel_dir / "X_f71.npy", mmap_mode="r")
    x_mm2 = np.load(panel_dir / "X_extra.npy", mmap_mode="r")
    x_mm3 = np.load(panel_dir / "X_pitfin.npy", mmap_mode="r")
    c1, c2 = x_mm1.shape[1], x_mm1.shape[1] + x_mm2.shape[1]
    out = np.empty(row_b - row_a, dtype=np.float32)
    for st in range(row_a, row_b, chunk_rows):
        en = min(row_b, st + chunk_rows)
        xa = np.empty((en - st, N_FEATURES), dtype=np.float32)
        xa[:, :c1] = x_mm1[st:en]
        xa[:, c1:c2] = x_mm2[st:en]
        xa[:, c2:] = x_mm3[st:en]
        xn = _apply_norm(xa, q01, q99, mu, sd)
        for j in range(0, len(xn), 8192):
            xb = torch.from_numpy(xn[j : j + 8192]).to(device)
            with torch.no_grad():
                out[st - row_a + j : st - row_a + j + len(xb)] = model(xb).cpu().numpy()
    return out


def _train_fold(
    panel_dir: Path,
    cache_dir: Path,
    robust_root: Path,
    out_dir: Path,
    fn: str,
    *,
    seeds: tuple[int, ...] = SEEDS,
    epochs: int = EPOCHS,
    overwrite: bool = False,
) -> dict[str, Any]:
    preds_dir = out_dir / "hetero_preds"
    preds_dir.mkdir(parents=True, exist_ok=True)
    pred_path = preds_dir / f"{fn}.npz"
    meta_path = preds_dir / f"{fn}_meta.json"
    if pred_path.exists() and meta_path.exists() and not overwrite:
        return json.loads(meta_path.read_text(encoding="utf-8"))

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required for clean-panel ResMLP training/inference")
    device = torch.device("cuda")
    t0 = time.perf_counter()
    data = _load_fold_arrays(cache_dir, fn)
    plan = data["plan"]
    x_tr = data["x_tr"]
    yr_tr = data["yr_tr"]
    x_va = data["x_va"]
    y10_va = data["y10_va"]
    q01, q99, mu, sd = data["norm_stats"]
    n_train = len(x_tr)
    n_val = len(x_va)
    print(
        f"[train] {fn}: train_days={n_train} val_days={n_val} "
        f"train_range={str(np.load(cache_dir / CACHE_DATES)[plan['train_days'][0]])[:10]}.."
        f"{str(np.load(cache_dir / CACHE_DATES)[plan['train_days'][-1]])[:10]} "
        f"val_range={str(np.load(cache_dir / CACHE_DATES)[plan['val_days'][0]])[:10]}.."
        f"{str(np.load(cache_dir / CACHE_DATES)[plan['val_days'][-1]])[:10]} "
        f"data_sec={time.perf_counter() - t0:.1f}",
        flush=True,
    )

    # Test row slice from panel; fold_index alignment asserted against panel dates.
    starts = np.load(cache_dir / CACHE_STARTS)
    counts = np.load(cache_dir / CACHE_COUNTS)
    uniq = np.load(cache_dir / CACHE_DATES)
    te_i0, te_i1 = plan["test_day_i0"], plan["test_day_i1"]
    row_a = int(starts[te_i0])
    row_b = int(starts[te_i1 - 1] + counts[te_i1 - 1])
    dates_mm = np.load(panel_dir / "dates.npy", mmap_mode="r")
    panel_test_dates = np.asarray(dates_mm[row_a:row_b])
    fi = np.load(robust_root / "fold_index" / f"{fn}.npz", allow_pickle=True)
    if len(fi["dates"]) != len(panel_test_dates) or not np.array_equal(
        fi["dates"].astype("datetime64[D]"), panel_test_dates
    ):
        raise ValueError(f"fold_index alignment mismatch on {fn}")
    y_te = fi["true_ret"].astype(np.float64)
    d_te = fi["dates"]

    seed_preds: dict[str, np.ndarray] = {}
    seed_meta: dict[str, Any] = {}
    for seed in seeds:
        torch.manual_seed(seed)
        np.random.seed(seed)
        model = PanelResMLP().to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)
        rng = np.random.default_rng(seed)
        best_ic = -1e9
        best_ep = 0
        best_state: dict[str, torch.Tensor] | None = None
        ep_ics: list[float] = []
        for ep in range(1, epochs + 1):
            model.train()
            perm = rng.permutation(n_train)
            tot_loss = 0.0
            nb = 0
            for st in range(0, n_train, BATCH_DAYS):
                b_idx = perm[st : st + BATCH_DAYS]
                bs = len(b_idx)
                xb = torch.from_numpy(np.stack([x_tr[i] for i in b_idx]).astype(np.float32)).to(device)
                yb = torch.from_numpy(np.stack([yr_tr[i] for i in b_idx]).astype(np.float32)).to(device)
                mask = torch.ones((bs, xb.shape[1]), dtype=torch.bool, device=device)
                opt.zero_grad(set_to_none=True)
                pred = model(xb)
                loss = _sym_rank_loss(pred, yb, mask)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
                tot_loss += float(loss.item())
                nb += 1
            sched.step()
            model.eval()
            vp: list[np.ndarray] = []
            with torch.no_grad():
                for st in range(0, n_val, 32):
                    xb = torch.from_numpy(
                        np.stack([x_va[j] for j in range(st, min(st + 32, n_val))]).astype(np.float32)
                    ).to(device)
                    vp.extend(model(xb).cpu().numpy())
            vic = _val_mean_ic(vp, y10_va)
            ep_ics.append(round(vic, 5))
            if vic > best_ic and np.isfinite(vic):
                best_ic = vic
                best_ep = ep
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            print(
                f"[train] {fn} s{seed} ep={ep:2d} loss={tot_loss / nb:.4f} "
                f"val_ic={vic:.4f} best_ep={best_ep}",
                flush=True,
            )
        if best_state is None:
            raise RuntimeError(f"No finite validation IC on {fn} seed {seed}")
        model.load_state_dict(best_state)
        model.to(device)
        model.eval()
        pred = _predict_panel_rows(model, panel_dir, q01, q99, mu, sd, row_a, row_b, device)
        seed_preds[f"s{seed}"] = pred.astype(np.float32)
        seed_meta[f"s{seed}"] = {"best_epoch": best_ep, "best_val_ic": round(best_ic, 5), "epoch_val_ic": ep_ics}
        del model, opt, sched, best_state
        torch.cuda.empty_cache()
        gc.collect()

    ens = np.mean(np.stack([seed_preds[f"s{s}"] for s in seeds], axis=0), axis=0).astype(np.float32)
    np.savez(
        pred_path,
        dates=d_te,
        codes=fi["codes"],
        true_ret=fi["true_ret"],
        pred_mean=ens,
        **seed_preds,
    )
    meta = {
        "fold": fn,
        "model_family": "pytorch_clean_panel_resmlp",
        "architecture": "Linear(170,256)+LN+GELU+Dropout(0.15) -> 2 residual MLP blocks(256) -> Linear(256,1)",
        "loss": "_sym_rank_loss: MSE(pred, y_rank) + 0.25*(1-Pearson)",
        "seeds": list(seeds),
        "epochs": epochs,
        "batch_days": BATCH_DAYS,
        "lr": LR,
        "weight_decay": WEIGHT_DECAY,
        "day_sample_k": DAY_SAMPLE_K,
        "max_train_days": MAX_TRAIN_DAYS,
        "val_days": VAL_DAYS,
        "guard_days": GUARD_DAYS,
        "norm_fit_source": "internal train days only (<= train_end, guard=11)",
        "epoch_selection": "internal time-split validation mean daily rank IC (y10)",
        "train_date_min": str(uniq[plan["train_days"][0]])[:10],
        "train_date_max": str(uniq[plan["train_days"][-1]])[:10],
        "val_date_min": str(uniq[plan["val_days"][0]])[:10],
        "val_date_max": str(uniq[plan["val_days"][-1]])[:10],
        "test_date_min": str(d_te[0])[:10],
        "test_date_max": str(d_te[-1])[:10],
        "n_test_rows": int(len(ens)),
        "seed_meta": seed_meta,
        "mean_test_ic_y10": round(_mean_ic(ens, y_te, d_te), 5),
        "fit_sec": round(time.perf_counter() - t0, 2),
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    np.savez(
        preds_dir / f"{fn}_norm_stats.npz",
        q01=q01, q99=q99, mu=mu, sd=sd,
    )
    print(
        f"[train] {fn} done in {meta['fit_sec']}s | best_ep="
        f"{[seed_meta[f's{s}']['best_epoch'] for s in seeds]} val_ic="
        f"{[seed_meta[f's{s}']['best_val_ic'] for s in seeds]} test_ic={meta['mean_test_ic_y10']:.4f}",
        flush=True,
    )
    return meta


def _daily_cross_sectional_corr(a: np.ndarray, b: np.ndarray, dates: np.ndarray, min_n: int = 20) -> dict[str, float]:
    df = pd.DataFrame({"d": dates, "a": a, "b": b})
    rhos: list[float] = []
    for _, g in df.groupby("d", sort=False):
        if len(g) < min_n:
            continue
        av = g["a"].to_numpy()
        bv = g["b"].to_numpy()
        ok = np.isfinite(av) & np.isfinite(bv)
        if int(ok.sum()) < min_n:
            continue
        ra = rankdata(av[ok])
        rb = rankdata(bv[ok])
        if float(ra.std()) < 1e-9 or float(rb.std()) < 1e-9:
            continue
        c = float(np.corrcoef(ra, rb)[0, 1])
        if np.isfinite(c):
            rhos.append(c)
    return {
        "mean_daily_spearman": round(float(np.mean(rhos)), 5) if rhos else float("nan"),
        "median_daily_spearman": round(float(np.median(rhos)), 5) if rhos else float("nan"),
        "n_days": int(len(rhos)),
    }


def _fuse_rank_score(xgb_score: np.ndarray, hetero_pred: np.ndarray, dates: np.ndarray, w_hetero: float) -> np.ndarray:
    rx = _daily_centered_rank(xgb_score, dates).astype(np.float64)
    rh = _daily_centered_rank(hetero_pred, dates).astype(np.float64)
    fused = _daily_centered_rank((1.0 - w_hetero) * rx + w_hetero * rh, dates).astype(np.float64)
    return fused * 0.05


def _evaluate_offline_fold(
    robust_root: Path,
    out_dir: Path,
    fn: str,
    weights: tuple[float, ...] = FUSION_WEIGHTS,
) -> dict[str, Any]:
    preds_dir = out_dir / "hetero_preds"
    hd = np.load(preds_dir / f"{fn}.npz", allow_pickle=True)
    fi = np.load(robust_root / "fold_index" / f"{fn}.npz", allow_pickle=True)
    d_te, c_te, y_te = fi["dates"], fi["codes"], fi["true_ret"].astype(np.float64)
    h_pred = np.asarray(hd["pred_mean"], dtype=np.float64)
    if len(h_pred) != len(d_te) or not np.array_equal(
        hd["dates"].astype("datetime64[D]"), d_te.astype("datetime64[D]")
    ):
        raise ValueError(f"hetero preds misaligned on {fn}")
    if not np.array_equal(hd["codes"].astype(str), c_te.astype(str)):
        raise ValueError(f"hetero codes misaligned on {fn}")
    pe = _load_seed_preds(robust_root, "exp_fix100", fn, SEEDS_10)
    ph = _load_seed_preds(robust_root, "hy_fix60", fn, SEEDS_10)
    s40 = _blend_rank_score(pe, ph, d_te, 0.40)
    s50 = _blend_rank_score(pe, ph, d_te, 0.50)
    out: dict[str, Any] = {
        "fold": fn,
        "n_rows": int(len(d_te)),
        "n_days": int(len(np.unique(d_te))),
        "xgb_w40_ic": round(_mean_ic(s40, y_te, d_te), 5),
        "xgb_w50_ic": round(_mean_ic(s50, y_te, d_te), 5),
        "xgb_exp_fix100_ic": round(_mean_ic(pe, y_te, d_te), 5),
        "xgb_hy_fix60_ic": round(_mean_ic(ph, y_te, d_te), 5),
        "hetero_ic": round(_mean_ic(h_pred, y_te, d_te), 5),
        "corr_vs_xgb_blend_w40": _daily_cross_sectional_corr(h_pred, s40, d_te),
        "corr_vs_xgb_blend_w50": _daily_cross_sectional_corr(h_pred, s50, d_te),
        "corr_vs_exp_fix100": _daily_cross_sectional_corr(h_pred, pe, d_te),
        "corr_vs_hy_fix60": _daily_cross_sectional_corr(h_pred, ph, d_te),
        "fusion_ic": {},
    }
    for w in weights:
        fs = _fuse_rank_score(s40, h_pred, d_te, w)
        out["fusion_ic"][f"w{int(round(w * 100))}"] = round(_mean_ic(fs, y_te, d_te), 5)
    return out


def run_screen(args: argparse.Namespace) -> dict[str, Any]:
    out_dir = Path(args.out_dir)
    cache_dir = out_dir
    panel_dir = Path(args.panel_dir)
    robust_root = Path(args.robust_root)
    _ensure_cache(panel_dir, cache_dir)
    for fn in SCREEN_FOLDS:
        _train_fold(panel_dir, cache_dir, robust_root, out_dir, fn, overwrite=args.overwrite)
        gc.collect()
    fold_eval = {fn: _evaluate_offline_fold(robust_root, out_dir, fn) for fn in SCREEN_FOLDS}
    corrs = [fold_eval[fn]["corr_vs_xgb_blend_w40"]["mean_daily_spearman"] for fn in SCREEN_FOLDS]
    corrs_w50 = [fold_eval[fn]["corr_vs_xgb_blend_w50"]["mean_daily_spearman"] for fn in SCREEN_FOLDS]
    xgb_ic = [fold_eval[fn]["xgb_w40_ic"] for fn in SCREEN_FOLDS]
    het_ic = [fold_eval[fn]["hetero_ic"] for fn in SCREEN_FOLDS]
    fusion_means = {
        f"w{int(round(w * 100))}": round(
            float(np.mean([fold_eval[fn]["fusion_ic"][f"w{int(round(w * 100))}"] for fn in SCREEN_FOLDS])), 5
        )
        for w in FUSION_WEIGHTS
    }
    mean_corr = round(float(np.mean(corrs)), 5)
    primary_key = f"w{int(round(PRIMARY_WEIGHT * 100))}"
    mean_xgb_ic = round(float(np.mean(xgb_ic)), 5)
    corr_gate = bool(mean_corr < 0.90)
    ic_gate = bool(fusion_means[primary_key] >= mean_xgb_ic)
    passed = bool(corr_gate and ic_gate)
    screen = {
        "stage": "screen",
        "model_family": "pytorch_clean_panel_resmlp",
        "screen_folds": list(SCREEN_FOLDS),
        "pre_registered_weights": list(FUSION_WEIGHTS),
        "primary_weight": PRIMARY_WEIGHT,
        "gate": {
            "corr_threshold_strict": 0.90,
            "mean_daily_cross_sectional_corr_vs_xgb_blend_w40": mean_corr,
            "mean_daily_cross_sectional_corr_vs_xgb_blend_w50": round(float(np.mean(corrs_w50)), 5),
            "corr_gate_pass": corr_gate,
            "mean_xgb_w40_ic": mean_xgb_ic,
            "mean_hetero_ic": round(float(np.mean(het_ic)), 5),
            "mean_fusion_ic": fusion_means,
            "primary_fusion_ic": fusion_means[primary_key],
            "ic_gate_pass": ic_gate,
            "passed": passed,
        },
        "folds": fold_eval,
    }
    sp = out_dir / "screen.json"
    sp.write_text(json.dumps(screen, indent=2), encoding="utf-8")
    print(f"[screen] corr={mean_corr:.4f} xgb_ic={mean_xgb_ic:.4f} hetero_ic={np.mean(het_ic):.4f} "
          f"fusion={fusion_means} passed={passed}", flush=True)
    for fn in SCREEN_FOLDS:
        fe = fold_eval[fn]
        print(
            f"  {fn:9s} xgb_w40_ic={fe['xgb_w40_ic']:.4f} hetero_ic={fe['hetero_ic']:.4f} "
            f"corr_w40={fe['corr_vs_xgb_blend_w40']['mean_daily_spearman']:.4f} "
            f"fusion={fe['fusion_ic']}",
            flush=True,
        )
    return screen


def run_expand(args: argparse.Namespace) -> dict[str, Any]:
    out_dir = Path(args.out_dir)
    cache_dir = out_dir
    panel_dir = Path(args.panel_dir)
    robust_root = Path(args.robust_root)
    _ensure_cache(panel_dir, cache_dir)
    metas = {}
    for fn in ALL_FOLDS:
        metas[fn] = _train_fold(panel_dir, cache_dir, robust_root, out_dir, fn, overwrite=args.overwrite)
        gc.collect()
    offline = {fn: _evaluate_offline_fold(robust_root, out_dir, fn) for fn in ALL_FOLDS}
    payload = {"stage": "expand", "folds": metas, "offline": offline}
    (out_dir / "offline_all_folds.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[expand] trained {len(ALL_FOLDS)} folds -> {out_dir / 'offline_all_folds.json'}", flush=True)
    return payload


def _fold_worker(args: tuple[Any, ...]) -> tuple[str, dict[str, dict[str, Any]], float | None]:
    (
        fn,
        out_dir_s,
        robust_root_s,
        panel_dir_s,
        raw_dir,
        status_db,
        index_dir,
        dummy_pq,
        parity_folds,
    ) = args
    out_dir = Path(out_dir_s)
    robust_root = Path(robust_root_s)
    panel_dir = Path(panel_dir_s)
    ckpt_path = out_dir / "folds" / f"{fn}.json"
    if ckpt_path.exists():
        data = json.loads(ckpt_path.read_text(encoding="utf-8"))
        return fn, data["arms"], data.get("parity_max_diff")

    t0 = time.perf_counter()
    fold = _get_fold(fn, "expanding")
    fi = np.load(robust_root / "fold_index" / f"{fn}.npz", allow_pickle=True)
    d_te, c_te, y_te = fi["dates"], fi["codes"], fi["true_ret"]
    hd = np.load(out_dir / "hetero_preds" / f"{fn}.npz", allow_pickle=True)
    h_pred = np.asarray(hd["pred_mean"], dtype=np.float64)
    if len(h_pred) != len(d_te) or not np.array_equal(hd["dates"].astype("datetime64[D]"), d_te.astype("datetime64[D]")):
        raise ValueError(f"hetero preds misaligned on {fn}")

    pe = _load_seed_preds(robust_root, "exp_fix100", fn, SEEDS_10)
    ph = _load_seed_preds(robust_root, "hy_fix60", fn, SEEDS_10)
    xgb_scores = {
        "w40": _blend_rank_score(pe, ph, d_te, 0.40),
        "w50": _blend_rank_score(pe, ph, d_te, 0.50),
    }
    cache_by_w: dict[str, tuple[dict[str, Any], np.ndarray]] = {
        wx: slice_window(
            {"exp_ret": xgb_scores[wx], "true_ret": y_te, "dates": d_te, "codes": c_te},
            fold.test_start,
            fold.test_end,
        )
        for wx in ("w40", "w50")
    }
    fusion_scores: dict[tuple[str, int], np.ndarray] = {}
    for gtag, wexp, _thr in ALL_GRIDS:
        wx = "w40" if wexp == 0.40 else "w50"
        for w in FUSION_WEIGHTS:
            fusion_scores[(wx, int(round(w * 100)))] = _fuse_rank_score(
                xgb_scores[wx], h_pred, d_te, w
            )

    sig_path = Path(out_dir).parent / "dual_radar_fusion_20261227" / "dual_radar_signals.json"
    sig_all = json.loads(sig_path.read_text(encoding="utf-8"))
    fold_exps = sig_all["exposures"][fn]

    def _cache_for(score: np.ndarray) -> tuple[dict[str, Any], np.ndarray]:
        return slice_window(
            {"exp_ret": score, "true_ret": y_te, "dates": d_te, "codes": c_te},
            fold.test_start,
            fold.test_end,
        )

    base_cache, days = cache_by_w["w50"]
    idx_d, idx_c = load_index(index_dir, DEFAULT_BENCHMARK)
    from scripts.research import walkforward_eval as wfe

    b_dec = wfe.benchmark_window(idx_d, idx_c, fold.test_start, fold.test_end)
    b_act = wfe.benchmark_window(idx_d, idx_c, str(days[0]), str(days[-1]))
    ctx = wfe.build_fold_execution_context(
        base_cache,
        fold_name=fn,
        index_dates=idx_d,
        raw_market_dir=raw_dir,
        status_db=status_db,
        st_policy="roster",
        corporate_actions=True,
        dividend_tax_policy=TAX_POLICY,
    )
    liq_map = _build_liq_map(panel_dir, days, 0.10, 2.0)

    def _liq_fn(day: _date) -> frozenset[str]:
        return liq_map.get(day, frozenset())

    results: dict[str, dict[str, Any]] = {}

    def _eval(key: str, cache: dict[str, Any], thr: int, am: str, emap: dict[_date, float] | None) -> None:
        spec: dict[str, Any] = {"name": key, "threshold": thr, "action_mode": am}
        if emap is not None:
            spec["exposure_lookup"] = emap
        r = _run_arm_on_fold(
            cache=cache,
            context=ctx,
            dummy_pq=dummy_pq,
            raw_market_dir=raw_dir,
            b_dec=b_dec,
            b_act=b_act,
            n_days=len(days),
            liq_lookup=_liq_fn,
            arm_spec=spec,
        )
        results[key] = {
            "total_return": float(r["total_return"]),
            "annual": float(r["annual"]),
            "bench_cum": float(b_dec["cumulative"]),
            "excess": float(r["excess"]),
            "sharpe": float(r["sharpe"]),
            "mdd": float(r["mdd"]),
            "stale": int(r["stale"]),
            "turnover": float(r.get("turnover", float("nan"))),
            "avg_exposure": float(r.get("avg_exposure", 1.0)),
            "price_basis": str(r["price_basis"]),
            "pass": bool(r["pass"]),
        }

    # Real backtest parity check on selected cheap folds for baseline arms.
    parity_diff: float | None = None
    if fn in parity_folds:
        dual_ck = Path(out_dir).parent / "dual_radar_fusion_20261227" / "folds" / f"{fn}.json"
        dual_old = json.loads(dual_ck.read_text(encoding="utf-8")) if dual_ck.exists() else {}
        diffs: dict[str, float] = {}
        for gtag, wexp, thr in ALL_GRIDS:
            wx = "w40" if wexp == 0.40 else "w50"
            cache_g, _ = cache_by_w[wx]
            _eval(f"parity_base__{gtag}", cache_g, thr, "baseline", None)
            if f"base__{gtag}" in dual_old:
                diffs[f"base__{gtag}"] = abs(
                    results[f"parity_base__{gtag}"]["total_return"] - dual_old[f"base__{gtag}"]["total_return"]
                )
        for rname in RAMPS:
            raw_m = fold_exps[rname]["exp_min"]
            emap = {_date.fromisoformat(d): float(v) for d, v in raw_m.items()}
            for gtag, wexp, thr in ALL_GRIDS:
                wx = "w40" if wexp == 0.40 else "w50"
                cache_g, _ = cache_by_w[wx]
                k = f"parity_exp_min__{rname}__{gtag}"
                _eval(k, cache_g, thr, "max_exposure", emap)
                old_k = f"exp_min__{rname}__{gtag}"
                if old_k in dual_old:
                    diffs[k] = abs(results[k]["total_return"] - dual_old[old_k]["total_return"])
        parity_diff = float(max(diffs.values())) if diffs else 0.0

    for gtag, wexp, thr in ALL_GRIDS:
        wx = "w40" if wexp == 0.40 else "w50"
        for rname in RAMPS:
            raw_m = fold_exps[rname]["exp_min"]
            emap = {_date.fromisoformat(d): float(v) for d, v in raw_m.items()}
            for w in FUSION_WEIGHTS:
                wtag = int(round(w * 100))
                score = fusion_scores[(wx, wtag)]
                cache_w, _ = _cache_for(score)
                _eval(f"fuse_w{wtag}__{rname}__{gtag}", cache_w, thr, "max_exposure", emap)

    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = ckpt_path.with_suffix(".tmp")
    tmp_p.write_text(json.dumps({"arms": results, "parity_max_diff": parity_diff}), encoding="utf-8")
    tmp_p.replace(ckpt_path)
    print(
        f"[bt] {fn:8s} done ({len(results)} arms, {time.perf_counter() - t0:.1f}s, parity={parity_diff})",
        flush=True,
    )
    return fn, results, parity_diff


def _summarize_folds(arm_rows: dict[str, dict[str, Any]], folds_eval: tuple[str, ...]) -> dict[str, Any]:
    rows = [arm_rows[f] for f in folds_eval]
    turns = [r["turnover"] for r in rows if np.isfinite(r["turnover"])]
    return {
        "pass": int(sum(r["pass"] for r in rows)),
        "pe": int(sum(r["excess"] > 0 for r in rows)),
        "ann": float(np.median([r["annual"] for r in rows])),
        "exc": float(np.median([r["excess"] for r in rows])),
        "mdd": float(np.median([r["mdd"] for r in rows])),
        "sharpe": float(np.median([r["sharpe"] for r in rows])),
        "exp": float(np.mean([r["avg_exposure"] for r in rows])),
        "turn": float(np.mean(turns)) if turns else float("nan"),
        "stale": int(sum(r["stale"] for r in rows)),
        "F7": float(arm_rows["F7"]["total_return"]),
        "F11": float(arm_rows["F11"]["total_return"]),
        "F12": float(arm_rows["F12"]["total_return"]),
        "F13_POST": float(arm_rows["F13_POST"]["total_return"]),
        "OOD_1M": float(arm_rows["OOD_1M"]["total_return"]),
    }


def _avg_summaries(items: list[dict[str, Any]]) -> dict[str, float]:
    keys = ("pass", "pe", "ann", "exc", "mdd", "sharpe", "exp", "turn", "F7", "F11", "F12", "F13_POST", "OOD_1M")
    out = {k: float(np.mean([it[k] for it in items])) for k in keys}
    out["stale"] = int(sum(it["stale"] for it in items))
    return out


def _detailed_grid_rows(
    fold_arms: dict[str, dict[str, dict[str, Any]]],
    key_tpl: str,
) -> dict[str, Any]:
    rows: dict[str, Any] = {}
    for gtag, _, _ in ALL_GRIDS:
        k = key_tpl.format(grid=gtag)
        per_fold = {fn: fold_arms[fn][k] for fn in ALL_FOLDS if k in fold_arms[fn]}
        if len(per_fold) != len(ALL_FOLDS):
            continue
        tr_all = [per_fold[fn]["total_return"] for fn in ALL_FOLDS]
        tr_v2 = [per_fold[fn]["total_return"] for fn in FOLD_NAMES_V2]
        rows[gtag] = {
            "pass_map_v2": "".join("P" if per_fold[fn]["pass"] else "." for fn in FOLD_NAMES_V2),
            "pass_v2": int(sum(per_fold[fn]["pass"] for fn in FOLD_NAMES_V2)),
            "F7_total_return": per_fold["F7"]["total_return"],
            "F7_mdd": per_fold["F7"]["mdd"],
            "F12_total_return": per_fold["F12"]["total_return"],
            "F12_mdd": per_fold["F12"]["mdd"],
            "F13_POST_total_return": per_fold["F13_POST"]["total_return"],
            "OOD_1M_total_return": per_fold["OOD_1M"]["total_return"],
            "worst_fold_all14": float(min(tr_all)),
            "worst_fold_all14_name": ALL_FOLDS[int(np.argmin(tr_all))],
            "worst_fold_v2": float(min(tr_v2)),
            "worst_fold_v2_name": FOLD_NAMES_V2[int(np.argmin(tr_v2))],
        }
    return rows


def run_backtest(args: argparse.Namespace) -> dict[str, Any]:
    t0 = time.perf_counter()
    out_dir = Path(args.out_dir)
    if not (out_dir / "screen.json").exists():
        raise RuntimeError("screen.json missing; run --stage screen first")
    screen = json.loads((out_dir / "screen.json").read_text(encoding="utf-8"))
    if not screen["gate"]["passed"] and not args.force_backtest:
        raise RuntimeError("screen gate failed; refusing full backtest (set --force-backtest only for diagnostics)")

    for fn in ALL_FOLDS:
        if not (out_dir / "hetero_preds" / f"{fn}.npz").exists():
            raise RuntimeError(f"hetero preds missing for {fn}; run --stage expand first")

    tasks = [
        (
            fn,
            str(out_dir),
            args.robust_root,
            args.panel_dir,
            args.raw_market_dir,
            args.status_db,
            args.index_dir,
            args.new_parquet,
            tuple(args.parity_folds),
        )
        for fn in ALL_FOLDS
    ]
    # Put the slowest fold first so it overlaps with the rest on the second worker.
    tasks.sort(key=lambda t: 0 if t[0] == "F6" else 1)

    if args.workers <= 1:
        parsed = [_fold_worker(t) for t in tasks]
    else:
        parsed = []
        with ProcessPoolExecutor(max_workers=min(args.workers, len(tasks))) as pool:
            futs = [pool.submit(_fold_worker, t) for t in tasks]
            for fut in as_completed(futs):
                parsed.append(fut.result())
    fold_arms: dict[str, dict[str, dict[str, Any]]] = {}
    parity: dict[str, float] = {}
    for fn, arms, pdiff in parsed:
        fold_arms[fn] = arms
        if pdiff is not None:
            parity[fn] = pdiff
    # include cached checkpoint files not returned if any
    for fn in ALL_FOLDS:
        if fn not in fold_arms:
            cp = out_dir / "folds" / f"{fn}.json"
            if cp.exists():
                data = json.loads(cp.read_text(encoding="utf-8"))
                fold_arms[fn] = data["arms"]

    # Baseline from cached dual-radar fold results (same code path / same status_db / same data).
    dual_dir = out_dir.parent / "dual_radar_fusion_20261227"
    base_fold_arms: dict[str, dict[str, dict[str, Any]]] = {}
    for fn in ALL_FOLDS:
        d = json.loads((dual_dir / "folds" / f"{fn}.json").read_text(encoding="utf-8"))
        base_fold_arms[fn] = {f"exp_min__{r}__{g}": d[f"exp_min__{r}__{g}"] for r in RAMPS for g, _, _ in ALL_GRIDS}
        base_fold_arms[fn].update({f"base__{g}": d[f"base__{g}"] for g, _, _ in ALL_GRIDS})

    f2_10 = tuple(f for f in FOLD_NAMES_V2 if f != "F1")

    def _key_for(label: str, ramp: str, grid: str) -> str:
        if label == "baseline_exp_min":
            return f"exp_min__{ramp}__{grid}"
        return f"{label}__{ramp}__{grid}"

    def _summarize_candidate(
        fold_map: dict[str, dict[str, dict[str, Any]]],
        label: str,
    ) -> dict[str, Any]:
        by_ramp: dict[str, Any] = {}
        all_items = []
        per_grid_default: dict[str, Any] = {}
        for rname in RAMPS:
            ramp_items = []
            for gtag, _, _ in ALL_GRIDS:
                k = _key_for(label, rname, gtag)
                item = _summarize_folds({fn: fold_map[fn][k] for fn in ALL_FOLDS}, FOLD_NAMES_V2)
                ramp_items.append(item)
                all_items.append(item)
                if rname == "q20_q90_f00":
                    per_grid_default[f"{gtag}__f1_10"] = item
                    per_grid_default[f"{gtag}__f2_10"] = _summarize_folds(
                        {fn: fold_map[fn][k] for fn in ALL_FOLDS}, f2_10
                    )
            by_ramp[rname] = _avg_summaries(ramp_items)
        mean12 = _avg_summaries(all_items)
        detail_tpl = (
            "exp_min__q20_q90_f00__{grid}" if label == "baseline_exp_min" else f"{label}__q20_q90_f00__{{grid}}"
        )
        detailed = _detailed_grid_rows(fold_map, detail_tpl)
        worst_4grid = float(min(v["worst_fold_all14"] for v in detailed.values())) if detailed else None
        grid_means_4 = {}
        if detailed:
            grid_means_4 = {
                "F7_total_return_mean": float(np.mean([v["F7_total_return"] for v in detailed.values()])),
                "F7_mdd_mean": float(np.mean([v["F7_mdd"] for v in detailed.values()])),
                "F12_total_return_mean": float(np.mean([v["F12_total_return"] for v in detailed.values()])),
                "F12_mdd_mean": float(np.mean([v["F12_mdd"] for v in detailed.values()])),
                "F13_POST_total_return_mean": float(
                    np.mean([v["F13_POST_total_return"] for v in detailed.values()])
                ),
                "OOD_1M_total_return_mean": float(np.mean([v["OOD_1M_total_return"] for v in detailed.values()])),
                "worst_fold_all14_min": worst_4grid,
            }
        return {
            "mean12_f1_10": mean12,
            "by_ramp_f1_10": by_ramp,
            "per_grid_q20_q90_f00": per_grid_default,
            "detailed_default_ramp_per_grid": detailed,
            "default_ramp_4grid_means": grid_means_4,
            "worst_fold_all14_across_4grids": worst_4grid,
        }

    candidates: dict[str, dict[str, Any]] = {
        "baseline_exp_min": _summarize_candidate(base_fold_arms, "baseline_exp_min")
    }
    for w in FUSION_WEIGHTS:
        label = f"fuse_w{int(round(w * 100))}"
        candidates[label] = _summarize_candidate(fold_arms, label)

    # Consistency / stale checks
    stale_candidate = sum(v["stale"] for fn in ALL_FOLDS for k, v in fold_arms[fn].items() if k.startswith("fuse_w"))
    stale_baseline = sum(v["stale"] for fn in ALL_FOLDS for k, v in base_fold_arms[fn].items() if k.startswith("exp_min__"))
    summary = {
        "stage": "backtest",
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "status_db": args.status_db,
        "workers": args.workers,
        "pre_registered_weights": list(FUSION_WEIGHTS),
        "primary_weight": PRIMARY_WEIGHT,
        "parity_max_diff_vs_dual_radar": {fn: parity[fn] for fn in sorted(parity)} if parity else {},
        "parity_max_diff_all": max(parity.values()) if parity else None,
        "stale_candidate_fusion_arms": int(stale_candidate),
        "stale_baseline_exp_min_arms": int(stale_baseline),
        "candidates": candidates,
        "primary_candidate": f"fuse_w{int(round(PRIMARY_WEIGHT * 100))}",
    }
    sp = out_dir / "backtest_summary.json"
    sp.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[bt] summary -> {sp} (elapsed {summary['elapsed_sec']}s)", flush=True)
    for label in ("baseline_exp_min", "fuse_w10", "fuse_w20", "fuse_w30"):
        c = candidates[label]
        m = c["mean12_f1_10"]
        g = c["by_ramp_f1_10"].get("q20_q90_f00", {})
        print(
            f"  {label:16s} mean12 pass={m['pass']:.2f} ann={m['ann']*100:+.1f}% "
            f"sh={m['sharpe']:+.2f} mdd={m['mdd']*100:.1f}% exp={m['exp']*100:.1f}% "
            f"F13={m['F13_POST']*100:+.1f}% OOD={m['OOD_1M']*100:+.1f}% | "
            f"q20_q90_f00 pass={g.get('pass', float('nan')):.2f} ann={g.get('ann', float('nan'))*100:+.1f}% "
            f"sh={g.get('sharpe', float('nan')):+.2f} mdd={g.get('mdd', float('nan'))*100:.1f}% "
            f"worst4={c['worst_fold_all14_across_4grids']}",
            flush=True,
        )
    return summary


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Heterogeneous clean-panel ResMLP x XGBoost selection fusion research")
    p.add_argument("--stage", choices=("cache", "screen", "expand", "backtest"), default="screen")
    p.add_argument("--panel-dir", default=DEFAULT_PANEL_DIR)
    p.add_argument("--robust-root", default=DEFAULT_ROBUST_ROOT)
    p.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    p.add_argument("--raw-market-dir", default=DEFAULT_RAW_MARKET_DIR)
    p.add_argument("--status-db", default=DEFAULT_STATUS_DB)
    p.add_argument("--index-dir", default=DEFAULT_INDEX_DIR)
    p.add_argument("--new-parquet", default=DEFAULT_NEW_PARQUET)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--parity-folds", nargs="+", default=["F1"])
    p.add_argument("--force-backtest", action="store_true")
    args = p.parse_args(argv)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.stage == "cache":
        _build_day_cache(Path(args.panel_dir), out_dir)
    elif args.stage == "screen":
        run_screen(args)
    elif args.stage == "expand":
        run_expand(args)
    elif args.stage == "backtest":
        run_backtest(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
