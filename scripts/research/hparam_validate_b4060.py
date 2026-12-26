"""Systematic hyperparameter robustness validation for B4060_p10 (5,215-stock PIT XGBoost).

Two stages, zero mutations to ``main`` or baseline artifacts:

Stage 1 (``--stage stage1``, no retraining; reuses existing ``E3_pit_exp`` / ``E6_pit_hy``):
  1. Blend weight sweep ``w_exp`` in {0.0, 0.2, 0.3, 0.35, 0.4, 0.45, 0.5, 0.6, 0.7, 0.8, 1.0}
     at ``thr=1000`` and ``thr=1200`` (``p=0.10, min_price=2.0``).
  2. Ranking/blending operator & tie handling:
     - Blend-side tie method: ``average`` (baseline), ``min``, ``first`` (code asc),
       plus diagnostic ``first_desc`` (code desc).
     - Strategy-side ``rank_map`` tie handling: ``strat_avg``, ``strat_min``.
     - Filter vs rank order: ``buy_eligible_lookup`` (baseline) vs ``rank_universe_lookup``.
     - Blend transforms on existing rank-scaled ``.npz`` predictions (note: existing ``.npz``
       already stores ``(rank_pct - 0.5) * 0.05``; true unranked raw-pred blending is tested
       in Stage 2).
  3. 2D plateaus:
     - ``target_size`` {50, 80, 100, 120, 150} x ``exit_rank`` {600, 800, 900, 1000, 1100, 1200, 1400}.
     - ``min_amt_pct`` {0.05, 0.08, 0.10, 0.12, 0.15} x ``min_price`` {1.5, 2.0, 3.0, 5.0}.
  4. Multi-scale ``#7/#8/#9`` stability diagnostic across narrow / medium / wide 7-point grids.

Stage 2 (``--stage stage2-train`` + ``--stage stage2-bt``, GPU XGBoost OAT perturbations):
  Uses fold-outer / arm-inner scheduling to share ``QuantileDMatrix`` across arms that share
  ``(fold, proto, label, max_bin)`` and stores compact per-seed ``raw_pred`` ``.npy`` arrays.
  Arms: ``base`` (split seeds 42/123/2024 + raw vs rank blend), ``seeds_alt`` (7/99/777),
  ``max_depth`` {4,5,7,8}, ``lr`` {(0.02,1100,50),(0.10,350,20)}, ``reg_lambda`` {5,45,100},
  ``min_child_weight`` {20,150,300}, ``(subsample,colsample)`` {(0.6,0.5),(1.0,1.0)},
  ``max_bin`` {64,256}, ``label_y10_z3``, ``hy_3m``, ``hy_12m``, and optional
  ``label_y5_rank`` / ``label_y20_rank``.

All backtests use ``fee_mode="historical"`` and ``dividend_tax_policy="cash_dividend_20pct_stress"``
(``F12`` falls back to ``adjusted_fallback`` on raw ``open=0.0`` and is explicitly tagged).
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import date as _date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.stats import norm

from backtest.cnn_adapter.common import npz_fingerprint
from backtest.cnn_adapter.predictions import CnnPredictionAdapter
from backtest.cnn_adapter.runner import run_cnn_backtest
from backtest.cnn_adapter.target_strategy import CnnTargetOrderStrategy
from data.labels import rank_ic
from scripts.research import walkforward_eval as wfe
from scripts.research.neighborhood_validation import (
    DEFAULT_BENCHMARK,
    INITIAL_CAPITAL,
    fee_kwargs,
    load_index,
    slice_window,
)
from scripts.research.walkforward_b4060_pit import (
    ALL_FOLDS,
    DEFAULT_INDEX_DIR,
    DEFAULT_NEW_PARQUET,
    DEFAULT_RAW_MARKET_DIR,
    DEFAULT_STATUS_DB,
    _get_fold,
    _safe_slice,
)
from scripts.research.walkforward_folds import Fold, half_year_train_start
from scripts.research.walkforward_folds_v2 import FOLD_NAMES_V2

DEFAULT_PANEL_DIR = "D:/code/cnn_full_20260905/cnn/tmp/new_data_20261226/panel_cache"
DEFAULT_BASE_PREDS_DIR = "D:/code/cnn_full_20260905/cnn/logs/exp_fast_20261226/preds"
DEFAULT_OUT_ROOT = "logs/hparam_val_20261226"

WEIGHT_GRID: tuple[float, ...] = (0.0, 0.2, 0.3, 0.35, 0.4, 0.45, 0.5, 0.6, 0.7, 0.8, 1.0)
THRESHOLDS_MAIN: tuple[int, ...] = (1000, 1200)
TARGET_SIZE_GRID: tuple[int, ...] = (50, 80, 100, 120, 150)
EXIT_RANK_GRID: tuple[int, ...] = (600, 800, 900, 1000, 1100, 1200, 1400)
LIQ_AMT_GRID: tuple[float, ...] = (0.05, 0.08, 0.10, 0.12, 0.15)
LIQ_PRICE_GRID: tuple[float, ...] = (1.5, 2.0, 3.0, 5.0)
THR_SCALES: dict[str, tuple[int, ...]] = {
    "narrow": (990, 995, 998, 1000, 1002, 1005, 1010),
    "medium": (950, 975, 990, 1000, 1010, 1025, 1050),
    "wide": (700, 800, 900, 1000, 1100, 1200, 1300),
}
BLEND_TRANSFORMS: tuple[str, ...] = (
    "linear_rank",
    "raw_npz_avg",
    "pow_u_0.5",
    "pow_u_2.0",
    "pow_u_3.0",
    "pow_u_4.0",
    "signed_pow_0.5",
    "signed_pow_2.0",
    "rankit_gauss",
    "log_rank_geom",
    "exp_k5",
    "min_rank",
    "max_rank",
)

BASE_SEEDS: tuple[int, ...] = (42, 123, 2024)
ALT_SEEDS: tuple[int, ...] = (7, 99, 777)

BASE_XGB: dict[str, Any] = {
    "objective": "reg:squarederror",
    "eval_metric": "rmse",
    "tree_method": "hist",
    "device": "cuda",
    "max_bin": 128,
    "learning_rate": 0.05,
    "max_depth": 6,
    "subsample": 0.8,
    "colsample_bytree": 0.75,
    "reg_lambda": 15.0,
    "min_child_weight": 50.0,
}

# Stage 2 arm specifications (OAT around B4060_p10 baseline)
STAGE2_CORE_ARMS: dict[str, dict[str, Any]] = {
    "base": {"seeds": BASE_SEEDS, "num_round": 550, "es": 30, "label": "y10_rank", "max_bin": 128, "hy_months": 6},
    "seeds_alt": {"seeds": ALT_SEEDS, "num_round": 550, "es": 30, "label": "y10_rank", "max_bin": 128, "hy_months": 6},
    "depth_4": {"seeds": BASE_SEEDS, "num_round": 550, "es": 30, "label": "y10_rank", "max_bin": 128, "hy_months": 6, "max_depth": 4},
    "depth_5": {"seeds": BASE_SEEDS, "num_round": 550, "es": 30, "label": "y10_rank", "max_bin": 128, "hy_months": 6, "max_depth": 5},
    "depth_7": {"seeds": BASE_SEEDS, "num_round": 550, "es": 30, "label": "y10_rank", "max_bin": 128, "hy_months": 6, "max_depth": 7},
    "depth_8": {"seeds": BASE_SEEDS, "num_round": 550, "es": 30, "label": "y10_rank", "max_bin": 128, "hy_months": 6, "max_depth": 8},
    "lr_002": {"seeds": BASE_SEEDS, "num_round": 1100, "es": 50, "label": "y10_rank", "max_bin": 128, "hy_months": 6, "learning_rate": 0.02},
    "lr_010": {"seeds": BASE_SEEDS, "num_round": 350, "es": 20, "label": "y10_rank", "max_bin": 128, "hy_months": 6, "learning_rate": 0.10},
    "l2_5": {"seeds": BASE_SEEDS, "num_round": 550, "es": 30, "label": "y10_rank", "max_bin": 128, "hy_months": 6, "reg_lambda": 5.0},
    "l2_45": {"seeds": BASE_SEEDS, "num_round": 550, "es": 30, "label": "y10_rank", "max_bin": 128, "hy_months": 6, "reg_lambda": 45.0},
    "l2_100": {"seeds": BASE_SEEDS, "num_round": 550, "es": 30, "label": "y10_rank", "max_bin": 128, "hy_months": 6, "reg_lambda": 100.0},
    "mcw_20": {"seeds": BASE_SEEDS, "num_round": 550, "es": 30, "label": "y10_rank", "max_bin": 128, "hy_months": 6, "min_child_weight": 20.0},
    "mcw_150": {"seeds": BASE_SEEDS, "num_round": 550, "es": 30, "label": "y10_rank", "max_bin": 128, "hy_months": 6, "min_child_weight": 150.0},
    "mcw_300": {"seeds": BASE_SEEDS, "num_round": 550, "es": 30, "label": "y10_rank", "max_bin": 128, "hy_months": 6, "min_child_weight": 300.0},
    "sub06_col05": {"seeds": BASE_SEEDS, "num_round": 550, "es": 30, "label": "y10_rank", "max_bin": 128, "hy_months": 6, "subsample": 0.6, "colsample_bytree": 0.5},
    "sub10_col10": {"seeds": BASE_SEEDS, "num_round": 550, "es": 30, "label": "y10_rank", "max_bin": 128, "hy_months": 6, "subsample": 1.0, "colsample_bytree": 1.0},
    "bin_64": {"seeds": BASE_SEEDS, "num_round": 550, "es": 30, "label": "y10_rank", "max_bin": 64, "hy_months": 6},
    "bin_256": {"seeds": BASE_SEEDS, "num_round": 550, "es": 30, "label": "y10_rank", "max_bin": 256, "hy_months": 6},
    "label_y10_z3": {"seeds": BASE_SEEDS, "num_round": 550, "es": 30, "label": "y10_z3", "max_bin": 128, "hy_months": 6},
    "hy_3m": {"seeds": BASE_SEEDS, "num_round": 550, "es": 30, "label": "y10_rank", "max_bin": 128, "hy_months": 3, "hy_only": True},
    "hy_12m": {"seeds": BASE_SEEDS, "num_round": 550, "es": 30, "label": "y10_rank", "max_bin": 128, "hy_months": 12, "hy_only": True},
}
STAGE2_EXTRA_ARMS: dict[str, dict[str, Any]] = {
    "label_y5_rank": {"seeds": BASE_SEEDS, "num_round": 550, "es": 30, "label": "y5_rank", "max_bin": 128, "hy_months": 6},
    "label_y20_rank": {"seeds": BASE_SEEDS, "num_round": 550, "es": 30, "label": "y20_rank", "max_bin": 128, "hy_months": 6},
}
ALL_STAGE2_ARMS: dict[str, dict[str, Any]] = {**STAGE2_CORE_ARMS, **STAGE2_EXTRA_ARMS}


def _daily_rank_pct(
    values: np.ndarray,
    dates: np.ndarray,
    *,
    codes: np.ndarray | None = None,
    method: str = "average",
    code_desc: bool = False,
) -> np.ndarray:
    """Compute cross-sectional percentile rank in ``(0, 1]`` with explicit tie handling."""
    if method == "first":
        if codes is None:
            raise ValueError("codes required for method='first'")
        df = pd.DataFrame({"d": dates, "c": codes, "v": values})
        order_df = df.sort_values(["d", "c"], ascending=[True, not code_desc], kind="mergesort")
        r = order_df.groupby("d", sort=False)["v"].rank(pct=True, method="first")
        out = np.empty(len(values), dtype=np.float64)
        out[order_df.index.to_numpy()] = r.to_numpy(dtype=np.float64)
        return out
    df = pd.DataFrame({"d": dates, "v": values})
    return df.groupby("d", sort=False)["v"].rank(pct=True, method=method).to_numpy(dtype=np.float64)


def _daily_centered_rank(
    values: np.ndarray,
    dates: np.ndarray,
    *,
    codes: np.ndarray | None = None,
    method: str = "average",
    code_desc: bool = False,
) -> np.ndarray:
    return (_daily_rank_pct(values, dates, codes=codes, method=method, code_desc=code_desc) - 0.5).astype(np.float64)


def _daily_zscore(values: np.ndarray, dates: np.ndarray, *, clip: float | None = None) -> np.ndarray:
    df = pd.DataFrame({"d": dates, "v": np.asarray(values, dtype=np.float64)})
    g = df.groupby("d", sort=False)["v"]
    mu = g.transform("mean").to_numpy(dtype=np.float64)
    sd = g.transform("std").to_numpy(dtype=np.float64)
    z = np.where(np.isfinite(sd) & (sd > 1e-12), (df["v"].to_numpy(dtype=np.float64) - mu) / sd, 0.0)
    if clip is not None:
        z = np.clip(z, -clip, clip)
    return z


def _mean_ic(preds: np.ndarray, y: np.ndarray, dates: np.ndarray) -> float:
    ok = np.isfinite(preds) & np.isfinite(y)
    if not np.any(ok):
        return float("nan")
    df = pd.DataFrame({"d": dates[ok], "p": preds[ok], "y": y[ok]})
    ics = [rank_ic(g["p"].to_numpy(), g["y"].to_numpy()) for _, g in df.groupby("d", sort=False) if len(g) >= 20]
    return float(np.mean(ics)) if ics else float("nan")


def _blend_scores(
    e3_raw: np.ndarray,
    e6_raw: np.ndarray,
    dates: np.ndarray,
    codes: np.ndarray,
    *,
    w_exp: float = 0.40,
    tie_method: str = "average",
    code_desc: bool = False,
    transform: str = "linear_rank",
) -> np.ndarray:
    """Blend two model prediction vectors on the same ``(dates, codes)`` grid."""
    w_hy = 1.0 - w_exp
    if transform == "raw_npz_avg":
        return (w_exp * e3_raw + w_hy * e6_raw).astype(np.float64)
    if transform == "raw_direct":
        return (w_exp * e3_raw + w_hy * e6_raw).astype(np.float64)
    if transform == "raw_zscore":
        ze = _daily_zscore(e3_raw, dates)
        zh = _daily_zscore(e6_raw, dates)
        return _daily_centered_rank(w_exp * ze + w_hy * zh, dates) * 0.05

    ue = _daily_rank_pct(e3_raw, dates, codes=codes, method=tie_method, code_desc=code_desc)
    uh = _daily_rank_pct(e6_raw, dates, codes=codes, method=tie_method, code_desc=code_desc)
    re = ue - 0.5
    rh = uh - 0.5
    if transform == "linear_rank":
        comb = w_exp * re + w_hy * rh
    elif transform.startswith("pow_u_"):
        p = float(transform.split("_")[-1])
        comb = w_exp * (ue ** p) + w_hy * (uh ** p)
    elif transform.startswith("signed_pow_"):
        g = float(transform.split("_")[-1])
        comb = w_exp * (np.sign(re) * np.abs(re) ** g) + w_hy * (np.sign(rh) * np.abs(rh) ** g)
    elif transform == "rankit_gauss":
        ze = norm.ppf(np.clip(ue, 1e-5, 1.0 - 1e-5))
        zh = norm.ppf(np.clip(uh, 1e-5, 1.0 - 1e-5))
        comb = w_exp * ze + w_hy * zh
    elif transform == "log_rank_geom":
        comb = w_exp * np.log(np.clip(ue, 1e-6, 1.0)) + w_hy * np.log(np.clip(uh, 1e-6, 1.0))
    elif transform == "exp_k5":
        comb = w_exp * np.exp(5.0 * re) + w_hy * np.exp(5.0 * rh)
    elif transform == "min_rank":
        comb = np.minimum(ue, uh)
    elif transform == "max_rank":
        comb = np.maximum(ue, uh)
    else:
        raise ValueError(f"Unknown blend transform: {transform!r}")
    return _daily_centered_rank(comb, dates, codes=codes, method=tie_method, code_desc=code_desc) * 0.05


class _TieAwareTargetOrderStrategy(CnnTargetOrderStrategy):
    """Target strategy variant whose ``rank_map`` assigns ``average`` or ``min`` rank to ties."""

    def __init__(self, prediction_adapter: CnnPredictionAdapter, *, tie_mode: str = "average", **kwargs: Any) -> None:
        super().__init__(prediction_adapter, **kwargs)
        if tie_mode not in ("average", "min"):
            raise ValueError(f"Unsupported tie_mode: {tie_mode!r}")
        self._tie_mode = tie_mode

    def _sell_orders(self, account, rank_map: dict, exp_map: dict):
        if self._tie_mode in ("average", "min") and rank_map:
            # Re-rank values in descending order with tie handling matching pandas average/min.
            ordered = sorted(exp_map.items(), key=lambda kv: (-kv[1], kv[0]))
            adjusted: dict[str, float] = {}
            n = len(ordered)
            i = 0
            while i < n:
                j = i + 1
                val = ordered[i][1]
                while j < n and ordered[j][1] == val:
                    j += 1
                rank_val = float(i + 1) if self._tie_mode == "min" else 0.5 * ((i + 1) + j)
                for k in range(i, j):
                    adjusted[ordered[k][0]] = rank_val
                i = j
            rank_map = adjusted
        return super()._sell_orders(account, rank_map, exp_map)


def _make_tie_factory(tie_mode: str):
    def _factory(req):
        return _TieAwareTargetOrderStrategy(
            req.adapter,
            tie_mode=tie_mode,
            target_size=req.target_size,
            sell_buffer=req.sell_buffer,
            exit_on_nonpositive=req.exit_on_nonpositive,
            exit_threshold=req.exit_threshold,
            strong_buy_threshold=req.strong_buy_threshold,
            min_edge=req.min_edge,
            min_edge_tail_ratio=req.min_edge_tail_ratio,
            stop_half=req.stop_half,
            stop_full=req.stop_full,
            occupancy=req.occupancy,
            rank_universe_lookup=req.rank_universe_lookup,
            buy_eligible_lookup=req.buy_eligible_lookup,
            buy_budget_denominator=req.buy_budget_denominator,
        )

    return _factory


def _build_liq_lookup(
    dates_slice: np.ndarray,
    codes_slice: np.ndarray,
    amt_pct: np.ndarray,
    pr_val: np.ndarray,
    min_amt_pct: float,
    min_price: float,
):
    ok = (amt_pct >= min_amt_pct) & (pr_val >= min_price)
    allowed: dict[_date, set[str]] = {}
    for ds, c, flag in zip(dates_slice, codes_slice, ok):
        if flag:
            allowed.setdefault(ds, set()).add(c)
    af = {k: frozenset(v) for k, v in allowed.items()}

    def _lookup(day: _date) -> frozenset[str]:
        return af.get(day, frozenset())

    return _lookup


def _compact_metrics(r: dict, bench_cum: float, price_basis: str) -> dict[str, Any]:
    return {
        "total_return": float(r["total_return"]),
        "annual": float(r["annual"]),
        "bench_cum": float(bench_cum),
        "bench_ann": float(r["benchmark_declared_annual"]),
        "excess": float(r["excess"]),
        "sharpe": float(r["sharpe"]),
        "mdd": float(r["max_drawdown"]),
        "turnover": float(r["turnover"]),
        "stale": int(r.get("stale_mark_count", 0)),
        "price_basis": price_basis,
        "pass": bool(r["total_return"] >= 0.0 and r["excess"] > 0.0),
    }


def _summarize_across_folds(fold_map: dict[str, dict[str, Any]]) -> dict[str, Any]:
    v2 = [fold_map[f] for f in FOLD_NAMES_V2 if f in fold_map]
    if not v2:
        return {}
    out: dict[str, Any] = {
        "n_v2": len(v2),
        "pass_count": sum(1 for r in v2 if r["pass"]),
        "pass_pattern": "[" + "".join("P" if r["pass"] else "." for r in v2) + "]",
        "pos_exc_count": sum(1 for r in v2 if r["excess"] > 0.0),
        "med_ann": float(np.median([r["annual"] for r in v2])),
        "mean_ann": float(np.mean([r["annual"] for r in v2])),
        "med_exc": float(np.median([r["excess"] for r in v2])),
        "med_mdd": float(np.median([r["mdd"] for r in v2])),
        "max_mdd": float(np.max([r["mdd"] for r in v2])),
        "med_sharpe": float(np.median([r["sharpe"] for r in v2])),
        "total_stale": int(sum(r["stale"] for r in v2)),
    }
    if all("ic" in r and np.isfinite(r["ic"]) for r in v2):
        out["mean_ic"] = float(np.mean([r["ic"] for r in v2]))
    for extra in ("F11", "F12", "F13_POST", "OOD_1M"):
        if extra in fold_map:
            out[extra] = {
                "total_return": fold_map[extra]["total_return"],
                "annual": fold_map[extra]["annual"],
                "excess": fold_map[extra]["excess"],
                "mdd": fold_map[extra]["mdd"],
                "price_basis": fold_map[extra]["price_basis"],
                "pass": fold_map[extra]["pass"],
            }
    return out


class _FoldRunner:
    """Caches execution context, fallback flag, and prediction adapters inside one fold worker."""

    def __init__(
        self,
        fn: str,
        raw_dir: str,
        status_db: str,
        index_dir: str,
        fallback_parquet: str,
        tax_policy: str,
        probe_cache: dict[str, Any],
    ) -> None:
        self.fn = fn
        self.fold = _get_fold(fn, "expanding")
        self.raw_dir = raw_dir
        self.fallback_parquet = fallback_parquet
        self.idx_d, self.idx_c = load_index(index_dir, DEFAULT_BENCHMARK)
        days = np.unique(np.asarray(probe_cache["dates"]).astype("datetime64[D]"))
        self.days = days
        self.b_dec = wfe.benchmark_window(self.idx_d, self.idx_c, self.fold.test_start, self.fold.test_end)
        self.b_act = wfe.benchmark_window(self.idx_d, self.idx_c, str(days[0]), str(days[-1]))
        t0 = time.perf_counter()
        self.ctx = wfe.build_fold_execution_context(
            probe_cache,
            fold_name=fn,
            index_dates=self.idx_d,
            raw_market_dir=raw_dir,
            status_db=status_db,
            st_policy="roster",
            corporate_actions=True,
            dividend_tax_policy=tax_policy,
        )
        self.ctx_sec = time.perf_counter() - t0
        self.use_fallback: bool | None = None
        self.fallback_runs = 0
        self._adapters: dict[str, tuple[dict[str, Any], CnnPredictionAdapter, str]] = {}

    def _adapter_for(self, key: str, cache: dict[str, Any]) -> tuple[CnnPredictionAdapter, str]:
        if key not in self._adapters:
            fp = npz_fingerprint(cache)
            adapter = CnnPredictionAdapter(
                cache,
                model_name="cnn_transformer",
                checkpoint="unknown",
                bins_version="unknown",
                eval_script_version="unknown",
            )
            self._adapters[key] = (cache, adapter, fp)
        _, adapter, fp = self._adapters[key]
        return adapter, fp

    def drop_adapter(self, key: str) -> None:
        self._adapters.pop(key, None)

    def run(
        self,
        cache_key: str,
        cache: dict[str, Any],
        *,
        target_size: int = 100,
        exit_rank: int = 1000,
        buy_eligible_lookup=None,
        rank_universe_lookup=None,
        strategy_factory=None,
    ) -> dict[str, Any]:
        adapter, fp = self._adapter_for(cache_key, cache)
        avail = adapter.available_dates
        raw_cache_key = (str(self.raw_dir), avail[0] if avail else None, avail[-1] if avail else None)
        raw_records_cache = self.ctx._raw_records_cache.setdefault(raw_cache_key, {})
        params: dict[str, Any] = {
            "target_size": target_size,
            "sell_buffer": exit_rank - target_size,
            "buy_eligible_lookup": buy_eligible_lookup,
            "rank_universe_lookup": rank_universe_lookup,
        }
        if strategy_factory is not None:
            params["strategy_factory"] = strategy_factory

        pb = "raw"
        try:
            o = run_cnn_backtest(
                pred_cache=cache,
                parquet_path=self.fallback_parquet,
                mode="target",
                initial_capital=INITIAL_CAPITAL,
                **fee_kwargs("historical"),
                **params,
                execution_calendar=self.ctx.calendar,
                evaluation_end=self.ctx.evaluation_end,
                raw_market_path=self.raw_dir,
                verified_execution_states=self.ctx.states,
                corporate_action_provider=self.ctx.actions,
                corporate_action_tax_policy=getattr(self.ctx, "dividend_tax_policy", "pretax"),
                execution_config=self.ctx.execution_config,
                period_id=self.ctx.period_id,
                prediction_adapter=adapter,
                raw_records_cache=raw_records_cache,
                raw_bytes_cache=self.ctx._raw_bytes_cache,
                data_fingerprint=fp,
            )
        except ValueError as exc:
            if "valid range" not in str(exc):
                raise
            self.fallback_runs += 1
            pb = "adjusted_fallback"
            o = run_cnn_backtest(
                pred_cache=cache,
                parquet_path=self.fallback_parquet,
                mode="target",
                initial_capital=INITIAL_CAPITAL,
                **fee_kwargs("historical"),
                **params,
                prediction_adapter=adapter,
                data_fingerprint=fp,
            )
        self.use_fallback = self.fallback_runs > 0
        r = wfe._record(
            dict(o.account_evaluation),
            benchmark_declared=self.b_dec,
            benchmark_actual=self.b_act,
            periods=len(self.days) - 1,
            semantics=o.account_semantics,
            end_state=o.end_state,
            target_size=target_size,
            sell_buffer=exit_rank - target_size,
        )
        return _compact_metrics(r, float(self.b_dec["cumulative"]), pb)


def _stage1_fold_worker(args: tuple) -> tuple[str, dict[str, Any]]:
    (fn, panel_dir_s, base_preds_dir_s, raw_dir, status_db, index_dir, fallback_pq, tax_policy) = args
    t_fold = time.perf_counter()
    fold = _get_fold(fn, "expanding")
    panel_dir = Path(panel_dir_s)
    base_preds_dir = Path(base_preds_dir_s)
    meta = json.loads((panel_dir / "meta.json").read_text(encoding="utf-8"))

    e3_npz = np.load(base_preds_dir / "E3_pit_exp" / f"{fn}.npz", allow_pickle=True)
    e6_npz = np.load(base_preds_dir / "E6_pit_hy" / f"{fn}.npz", allow_pickle=True)
    c_e3, days = slice_window({k: e3_npz[k] for k in ("exp_ret", "true_ret", "dates", "codes")}, fold.test_start, fold.test_end)
    c_e6, _ = slice_window({k: e6_npz[k] for k in ("exp_ret", "true_ret", "dates", "codes")}, fold.test_start, fold.test_end)
    d_arr = np.asarray(c_e3["dates"]).astype("datetime64[D]")
    c_arr = np.asarray(c_e3["codes"]).astype(str)
    y_te = np.asarray(c_e3["true_ret"], dtype=np.float64)
    e3_raw = np.asarray(c_e3["exp_ret"], dtype=np.float64)
    e6_raw = np.asarray(c_e6["exp_ret"], dtype=np.float64)
    assert np.array_equal(d_arr, np.asarray(c_e6["dates"]).astype("datetime64[D]"))
    assert np.array_equal(c_arr, np.asarray(c_e6["codes"]).astype(str))

    # Load liquidity columns for this fold's window only
    dates_all = np.load(panel_dir / "dates.npy", mmap_mode="r")
    codes_all = np.load(panel_dir / "codes.npy", mmap_mode="r")
    x_ext_m = np.load(panel_dir / "X_extra.npy", mmap_mode="r")
    i_amt = meta["extra_cols"].index("cs_log_amt_20d")
    i_pr = meta["extra_cols"].index("log_raw_price")
    j0 = int(np.searchsorted(dates_all, np.datetime64(str(days[0]), "D"), side="left"))
    j1 = int(np.searchsorted(dates_all, np.datetime64(str(days[-1]), "D"), side="right"))
    panel_d = [_date.fromisoformat(s) for s in np.asarray(dates_all[j0:j1]).astype(str)]
    panel_c = np.asarray(codes_all[j0:j1]).astype(str)
    amt_pct = np.asarray(x_ext_m[j0:j1, i_amt], dtype=np.float64)
    pr_val = np.exp(np.asarray(x_ext_m[j0:j1, i_pr], dtype=np.float64))

    liq_cache: dict[tuple[float, float], Any] = {}

    def _get_liq(p: float, mp: float):
        k = (p, mp)
        if k not in liq_cache:
            liq_cache[k] = _build_liq_lookup(panel_d, panel_c, amt_pct, pr_val, p, mp)
        return liq_cache[k]

    def _make_cache(scores: np.ndarray) -> dict[str, Any]:
        return {"exp_ret": scores, "true_ret": y_te, "dates": c_e3["dates"], "codes": c_e3["codes"]}

    base_scores = _blend_scores(e3_raw, e6_raw, d_arr, c_arr, w_exp=0.40)
    base_cache = _make_cache(base_scores)
    runner = _FoldRunner(fn, raw_dir, status_db, index_dir, fallback_pq, tax_policy, base_cache)
    liq_base = _get_liq(0.10, 2.0)

    out: dict[str, Any] = {
        "ctx_sec": round(runner.ctx_sec, 2),
        "ties": {
            "e3": int(sum(len(g) - g["v"].nunique() for _, g in pd.DataFrame({"d": d_arr, "v": e3_raw}).groupby("d", sort=False))),
            "e6": int(sum(len(g) - g["v"].nunique() for _, g in pd.DataFrame({"d": d_arr, "v": e6_raw}).groupby("d", sort=False))),
            "b4060": int(sum(len(g) - g["v"].nunique() for _, g in pd.DataFrame({"d": d_arr, "v": base_scores}).groupby("d", sort=False))),
        },
        "weights": {},
        "ties_test": {},
        "filter_order": {},
        "transforms": {},
        "grid_ts_thr": {},
        "grid_liq": {},
        "thr_scales": {},
    }

    # 1. Weight sweep (also store baseline base_1000 / base_1200)
    for w in WEIGHT_GRID:
        wk = f"w{int(round(w * 100)):03d}"
        sc = base_scores if abs(w - 0.40) < 1e-9 else _blend_scores(e3_raw, e6_raw, d_arr, c_arr, w_exp=w)
        ck = "base" if abs(w - 0.40) < 1e-9 else wk
        cc = base_cache if ck == "base" else _make_cache(sc)
        ic_val = _mean_ic(sc, y_te, d_arr)
        for thr in THRESHOLDS_MAIN:
            res = runner.run(ck, cc, target_size=100, exit_rank=thr, buy_eligible_lookup=liq_base)
            res["ic"] = ic_val
            out["weights"][f"{wk}_t{thr}"] = res
        if ck != "base":
            runner.drop_adapter(ck)

    # 2a. Tie handling (blend-side & strategy-side)
    for tag, method, desc in (
        ("blend_avg", "average", False),
        ("blend_min", "min", False),
        ("blend_first_asc", "first", False),
        ("blend_first_desc", "first", True),
    ):
        if tag == "blend_avg":
            for thr in THRESHOLDS_MAIN:
                out["ties_test"][f"{tag}_t{thr}"] = dict(out["weights"][f"w040_t{thr}"])
            continue
        sc = _blend_scores(e3_raw, e6_raw, d_arr, c_arr, w_exp=0.40, tie_method=method, code_desc=desc)
        cc = _make_cache(sc)
        ic_val = _mean_ic(sc, y_te, d_arr)
        for thr in THRESHOLDS_MAIN:
            res = runner.run(f"tie_{tag}", cc, target_size=100, exit_rank=thr, buy_eligible_lookup=liq_base)
            res["ic"] = ic_val
            out["ties_test"][f"{tag}_t{thr}"] = res
        runner.drop_adapter(f"tie_{tag}")

    for s_mode in ("average", "min"):
        fac = _make_tie_factory(s_mode)
        for thr in THRESHOLDS_MAIN:
            res = runner.run("base", base_cache, target_size=100, exit_rank=thr,
                             buy_eligible_lookup=liq_base, strategy_factory=fac)
            res["ic"] = out["weights"][f"w040_t{thr}"]["ic"]
            out["ties_test"][f"strat_{s_mode}_t{thr}"] = res

    # 2b. Filter vs rank order
    for thr in THRESHOLDS_MAIN:
        out["filter_order"][f"buy_eligible_t{thr}"] = dict(out["weights"][f"w040_t{thr}"])
        res = runner.run("base", base_cache, target_size=100, exit_rank=thr, rank_universe_lookup=liq_base)
        res["ic"] = out["weights"][f"w040_t{thr}"]["ic"]
        out["filter_order"][f"rank_universe_t{thr}"] = res

    # 2c. Blend transforms
    for tr in BLEND_TRANSFORMS:
        if tr == "linear_rank":
            for thr in THRESHOLDS_MAIN:
                out["transforms"][f"{tr}_t{thr}"] = dict(out["weights"][f"w040_t{thr}"])
            continue
        sc = _blend_scores(e3_raw, e6_raw, d_arr, c_arr, w_exp=0.40, transform=tr)
        cc = _make_cache(sc)
        ic_val = _mean_ic(sc, y_te, d_arr)
        for thr in THRESHOLDS_MAIN:
            res = runner.run(f"tr_{tr}", cc, target_size=100, exit_rank=thr, buy_eligible_lookup=liq_base)
            res["ic"] = ic_val
            out["transforms"][f"{tr}_t{thr}"] = res
        runner.drop_adapter(f"tr_{tr}")

    # 3a. 2D plateau: target_size x exit_rank
    thr_result_cache: dict[int, dict[str, Any]] = {
        1000: dict(out["weights"]["w040_t1000"]),
        1200: dict(out["weights"]["w040_t1200"]),
    }
    for ts in TARGET_SIZE_GRID:
        for thr in EXIT_RANK_GRID:
            key = f"ts{ts}_t{thr}"
            if ts == 100 and thr in thr_result_cache:
                out["grid_ts_thr"][key] = dict(thr_result_cache[thr])
            else:
                res = runner.run("base", base_cache, target_size=ts, exit_rank=thr, buy_eligible_lookup=liq_base)
                out["grid_ts_thr"][key] = res
                if ts == 100:
                    thr_result_cache[thr] = dict(res)

    # 3b. 2D plateau: min_amt_pct x min_price
    for p in LIQ_AMT_GRID:
        for mp in LIQ_PRICE_GRID:
            key = f"p{int(round(p * 100)):02d}_mp{int(round(mp * 10)):02d}"
            if abs(p - 0.10) < 1e-9 and abs(mp - 2.0) < 1e-9:
                out["grid_liq"][key] = dict(thr_result_cache[1000])
            else:
                out["grid_liq"][key] = runner.run(
                    "base", base_cache, target_size=100, exit_rank=1000, buy_eligible_lookup=_get_liq(p, mp),
                )

    # 4. Multi-scale threshold grids
    all_scale_thrs = sorted({t for grid in THR_SCALES.values() for t in grid})
    for thr in all_scale_thrs:
        if thr not in thr_result_cache:
            thr_result_cache[thr] = runner.run(
                "base", base_cache, target_size=100, exit_rank=thr, buy_eligible_lookup=liq_base,
            )
    for sname, grid in THR_SCALES.items():
        out["thr_scales"][sname] = {str(t): dict(thr_result_cache[t]) for t in grid}

    out["total_sec"] = round(time.perf_counter() - t_fold, 2)
    out["fallback_runs"] = runner.fallback_runs
    out["price_basis"] = "adjusted_fallback" if runner.fallback_runs > 0 else "raw"
    return fn, out


def _compute_multiscale_stability(per_fold: dict[str, dict[str, Any]]) -> dict[str, Any]:
    report: dict[str, Any] = {}
    for sname, grid in THR_SCALES.items():
        fold_exc_rows: list[list[float]] = []
        c7_same: dict[str, bool] = {}
        c9_ranges: dict[str, float] = {}
        for fn in FOLD_NAMES_V2:
            if fn not in per_fold:
                continue
            pts = per_fold[fn]["thr_scales"][sname]
            exc_vals = [float(pts[str(t)]["excess"]) for t in grid]
            p_exc = float(pts["1000"]["excess"])
            c7_same[fn] = all((e > 0.0) == (p_exc > 0.0) for e in exc_vals)
            c9_ranges[fn] = float(max(exc_vals) - min(exc_vals))
            fold_exc_rows.append(exc_vals)
        loo_vals, meta = wfe._leave_one_out_spearman(fold_exc_rows, average_rank=True)
        c8_by_fold: dict[str, float | None] = {}
        undef_folds: list[str] = []
        valid_vals: list[float] = []
        for idx, fn in enumerate([f for f in FOLD_NAMES_V2 if f in per_fold]):
            val = loo_vals[idx]
            if math.isfinite(val):
                c8_by_fold[fn] = float(val)
                valid_vals.append(float(val))
            else:
                c8_by_fold[fn] = None
                undef_folds.append(fn)
        zero_var_folds = [
            fn for fn in FOLD_NAMES_V2
            if fn in per_fold and len({round(float(per_fold[fn]["thr_scales"][sname][str(t)]["excess"]), 12) for t in grid}) < 2
        ]
        report[sname] = {
            "grid": list(grid),
            "c7_pass_count": sum(1 for v in c7_same.values() if v),
            "c7_by_fold": c7_same,
            "c8_status": "undefined" if undef_folds else "defined",
            "c8_formal_mean": None if undef_folds else (float(np.mean(valid_vals)) if valid_vals else None),
            "c8_defined_fold_count": len(valid_vals),
            "c8_defined_fold_mean": float(np.mean(valid_vals)) if valid_vals else None,
            "c8_undefined_folds": undef_folds,
            "c8_zero_var_folds": zero_var_folds,
            "c8_by_fold": c8_by_fold,
            "c8_undefined_reasons": {
                FOLD_NAMES_V2[int(k)]: v for k, v in meta["undefined_reasons"].items()
            },
            "c9_ranges": c9_ranges,
            "c9_max_range": max(c9_ranges.values()) if c9_ranges else None,
            "c9_med_range": float(np.median(list(c9_ranges.values()))) if c9_ranges else None,
        }
    return report


def run_stage1(args: argparse.Namespace) -> Path:
    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    fallback_pq = args.fallback_parquet or str(out_root / "f12_slice.parquet")
    if not Path(fallback_pq).exists():
        fallback_pq = args.new_parquet
    print(f"[stage1] folds={len(args.folds)} workers={args.workers} fallback_pq={fallback_pq}", flush=True)
    tasks = [
        (fn, args.panel_dir, args.base_preds_dir, args.raw_market_dir,
         args.status_db, args.index_dir, fallback_pq, args.tax_policy)
        for fn in args.folds
    ]
    per_fold: dict[str, dict[str, Any]] = {}
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=min(args.workers, len(tasks))) as pool:
        futs = [pool.submit(_stage1_fold_worker, t) for t in tasks]
        for fut in as_completed(futs):
            fn, res = fut.result()
            per_fold[fn] = res
            b = res["weights"]["w040_t1000"]
            print(f"  [stage1:{fn}] {res['total_sec']:.1f}s (ctx={res['ctx_sec']:.1f}s) "
                  f"base={b['total_return']*100:+6.2f}% exc={b['excess']*100:+6.1f}pp "
                  f"ties(e3/e6/b)={res['ties']['e3']}/{res['ties']['e6']}/{res['ties']['b4060']} "
                  f"{res['price_basis']}", flush=True)

    out_path = out_root / "stage1_ranking_summary.json"
    if args.merge_existing and out_path.exists():
        existing = json.loads(out_path.read_text(encoding="utf-8"))
        merged_pf = dict(existing["per_fold"])
        merged_pf.update(per_fold)
        per_fold = merged_pf
        all_folds = list(existing["meta"]["folds"])
        for fn in args.folds:
            if fn not in all_folds:
                all_folds.append(fn)
    else:
        all_folds = args.folds
    sections: dict[str, dict[str, Any]] = {}
    for sec in ("weights", "ties_test", "filter_order", "transforms", "grid_ts_thr", "grid_liq"):
        keys = list(per_fold[all_folds[0]][sec].keys())
        sections[sec] = {
            k: _summarize_across_folds({fn: per_fold[fn][sec][k] for fn in all_folds if fn in per_fold})
            for k in keys
        }
    multiscale = _compute_multiscale_stability(per_fold)
    summary = {
        "meta": {
            "base_preds_dir": args.base_preds_dir,
            "panel_dir": args.panel_dir,
            "tax_policy": args.tax_policy,
            "fee_mode": "historical",
            "folds": all_folds,
            "elapsed_sec": round(time.perf_counter() - t0, 2),
            "fallback_parquet": fallback_pq,
            "note": (
                "Existing .npz stores rank-scaled predictions ((rank_pct-0.5)*0.05); "
                "true unranked raw_pred blend comparison is executed in Stage 2."
            ),
        },
        "sections": sections,
        "multiscale_stability": multiscale,
        "per_fold": per_fold,
    }
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[stage1] Saved {out_path} in {time.perf_counter()-t0:.1f}s", flush=True)
    return out_path


def _load_170_contiguous(panel_dir: Path, i0: int, i1: int, ok_mask: np.ndarray) -> np.ndarray:
    """Load contiguous ``[i0:i1]`` rows filtered by ``ok_mask`` into one float32 buffer."""
    n_keep = int(ok_mask.sum())
    buf = np.empty((n_keep, 170), dtype=np.float32)
    f71 = np.load(panel_dir / "X_f71.npy", mmap_mode="r")[i0:i1]
    ext = np.load(panel_dir / "X_extra.npy", mmap_mode="r")[i0:i1]
    pit = np.load(panel_dir / "X_pitfin.npy", mmap_mode="r")[i0:i1]
    if n_keep == i1 - i0:
        buf[:, :71] = f71
        buf[:, 71:135] = ext
        buf[:, 135:] = pit
    else:
        buf[:, :71] = f71[ok_mask]
        buf[:, 71:135] = ext[ok_mask]
        buf[:, 135:] = pit[ok_mask]
    return buf


def _make_label(y_raw: np.ndarray, dates_sub: np.ndarray, label_kind: str) -> np.ndarray:
    if label_kind.endswith("_rank"):
        return _daily_centered_rank(y_raw, dates_sub).astype(np.float32)
    if label_kind == "y10_z3":
        return _daily_zscore(y_raw, dates_sub, clip=3.0).astype(np.float32)
    raise ValueError(f"Unknown label_kind: {label_kind!r}")


def _fold_window(fn: str, proto: str, hy_months: int = 6) -> Fold:
    f = _get_fold(fn, "expanding")
    if proto == "expanding":
        return f
    return Fold(f.name, half_year_train_start(f.train_end, months=hy_months),
                f.train_end, f.val_start, f.val_end, f.test_start, f.test_end)


def _train_xgb_group(
    dtr: xgb.QuantileDMatrix,
    dva: xgb.QuantileDMatrix,
    dte: xgb.DMatrix,
    spec: dict[str, Any],
    *,
    save_each_seed_dir: Path | None = None,
    fn: str = "",
) -> tuple[np.ndarray, list[int], float]:
    t0 = time.perf_counter()
    params = dict(BASE_XGB)
    params["max_bin"] = int(spec["max_bin"])
    for k in ("max_depth", "learning_rate", "reg_lambda", "min_child_weight", "subsample", "colsample_bytree"):
        if k in spec:
            params[k] = spec[k]
    seeds = tuple(spec["seeds"])
    out = np.zeros(dte.num_row(), dtype=np.float64)
    iters: list[int] = []
    for seed in seeds:
        p = dict(params)
        p["seed"] = seed
        bst = xgb.train(
            p, dtr, num_boost_round=int(spec["num_round"]),
            evals=[(dva, "val")], early_stopping_rounds=int(spec["es"]), verbose_eval=False,
        )
        pred_s = bst.predict(dte, iteration_range=(0, bst.best_iteration + 1)).astype(np.float32)
        iters.append(int(bst.best_iteration))
        if save_each_seed_dir is not None:
            save_each_seed_dir.mkdir(parents=True, exist_ok=True)
            np.save(save_each_seed_dir / f"{fn}_s{seed}.npy", pred_s)
        out += pred_s.astype(np.float64)
        del bst
    return (out / len(seeds)).astype(np.float32), iters, round(time.perf_counter() - t0, 2)


def _slice_bounds(dates: np.ndarray, s: str, e: str, guard: int) -> tuple[int, int]:
    idx = _safe_slice(dates, s, e, guard)
    if len(idx) == 0:
        return 0, 0
    return int(idx[0]), int(idx[-1]) + 1


def _build_qdm_pair(
    panel_dir: Path,
    dates: np.ndarray,
    y_mmap: np.ndarray,
    fold: Fold,
    label_kind: str,
    max_bin: int,
    guard: int,
) -> tuple[xgb.QuantileDMatrix, xgb.QuantileDMatrix, np.ndarray, np.ndarray]:
    tr_i0, tr_i1 = _slice_bounds(dates, fold.train_start, fold.train_end, guard)
    va_i0, va_i1 = _slice_bounds(dates, fold.val_start, fold.val_end, guard)
    y_tr_all = np.asarray(y_mmap[tr_i0:tr_i1], dtype=np.float32)
    ok_tr = np.isfinite(y_tr_all)
    y_tr_lbl = _make_label(y_tr_all[ok_tr], dates[tr_i0:tr_i1][ok_tr], label_kind)
    x_tr = _load_170_contiguous(panel_dir, tr_i0, tr_i1, ok_tr)
    dtr = xgb.QuantileDMatrix(x_tr, label=y_tr_lbl, max_bin=max_bin)
    del x_tr, y_tr_all, y_tr_lbl
    gc.collect()

    y_va_all = np.asarray(y_mmap[va_i0:va_i1], dtype=np.float32)
    ok_va = np.isfinite(y_va_all)
    y_va_lbl = _make_label(y_va_all[ok_va], dates[va_i0:va_i1][ok_va], label_kind)
    x_va = _load_170_contiguous(panel_dir, va_i0, va_i1, ok_va)
    dva = xgb.QuantileDMatrix(x_va, label=y_va_lbl, ref=dtr, max_bin=max_bin)
    del x_va, y_va_all, y_va_lbl
    gc.collect()
    return dtr, dva, (dates[tr_i0:tr_i1][ok_tr]), (dates[va_i0:va_i1][ok_va])


def _label_meta(label_kind: str) -> tuple[str, int]:
    if label_kind.startswith("y5"):
        return "y5.npy", 6
    if label_kind.startswith("y20"):
        return "y20.npy", 21
    return "y10.npy", 11


def run_stage2_train(args: argparse.Namespace) -> Path:
    out_root = Path(args.out_root)
    raw_dir = out_root / "stage2_raw_preds"
    raw_dir.mkdir(parents=True, exist_ok=True)
    meta_path = out_root / "stage2_train_meta.json"
    train_meta: dict[str, Any] = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}

    panel_dir = Path(args.panel_dir)
    dates = np.load(panel_dir / "dates.npy")
    arm_names = args.arms if args.arms else list(STAGE2_CORE_ARMS.keys())
    unknown = [a for a in arm_names if a not in ALL_STAGE2_ARMS]
    if unknown:
        raise ValueError(f"Unknown Stage 2 arms: {unknown}")

    print(f"[stage2-train] folds={len(args.folds)} arms={len(arm_names)}: {arm_names}", flush=True)
    t_all = time.perf_counter()

    for fn in args.folds:
        # Determine which (proto, hy_months, y_file, max_bin) groups still need work on this fold
        needed: list[tuple[str, str, int, int]] = []
        for arm in arm_names:
            spec = ALL_STAGE2_ARMS[arm]
            protos = ("half_year",) if spec.get("hy_only") else ("expanding", "half_year")
            for proto in protos:
                hy_m = int(spec["hy_months"]) if proto == "half_year" else 0
                pred_file = raw_dir / arm / proto / f"{fn}.npy"
                seed_ok = True
                if arm == "base":
                    seed_ok = all((raw_dir / "base_seeds" / proto / f"{fn}_s{s}.npy").exists() for s in BASE_SEEDS)
                if not pred_file.exists() or not seed_ok:
                    needed.append((arm, proto, hy_m, int(spec["max_bin"])))
        if not needed:
            print(f"[stage2-train:{fn}] all requested arms already cached, skipping.", flush=True)
            continue

        t_fold = time.perf_counter()
        f_exp = _get_fold(fn, "expanding")
        i0 = int(np.searchsorted(dates, np.datetime64(f_exp.test_start, "D"), side="left"))
        i1 = int(np.searchsorted(dates, np.datetime64(f_exp.test_end, "D"), side="right"))
        te_ok = np.ones(i1 - i0, dtype=bool)
        x_te = _load_170_contiguous(panel_dir, i0, i1, te_ok)
        dte = xgb.DMatrix(x_te)
        del x_te
        gc.collect()

        # Group by (proto, hy_months, y_file, max_bin) to share QuantileDMatrix across arms!
        groups: dict[tuple[str, int, str, int], list[str]] = {}
        for arm, proto, hy_m, mbin in needed:
            y_file, _ = _label_meta(ALL_STAGE2_ARMS[arm]["label"])
            groups.setdefault((proto, hy_m, y_file, mbin), []).append(arm)

        fold_meta = train_meta.setdefault(fn, {})
        for (proto, hy_m, y_file, mbin), g_arms in sorted(groups.items()):
            # Sort so y10_rank runs before y10_z3 (shares QuantileDMatrix via set_label!)
            g_arms = sorted(g_arms, key=lambda a: (ALL_STAGE2_ARMS[a]["label"] != "y10_rank", a))
            fold_obj = _fold_window(fn, proto, hy_months=(hy_m or 6))
            y_mmap = np.load(panel_dir / y_file, mmap_mode="r")
            first_spec = ALL_STAGE2_ARMS[g_arms[0]]
            _, guard = _label_meta(first_spec["label"])
            cur_label = first_spec["label"]

            td = time.perf_counter()
            dtr, dva, tr_dates_ok, va_dates_ok = _build_qdm_pair(
                panel_dir, dates, y_mmap, fold_obj, cur_label, mbin, guard,
            )
            data_sec = round(time.perf_counter() - td, 2)
            print(f"  [{fn}] built QDM proto={proto} hy={hy_m} y={y_file} bin={mbin} "
                  f"in {data_sec:.1f}s for {len(g_arms)} arm(s): {g_arms}", flush=True)

            # Keep raw y slices only if multiple labels share this QDM
            labels_in_group = {ALL_STAGE2_ARMS[a]["label"] for a in g_arms}
            y_tr_raw = y_va_raw = None
            if len(labels_in_group) > 1:
                tr_i0, tr_i1 = _slice_bounds(dates, fold_obj.train_start, fold_obj.train_end, guard)
                va_i0, va_i1 = _slice_bounds(dates, fold_obj.val_start, fold_obj.val_end, guard)
                yt = np.asarray(y_mmap[tr_i0:tr_i1], dtype=np.float32)
                yv = np.asarray(y_mmap[va_i0:va_i1], dtype=np.float32)
                y_tr_raw = yt[np.isfinite(yt)]
                y_va_raw = yv[np.isfinite(yv)]

            for arm in g_arms:
                spec = ALL_STAGE2_ARMS[arm]
                if spec["label"] != cur_label:
                    assert y_tr_raw is not None and y_va_raw is not None
                    cur_label = spec["label"]
                    dtr.set_label(_make_label(y_tr_raw, tr_dates_ok, cur_label))
                    dva.set_label(_make_label(y_va_raw, va_dates_ok, cur_label))
                save_seeds = (raw_dir / "base_seeds" / proto) if arm == "base" else None
                pred, iters, fit_sec = _train_xgb_group(
                    dtr, dva, dte, spec, save_each_seed_dir=save_seeds, fn=fn,
                )
                out_p = raw_dir / arm / proto / f"{fn}.npy"
                out_p.parent.mkdir(parents=True, exist_ok=True)
                np.save(out_p, pred)
                fold_meta.setdefault(arm, {})[proto] = {
                    "iters": iters,
                    "fit_sec": fit_sec,
                    "data_sec_shared": data_sec,
                    "n_unique": int(np.unique(pred).size),
                    "n_rows": int(pred.size),
                }
                print(f"    [{fn}] {arm:14s} {proto:9s} iters={iters} fit={fit_sec:.1f}s "
                      f"uniq={np.unique(pred).size:,}/{pred.size:,}", flush=True)

            del dtr, dva, tr_dates_ok, va_dates_ok, y_tr_raw, y_va_raw
            gc.collect()
            meta_path.write_text(json.dumps(train_meta, indent=2), encoding="utf-8")

        del dte
        gc.collect()
        print(f"  [stage2-train:{fn}] fold done in {time.perf_counter()-t_fold:.1f}s", flush=True)

    print(f"[stage2-train] ALL done in {time.perf_counter()-t_all:.1f}s", flush=True)
    return meta_path


def _stage2_bt_worker(args: tuple) -> tuple[str, dict[str, Any]]:
    (fn, panel_dir_s, raw_preds_dir_s, raw_dir, status_db, index_dir, fallback_pq, tax_policy, arm_names, skip_base_diag) = args
    t_fold = time.perf_counter()
    fold = _get_fold(fn, "expanding")
    panel_dir = Path(panel_dir_s)
    raw_preds_dir = Path(raw_preds_dir_s)
    meta = json.loads((panel_dir / "meta.json").read_text(encoding="utf-8"))
    dates_all = np.load(panel_dir / "dates.npy", mmap_mode="r")
    codes_all = np.load(panel_dir / "codes.npy", mmap_mode="r")
    x_ext_m = np.load(panel_dir / "X_extra.npy", mmap_mode="r")
    y10_m = np.load(panel_dir / "y10.npy", mmap_mode="r")

    i0 = int(np.searchsorted(dates_all, np.datetime64(fold.test_start, "D"), side="left"))
    i1 = int(np.searchsorted(dates_all, np.datetime64(fold.test_end, "D"), side="right"))
    d_arr = np.asarray(dates_all[i0:i1]).astype("datetime64[D]")
    c_arr = np.asarray(codes_all[i0:i1]).astype(str)
    y_te = np.asarray(y10_m[i0:i1], dtype=np.float64)
    d_us = d_arr.astype("datetime64[us]")
    i_amt = meta["extra_cols"].index("cs_log_amt_20d")
    i_pr = meta["extra_cols"].index("log_raw_price")
    panel_d = [_date.fromisoformat(s) for s in d_arr.astype(str)]
    amt_pct = np.asarray(x_ext_m[i0:i1, i_amt], dtype=np.float64)
    pr_val = np.exp(np.asarray(x_ext_m[i0:i1, i_pr], dtype=np.float64))
    liq_base = _build_liq_lookup(panel_d, c_arr, amt_pct, pr_val, 0.10, 2.0)

    def _make_cache(scores: np.ndarray) -> dict[str, Any]:
        return {"exp_ret": scores, "true_ret": y_te, "dates": d_us, "codes": c_arr}

    # Build evaluation items: list of (label, e3_raw, e6_raw, transform)
    items: list[tuple[str, np.ndarray, np.ndarray, str]] = []
    base_e3_p = raw_preds_dir / "base" / "expanding" / f"{fn}.npy"
    base_e6_p = raw_preds_dir / "base" / "half_year" / f"{fn}.npy"
    base_e3 = np.load(base_e3_p).astype(np.float64) if base_e3_p.exists() else None
    base_e6 = np.load(base_e6_p).astype(np.float64) if base_e6_p.exists() else None

    for arm in arm_names:
        spec = ALL_STAGE2_ARMS[arm]
        if spec.get("hy_only"):
            e3 = base_e3
            p6 = raw_preds_dir / arm / "half_year" / f"{fn}.npy"
            e6 = np.load(p6).astype(np.float64) if p6.exists() else None
        else:
            p3 = raw_preds_dir / arm / "expanding" / f"{fn}.npy"
            p6 = raw_preds_dir / arm / "half_year" / f"{fn}.npy"
            e3 = np.load(p3).astype(np.float64) if p3.exists() else None
            e6 = np.load(p6).astype(np.float64) if p6.exists() else None
        if e3 is not None and e6 is not None:
            items.append((arm, e3, e6, "linear_rank"))

    # Extra diagnostics from base: raw vs rank blend, E3-only, E6-only, individual seeds
    if not skip_base_diag and base_e3 is not None and base_e6 is not None:
        items.append(("base_raw_direct", base_e3, base_e6, "raw_direct"))
        items.append(("base_raw_zscore", base_e3, base_e6, "raw_zscore"))
        items.append(("base_e3_only", base_e3, base_e3, "linear_rank"))
        items.append(("base_e6_only", base_e6, base_e6, "linear_rank"))
        for seed in BASE_SEEDS:
            ps3 = raw_preds_dir / "base_seeds" / "expanding" / f"{fn}_s{seed}.npy"
            ps6 = raw_preds_dir / "base_seeds" / "half_year" / f"{fn}_s{seed}.npy"
            if ps3.exists() and ps6.exists():
                items.append((f"seed_{seed}", np.load(ps3).astype(np.float64), np.load(ps6).astype(np.float64), "linear_rank"))

    assert items, f"No Stage 2 preds found for {fn}"
    first_sc = _blend_scores(items[0][1], items[0][2], d_arr, c_arr, w_exp=0.40, transform=items[0][3])
    runner = _FoldRunner(fn, raw_dir, status_db, index_dir, fallback_pq, tax_policy, _make_cache(first_sc))

    out: dict[str, Any] = {"arms": {}, "ctx_sec": round(runner.ctx_sec, 2)}
    for label, e3, e6, tr in items:
        sc = first_sc if (label == items[0][0]) else _blend_scores(e3, e6, d_arr, c_arr, w_exp=0.40, transform=tr)
        cc = _make_cache(sc)
        ic_val = _mean_ic(sc, y_te, d_arr)
        for thr in THRESHOLDS_MAIN:
            res = runner.run(label, cc, target_size=100, exit_rank=thr, buy_eligible_lookup=liq_base)
            res["ic"] = ic_val
            out["arms"][f"{label}_t{thr}"] = res
        runner.drop_adapter(label)
    out["total_sec"] = round(time.perf_counter() - t_fold, 2)
    out["fallback_runs"] = runner.fallback_runs
    out["price_basis"] = "adjusted_fallback" if runner.fallback_runs > 0 else "raw"
    return fn, out


def run_stage2_bt(args: argparse.Namespace) -> Path:
    out_root = Path(args.out_root)
    raw_preds_dir = out_root / "stage2_raw_preds"
    fallback_pq = args.fallback_parquet or str(out_root / "f12_slice.parquet")
    if not Path(fallback_pq).exists():
        fallback_pq = args.new_parquet
    arm_names = args.arms if args.arms else list(ALL_STAGE2_ARMS.keys())
    tasks = [
        (fn, args.panel_dir, str(raw_preds_dir), args.raw_market_dir,
         args.status_db, args.index_dir, fallback_pq, args.tax_policy, arm_names, args.skip_base_diag)
        for fn in args.folds
    ]
    per_fold: dict[str, dict[str, Any]] = {}
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=min(args.workers, len(tasks))) as pool:
        futs = [pool.submit(_stage2_bt_worker, t) for t in tasks]
        for fut in as_completed(futs):
            fn, res = fut.result()
            per_fold[fn] = res
            bt = res["arms"].get("base_t1000")
            bt_s = f"base={bt['total_return']*100:+6.2f}%" if bt else ""
            print(f"  [stage2-bt:{fn}] {res['total_sec']:.1f}s ({len(res['arms'])} runs) {bt_s} {res['price_basis']}", flush=True)

    out_path = out_root / "stage2_training_summary.json"
    if args.merge_existing and out_path.exists():
        existing = json.loads(out_path.read_text(encoding="utf-8"))
        merged_pf = dict(existing["per_fold"])
        for fn, res in per_fold.items():
            if fn in merged_pf:
                merged_arms = dict(merged_pf[fn]["arms"])
                merged_arms.update(res["arms"])
                merged_pf[fn] = {
                    **merged_pf[fn],
                    "arms": merged_arms,
                    "fallback_runs": int(merged_pf[fn].get("fallback_runs", 0)) + int(res.get("fallback_runs", 0)),
                }
            else:
                merged_pf[fn] = res
        per_fold = merged_pf
        all_folds = list(existing["meta"]["folds"])
        for fn in args.folds:
            if fn not in all_folds:
                all_folds.append(fn)
    else:
        all_folds = args.folds

    all_keys = sorted({k for fn in per_fold for k in per_fold[fn]["arms"]})
    summary_arms = {
        k: _summarize_across_folds({fn: per_fold[fn]["arms"][k] for fn in all_folds if fn in per_fold and k in per_fold[fn]["arms"]})
        for k in all_keys
    }
    meta_path = out_root / "stage2_train_meta.json"
    train_meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    out_obj = {
        "meta": {
            "panel_dir": args.panel_dir,
            "tax_policy": args.tax_policy,
            "fee_mode": "historical",
            "folds": all_folds,
            "elapsed_sec": round(time.perf_counter() - t0, 2),
            "fallback_parquet": fallback_pq,
            "base_xgb": BASE_XGB,
        },
        "arms": summary_arms,
        "train_meta": train_meta,
        "per_fold": per_fold,
    }
    out_path.write_text(json.dumps(out_obj, indent=2), encoding="utf-8")
    print(f"[stage2-bt] Saved {out_path} in {time.perf_counter()-t0:.1f}s", flush=True)
    return out_path


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="B4060_p10 hyperparameter robustness validation")
    p.add_argument("--stage", choices=("stage1", "stage2-train", "stage2-bt"), required=True)
    p.add_argument("--panel-dir", default=DEFAULT_PANEL_DIR)
    p.add_argument("--base-preds-dir", default=DEFAULT_BASE_PREDS_DIR)
    p.add_argument("--out-root", default=DEFAULT_OUT_ROOT)
    p.add_argument("--status-db", default=DEFAULT_STATUS_DB)
    p.add_argument("--raw-market-dir", default=DEFAULT_RAW_MARKET_DIR)
    p.add_argument("--index-dir", default=DEFAULT_INDEX_DIR)
    p.add_argument("--new-parquet", default=DEFAULT_NEW_PARQUET)
    p.add_argument("--fallback-parquet", default=None)
    p.add_argument("--tax-policy", choices=("pretax", "cash_dividend_20pct_stress"),
                   default="cash_dividend_20pct_stress")
    p.add_argument("--folds", nargs="+", default=ALL_FOLDS)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--arms", nargs="+", default=None, help="Subset of Stage 2 arms")
    p.add_argument("--merge-existing", action="store_true", help="Merge re-run folds/arms into existing summary JSON")
    p.add_argument("--skip-base-diag", action="store_true", help="Skip base raw/seed diagnostics in stage2-bt")
    args = p.parse_args(argv)

    if args.stage == "stage1":
        run_stage1(args)
    elif args.stage == "stage2-train":
        run_stage2_train(args)
    else:
        run_stage2_bt(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
