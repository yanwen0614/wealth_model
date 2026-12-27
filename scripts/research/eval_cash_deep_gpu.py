"""GPU deep-model & deep-sequence evaluation for B4060_robust cash timing.

Tests whether deeper GPU XGBoost, tabular ResMLP, deep sequence architectures
(GRU, multi-scale causal TCN/1D-CNN, causal Transformer), or multi-task
auxiliary losses (predicting ``cash_rank_t`` jointly with ``1[y_top100<0]`` or
``1[y_p10ew<0]``) genuinely beat the shallow CPU ``cash_rank_style_xgb5``
baseline (``max_depth=2, n_estimators=60``, 5 seeds) on ``P_style_idx`` (46 cols)
and ``P_ALL_5`` (81 cols).

Design & anti-leakage guarantees:
  - Strictly walkforward across ``F1..F10 + F11 + F12 + F13_POST + OOD_1M``;
    training pool is ``date <= val_end`` purged by ``guard=11`` trading days.
  - 5-block purged chronological cross-fitting (``guard=11`` embargo on BOTH
    edges of each validation block) paired 1:1 with the 5 ensemble seeds:
      * Every fold era (including recent regimes) trains 4/5 seeds.
      * Feature median / z-score stats fit strictly on ``train_idx[b]``.
      * Early stopping monitors purged ``val_idx[b]`` loss.
      * Concatenated held-out ``val_idx[b]`` predictions yield leak-free,
        regime-balanced OOS quantiles ``q20/q40/q60/q80/q90`` for exposure sizing.
  - Sequence windows ``[t-L+1..t]`` are strictly causal (``<= t``).
  - Reuses saved 10-seed ``B4060_robust`` (``exp_fix100 + hy_fix60``) predictions
    for zero-retrain ``Top10`` return evaluation and real ``backtest-core``
    14-window evaluations across 4 grids (``w40/w50 x t1000/t1200``) and 3
    smooth exposure ladders (``q60->q90->0%``, ``q20->q90->50%``, ``q20->q90->0%``).

Writes strictly under ``logs/cash_deep_gpu_20261227/``. Does NOT touch
``config/defaults.py``, ``train.py``, or ``backtest/cnn_adapter/``.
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
import torch
import torch.nn as nn
import torch.nn.functional as F
import xgboost as xgb
from scipy.stats import spearmanr
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

from scripts.research import walkforward_eval as wfe
from scripts.research.eval_cash_policy_b4060 import _run_arm_on_fold
from scripts.research.eval_cash_policy_tier2e import FEATURE_SETS
from scripts.research.eval_robust_soft_floor import _make_ramp_map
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
    SEEDS_10,
    TAX_POLICY,
    _blend_rank_score,
    _build_liq_map,
    _load_seed_preds,
)
from scripts.research.walkforward_folds_v2 import FOLD_NAMES_V2

DEFAULT_TIER2E_PANEL = "D:/code/cnn_full_20260905/cnn/logs/research_cache_20261226/tier2e_panel.parquet"
DEFAULT_TIER2E_PREDS = "D:/code/cnn_full_20260905/cnn/logs/research_cache_20261226/tier2e_preds.json"
DEFAULT_ROBUST_ROOT = "D:/code/cnn_full_20260905/cnn/logs/b4060_robust_20261226"
DEFAULT_PANEL_DIR = "D:/code/cnn_full_20260905/cnn/tmp/new_data_20261226/panel_cache"
DEFAULT_OUT_DIR = "logs/cash_deep_gpu_20261227"

GUARD_DAYS = 11
SEEDS_5: tuple[int, ...] = (42, 123, 2024, 7, 99)
EVAL_FOLDS: tuple[str, ...] = tuple(f for f in ALL_FOLDS if f != "OOD_1M")
FEATURE_SET_NAMES: tuple[str, ...] = ("P_style_idx", "P_ALL_5")
HUBER_DELTA = 0.15
AUX_WEIGHT = 0.25
CLIP_Z = 8.0
QUANTILES = (20, 40, 60, 80, 90)
GRIDS: tuple[tuple[str, float, int], ...] = (
    ("w40_t1000", 0.40, 1000),
    ("w40_t1200", 0.40, 1200),
    ("w50_t1000", 0.50, 1000),
    ("w50_t1200", 0.50, 1200),
)
LADDERS: tuple[tuple[str, str, str, float], ...] = (
    ("q60_q90_f00", "q60", "q90", 0.00),
    ("q20_q90_f50", "q20", "q90", 0.50),
    ("q20_q90_f00", "q20", "q90", 0.00),
)


# ---------------------------------------------------------------------------
# Model registry
# ---------------------------------------------------------------------------
MODEL_SPECS: list[dict[str, Any]] = [
    # 1. GPU XGBoost mirror of Tier 2E CPU baseline + d2 grid completion
    {"name": "xgb_d2_gpu_fix60", "family": "xgb_base", "kind": "xgb", "depth": 2, "lr": 0.05, "mcw": 20.0, "reg_lambda": 20.0, "subsample": 0.8, "colsample": 0.7, "n_est": 60, "es": None},
    {"name": "xgb_d2_s_fix100", "family": "xgb_deep", "kind": "xgb", "depth": 2, "lr": 0.04, "mcw": 20.0, "reg_lambda": 20.0, "subsample": 0.8, "colsample": 0.6, "n_est": 100, "es": None},
    {"name": "xgb_d2_s_es", "family": "xgb_deep", "kind": "xgb", "depth": 2, "lr": 0.04, "mcw": 20.0, "reg_lambda": 20.0, "subsample": 0.8, "colsample": 0.6, "n_est": 250, "es": 25},
    # 2. Deeper regularized GPU XGBoost: d3..d8 (fixed 60, fixed 100, purged ES)
    {"name": "xgb_d3_fix60", "family": "xgb_deep", "kind": "xgb", "depth": 3, "lr": 0.04, "mcw": 25.0, "reg_lambda": 30.0, "subsample": 0.8, "colsample": 0.6, "n_est": 60, "es": None},
    {"name": "xgb_d3_fix100", "family": "xgb_deep", "kind": "xgb", "depth": 3, "lr": 0.04, "mcw": 25.0, "reg_lambda": 30.0, "subsample": 0.8, "colsample": 0.6, "n_est": 100, "es": None},
    {"name": "xgb_d3_es", "family": "xgb_deep", "kind": "xgb", "depth": 3, "lr": 0.04, "mcw": 25.0, "reg_lambda": 30.0, "subsample": 0.8, "colsample": 0.6, "n_est": 250, "es": 25},
    {"name": "xgb_d4_fix60", "family": "xgb_deep", "kind": "xgb", "depth": 4, "lr": 0.04, "mcw": 30.0, "reg_lambda": 40.0, "subsample": 0.8, "colsample": 0.6, "n_est": 60, "es": None},
    {"name": "xgb_d4_fix100", "family": "xgb_deep", "kind": "xgb", "depth": 4, "lr": 0.04, "mcw": 30.0, "reg_lambda": 40.0, "subsample": 0.8, "colsample": 0.6, "n_est": 100, "es": None},
    {"name": "xgb_d4_es", "family": "xgb_deep", "kind": "xgb", "depth": 4, "lr": 0.04, "mcw": 30.0, "reg_lambda": 40.0, "subsample": 0.8, "colsample": 0.6, "n_est": 250, "es": 25},
    {"name": "xgb_d5_fix60", "family": "xgb_deep", "kind": "xgb", "depth": 5, "lr": 0.04, "mcw": 35.0, "reg_lambda": 50.0, "subsample": 0.8, "colsample": 0.6, "n_est": 60, "es": None},
    {"name": "xgb_d5_fix100", "family": "xgb_deep", "kind": "xgb", "depth": 5, "lr": 0.04, "mcw": 35.0, "reg_lambda": 50.0, "subsample": 0.8, "colsample": 0.6, "n_est": 100, "es": None},
    {"name": "xgb_d5_es", "family": "xgb_deep", "kind": "xgb", "depth": 5, "lr": 0.04, "mcw": 35.0, "reg_lambda": 50.0, "subsample": 0.8, "colsample": 0.6, "n_est": 250, "es": 25},
    {"name": "xgb_d6_fix60", "family": "xgb_deep", "kind": "xgb", "depth": 6, "lr": 0.04, "mcw": 40.0, "reg_lambda": 60.0, "subsample": 0.8, "colsample": 0.6, "n_est": 60, "es": None},
    {"name": "xgb_d6_fix100", "family": "xgb_deep", "kind": "xgb", "depth": 6, "lr": 0.04, "mcw": 40.0, "reg_lambda": 60.0, "subsample": 0.8, "colsample": 0.6, "n_est": 100, "es": None},
    {"name": "xgb_d6_es", "family": "xgb_deep", "kind": "xgb", "depth": 6, "lr": 0.04, "mcw": 40.0, "reg_lambda": 60.0, "subsample": 0.8, "colsample": 0.6, "n_est": 250, "es": 25},
    {"name": "xgb_d8_fix60", "family": "xgb_deep", "kind": "xgb", "depth": 8, "lr": 0.04, "mcw": 50.0, "reg_lambda": 80.0, "subsample": 0.8, "colsample": 0.6, "n_est": 60, "es": None},
    {"name": "xgb_d8_fix100", "family": "xgb_deep", "kind": "xgb", "depth": 8, "lr": 0.04, "mcw": 50.0, "reg_lambda": 80.0, "subsample": 0.8, "colsample": 0.6, "n_est": 100, "es": None},
    {"name": "xgb_d8_es", "family": "xgb_deep", "kind": "xgb", "depth": 8, "lr": 0.04, "mcw": 50.0, "reg_lambda": 80.0, "subsample": 0.8, "colsample": 0.6, "n_est": 250, "es": 25},
    # 2b. Default-regularization GPU XGBoost control: reg_lambda=1, mcw=1, sub=1, col=1
    *[
        {
            "name": f"xgb_d{d}_def_{tag}",
            "family": "xgb_def",
            "kind": "xgb",
            "depth": d,
            "lr": 0.05,
            "mcw": 1.0,
            "reg_lambda": 1.0,
            "subsample": 1.0,
            "colsample": 1.0,
            "n_est": n_est,
            "es": es,
        }
        for d in (2, 3, 4, 5, 6, 8)
        for tag, n_est, es in (("fix60", 60, None), ("fix100", 100, None), ("es", 250, 25))
    ],
    # 2c. Leaf-wise lossguide GPU XGBoost: max_leaves in {16, 32} x mcw in {20, 40}
    *[
        {
            "name": f"xgb_lg_l{lv}_m{mcw}_{tag}",
            "family": "xgb_lg",
            "kind": "xgb",
            "grow_policy": "lossguide",
            "depth": 0,
            "max_leaves": lv,
            "lr": 0.04,
            "mcw": float(mcw),
            "reg_lambda": 40.0,
            "subsample": 0.8,
            "colsample": 0.6,
            "n_est": n_est,
            "es": es,
        }
        for lv in (16, 32)
        for mcw in (20, 40)
        for tag, n_est, es in (("fix60", 60, None), ("es", 250, 25))
    ],
    # 3. Tabular PyTorch ResMLP
    {"name": "resmlp_2b_h64_huber", "family": "resmlp", "kind": "torch", "arch": "resmlp", "seq_len": 1, "blocks": 2, "hidden": 64, "drop": 0.40, "wd": 1e-2, "lr": 1e-3, "loss": "huber", "aux": None},
    {"name": "resmlp_3b_h64_mse", "family": "resmlp", "kind": "torch", "arch": "resmlp", "seq_len": 1, "blocks": 3, "hidden": 64, "drop": 0.40, "wd": 1e-2, "lr": 1e-3, "loss": "mse", "aux": None},
    {"name": "resmlp_3b_h128_huber", "family": "resmlp", "kind": "torch", "arch": "resmlp", "seq_len": 1, "blocks": 3, "hidden": 128, "drop": 0.50, "wd": 2e-2, "lr": 8e-4, "loss": "huber", "aux": None},
    # 4. Deep sequence PyTorch models (strictly causal <= t)
    {"name": "gru_l20_1l_h32", "family": "gru", "kind": "torch", "arch": "gru", "seq_len": 20, "layers": 1, "hidden": 32, "in_drop": 0.20, "drop": 0.40, "wd": 1e-2, "lr": 1e-3, "loss": "huber", "aux": None},
    {"name": "gru_l20_2l_h64", "family": "gru", "kind": "torch", "arch": "gru", "seq_len": 20, "layers": 2, "hidden": 64, "in_drop": 0.20, "drop": 0.40, "wd": 2e-2, "lr": 8e-4, "loss": "huber", "aux": None},
    {"name": "gru_l60_1l_h32", "family": "gru", "kind": "torch", "arch": "gru", "seq_len": 60, "layers": 1, "hidden": 32, "in_drop": 0.20, "drop": 0.40, "wd": 1e-2, "lr": 1e-3, "loss": "huber", "aux": None},
    {"name": "gru_l60_2l_h64", "family": "gru", "kind": "torch", "arch": "gru", "seq_len": 60, "layers": 2, "hidden": 64, "in_drop": 0.20, "drop": 0.40, "wd": 2e-2, "lr": 8e-4, "loss": "huber", "aux": None},
    {"name": "tcn_l20_c32", "family": "tcn", "kind": "torch", "arch": "tcn", "seq_len": 20, "channels": 32, "drop": 0.40, "wd": 1e-2, "lr": 1e-3, "loss": "huber", "aux": None},
    {"name": "tcn_l60_c32", "family": "tcn", "kind": "torch", "arch": "tcn", "seq_len": 60, "channels": 32, "drop": 0.40, "wd": 1e-2, "lr": 1e-3, "loss": "huber", "aux": None},
    {"name": "tcn_l60_c64", "family": "tcn", "kind": "torch", "arch": "tcn", "seq_len": 60, "channels": 64, "drop": 0.50, "wd": 2e-2, "lr": 8e-4, "loss": "huber", "aux": None},
    {"name": "tf_l20_d32", "family": "transformer", "kind": "torch", "arch": "transformer", "seq_len": 20, "d_model": 32, "nhead": 4, "layers": 2, "ffn": 64, "drop": 0.35, "wd": 1e-2, "lr": 1e-3, "loss": "huber", "aux": None},
    {"name": "tf_l60_d32", "family": "transformer", "kind": "torch", "arch": "transformer", "seq_len": 60, "d_model": 32, "nhead": 4, "layers": 2, "ffn": 64, "drop": 0.35, "wd": 1e-2, "lr": 1e-3, "loss": "huber", "aux": None},
    {"name": "tf_l60_d64", "family": "transformer", "kind": "torch", "arch": "transformer", "seq_len": 60, "d_model": 64, "nhead": 4, "layers": 2, "ffn": 128, "drop": 0.45, "wd": 2e-2, "lr": 8e-4, "loss": "huber", "aux": None},
    # 5. Multi-task auxiliary loss: (cash_rank_t, 1[y_top100_10d < 0] or 1[y_p10ew_10d < 0])
    {"name": "resmlp_mt_t100", "family": "multitask", "kind": "torch", "arch": "resmlp", "seq_len": 1, "blocks": 2, "hidden": 64, "drop": 0.40, "wd": 1e-2, "lr": 1e-3, "loss": "huber", "aux": "t100_neg"},
    {"name": "resmlp_mt_p10", "family": "multitask", "kind": "torch", "arch": "resmlp", "seq_len": 1, "blocks": 2, "hidden": 64, "drop": 0.40, "wd": 1e-2, "lr": 1e-3, "loss": "huber", "aux": "p10_neg"},
    {"name": "gru_l20_mt_t100", "family": "multitask", "kind": "torch", "arch": "gru", "seq_len": 20, "layers": 1, "hidden": 32, "in_drop": 0.20, "drop": 0.40, "wd": 1e-2, "lr": 1e-3, "loss": "huber", "aux": "t100_neg"},
    {"name": "gru_l20_mt_p10", "family": "multitask", "kind": "torch", "arch": "gru", "seq_len": 20, "layers": 1, "hidden": 32, "in_drop": 0.20, "drop": 0.40, "wd": 1e-2, "lr": 1e-3, "loss": "huber", "aux": "p10_neg"},
    {"name": "tcn_l60_mt_t100", "family": "multitask", "kind": "torch", "arch": "tcn", "seq_len": 60, "channels": 32, "drop": 0.40, "wd": 1e-2, "lr": 1e-3, "loss": "huber", "aux": "t100_neg"},
]


# ---------------------------------------------------------------------------
# PyTorch architectures
# ---------------------------------------------------------------------------
class _ResBlock(nn.Module):
    def __init__(self, dim: int, drop: float) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.SiLU(),
            nn.Dropout(drop),
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
            nn.SiLU(),
            nn.Dropout(drop),
            nn.Linear(dim, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class ResMLPNet(nn.Module):
    def __init__(self, n_feat: int, hidden: int, blocks: int, drop: float, n_out: int, y_mean: float) -> None:
        super().__init__()
        self.stem = nn.Sequential(nn.Linear(n_feat, hidden), nn.LayerNorm(hidden))
        self.blocks = nn.Sequential(*[_ResBlock(hidden, drop) for _ in range(blocks)])
        self.norm = nn.LayerNorm(hidden)
        self.drop = nn.Dropout(drop)
        self.head = nn.Linear(hidden, n_out)
        with torch.no_grad():
            self.head.bias[0] = y_mean

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.blocks(self.stem(x))
        return self.head(self.drop(self.norm(h)))


class GRUNet(nn.Module):
    def __init__(
        self, n_feat: int, hidden: int, layers: int, in_drop: float, drop: float, n_out: int, y_mean: float
    ) -> None:
        super().__init__()
        self.in_norm = nn.LayerNorm(n_feat)
        self.in_drop = nn.Dropout(in_drop)
        self.gru = nn.GRU(
            n_feat, hidden, num_layers=layers, batch_first=True, dropout=drop if layers > 1 else 0.0
        )
        self.head_norm = nn.LayerNorm(hidden)
        self.head_drop = nn.Dropout(drop)
        self.head = nn.Linear(hidden, n_out)
        with torch.no_grad():
            self.head.bias[0] = y_mean

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.gru(self.in_drop(self.in_norm(x)))
        last = out[:, -1, :]
        return self.head(self.head_drop(self.head_norm(last)))


class _CausalMultiScaleStage(nn.Module):
    """Multi-scale causal 1D-CNN stage with kernels [1, 3, 5, 10] (left-padded only)."""

    def __init__(self, channels: int, dilation: int, drop: float) -> None:
        super().__init__()
        self.kernels = (1, 3, 5, 10)
        self.dilation = dilation
        self.branches = nn.ModuleList(
            [
                nn.Conv1d(channels, channels, kernel_size=k, dilation=dilation, groups=channels, padding=0)
                for k in self.kernels
            ]
        )
        self.fuse = nn.Conv1d(channels * len(self.kernels), channels, kernel_size=1)
        self.norm = nn.LayerNorm(channels)
        self.drop = nn.Dropout(drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, C, T]
        outs = []
        for k, conv in zip(self.kernels, self.branches, strict=True):
            pad_left = (k - 1) * self.dilation
            xp = F.pad(x, (pad_left, 0)) if pad_left > 0 else x
            outs.append(conv(xp))
        h = self.fuse(torch.cat(outs, dim=1))
        h = self.norm(h.transpose(1, 2)).transpose(1, 2)
        h = self.drop(F.silu(h))
        return x + h


class TCNNet(nn.Module):
    def __init__(self, n_feat: int, channels: int, drop: float, n_out: int, y_mean: float) -> None:
        super().__init__()
        self.in_proj = nn.Linear(n_feat, channels)
        self.in_drop = nn.Dropout(0.20)
        self.stage1 = _CausalMultiScaleStage(channels, dilation=1, drop=drop)
        self.stage2 = _CausalMultiScaleStage(channels, dilation=2, drop=drop)
        self.head_norm = nn.LayerNorm(channels * 2)
        self.head_drop = nn.Dropout(drop)
        self.head = nn.Linear(channels * 2, n_out)
        with torch.no_grad():
            self.head.bias[0] = y_mean

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, F]
        h = self.in_drop(self.in_proj(x)).transpose(1, 2)
        h = self.stage2(self.stage1(h))
        last = h[:, :, -1]
        mean = h.mean(dim=2)
        feat = torch.cat([last, mean], dim=1)
        return self.head(self.head_drop(self.head_norm(feat)))


class CausalTransformerNet(nn.Module):
    def __init__(
        self, n_feat: int, seq_len: int, d_model: int, nhead: int, layers: int, ffn: int, drop: float, n_out: int, y_mean: float
    ) -> None:
        super().__init__()
        self.in_proj = nn.Linear(n_feat, d_model)
        self.pos_emb = nn.Parameter(torch.zeros(1, seq_len, d_model))
        nn.init.normal_(self.pos_emb, std=0.02)
        self.in_drop = nn.Dropout(drop)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=ffn, dropout=drop,
            activation="gelu", batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=layers, enable_nested_tensor=False)
        mask = torch.triu(torch.full((seq_len, seq_len), float("-inf")), diagonal=1)
        self.register_buffer("causal_mask", mask, persistent=False)
        self.head_norm = nn.LayerNorm(d_model * 2)
        self.head_drop = nn.Dropout(drop)
        self.head = nn.Linear(d_model * 2, n_out)
        with torch.no_grad():
            self.head.bias[0] = y_mean

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        t = x.shape[1]
        h = self.in_drop(self.in_proj(x) + self.pos_emb[:, :t, :])
        h = self.encoder(h, mask=self.causal_mask[:t, :t])
        feat = torch.cat([h[:, -1, :], h.mean(dim=1)], dim=1)
        return self.head(self.head_drop(self.head_norm(feat)))


def _build_torch_model(spec: dict[str, Any], n_feat: int, y_mean: float) -> nn.Module:
    n_out = 2 if spec["aux"] is not None else 1
    arch = spec["arch"]
    if arch == "resmlp":
        return ResMLPNet(n_feat, spec["hidden"], spec["blocks"], spec["drop"], n_out, y_mean)
    if arch == "gru":
        return GRUNet(n_feat, spec["hidden"], spec["layers"], spec["in_drop"], spec["drop"], n_out, y_mean)
    if arch == "tcn":
        return TCNNet(n_feat, spec["channels"], spec["drop"], n_out, y_mean)
    if arch == "transformer":
        return CausalTransformerNet(
            n_feat, spec["seq_len"], spec["d_model"], spec["nhead"], spec["layers"], spec["ffn"], spec["drop"], n_out, y_mean
        )
    raise ValueError(f"Unknown arch: {arch}")


# ---------------------------------------------------------------------------
# Purged 5-block CV & preprocessing (strictly leak-free)
# ---------------------------------------------------------------------------
def _make_purged_blocks(tr_pool: np.ndarray, y_finite_mask: np.ndarray, k: int = 5, guard: int = GUARD_DAYS) -> list[tuple[np.ndarray, np.ndarray]]:
    """Return ``k`` ``(train_idx, val_idx)`` pairs purged by ``guard`` days on both block edges."""
    n = len(tr_pool)
    edges = np.linspace(0, n, k + 1, dtype=int)
    blocks: list[tuple[np.ndarray, np.ndarray]] = []
    for b in range(k):
        va_lo, va_hi = int(edges[b]), int(edges[b + 1])
        va_raw = tr_pool[va_lo:va_hi]
        va_idx = va_raw[y_finite_mask[va_raw]]
        tr_parts = []
        if va_lo - guard > 0:
            tr_parts.append(tr_pool[: va_lo - guard])
        if va_hi + guard < n:
            tr_parts.append(tr_pool[va_hi + guard :])
        tr_raw = np.concatenate(tr_parts) if tr_parts else np.zeros(0, dtype=np.int64)
        tr_idx = tr_raw[y_finite_mask[tr_raw]]
        blocks.append((tr_idx, va_idx))
    return blocks


def _fit_transform_stats(X_all: np.ndarray, fit_idx: np.ndarray, standardize: bool) -> np.ndarray:
    """Impute medians (and optionally standardize + clip) strictly using ``fit_idx``."""
    X_fit = X_all[fit_idx]
    med = np.nanmedian(X_fit, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    X_imp = np.where(np.isfinite(X_all), X_all, med)
    if not standardize:
        return X_imp.astype(np.float32)
    mu = X_imp[fit_idx].mean(axis=0)
    sd = X_imp[fit_idx].std(axis=0)
    sd = np.where(sd > 1e-6, sd, 1.0)
    return np.clip((X_imp - mu) / sd, -CLIP_Z, CLIP_Z).astype(np.float32)


def _gather_seq(X_std: np.ndarray, rows: np.ndarray, seq_len: int) -> np.ndarray:
    if seq_len <= 1:
        return X_std[rows]
    offsets = np.arange(-seq_len + 1, 1, dtype=np.int64)
    idx = np.maximum(0, rows[:, None] + offsets[None, :])
    return X_std[idx]


def _quantiles_dict(vals: np.ndarray) -> dict[str, float]:
    ok = vals[np.isfinite(vals)]
    if len(ok) == 0:
        return {f"q{q}": 0.5 for q in QUANTILES}
    return {f"q{q}": float(np.percentile(ok, q)) for q in QUANTILES}


def _set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# Trainers
# ---------------------------------------------------------------------------
def _fit_xgb_fold(
    X_all: np.ndarray,
    y_all: np.ndarray,
    tr_pool: np.ndarray,
    te_idx: np.ndarray,
    spec: dict[str, Any],
) -> tuple[np.ndarray, dict[str, float], dict[str, Any]]:
    y_ok = np.isfinite(y_all)
    tr_ok = tr_pool[y_ok[tr_pool]]
    blocks = _make_purged_blocks(tr_pool, y_ok, k=len(SEEDS_5), guard=GUARD_DAYS)
    base_params: dict[str, Any] = {
        "objective": "reg:squarederror",
        "eval_metric": "rmse",
        "tree_method": "hist",
        "device": "cuda",
        "max_depth": int(spec["depth"]),
        "learning_rate": float(spec["lr"]),
        "subsample": float(spec.get("subsample", 0.8)),
        "colsample_bytree": float(spec["colsample"]),
        "reg_lambda": float(spec["reg_lambda"]),
        "min_child_weight": float(spec["mcw"]),
    }
    if spec.get("grow_policy") == "lossguide":
        base_params["grow_policy"] = "lossguide"
        base_params["max_depth"] = 0
        base_params["max_leaves"] = int(spec["max_leaves"])
    oof = np.full(len(y_all), np.nan, dtype=np.float64)
    te_sum = np.zeros(len(te_idx), dtype=np.float64)
    iters: list[int] = []
    tr_rmses: list[float] = []

    if spec["es"] is not None:
        # 5-seed = 5-purged-block cross-fit with early stopping on purged val
        for sd, (b_tr, b_va) in zip(SEEDS_5, blocks, strict=True):
            X_imp = _fit_transform_stats(X_all, b_tr, standardize=False)
            dtr = xgb.DMatrix(X_imp[b_tr], label=y_all[b_tr].astype(np.float32))
            dva = xgb.DMatrix(X_imp[b_va], label=y_all[b_va].astype(np.float32))
            dte = xgb.DMatrix(X_imp[te_idx])
            p = {**base_params, "seed": sd}
            bst = xgb.train(
                p, dtr, num_boost_round=int(spec["n_est"]),
                evals=[(dva, "val")], early_stopping_rounds=int(spec["es"]),
                verbose_eval=False,
            )
            best_it = int(bst.best_iteration + 1)
            iters.append(best_it)
            tr_p = np.clip(bst.predict(dtr, iteration_range=(0, best_it)), 0.0, 1.0)
            tr_rmses.append(float(root_mean_squared_error(y_all[b_tr], tr_p)))
            oof[b_va] = np.clip(bst.predict(dva, iteration_range=(0, best_it)), 0.0, 1.0)
            te_sum += np.clip(bst.predict(dte, iteration_range=(0, best_it)), 0.0, 1.0)
            del bst, dtr, dva, dte
        te_pred = te_sum / len(SEEDS_5)
        oof_ok = np.isfinite(oof[tr_ok])
        oof_rmse = float(root_mean_squared_error(y_all[tr_ok][oof_ok], oof[tr_ok][oof_ok])) if oof_ok.any() else float("nan")
        return te_pred, _quantiles_dict(oof[tr_ok]), {"iters": iters, "train_rmse": round(float(np.mean(tr_rmses)), 5), "oof_rmse": round(oof_rmse, 5)}

    # Fixed rounds: fit 5 seeds on full tr_ok (mirrors Tier 2E), plus 5-block OOF purely for leak-free quantiles
    X_full = _fit_transform_stats(X_all, tr_ok, standardize=False)
    dtr_f = xgb.DMatrix(X_full[tr_ok], label=y_all[tr_ok].astype(np.float32))
    dte_f = xgb.DMatrix(X_full[te_idx])
    for sd in SEEDS_5:
        bst = xgb.train({**base_params, "seed": sd}, dtr_f, num_boost_round=int(spec["n_est"]), verbose_eval=False)
        tr_p = np.clip(bst.predict(dtr_f), 0.0, 1.0)
        tr_rmses.append(float(root_mean_squared_error(y_all[tr_ok], tr_p)))
        te_sum += np.clip(bst.predict(dte_f), 0.0, 1.0)
        del bst
        iters.append(int(spec["n_est"]))
    del dtr_f, dte_f
    for sd, (b_tr, b_va) in zip(SEEDS_5, blocks, strict=True):
        X_imp = _fit_transform_stats(X_all, b_tr, standardize=False)
        dtr = xgb.DMatrix(X_imp[b_tr], label=y_all[b_tr].astype(np.float32))
        dva = xgb.DMatrix(X_imp[b_va])
        bst = xgb.train({**base_params, "seed": sd}, dtr, num_boost_round=int(spec["n_est"]), verbose_eval=False)
        oof[b_va] = np.clip(bst.predict(dva), 0.0, 1.0)
        del bst, dtr, dva
    oof_ok = np.isfinite(oof[tr_ok])
    oof_rmse = float(root_mean_squared_error(y_all[tr_ok][oof_ok], oof[tr_ok][oof_ok])) if oof_ok.any() else float("nan")
    return te_sum / len(SEEDS_5), _quantiles_dict(oof[tr_ok]), {"iters": iters, "train_rmse": round(float(np.mean(tr_rmses)), 5), "oof_rmse": round(oof_rmse, 5)}


def _fit_torch_fold(
    X_all: np.ndarray,
    y_all: np.ndarray,
    aux_all: np.ndarray | None,
    tr_pool: np.ndarray,
    te_idx: np.ndarray,
    spec: dict[str, Any],
    device: torch.device,
    *,
    max_epochs: int = 80,
    patience: int = 15,
    batch_size: int = 128,
) -> tuple[np.ndarray, np.ndarray | None, dict[str, float], dict[str, Any]]:
    y_ok = np.isfinite(y_all)
    tr_ok = tr_pool[y_ok[tr_pool]]
    blocks = _make_purged_blocks(tr_pool, y_ok, k=len(SEEDS_5), guard=GUARD_DAYS)
    seq_len = int(spec["seq_len"])
    has_aux = aux_all is not None
    oof = np.full(len(y_all), np.nan, dtype=np.float64)
    te_sum = np.zeros(len(te_idx), dtype=np.float64)
    aux_te_sum = np.zeros(len(te_idx), dtype=np.float64) if has_aux else None
    best_eps: list[int] = []
    use_huber = spec["loss"] == "huber"

    for sd, (b_tr, b_va) in zip(SEEDS_5, blocks, strict=True):
        _set_seed(sd)
        X_std = _fit_transform_stats(X_all, b_tr, standardize=True)
        x_tr_t = torch.from_numpy(_gather_seq(X_std, b_tr, seq_len)).to(device)
        y_tr_t = torch.from_numpy(y_all[b_tr].astype(np.float32)).to(device)
        x_va_t = torch.from_numpy(_gather_seq(X_std, b_va, seq_len)).to(device)
        y_va_t = torch.from_numpy(y_all[b_va].astype(np.float32)).to(device)
        x_te_t = torch.from_numpy(_gather_seq(X_std, te_idx, seq_len)).to(device)
        a_tr_t = torch.from_numpy(np.where(np.isfinite(aux_all[b_tr]), aux_all[b_tr], 0.0).astype(np.float32)).to(device) if aux_all is not None else None
        am_tr_t = torch.from_numpy(np.isfinite(aux_all[b_tr]).astype(np.float32)).to(device) if aux_all is not None else None

        model = _build_torch_model(spec, X_all.shape[1], float(y_all[b_tr].mean())).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=float(spec["lr"]), weight_decay=float(spec["wd"]))
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_epochs, eta_min=float(spec["lr"]) * 0.05)

        best_val = float("inf")
        best_ep = 0
        best_state: dict[str, torch.Tensor] | None = None
        bad_epochs = 0
        n_tr = len(b_tr)

        for ep in range(1, max_epochs + 1):
            model.train()
            perm = torch.randperm(n_tr, device=device)
            for i in range(0, n_tr, batch_size):
                idx = perm[i : i + batch_size]
                xb = x_tr_t[idx]
                xb = xb + 0.05 * torch.randn_like(xb)
                out = model(xb)
                pred_cr = out[:, 0]
                if use_huber:
                    loss = F.huber_loss(pred_cr, y_tr_t[idx], delta=HUBER_DELTA)
                else:
                    loss = F.mse_loss(pred_cr, y_tr_t[idx])
                if a_tr_t is not None and am_tr_t is not None:
                    mask_b = am_tr_t[idx]
                    denom = mask_b.sum()
                    if denom > 0:
                        bce = F.binary_cross_entropy_with_logits(out[:, 1], a_tr_t[idx], reduction="none")
                        loss = loss + AUX_WEIGHT * (bce * mask_b).sum() / denom
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            sched.step()

            model.eval()
            with torch.inference_mode():
                vout = model(x_va_t)[:, 0]
                vloss = float((F.huber_loss(vout, y_va_t, delta=HUBER_DELTA) if use_huber else F.mse_loss(vout, y_va_t)).item())
            if vloss + 1e-6 < best_val:
                best_val = vloss
                best_ep = ep
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                bad_epochs = 0
            else:
                bad_epochs += 1
                if bad_epochs >= patience:
                    break

        if best_state is not None:
            model.load_state_dict(best_state)
        best_eps.append(best_ep)
        model.eval()
        with torch.inference_mode():
            vp = model(x_va_t)[:, 0].clamp(0.0, 1.0).cpu().numpy()
            to = model(x_te_t)
            tp = to[:, 0].clamp(0.0, 1.0).cpu().numpy()
            ap = torch.sigmoid(to[:, 1]).cpu().numpy() if has_aux else None
        oof[b_va] = vp
        te_sum += tp
        if aux_te_sum is not None and ap is not None:
            aux_te_sum += ap
        del model, opt, sched, best_state, x_tr_t, y_tr_t, x_va_t, y_va_t, x_te_t, a_tr_t, am_tr_t

    aux_pred = (aux_te_sum / len(SEEDS_5)) if aux_te_sum is not None else None
    return te_sum / len(SEEDS_5), aux_pred, _quantiles_dict(oof[tr_ok]), {"best_epochs": best_eps}


# ---------------------------------------------------------------------------
# Stage 1: Train
# ---------------------------------------------------------------------------
def run_train(args: argparse.Namespace) -> None:
    t0 = time.perf_counter()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("CUDA GPU required for eval_cash_deep_gpu.py")
    torch.cuda.reset_peak_memory_stats()

    df = pd.read_parquet(args.tier2e_panel).sort_values("date").reset_index(drop=True)
    dates_s = df["date"].astype(str).to_numpy()
    y_all = df["cash_rank_t"].to_numpy(dtype=np.float64)
    aux_sources = {
        "t100_neg": np.where(np.isfinite(df["y_top100_10d"]), (df["y_top100_10d"] < 0.0).astype(np.float64), np.nan),
        "p10_neg": np.where(np.isfinite(df["y_p10ew_10d"]), (df["y_p10ew_10d"] < 0.0).astype(np.float64), np.nan),
    }

    preds_path = out_dir / "preds.json"
    meta_path = out_dir / "train_meta.json"
    preds_all: dict[str, Any] = json.loads(preds_path.read_text(encoding="utf-8")) if (preds_path.exists() and not args.overwrite) else {}
    meta_all: dict[str, Any] = json.loads(meta_path.read_text(encoding="utf-8")) if (meta_path.exists() and not args.overwrite) else {}

    # Filter optional --only subset
    only = set(args.only.split(",")) if args.only else None
    fs_filter = set(args.feature_sets.split(",")) if args.feature_sets else set(FEATURE_SET_NAMES)

    for fs_name in FEATURE_SET_NAMES:
        if fs_name not in fs_filter:
            continue
        cols = list(FEATURE_SETS[fs_name])
        X_all = df[cols].to_numpy(dtype=np.float64)

        for spec in MODEL_SPECS:
            mname = str(spec["name"])
            if only is not None and mname not in only:
                continue
            key = f"{fs_name}__{mname}"
            if key in preds_all and not args.overwrite:
                print(f"[train] skip cached {key}", flush=True)
                continue

            tm = time.perf_counter()
            torch.cuda.reset_peak_memory_stats()
            folds_out: dict[str, Any] = {}
            diag_out: dict[str, Any] = {}
            aux_src = aux_sources[spec["aux"]] if spec.get("aux") else None

            for fn in ALL_FOLDS:
                f = _get_fold(fn, "expanding")
                tr_pool = np.flatnonzero(dates_s <= f.val_end)[:-GUARD_DAYS]
                te_idx = np.flatnonzero((dates_s >= f.test_start) & (dates_s <= f.test_end))
                if spec["kind"] == "xgb":
                    te_p, qs, info = _fit_xgb_fold(X_all, y_all, tr_pool, te_idx, spec)
                    aux_p = None
                else:
                    te_p, aux_p, qs, info = _fit_torch_fold(
                        X_all, y_all, aux_src, tr_pool, te_idx, spec, device,
                        max_epochs=args.max_epochs, patience=args.patience, batch_size=args.batch_size,
                    )
                entry: dict[str, Any] = {
                    "dates": dates_s[te_idx].tolist(),
                    "pred": [round(float(v), 6) for v in te_p],
                    **{k: round(float(v), 6) for k, v in qs.items()},
                }
                if aux_p is not None:
                    entry["aux_prob"] = [round(float(v), 6) for v in aux_p]
                folds_out[fn] = entry
                diag_out[fn] = info

            peak_mb = float(torch.cuda.max_memory_allocated() / 1e6)
            gc.collect()
            torch.cuda.empty_cache()
            elapsed = time.perf_counter() - tm
            preds_all[key] = {
                "feature_set": fs_name,
                "model": mname,
                "family": spec["family"],
                "seq_len": int(spec.get("seq_len", 1)),
                "aux": spec.get("aux"),
                "n_features": len(cols),
                "folds": folds_out,
            }
            meta_all[key] = {
                "elapsed_sec": round(elapsed, 2),
                "peak_torch_vram_mb": round(peak_mb, 1),
                "folds": diag_out,
            }
            # Quick inline 10-phase IC print for live monitoring
            cp = np.concatenate([np.asarray(folds_out[f]["pred"], dtype=np.float64) for f in EVAL_FOLDS])
            cy = np.concatenate([y_all[np.flatnonzero((dates_s >= _get_fold(f, "expanding").test_start) & (dates_s <= _get_fold(f, "expanding").test_end))] for f in EVAL_FOLDS])
            ok = np.isfinite(cp) & np.isfinite(cy)
            cp, cy = cp[ok], cy[ok]
            p0 = float(spearmanr(cp[::10], cy[::10])[0])
            p_all = [float(spearmanr(cp[k::10], cy[k::10])[0]) for k in range(10)]
            extra_diag = ""
            if spec["kind"] == "xgb":
                tr_m = np.mean([d["train_rmse"] for d in diag_out.values()])
                oo_m = np.mean([d["oof_rmse"] for d in diag_out.values()])
                extra_diag = f" tr={tr_m:.4f} oof={oo_m:.4f}"
            print(
                f"[train] {key:36s} {elapsed:5.1f}s vram={peak_mb:5.0f}MB "
                f"noIC0={p0:+.3f} ph10={np.mean(p_all):+.3f} ovRMSE={root_mean_squared_error(cy, cp):.4f}{extra_diag}",
                flush=True,
            )
            preds_path.write_text(json.dumps(preds_all), encoding="utf-8")
            meta_path.write_text(json.dumps(meta_all, indent=2), encoding="utf-8")

    print(f"[train] Finished in {(time.perf_counter()-t0)/60:.2f}m -> {preds_path}", flush=True)


# ---------------------------------------------------------------------------
# Stage 2: Exact B4060_robust Top10 returns + rigorous statistical analysis
# ---------------------------------------------------------------------------
def _compute_b4060_robust_top_returns(robust_root: Path, panel_dir: Path) -> pd.DataFrame:
    """Compute realized 10d Top10/Top100 returns directly from B4060_robust 10-seed preds."""
    rows: list[dict[str, Any]] = []
    for fn in EVAL_FOLDS:
        f = _get_fold(fn, "expanding")
        fi = np.load(robust_root / "fold_index" / f"{fn}.npz", allow_pickle=True)
        d_te, c_te, y_te = fi["dates"], fi["codes"], fi["true_ret"]
        p_exp = _load_seed_preds(robust_root, "exp_fix100", fn, SEEDS_10)
        p_hy = _load_seed_preds(robust_root, "hy_fix60", fn, SEEDS_10)
        sc = _blend_rank_score(p_exp, p_hy, d_te, 0.40)
        ds_arr = pd.to_datetime(d_te).strftime("%Y-%m-%d").to_numpy()
        keep = (ds_arr >= f.test_start) & (ds_arr <= f.test_end)
        ds_arr, c_arr, s_arr, y_arr = ds_arr[keep], c_te[keep].astype(str), sc[keep], y_te[keep].astype(np.float64)
        uniq_days = [_date.fromisoformat(s) for s in sorted(set(ds_arr.tolist()))]
        liq_map = _build_liq_map(panel_dir, np.array([str(d) for d in uniq_days]), 0.10, 2.0)

        tmp = pd.DataFrame({"date": ds_arr, "code": c_arr, "score": s_arr, "y10": y_arr})
        for d_str, g in tmp.groupby("date", sort=True):
            elig = liq_map.get(_date.fromisoformat(d_str), frozenset())
            ge = g[g["code"].isin(elig) & np.isfinite(g["y10"])].sort_values("score", ascending=False, kind="mergesort")
            gu = g[np.isfinite(g["y10"])].sort_values("score", ascending=False, kind="mergesort")
            rows.append({
                "date": d_str,
                "fold": fn,
                "rob_top10_elig": float(ge["y10"].iloc[:10].mean()) if len(ge) >= 10 else float("nan"),
                "rob_top100_elig": float(ge["y10"].iloc[:100].mean()) if len(ge) >= 100 else float("nan"),
                "rob_top10_raw": float(gu["y10"].iloc[:10].mean()) if len(gu) >= 10 else float("nan"),
            })
    return pd.DataFrame(rows).sort_values("date").drop_duplicates("date", keep="last").reset_index(drop=True)


def _block_bootstrap_delta_ic(
    p_cand: np.ndarray, p_base: np.ndarray, y: np.ndarray, n_boot: int = 2000, seed: int = 2026
) -> dict[str, float]:
    """Paired bootstrap across non-overlapping 10-day windows (phase-averaged delta IC)."""
    rng = np.random.default_rng(seed)
    n_blocks = len(y) // 10
    if n_blocks < 20:
        return {"delta_mean": float("nan"), "ci_lo": float("nan"), "ci_hi": float("nan"), "p_gt0": float("nan")}
    # Draw block indices and compute Spearman IC across all 10 phases jointly per resample
    idx_blocks = np.arange(n_blocks)
    obs = float(np.mean([float(spearmanr(p_cand[k::10], y[k::10])[0]) - float(spearmanr(p_base[k::10], y[k::10])[0]) for k in range(10)]))
    deltas = np.empty(n_boot, dtype=np.float64)
    # Fast phase-0..9 block bootstrap using phase-0 blocks (strided by 10 -> strictly independent!)
    p_c0, p_b0, y0 = p_cand[::10], p_base[::10], y[::10]
    m = len(y0)
    for b in range(n_boot):
        s = rng.integers(0, m, size=m)
        if np.std(p_c0[s]) < 1e-12 or np.std(p_b0[s]) < 1e-12:
            deltas[b] = 0.0
            continue
        rc = spearmanr(p_c0[s], y0[s])[0]
        rb = spearmanr(p_b0[s], y0[s])[0]
        deltas[b] = (rc - rb) if (math.isfinite(rc) and math.isfinite(rb)) else 0.0
    # Also compute phase-0 observed delta to match CI centering
    obs0 = float(spearmanr(p_c0, y0)[0] - spearmanr(p_b0, y0)[0])
    del idx_blocks
    return {
        "delta_ph10": obs,
        "delta_ph0": obs0,
        "ci95_lo_ph0": float(np.percentile(deltas, 2.5)),
        "ci95_hi_ph0": float(np.percentile(deltas, 97.5)),
        "p_gt0_ph0": float(np.mean(deltas > 0.0)),
    }


def _safe_spearman(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 10 or np.std(a[ok]) < 1e-12 or np.std(b[ok]) < 1e-12:
        return float("nan"), float("nan")
    r, p = spearmanr(a[ok], b[ok])
    return (float(r), float(p)) if (math.isfinite(r) and math.isfinite(p)) else (float("nan"), float("nan"))


def _eval_one_series(
    key: str,
    folds_dict: dict[str, Any],
    base_folds_dict: dict[str, Any] | None,
    y_by_date: dict[str, float],
    t10_by_date: dict[str, float],
    t100_by_date: dict[str, float],
) -> dict[str, Any]:
    dates_cat: list[str] = []
    fold_cat: list[str] = []
    p_cat: list[float] = []
    pb_cat: list[float] = []
    y_cat: list[float] = []
    t10_cat: list[float] = []
    t100_cat: list[float] = []
    q60_cat: list[float] = []
    q80_cat: list[float] = []
    q90_cat: list[float] = []
    per_fold_ic: dict[str, float] = {}
    exp_q60_by_fold: dict[str, float] = {}
    pred_mean_by_fold: dict[str, float] = {}

    for fn in EVAL_FOLDS:
        fp = folds_dict[fn]
        ds = fp["dates"]
        ps = np.asarray(fp["pred"], dtype=np.float64)
        ys = np.array([y_by_date.get(d, float("nan")) for d in ds], dtype=np.float64)
        t10s = np.array([t10_by_date.get(d, float("nan")) for d in ds], dtype=np.float64)
        t100s = np.array([t100_by_date.get(d, float("nan")) for d in ds], dtype=np.float64)
        q40, q80, q90 = float(fp["q40"]), float(fp["q80"]), float(fp["q90"])
        q60 = float(fp["q60"]) if "q60" in fp else 0.5 * (q40 + q80)
        exps = np.where(ps <= q60, 1.0, np.where(ps >= q90, 0.0, 1.0 - (ps - q60) / max(q90 - q60, 1e-9)))
        ic_f, _ = _safe_spearman(ps, ys)
        per_fold_ic[fn] = ic_f
        exp_q60_by_fold[fn] = float(np.mean(exps))
        pred_mean_by_fold[fn] = float(np.mean(ps))

        dates_cat.extend(ds)
        fold_cat.extend([fn] * len(ds))
        p_cat.extend(ps.tolist())
        y_cat.extend(ys.tolist())
        t10_cat.extend(t10s.tolist())
        t100_cat.extend(t100s.tolist())
        q60_cat.extend([q60] * len(ds))
        q80_cat.extend([q80] * len(ds))
        q90_cat.extend([q90] * len(ds))
        if base_folds_dict is not None:
            pb_cat.extend(base_folds_dict[fn]["pred"])

    d_arr = np.asarray(dates_cat, dtype=str)
    p_arr = np.asarray(p_cat, dtype=np.float64)
    y_arr = np.asarray(y_cat, dtype=np.float64)
    t10_arr = np.asarray(t10_cat, dtype=np.float64)
    t100_arr = np.asarray(t100_cat, dtype=np.float64)
    q60_arr = np.asarray(q60_cat, dtype=np.float64)
    q80_arr = np.asarray(q80_cat, dtype=np.float64)
    q90_arr = np.asarray(q90_cat, dtype=np.float64)

    ok = np.isfinite(p_arr) & np.isfinite(y_arr)
    cp, cy, cd = p_arr[ok], y_arr[ok], d_arr[ok]
    ct10 = t10_arr[ok]
    ct100 = t100_arr[ok]

    # Exact Tier 2E phase-0 + full 10-phase non-overlapping analysis
    no_ic0, no_p0 = _safe_spearman(cp[::10], cy[::10])
    ph_ics: list[float] = []
    ph_ps: list[float] = []
    for k in range(10):
        rk, pk = _safe_spearman(cp[k::10], cy[k::10])
        ph_ics.append(rk)
        ph_ps.append(pk)
    sig_ph = int(sum(1 for p in ph_ps if math.isfinite(p) and p < 0.05))
    ov_ic, _ = _safe_spearman(cp, cy)
    ov_mae = float(mean_absolute_error(cy, cp))
    ov_rmse = float(root_mean_squared_error(cy, cp))
    ov_mae_base = float(mean_absolute_error(cy, np.full_like(cy, np.mean(cy))))
    ov_rmse_base = float(root_mean_squared_error(cy, np.full_like(cy, np.mean(cy))))
    no_mae0 = float(mean_absolute_error(cy[::10], cp[::10]))
    no_mae0_base = float(mean_absolute_error(cy[::10], np.full_like(cy[::10], np.mean(cy[::10]))))

    pos_folds = int(sum(1 for v in per_fold_ic.values() if math.isfinite(v) and v > 0.0))
    med_fold_ic = float(np.nanmedian(list(per_fold_ic.values())))

    # B4060_robust Top10 realized 10d return IC (note: risk score UP => future return DOWN, so negative IC is good!)
    t10_no_ic0, t10_no_p0 = _safe_spearman(cp[::10], ct10[::10])
    t10_ph_ics, t10_ph_ps = [], []
    for k in range(10):
        rk, pk = _safe_spearman(cp[k::10], ct10[k::10])
        t10_ph_ics.append(rk)
        t10_ph_ps.append(pk)
    t10_sig_ph = int(sum(1 for r, p in zip(t10_ph_ics, t10_ph_ps, strict=True) if math.isfinite(p) and p < 0.05 and r < 0.0))
    t100_no_ic0, _ = _safe_spearman(cp[::10], ct100[::10])
    t100_ph_mean = float(np.nanmean([_safe_spearman(cp[k::10], ct100[k::10])[0] for k in range(10)]))

    # Quintiles Q1..Q5 (pooled OOS on valid Top10 returns; phase-0 non-overlapping check too)
    ok10 = np.isfinite(cp) & np.isfinite(ct10)
    quint_all: list[float] = []
    quint_no0: list[float] = []
    if ok10.sum() >= 50 and np.std(cp[ok10]) > 1e-12:
        q_edges = np.quantile(cp[ok10], [0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
        for qi in range(5):
            lo, hi = q_edges[qi], q_edges[qi + 1]
            m = (cp[ok10] >= lo) & (cp[ok10] <= hi if qi == 4 else cp[ok10] < hi)
            quint_all.append(float(np.mean(ct10[ok10][m])) if m.any() else float("nan"))
        p0_10, r0_10 = cp[::10], ct10[::10]
        ok0 = np.isfinite(p0_10) & np.isfinite(r0_10)
        q_edges0 = np.quantile(p0_10[ok0], [0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
        for qi in range(5):
            lo, hi = q_edges0[qi], q_edges0[qi + 1]
            m = (p0_10[ok0] >= lo) & (p0_10[ok0] <= hi if qi == 4 else p0_10[ok0] < hi)
            quint_no0.append(float(np.mean(r0_10[ok0][m])) if m.any() else float("nan"))
    mono_q = (
        int(sum(1 for i in range(4) if math.isfinite(quint_all[i]) and math.isfinite(quint_all[i + 1]) and quint_all[i] > quint_all[i + 1]))
        if len(quint_all) == 5
        else 0
    )

    # Blind-spot diagnostics: F7 micro-cap crash (2024-01..03 and acute Jan 2..Feb 5) & F13_POST (2026-10..12)
    def _window_diag(lo_d: str, hi_d: str) -> dict[str, float]:
        m = (d_arr >= lo_d) & (d_arr <= hi_d)
        if not m.any():
            return {}
        pm = p_arr[m]
        q6m, q8m, q9m = q60_arr[m], q80_arr[m], q90_arr[m]
        ex = np.where(pm <= q6m, 1.0, np.where(pm >= q9m, 0.0, 1.0 - (pm - q6m) / np.maximum(q9m - q6m, 1e-9)))
        return {
            "n_days": float(m.sum()),
            "mean_pred": float(np.mean(pm)),
            "pct_ge_q60": float(np.mean(pm >= q6m)),
            "pct_ge_q80": float(np.mean(pm >= q8m)),
            "pct_ge_q90": float(np.mean(pm >= q9m)),
            "avg_exp_q60_90_0": float(np.mean(ex)),
        }

    boot = (
        _block_bootstrap_delta_ic(cp, np.asarray(pb_cat, dtype=np.float64)[ok], cy)
        if base_folds_dict is not None
        else None
    )
    del cd
    return {
        "key": key,
        "n_ov": int(len(cy)),
        "n_no0": int(len(cy[::10])),
        "ov_ic": ov_ic,
        "no_ic0": no_ic0,
        "no_p0": no_p0,
        "ph10_mean_ic": float(np.nanmean(ph_ics)),
        "ph10_std_ic": float(np.nanstd(ph_ics)),
        "ph10_min_ic": float(np.nanmin(ph_ics)),
        "ph10_max_ic": float(np.nanmax(ph_ics)),
        "ph10_sig_cnt": sig_ph,
        "ph10_ics": [round(v, 4) for v in ph_ics],
        "ov_mae": ov_mae,
        "ov_mae_base": ov_mae_base,
        "ov_rmse": ov_rmse,
        "ov_rmse_base": ov_rmse_base,
        "no_mae0": no_mae0,
        "no_mae0_base": no_mae0_base,
        "pos_folds": pos_folds,
        "med_fold_ic": med_fold_ic,
        "per_fold_ic": {k: (round(v, 4) if math.isfinite(v) else None) for k, v in per_fold_ic.items()},
        "avg_exp_q60_90_0_all": float(np.mean(list(exp_q60_by_fold.values()))),
        "pred_std_all": float(np.std(cp)),
        "pred_min_all": float(np.min(cp)),
        "pred_max_all": float(np.max(cp)),
        "top10_no_ic0": t10_no_ic0,
        "top10_no_p0": t10_no_p0,
        "top10_ph10_mean_ic": float(np.nanmean(t10_ph_ics)),
        "top10_ph10_sig_neg": t10_sig_ph,
        "top100_no_ic0": t100_no_ic0,
        "top100_ph10_mean_ic": t100_ph_mean,
        "top10_q1_q5_all": [round(v, 5) for v in quint_all],
        "top10_q1_q5_no0": [round(v, 5) for v in quint_no0],
        "top10_q1_minus_q5": float(quint_all[0] - quint_all[4]) if len(quint_all) == 5 else float("nan"),
        "top10_q_mono_steps": mono_q,
        "diag_F7_full": _window_diag("2023-10-01", "2024-03-31"),
        "diag_F7_2024q1": _window_diag("2024-01-01", "2024-03-31"),
        "diag_F7_acute": _window_diag("2024-01-02", "2024-02-05"),
        "diag_F13_POST": _window_diag("2026-10-08", "2026-12-18"),
        "bootstrap_vs_t2e": boot,
    }


def run_analyze(args: argparse.Namespace) -> None:
    t0 = time.perf_counter()
    out_dir = Path(args.out_dir)
    preds_all = json.loads((out_dir / "preds.json").read_text(encoding="utf-8"))
    t2e_all = json.loads(Path(args.tier2e_preds).read_text(encoding="utf-8"))
    df_t2e = pd.read_parquet(args.tier2e_panel).sort_values("date").reset_index(drop=True)

    # Compute true B4060_robust Top10/Top100 10d realized returns
    rob_df = _compute_b4060_robust_top_returns(Path(args.robust_root), Path(args.panel_dir))
    rob_df.to_parquet(out_dir / "b4060_robust_top_returns.parquet", index=False)
    print(f"[analyze] Computed true B4060_robust Top10/Top100 returns: {len(rob_df)} days", flush=True)

    y_by_date = dict(zip(df_t2e["date"].astype(str), df_t2e["cash_rank_t"].astype(float), strict=True))
    t10_by_date = dict(zip(rob_df["date"].astype(str), rob_df["rob_top10_elig"].astype(float), strict=True))
    t100_by_date = dict(zip(rob_df["date"].astype(str), rob_df["rob_top100_elig"].astype(float), strict=True))

    stats: dict[str, Any] = {}
    # Anchors from tier2e_preds.json (exact B4060_robust baseline!)
    for fs_name, mkey in (("P_style_idx", "cash_rank__P_style_idx__xgb5"), ("P_ALL_5", "cash_rank__P_ALL_5__xgb5")):
        k = f"{fs_name}__xgb_d2_t2e"
        stats[k] = _eval_one_series(k, t2e_all[mkey]["folds"], None, y_by_date, t10_by_date, t100_by_date)
        stats[k]["feature_set"] = fs_name
        stats[k]["family"] = "anchor"

    # All GPU models
    for key, payload in preds_all.items():
        fs_name = payload["feature_set"]
        anchor_key = "cash_rank__P_style_idx__xgb5" if fs_name == "P_style_idx" else "cash_rank__P_ALL_5__xgb5"
        st = _eval_one_series(key, payload["folds"], t2e_all[anchor_key]["folds"], y_by_date, t10_by_date, t100_by_date)
        st["feature_set"] = fs_name
        st["family"] = payload["family"]
        st["seq_len"] = payload["seq_len"]
        st["aux"] = payload["aux"]
        stats[key] = st

    # Separate diagnostic: evaluate raw multi-task aux_prob head vs B4060_robust Top10 < 0
    aux_diag: dict[str, Any] = {}
    for key, payload in preds_all.items():
        if not payload.get("aux"):
            continue
        aux_folds = {
            fn: {**fp, "pred": fp["aux_prob"], **_quantiles_dict(np.asarray(fp["aux_prob"], dtype=np.float64))}
            for fn, fp in payload["folds"].items()
        }
        aux_diag[f"{key}__aux_head"] = _eval_one_series(
            f"{key}__aux_head", aux_folds, None, y_by_date, t10_by_date, t100_by_date
        )

    # Exploratory 50/50 blend: xgb_d2_t2e + best single model per PyTorch family (labeled exploratory!)
    blend_preds: dict[str, Any] = {}
    blend_stats: dict[str, Any] = {}
    for fs_name in FEATURE_SET_NAMES:
        anchor_key = "cash_rank__P_style_idx__xgb5" if fs_name == "P_style_idx" else "cash_rank__P_ALL_5__xgb5"
        af = t2e_all[anchor_key]["folds"]
        for fam in ("resmlp", "gru", "tcn", "transformer", "multitask"):
            cands = [k for k, v in stats.items() if v["feature_set"] == fs_name and v["family"] == fam]
            if not cands:
                continue
            best_k = max(cands, key=lambda kk: stats[kk]["ph10_mean_ic"])
            mf = preds_all[best_k]["folds"]
            bf: dict[str, Any] = {}
            for fn in ALL_FOLDS:
                p_a = np.asarray(af[fn]["pred"], dtype=np.float64)
                p_b = np.asarray(mf[fn]["pred"], dtype=np.float64)
                pm = 0.5 * (p_a + p_b)
                qa = {q: float(af[fn][q]) if q in af[fn] else 0.5 * (float(af[fn]["q40"]) + float(af[fn]["q80"])) for q in ("q20", "q40", "q60", "q80", "q90")}
                qb = {q: float(mf[fn][q]) for q in ("q20", "q40", "q60", "q80", "q90")}
                bf[fn] = {
                    "dates": af[fn]["dates"],
                    "pred": [round(float(v), 6) for v in pm],
                    **{q: round(0.5 * (qa[q] + qb[q]), 6) for q in ("q20", "q40", "q60", "q80", "q90")},
                }
            bkey = f"{fs_name}__blend50_t2e_{preds_all[best_k]['model']}"
            blend_preds[bkey] = {"feature_set": fs_name, "family": "blend_exp", "component": best_k, "folds": bf}
            blend_stats[bkey] = _eval_one_series(bkey, bf, af, y_by_date, t10_by_date, t100_by_date)
            blend_stats[bkey]["feature_set"] = fs_name
            blend_stats[bkey]["family"] = "blend_exp"
            blend_stats[bkey]["component"] = best_k

    # Build broad, unbiased shortlist covering EVERY depth & EVERY model family
    # (explicitly NOT filtered to shallow d2 trees by offline IC/RMSE alone!).
    shortlist: list[dict[str, str]] = []
    seen_names: set[str] = set()

    def _add(name: str, source: str, key: str) -> None:
        if name not in seen_names:
            seen_names.add(name)
            shortlist.append({"name": name, "source": source, "key": key})

    for fs_name in FEATURE_SET_NAMES:
        mkey = "cash_rank__P_style_idx__xgb5" if fs_name == "P_style_idx" else "cash_rank__P_ALL_5__xgb5"
        _add(f"{fs_name}__xgb_d2_t2e", "t2e", mkey)
        if f"{fs_name}__xgb_d2_gpu_fix60" in preds_all:
            _add(f"{fs_name}__xgb_d2_gpu_fix60", "preds", f"{fs_name}__xgb_d2_gpu_fix60")
        if f"{fs_name}__xgb_d2_s_es" in preds_all:
            _add(f"{fs_name}__xgb_d2_s_es", "preds", f"{fs_name}__xgb_d2_s_es")
        # Every depth d in {3, 4, 5, 6, 8} strong-reg: best fixed + ES
        for d in (3, 4, 5, 6, 8):
            fix_c = [
                f"{fs_name}__xgb_d{d}_{t}"
                for t in ("fix60", "fix100")
                if f"{fs_name}__xgb_d{d}_{t}" in stats
            ]
            if fix_c:
                bk = max(fix_c, key=lambda kk: stats[kk]["ph10_mean_ic"])
                _add(bk, "preds", bk)
            ek = f"{fs_name}__xgb_d{d}_es"
            if ek in stats:
                _add(ek, "preds", ek)
        # Default-reg: best overall + extreme overfit control d8_def_fix100
        def_c = [k for k, v in stats.items() if v["feature_set"] == fs_name and v["family"] == "xgb_def"]
        if def_c:
            bk = max(def_c, key=lambda kk: stats[kk]["ph10_mean_ic"])
            _add(bk, "preds", bk)
        if f"{fs_name}__xgb_d8_def_fix100" in stats:
            _add(f"{fs_name}__xgb_d8_def_fix100", "preds", f"{fs_name}__xgb_d8_def_fix100")
        # Lossguide: best fix60 + best es
        for pred_fn in (lambda m: m.endswith("_fix60"), lambda m: m.endswith("_es")):
            lg_c = [
                k for k, v in stats.items()
                if v["feature_set"] == fs_name and v["family"] == "xgb_lg" and pred_fn(preds_all[k]["model"])
            ]
            if lg_c:
                bk = max(lg_c, key=lambda kk: stats[kk]["ph10_mean_ic"])
                _add(bk, "preds", bk)
        # ResMLP: best overall
        rc = [k for k, v in stats.items() if v["feature_set"] == fs_name and v["family"] == "resmlp"]
        if rc:
            bk = max(rc, key=lambda kk: stats[kk]["ph10_mean_ic"])
            _add(bk, "preds", bk)
        # GRU, TCN, Transformer: best L=20 and best L=60
        for fam in ("gru", "tcn", "transformer"):
            for sl in (20, 60):
                sc = [
                    k for k, v in stats.items()
                    if v["feature_set"] == fs_name and v["family"] == fam and v.get("seq_len") == sl
                ]
                if sc:
                    bk = max(sc, key=lambda kk: stats[kk]["ph10_mean_ic"])
                    _add(bk, "preds", bk)
        # MultiTask: best t100_neg and best p10_neg
        for aux_t in ("t100_neg", "p10_neg"):
            mc = [
                k for k, v in stats.items()
                if v["feature_set"] == fs_name and v["family"] == "multitask" and v.get("aux") == aux_t
            ]
            if mc:
                bk = max(mc, key=lambda kk: stats[kk]["ph10_mean_ic"])
                _add(bk, "preds", bk)
        # Best exploratory 50/50 blend (xgb_d2_t2e + best PyTorch)
        bcands = [k for k in blend_stats if blend_stats[k]["feature_set"] == fs_name]
        if bcands:
            bk = max(bcands, key=lambda kk: blend_stats[kk]["ph10_mean_ic"])
            _add(bk, "blend", bk)

    out = {
        "stats": stats,
        "aux_diag": aux_diag,
        "blend_stats": blend_stats,
        "shortlist": shortlist,
        "rob_top10_summary": {
            "n_days": int(rob_df["rob_top10_elig"].notna().sum()),
            "mean_10d": float(rob_df["rob_top10_elig"].mean()),
            "pct_pos": float((rob_df["rob_top10_elig"] > 0).mean()),
        },
    }
    (out_dir / "analysis.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    (out_dir / "blend_preds.json").write_text(json.dumps(blend_preds), encoding="utf-8")

    # Pretty console table
    print(f"\n[analyze] Complete in {time.perf_counter()-t0:.1f}s ({len(stats)} models)")
    hdr = f"{'Model':38s} {'noIC0':>7s} {'p0':>6s} {'ph10':>7s} {'sig':>4s} {'pos':>5s} {'RMSE':>6s} {'T10ph':>7s} {'Q1-Q5':>7s} {'F7q1_e':>6s} {'F13_e':>6s}"
    for fs_name in FEATURE_SET_NAMES:
        print(f"\n=== {fs_name} (const RMSE={stats[f'{fs_name}__xgb_d2_t2e']['ov_rmse_base']:.4f}) ===")
        print(hdr)
        rows = [v for v in stats.values() if v["feature_set"] == fs_name]
        rows.sort(key=lambda r: r["ph10_mean_ic"], reverse=True)
        for r in rows:
            f7e = r["diag_F7_2024q1"].get("avg_exp_q60_90_0", float("nan")) * 100
            f13e = r["diag_F13_POST"].get("avg_exp_q60_90_0", float("nan")) * 100
            print(
                f"{r['key']:38s} {r['no_ic0']:+7.3f} {r['no_p0']:6.3f} {r['ph10_mean_ic']:+7.3f} "
                f"{r['ph10_sig_cnt']:2d}/10 {r['pos_folds']:2d}/13 {r['ov_rmse']:6.4f} "
                f"{r['top10_ph10_mean_ic']:+7.3f} {r['top10_q1_minus_q5']*100:+6.2f}% {f7e:5.1f}% {f13e:5.1f}%"
            )
    print(f"\n[analyze] Backtest shortlist ({len(shortlist)}):")
    for s in shortlist:
        print(" ", s["source"], s["name"])


# ---------------------------------------------------------------------------
# Stage 3: Real backtest-core 14-window x 4-grid x 3-ladder evaluation
# ---------------------------------------------------------------------------
def _bt_worker(args: tuple[Any, ...]) -> tuple[str, dict[str, dict[str, Any]]]:
    fn, out_dir_s, robust_root_s, panel_dir_s, t2e_path_s, raw_dir, status_db, index_dir, dummy_pq, active_grids, shortlist = args
    out_dir = Path(out_dir_s)
    robust_root = Path(robust_root_s)
    panel_dir = Path(panel_dir_s)

    fold = _get_fold(fn, "expanding")
    fi = np.load(robust_root / "fold_index" / f"{fn}.npz", allow_pickle=True)
    d_te, c_te, y_te = fi["dates"], fi["codes"], fi["true_ret"]
    p_exp = _load_seed_preds(robust_root, "exp_fix100", fn, SEEDS_10)
    p_hy = _load_seed_preds(robust_root, "hy_fix60", fn, SEEDS_10)

    needed_ws = sorted({w for _, w, _ in active_grids})
    caches: dict[str, dict[str, Any]] = {}
    days = None
    for w_val in needed_ws:
        sc = _blend_rank_score(p_exp, p_hy, d_te, w_val)
        c_w, d_w = slice_window({"exp_ret": sc, "true_ret": y_te, "dates": d_te, "codes": c_te}, fold.test_start, fold.test_end)
        caches[f"w{int(w_val*100)}"] = c_w
        days = d_w
    assert days is not None

    idx_d, idx_c = load_index(index_dir, DEFAULT_BENCHMARK)
    b_dec = wfe.benchmark_window(idx_d, idx_c, fold.test_start, fold.test_end)
    b_act = wfe.benchmark_window(idx_d, idx_c, str(days[0]), str(days[-1]))
    ctx = wfe.build_fold_execution_context(
        next(iter(caches.values())), fold_name=fn, index_dates=idx_d, raw_market_dir=raw_dir,
        status_db=status_db, st_policy="roster", corporate_actions=True,
        dividend_tax_policy=TAX_POLICY,
    )
    liq_map = _build_liq_map(panel_dir, days, 0.10, 2.0)

    def _liq_fn(day: _date) -> frozenset[str]:
        return liq_map.get(day, frozenset())

    preds_all = json.loads((out_dir / "preds.json").read_text(encoding="utf-8"))
    blend_all = json.loads((out_dir / "blend_preds.json").read_text(encoding="utf-8"))
    t2e_all = json.loads(Path(t2e_path_s).read_text(encoding="utf-8"))
    src_map = {"t2e": t2e_all, "preds": preds_all, "blend": blend_all}

    res: dict[str, dict[str, Any]] = {}

    def _run_one(arm_name: str, wtag: str, thr: int, am: str, emap: dict[_date, float] | None) -> None:
        spec: dict[str, Any] = {"name": arm_name, "threshold": thr, "action_mode": am}
        if emap is not None:
            spec["exposure_lookup"] = emap
        r = _run_arm_on_fold(
            cache=caches[wtag], context=ctx, dummy_pq=dummy_pq, raw_market_dir=raw_dir,
            b_dec=b_dec, b_act=b_act, n_days=len(days), liq_lookup=_liq_fn, arm_spec=spec,
        )
        res[arm_name] = {
            "total_return": float(r["total_return"]),
            "annual": float(r["annual"]),
            "bench_cum": float(b_dec["cumulative"]),
            "excess": float(r["excess"]),
            "sharpe": float(r["sharpe"]),
            "mdd": float(r["mdd"]),
            "stale": int(r["stale"]),
            "price_basis": str(r["price_basis"]),
            "avg_exposure": float(r.get("avg_exposure", 1.0)),
            "pass": bool(r["pass"]),
        }

    for gtag, w_val, thr in active_grids:
        _run_one(f"base__{gtag}", f"w{int(w_val*100)}", thr, "baseline", None)

    for item in shortlist:
        fp = src_map[item["source"]][item["key"]]["folds"][fn]
        dates_l = [_date.fromisoformat(s) for s in fp["dates"]]
        ps = np.asarray(fp["pred"], dtype=np.float64)
        qs = {
            "q20": float(fp["q20"]),
            "q40": float(fp["q40"]),
            "q60": float(fp["q60"]) if "q60" in fp else 0.5 * (float(fp["q40"]) + float(fp["q80"])),
            "q80": float(fp["q80"]),
            "q90": float(fp["q90"]),
        }
        for lname, lo_k, hi_k, fl in LADDERS:
            emap = _make_ramp_map(dates_l, ps, qs[lo_k], qs[hi_k], fl)
            for gtag, w_val, thr in active_grids:
                _run_one(f"{item['name']}__{lname}__{gtag}", f"w{int(w_val*100)}", thr, "max_exposure", emap)
    del preds_all, blend_all, t2e_all, fi, p_exp, p_hy
    gc.collect()
    return fn, res


def _summarize_grid(arm_rows: dict[str, dict[str, Any]]) -> dict[str, Any]:
    rows = [arm_rows[f] for f in FOLD_NAMES_V2]
    out: dict[str, Any] = {
        "pass": int(sum(r["pass"] for r in rows)),
        "pos_exc": int(sum(r["excess"] > 0 for r in rows)),
        "med_ann": float(np.median([r["annual"] for r in rows])),
        "med_exc": float(np.median([r["excess"] for r in rows])),
        "med_mdd": float(np.median([r["mdd"] for r in rows])),
        "med_sharpe": float(np.median([r["sharpe"] for r in rows])),
        "avg_exp": float(np.mean([r["avg_exposure"] for r in rows])),
        "stale": int(sum(r["stale"] for r in rows)),
        "F7_cum": float(arm_rows["F7"]["total_return"]),
        "F7_mdd": float(arm_rows["F7"]["mdd"]),
        "F7_exp": float(arm_rows["F7"]["avg_exposure"]),
    }
    for ef in ("F11", "F12", "F13_POST", "OOD_1M"):
        out[ef] = float(arm_rows[ef]["total_return"]) if ef in arm_rows else float("nan")
    out["F13_exp"] = float(arm_rows["F13_POST"]["avg_exposure"]) if "F13_POST" in arm_rows else float("nan")
    return out


def _compute_offline_vs_e2e_corr(
    shortlist: list[dict[str, str]],
    analysis: dict[str, Any],
    mean_res: dict[str, Any],
) -> dict[str, dict[str, dict[str, float]]]:
    off_all = {**analysis["stats"], **analysis["blend_stats"]}
    off_metrics = ("ph10_mean_ic", "no_ic0", "ov_ic", "ov_rmse", "top10_ph10_mean_ic", "top10_q1_minus_q5")
    e2e_metrics = ("pass", "med_ann", "med_exc", "med_mdd", "med_sharpe", "F7_cum", "F11", "F12", "F13_POST", "OOD_1M")
    out: dict[str, dict[str, dict[str, float]]] = {}
    for lname, _, _, _ in LADDERS:
        l_out: dict[str, dict[str, float]] = {}
        for om in off_metrics:
            l_out[om] = {}
            xs = np.array([float(off_all[it["name"]][om]) for it in shortlist], dtype=np.float64)
            for em in e2e_metrics:
                ys = np.array([float(mean_res[f"{it['name']}__{lname}"][em]) for it in shortlist], dtype=np.float64)
                r, _ = _safe_spearman(xs, ys)
                l_out[om][em] = round(r, 4) if math.isfinite(r) else float("nan")
        out[lname] = l_out
    return out


def run_backtest(args: argparse.Namespace) -> None:
    t0 = time.perf_counter()
    out_dir = Path(args.out_dir)
    analysis = json.loads((out_dir / "analysis.json").read_text(encoding="utf-8"))
    grid_map = {g[0]: g for g in GRIDS}
    if args.grids == "all4":
        active_grids = list(GRIDS)
    else:
        active_grids = [grid_map[g.strip()] for g in args.grids.split(",") if g.strip()]
    if args.bt_list:
        bt_items = json.loads(Path(args.bt_list).read_text(encoding="utf-8"))
    else:
        bt_items = analysis["shortlist"]

    active_folds = [f.strip() for f in args.folds.split(",") if f.strip()] if args.folds else list(ALL_FOLDS)
    n_models = len(bt_items)
    print(
        f"[bt] Evaluating {n_models} models + base x {len(LADDERS)} ladders x "
        f"{len(active_grids)} grids ({[g[0] for g in active_grids]}) x {len(active_folds)} folds "
        f"(workers={args.workers}, status_db={args.status_db})",
        flush=True,
    )

    tasks = [
        (fn, str(out_dir), args.robust_root, args.panel_dir, args.tier2e_preds,
         args.raw_market_dir, args.status_db, args.index_dir, args.new_parquet, active_grids, bt_items)
        for fn in active_folds
    ]
    ckpt_dir = out_dir / f"{Path(args.bt_out).stem}_folds"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    by_fold: dict[str, dict[str, dict[str, Any]]] = {}
    fold_db_used: dict[str, str] = {}
    pending_tasks: list[tuple[Any, ...]] = []
    for t in tasks:
        fn = t[0]
        cp = ckpt_dir / f"{fn}.json"
        if cp.exists() and not args.overwrite:
            payload = json.loads(cp.read_text(encoding="utf-8"))
            if "results" in payload and "status_db_used" in payload:
                by_fold[fn] = payload["results"]
                fold_db_used[fn] = str(payload["status_db_used"])
            else:
                by_fold[fn] = payload
                fold_db_used[fn] = "unknown"
            print(f"[bt] {fn:9s} loaded from checkpoint ({len(by_fold[fn])} evals, db={fold_db_used[fn]})", flush=True)
        else:
            pending_tasks.append(t)

    if args.workers <= 1:
        for t in pending_tasks:
            fn, res = _bt_worker(t)
            by_fold[fn] = res
            fold_db_used[fn] = str(args.status_db)
            (ckpt_dir / f"{fn}.json").write_text(
                json.dumps({"fold": fn, "status_db_used": args.status_db, "results": res}),
                encoding="utf-8",
            )
            print(f"[bt] {fn:9s} done ({len(res)} evals)", flush=True)
    elif pending_tasks:
        with ProcessPoolExecutor(max_workers=min(args.workers, len(pending_tasks))) as pool:
            for fut in as_completed([pool.submit(_bt_worker, t) for t in pending_tasks]):
                fn, res = fut.result()
                by_fold[fn] = res
                fold_db_used[fn] = str(args.status_db)
                (ckpt_dir / f"{fn}.json").write_text(
                    json.dumps({"fold": fn, "status_db_used": args.status_db, "results": res}),
                    encoding="utf-8",
                )
                print(f"[bt] {fn:9s} done ({len(res)} evals)", flush=True)

    keys = sorted(by_fold[FOLD_NAMES_V2[0]].keys())
    by_arm = {k: {fn: by_fold[fn][k] for fn in active_folds} for k in keys}
    grid_sums = {k: _summarize_grid(by_arm[k]) for k in keys}

    mean_res: dict[str, Any] = {}
    base_gs = [grid_sums[f"base__{g}"] for g, _, _ in active_grids]
    mean_res["base"] = {m: float(np.mean([g[m] for g in base_gs])) for m in base_gs[0]}
    for item in bt_items:
        for lname, _, _, _ in LADDERS:
            gs = [grid_sums[f"{item['name']}__{lname}__{g}"] for g, _, _ in active_grids]
            tag = f"{item['name']}__{lname}"
            mean_res[tag] = {
                "model": item["name"],
                "ladder": lname,
                **{m: float(np.mean([g[m] for g in gs])) for m in gs[0]},
                "stale_sum": int(sum(g["stale"] for g in gs)),
            }

    rank_corr = _compute_offline_vs_e2e_corr(bt_items, analysis, mean_res)
    out = {
        "grids": [g[0] for g in active_grids],
        "folds": active_folds,
        "status_db_used": fold_db_used,
        "n_models": n_models,
        "items": bt_items,
        "mean_res": mean_res,
        "offline_vs_e2e_spearman": rank_corr,
        "grid_summaries": grid_sums,
        "by_arm": by_arm,
    }
    out_path = out_dir / args.bt_out
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n[bt] Complete in {time.perf_counter()-t0:.1f}s -> {out_path}", flush=True)
    for lname, _, _, _ in LADDERS:
        print(f"\n=== {len(active_grids)}-grid mean: {lname} ===")
        b = mean_res["base"]
        print(
            f"  {'base (no timing)':46s} pass={b['pass']:.2f} ann={b['med_ann']*100:+5.1f}% "
            f"exc={b['med_exc']*100:+5.1f}p mdd={b['med_mdd']*100:4.1f}% sh={b['med_sharpe']:+.2f} "
            f"exp={b['avg_exp']*100:4.1f}% F7={b['F7_cum']*100:+5.1f}%(dd{b['F7_mdd']*100:.1f}) "
            f"F11={b['F11']*100:+5.1f} F12={b['F12']*100:+5.1f} F13={b['F13_POST']*100:+5.1f} OOD={b['OOD_1M']*100:+5.1f}"
        )
        ranked = sorted(
            bt_items,
            key=lambda it: (mean_res[f"{it['name']}__{lname}"]["pass"], mean_res[f"{it['name']}__{lname}"]["med_sharpe"]),
            reverse=True,
        )
        for item in ranked:
            r = mean_res[f"{item['name']}__{lname}"]
            print(
                f"  {item['name']:46s} pass={r['pass']:.2f} ann={r['med_ann']*100:+5.1f}% "
                f"exc={r['med_exc']*100:+5.1f}p mdd={r['med_mdd']*100:4.1f}% sh={r['med_sharpe']:+.2f} "
                f"exp={r['avg_exp']*100:4.1f}% F7={r['F7_cum']*100:+5.1f}%(dd{r['F7_mdd']*100:.1f}) "
                f"F11={r['F11']*100:+5.1f} F12={r['F12']*100:+5.1f} F13={r['F13_POST']*100:+5.1f} OOD={r['OOD_1M']*100:+5.1f}"
            )
    print("\n=== Offline vs End-to-End Spearman rank correlation ===")
    for lname, _, _, _ in LADDERS:
        print(f"  [{lname}]")
        for om, d in rank_corr[lname].items():
            print(
                f"    {om:18s}: pass={d['pass']:+.2f} ann={d['med_ann']:+.2f} exc={d['med_exc']:+.2f} "
                f"mdd={d['med_mdd']:+.2f} sh={d['med_sharpe']:+.2f} F7={d['F7_cum']:+.2f} "
                f"F11={d['F11']:+.2f} F12={d['F12']:+.2f} F13={d['F13_POST']:+.2f} OOD={d['OOD_1M']:+.2f}"
            )


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="GPU deep-model & sequence cash-timing experiment on B4060_robust")
    p.add_argument("--stage", choices=("train", "analyze", "backtest", "all"), required=True)
    p.add_argument("--tier2e-panel", default=DEFAULT_TIER2E_PANEL)
    p.add_argument("--tier2e-preds", default=DEFAULT_TIER2E_PREDS)
    p.add_argument("--robust-root", default=DEFAULT_ROBUST_ROOT)
    p.add_argument("--panel-dir", default=DEFAULT_PANEL_DIR)
    p.add_argument("--raw-market-dir", default=DEFAULT_RAW_MARKET_DIR)
    p.add_argument("--status-db", default=DEFAULT_STATUS_DB)
    p.add_argument("--index-dir", default=DEFAULT_INDEX_DIR)
    p.add_argument("--new-parquet", default=DEFAULT_NEW_PARQUET)
    p.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    p.add_argument("--only", default="", help="Comma-separated model names for smoke/subset runs")
    p.add_argument("--feature-sets", default="", help="Comma-separated feature set names")
    p.add_argument("--max-epochs", type=int, default=60)
    p.add_argument("--patience", type=int, default=12)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--grids", default="all4", help="'all4' or comma-separated subset like w40_t1000")
    p.add_argument("--folds", default="", help="Optional comma-separated fold subset")
    p.add_argument("--bt-list", default="", help="Optional JSON file overriding analysis shortlist")
    p.add_argument("--bt-out", default="backtest_summary.json")
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args(argv)

    if args.stage in ("train", "all"):
        run_train(args)
    if args.stage in ("analyze", "all"):
        run_analyze(args)
    if args.stage in ("backtest", "all"):
        run_backtest(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
