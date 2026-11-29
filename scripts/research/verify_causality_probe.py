"""Strict causality & zero-lookahead truncation probe on past_only_v1 + F71 features + model inference."""
from __future__ import annotations

import time

import numpy as np
import torch
import xgboost as xgb

from config.defaults import DEFAULT_PARQUET
from data.dataset import ParquetDataConfig, ParquetDataset
from data.schema import APPROVED_RAW_FEATURES, DEFAULT_CS_RANK_FEATURES
from scripts.research.walkforward_train import FINANCIAL_FEATURES

F71_RAW = [c for c in APPROVED_RAW_FEATURES if c not in FINANCIAL_FEATURES]
F71_CS = [c for c in DEFAULT_CS_RANK_FEATURES if c not in FINANCIAL_FEATURES]


def _extract_map(ds: ParquetDataset) -> tuple[dict[tuple[str, str], np.ndarray], np.ndarray]:
    seq_len = ds.config.seq_len
    n = len(ds.index)
    n_feat = ds.groups[ds.index[0][0]]["features"].shape[1]
    feats = np.empty((n, n_feat), dtype=np.float32)
    mapping: dict[tuple[str, str], int] = {}
    for i, (code, s) in enumerate(ds.index):
        g = ds.groups[code]
        pos = s + seq_len - 1
        feats[i] = g["features"][pos]
        dt_str = str(np.datetime64(g["kline_time"][pos], "D"))
        mapping[(code, dt_str)] = i
    return mapping, feats


def main() -> None:
    t0 = time.perf_counter()
    start_date = "2025-04-01"
    cut_date = "2025-06-30"
    full_end = "2026-09-30"

    print(f"Building truncated dataset ({start_date}..{cut_date}, F71, past_only_v1)...", flush=True)
    ds_cut = ParquetDataset(ParquetDataConfig(
        parquet_path=DEFAULT_PARQUET,
        seq_len=60, horizon=10,
        feature_cols=F71_RAW,
        normalize="relative", label_mode="excess",
        cs_rank=True, cs_rank_features=F71_CS,
        mkt_factors=True,
        start_date=start_date, end_date=cut_date,
        role="evaluation", require_labels=False,
        cache_enabled=False, context_membership="past_only_v1",
    ))

    print(f"Building full future dataset ({start_date}..{full_end}, F71, past_only_v1)...", flush=True)
    ds_full = ParquetDataset(ParquetDataConfig(
        parquet_path=DEFAULT_PARQUET,
        seq_len=60, horizon=10,
        feature_cols=F71_RAW,
        normalize="relative", label_mode="excess",
        cs_rank=True, cs_rank_features=F71_CS,
        mkt_factors=True,
        start_date=start_date, end_date=full_end,
        role="evaluation", require_labels=False,
        cache_enabled=False, context_membership="past_only_v1",
    ))

    map_cut, feat_cut = _extract_map(ds_cut)
    map_full, feat_full = _extract_map(ds_full)

    # Verify exact key equality for all dates <= cut_date
    keys_cut = set(map_cut.keys())
    keys_full_pre = {k for k in map_full if k[1] <= cut_date}
    missing = keys_cut - keys_full_pre
    extra = keys_full_pre - keys_cut
    print(f"Keys <= {cut_date}: cut={len(keys_cut)}, full_pre={len(keys_full_pre)}, missing={len(missing)}, extra={len(extra)}")
    assert not missing and not extra, f"Universe mismatch! missing={len(missing)}, extra={len(extra)}"

    ordered_keys = sorted(keys_cut)
    idx_cut = [map_cut[k] for k in ordered_keys]
    idx_full = [map_full[k] for k in ordered_keys]
    a = feat_cut[idx_cut]
    b = feat_full[idx_full]
    assert a.shape[1] == 71, f"Expected 71 features, got {a.shape[1]}"

    diff = np.abs(a - b)
    # Treat NaN==NaN cleanly
    both_nan = np.isnan(a) & np.isnan(b)
    nan_mismatch = int((np.isnan(a) ^ np.isnan(b)).sum())
    max_abs_diff = float(np.max(np.where(both_nan, 0.0, diff)))
    print(f"Feature shape={a.shape} | nan_mismatch={nan_mismatch} | max_abs_diff={max_abs_diff:.12g}")
    assert nan_mismatch == 0 and max_abs_diff == 0.0, "Feature lookahead detected!"

    # Also test XGBoost & PyTorch MLP inference determinism under truncation
    rng = np.random.default_rng(42)
    y_dummy = rng.normal(0.0, 0.3, size=len(a)).astype(np.float32)
    xgb_m = xgb.XGBRegressor(n_estimators=20, max_depth=4, tree_method="hist", device="cuda", random_state=42)
    xgb_m.fit(a[:5000], y_dummy[:5000])
    px_a = xgb_m.predict(a)
    px_b = xgb_m.predict(b)
    xgb_diff = float(np.max(np.abs(px_a - px_b)))

    mlp = torch.nn.Sequential(torch.nn.Linear(71, 64), torch.nn.LayerNorm(64), torch.nn.SiLU(), torch.nn.Linear(64, 1)).eval()
    with torch.no_grad():
        pm_a = mlp(torch.from_numpy(np.nan_to_num(a, 0.0))).numpy()
        pm_b = mlp(torch.from_numpy(np.nan_to_num(b, 0.0))).numpy()
    mlp_diff = float(np.max(np.abs(pm_a - pm_b)))

    print(f"Inference max_abs_diff: xgb={xgb_diff:.12g}, mlp={mlp_diff:.12g}")
    assert xgb_diff == 0.0 and mlp_diff == 0.0
    print(f"CAUSALITY TRUNCATION PROBE PASSED (bitwise 0.0 diff) in {time.perf_counter()-t0:.1f}s")


if __name__ == "__main__":
    main()
