"""Build single-pass causal F71 (no financial features) + past_only_v1 cache for 2019-10-01..2026-09-30."""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from config.defaults import DEFAULT_PARQUET
from data.dataset import ParquetDataConfig, ParquetDataset
from data.schema import APPROVED_RAW_FEATURES, DEFAULT_CS_RANK_FEATURES
from scripts.research.walkforward_train import FINANCIAL_FEATURES

F71_RAW = [c for c in APPROVED_RAW_FEATURES if c not in FINANCIAL_FEATURES]
F71_CS = [c for c in DEFAULT_CS_RANK_FEATURES if c not in FINANCIAL_FEATURES]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="logs/f71_pastonly_cache_2019_2026.npz")
    parser.add_argument(
        "--recompute-panel", action="store_true",
        help="Force past_only_v1 to recompute cs/mkt locally instead of consuming upstream panel columns.",
    )
    args = parser.parse_args()

    t0 = time.perf_counter()
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    cfg = ParquetDataConfig(
        parquet_path=DEFAULT_PARQUET,
        seq_len=60,
        horizon=10,
        feature_cols=F71_RAW,
        normalize="relative",
        label_mode="excess",
        cs_rank=True,
        cs_rank_features=F71_CS,
        mkt_factors=True,
        start_date="2019-10-01",
        end_date="2026-09-30",
        role="evaluation",
        require_labels=False,
        cache_enabled=False,
        context_membership="past_only_v1",
        use_precomputed_panel=not args.recompute_panel,
    )
    ds = ParquetDataset(cfg)
    n = len(ds.index)
    seq_len = ds.config.seq_len
    first_code = ds.index[0][0]
    n_feat = ds.groups[first_code]["features"].shape[1]
    assert n_feat == 71, f"Expected 71 features, got {n_feat}"
    print(
        f"Precomputed panel: cs={len(ds.precomputed_cs_cols)} "
        f"mkt={len(ds.precomputed_mkt_cols)} g9_mask={ds.precomputed_g9_mask}",
        flush=True,
    )

    print(f"Extracting {n} samples x {n_feat} features (F71 + past_only_v1, 2019-10~2026-09)...", flush=True)
    x = np.empty((n, n_feat), dtype=np.float32)
    y = np.empty(n, dtype=np.float32)
    dates = np.empty(n, dtype="datetime64[us]")
    codes = np.empty(n, dtype=object)

    for i, (code, s) in enumerate(ds.index):
        g = ds.groups[code]
        pos = s + seq_len - 1
        x[i] = g["features"][pos]
        y[i] = g["future_ret"][pos]
        dates[i] = g["kline_time"][pos]
        codes[i] = code

    np.savez(out_path, x=x, y=y, dates=dates, codes=codes.astype("<U9"))
    print(f"Saved {out_path} ({n} rows x {n_feat} cols) in {time.perf_counter()-t0:.1f}s")


if __name__ == "__main__":
    main()
