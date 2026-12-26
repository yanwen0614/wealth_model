"""Build a single-pass F80 relative-normalized feature cache for 2019-10-01..2025-09-30."""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from config.defaults import DEFAULT_PARQUET
from data.dataset import ParquetDataConfig, ParquetDataset


def main() -> None:
    t0 = time.perf_counter()
    out_path = Path("logs/f80_cache_2019_2025.npz")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    cfg = ParquetDataConfig(
        parquet_path=DEFAULT_PARQUET,
        seq_len=60,
        horizon=10,
        normalize="relative",
        label_mode="excess",
        cs_rank=True,
        mkt_factors=True,
        start_date="2019-10-01",
        end_date="2025-09-30",
        role="evaluation",
        require_labels=False,
        cache_enabled=False,
    )
    ds = ParquetDataset(cfg)
    n = len(ds.index)
    seq_len = ds.config.seq_len
    first_code = ds.index[0][0]
    n_feat = ds.groups[first_code]["features"].shape[1]

    print(f"Extracting {n} samples x {n_feat} features (plus 5d/20d rolling mean of cs/P)...")
    # Store raw 80 features + 5d mean of first 53 features + 20d mean of cs_rank (16) = 80 + 16 + 16?
    # Actually let's compute 5d and 20d mean of the 16 cs_rank features (cols 53:69) + 5d mean of P+R (cols 0:34)
    # Keep it clean: store exact 80 features, plus 16 cs_rank 5d-diff and 16 cs_rank 20d-mean!
    x = np.empty((n, n_feat), dtype=np.float32)
    x_cs5 = np.empty((n, 16), dtype=np.float32)
    x_cs20 = np.empty((n, 16), dtype=np.float32)
    y = np.empty(n, dtype=np.float32)
    dates = np.empty(n, dtype="datetime64[us]")
    codes = np.empty(n, dtype=object)

    for i, (code, s) in enumerate(ds.index):
        g = ds.groups[code]
        pos = s + seq_len - 1
        feat = g["features"]
        x[i] = feat[pos]
        # cs_rank columns are at indices 53..69 (52 raw + 1 mask = 53, then 16 cs_rank)
        x_cs5[i] = feat[pos - 4: pos + 1, 53:69].mean(axis=0)
        x_cs20[i] = feat[pos - 19: pos + 1, 53:69].mean(axis=0)
        y[i] = g["future_ret"][pos]
        dates[i] = g["kline_time"][pos]
        codes[i] = code

    np.savez(
        out_path,
        x=x,
        x_cs5=x_cs5,
        x_cs20=x_cs20,
        y=y,
        dates=dates,
        codes=codes.astype("<U9"),
    )
    elapsed = time.perf_counter() - t0
    print(f"Saved {out_path} ({n} rows) in {elapsed:.1f}s")


if __name__ == "__main__":
    main()
