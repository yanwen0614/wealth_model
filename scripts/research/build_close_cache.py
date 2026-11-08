"""构建面值过滤所需的原始收盘价缓存（未复权价，元/股）。

来源：``Z:/dev/kline/day/{code}.parquet`` 的 ``close`` 列（原始价）。
区间 2021-01-04 ~ 2025-10-31 覆盖八折信号窗（F1 起 2021-10）及其 20 日回看。

产物：``<repo>/tmp/raw_close_2021_2025.parquet``（``code`` / ``date`` / ``raw_close``）。
"""
from __future__ import annotations

import argparse
import glob
import time
from pathlib import Path

import pandas as pd

RAW_KLINE_DIR = "Z:/dev/kline/day"
START = "2021-01-01"
END = "2025-10-31"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(
        Path(__file__).resolve().parents[2] / "tmp" / "raw_close_2021_2025.parquet"))
    args = ap.parse_args()

    files = sorted(glob.glob(f"{RAW_KLINE_DIR}/*.parquet"))
    print(f"scanning {len(files)} files...", flush=True)
    rows = []
    t0 = time.perf_counter()
    for i, path in enumerate(files, 1):
        try:
            frame = pd.read_parquet(path, columns=["code", "kline_time", "close"])
        except Exception as exc:  # noqa: BLE001
            print(f"  skip {path}: {exc}", flush=True)
            continue
        frame["kline_time"] = pd.to_datetime(frame["kline_time"]).dt.normalize()
        frame = frame[(frame["kline_time"] >= START) & (frame["kline_time"] <= END)]
        if len(frame):
            rows.append(frame)
        if i % 500 == 0:
            print(f"  {i}/{len(files)} {time.perf_counter()-t0:.0f}s", flush=True)

    out = pd.concat(rows, ignore_index=True).rename(
        columns={"kline_time": "date", "close": "raw_close"})
    out["code"] = out["code"].astype(str)
    out["raw_close"] = pd.to_numeric(out["raw_close"], errors="coerce")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(args.out, index=False)
    print(f"saved {args.out}: rows={len(out)} codes={out['code'].nunique()} "
          f"{out['date'].min().date()}~{out['date'].max().date()} "
          f"({time.perf_counter()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
