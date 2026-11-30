"""Deterministic synthetic raw values, never a production data export."""
from __future__ import annotations

from pathlib import Path

from .contracts import CUT, TRAIN, digest, require, write_json


def make_frame():
    import numpy as np
    import pandas as pd

    from data.schema import APPROVED_RAW_FEATURES, FEATURE_GROUPS

    rows = []
    days = pd.bdate_range("2019-05-01", "2021-03-31")
    for ci, code in enumerate(("SYN_A", "SYN_B", "SYN_C", "SYN_D", "SYN_E", "SYN_F")):
        for di, day in enumerate(days):
            date = day.date().isoformat()
            if code == "SYN_C" and date < "2019-09-02":
                continue
            if code == "SYN_D" and date > "2019-09-27":
                continue
            if code == "SYN_E" and date < "2020-04-01":
                continue
            if code == "SYN_F" and "2019-09-20" < date < "2020-10-01":
                continue
            close = 12 + ci + di * 0.015 + 0.1 * np.sin(di * 0.31 + ci)
            trading = not (code == "SYN_B" and "2019-07-01" <= date <= "2019-09-06")
            trading = trading and not (code == "SYN_B" and di % 19 == 0)
            row = {"code": code, "kline_time": day, "is_trading": trading,
                   "volume": 200000 + ci * 1000 + di * 20, "TOT_SHARE": 5000 + ci * 10,
                   "amount": close * 200000}
            for j, col in enumerate(APPROVED_RAW_FEATURES):
                if col in FEATURE_GROUPS["P"]:
                    row[col] = close * (1 + 0.001 * j)
                elif col in FEATURE_GROUPS["N"]:
                    row[col] = ((di + ci + j) % 23) / 23
                else:
                    row[col] = 0.01 + 0.002 * np.sin(di * 0.17 + ci + j)
            row.update(close=close, open=close * (1 + 0.003 * np.sin(di + ci)),
                       high=close * 1.02, low=close * 0.98)
            if di % 29 == 0:
                row["margin_balance_ratio_raw"] = np.nan
            if not trading:
                for col in APPROVED_RAW_FEATURES:
                    row[col] = np.nan
            rows.append(row)
    return pd.DataFrame(rows).sort_values(["kline_time", "code"]).reset_index(drop=True)


def poison_after(frame, cutoff: str):
    import numpy as np

    from data.schema import APPROVED_RAW_FEATURES

    out = frame.copy()
    future = out["kline_time"] > cutoff
    for j, col in enumerate(APPROVED_RAW_FEATURES):
        out.loc[future, col] = np.nan if j % 7 == 0 else (j + 1) * 31.0
    out.loc[future, "TOT_SHARE"] = 1.0
    out.loc[future, "volume"] = 90000000.0
    out.loc[future, "is_trading"] = True
    out = out[~(future & out["code"].isin(["SYN_E", "SYN_F"]))]
    return out.reset_index(drop=True)


def prepare_inputs(out: Path) -> dict:
    import pyarrow as pa
    import pyarrow.parquet as pq

    frame = make_frame()
    variants = {"base": frame, "future_poison": poison_after(frame, TRAIN[1]),
                "train_cut": frame[frame["kline_time"] <= TRAIN[1]],
                "prefix_poison": poison_after(frame, CUT)}
    manifest = {}
    for name, data in variants.items():
        path = out / (name + ".parquet")
        pq.write_table(pa.Table.from_pandas(data, preserve_index=False), path, row_group_size=73)
        require(len(data) <= 5000 and path.stat().st_size <= 16 * 1024**2,
                "fixture_budget", name)
        manifest[name] = {"file": path.name, "rows": len(data), "size": path.stat().st_size,
                          "sha256": digest(path)}
    write_json(out / "inputs.json", manifest)
    return manifest
