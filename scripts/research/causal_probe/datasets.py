"""Real CPU ParquetDataset checks; no model, optimizer, train loop or checkpoint."""
from __future__ import annotations

from pathlib import Path

from .contracts import HORIZON, ROOT, SEQ, require
from .observe import observe_reader
from .oracle import day, expected_windows, select_rows


def config_for(path: Path, span: tuple[str, str], role: str):
    from data.dataset import ParquetDataConfig
    from data.schema import APPROVED_RAW_FEATURES

    return ParquetDataConfig(parquet_path=str(path), start_date=span[0], end_date=span[1],
        seq_len=SEQ, horizon=HORIZON, normalize="relative", label_mode="excess", role=role,
        feature_cols=list(APPROVED_RAW_FEATURES), cs_rank=True, mkt_factors=True,
        cache_enabled=False, max_codes=None, max_windows_per_code=None, num_workers=0,
        batch_size=32, exclude_codes=False, scaler_path=None)


def inspect_dataset(ds, frame, span: tuple[str, str]) -> dict:
    import numpy as np

    from data.schema import APPROVED_RAW_FEATURES, DEFAULT_CS_RANK_FEATURES, DEFAULT_MKT_FACTOR_FEATURES

    expected = expected_windows(select_rows(frame.to_dict("records"), *span))
    wanted = expected["windows"]
    actual = [(str(code), day(ds.groups[code]["kline_time"][s + SEQ - 1])) for code, s in ds.index]
    require(len(actual) == len(set(actual)) and set(actual) == set(wanted),
            "window_keys", f"full expected={len(wanted)} actual={len(actual)}")
    columns = list(APPROVED_RAW_FEATURES) + ["g9_observed_mask"]
    columns += ["cs_" + col for col in DEFAULT_CS_RANK_FEATURES] + list(DEFAULT_MKT_FACTOR_FEATURES)
    require(ds.num_features == 80 and list(ds.feature_cols_out) == columns, "F80_schema", str(ds.num_features))
    require(set(ds.groups) == set(expected["groups"]), "group_keys", "retained group keys")
    dependencies = []
    for code, group in ds.groups.items():
        wanted_dates = [day(row["kline_time"]) for row in expected["groups"][code]]
        require([day(t) for t in group["kline_time"]] == wanted_dates, "group_order", code)
        require(np.isfinite(group["features"]).all(), "finite_features", code)
    for code, s in ds.index:
        group = ds.groups[code]
        key = (str(code), day(group["kline_time"][s + SEQ - 1]))
        oracle = wanted[key]
        pos = s + SEQ - 1
        dates = [day(t) for t in group["kline_time"][s:s + SEQ]]
        require(dates == oracle["feature_dates"], "feature_dependencies", str(key))
        require(span[0] <= key[1] <= span[1] and max(oracle["price_dates"]) <= span[1],
                "label_boundary", str(key))
        label = float(group["future_ret"][pos])
        require(abs(label - oracle["excess_label"]) <= 1e-7, "excess_label",
                f"{key} actual={label!r} expected={oracle['excess_label']!r}")
        discrete = int(np.digitize(oracle["excess_before_float32"], ds.bins))
        require(int(group["discrete"][pos]) == discrete, "discrete_label", str(key))
        dependencies.append(oracle)
    require(bool(actual), "nonvacuous_windows", str(span))
    return {"window_count": len(actual), "windows": dependencies, "feature_columns": columns,
            "group_count": len(ds.groups), "real_dataset": True}


def build(path: Path, frame, span, role, allowed, trace, *, fault="none", scaler=None):
    import data.dataset
    import data.reader
    from data.dataset import ParquetDataset

    require(Path(data.dataset.__file__).resolve() == ROOT / "data/dataset.py"
            and Path(data.reader.__file__).resolve() == ROOT / "data/reader.py",
            "production_module_path", "dataset/reader must load from the frozen checkout")
    cfg = config_for(path, span, role)
    trace["request"] = {"path": str(path), "start": span[0], "end": span[1], "role": role}
    with observe_reader(frame, cfg, allowed, trace, fault):
        dataset = ParquetDataset(cfg, scaler_stats=scaler)
    trace["feature_and_label_dependencies"] = inspect_dataset(dataset, frame, span)
    # Exercise the actual Dataset tensor boundary without constructing a model/loader.
    for index in sorted({0, len(dataset) // 2, len(dataset) - 1}):
        x, _y, _ret = dataset[index]
        require(tuple(x.shape) == (80, 60) and x.device.type == "cpu" and str(x.dtype) == "torch.float32",
                "tensor_boundary", str(index))
    trace["tensor_samples_checked"] = sorted({0, len(dataset) // 2, len(dataset) - 1})
    return dataset
