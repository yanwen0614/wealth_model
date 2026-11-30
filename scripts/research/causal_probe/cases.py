"""Positive comparisons and named faults over private synthetic inputs."""
from __future__ import annotations

import json
import sys
from pathlib import Path

from .compare import equal_features, equal_training, labels, safe_prefix_labels
from .contracts import CUT, TEST, TRAIN, VAL, digest, require
from .datasets import build


def load_inputs(out: Path):
    import pandas as pd

    manifest = json.loads((out / "inputs.json").read_text(encoding="utf-8"))
    require(set(manifest) == {"base", "future_poison", "train_cut", "prefix_poison"},
            "fixture_manifest", "unexpected variant names")
    paths, frames = {}, {}
    for name, item in manifest.items():
        path = out / (name + ".parquet")
        require(item["file"] == path.name and path.resolve().parent == out.resolve(),
                "fixture_path", name)
        require(path.stat().st_size == item["size"] <= 16 * 1024**2 and digest(path) == item["sha256"],
                "fixture_identity", name)
        paths[name] = path
        frames[name] = pd.read_parquet(path)
        require(len(frames[name]) == item["rows"] <= 5000, "fixture_rows", name)
    return paths, frames


def run_case(out: Path, case: str, report: dict) -> None:
    import numpy as np
    import pandas as pd
    import pyarrow as pa
    import pyarrow.parquet as pq
    import torch

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    report["runtime"] = {"python": sys.version, "torch": torch.__version__, "numpy": np.__version__,
                         "pandas": pd.__version__, "pyarrow": pa.__version__, "device": "cpu",
                         "torch_threads": torch.get_num_threads()}
    paths, frames = load_inputs(out)
    allowed = {path.resolve() for path in paths.values()}
    traces = report.setdefault("datasets", {})

    def create(name, span=TRAIN, role="training", fault="none", scaler=None):
        key = name + "_" + role + "_" + span[0] + "_" + fault
        trace = traces.setdefault(key, {})
        return build(paths[name], frames[name], span, role, allowed, trace, fault=fault, scaler=scaler)

    if case in {"context58", "end_extra"}:
        create("base", fault=case)
        require(False, "fault_not_detected", case)
    if case == "feature_shift":
        for name in ("base", "prefix_poison"):
            frame = frames[name].copy()
            frame["roe"] = frame.groupby("code", sort=False)["roe"].shift(-1)
            path = out / ("private_shift_" + name + ".parquet")
            pq.write_table(pa.Table.from_pandas(frame, preserve_index=False), path, row_group_size=73)
            require(path.stat().st_size <= 16 * 1024**2, "fixture_budget", name)
            paths[name], frames[name] = path, frame
            allowed.add(path.resolve())
        left, right = create("base"), create("prefix_poison")
        equal_features(left, right, CUT)
        require(False, "fault_not_detected", case)
    baseline = create("base")
    report["future_end_isolation"] = equal_training(baseline, create("future_poison"))
    report["physical_truncation"] = equal_training(baseline, create("train_cut"))
    prefix = create("prefix_poison")
    report["prefix_features"] = {"bitwise_equal_rows": equal_features(baseline, prefix, CUT)}
    report["safe_prefix_labels"] = safe_prefix_labels(baseline, prefix, frames["base"], frames["prefix_poison"], TRAIN)
    validation = create("base", VAL, "validation", scaler=baseline.scaler_stats)
    evaluation = create("base", TEST, "evaluation", scaler=baseline.scaler_stats)
    sets = [set(labels(ds)) for ds in (baseline, validation, evaluation)]
    require(not (sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2]),
            "label_role_disjoint", "complete role label-key sets overlap")
    report["label_role_counts"] = dict(zip(("training", "validation", "evaluation"), map(len, sets), strict=True))
    report["coverage"] = {"reader": True, "real_ParquetDataset_F80": True,
        "tensor_getitem_CPU": True, "real_train_loop_or_dataloader": False,
        "physical_trace": "ParquetFile row-group decode calls; not OS syscall evidence",
        "feature_label_trace": "full oracle-selected rows, window keys, feature/price/contributor dependencies"}
