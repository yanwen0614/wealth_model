"""Context selection through ordinary parquet loaders on a private fixture."""

import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

import train
from data.dataset import ParquetDataset
from scripts import eval_bins_mapping
from scripts.research import walkforward_train as wf
from tests.unit.data.test_portfolio_episode_inputs import synthetic_frame


class TestWalkforwardContextMembership(unittest.TestCase):
    def test_cache_options_are_rejected_before_dataset_or_artifact_access(self):
        with tempfile.TemporaryDirectory() as root:
            for cache_args in ([], ["--no_cache", "--rebuild_cache"], ["--no_cache", "--cache_dir", root]):
                with self.subTest(cache_args=cache_args), self.assertRaisesRegex(ValueError, "dataset caches"):
                    wf.main(["--fold", "F3", "--fold-set", "v2", "--train_protocol", "half_year",
                             "--out-root", root, "--parquet", "missing.parquet",
                             "--context-membership", "past_only_v1", *cache_args])
            self.assertEqual(list(Path(root).iterdir()), [])

    def test_future_members_do_not_change_past_only_early_cross_sections(self):
        frame = synthetic_frame().drop(columns=["_source_row", "_transform_context", "future_ret", "label_valid"])
        extra = frame.loc[frame.code == "H"].iloc[[-1]].copy()
        extra["kline_time"] = pd.Timestamp("2021-04-08")
        newcomer = pd.concat([frame, extra.assign(code="NEW")], ignore_index=True)
        future = pd.concat([newcomer, extra], ignore_index=True)
        start, end = "2021-03-01", "2021-04-10"

        with tempfile.TemporaryDirectory() as root:
            tensors = {}
            for name, rows in (("before", frame), ("newcomer", newcomer), ("after", future)):
                parquet = str(Path(root) / f"{name}.parquet")
                pq.write_table(pa.Table.from_pandas(rows, preserve_index=False), parquet, row_group_size=37)
                for past in (False, True):
                    cfg = train.make_default_config()
                    options = ["--context-membership", "past_only_v1"] if past else []
                    args = train.parse_args(["--parquet", parquet, "--train_start", start,
                                             "--train_end", end, "--no_cache", *options])
                    train.apply_args_to_config(cfg, args)
                    data_cfg = train.build_parquet_data_config(cfg)
                    data_cfg.start_date, data_cfg.end_date, data_cfg.role = start, end, "training"
                    # The reader attaches the arrays and scaler to the dataset at runtime.
                    raw = cast(Any, ParquetDataset(data_cfg))
                    validation = ParquetDataset(replace(data_cfg, role="validation"), raw.scaler_stats)
                    cfg["preprocessing"] = {"mode": "relative", "feature_cols": raw.feature_cols,
                                            "feature_cols_out": raw.feature_cols_out}
                    if past:
                        cfg["preprocessing"]["context_membership"] = "past_only_v1"
                    eval_args = SimpleNamespace(parquet=parquet, seq_len=60, horizon=10, num_workers=0,
                                                batch_size=16, max_codes=0, max_windows_per_code=None,
                                                val_start=start, val_end=end, inference_only=True)
                    checkpoint = Path(root) / "best_model.pth"
                    sidecar = {key: cfg[key] for key in ("CS_RANK", "MKT_FACTORS", "LABEL_MODE", "preprocessing")}
                    if past:
                        sidecar["CONTEXT_MEMBERSHIP"] = cfg["CONTEXT_MEMBERSHIP"]
                    checkpoint.with_name("config.json").write_text(json.dumps(sidecar), encoding="utf-8")
                    preprocessing = eval_bins_mapping.load_eval_preprocessing(str(checkpoint))
                    _, evaluated = eval_bins_mapping.build_val_loader(eval_args, preprocessing)
                    self.assertEqual(evaluated.config.context_membership, data_cfg.context_membership)
                    self.assertFalse(evaluated.config.cache_enabled)
                    traces = []
                    for dataset in cast(tuple[Any, ...], (raw, validation, evaluated)):
                        self.assertEqual(dataset.num_features, 80)
                        self.assertNotIn("NEW", dataset.groups)
                        group = dataset.groups["A"]
                        early = group["kline_time"] <= np.datetime64(start)
                        self.assertEqual(int(early.sum()), 60)
                        traces.append(group["features"][early])
                    np.testing.assert_array_equal(traces[0], traces[1])
                    np.testing.assert_array_equal(traces[0], traces[2])
                    tensors[name, past] = traces[0]

        for past in (False, True):
            np.testing.assert_array_equal(tensors["before", past], tensors["newcomer", past])
        np.testing.assert_array_equal(tensors["before", True], tensors["after", True])
        self.assertFalse(np.array_equal(tensors["before", False], tensors["after", False]))
