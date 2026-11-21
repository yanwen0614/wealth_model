"""Context selection through ordinary parquet loaders on a private fixture."""

import json
import tempfile
import unittest
from contextlib import redirect_stderr
from dataclasses import replace
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import patch

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

import train
from data.dataset import ParquetDataset
from scripts import eval_bins_mapping, run_eval_pipeline
from scripts.research import walkforward_train as wf
from scripts.research.walkforward_folds_v2 import get_fold_v2_for_protocol
from tests.unit.data.test_portfolio_episode_inputs import synthetic_frame


class TestWalkforwardContextMembership(unittest.TestCase):
    def test_context_cli_is_walkforward_only(self):
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit) as caught:
            train.parse_args(["--context-membership", "past_only_v1"])
        self.assertEqual(caught.exception.code, 2)

    def test_past_only_f80_requires_isolated_and_unused_run(self):
        args = ["--fold", "F3", "--fold-set", "v2", "--train_protocol", "half_year",
                "--parquet", "missing.parquet", "--context-membership", "past_only_v1", "--no_cache"]
        default_root = wf.resolve_out_root("v2", "half_year", None)
        for extra in ([], ["--out-root", default_root]):
            with self.subTest(extra=extra), self.assertRaisesRegex(ValueError, "独立 --out-root"):
                wf.main([*args, *extra])

        with tempfile.TemporaryDirectory() as root:
            opts, base = wf._parse([*args, "--out-root", root])
            fold = get_fold_v2_for_protocol("F3", "half_year")
            run = Path(root) / "F3" / "run_s42"
            with (patch.object(wf, "assert_run_dir_identity", side_effect=lambda path, *a, **kw:
                               path.mkdir(parents=True)), patch.object(wf, "_setup_logging") as setup):
                with self.assertRaisesRegex(ValueError, "请选择新的运行目录"):
                    wf.train_fold(fold, base, opts)
                setup.assert_not_called()
            self.assertEqual(list(run.iterdir()), [])
            old_weights = run / "best_model.pth"
            old_weights.write_bytes(b"old weights")
            with self.assertRaisesRegex(ValueError, "拒绝覆盖"):
                wf.train_fold(fold, base, opts)
            self.assertEqual(old_weights.read_bytes(), b"old weights")
            self.assertFalse((run / "config.json").exists())

    def test_legacy_pipeline_rejects_past_only_checkpoint_before_loading_weights(self):
        with tempfile.TemporaryDirectory() as root:
            checkpoint = Path(root) / "best_model.pth"
            config = checkpoint.with_name("config.json")
            config.write_text("{}", encoding="utf-8")
            self.assertEqual(run_eval_pipeline.load_checkpoint_config(str(checkpoint))[1], {})
            for metadata in ({"CONTEXT_MEMBERSHIP": "past_only_v1"},
                             {"preprocessing": {"context_membership": "past_only_v1"}}):
                config.write_text(json.dumps(metadata), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "run_eval_pipeline.*past_only_v1"):
                    run_eval_pipeline.run_inference(str(checkpoint), "missing.parquet", "2021-01-01",
                                                    "2021-01-02", None, 1, 0, None, None, "unused.npz")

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
                    args = train.parse_args(["--parquet", parquet, "--train_start", start,
                                             "--train_end", end, "--no_cache"])
                    train.apply_args_to_config(cfg, args)
                    if past:
                        cfg["CONTEXT_MEMBERSHIP"] = "past_only_v1"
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
