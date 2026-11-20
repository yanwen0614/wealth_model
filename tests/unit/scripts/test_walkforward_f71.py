"""F71 rolling entry contracts without training batches or shared data."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from data.scaler import RelativeScaler
from data.schema import APPROVED_RAW_FEATURES, DEFAULT_CS_RANK_FEATURES, DEFAULT_MKT_FACTOR_FEATURES
from scripts import eval_bins_mapping
from scripts.research import walkforward_train as wf
from scripts.research.walkforward_folds_v2 import get_fold_v2_for_protocol

FINANCIAL = {"gross_margin", "net_margin", "roe", "roa", "debt_to_equity"}
RAW = [col for col in APPROVED_RAW_FEATURES if col not in FINANCIAL]
RANK = [col for col in DEFAULT_CS_RANK_FEATURES if col not in FINANCIAL]


class TestWalkforwardF71(unittest.TestCase):
    def _parse(self, *extra):
        return wf._parse(["--fold", "F3", "--fold-set", "v2", "--train_protocol", "half_year",
                          "--epochs", "1", "--parquet", "unused.parquet", *extra])

    def test_f71_requires_explicit_out_root(self):
        opts, base = self._parse("--no-financial-features")
        with self.assertRaisesRegex(ValueError, "--out-root"):
            wf.train_fold(get_fold_v2_for_protocol("F3", "half_year"), base, opts)

    def test_f71_refuses_existing_run_with_same_protocol(self):
        with tempfile.TemporaryDirectory() as root:
            run_dir = Path(root) / "F3" / "run_s42"
            run_dir.mkdir(parents=True)
            identity = run_dir / "run_identity.json"
            original = '{"fold_set":"v2","train_protocol":"half_year","featurenum":80}'
            identity.write_text(original, encoding="utf-8")
            opts, base = self._parse("--no-financial-features", "--out-root", root)
            with self.assertRaisesRegex(ValueError, "拒绝覆盖"):
                wf.train_fold(get_fold_v2_for_protocol("F3", "half_year"), base, opts)
            self.assertEqual(identity.read_text(encoding="utf-8"), original)

    def test_f71_refuses_empty_or_concurrently_created_run(self):
        fold = get_fold_v2_for_protocol("F3", "half_year")
        for existing in (True, False):
            with self.subTest(existing=existing), tempfile.TemporaryDirectory() as root:
                opts, base = self._parse("--no-financial-features", "--out-root", root)
                run_dir = Path(root) / "F3" / "run_s42"
                if existing:
                    run_dir.mkdir(parents=True)
                with (patch.object(wf, "assert_run_dir_identity", side_effect=lambda path, *a, **kw:
                                   path.mkdir(parents=True)),
                      patch.object(wf, "_setup_logging") as setup,
                      self.assertRaisesRegex(ValueError, "请选择新的运行目录")):
                    wf.train_fold(fold, base, opts)
                setup.assert_not_called()

    def test_default_fold_keeps_f80_defaults(self):
        opts, base = self._parse()
        args = wf.build_fold_args(base, get_fold_v2_for_protocol("F7", "half_year"),
                                  seed=42, patience=5, epochs=1, lr=0.0012,
                                  batch_size=1024, num_workers=0)
        self.assertFalse(opts.no_financial_features)
        self.assertIsNone(args.feature_cols)
        self.assertIsNone(args.cs_rank_features)
        self.assertIsNone(args.featurenum)
        self.assertTrue(args.cs_rank and args.mkt_factors)

    def test_cli_config_checkpoint_and_inference_agree(self):
        for f71 in (False, True):
            for past_only in (False, True):
                with self.subTest(f71=f71, past_only=past_only):
                    self._check_checkpoint(f71, past_only)

    def _check_checkpoint(self, f71, past_only):
        raw = RAW if f71 else list(APPROVED_RAW_FEATURES)
        ranks = RANK if f71 else list(DEFAULT_CS_RANK_FEATURES)
        output = [*raw, "g9_observed_mask", *(f"cs_{col}" for col in ranks), *DEFAULT_MKT_FACTOR_FEATURES]
        width = 71 if f71 else 80
        membership = "past_only_v1" if past_only else "legacy_future_live_v1"
        dataset = type("Dataset", (), {
            "feature_cols": raw, "feature_cols_out": output, "num_features": width,
            "cs_rank_features": ranks, "mkt_factor_features": DEFAULT_MKT_FACTOR_FEATURES,
            "__len__": lambda self: 1,
        })()
        loader = type("LoaderWithoutBatches", (list,), {"dataset": dataset})()
        options = ["--no-financial-features"] if f71 else []
        if past_only:
            options += ["--context-membership", membership, "--no_cache"]

        with tempfile.TemporaryDirectory() as root:
            opts, base = self._parse("--out-root", root, *options)
            fold = get_fold_v2_for_protocol("F3", "half_year")
            cpu_config = wf.make_default_config()
            cpu_config["DEVICE"] = "cpu"
            cpu_config["CNNTransformerConfig"]["DEVICE"] = "cpu"
            model = torch.nn.Linear(1, 1)
            model_cfg = SimpleNamespace(featurenum=width, seq_len=60, num_classes=52)
            optimizer = SimpleNamespace(param_groups=[{"lr": 0.001}], state_dict=dict)
            with (patch.object(wf, "make_default_config", return_value=cpu_config),
                  patch.object(wf, "_setup_logging"),
                  patch.object(wf, "build_model", return_value=(model, model_cfg)),
                  patch.object(wf, "build_optimizer_scheduler", return_value=(optimizer, None)),
                  patch.object(wf.ParquetDataset, "create_dataloaders", return_value=(
                      loader, loader, RelativeScaler(raw))) as loaders,
                  patch.object(wf, "_val_targets", return_value=(np.array([]), np.array([]))),
                  patch.object(wf, "_validate", return_value={"rank_ic": .1, "ic_days": 1,
                                                            "loss": .2, "accuracy": .3}),
                  patch.object(wf, "_file_identity", return_value={}),
                  patch.object(wf.torch.cuda, "is_available", return_value=False)):
                run = wf.train_fold(fold, base, opts)

            assert run is not None
            dataset_config = loaders.call_args.args[0]
            self.assertEqual(dataset_config.feature_cols, raw if f71 else None)
            self.assertEqual(dataset_config.cs_rank_features, ranks if f71 else None)
            self.assertTrue(dataset_config.mkt_factors)
            self.assertEqual(dataset_config.context_membership, membership)
            config = json.loads((run / "config.json").read_text(encoding="utf-8"))
            self.assertEqual(config["FEATURE_COLS"], raw if f71 else None)
            self.assertEqual(config["CS_RANK_FEATURES"], ranks if f71 else None)
            self.assertIsNone(config["TEST_START"])
            self.assertIsNone(config["TEST_END"])
            self.assertEqual(len(output), width)
            checkpoint = str(run / "best_model.pth")
            saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
            self.assertEqual(saved["config"], config)
            self.assertEqual(config["preprocessing"]["feature_cols_out"], output)
            self.assertEqual(config.get("CONTEXT_MEMBERSHIP"), membership if past_only else None)
            self.assertEqual(config["preprocessing"].get("context_membership"), membership if past_only else None)
            identity = json.loads((run / "run_identity.json").read_text(encoding="utf-8"))
            self.assertEqual(identity.get("context_membership"), membership if past_only else None)
            preprocessing = eval_bins_mapping.load_eval_preprocessing(checkpoint)
            eval_bins_mapping.validate_preprocessing_dimensions(
                preprocessing, eval_bins_mapping.load_run_model_cfg(checkpoint), 60, None)
            self.assertEqual(preprocessing.feature_cols_out, output)
