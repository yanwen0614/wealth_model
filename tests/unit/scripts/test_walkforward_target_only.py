"""Mock account calls to verify the partial evaluation scope."""
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from scripts.research import halfyear_preflight as preflight
from scripts.research import walkforward_eval as evaluation


class TargetOnlyTest(unittest.TestCase):
    def run_mock(self, directory, **kwargs):
        preds = directory / "source.npz"
        preds.touch()
        days = np.arange("2020-10-01", "2020-10-21", dtype="datetime64[D]")
        outcome = SimpleNamespace(account_evaluation={"total_return": 0.1},
                                  account_semantics={}, end_state={})
        bench = {"annual": 0.01, "n_days": 20, "n_periods": 19}
        with contextlib.ExitStack() as stack:
            for name, value in {
                "load_preds": {}, "slice_window": ({}, days),
                "load_index": (days, np.ones(20)), "benchmark_window": bench,
                "benchmark_index_nav": np.ones(20), "nav_metrics": {"annual": 0.01},
                "_peak_holdings": 10,
            }.items():
                stack.enter_context(patch.object(evaluation, name, return_value=value))
            account = stack.enter_context(patch.object(evaluation, "_run_fold_backtest",
                                                        return_value=outcome))
            stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            result = evaluation.backtest_fold("F1", out_root=str(directory / "eval"),
                        preds_path=str(preds), fold_set="v2", train_protocol="half_year",
                        price_basis="adjusted", **kwargs)
        return json.loads(result.read_text(encoding="utf-8")), account

    def test_target_only_one_call_and_scope(self):
        with tempfile.TemporaryDirectory() as tmp:
            payload, account = self.run_mock(Path(tmp), target_only=True)
            self.assertEqual(account.call_count, 1)
            params = account.call_args.kwargs
            self.assertEqual((params["mode"], params["target_size"], params["sell_buffer"]),
                             ("target", 100, 500))
            self.assertEqual(payload["evaluation_scope"], "target_primary_only")
            self.assertIsNone(payload["primary"]["rolling"])
            self.assertEqual(payload["grid"]["rolling"], [])
            with self.assertRaisesRegex(ValueError, "evaluation_scope"):
                evaluation.summarize(str(Path(tmp) / "eval"), fold_set="v2", train_protocol="half_year")
            with self.assertRaisesRegex(ValueError, "partial evaluation"):
                preflight.scan(Path(tmp) / "eval")

    def test_default_and_explicit_false_preserve_grid(self):
        with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
            first, left = self.run_mock(Path(a))
            second, right = self.run_mock(Path(b), target_only=False)
            self.assertEqual(left.call_count, 23)
            self.assertEqual([c.kwargs for c in left.call_args_list],
                             [c.kwargs for c in right.call_args_list])
            first.pop("preds")
            second.pop("preds")
            self.assertEqual(first, second)
            self.assertNotIn("evaluation_scope", first)

    def test_cli_default_and_conflicting_threshold_early_rejection(self):
        self.assertFalse(evaluation._build_parser().parse_args([]).target_only)
        with self.assertRaisesRegex(ValueError, "target_only fixes"):
            evaluation.backtest_fold("F1", target_only=True, thresholds=[600])


if __name__ == "__main__":
    unittest.main()
