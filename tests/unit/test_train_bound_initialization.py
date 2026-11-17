"""The default train CLI remains outside the explicit bound initialization path."""
import unittest
from unittest.mock import patch

import train


class TrainBoundInitializationTests(unittest.TestCase):
    def test_default_does_not_enter_bound_helper(self):
        args = train.parse_args([])
        self.assertFalse(args.bound_supervised_init)
        with patch("train.parse_args",return_value=args), \
                patch("train.set_all_seeds",side_effect=RuntimeError("legacy entry reached")):
            with self.assertRaisesRegex(RuntimeError,"legacy entry reached"):
                train.main()

    def test_explicit_bound_mode_needs_run_spec_and_rejects_legacy_overrides(self):
        for argv in (["--bound_supervised_init"],
                     ["--bound_supervised_init","--bound_run_spec","local.json","--epochs","2"],
                     ["--bound_run_spec","local.json"]):
            with self.subTest(argv=argv),self.assertRaises(SystemExit):
                train.parse_args(argv)
        with self.assertRaises(SystemExit):
            train.parse_args(["--bound_supervised_init","--bound_run_spec","local.json"],retail=True)

    def test_bound_failure_and_interrupt_escape_main_without_legacy_fallback(self):
        args = train.parse_args(["--bound_supervised_init","--bound_run_spec","local.json"])
        for failure in (RuntimeError("injected failure"),KeyboardInterrupt()):
            with self.subTest(failure=type(failure).__name__), \
                    patch("train.parse_args",return_value=args), \
                    patch("training.bound_initialization.read_run_spec",return_value=object()), \
                    patch("training.bound_initialization.execute_bound_initialization",side_effect=failure), \
                    patch("train.set_all_seeds") as legacy:
                with self.assertRaises(type(failure)):
                    train.main()
                legacy.assert_not_called()


if __name__ == "__main__":
    unittest.main()
