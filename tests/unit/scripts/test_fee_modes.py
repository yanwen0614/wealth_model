"""费用模式契约：historical 走执行日 resolver，static 保留固定最新费率（旧对照）。"""

import unittest
from datetime import date

from backtest_core.contracts.config import CostConfig

from scripts.research.neighborhood_validation import (
    COMMISSION,
    STATIC_FEES,
    fee_kwargs,
)


class FeeModeTests(unittest.TestCase):
    def test_historical_mode_passes_resolver_not_fixed_tax_rates(self) -> None:
        kwargs = fee_kwargs("historical")
        self.assertNotIn("stamp_tax_rate", kwargs)
        self.assertNotIn("transfer_fee_rate", kwargs)
        for key, value in COMMISSION.items():
            self.assertEqual(kwargs[key], value)
        resolver = kwargs["cost_config_resolver"]
        self.assertTrue(callable(resolver))
        old = resolver(date(2023, 8, 25), "600000.SH")
        new = resolver(date(2023, 8, 28), "600000.SH")
        self.assertIsInstance(old, CostConfig)
        self.assertAlmostEqual(old.stamp_tax_rate, 0.001)
        self.assertAlmostEqual(new.stamp_tax_rate, 0.0005)

    def test_static_mode_is_bit_identical_to_legacy_fees(self) -> None:
        kwargs = fee_kwargs("static")
        self.assertEqual(kwargs, STATIC_FEES)
        self.assertNotIn("cost_config_resolver", kwargs)

    def test_unknown_mode_rejected(self) -> None:
        with self.assertRaises(ValueError):
            fee_kwargs("bogus")


if __name__ == "__main__":
    unittest.main()
