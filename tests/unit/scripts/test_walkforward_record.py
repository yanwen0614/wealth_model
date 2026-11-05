"""回测指标行组装单测：``_record`` 必须保留 ``account_semantics`` 的原类型。

回归点：``build_account_semantics`` 的 ``residual_positions`` 是 list[dict]，
旧 ``_record`` 用 ``dict(...)`` 强转，真正有余仓时抛
``ValueError: dictionary update sequence element #0 has length 7; 2 is required``，
整折回测在第一条网格点就中断。
"""

from __future__ import annotations

import unittest

import numpy as np

from scripts.research.walkforward_eval import _record


def _benchmark(annual: float = 0.1, n_periods: int = 100) -> dict:
    return {"annual": annual, "n_periods": n_periods, "n_days": n_periods + 1}


class TestRecordSemantics(unittest.TestCase):
    def _metrics(self) -> dict:
        return {"total_return": 0.2, "annualized_return": 0.3, "sharpe": 1.0,
                "max_drawdown": -0.1, "turnover": 0.5}

    def test_residual_positions_kept_as_list(self):
        residual = [{"code": "000001.SZ", "shares": 100, "price": 10.0,
                     "market_value": 1000.0, "pct_of_nav": 0.01,
                     "valuation_status": "same_day_close", "days_stale": None}]
        semantics = {
            "residual_positions": residual,
            "cash_only_total_return": 0.15,
            "book_vs_cash_gap_pp": 5.0,
            "realized_pnl": 1000.0,
            "cash_balance": 2000.0,
            "unrealized_market_value": 1000.0,
            "stale_mark_count": 0,
            "delisted_or_suspended_count": 0,
            "residual_total_market_value": 1000.0,
        }
        row = _record(self._metrics(), benchmark_declared=_benchmark(),
                      benchmark_actual=_benchmark(), periods=100, semantics=semantics)
        self.assertEqual(row["residual_positions"], residual)
        self.assertTrue(row["residual_carried"])
        self.assertAlmostEqual(row["cash_only_total_return"], 0.15)

    def test_missing_or_empty_residual_positions_becomes_empty_list(self):
        for value in (None, [], ()):
            semantics = {"residual_positions": value}
            row = _record(self._metrics(), benchmark_declared=_benchmark(),
                          benchmark_actual=_benchmark(), periods=100, semantics=semantics)
            self.assertEqual(row["residual_positions"], [])
            self.assertFalse(row["residual_carried"])

    def test_no_semantics_keeps_row_without_account_fields(self):
        row = _record(self._metrics(), benchmark_declared=_benchmark(),
                      benchmark_actual=_benchmark(), periods=100)
        self.assertNotIn("residual_positions", row)
        self.assertAlmostEqual(row["excess"], row["annual"] - 0.1)
        self.assertIsInstance(row["annual"], float)
        self.assertFalse(np.isnan(row["excess_align"]))


if __name__ == "__main__":
    unittest.main()
