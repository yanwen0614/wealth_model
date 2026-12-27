"""Unit tests for capacity/cash-interest/weighted strategy research helpers."""
from __future__ import annotations

import unittest
from datetime import date

import numpy as np

from scripts.research.eval_capacity_execution import (
    BASE_SPREAD_FLOOR,
    CASH_INTEREST_ANNUAL,
    DEFAULT_CAPITAL,
    STRESS_SCENARIOS,
    TRADING_DAYS_PER_YEAR,
    add_cash_interest,
    bounded_inverse_vol_weights,
    build_variant_cost_resolver,
    exposure_lookup_from_raw,
    lag_exposure_map,
    make_lag_cache,
    recompute_interest_metrics,
)


class TestBoundedInverseVolWeights(unittest.TestCase):
    def test_equal_scores_reproduce_equal_weight(self):
        w = bounded_inverse_vol_weights([1.0] * 10)
        self.assertEqual(len(w), 10)
        self.assertTrue(all(abs(x - 0.10) < 1e-10 for x in w))
        self.assertAlmostEqual(sum(w), 1.0, places=12)

    def test_bounds_and_sum_for_dispersed_scores(self):
        scores = [1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0, 200.0, 500.0, 1000.0]
        w = bounded_inverse_vol_weights(scores)
        self.assertTrue(all(0.06 - 1e-9 <= x <= 0.15 + 1e-9 for x in w))
        self.assertAlmostEqual(sum(w), 1.0, places=10)
        order = sorted(range(len(scores)), key=lambda i: scores[i])
        self.assertGreaterEqual(w[order[-1]], w[order[0]])

    def test_fewer_than_ten_names_keeps_n_over_ten_budget(self):
        w = bounded_inverse_vol_weights([1.0, 2.0, 3.0, 4.0, 5.0])
        self.assertAlmostEqual(sum(w), 0.5, places=10)
        self.assertTrue(all(0.06 - 1e-9 <= x <= 0.15 + 1e-9 for x in w))

    def test_single_name_and_invalid_inputs(self):
        self.assertAlmostEqual(bounded_inverse_vol_weights([2.0])[0], 0.10, places=10)
        with self.assertRaises(ValueError):
            bounded_inverse_vol_weights([])
        with self.assertRaises(ValueError):
            bounded_inverse_vol_weights([1.0, -1.0])
        with self.assertRaises(ValueError):
            bounded_inverse_vol_weights([1.0, 1.0], lo=0.2, hi=0.1)


class TestLagCacheAndExposure(unittest.TestCase):
    def test_shift_to_next_signal_day_drops_boundaries(self):
        cache = {
            "exp_ret": np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
            "true_ret": np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6]),
            "dates": np.array(["2024-01-02", "2024-01-02", "2024-01-03",
                               "2024-01-03", "2024-01-04", "2024-01-04"]),
            "codes": np.array(["A", "B", "A", "B", "A", "B"]),
        }
        out, lag_map = make_lag_cache(cache)
        self.assertEqual([str(x) for x in out["dates"]], ["2024-01-03", "2024-01-03",
                                                           "2024-01-04", "2024-01-04"])
        np.testing.assert_array_equal(out["exp_ret"], np.array([1.0, 2.0, 3.0, 4.0]))
        np.testing.assert_array_equal(out["codes"], np.array(["A", "B", "A", "B"]))
        self.assertEqual(lag_map[date(2024, 1, 3)], date(2024, 1, 2))
        self.assertEqual(lag_map[date(2024, 1, 4)], date(2024, 1, 3))
        self.assertNotIn(date(2024, 1, 2), lag_map)

    def test_lag_exposure_map_uses_previous_day(self):
        raw = {"2024-01-02": 0.25, "2024-01-03": 0.50, "2024-01-04": 1.0}
        days = np.array(["2024-01-02", "2024-01-03", "2024-01-04"], dtype="datetime64[D]")
        lagged = lag_exposure_map(raw, days)
        self.assertEqual(lagged, {date(2024, 1, 3): 0.25, date(2024, 1, 4): 0.50})
        normalized = exposure_lookup_from_raw(raw)
        self.assertEqual(normalized[date(2024, 1, 2)], 0.25)

    def test_internal_interest_annual_matches_record_periods(self):
        navs = [1_000_000.0, 1_010_000.0]
        cashes = [500_000.0, 400_000.0]
        out = recompute_interest_metrics(
            navs, cashes, initial_capital=1_000_000.0, annual=0.0, annualization_periods=242,
        )
        self.assertAlmostEqual(out["annual"], 0.01, places=12)


class TestCashInterest(unittest.TestCase):
    def test_constant_cash_full_year_matches_annual_rate(self):
        navs = [DEFAULT_CAPITAL] * TRADING_DAYS_PER_YEAR
        cashes = [DEFAULT_CAPITAL] * TRADING_DAYS_PER_YEAR
        series, interest = add_cash_interest(
            navs, cashes, initial_capital=DEFAULT_CAPITAL,
            annual=CASH_INTEREST_ANNUAL, periods_per_year=TRADING_DAYS_PER_YEAR,
        )
        self.assertEqual(len(series), TRADING_DAYS_PER_YEAR + 1)
        self.assertAlmostEqual(series[-1] / DEFAULT_CAPITAL, 1.0 + CASH_INTEREST_ANNUAL, places=10)
        self.assertAlmostEqual(interest, DEFAULT_CAPITAL * CASH_INTEREST_ANNUAL, delta=1e-6)

    def test_zero_interest_preserves_nav_path(self):
        navs = [1_000_000.0, 1_010_000.0, 995_000.0]
        cashes = [400_000.0, 200_000.0, 0.0]
        series, interest = add_cash_interest(navs, cashes, initial_capital=1_000_000.0, annual=0.0)
        self.assertEqual(interest, 0.0)
        self.assertEqual(series, [1_000_000.0, 1_000_000.0, 1_010_000.0, 995_000.0])

    def test_interest_metrics_improve_return_only_via_idle_cash(self):
        navs = [1_000_000.0, 1_000_000.0, 1_000_000.0]
        cashes = [1_000_000.0, 1_000_000.0, 1_000_000.0]
        orig = recompute_interest_metrics(navs, cashes, initial_capital=1_000_000.0, annual=0.0)
        corr = recompute_interest_metrics(navs, cashes, initial_capital=1_000_000.0)
        self.assertAlmostEqual(orig["total_return"], 0.0)
        self.assertGreater(corr["total_return"], 0.0)
        self.assertGreater(corr["annual"], orig["annual"])
        self.assertGreaterEqual(corr["total_return"], 0.0)


class TestCostResolverAndScenarios(unittest.TestCase):
    def test_resolver_overrides_spread_floor_and_pcap_only(self):
        d = date(2024, 1, 2)
        base = build_variant_cost_resolver()(d, "000001.SZ")
        self.assertEqual(base.spread_floor, BASE_SPREAD_FLOOR)
        self.assertEqual(base.p_cap, 0.10)
        custom = build_variant_cost_resolver(addon_side=0.0025, p_cap=0.01)(d, "000001.SZ")
        self.assertAlmostEqual(custom.spread_floor, BASE_SPREAD_FLOOR + 0.0025)
        self.assertEqual(custom.p_cap, 0.01)
        self.assertEqual(custom.commission_rate_buy, 0.0002)
        self.assertEqual(custom.stamp_tax_rate, 0.0005 if d >= date(2023, 8, 28) else 0.001)

    def test_stress_scenarios_are_distinct_and_named(self):
        expected = {
            "cap5m_native", "cap20m_native", "cap20m_pcap05", "cap20m_pcap02",
            "cap20m_pcap01", "slip_rt020_1m", "slip_rt050_1m", "delay_t2_1m",
            "combined_worst",
        }
        self.assertEqual(set(STRESS_SCENARIOS), expected)
        self.assertAlmostEqual(STRESS_SCENARIOS["slip_rt020_1m"]["addon_side"], 0.0010)
        self.assertAlmostEqual(STRESS_SCENARIOS["slip_rt050_1m"]["addon_side"], 0.0025)
        self.assertEqual(STRESS_SCENARIOS["cap20m_native"]["initial_capital"], 20_000_000.0)
        self.assertTrue(STRESS_SCENARIOS["delay_t2_1m"]["lag"])
        self.assertFalse(STRESS_SCENARIOS["cap5m_native"]["lag"])


if __name__ == "__main__":
    unittest.main()
