"""分批策略网格与落盘结构的契约测试（预注册 §8.2 / §8.4）。"""

from __future__ import annotations

import unittest

from scripts.research.staged_policy_sweep import (
    PRIMARY_STAGED,
    build_grid,
    summarize_fold,
)


class TestFrozenGrid(unittest.TestCase):
    def test_grid_size_and_uniqueness(self):
        grid = build_grid()
        names = [policy.name for policy in grid]
        self.assertEqual(len(grid), 16)
        self.assertEqual(len(set(names)), 16)
        self.assertLessEqual(len(grid) + 3, 30)

    def test_covers_required_dimensions(self):
        grid = build_grid()
        for tranches in (2, 3):
            for interval in (1, 3):
                for weight in ("equal", "front", "back"):
                    name = f"A_N{tranches}_k{interval}_{weight}"
                    self.assertIn(name, {policy.name for policy in grid})
        self.assertIn("B_continuity", {policy.name for policy in grid})
        self.assertIn("B_exit2", {policy.name for policy in grid})
        self.assertIn("B_exit_rank10", {policy.name for policy in grid})
        self.assertIn("C_batch1_n1", {policy.name for policy in grid})

    def test_primary_is_in_grid_and_unique(self):
        grid = build_grid()
        matches = [policy for policy in grid if policy.name == PRIMARY_STAGED]
        self.assertEqual(len(matches), 1)
        policy = matches[0]
        self.assertEqual((policy.tranches, policy.interval, policy.weight_mode), (3, 3, "equal"))

    def test_all_policies_hold_cap(self):
        for policy in build_grid():
            self.assertLessEqual(policy.entry_band, policy.max_holdings)
            self.assertLessEqual(policy.max_holdings, 10)


def _payload(fold: str, excesses: dict[str, float]) -> dict:
    grid = [{"policy": {"name": name}, "excess": value, "annualized_return": value - 0.3,
             "peak_holdings": 10, "holdings_violation": False}
            for name, value in excesses.items()]
    return {"fold": {"name": fold}, "staged": {"grid": grid, "reference": [{"name": "target_100_500"}]}}


class TestNeighborhoodCriterion(unittest.TestCase):
    def test_same_sign_and_range(self):
        payloads = {
            "F1": _payload("F1", {"A_N3_k3_equal": 0.05, "A_N2_k3_equal": 0.04,
                                  "A_N3_k1_equal": 0.03}),
            "F2": _payload("F2", {"A_N3_k3_equal": -0.02, "A_N2_k3_equal": -0.01,
                                  "A_N3_k1_equal": -0.03}),
        }
        summary = summarize_fold(payloads)
        self.assertTrue(summary["c13_all_folds_same_sign"])
        self.assertAlmostEqual(summary["c13_max_excess_range"], 0.02, places=9)

    def test_sign_flip_detected(self):
        payloads = {"F1": _payload("F1", {"A_N3_k3_equal": 0.05, "A_N2_k3_equal": -0.01,
                                         "A_N3_k1_equal": 0.03})}
        summary = summarize_fold(payloads)
        self.assertFalse(summary["c13_all_folds_same_sign"])


if __name__ == "__main__":
    unittest.main()
