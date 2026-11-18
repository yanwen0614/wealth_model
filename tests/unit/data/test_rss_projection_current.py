"""RSS projection uses current residency and keeps a separate peak hard guard."""
from __future__ import annotations

from unittest.mock import patch

from data.source_inventory import InventoryLimits, build_source_inventory, plan_source_inventory
from data.training_preflight import BuildLimits, build_private_training_generation, plan_source_build
from tests.unit.data.test_training_preflight import MiniSourceFixture


class CurrentRssProjectionTests(MiniSourceFixture):
    def test_current_baseline_and_lifetime_peak_guard_are_distinct(self):
        current, peak = 600 * 1024**2, 1100 * 1024**2
        inventory_plan = plan_source_inventory(self.source, self.cfg, InventoryLimits())
        inventory = build_source_inventory(inventory_plan, inventory_ref=self.root / "inventory")
        with patch("data.training_preflight.current_rss", return_value=current), \
                patch("data.training_preflight.peak_rss", return_value=peak):
            plan = plan_source_build(self.source, self.cfg, BuildLimits(), inventory=inventory)
        components = dict(plan.memory_components)
        self.assertEqual(components["runtime_baseline"], current)
        self.assertLess(components["runtime_baseline"], peak)
        self.assertLess(plan.estimated_peak_bytes, BuildLimits().max_peak_bytes)

        with patch("data.training_preflight.peak_rss", return_value=peak):
            with self.assertRaisesRegex(ValueError, "actual RSS"):
                build_private_training_generation(plan, generation_ref=self.root / "denied")
        self.assertFalse((self.root / "denied").exists())
