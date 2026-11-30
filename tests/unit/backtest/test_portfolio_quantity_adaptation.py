"""Synthetic dated-quantity and raw-order projection oracles; no learning."""
import subprocess
import sys
import unittest
from dataclasses import asdict, replace
from datetime import date
from pathlib import Path
from types import ModuleType
from typing import cast

import torch
from backtest_core.contracts.account import AccountState
from backtest_core.contracts.config import CostConfig, ExecutionConfig, PortfolioConfig
from backtest_core.contracts.enums import Side
from backtest_core.contracts.order import floor_quantity
from backtest_core.contracts.predecision import FrozenPosition
from backtest_core.engine import run_account_backtest_from_orders
from backtest_core.engine.account import apply_sell
from backtest_core.policies.cost import AShareCostModel
from backtest_core.testing.synthetic import SyntheticMarketProvider, make_bar

from backtest.cnn_adapter.portfolio_execution import (
    DATED_TARGET_VERSION,
    TARGET_VERSION,
    DatedProjectionRow,
    project_intent,
)
from backtest.cnn_adapter.quantity_rules import MappingQuantityRuleResolver, QuantityRule, to_core_quantity_rule
from models.portfolio_policy import UNIT_SCHEMA, Observation, RawIntent

DAYS = (date(2021, 3, 15), date(2021, 3, 16), date(2021, 3, 17))
CODES = ('Z.SZ', 'A.SH')
COSTS = CostConfig(commission_rate=0., min_commission=0., stamp_tax_rate=0., transfer_fee_rate=0.)


class _NoOrders:
    def orders_for(self, **_kwargs):
        return ()


def rule(minimum=100, step=100, maximum=100_000, start=DAYS[0], end=DAYS[-1]):
    return QuantityRule(minimum, step, maximum, 'synthetic-explicit', start, end)


class DatedProjectionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        snapshots = []
        market = SyntheticMarketProvider(make_bar(c, d, 10.) for c in CODES for d in DAYS)
        run_account_backtest_from_orders(execution_calendar=DAYS, signal_dates=DAYS[:1],
            strategy=_NoOrders(), market=market, execution_config=ExecutionConfig(final_liquidation='mark'),
            portfolio_config=PortfolioConfig(), initial_capital=10_000., run_id='quantity-oracle', model_id='fixture',
            predecision_callback=snapshots.append)
        cls.snapshot = snapshots[0]

    def fixture(self, *, holdings=None, cash=10_000., eligible=(True, True)):
        positions = {c: FrozenPosition(q, 10., 10., q*10.) for c, q in (holdings or {}).items()}
        account = replace(self.snapshot.account, positions=positions, cash=cash, available_cash=cash)
        snapshot = replace(self.snapshot, account=account)
        inventory = torch.tensor([[positions[c].shares if c in positions else 0, 0, 0, 0, 0, 0, 0]
                                  for c in CODES], dtype=torch.float64)
        obs = Observation(CODES, torch.zeros(2, 4), inventory, torch.tensor(eligible),
            torch.tensor([c in positions for c in CODES]), (), torch.tensor([cash, 0.]), cash,
            (), cash, 0., UNIT_SCHEMA, torch.tensor([10., 10.]), torch.ones(2, dtype=torch.bool),
            ('cash_total', 'blocked_cash'), ('amount', 'amount'))
        return obs, snapshot

    def project(self, raw, *, quantity=None, holdings=None, cash=10_000., dated=True, eligible=(True, True)):
        obs, snapshot = self.fixture(holdings=holdings, cash=cash, eligible=eligible)
        rules = quantity or {c: rule() for c in CODES}
        resolver = MappingQuantityRuleResolver({c: (r.effective_from, r.effective_through, r) for c, r in rules.items()})
        return project_intent(raw, obs, snapshot, bars={}, rules=rules, costs=COSTS,
            execution=ExecutionConfig(final_liquidation='mark'),
            quantity_resolver=resolver if dated else None, execution_day=DAYS[1] if dated else None)

    def test_core_converter_grid_date_side_and_source_preserved(self):
        source = rule(200, 3, 205)
        core = to_core_quantity_rule(source, DAYS[1], Side.BUY)
        self.assertEqual(floor_quantity(205, core), 203)
        self.assertEqual(floor_quantity(204, core), 203)
        self.assertEqual(floor_quantity(199, to_core_quantity_rule(rule(), DAYS[1], Side.BUY)), 100)
        star = to_core_quantity_rule(rule(200, 1), DAYS[1], Side.SELL)
        self.assertEqual(floor_quantity(199, star), 0)
        self.assertEqual(floor_quantity(201, star), 201)
        self.assertEqual(floor_quantity(201, star, side=Side.SELL, available_shares=137), 137)
        for day, side in ((date(2020, 1, 1), Side.BUY), (DAYS[1], 'buy')):
            with self.assertRaises(ValueError):
                to_core_quantity_rule(source, day, cast(Side, side))

    def test_keep201_and_actual200_target401_delta201(self):
        keep = self.project(RawIntent('RETARGET', keep=((CODES[0], 201),)), holdings={CODES[0]: 201})
        self.assertEqual(keep.targets, ((CODES[0], 201),))
        self.assertFalse(keep.orders)
        rules = {c: rule(200, 1) for c in CODES}
        result = self.project(RawIntent('RETARGET', targets=((CODES[0], 4010.),)),
            holdings={CODES[0]: 200}, quantity=rules)
        self.assertEqual(result.orders[0].shares, 201)
        self.assertEqual(result.targets, ((CODES[0], 401),))
        self.assertEqual(result.version, DATED_TARGET_VERSION)
        row = result.audit[0]
        assert isinstance(row, DatedProjectionRow)
        self.assertEqual(row.source_id, 'synthetic-explicit')
        self.assertEqual(row.execution_date, DAYS[1])

    def test_raw_order_cash_is_not_code_sorted_or_proportional_and_failure_leaves_no_debit(self):
        raw = RawIntent('RETARGET', targets=((CODES[0], 2000.), (CODES[1], 2000.)))
        result = self.project(raw, cash=1500.)
        self.assertEqual([(o.instrument_id, o.shares) for o in result.orders], [(CODES[0], 100)])
        reversed_result = self.project(replace(raw, targets=tuple(reversed(raw.targets))), cash=1500.)
        self.assertEqual(reversed_result.orders[0].instrument_id, CODES[1])
        failed = self.project(raw, cash=1500., eligible=(False, True))
        self.assertEqual([(o.instrument_id, o.shares) for o in failed.orders], [(CODES[1], 100)])
        self.assertEqual(failed.audit[0].budget_before, failed.audit[0].budget_after)
        self.assertEqual(len(failed.commitments), 1)
        identity = failed.orders[0].order_id
        assert identity is not None
        self.assertIn(DATED_TARGET_VERSION, identity)

    def test_delta_maximum_grid_and_legacy_discriminator(self):
        raw = RawIntent('RETARGET', targets=((CODES[0], 4050.),))
        result = self.project(raw, holdings={CODES[0]: 200}, quantity={c: rule(200, 3, 204) for c in CODES})
        self.assertEqual(result.orders[0].shares, 203)
        self.assertEqual(result.targets, ((CODES[0], 403),))
        new = self.project(RawIntent('RETARGET', targets=((CODES[0], 4010.),)), holdings={CODES[0]: 201})
        old = self.project(RawIntent('RETARGET', targets=((CODES[0], 4010.),)), holdings={CODES[0]: 201}, dated=False)
        self.assertEqual(new.orders[0].shares, 200)
        self.assertEqual(old.orders[0].shares, 100)
        self.assertEqual(old.version, TARGET_VERSION)

    def test_explicit_execution_date_and_missing_rules(self):
        obs, snapshot = self.fixture()
        calls = []
        def dated(day, code):
            calls.append((day, code))
            return rule(200, 1, start=DAYS[1])
        result = project_intent(RawIntent('RETARGET', targets=((CODES[0], 2010.),)), obs, snapshot,
            bars={}, rules={}, costs=COSTS, execution=ExecutionConfig(final_liquidation='mark'),
            quantity_resolver=dated, execution_day=DAYS[1])
        self.assertEqual(result.orders[0].shares, 201)
        self.assertTrue(all(day == DAYS[1] for day, _ in calls))
        with self.assertRaises(ValueError):
            self.project(RawIntent('RETARGET', targets=((CODES[1], 2000.),)), quantity={CODES[0]: rule()})

    def test_actual_locked64_full_available137_and_next_open_estimate_are_distinct(self):
        obs, snapshot = self.fixture(holdings={CODES[0]: 201})
        snapshot = replace(snapshot, account=replace(snapshot.account, locked={CODES[0]: 64}))
        obs.inventory[0, 1:3] = torch.tensor([137., 64.])
        result = project_intent(RawIntent('RETARGET', exits=(CODES[0],)), obs, snapshot,
            bars={}, rules={}, costs=COSTS, execution=ExecutionConfig(final_liquidation='mark'),
            quantity_resolver=lambda day, code: rule(200, 1), execution_day=DAYS[1])
        self.assertEqual(result.orders[0].shares, 201)  # Ordinary T1 next-open estimate only.
        self.assertEqual(snapshot.account.locked[CODES[0]], 64)
        self.assertEqual(tuple(obs.inventory[0, :3].tolist()), (201., 137., 64.))
        state = AccountState(cash=0., available_cash=0., positions={CODES[0]: 201},
            locked={CODES[0]: 64}, cost={CODES[0]: 10.}, last_marks={CODES[0]: 10.})
        core = to_core_quantity_rule(rule(200, 1), DAYS[1], Side.SELL)
        rejected = apply_sell(state, CODES[0], 201, 10., AShareCostModel(COSTS), quantity_rule=core)
        self.assertFalse(rejected.filled)
        full = apply_sell(state, CODES[0], 137, 10., AShareCostModel(COSTS), quantity_rule=core)
        self.assertEqual(full.shares, 137)
        self.assertEqual(full.state.positions[CODES[0]], 64)

    def test_real_pilot_uses_prospective_dated_rules_and_actual_core_receipts(self):
        from backtest.cnn_adapter.portfolio_pilot import PortfolioPilot
        from tests.unit.backtest.test_portfolio_pilot import DAYS as PILOT_DAYS
        from tests.unit.backtest.test_portfolio_pilot import setup_pilot
        base, market, _points = setup_pilot(count=1, capital=10_000.)
        with torch.no_grad():
            base.policy.actor.mu_head.weight.zero_()
            base.policy.actor.mu_head.bias.fill_(30.)
        calls = []
        def resolver(day, code):
            calls.append((day, code))
            return rule(200, 1, 201, PILOT_DAYS[1], PILOT_DAYS[-1])
        pilot = PortfolioPilot(base.policy, base.inputs, generator=torch.Generator().manual_seed(9),
            rules={}, costs=COSTS, execution=base.execution, initial_nav=10_000.,
            quantity_resolver=resolver, prospective_execution_date=lambda day: PILOT_DAYS[PILOT_DAYS.index(day)+1])
        result = run_account_backtest_from_orders(execution_calendar=PILOT_DAYS, signal_dates=PILOT_DAYS[:1],
            strategy=pilot, predecision_callback=pilot.predecision_callback, observer=pilot,
            market=market, execution_config=pilot.execution, portfolio_config=PortfolioConfig(),
            initial_capital=10_000., cost_config=COSTS, run_id='dated-pilot', model_id='fixture',
            quantity_rule_resolver=lambda day, code, side: to_core_quantity_rule(resolver(day, code), day, side))
        pilot.finish(result, PILOT_DAYS[-1])
        self.assertEqual(result.order_results[0].filled_shares, 201)
        identity = result.order_results[0].order.order_id
        assert identity is not None
        self.assertIn(DATED_TARGET_VERSION, identity)
        self.assertEqual(pilot.trajectory.transitions[0].projection.version, DATED_TARGET_VERSION)
        self.assertTrue(all(day == PILOT_DAYS[1] for day, _ in calls))
        self.assertFalse(pilot._commitments)

    def test_legacy_no_resolver_matches_frozen_main_compiler_exactly(self):
        root = Path(__file__).resolve().parents[3]
        original = subprocess.run(['git', 'show', '94c5ae37e4c92b2c701a77761c74a6c49790be4a:backtest/cnn_adapter/portfolio_execution.py'],
            cwd=root, capture_output=True, text=True, check=True, timeout=10).stdout
        module = ModuleType('_frozen_legacy_projection_oracle')
        sys.modules[module.__name__] = module
        self.addCleanup(sys.modules.pop, module.__name__, None)
        exec(compile(original, '<frozen-main-portfolio-execution>', 'exec'), module.__dict__)
        cases = [(RawIntent('NO_NEW_ORDER'), {}, 1500.),
            (RawIntent('RETARGET', targets=((CODES[0], 4010.),)), {CODES[0]: 201}, 10_000.),
            (RawIntent('RETARGET', keep=((CODES[0], 201),)), {CODES[0]: 201}, 10_000.),
            (RawIntent('RETARGET', exits=(CODES[0],)), {CODES[0]: 201}, 10_000.),
            (RawIntent('RETARGET', targets=((CODES[0], 2000.), (CODES[1], 2000.))), {}, 1500.)]
        for raw, holdings, cash in cases:
            obs, snapshot = self.fixture(holdings=holdings, cash=cash)
            rules = {c: rule() for c in CODES}
            execution = ExecutionConfig(final_liquidation='mark')
            actual = project_intent(raw, obs, snapshot, bars={}, rules=rules, costs=COSTS, execution=execution)
            expected = module.project_intent(raw, obs, snapshot, bars={}, rules=rules, costs=COSTS, execution=execution)
            self.assertEqual(asdict(actual), asdict(expected))

    def test_dated_fee_scratch_failed_candidate_no_cash_or_slot_credit(self):
        obs, snapshot = self.fixture(cash=1500.)
        calls = []
        def costs(day, code):
            calls.append((day, code))
            return replace_costs if code == CODES[0] else COSTS
        replace_costs = CostConfig(commission_rate=1., min_commission=300.)
        result = project_intent(RawIntent('RETARGET', targets=((CODES[0], 2000.), (CODES[1], 2000.))),
            obs, snapshot, bars={}, rules={}, costs=COSTS, execution=ExecutionConfig(final_liquidation='mark'),
            quantity_resolver=lambda day, code: rule(), execution_day=DAYS[1], cost_resolver=costs)
        self.assertEqual([(o.instrument_id, o.shares) for o in result.orders], [(CODES[1], 100)])
        self.assertEqual(result.audit[0].budget_before, result.audit[0].budget_after)
        self.assertEqual(calls, [(DAYS[1], CODES[0]), (DAYS[1], CODES[1])])
        self.assertEqual(len(result.commitments), 1)
        no_sell_credit = self.project(RawIntent('RETARGET', targets=((CODES[0], 2000.),), exits=(CODES[1],)),
            holdings={CODES[1]: 201}, cash=0.)
        self.assertTrue(all(o.side is Side.SELL for o in no_sell_credit.orders))
        holdings = {f'H{i}.SZ': 201 for i in range(10)}
        full = self.project(RawIntent('RETARGET', keep=tuple(holdings.items()), targets=((CODES[0], 2000.),)),
            holdings=holdings)
        self.assertFalse(full.orders)
        self.assertFalse(full.commitments)
        self.assertEqual(full.audit[0].reason, 'occupancy_no_sell_credit')
