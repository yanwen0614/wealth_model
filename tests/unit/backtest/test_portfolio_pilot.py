"""CPU synthetic integration of the raw actor and the public core runner."""
import subprocess
import unittest
from copy import deepcopy
from dataclasses import replace
from datetime import date, timedelta
from math import log
from pathlib import Path

import backtest_core
import torch
from backtest_core.contracts.account_actions import CashPayment, CreateCashReceivable, RecordPosition
from backtest_core.contracts.config import CostConfig, ExecutionConfig, PortfolioConfig
from backtest_core.contracts.enums import Side
from backtest_core.contracts.order import OrderIntent
from backtest_core.contracts.predecision import (
    FrozenCashBook,
    PendingOrder,
    PredecisionSnapshot,
    Receivable,
    UnlistedEntitlement,
    Valuation,
)
from backtest_core.engine.account_runner import run_account_backtest_from_orders
from backtest_core.testing.synthetic import SyntheticMarketProvider, make_bar

from backtest.cnn_adapter.portfolio_execution import project_intent
from backtest.cnn_adapter.portfolio_pilot import FixturePoint, PortfolioPilot, build_observation, run_synthetic_pilot
from backtest.cnn_adapter.quantity_rules import QuantityRule
from models.cnn_transformer.config import ModelConfig
from models.cnn_transformer.model import CNNTransformer
from models.portfolio_policy import EncoderPolicy, PortfolioActor, RawIntent
from training.portfolio_trajectory import PortfolioTrajectory, known_value

DAYS = tuple(date(2026, 1, 5) + timedelta(days=i) for i in range(5))
CODES = ('000001.SZ', '000002.SZ')


def bar(code, day, close=10., **kwargs):
    return make_bar(code, day, close, absolute_limit_down_price=close * .9,
                    absolute_limit_up_price=close * 1.1, **kwargs)


def policy(arm='A'):
    torch.manual_seed(17)
    cfg = ModelConfig(featurenum=2, seq_len=32, cnn_out_channels=4, cnn_kernel_sizes=[1],
                      d_model=4, nhead=1, num_encoder_layers=1, dropout_rate=.1)
    result = EncoderPolicy(CNNTransformer(cfg), PortfolioActor(4, 7, 2), arm=arm).double()
    control(result)
    return result


def control(model, branch='RETARGET', keep=False, select=True):
    """Controlled synthetic heads exercise sampling; this is not learned behavior."""
    with torch.no_grad():
        model.actor.branch_head.weight.zero_()
        model.actor.branch_head.bias.copy_(torch.tensor([-40., 40.] if branch == 'RETARGET' else [40., -40.]))
        for head, value in ((model.actor.keep_head, 40. if keep else -40.),
                            (model.actor.end_keep_head, -40. if keep else 40.),
                            (model.actor.selection_head, 40. if select else -40.),
                            (model.actor.stop_head, -40. if select else 40.)):
            head.weight.zero_()
            head.bias.fill_(value)


def setup_pilot(model=None, count=2, costs=None, market=None, controller=None, capital=100000.):
    model = model or policy()
    codes = tuple(f'{i+1:06}.SZ' for i in range(count))
    market = market or SyntheticMarketProvider(bar(c, d) for d in DAYS for c in codes)
    rules = {c: QuantityRule(100, 100, 1000000, 'synthetic-ordinary-lot', DAYS[0], DAYS[-1]) for c in codes}
    points = []
    def inputs(snapshot: PredecisionSnapshot):
        if controller:
            controller(model, snapshot)
        bars = {}
        for code in codes:
            fixture_bar = market.get_bar(code, snapshot.trading_date)
            assert fixture_bar is not None
            bars[code] = fixture_bar
        point = FixturePoint(snapshot.run_id, snapshot.decision_ordinal, snapshot.info_cutoff, codes, codes,
                             torch.ones(len(codes), 2, 32, dtype=torch.float64), snapshot.info_cutoff,
                             bars, {c: snapshot.info_cutoff for c in codes}, (True,) * len(codes))
        points.append(point)
        return point
    pilot = PortfolioPilot(model, inputs, generator=torch.Generator().manual_seed(9), rules=rules,
                           costs=costs or CostConfig(), execution=ExecutionConfig(final_liquidation='mark'),
                           initial_nav=capital)
    return pilot, market, points


def run(pilot, market, decisions=3, end=None, actions=None):
    return run_synthetic_pilot(pilot, market=market, calendar=DAYS, signal_dates=DAYS[:decisions],
                               evaluation_end=end or DAYS[decisions], run_id='fixture',
                               account_actions_provider=actions)


def deepcopy_transition(transition, *, nav):
    return replace(transition, observation=replace(transition.observation, nav=nav), receipts=[],
                   reward=None, next_nav=None)


def gap_fixture(next_price=10.5, maximum=200):
    """Known mark and static lot domain; next price is visible only to the broker."""
    market = SyntheticMarketProvider(bar(CODES[0], d, 10. if d == DAYS[0] else next_price) for d in DAYS)
    costs = CostConfig(commission_rate=0., min_commission=0., stamp_tax_rate=0.,
                       transfer_fee_rate=0., spread_floor=0., slip_max=.001)
    pilot, _, _ = setup_pilot(count=1, market=market, costs=costs, capital=10000.)
    pilot.rules[CODES[0]] = replace(pilot.rules[CODES[0]], maximum=maximum)
    with torch.no_grad():
        pilot.policy.actor.mu_head.weight.zero_()
        pilot.policy.actor.mu_head.bias.fill_(30.)
    return pilot, market


class TestBridgeInterface(unittest.TestCase):
    def test_legal_gap_fixed_shares_and_same_budget_public_comparison(self):
        pilot, market = gap_fixture()
        result = run(pilot, market, 1)
        transition = pilot.trajectory.transitions[0]
        order = transition.projection.orders[0]
        assert order.order_id is not None
        estimate = dict(transition.projection.commitments)[order.order_id]
        self.assertEqual(order.shares, 200)
        self.assertIsNone(order.limit_price)
        self.assertEqual(result.order_results[0].filled_shares, 200)
        self.assertGreater(10000. - result.account_snapshots[-1].cash, estimate)
        self.assertFalse(pilot._commitments)
        class BudgetComparison:
            def orders_for(self, **kwargs):
                return (OrderIntent(CODES[0], Side.BUY, cash_amount=estimate),)
        comparison = run_account_backtest_from_orders(
            execution_calendar=DAYS, signal_dates=DAYS[:1], evaluation_end=DAYS[1], stop_after_close=DAYS[1],
            strategy=BudgetComparison(), market=market, execution_config=pilot.execution,
            portfolio_config=PortfolioConfig(lot_size=100), cost_config=pilot.costs, initial_capital=10000.,
            run_id='budget-comparison', model_id='synthetic-control')
        self.assertEqual(comparison.order_results[0].filled_shares, 100)
        self.assertTrue(all(known_value(s.available_cash) >= 0 for s in comparison.account_snapshots))

    def test_gap_cash_rejection_clears_only_estimate(self):
        pilot, market = gap_fixture(next_price=12., maximum=900)
        result = run(pilot, market, 1)
        order = pilot.trajectory.transitions[0].projection.orders[0]
        self.assertEqual(order.shares, 900)
        self.assertEqual(result.order_results[0].reason, 'insufficient_cash')
        self.assertEqual(result.order_results[0].filled_shares, 0)
        self.assertTrue(pilot.trajectory.transitions[0].projection.commitments)
        self.assertFalse(pilot._commitments)
        self.assertEqual(result.account_snapshots[-1].cash, 10000.)
        self.assertEqual(result.account_snapshots[-1].available_cash, 10000.)
        self.assertTrue(all(known_value(s.available_cash) >= 0 for s in result.account_snapshots))

    def test_signal_limit_up_can_buy_at_next_open(self):
        bars = [bar(CODES[0], d, 10.5) for d in DAYS[1:]]
        bars.insert(0, replace(bar(CODES[0], DAYS[0], 11.), limit_up=True,
                               absolute_limit_down_price=9., absolute_limit_up_price=11.))
        market = SyntheticMarketProvider(bars)
        pilot, _, _ = setup_pilot(count=1, market=market, capital=10000.)
        result = run(pilot, market, 1)
        self.assertTrue(pilot.trajectory.transitions[0].raw.targets)
        self.assertTrue(any(r.filled_shares > 0 for r in result.order_results))
        self.assertTrue(all(r.order.limit_price is None for r in result.order_results))

    def test_signal_limit_down_can_exit_after_actual_unlock(self):
        bars = [bar(CODES[0], d, 10.) for d in DAYS]
        bars[2] = replace(bar(CODES[0], DAYS[2], 9.), limit_down=True,
                          absolute_limit_down_price=9., absolute_limit_up_price=11.)
        bars[3] = bar(CODES[0], DAYS[3], 9.5)
        market = SyntheticMarketProvider(bars)
        def heads(model, snapshot):
            control(model, branch='NO_NEW_ORDER' if snapshot.decision_ordinal == 2 else 'RETARGET',
                    select=snapshot.decision_ordinal == 1)
        pilot, _, _ = setup_pilot(count=1, market=market, controller=heads)
        result = run(pilot, market, 3)
        last = pilot.trajectory.transitions[2]
        self.assertTrue(last.snapshot.account.positions)
        self.assertFalse(last.snapshot.account.locked)
        self.assertTrue(last.raw.exits)
        self.assertTrue(last.projection.orders)
        sells = [r for r in result.order_results if r.order.side == Side.SELL]
        self.assertTrue(sells)
        self.assertTrue(all(r.filled_shares > 0 for r in sells))
        self.assertFalse(result.account_snapshots[-1].positions)

    def test_own_t1_lock_at_signal_can_exit_next_open(self):
        def heads(model, snapshot):
            control(model, select=snapshot.decision_ordinal == 1)
        pilot, market, _ = setup_pilot(count=1, controller=heads, capital=10000.)
        pilot.rules[CODES[0]] = replace(pilot.rules[CODES[0]], maximum=100)
        result = run(pilot, market, 2, end=DAYS[2])
        transition = pilot.trajectory.transitions[1]
        self.assertEqual(transition.snapshot.account.positions[CODES[0]].shares, 100)
        self.assertEqual(transition.snapshot.account.locked[CODES[0]], 100)
        self.assertEqual(tuple(transition.observation.inventory[0, :3].tolist()), (100., 0., 100.))
        self.assertEqual(transition.raw.exits, (CODES[0],))
        self.assertEqual(len(transition.projection.orders), 1)
        self.assertEqual(transition.projection.orders[0].shares, 100)
        self.assertEqual(transition.projection.orders[0].side, Side.SELL)
        self.assertEqual([(r.order.side, r.filled_shares) for r in result.order_results],
                         [(Side.BUY, 100), (Side.SELL, 100)])
        fills = [(u.trading_date, u.trade.side) for u in pilot.updates if u.phase == 'fill' and u.trade is not None]
        self.assertEqual(fills, [(DAYS[1], Side.BUY), (DAYS[2], Side.SELL)])
        self.assertTrue(result.account_snapshots[1].positions)
        self.assertFalse(result.account_snapshots[-1].positions)
        self.assertFalse(pilot._commitments)

    def test_public_bridge_contract(self):
        self.assertTrue(callable(project_intent))
        self.assertTrue(callable(PortfolioPilot.predecision_callback))
        self.assertTrue(callable(PortfolioTrajectory.finish))
        self.assertTrue(hasattr(FixturePoint, '__dataclass_fields__'))

    def test_real_three_decisions_replay_and_terminal_cash(self):
        pilot, market, _ = setup_pilot()
        result = run(pilot, market)
        self.assertTrue(result.order_results)
        self.assertTrue(any(r.filled_shares > 0 for r in result.order_results), repr(result.order_results))
        self.assertEqual(len(pilot.trajectory.transitions), 3)
        for t in pilot.trajectory.transitions:
            self.assertEqual(t.snapshot.active_pending_orders, ())
            self.assertTrue(t.projection.activated)
            self.assertEqual(t.binding.availability_status, 'unknown')
        self.assertTrue(pilot.trajectory.transitions[1].snapshot.account.positions)
        self.assertFalse(pilot._commitments)
        self.assertLessEqual(pilot.peak_union, 10)
        for snapshot in result.account_snapshots:
            self.assertGreaterEqual(known_value(snapshot.available_cash), 0)
        traces = [(t.trace.seal, t.trace.tokens, t.trace.joint.clone()) for t in pilot.trajectory.transitions]
        for prob, saved in zip(pilot.trajectory.evaluate_actions(pilot.policy), traces, strict=True):
            torch.testing.assert_close(prob.joint.detach(), saved[2])
        for t, saved in zip(pilot.trajectory.transitions, traces, strict=True):
            self.assertEqual((t.trace.seal, t.trace.tokens), saved[:2])
        total = known_value(pilot.trajectory.initial_reward) + sum(known_value(t.reward) for t in pilot.trajectory.transitions)
        self.assertAlmostEqual(total, log(result.account_snapshots[-1].nav / 100000.))

    def test_cutoff_units_missing_mark_rejected(self):
        pilot, market, points = setup_pilot()
        run(pilot, market, 1)
        snapshot = pilot.trajectory.transitions[0].snapshot
        point = points[0]
        for bad in (replace(point, decision_ordinal=2), replace(point, unit_schema='unknown'),
                    replace(point, windows_known_at=point.info_cutoff + timedelta(seconds=1)),
                    replace(point, bars={}), replace(point, codes=point.codes[:1])):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    build_observation(snapshot, bad, pilot.policy)

    def test_account_identity_rejected(self):
        pilot, market, _ = setup_pilot()
        run(pilot, market, 1)
        snapshot = pilot.trajectory.transitions[0].snapshot
        pilot2, _, _ = setup_pilot()
        pilot2.predecision_callback(snapshot)
        with self.assertRaisesRegex(ValueError, 'identity'):
            pilot2.orders_for(trading_date=snapshot.trading_date, signal_time=snapshot.signal_time,
                              account=replace(snapshot.account), market=None)

    def test_keep_locked_is_full_quantity_not_fixed_equity(self):
        def heads(model, snapshot):
            control(model, keep=snapshot.decision_ordinal > 1, select=snapshot.decision_ordinal == 1)
        pilot, market, _ = setup_pilot(controller=heads)
        run(pilot, market, 2)
        transition = pilot.trajectory.transitions[1]
        self.assertTrue(transition.snapshot.account.locked)
        for code, quantity in transition.raw.keep:
            self.assertEqual(quantity, transition.snapshot.account.positions[code].shares)
        self.assertFalse(transition.projection.orders)
        self.assertEqual(transition.observation.fixed_value, 0.)
        self.assertAlmostEqual(transition.observation.nav,
                               transition.snapshot.account.cash + float(transition.observation.inventory[:, 3].sum()))

    def test_no_new_order_old_order_really_executes_before_snapshot(self):
        def heads(model, snapshot):
            control(model, branch='NO_NEW_ORDER' if snapshot.decision_ordinal > 1 else 'RETARGET')
        pilot, market, _ = setup_pilot(controller=heads)
        result = run(pilot, market, 2)
        second = pilot.trajectory.transitions[1]
        self.assertEqual(second.raw.branch, 'NO_NEW_ORDER')
        self.assertEqual(second.snapshot.active_pending_orders, ())
        self.assertTrue(second.snapshot.account.positions)
        self.assertFalse(second.projection.orders)
        self.assertTrue(all(r.filled_shares > 0 for r in result.order_results))

    def test_pending_defensive_frozen_contract_only(self):
        """Pending at predecision is not reachable in ordinary daily T1 core runs."""
        pilot, market, points = setup_pilot()
        run(pilot, market, 1)
        t = pilot.trajectory.transitions[0]
        pending = PendingOrder('local-only', DAYS[0], t.snapshot.signal_time, DAYS[1], CODES[0],
                               Side.BUY, 100, None, None, None, None)
        snapshot = replace(t.snapshot, active_pending_orders=(pending,))
        obs = build_observation(snapshot, points[0], pilot.policy)
        self.assertEqual(obs.carry, (CODES[0],))
        self.assertEqual(float(obs.inventory[0, 6]), 100.)
        for branch, override in (('NO_NEW_ORDER', None), ('RETARGET', 'RETARGET_BLOCKED_PENDING_NO_CANCEL')):
            projected = project_intent(RawIntent(branch), obs, snapshot, bars=points[0].bars,
                                        rules=pilot.rules, costs=pilot.costs, execution=pilot.execution)
            self.assertFalse(projected.activated)
            self.assertFalse(projected.orders)
            self.assertEqual(projected.override, override)
            self.assertIs(snapshot.active_pending_orders[0], pending)
            self.assertIsNone(pending.order_id)
        with self.assertRaisesRegex(ValueError, 'cash_amount'):
            build_observation(replace(snapshot, active_pending_orders=(replace(pending, shares=None, cash_amount=100.),)),
                              points[0], pilot.policy)

    def test_fixed_equity_neutral_components_contract(self):
        """Detached DTO accounting contract; no claim this seeds the public runner."""
        pilot, market, points = setup_pilot()
        run(pilot, market, 1)
        t = pilot.trajectory.transitions[0]
        valuation = Valuation(CODES[0], 20., 10., 200., 'synthetic', DAYS[0])
        entitlement = UnlistedEntitlement('bonus', CODES[0], 20., DAYS[2], 0., valuation)
        components = replace(t.snapshot.components, net_receivables=80., gross_receivables=100.,
                             withholding_payable=20., unlisted_market_value=200., cashbook_liabilities=30.,
                             pending_cash_total=50., cashbook_reservations=40., blocked_cash=90.,
                             authoritative_nav=100250.)
        account = replace(t.snapshot.account, available_cash=99910., nav=100250.,
                          cash_book=FrozenCashBook({'reserved': 40.}, {'tax': 30.}, {}))
        snapshot = replace(t.snapshot, account=account, components=components,
                           unlisted_entitlements={'bonus': entitlement}, pending_cash={'clearing': 50.},
                           cash_receivables={'div': Receivable('div', CODES[0], 80., DAYS[2], 100., 20.)})
        obs = build_observation(snapshot, points[0], pilot.policy)
        self.assertEqual(obs.fixed_value, 250.)
        self.assertEqual(obs.available_cash, 99910.)
        self.assertEqual(obs.commitments, 0.)
        self.assertEqual(obs.carry, (CODES[0],))

    def test_same_point_signal_mismatch_and_consumption(self):
        pilot, market, _ = setup_pilot()
        run(pilot, market, 1)
        snapshot = pilot.trajectory.transitions[0].snapshot
        other, _, _ = setup_pilot()
        other.predecision_callback(snapshot)
        with self.assertRaisesRegex(ValueError, 'cutoff'):
            other.orders_for(trading_date=snapshot.trading_date, signal_time=snapshot.signal_time + timedelta(seconds=1),
                             account=snapshot.account, market=None)
        with self.assertRaisesRegex(ValueError, 'callback'):
            other.orders_for(trading_date=snapshot.trading_date, signal_time=snapshot.signal_time,
                             account=snapshot.account, market=None)

    def test_new_orders_never_credit_sells_to_release_slots(self):
        codes = tuple(f'{i+1:06}.SZ' for i in range(11))
        market = SyntheticMarketProvider(bar(c, d, is_trading=d != DAYS[3]) for d in DAYS for c in codes)
        def heads(model, snapshot):
            control(model, keep=False, select=snapshot.decision_ordinal < 3)
        pilot, _, _ = setup_pilot(count=11, market=market, controller=heads, capital=1000000.)
        result = run(pilot, market, 3, end=DAYS[4])
        self.assertEqual(len(pilot.trajectory.transitions[1].snapshot.account.positions), 10)
        second = pilot.trajectory.transitions[1]
        unheld = set(codes) - set(second.snapshot.account.positions)
        self.assertTrue(any(a.reason == 'occupancy_no_sell_credit' for a in second.projection.audit))
        self.assertFalse(any(o.side == Side.BUY and o.instrument_id in unheld for o in second.projection.orders))
        self.assertTrue(any(r.status == 'rejected' and r.order.side == Side.SELL and r.reason == 'suspended'
                            for r in result.order_results), repr(result.order_results))
        self.assertLessEqual(pilot.peak_union, 10)

    def test_high_fees_clip_cash_using_public_broker(self):
        costs = CostConfig(commission_rate=1., min_commission=300., transfer_fee_rate=.01)
        pilot, market, _ = setup_pilot(costs=costs, capital=3000.)
        with torch.no_grad():
            pilot.policy.actor.mu_head.weight.zero_()
            pilot.policy.actor.mu_head.bias.fill_(3.)
        result = run(pilot, market, 1)
        self.assertTrue(any(a.reason == 'cash_fee_lot_clipped' for a in pilot.trajectory.transitions[0].projection.audit))
        self.assertTrue(all(known_value(s.available_cash) >= 0 for s in result.account_snapshots))

    def test_market_without_absolute_bounds_can_execute(self):
        market = SyntheticMarketProvider(make_bar(c, d, 10.) for d in DAYS for c in CODES)
        pilot, _, _ = setup_pilot(market=market)
        result = run(pilot, market, 1)
        self.assertTrue(any(r.filled_shares > 0 for r in result.order_results))
        self.assertTrue(all(r.order.limit_price is None for r in result.order_results))

    def test_initial_gain_is_not_first_action_return(self):
        pilot, market, _ = setup_pilot()
        run(pilot, market, 1)
        t = deepcopy_transition(pilot.trajectory.transitions[0], nav=110.)
        trajectory = PortfolioTrajectory(100.)
        trajectory.append(t)
        trajectory.finish(121.)
        self.assertAlmostEqual(known_value(trajectory.initial_reward), log(1.1))
        self.assertAlmostEqual(known_value(t.reward), log(1.1))
        self.assertNotAlmostEqual(known_value(t.reward), log(1.21))

    def test_net_dividend_reward_belongs_to_correct_transition(self):
        def heads(model, snapshot):
            control(model, branch='RETARGET' if snapshot.decision_ordinal == 1 else 'NO_NEW_ORDER')
        base, market, _ = setup_pilot(controller=heads)
        run(base, market, 3)
        pilot, _, _ = setup_pilot(controller=heads)
        operations = {
            DAYS[1]: (RecordPosition('record', 'div', CODES[0], DAYS[1]),),
            DAYS[2]: (CreateCashReceivable('create', 'div', CODES[0], 'record', 1., DAYS[2], DAYS[2], .2),
                      CashPayment('pay', 'div', DAYS[2])),
        }
        result = run(pilot, market, 3, actions=lambda d: operations.get(d, ()))
        ts = pilot.trajectory.transitions
        qty = ts[1].snapshot.account.positions[CODES[0]].shares
        self.assertAlmostEqual(known_value(ts[0].reward), known_value(base.trajectory.transitions[0].reward))
        self.assertAlmostEqual(known_value(ts[1].next_nav) - known_value(base.trajectory.transitions[1].next_nav), qty * .8)
        self.assertGreater(known_value(ts[1].reward), 0.)
        self.assertAlmostEqual(known_value(ts[2].reward), 0.)
        self.assertEqual(result.account_snapshots[-1].receivables_value, 0.)

    def test_common_initialization_raw_replay_and_buffers(self):
        arm_a = policy('A')
        arm_b = EncoderPolicy(deepcopy(arm_a.encoder), deepcopy(arm_a.actor), arm='B')
        for key, value in arm_a.state_dict().items():
            torch.testing.assert_close(value, arm_b.state_dict()[key], rtol=0, atol=0)
        before = {key: value.clone() for key, value in arm_a.named_buffers()}
        a, market, _ = setup_pilot(arm_a)
        b, _, _ = setup_pilot(arm_b)
        run(a, market, 1)
        run(b, market, 1)
        ta, tb = a.trajectory.transitions[0], b.trajectory.transitions[0]
        self.assertEqual(ta.raw, tb.raw)
        self.assertEqual(ta.trace.tokens, tb.trace.tokens)
        torch.testing.assert_close(ta.trace.joint, tb.trace.joint, atol=0, rtol=0)
        a.trajectory.evaluate_actions(arm_a)[0].joint.backward()
        b.trajectory.evaluate_actions(arm_b)[0].joint.backward()
        self.assertTrue(any(p.grad is not None for p in arm_a.encoder.parameters()))
        self.assertTrue(all(p.grad is None for p in arm_b.encoder.parameters()))
        for arm in (arm_a, arm_b):
            self.assertFalse(arm.training)
            for key, value in arm.named_buffers():
                torch.testing.assert_close(value, before[key], rtol=0, atol=0)
            self.assertTrue(all(p.grad is None for n, p in arm.encoder.named_parameters() if n.startswith('fc_')))

    def test_partial_is_terminal_without_automatic_retry(self):
        history = tuple(DAYS[0] - timedelta(days=i) for i in range(25, 0, -1)) + DAYS
        market = SyntheticMarketProvider(bar(c, d, amount=1000000.) for d in history for c in CODES)
        def heads(model, snapshot):
            control(model, branch='RETARGET' if snapshot.decision_ordinal == 1 else 'NO_NEW_ORDER')
        pilot, _, _ = setup_pilot(market=market, costs=CostConfig(p_cap=.003), controller=heads)
        result = run(pilot, market, 2)
        self.assertTrue(any(r.status == 'partial' for r in result.order_results), repr(result.order_results))
        self.assertFalse(pilot._commitments)
        self.assertFalse(pilot.trajectory.transitions[1].projection.orders)
        self.assertEqual(pilot.trajectory.transitions[1].snapshot.active_pending_orders, ())
        self.assertEqual(len(result.order_results), len(pilot.trajectory.transitions[0].projection.orders))

    def test_real_exit_after_unlock_uses_actual_core_receipts(self):
        def heads(model, snapshot):
            control(model, branch='NO_NEW_ORDER' if snapshot.decision_ordinal == 2 else 'RETARGET',
                    select=snapshot.decision_ordinal == 1)
        pilot, market, _ = setup_pilot(controller=heads)
        result = run(pilot, market, 3)
        final_action = pilot.trajectory.transitions[2]
        self.assertTrue(final_action.raw.exits)
        self.assertFalse(final_action.snapshot.account.locked)
        sells = [receipt for receipt in result.order_results if receipt.order.side == Side.SELL]
        self.assertTrue(sells)
        self.assertTrue(all(receipt.filled_shares > 0 for receipt in sells))
        self.assertFalse(result.account_snapshots[-1].positions)
        self.assertTrue(final_action.receipts)
        self.assertTrue(all(target == 0 for _, target in final_action.projection.targets))

    def test_report_actual_core_origin(self):
        root = Path(backtest_core.__file__).resolve().parents[2]
        commit = 'UNKNOWN'
        if (root / '.git').exists():
            process = subprocess.run(['git', '-C', str(root), 'rev-parse', 'HEAD'], capture_output=True,
                                     text=True, check=True, timeout=10)
            commit = process.stdout.strip()
        print(f'ACTUAL_CORE={backtest_core.__file__}; VERSION={backtest_core.__version__}; '
              f'SOURCE_COMMIT={commit}')
        self.assertEqual(backtest_core.__version__, '0.2.1')

    def test_runner_rejects_filtered_candidate_universe(self):
        pilot, market, _ = setup_pilot()
        original = pilot.inputs
        def filtered(snapshot):
            point = original(snapshot)
            return replace(point, codes=point.codes[:1], universe=point.universe[:1],
                           windows=point.windows[:1], eligible=point.eligible[:1])
        pilot.inputs = filtered
        with self.assertRaisesRegex(ValueError, 'universe'):
            run(pilot, market, 1)

    def test_runner_rejects_arbitrary_eligibility_filter(self):
        pilot, market, _ = setup_pilot()
        original = pilot.inputs
        pilot.inputs = lambda snapshot: replace(original(snapshot), eligible=(False, True))
        with self.assertRaisesRegex(ValueError, 'eligibility'):
            run(pilot, market, 1)


if __name__ == '__main__':
    unittest.main()
