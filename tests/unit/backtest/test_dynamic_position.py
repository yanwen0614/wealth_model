import unittest
from types import SimpleNamespace
from unittest.mock import patch

from backtest.cnn_adapter.common import signal_time_for
from backtest.cnn_adapter.dynamic_position import DynamicPositionStrategy
from backtest.cnn_adapter.execution_audit import ExitOnlyStrategy, build_terminal_plan
from tests.unit.backtest.dynamic_fixtures import CODE, DAYS, TinyAdapter, TinyMarket, account, inputs
from tests.unit.backtest.test_dynamic_targets import update


class TestDynamicPosition(unittest.TestCase):
    def make(self, *, ca=(), occupied=(), adapter=None):
        occupancy = SimpleNamespace(occupied_codes=frozenset(occupied))
        strategy = DynamicPositionStrategy(adapter or TinyAdapter(), inputs(ca), occupancy,
                                            build_terminal_plan(DAYS[20:40], DAYS[36], buffer_days=3))
        return strategy

    @staticmethod
    def decide(strategy, index, view, market):
        return strategy.orders_for(trading_date=DAYS[index], signal_time=signal_time_for(DAYS[index]),
                                   account=view, market=market)

    def test_entry_reserves_fee_and_pending_slot_before_submitted(self):
        strategy = self.make()
        orders = self.decide(strategy, 21, account(), TinyMarket())
        self.assertEqual([(o.instrument_id, o.shares) for o in orders], [(CODE, 400)])
        self.assertEqual(strategy.book.commitments, 4005)
        self.assertEqual(strategy.book.pending_buy_codes, {CODE})
        self.assertEqual(self.decide(strategy, 21, account(), TinyMarket()), ())
        self.assertEqual(self.decide(strategy, 22, account(), TinyMarket()), ())

    def test_full_union_blocks_eleventh_even_without_normal_position(self):
        occupied = {f'old{i}' for i in range(10)}
        strategy = self.make(occupied=occupied)
        self.assertEqual(self.decide(strategy, 21, account(), TinyMarket()), ())
        self.assertEqual(strategy.book.commitments, 0)

    def test_cash_is_reserved_per_intent_and_does_not_spend_future_sell_proceeds(self):
        second = '000002.SZ'
        strategy = self.make(adapter=TinyAdapter({DAYS[21]: {CODE: 2.0, second: 1.0}}))
        orders = self.decide(strategy, 21, account(cash=6_000), TinyMarket())
        self.assertEqual([(order.instrument_id, order.shares) for order in orders], [(CODE, 400), (second, 100)])
        self.assertEqual(strategy.book.commitments, 5_010)
        self.assertEqual(strategy.book.cycles[second].target, 400)

    def test_half_is_sell_floor_not_retained_floor_and_does_not_recurse(self):
        strategy = self.make(occupied=(CODE,))
        cycle = strategy.book.start(CODE, DAYS[19])
        cycle.first_fill = DAYS[19]
        cycle.set_target('PROBE', 300, 'initial')
        market = TinyMarket({(CODE, DAYS[20]): 9.9})
        orders = self.decide(strategy, 21, account(300), market)
        self.assertEqual([order.shares for order in orders], [100])
        self.assertEqual(cycle.target, 200)
        intent = strategy.book.intents[orders[0].order_id]
        strategy.book.on_update(update(intent, 1, 'submitted'))
        strategy.book.on_update(update(intent, 2, 'fill', shares=100))
        strategy.book.on_update(update(intent, 3, 'terminal', status='filled'))
        self.assertEqual(self.decide(strategy, 22, account(200), market), ())
        self.assertEqual(cycle.target, 200)

    def test_zero_lot_half_is_not_a_fill_or_completed_exit(self):
        strategy = self.make(occupied=(CODE,))
        cycle = strategy.book.start(CODE, DAYS[19])
        cycle.first_fill = DAYS[19]
        cycle.set_target('PROBE', 100, 'initial')
        self.assertEqual(self.decide(strategy, 21, account(100), TinyMarket({(CODE, DAYS[20]): 9.9})), ())
        self.assertTrue(cycle.trimmed)
        self.assertEqual(cycle.target, 100)
        self.assertEqual(len(strategy.book.intents), 0)
        self.assertTrue(any(row['kind'] == 'half_zero_lot_not_executed' for row in strategy.trace))

    def test_upgrade_above_reference_target_is_no_sell_and_consumes_upgrade(self):
        strategy = self.make(occupied=(CODE,))
        cycle = strategy.book.start(CODE, DAYS[19])
        cycle.first_fill, cycle.confirmation_count, cycle.last_index = DAYS[19], 2, 20
        cycle.set_target('PROBE', 1200, 'initial')
        self.assertEqual(self.decide(strategy, 21, account(1200, cost=10), TinyMarket()), ())
        self.assertEqual((cycle.stage, cycle.target, cycle.upgraded), ('CONFIRMED', 1200, True))
        self.assertEqual(self.decide(strategy, 22, account(1200, cost=10, nav=200_000), TinyMarket()), ())
        self.assertEqual(cycle.target, 1200)

    def test_ca_keeps_real_pending_order_but_invalidates_nonzero_goal(self):
        strategy = self.make(ca=((CODE, DAYS[21]),), occupied=(CODE,))
        cycle = strategy.book.start(CODE, DAYS[19])
        cycle.first_fill = DAYS[19]
        cycle.set_target('CONFIRMED', 900, 'initial')
        old = strategy.book.reserve(CODE, 'buy', 500, 5005.0)
        self.assertEqual(self.decide(strategy, 21, account(400), TinyMarket()), ())
        self.assertIsNone(cycle.target)
        self.assertTrue(cycle.ca_blocked)
        self.assertFalse(old.terminal)
        self.assertEqual(strategy.book.commitments, 5005)
        with patch.object(strategy, '_rank', return_value={CODE: 601}):
            self.assertEqual(self.decide(strategy, 22, account(400), TinyMarket()), ())
        self.assertEqual(cycle.target, 0)
        self.assertFalse(old.terminal)

    def test_coordinated_terminal_sells_once_in_registered_book_including_buffer(self):
        strategy = self.make(occupied=(CODE,))
        cycle = strategy.book.start(CODE, DAYS[21])
        cycle.set_target('PROBE', 300, 'initial')
        wrapper = ExitOnlyStrategy(strategy, strategy.terminal_plan, coordinated=True)
        orders = wrapper.orders_for(trading_date=DAYS[36], signal_time=signal_time_for(DAYS[36]),
                                     account=account(300), market=TinyMarket())
        self.assertEqual([order.shares for order in orders], [300])
        self.assertIn(orders[0].order_id, strategy.book.intents)
        self.assertEqual(wrapper.orders_for(trading_date=DAYS[37], signal_time=signal_time_for(DAYS[37]),
                                            account=account(300), market=TinyMarket()), ())
        self.assertFalse(strategy.book.intents[orders[0].order_id].terminal)
        self.assertEqual(wrapper.suppressed_orders, ())

    def test_future_predictions_prices_and_labels_do_not_change_prefix_goals(self):
        outputs = []
        for future in (1.0, 1_000_000.0):
            adapter = TinyAdapter({DAYS[24]: {CODE: future}})
            adapter.true_ret = {DAYS[21]: future, DAYS[24]: -future}
            strategy = self.make(occupied=(CODE,), adapter=adapter)
            cycle = strategy.book.start(CODE, DAYS[19])
            cycle.first_fill = DAYS[19]
            cycle.set_target('PROBE', 400, 'initial')
            market = TinyMarket({(CODE, DAYS[24]): future})
            for index in (21, 22, 23):
                self.decide(strategy, index, account(400), market)
            self.assertEqual(adapter.queries, list(DAYS[21:24]))
            self.assertTrue(all(call[2] <= DAYS[23] for call in market.calls))
            outputs.append(strategy.trace)
        self.assertEqual(outputs[0], outputs[1])

    def test_missing_prediction_does_not_break_two_valid_weak_market_days(self):
        strategy = self.make(occupied=(CODE,), adapter=TinyAdapter({DAYS[22]: {}}))
        cycle = strategy.book.start(CODE, DAYS[19])
        cycle.first_fill = DAYS[19]
        cycle.set_target('PROBE', 300, 'initial')
        market = TinyMarket({(CODE, DAYS[20]): 9.9, (CODE, DAYS[21]): 9.8})
        self.assertEqual(self.decide(strategy, 21, account(300, price=9.8, cost=10), market), ())
        orders = self.decide(strategy, 22, account(300, cost=10), market)
        self.assertEqual(cycle.target, 0)
        self.assertEqual([order.shares for order in orders], [300])
