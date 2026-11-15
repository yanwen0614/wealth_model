import unittest
from types import SimpleNamespace

from backtest.cnn_adapter.dynamic_targets import DynamicPolicy, DynamicTargetBook
from tests.unit.backtest.dynamic_fixtures import CODE, DAYS


def update(item, sequence, phase, *, shares=0, status=None):
    trade = (SimpleNamespace(instrument_id=CODE, side=SimpleNamespace(value=item.side), shares=shares)
             if phase == 'fill' else None)
    return SimpleNamespace(event_id=f'e{sequence}', sequence_no=sequence, phase=SimpleNamespace(value=phase),
        active_orders={}, order_id=item.order_id, trade=trade, fill_id=f'f{sequence}' if trade else None,
        order_status=status, trading_date=DAYS[22], cash_delta=-(10 * shares + 5) if trade else 0)


class TestDynamicTargetBook(unittest.TestCase):
    def setUp(self):
        self.book = DynamicTargetBook()
        self.cycle = self.book.start(CODE, DAYS[21])
        self.cycle.set_target('PROBE', 400, 'hand_calculated_400')

    def test_partial_is_terminal_order_but_not_completed_target_and_retry_new_id(self):
        item = self.book.reserve(CODE, 'buy', 400, 4005.0)
        self.book.on_update(update(item, 1, 'submitted'))
        fill = update(item, 2, 'fill', shares=200)
        self.book.on_update(fill)
        self.assertEqual(self.book.commitments, 4005.0)
        self.assertEqual(self.cycle.first_fill, DAYS[22])
        self.book.on_update(fill)
        self.assertEqual(item.filled, 200)
        self.book.on_update(update(item, 3, 'terminal', status='partial'))
        self.assertEqual(self.book.commitments, 0)
        self.assertEqual(self.cycle.target, 400)
        retry = self.book.reserve(CODE, 'buy', 200, 2005.0)
        self.assertNotEqual(retry.order_id, item.order_id)

    def test_pending_buy_blocks_both_same_and_opposite_intents(self):
        self.book.reserve(CODE, 'buy', 400, 4005.0)
        self.cycle.set_target('EXIT_LATCHED', 0, 'new_information')
        for side in ('buy', 'sell'):
            with self.subTest(side=side), self.assertRaises(ValueError):
                self.book.reserve(CODE, side, 100, 0.0)
        self.assertEqual(self.book.pending_buy_codes, {CODE})

    def test_confirmation_starts_at_fill_and_missing_rank_resets_but_not_weak(self):
        self.cycle.counts(DAYS[21], 21, True, False)
        self.assertEqual(self.cycle.confirmation_count, 0)
        self.cycle.first_fill = DAYS[22]
        self.cycle.counts(DAYS[22], 22, True, False)
        self.cycle.counts(DAYS[23], 23, True, False)
        self.assertEqual(self.cycle.confirmation_count, 2)
        self.cycle.counts(DAYS[24], 24, False, True)
        self.cycle.counts(DAYS[25], 25, False, True)
        self.assertEqual((self.cycle.confirmation_count, self.cycle.weak_count), (0, 2))
        self.cycle.counts(DAYS[26], 26, False, None)
        self.assertEqual(self.cycle.weak_count, 0)

    def test_ca_invalidates_nonzero_target_but_zero_exit_survives(self):
        self.cycle.invalidate_ca()
        self.assertIsNone(self.cycle.target)
        self.assertTrue(self.cycle.ca_blocked)
        self.cycle.set_target('EXIT_LATCHED', 0, 'rank')
        self.cycle.invalidate_ca()
        self.assertEqual(self.cycle.target, 0)

    def test_unknown_fill_and_contradictory_duplicate_fail(self):
        item = self.book.reserve(CODE, 'buy', 400, 4005.0)
        submitted = update(item, 1, 'submitted')
        self.book.on_update(submitted)
        submitted.cash_delta = 1
        with self.assertRaises(ValueError):
            self.book.on_update(submitted)

    def test_only_the_registered_primary_and_neighbours_are_constructible(self):
        self.assertEqual(DynamicPolicy().confirmation_days, 3)
        with self.assertRaises(ValueError):
            DynamicPolicy(5)

    def test_no_fill_before_submission_or_unknown_order_is_accepted(self):
        item = self.book.reserve(CODE, 'buy', 400, 4005.0)
        with self.assertRaisesRegex(ValueError, 'before SUBMITTED'):
            self.book.on_update(update(item, 1, 'fill', shares=100))
        foreign = update(item, 2, 'submitted')
        foreign.order_id = 'unknown-external-buy'
        with self.assertRaisesRegex(ValueError, 'unmanaged'):
            self.book.on_update(foreign)
