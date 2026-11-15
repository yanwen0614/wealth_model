import unittest

from backtest.cnn_adapter.common import signal_time_for
from tests.unit.backtest.dynamic_fixtures import CODE, DAYS, TinyMarket, account, bar, inputs


class TestDynamicInputs(unittest.TestCase):
    def test_twenty_market_days_not_twenty_surviving_stock_rows(self):
        market = TinyMarket()
        market.missing.add((CODE, DAYS[19]))
        value = inputs().at(DAYS[21], signal_time_for(DAYS[21]), [CODE], market, {})[CODE]
        self.assertIsNone(value.weak)
        self.assertEqual(value.audit['required_trend_dates'], [day.isoformat() for day in DAYS[1:21]])
        self.assertEqual(len(value.audit['observed_trend_dates']), 19)

    def test_equal_mean_is_nonweak_and_T_plus_one_is_never_requested(self):
        market = TinyMarket({(CODE, DAYS[22]): 1_000_000.0})
        value = inputs().at(DAYS[21], signal_time_for(DAYS[21]), [CODE], market, {})[CODE]
        self.assertFalse(value.weak)
        self.assertEqual(market.calls, [((CODE,), DAYS[1], DAYS[21])])

    def test_fresh_T_mismatch_is_wiring_error_missing_quote_is_unavailable(self):
        context, market = inputs(), TinyMarket()
        with self.assertRaisesRegex(ValueError, 'mark mismatch'):
            context.at(DAYS[21], signal_time_for(DAYS[21]), [CODE], market, account(100, price=9).positions)
        market.missing.add((CODE, DAYS[21]))
        value = context.at(DAYS[21], signal_time_for(DAYS[21]), [CODE], market, account(100).positions)[CODE]
        self.assertIsNone(value.price)
        self.assertFalse(value.weak)

    def test_before_close_and_future_source_row_fail(self):
        context, market = inputs(), TinyMarket()
        with self.assertRaisesRegex(ValueError, 'before T close'):
            context.at(DAYS[21], signal_time_for(DAYS[21]).replace(hour=9), [CODE], market, {})
        original = market.get_bars

        def malicious(instrument_ids, start, end, interval='1d'):
            result = original(instrument_ids, start, end, interval)
            result[CODE] += (bar(DAYS[22]),)
            return result

        market.get_bars = malicious
        with self.assertRaisesRegex(ValueError, 'cutoff'):
            context.at(DAYS[21], signal_time_for(DAYS[21]), [CODE], market, {})

    def test_CA_today_or_inside_history_disables_trend_but_future_CA_does_not(self):
        for effective, expected in ((DAYS[10], None), (DAYS[21], None), (DAYS[22], False)):
            with self.subTest(effective=effective):
                value = inputs([(CODE, effective)]).at(
                    DAYS[21], signal_time_for(DAYS[21]), [CODE], TinyMarket(), {})[CODE]
                self.assertEqual(value.weak, expected)

    def test_fee_inclusive_reference_quantity_is_hand_calculated(self):
        context = inputs()
        self.assertEqual(context.affordable(DAYS[21], CODE, 10.0, 5_000), 400)
        self.assertEqual(context.reference_cost(DAYS[21], CODE, 400, 10.0), 4_005)
        self.assertEqual(context.affordable(DAYS[21], CODE, 10.0, 5_005), 500)
