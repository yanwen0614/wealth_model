"""真实core小接口与冻结旧runner输出parity；无文件行情或远端。"""
import dataclasses
import json
import subprocess
import sys
import types
import unittest
from collections.abc import Mapping
from datetime import date, datetime, timedelta
from pathlib import Path
from unittest.mock import patch

import numpy as np
from backtest_core.contracts.config import ExecutionConfig

from backtest.cnn_adapter import runner
from backtest.cnn_adapter.ca.corporate_actions import CorporateActionEvent, CorporateActionProvider
from backtest.cnn_adapter.dynamic_inputs import DynamicInputs
from backtest.cnn_adapter.dynamic_position import DynamicStrategyFactory
from tests.unit.backtest.dynamic_fixtures import CODE, DAYS, TinyMarket, inputs

ROOT = Path(__file__).resolve().parents[3]
FROZEN = '8e7f92a9edc620b226be2a578f14e5fcc2f45d30'
FROZEN_BLOBS = {'runner': 'e7bc776379e7aeea55a41b127b7afb3e3d74ce71',
                'execution_audit': '02ad0ebf57b182a0965284cc40b0f6b5f3efe884'}


def plain(value):
    if dataclasses.is_dataclass(value):
        return {field.name: plain(getattr(value, field.name)) for field in dataclasses.fields(value)}
    if isinstance(value, Mapping):
        return {key: plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(item) for item in value]
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    return value


def cache(labels=0.0):
    days = DAYS[21:27]
    return {'dates': np.asarray(days, dtype='datetime64[D]'), 'codes': np.asarray([CODE] * len(days)),
            'exp_ret': np.ones(len(days)), 'true_ret': np.full(len(days), labels)}


def stable_bytes(outcome):
    return json.dumps(plain({'trades': outcome.result.trades, 'snapshots': outcome.result.account_snapshots,
        'orders': outcome.result.order_results, 'metrics': outcome.account_evaluation,
        'buffer_metrics': outcome.buffer_evaluation, 'config_hash': outcome.config_hash}),
        sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def frozen_modules(testcase):
    modules = {}
    for name in ('execution_audit', 'runner'):
        path = f'backtest/cnn_adapter/{name}.py'
        blob = subprocess.check_output(['git', 'rev-parse', f'{FROZEN}:{path}'], cwd=ROOT, text=True).strip()
        testcase.assertEqual(blob, FROZEN_BLOBS[name])
        source = subprocess.check_output(['git', 'cat-file', 'blob', blob], cwd=ROOT, text=True)
        module = types.ModuleType('tests_dynamic_frozen_8e_' + name)
        sys.modules[module.__name__] = module
        testcase.addCleanup(sys.modules.pop, module.__name__)
        aliases = ({'backtest.cnn_adapter.execution_audit': modules['execution_audit']} if name == 'runner' else {})
        with patch.dict(sys.modules, aliases):
            exec(compile(source, f'<frozen_8e_{name}>', 'exec'), module.__dict__)
        modules[name] = module
    testcase.assertIs(modules['runner'].ExitOnlyStrategy, modules['execution_audit'].ExitOnlyStrategy)
    from backtest.cnn_adapter.execution_audit import ExitOnlyStrategy

    testcase.assertIsNot(modules['runner'].ExitOnlyStrategy, ExitOnlyStrategy)
    return modules['runner'], modules['execution_audit']


class ObservedFactory(DynamicStrategyFactory):
    """测试只读捕获真实回调视图，不改账户、目标或策略执行。"""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.calls = []

    def __call__(self, request):
        built = super().__call__(request)
        strategy = self.strategy
        assert strategy is not None
        original = strategy.orders_for

        def observed(**kwargs):
            view = kwargs['account']
            captured = {'day': kwargs['trading_date'], 'available_cash': view.available_cash, 'nav': view.nav,
                        'positions': {code: item.shares for code, item in view.positions.items()},
                        'sequence_before': strategy.book._sequence}
            orders = original(**kwargs)
            self.calls.append({**captured, 'orders': orders})
            return orders

        strategy.orders_for = observed
        return built


class TestDynamicCoreContract(unittest.TestCase):
    def run_dynamic(self, labels=0.0, *, missing=None, volume=None, reject_day=None):
        market = TinyMarket({(CODE, DAYS[index]): 10 + 0.2 * (index - 21) for index in range(22, 30)})
        original_bar = market.get_bar

        def modified_bar(instrument_id, trading_date):
            value = original_bar(instrument_id, trading_date)
            assert value is not None
            if volume is not None:
                value = dataclasses.replace(value, volume=volume, amount=volume * value.close)
            if trading_date == reject_day:
                value = dataclasses.replace(value, limit_up=True)
            return value

        market.get_bar = modified_bar
        factory = DynamicStrategyFactory(inputs(), DAYS[26])
        scores = cache(labels)
        if missing is not None:
            mask = scores['dates'] != np.datetime64(missing)
            scores = {name: values[mask] for name, values in scores.items()}
        with patch.object(runner, 'CnnRawMarketDataProvider', lambda *args, **kwargs: market):
            result = runner.run_cnn_backtest(pred_cache=scores, parquet_path='unused', mode='target',
                initial_capital=100_000, execution_calendar=DAYS[20:30], evaluation_end=DAYS[26],
                raw_market_path='unused', corporate_action_provider=CorporateActionProvider(()), period_id='tiny',
                execution_config=ExecutionConfig(execution_mode='t1_open', final_liquidation='mark'),
                strategy_factory=factory, extra_observers=(factory,), maintain_main_missing_signals=True,
                coordinated_terminal=True, commission_rate_buy=0, commission_rate_sell=0,
                min_commission=5, stamp_tax_rate=0, transfer_fee_rate=0)
        strategy = factory.strategy
        assert strategy is not None
        return result, strategy

    def test_real_feedback_first_fill_confirmation_and_single_terminal_owner(self):
        outcome, strategy = self.run_dynamic()
        buys = [item for item in outcome.result.order_results if item.order.side.value == 'buy']
        self.assertEqual([item.order.shares for item in buys], [400, 500])
        self.assertTrue(all(item.filled_shares > 0 for item in buys))
        upgraded = [row for row in strategy.trace if row['kind'] == 'decision'
                    and row['cycles'][CODE]['stage'] == 'CONFIRMED']
        self.assertEqual(upgraded[0]['day'], DAYS[24].isoformat())
        self.assertEqual(upgraded[0]['cycles'][CODE]['first_fill'], DAYS[22])
        self.assertEqual(strategy.book.commitments, 0)
        for result in outcome.result.order_results:
            self.assertIn(result.order.order_id, strategy.book.intents)
        self.assertEqual(outcome.suppressed_orders, ())
        self.assertTrue(all(item.terminal for item in strategy.book.intents.values()))

    def test_true_ret_perturbation_preserves_actual_decision_and_order_bytes(self):
        left, left_strategy = self.run_dynamic(-99.0)
        right, right_strategy = self.run_dynamic(99.0)
        self.assertEqual(left_strategy.trace, right_strategy.trace)
        self.assertEqual(plain(left.result.order_results), plain(right.result.order_results))

    def test_main_missing_signal_gets_a_callback_and_resets_confirmation(self):
        outcome, strategy = self.run_dynamic(missing=DAYS[23])
        missing = [row for row in strategy.trace if row['kind'] == 'decision' and row['day'] == DAYS[23].isoformat()]
        self.assertEqual(len(missing), 1)
        self.assertEqual(missing[0]['cycles'][CODE]['confirmation_count'], 0)
        self.assertEqual(len([item for item in outcome.result.order_results if item.order.side.value == 'buy']), 1)
        self.assertFalse(any(row['kind'] == 'decision' and row['day'] == DAYS[20].isoformat() for row in strategy.trace))

    def test_real_capacity_partial_is_terminal_then_retried_with_new_identity(self):
        # ADV金额上限须在涨价及滑点后仍容纳一手；1000股历史量在此不足一手。
        outcome, strategy = self.run_dynamic(volume=1200)
        buys = [item for item in outcome.result.order_results if item.order.side.value == 'buy']
        self.assertEqual((buys[0].order.shares, buys[0].filled_shares, buys[0].status.value), (400, 100, 'partial'))
        self.assertEqual(buys[0].reason.value, 'capacity_exceeded')
        self.assertEqual(buys[1].order.shares, 300)
        self.assertNotEqual(buys[0].order.order_id, buys[1].order.order_id)
        self.assertTrue(all(item.terminal for item in strategy.book.intents.values()))

    def test_real_limit_reject_releases_reservation_without_faking_first_fill(self):
        outcome, strategy = self.run_dynamic(reject_day=DAYS[22])
        buys = [item for item in outcome.result.order_results if item.order.side.value == 'buy']
        self.assertEqual((buys[0].filled_shares, buys[0].status.value), (0, 'rejected'))
        self.assertEqual(buys[1].order.shares, 400)
        self.assertNotEqual(buys[0].order.order_id, buys[1].order.order_id)
        first_count = next(row for row in strategy.trace if row['kind'] == 'decision' and row['day'] == DAYS[22].isoformat())
        self.assertIsNone(first_count['cycles'][CODE]['first_fill'])
        self.assertEqual(first_count['cycles'][CODE]['confirmation_count'], 0)

    def test_default_runner_has_byte_parity_with_frozen_preimplementation_runner(self):
        baseline, _ = frozen_modules(self)
        market = TinyMarket()
        kwargs = {'pred_cache': cache(), 'parquet_path': 'unused', 'mode': 'target',
                  'initial_capital': 100_000, 'target_size': 10}
        with patch.object(baseline, 'CnnMarketDataProvider', lambda *args, **kw: market):
            old = baseline.run_cnn_backtest(**kwargs)
        with patch.object(runner, 'CnnMarketDataProvider', lambda *args, **kw: market):
            new = runner.run_cnn_backtest(**kwargs, maintain_main_missing_signals=False,
                                         coordinated_terminal=False)

        self.assertTrue(old.result.trades)
        self.assertEqual(stable_bytes(old), stable_bytes(new))

    def test_raw_ca_terminal_disabled_path_parity_uses_both_frozen_blobs(self):
        baseline, old_audit = frozen_modules(self)
        event = CorporateActionEvent(event_id='parity-bonus', instrument_id=CODE, kind='bonus',
            source_table='fixture', source_row_id='1', source_snapshot_hash='fixture-sha', source_version='v1',
            record_date=DAYS[23], ex_date=DAYS[24], listing_date=DAYS[27], share_ratio=0.1,
            ratio_denominator=10, rounding_rule='exact', reference_price=10.0,
            reference_source='fixture', reference_version='v1')
        market = TinyMarket()
        original = market.get_bar

        def ca_bar(instrument_id, trading_date):
            value = original(instrument_id, trading_date)
            assert value is not None
            return dataclasses.replace(value, corporate_action_reference_required=True) if trading_date == DAYS[24] else value

        market.get_bar = ca_bar
        kwargs = {'pred_cache': cache(), 'dates': DAYS[21:26], 'parquet_path': 'unused', 'mode': 'target',
                  'initial_capital': 100_000, 'target_size': 10, 'execution_calendar': DAYS[20:29],
                  'evaluation_end': DAYS[25], 'raw_market_path': 'unused',
                  'corporate_action_provider': CorporateActionProvider((event,)), 'period_id': 'raw-ca-parity',
                  'execution_config': ExecutionConfig(execution_mode='t1_open', final_liquidation='mark')}
        with patch.object(baseline, 'CnnRawMarketDataProvider', lambda *args, **kw: market), \
                patch.object(baseline, 'ExitOnlyStrategy', wraps=old_audit.ExitOnlyStrategy) as old_wrapper:
            old = baseline.run_cnn_backtest(**kwargs)
        with patch.object(runner, 'CnnRawMarketDataProvider', lambda *args, **kw: market), \
                patch.object(runner, 'ExitOnlyStrategy', wraps=runner.ExitOnlyStrategy) as new_wrapper:
            new = runner.run_cnn_backtest(**kwargs, maintain_main_missing_signals=False, coordinated_terminal=False)
        self.assertEqual((old_wrapper.call_count, new_wrapper.call_count), (1, 1))
        self.assertIs(old_wrapper._mock_wraps, old_audit.ExitOnlyStrategy)
        self.assertIsNot(old_wrapper._mock_wraps, new_wrapper._mock_wraps)
        self.assertTrue(old.result.trades)
        self.assertTrue(any(snapshot.unlisted_entitlements for snapshot in old.result.account_snapshots))
        self.assertTrue(any(trade.side.value == 'sell' and trade.execution_time.date() > DAYS[25]
                            for trade in old.result.trades))
        self.assertEqual(stable_bytes(old), stable_bytes(new))

    def test_strategy_identity_is_detached_canonical_and_optional(self):
        strategy = types.SimpleNamespace(orders_for=lambda **kwargs: ())
        config = {'K': 3, 'nested': {'ratios': [0.05, 0.1]}}
        resolved = runner._resolve_factory_result(runner.StrategyBuildResult(strategy, 10, config))
        assert resolved.strategy_config_identity is not None
        config['nested']['ratios'][0] = 0.9
        self.assertEqual(resolved.strategy_config_identity['nested']['ratios'], [0.05, 0.1])
        self.assertIsNone(runner._resolve_factory_result(strategy).strategy_config_identity)
        for invalid in ({'K': float('nan')}, {1: 'bad'}, {'K': object()}):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                runner._resolve_factory_result(runner.StrategyBuildResult(strategy, 10, invalid))

    def test_real_ca_after_strategy_listing_retains_slot_and_unresolved_terminal_assets(self):
        event = CorporateActionEvent(event_id='bonus', instrument_id=CODE, kind='bonus',
            source_table='fixture', source_row_id='1', source_snapshot_hash='fixture-sha', source_version='v1',
            record_date=DAYS[23], ex_date=DAYS[24], listing_date=DAYS[27], share_ratio=0.1,
            ratio_denominator=10, rounding_rule='exact', reference_price=10.0,
            reference_source='fixture', reference_version='v1', announced_date=DAYS[22],
            known_at=DAYS[22], known_at_quality='date_only')
        market = TinyMarket()
        original_bar = market.get_bar

        def ca_bar(instrument_id, trading_date):
            value = original_bar(instrument_id, trading_date)
            assert value is not None
            return dataclasses.replace(value, corporate_action_reference_required=True) if trading_date == DAYS[24] else value

        market.get_bar = ca_bar
        factory = ObservedFactory(inputs(((CODE, DAYS[24]),)), DAYS[25])
        updates = []
        recorder = types.SimpleNamespace(on_update=updates.append)
        with patch.object(runner, 'CnnRawMarketDataProvider', lambda *args, **kwargs: market):
            result = runner.run_cnn_backtest(pred_cache=cache(), dates=DAYS[21:26], parquet_path='unused',
                mode='target', initial_capital=100_000, execution_calendar=DAYS[20:29], evaluation_end=DAYS[25],
                raw_market_path='unused', corporate_action_provider=CorporateActionProvider((event,)),
                period_id='tiny-ca', execution_config=ExecutionConfig(execution_mode='t1_open', final_liquidation='mark'),
                strategy_factory=factory, extra_observers=(factory, recorder), maintain_main_missing_signals=True,
                coordinated_terminal=True, commission_rate_buy=0, commission_rate_sell=0,
                min_commission=5, stamp_tax_rate=0, transfer_fee_rate=0)
        assert factory.strategy is not None
        cycle = factory.strategy.book.cycles[CODE]
        self.assertTrue(cycle.ca_blocked)
        self.assertEqual((cycle.stage, cycle.target), ('EXIT_LATCHED', 0))
        self.assertIn(CODE, factory.strategy.occupancy.occupied_codes)
        self.assertEqual(result.result.account_snapshots[-1].positions[CODE].shares, 40)
        invalidations = [row for row in factory.strategy.trace if row['kind'] == 'ca_target_invalidated']
        self.assertEqual(len(invalidations), 1)
        self.assertEqual(len([item for item in result.result.order_results if item.order.side.value == 'buy']), 1)
        listing_call = next(row for row in factory.calls if row['day'] == DAYS[27])
        self.assertEqual(listing_call['positions'].get(CODE, 0), 0)
        self.assertEqual(listing_call['orders'], ())
        listed = [row for row in updates if row.trading_date == DAYS[27] and row.phase.value == 'snapshot'
                  and row.post_state.positions.get(CODE, 0) == 40]
        self.assertEqual(len(listed), 1)
        self.assertGreater(listed[0].sequence_no, listing_call['sequence_before'])
        self.assertEqual(sum(item.shares for item in listed[0].pre_state.unlisted_entitlements.values()), 40)
        self.assertFalse(listed[0].post_state.unlisted_entitlements)
        next_call = next(row for row in factory.calls if row['day'] == DAYS[28])
        self.assertEqual(next_call['positions'][CODE], 40)
        self.assertEqual(next_call['orders'], ())  # 最后buffer无下一执行日，不能强造清零。

    def test_real_cash_payment_is_unavailable_until_after_callback_and_used_only_next_callback(self):
        calendar = tuple(date(2020, 1, 1) + timedelta(days=i) for i in range(150)
                         if (date(2020, 1, 1) + timedelta(days=i)).weekday() < 5)[:100]
        second = '000002.SZ'
        prices = {(CODE, day): 1.09 ** max(0, index - 21) for index, day in enumerate(calendar)}
        prices.update({(second, day): 1000.0 for day in calendar})

        class CashMarket(TinyMarket):
            def get_bar(self, instrument_id, trading_date):
                value = super().get_bar(instrument_id, trading_date)
                assert value is not None
                return dataclasses.replace(value, high=value.close * 1.001, low=value.close * 0.999,
                    corporate_action_reference_required=instrument_id == CODE and trading_date == calendar[90])

            def get_history(self, instrument_id, end_date, lookback_days):
                days = tuple(day for day in calendar if day <= end_date)[-lookback_days:]
                return tuple(self.get_bar(instrument_id, day) for day in days)

        context = DynamicInputs(calendar, ca_lookup=lambda day: ((CODE, calendar[90]),) if day >= calendar[90] else (),
            fee_estimator=lambda day, code, shares, price: 5.0,
            fee_identity={'fixture': 'five_per_buy'}, source_identity={'fixture': 'cash_payment_boundary'})
        event = CorporateActionEvent(event_id='cash', instrument_id=CODE, kind='cash_dividend',
            source_table='fixture', source_row_id='cash-1', source_snapshot_hash='fixture-sha', source_version='v1',
            record_date=calendar[89], ex_date=calendar[90], pay_date=calendar[90], gross_cash_per_share=2.0,
            reference_price=prices[(CODE, calendar[89])] - 2, reference_source='fixture', reference_version='v1')
        rows = [(day, CODE, 1.0) for day in calendar[21:93]]
        rows += [(day, second, 2.0) for day in calendar[90:93]]
        scores = {'dates': np.asarray([row[0] for row in rows], dtype='datetime64[D]'),
                  'codes': np.asarray([row[1] for row in rows]), 'exp_ret': np.asarray([row[2] for row in rows]),
                  'true_ret': np.zeros(len(rows))}
        factory = ObservedFactory(context, calendar[92])
        updates = []
        market = CashMarket(prices)
        with patch.object(runner, 'CnnRawMarketDataProvider', lambda *args, **kwargs: market):
            result = runner.run_cnn_backtest(pred_cache=scores, parquet_path='unused', mode='target',
                initial_capital=100_000, execution_calendar=calendar[20:96], evaluation_end=calendar[92],
                raw_market_path='unused', corporate_action_provider=CorporateActionProvider((event,)), period_id='cash',
                execution_config=ExecutionConfig(execution_mode='t1_open', final_liquidation='mark'),
                strategy_factory=factory, extra_observers=(factory, types.SimpleNamespace(on_update=updates.append)),
                maintain_main_missing_signals=True, coordinated_terminal=True, commission_rate_buy=0,
                commission_rate_sell=0, min_commission=5, stamp_tax_rate=0, transfer_fee_rate=0)
        before = next(row for row in factory.calls if row['day'] == calendar[90])
        assert factory.strategy is not None
        decision = next(row for row in factory.strategy.trace if row['kind'] == 'decision'
                        and row['day'] == calendar[90].isoformat())
        self.assertEqual((decision['ranks'][second], decision['cycles'][second]['target']), (1, 100))
        self.assertTrue(decision['source_cutoffs'][second]['trend_valid'])
        self.assertEqual(decision['source_cutoffs'][second]['fresh_raw_close'], 1000.0)
        self.assertGreaterEqual(before['nav'] * 0.05, 100_005)
        self.assertLess(before['available_cash'], 100_005)
        self.assertFalse(any(order.instrument_id == second for order in before['orders']))
        record = next(row for row in result.result.account_snapshots if row.date == calendar[89])
        paid_amount = record.positions[CODE].shares * 2.0
        closing = next(row for row in result.result.account_snapshots if row.date == calendar[90])
        self.assertAlmostEqual(closing.cash, before['available_cash'] + paid_amount, places=7)
        self.assertEqual(closing.available_cash, before['available_cash'])
        self.assertEqual(closing.receivables_value, 0)
        payment = [row for row in updates if row.trading_date == calendar[90] and row.phase.value == 'snapshot'
                   and row.cash_delta > 0]
        self.assertEqual(len(payment), 1)
        self.assertGreater(payment[0].sequence_no, before['sequence_before'])
        self.assertAlmostEqual(payment[0].cash_delta, paid_amount, places=7)
        self.assertEqual(payment[0].post_state.available_cash, before['available_cash'])
        self.assertAlmostEqual(sum(payment[0].post_state.pending_cash.values()), paid_amount, places=7)
        following = next(row for row in factory.calls if row['day'] == calendar[91])
        self.assertAlmostEqual(following['available_cash'], before['available_cash'] + paid_amount, places=7)
        self.assertGreaterEqual(following['available_cash'], 100_005)
        self.assertEqual([(order.instrument_id, order.shares) for order in following['orders']], [(second, 100)])

    def test_feedback_dedup_precedes_occupancy_and_does_not_rewind_old_snapshots(self):
        received = []
        guard = runner._ResearchFeedbackGuard(types.SimpleNamespace(on_update=lambda row: received.append(row.value)))
        first = types.SimpleNamespace(event_id='a', sequence_no=1, value='old')
        second = types.SimpleNamespace(event_id='b', sequence_no=2, value='new')
        for row in (first, second, first):
            guard.on_update(row)
        self.assertEqual(received, ['old', 'new'])
        with self.assertRaises(ValueError):
            guard.on_update(types.SimpleNamespace(event_id='a', sequence_no=1, value='contradictory'))
