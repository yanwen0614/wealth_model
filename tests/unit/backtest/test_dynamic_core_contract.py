"""真实core小接口与冻结旧runner输出parity；无文件行情或远端。"""
import dataclasses
import json
import subprocess
import sys
import types
import unittest
from collections.abc import Mapping
from datetime import date, datetime
from pathlib import Path
from unittest.mock import patch

import numpy as np
from backtest_core.contracts.config import ExecutionConfig

from backtest.cnn_adapter import runner
from backtest.cnn_adapter.ca.corporate_actions import CorporateActionEvent, CorporateActionProvider
from backtest.cnn_adapter.dynamic_position import DynamicStrategyFactory
from tests.unit.backtest.dynamic_fixtures import CODE, DAYS, TinyMarket, inputs

ROOT = Path(__file__).resolve().parents[3]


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


class TestDynamicCoreContract(unittest.TestCase):
    def run_dynamic(self, labels=0.0, *, missing=None, volume=None, reject_day=None):
        market = TinyMarket({(CODE, DAYS[index]): 10 + 0.2 * (index - 21) for index in range(22, 30)})
        original_bar = market.get_bar

        def modified_bar(code, day):
            value = original_bar(code, day)
            if volume is not None:
                value = dataclasses.replace(value, volume=volume, amount=volume * value.close)
            if day == reject_day:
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
        return result, factory.strategy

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
        outcome, strategy = self.run_dynamic(volume=1000)
        buys = [item for item in outcome.result.order_results if item.order.side.value == 'buy']
        self.assertEqual((buys[0].order.shares, buys[0].filled_shares, buys[0].status.value), (400, 100, 'partial'))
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
        source = subprocess.check_output(['git', 'show',
            '8e7f92a9edc620b226be2a578f14e5fcc2f45d30:backtest/cnn_adapter/runner.py'], cwd=ROOT, text=True)
        baseline = types.ModuleType('tests_dynamic_frozen_8e_runner')
        sys.modules[baseline.__name__] = baseline
        self.addCleanup(sys.modules.pop, baseline.__name__)
        exec(compile(source, '<frozen_8e_runner>', 'exec'), baseline.__dict__)
        market = TinyMarket()
        kwargs = {'pred_cache': cache(), 'parquet_path': 'unused', 'mode': 'target',
                  'initial_capital': 100_000, 'target_size': 10}
        with patch.object(baseline, 'CnnMarketDataProvider', lambda *args, **kw: market):
            old = baseline.run_cnn_backtest(**kwargs)
        with patch.object(runner, 'CnnMarketDataProvider', lambda *args, **kw: market):
            new = runner.run_cnn_backtest(**kwargs, maintain_main_missing_signals=False,
                                         coordinated_terminal=False)

        def stable(outcome):
            return json.dumps(plain({'trades': outcome.result.trades,
                'snapshots': outcome.result.account_snapshots, 'orders': outcome.result.order_results,
                'metrics': outcome.account_evaluation, 'config_hash': outcome.config_hash}),
                sort_keys=True, separators=(',', ':'), allow_nan=False).encode()

        self.assertTrue(old.result.trades)
        self.assertEqual(stable(old), stable(new))

    def test_strategy_identity_is_detached_canonical_and_optional(self):
        strategy = types.SimpleNamespace(orders_for=lambda **kwargs: ())
        config = {'K': 3, 'nested': {'ratios': [0.05, 0.1]}}
        resolved = runner._resolve_factory_result(runner.StrategyBuildResult(strategy, 10, config))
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

        def ca_bar(code, day):
            value = original_bar(code, day)
            return dataclasses.replace(value, corporate_action_reference_required=True) if day == DAYS[24] else value

        market.get_bar = ca_bar
        factory = DynamicStrategyFactory(inputs(((CODE, DAYS[24]),)), DAYS[25])
        with patch.object(runner, 'CnnRawMarketDataProvider', lambda *args, **kwargs: market):
            result = runner.run_cnn_backtest(pred_cache=cache(), dates=DAYS[21:26], parquet_path='unused',
                mode='target', initial_capital=100_000, execution_calendar=DAYS[20:29], evaluation_end=DAYS[25],
                raw_market_path='unused', corporate_action_provider=CorporateActionProvider((event,)),
                period_id='tiny-ca', execution_config=ExecutionConfig(execution_mode='t1_open', final_liquidation='mark'),
                strategy_factory=factory, extra_observers=(factory,), maintain_main_missing_signals=True,
                coordinated_terminal=True, commission_rate_buy=0, commission_rate_sell=0,
                min_commission=5, stamp_tax_rate=0, transfer_fee_rate=0)
        cycle = factory.strategy.book.cycles[CODE]
        self.assertTrue(cycle.ca_blocked)
        self.assertEqual((cycle.stage, cycle.target), ('EXIT_LATCHED', 0))
        self.assertIn(CODE, factory.strategy.occupancy.occupied_codes)
        self.assertEqual(result.result.account_snapshots[-1].positions[CODE].shares, 40)
        invalidations = [row for row in factory.strategy.trace if row['kind'] == 'ca_target_invalidated']
        self.assertEqual(len(invalidations), 1)
        self.assertEqual(len([item for item in result.result.order_results if item.order.side.value == 'buy']), 1)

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
