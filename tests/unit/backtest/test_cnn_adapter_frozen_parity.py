"""Byte parity for the default account runner against the frozen baseline."""

import dataclasses
import importlib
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
from backtest_core.contracts.enums import ExecutionMode
from backtest_core.contracts.market import MarketBar
from backtest_core.ext.ashare_ca.ca_core.corporate_actions import CorporateActionEvent, CorporateActionProvider

from backtest.cnn_adapter import runner

ROOT = Path(__file__).resolve().parents[3]
FROZEN = '8e7f92a9edc620b226be2a578f14e5fcc2f45d30'
FROZEN_BLOBS = {'runner': 'e7bc776379e7aeea55a41b127b7afb3e3d74ce71',
                'execution_audit': '02ad0ebf57b182a0965284cc40b0f6b5f3efe884'}
CODE = '000001.SZ'
DAYS = tuple(date(2020, 1, 1) + timedelta(days=i) for i in range(100)
             if (date(2020, 1, 1) + timedelta(days=i)).weekday() < 5)[:60]


class TinyMarket:
    def get_bar(self, instrument_id, trading_date):
        return MarketBar(instrument_id, trading_date, 10.0, 11.0, 9.0, 10.0,
                         100_000_000, 1_000_000_000.0, True, False, False)

    def get_history(self, instrument_id, end_date, lookback_days):
        days = tuple(day for day in DAYS if day <= end_date)[-lookback_days:]
        return tuple(self.get_bar(instrument_id, day) for day in days)

    def get_bars(self, instrument_ids, start, end, interval='1d'):
        return {code: tuple(self.get_bar(code, day) for day in DAYS if start <= day <= end)
                for code in instrument_ids}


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


def cache():
    days = DAYS[21:27]
    return {'dates': np.asarray(days, dtype='datetime64[D]'), 'codes': np.asarray([CODE] * len(days)),
            'exp_ret': np.ones(len(days)), 'true_ret': np.zeros(len(days))}


def stable_bytes(outcome):
    return json.dumps(plain({'trades': outcome.result.trades, 'snapshots': outcome.result.account_snapshots,
        'orders': outcome.result.order_results, 'metrics': outcome.account_evaluation,
        'buffer_metrics': outcome.buffer_evaluation, 'config_hash': outcome.config_hash}),
        sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


class TestFrozenRunnerParity(unittest.TestCase):
    def frozen_modules(self):
        modules = {}
        for name in ('execution_audit', 'runner'):
            path = f'backtest/cnn_adapter/{name}.py'
            blob = subprocess.check_output(['git', 'rev-parse', f'{FROZEN}:{path}'], cwd=ROOT, text=True).strip()
            self.assertEqual(blob, FROZEN_BLOBS[name])
            source = subprocess.check_output(['git', 'cat-file', 'blob', blob], cwd=ROOT, encoding='utf-8')
            module = types.ModuleType('tests_frozen_8e_' + name)
            sys.modules[module.__name__] = module
            self.addCleanup(sys.modules.pop, module.__name__)
            aliases = ({'backtest.cnn_adapter.execution_audit': modules['execution_audit']} if name == 'runner' else {})
            if name == 'runner':
                legacy_ca = '.'.join(('backtest', 'cnn_adapter', 'ca'))
                aliases.update({
                    f'{legacy_ca}.corporate_actions': importlib.import_module(
                        'backtest_core.ext.ashare_ca.ca_core.corporate_actions'),
                    f'{legacy_ca}.raw_market_provider': importlib.import_module(
                        'backtest_core.ext.ashare_ca.ashare_io.raw_market_provider'),
                })
            with patch.dict(sys.modules, aliases):
                exec(compile(source, f'<frozen_8e_{name}>', 'exec'), module.__dict__)
            modules[name] = module
        self.assertIs(modules['runner'].ExitOnlyStrategy, modules['execution_audit'].ExitOnlyStrategy)
        self.assertIsNot(modules['runner'].ExitOnlyStrategy, runner.ExitOnlyStrategy)
        return modules['runner'], modules['execution_audit']

    def test_default_runner_has_byte_parity_with_frozen_runner(self):
        baseline, _ = self.frozen_modules()
        market = TinyMarket()
        kwargs = {'pred_cache': cache(), 'parquet_path': 'unused', 'mode': 'target',
                  'initial_capital': 100_000, 'target_size': 10}
        with patch.object(baseline, 'CnnMarketDataProvider', return_value=market):
            old = baseline.run_cnn_backtest(**kwargs)
        with patch.object(runner, 'CnnMarketDataProvider', return_value=market):
            new = runner.run_cnn_backtest(**kwargs)
        self.assertTrue(old.result.trades)
        self.assertEqual(stable_bytes(old), stable_bytes(new))

    def test_raw_ca_terminal_path_parity_uses_both_frozen_blobs(self):
        baseline, old_audit = self.frozen_modules()
        event = CorporateActionEvent(event_id='parity-bonus', instrument_id=CODE, kind='bonus',
            source_table='fixture', source_row_id='1', source_snapshot_hash='fixture-sha', source_version='v1',
            record_date=DAYS[23], ex_date=DAYS[24], listing_date=DAYS[27], share_ratio=0.1,
            ratio_denominator=10, rounding_rule='exact', reference_price=10.0,
            reference_source='fixture', reference_version='v1')

        class RawMarket(TinyMarket):
            def get_bar(self, instrument_id, trading_date):
                bar = super().get_bar(instrument_id, trading_date)
                return dataclasses.replace(bar, corporate_action_reference_required=trading_date == DAYS[24])

        market = RawMarket()
        kwargs = {'pred_cache': cache(), 'dates': DAYS[21:26], 'parquet_path': 'unused', 'mode': 'target',
                  'initial_capital': 100_000, 'target_size': 10, 'execution_calendar': DAYS[20:29],
                  'evaluation_end': DAYS[25], 'raw_market_path': 'unused',
                  'corporate_action_provider': CorporateActionProvider((event,)), 'period_id': 'raw-ca-parity',
                  'execution_config': ExecutionConfig(execution_mode=ExecutionMode.T1_OPEN, final_liquidation='mark')}
        with patch.object(baseline, 'CnnRawMarketDataProvider', return_value=market), \
                patch.object(baseline, 'ExitOnlyStrategy', wraps=old_audit.ExitOnlyStrategy) as old_wrapper:
            old = baseline.run_cnn_backtest(**kwargs)
        with patch.object(runner, 'CnnRawMarketDataProvider', return_value=market), \
                patch.object(runner, 'ExitOnlyStrategy', wraps=runner.ExitOnlyStrategy) as new_wrapper:
            new = runner.run_cnn_backtest(**kwargs)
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
        config = {'nested': {'ratios': [0.05, 0.1]}}
        resolved = runner._resolve_factory_result(runner.StrategyBuildResult(strategy, 10, config))
        assert resolved.strategy_config_identity is not None
        config['nested']['ratios'][0] = 0.9
        self.assertEqual(resolved.strategy_config_identity['nested']['ratios'], [0.05, 0.1])
        self.assertIsNone(runner._resolve_factory_result(strategy).strategy_config_identity)
        for invalid in ({'nonfinite': float('nan')}, {1: 'bad'}, {'unknown': object()}):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                runner._resolve_factory_result(runner.StrategyBuildResult(strategy, 10, invalid))
