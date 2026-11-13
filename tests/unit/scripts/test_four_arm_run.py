"""Fixed four-arm contracts: tiny objects/mocks, no real account or market reads."""
from __future__ import annotations

import dataclasses
import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr
from datetime import UTC, date, datetime
from pathlib import Path
from types import MappingProxyType, SimpleNamespace
from typing import cast
from unittest.mock import MagicMock, Mock, patch

from scripts.research import four_arm_evidence as evidence
from scripts.research import four_arm_run as driver


class FourArmContractTest(unittest.TestCase):
    def test_fixed_policy_axis(self):
        policies = {a: driver.policy_for(a).as_dict() for a in 'BCD'}
        self.assertEqual([(policies[a]['tranches'], policies[a]['exit_tranches']) for a in 'BCD'],
                         [(3, 1), (1, 2), (3, 2)])
        for p in policies.values():
            self.assertEqual((p['entry_band'], p['exit_rank'], p['cash_reserve']), (10, 600, 0))
            self.assertEqual((p['interval'], p['exit_interval'], p['max_holdings']), (3, 3, 10))

    def test_cli_is_dry_and_fixed(self):
        argv = ['--preds', 'p', '--source-repo', 's', '--generation', 'g']
        self.assertFalse(driver.frozen.parse_args(argv).execute)
        self.assertEqual(driver.frozen.parse_args(argv + ['--fold', 'F2']).fold, 'F2')
        for extra in (['--fold', 'F11'], ['--all'], ['--entry-band', '100'], ['--out-root', 'logs']):
            with self.subTest(extra=extra), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                driver.frozen.parse_args(argv + extra)

    def test_exclusive_scoped_output(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(driver, 'ROOT', Path(tmp)):
            folder = driver.claim_generation('one')
            self.assertEqual(folder, Path(tmp).resolve() / 'tmp/four_arm/one')
            with self.assertRaises(FileExistsError):
                driver.claim_generation('one')
            for name in ('../x', '..', 'a/b', 'a\\b', ''):
                with self.subTest(name=name), self.assertRaises(ValueError):
                    driver.claim_generation(name)

    def test_default_dry_never_runs_account(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(driver, 'ROOT', Path(tmp)), \
                patch.object(driver.frozen, 'validate_inputs', return_value={}), \
                patch.object(driver, 'code_identity', return_value={}), \
                patch.object(driver, 'gate_reference', return_value={}), \
                patch.object(driver, 'assert_unchanged'), patch.object(driver, 'execute') as execute:
            self.assertEqual(driver.main(['--preds', 'p', '--source-repo', 's', '--generation', 'dry']), 0)
            execute.assert_not_called()
            verdict = json.loads((Path(tmp) / 'tmp/four_arm/dry/verdict.json').read_text())
            self.assertEqual(verdict['verdict'], 'DRY_RUN_VALIDATED')

    def test_failure_is_retained_not_overwritten(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(driver, 'ROOT', Path(tmp)), \
                patch.object(driver.frozen, 'validate_inputs', side_effect=ValueError('drift')):
            argv = ['--preds', 'p', '--source-repo', 's', '--generation', 'bad', '--execute']
            self.assertEqual(driver.main(argv), 1)
            verdict = json.loads((Path(tmp) / 'tmp/four_arm/bad/verdict.json').read_text())
            self.assertEqual(verdict['verdict'], 'ERROR')
            with self.assertRaises(FileExistsError):
                driver.main(argv)

    def test_serializer_preserves_frozen_mapping_without_deepcopy(self):
        @dataclasses.dataclass(frozen=True)
        class Tiny:
            positions: object
            day: date
        value = Tiny(MappingProxyType({'a': 100}), date(2020, 1, 2))
        self.assertEqual(evidence.json_value(value), {'positions': {'a': 100}, 'day': '2020-01-02'})


def trade(**changes):
    row = {'status': 'filled', 'reason': None, 'side': 'buy', 'instrument_id': '600000.SH', 'shares': 100,
           'execution_time': '2020-10-09T09:30:00+08:00', 'amount': 1000.0, 'commission': 5.0,
           'stamp_tax': 0.0, 'transfer_fee': 0.02, 'slippage_cost': 0.5}
    return {**row, **changes}


class CostEvidenceTest(unittest.TestCase):
    def setUp(self):
        self.resolver = Mock(return_value=SimpleNamespace(
            commission_rate_buy=0.0002, commission_rate_sell=0.0002, min_commission=5.0))

    def test_costs_once_and_slippage_separate(self):
        result = evidence.trade_costs([trade(), trade(side='sell', stamp_tax=1.0)], self.resolver)
        self.assertEqual((result['buy_fills'], result['sell_fills']), (1, 1))
        self.assertEqual(result['minimum_commission_binding_count'], 2)
        self.assertAlmostEqual(result['cash_fees'], 11.04)
        self.assertEqual(result['totals']['slippage_cost'], 1.0)
        self.assertFalse(result['formal_actual'])

    def test_missing_fee_not_filled_as_zero(self):
        row = trade()
        del row['transfer_fee']
        with self.assertRaises(KeyError):
            evidence.trade_costs([row], self.resolver)

    def test_nonfinite_fee_rejected(self):
        with self.assertRaises(ValueError):
            evidence.trade_costs([trade(commission=float('nan'))], self.resolver)

    def test_locked_zero_share_not_counted_as_fill(self):
        result = evidence.trade_costs([trade(status='locked', reason='limit_down', shares=0)], self.resolver)
        self.assertEqual(result['filled_event_count'], 0)
        self.assertEqual(result['statuses'], {'locked': 1})
        self.resolver.assert_not_called()

    def test_strict_minimum_binding_not_equality(self):
        result = evidence.trade_costs([trade(amount=25_000.0)], self.resolver)
        self.assertEqual(result['minimum_commission_binding_count'], 0)


class TraceContractTest(unittest.TestCase):
    def test_exit_leg_capture_preserves_episode_and_returns(self):
        from backtest.cnn_adapter.batched_v2 import EpisodeState, HoldState
        day = date(2021, 4, 1)
        account = SimpleNamespace(cash=100., available_cash=100., positions={'AAA': 100},
                                  locked={'AAA': 100}, nav=200.)
        for leg in (0, 1):
            episode = EpisodeState('AAA', 'ACTUAL_EPISODE')
            episode._exit_tranche_of_order['ACTUAL_ORDER'] = leg
            class Tiny:
                def __init__(self, episode=episode):
                    self.book = SimpleNamespace(episodes=[episode], hold_state=lambda code:
                        HoldState('AAA', True, True, 100, 100, 0))
                    self.policy = SimpleNamespace(as_dict=lambda: {})
                    self.counters = {}
                    self._rank_cache = {}
                def _held(self, account, code):
                    return 100
                def _classify_exit_zero(self, episode, account):
                    return 'locked'
                def _exit_b_leg_order(self, episode, account):
                    self._classify_exit_zero(episode, account)
                    return ()
                def _exit_tranche_order(self, episode, account):
                    self._classify_exit_zero(episode, account)
                    return ()
                def orders_for(self, leg=leg, episode=episode, **kwargs):
                    return (self._exit_tranche_order if leg == 0 else self._exit_b_leg_order)(episode, account)
            strategy = Tiny()
            before = evidence.json_value(episode)
            plain = strategy.orders_for(trading_date=day, signal_time=datetime(2021, 4, 1, tzinfo=UTC), account=account)
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / 'trace.jsonl'
                trace = evidence.Trace(path)
                evidence.attach_policy_trace(strategy, trace)
                observed = strategy.orders_for(trading_date=day, signal_time=datetime(2021, 4, 1, tzinfo=UTC), account=account)
                trace.close()
                zero = driver.frozen.load_jsonl(path)[0]
            self.assertEqual(observed, plain)
            self.assertEqual(evidence.json_value(episode), before)
            self.assertEqual(zero['exit_leg'], leg)
            self.assertEqual(zero['exit_order_legs'], {'ACTUAL_ORDER': leg})

    def test_factory_keeps_type_occupancy_and_observes_without_changing_orders(self):
        from backtest_core.engine.account_runner import _AccountStateView
        day = date(2020, 10, 9)
        adapter = SimpleNamespace(available_dates=(day,), predictions_for_date=lambda day: ())
        occupancy = SimpleNamespace(occupied_codes=frozenset())
        request = SimpleNamespace(adapter=adapter, occupancy=occupancy)
        with tempfile.TemporaryDirectory() as tmp:
            trace = evidence.Trace(Path(tmp) / 'trace.jsonl')
            try:
                identity = {}
                delegate = driver.gate._DelegateObserver()
                built = driver.make_factory('B', identity, trace)(delegate)(request)
                self.assertIs(type(built.strategy), driver.gate.BatchedOrdersStrategy)
                strategy = cast(driver.gate.BatchedOrdersStrategy, built.strategy)
                self.assertIs(strategy._occupancy, occupancy)
                self.assertIs(delegate.strategy, built.strategy)
                result = strategy.orders_for(trading_date=day,
                    signal_time=datetime(2020, 10, 9, 15, tzinfo=UTC),
                    account=_AccountStateView(cash=1_000_000.0, available_cash=1_000_000.0,
                                              positions={}, locked={}, nav=1_000_000.0), market=None)
                self.assertEqual(result, ())
            finally:
                trace.close()
            rows = driver.frozen.load_jsonl(Path(tmp) / 'trace.jsonl')
            self.assertEqual([r['kind'] for r in rows], ['decision'])
            self.assertEqual(rows[0]['episodes_before'], rows[0]['episodes_after'])
            report = evidence.policy_triggers(Path(tmp) / 'trace.jsonl')
            self.assertEqual(report['decision_days'], 1)
            self.assertEqual(report['zero_request_observed'], {})
            self.assertIn('NOT_VERIFIED', report['scenario_gate'])

    def test_no_missing_observation_promoted_to_scenario_pass(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'empty.jsonl'
            path.write_text('')
            report = evidence.policy_triggers(path)
            self.assertIsNone(report['scaled_budget_ratio'])
            self.assertEqual(report['zero_request_observed'], {})
            self.assertIn('NOT_VERIFIED', report['scenario_gate'])


class SerialExecutionTest(unittest.TestCase):
    def test_rebuilds_four_contexts_and_runs_all_arms_in_order(self):
        day = date(2020, 10, 9)
        calendar = (date(2020, 10, 8), day, date(2020, 10, 12), date(2020, 10, 13), date(2020, 10, 14))
        context = SimpleNamespace(calendar=calendar, evaluation_end=day, diagnostics={}, period_id='F1',
                                  execution_config=SimpleNamespace(model_dump=lambda **kwargs: {}),
                                  actions=SimpleNamespace(fingerprint='CA'))
        prior = {'calendar': [d.isoformat() for d in calendar], 'evaluation_end': str(day),
                 'diagnostics': {}, 'period_id': 'F1', 'execution_config': {}, 'actions_fingerprint': 'CA'}
        inputs = {'metadata': {'declared_window': {'start': str(day), 'end': str(day)}}}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            reference = root / 'source/tmp/halfyear_gate1' / driver.REFERENCE_GENERATION
            reference.mkdir(parents=True)
            prior_path = reference / 'execution_context.json'
            prior_path.write_text(json.dumps({'A': prior}))
            calls = []
            def run(arm, *args):
                calls.append(arm)
                return {}
            with patch.object(driver, 'REFERENCE', root), \
                    patch('scripts.research.neighborhood_validation.load_index', return_value=([], [])), \
                    patch('scripts.research.walkforward_eval.benchmark_window', return_value={}), \
                    patch.object(driver.frozen, 'validate_arrays', return_value=((str(day),), {})), \
                    patch.object(driver, 'active_guard', return_value=SimpleNamespace(assert_clean=Mock())), \
                    patch.object(driver, 'assert_unchanged'), \
                    patch.object(driver.frozen, 'assert_execution_inputs'), \
                    patch.object(driver.frozen, 'build_context', return_value=context) as build, \
                    patch.object(driver, 'common_kwargs', return_value={}), \
                    patch.object(driver, 'run_arm', side_effect=run), \
                    patch.object(driver, 'arm_report', return_value={}), \
                    patch.object(driver, 'finish_reports', return_value={'verdict': 'PASS'}):
                result = driver.execute_locked(None, root, inputs, {}, {},
                    SimpleNamespace(index_dir='unused'), {},
                    {'execution_context_sha256': driver.frozen.sha(prior_path)})
            self.assertEqual(calls, ['A', 'B', 'C', 'D'])
            self.assertEqual(build.call_count, 4)
            self.assertEqual(result['verdict'], 'PASS')


class SourceAndResourceBindingTest(unittest.TestCase):
    def test_real_core_snapshot_contract_retains_dividend_fields_in_trace(self):
        from backtest_core.contracts.account import AccountState
        from backtest_core.contracts.execution_feedback import ExecutionPhase, ExecutionUpdate
        state = AccountState(cash=1000.0, available_cash=1000.0, positions={}, locked={}, cost={}, last_marks={},
                             gross_cash_dividends_paid=12.0, withheld_cash_dividends_paid=0.0)
        update = ExecutionUpdate(event_id='s1', sequence_no=1, phase=ExecutionPhase.SNAPSHOT,
            trading_date=date(2020, 10, 9), episode_id=None, order_id=None, attempt_id=None,
            fill_id=None, trade=None, pre_state=state, post_state=state, cash_delta=0.0)
        with tempfile.TemporaryDirectory() as tmp:
            trace = evidence.Trace(Path(tmp) / 'core.jsonl')
            trace.on_update(update)
            trace.close()
            row = driver.frozen.load_jsonl(Path(tmp) / 'core.jsonl')[0]
        self.assertEqual(row['update']['post_state']['gross_cash_dividends_paid'], 12.0)
        self.assertEqual(row['update']['post_state']['withheld_cash_dividends_paid'], 0.0)
        self.assertEqual(state.gross_cash_dividends_paid, 12.0)

    def test_eval_known_nonconsumed_drift_is_explicit_and_requires_review(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = [Path(tmp) / name for name in ('old.py', 'new.py')]
            paths[0].write_text('def build_fold_execution_context(): return 1\ndef main(): return 1\n')
            paths[1].write_text('def build_fold_execution_context(): return 1\ndef main(): return 2\n')
            with patch.object(evidence.frozen, 'sha', side_effect=[
                    '46829204564aabc01db6e62fd194ac9983c8d56b84d714f830f91d5c0a9a5d6f',
                    '427aefbad23271b9ca44ba97d8ff720318345f44c23bf33c25927bb048a101c0']):
                result = evidence.bind_eval_helper_source(*paths)
            self.assertFalse(result['whole_file_identical'])
            self.assertTrue(result['requires_frozen_QG_coverage_review'])

    def test_eval_consumed_helper_change_is_not_accepted(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = [Path(tmp) / name for name in ('old.py', 'new.py')]
            for path, value in zip(paths, (1, 2), strict=True):
                path.write_text(f'def build_fold_execution_context(): return {value}\n')
            with patch.object(evidence.frozen, 'sha', side_effect=[
                    '46829204564aabc01db6e62fd194ac9983c8d56b84d714f830f91d5c0a9a5d6f',
                    '427aefbad23271b9ca44ba97d8ff720318345f44c23bf33c25927bb048a101c0']), self.assertRaises(ValueError):
                evidence.bind_eval_helper_source(*paths)

    def test_unrecognized_whole_file_hash_rejected(self):
        with patch.object(evidence.frozen, 'sha', return_value='unknown'), self.assertRaises(ValueError):
            evidence.bind_eval_helper_source('old', 'new')

    def test_resource_rejection_prevents_cache_or_accounts(self):
        guard = MagicMock()
        guard.report.return_value = {'state': 'mock restored'}
        with tempfile.TemporaryDirectory() as tmp, patch.object(driver, 'CpuReplayGuard', return_value=guard), \
                patch.object(driver.frozen, 'resource_snapshot', return_value={'satisfied': False}), \
                patch.object(driver, 'extra_competitors', return_value=[]), \
                patch.object(driver.frozen, 'load_preds') as load, \
                patch.object(driver, 'execute_locked') as execute:
            with self.assertRaises(ValueError):
                driver.execute(None, Path(tmp), {}, {'reused_gate': {'execution_git_dirty': False}}, {})
            load.assert_not_called()
            execute.assert_not_called()
            self.assertTrue((Path(tmp) / 'resource.json').is_file())
            self.assertTrue((Path(tmp) / 'cpu_contract.json').is_file())


if __name__ == '__main__':
    unittest.main()
