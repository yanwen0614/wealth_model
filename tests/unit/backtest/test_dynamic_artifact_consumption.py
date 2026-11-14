import copy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.research import dynamic_position_consume as consumer
from scripts.research import dynamic_position_study as study
from scripts.research.dynamic_account_checks import check_raw_fill_identity
from scripts.research.dynamic_position_artifacts import seal_manifest, write_rows
from tests.unit.backtest.dynamic_artifact_fixtures import fixture


class TestFiniteArtifactConsumption(unittest.TestCase):
    """真实序列化形状和ResultStore；身份/源准备门由其他fixtures独立覆盖。"""

    def setUp(self):
        parent = Path(__file__).resolve().parents[3] / 'tmp'
        parent.mkdir(exist_ok=True)
        self.temporary = tempfile.TemporaryDirectory(dir=parent)
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name) / 'account'
        self.spec, benchmark_sha = fixture(self.root)
        self.patch = patch.object(study, 'HS300_SHA', benchmark_sha)
        self.patch.start()
        self.addCleanup(self.patch.stop)

    def reseal(self):
        (self.root / 'manifest.json').unlink()
        seal_manifest(self.root, 'e' * 40, 'K3:F1')

    def consume(self):
        consumer.check_manifest(self.root, study.sha(self.root / 'manifest.json'))
        return consumer.consume_account_artifacts(self.root, self.spec)

    def test_real_core_shape_submitted_partial_order_raw_filled_consumes(self):
        result = self.consume()
        self.assertEqual(result['economic_status'], 'PASS')
        self.assertEqual(result['raw_fill_identity_join']['fills_joined'], 1)
        self.assertFalse(result['raw_fill_identity_join']['nonfill_IDs_required'])
        self.assertEqual(result['snapshot_ledger_bridge']['days_bridged'], 7)
        self.assertEqual(consumer.rows(self.root / 'order_results.jsonl')[0]['status'], 'partial')
        self.assertEqual(consumer.rows(self.root / 'trades_raw.jsonl')[0]['status'], 'filled')

    def test_research_Nminus1_and_core_N_are_distinct(self):
        self.consume()
        run = study.read(self.root / 'run.json')
        growth = 1 + run['main_metrics']['total_return']
        self.assertAlmostEqual(run['main_metrics']['annual'], growth ** (242 / 2) - 1)
        self.assertAlmostEqual(run['core_main_metrics']['annualized_return'], growth ** (242 / 3) - 1)
        self.assertNotEqual(run['main_metrics']['annual'], run['core_main_metrics']['annualized_return'])

    def test_invented_queued_phase_rejected_even_with_matching_feedback(self):
        ledger = consumer.rows(self.root / 'ledger.jsonl')
        trace = consumer.rows(self.root / 'decisions.jsonl')
        ledger[2]['phase'] = 'queued'
        for row in trace:
            if row['kind'] == 'feedback' and row['sequence_no'] == 3:
                row['phase'] = 'queued'
        (self.root / 'ledger.jsonl').unlink()
        (self.root / 'decisions.jsonl').unlink()
        write_rows(self.root / 'ledger.jsonl', ledger)
        write_rows(self.root / 'decisions.jsonl', trace)
        self.reseal()
        with self.assertRaises(study.InputBlocked):
            self.consume()

    def test_each_raw_identity_field_is_joined_beyond_ResultStore_multiset(self):
        original = consumer.rows(self.root / 'trades_raw.jsonl')
        for key in ('episode_id', 'order_id', 'fill_id', 'sequence_no'):
            with self.subTest(key=key):
                changed = copy.deepcopy(original)
                changed[0][key] = 999 if key == 'sequence_no' else 'foreign'
                (self.root / 'trades_raw.jsonl').unlink()
                write_rows(self.root / 'trades_raw.jsonl', changed)
                self.reseal()
                evidence = consumer.generic_module('_tiny_id_projection', 'backtest/cnn_adapter/execution_ledger.py')
                self.assertTrue(evidence.compare_trade_events(self.root / 'trades_raw.jsonl', self.root / 'result').ok)
                with self.assertRaises(study.InputBlocked):
                    self.consume()

    def test_raw_ledger_economic_payload_must_also_match(self):
        raw = consumer.rows(self.root / 'trades_raw.jsonl')
        raw[0]['commission'] += 1
        with self.assertRaisesRegex(study.InputBlocked, 'economic payload'):
            check_raw_fill_identity(raw, consumer.rows(self.root / 'ledger.jsonl'))

    def test_intent_quantity_code_and_side_are_real_order_sources(self):
        original = consumer.rows(self.root / 'decisions.jsonl')
        for key, value in (('shares', 100), ('code', '000002.SZ'), ('side', 'sell')):
            with self.subTest(key=key):
                changed = copy.deepcopy(original)
                next(row for row in changed if row['kind'] == 'intent')[key] = value
                (self.root / 'decisions.jsonl').unlink()
                write_rows(self.root / 'decisions.jsonl', changed)
                self.reseal()
                with self.assertRaisesRegex(study.InputBlocked, 'intent code/side/shares'):
                    self.consume()

    def test_cash_and_NAV_together_cannot_evade_ledger_bridge(self):
        snapshots = consumer.rows(self.root / 'all_snapshots.jsonl')
        snapshots[3]['cash'] += 10
        snapshots[3]['nav'] += 10
        consumer.check_snapshots(snapshots, self.spec['execution_calendar'])
        (self.root / 'all_snapshots.jsonl').unlink()
        write_rows(self.root / 'all_snapshots.jsonl', snapshots)
        self.reseal()
        with self.assertRaisesRegex(study.InputBlocked, 'close cash'):
            self.consume()

    def test_shares_value_and_NAV_together_still_fail_ledger_bridge(self):
        snapshots = consumer.rows(self.root / 'all_snapshots.jsonl')
        row = snapshots[3]
        position = row['positions']['000001.SZ']
        position['shares'] += 100
        position['market_value'] += 100 * position['price']
        row['nav'] += 100 * position['price']
        consumer.check_snapshots(snapshots, self.spec['execution_calendar'])
        (self.root / 'all_snapshots.jsonl').unlink()
        write_rows(self.root / 'all_snapshots.jsonl', snapshots)
        self.reseal()
        with self.assertRaisesRegex(study.InputBlocked, 'close positions'):
            self.consume()

    def test_anchor_nonempty_assets_rejected(self):
        snapshots = consumer.rows(self.root / 'all_snapshots.jsonl')
        snapshots[0]['cash'] -= 1
        snapshots[0]['available_cash'] -= 1
        snapshots[0]['nav'] -= 1
        (self.root / 'all_snapshots.jsonl').unlink()
        write_rows(self.root / 'all_snapshots.jsonl', snapshots)
        self.reseal()
        with self.assertRaisesRegex(study.InputBlocked, 'anchor'):
            self.consume()
