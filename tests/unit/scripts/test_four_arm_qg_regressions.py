"""Reproductions for the three independent source-review blockers."""
import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from scripts.research import four_arm_study as study
from scripts.research.four_arm_scenarios import associate
from tests.unit.scripts.test_four_arm_fold_identity import load_functions
from tests.unit.scripts.test_four_arm_study import valid_report


class UnionWriterTest(unittest.TestCase):
    def test_check_then_report_reuses_identical_union_and_rejects_tampering(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for arm in ('A', 'A_deg'):
                (root / arm).mkdir()
            calendar, days = ['2021-03-31', '2021-04-01', '2021-04-02'], ['2021-04-01', '2021-04-02']
            union = valid_report()['union']
            def write(path, value):
                with path.open('x') as handle:
                    json.dump(value, handle)
            def rows(path):
                return {'nav.jsonl': [{'date': d} for d in days],
                    'ledger.jsonl': [{'trading_date': d, 'phase': 'snapshot'} for d in calendar],
                    'all_snapshots.jsonl': [{'date': d, 'gross_cash_dividends_paid': 0,
                        'withheld_cash_dividends_paid': 0} for d in calendar]}.get(path.name, [])
            check = load_functions('halfyear_gate1_run.py', {'check_outputs'}, {
                'ARMS': ('A', 'A_deg'), 'load_jsonl': rows, 'intent_coverage': lambda *a: {'ok': True},
                'summarize_ledger': lambda *a: union, 'write_json': write, 'union_ok': lambda u: True,
                'occupied_codes_at_decision': lambda *a: {d: frozenset() for d in days}})['check_outputs']
            check(root, {'ok': True, 'band_equivalence': {'status': 'pass', 'n_days_checked': 2,
                                                       'n_days_required': 2}}, days, calendar, lambda d: ['AAA'])
            before = (root / 'A_union.json').read_bytes()
            frozen = SimpleNamespace(load_jsonl=rows, summarize_ledger=lambda p: union, write_json=write,
                intent_coverage=lambda *a: {'ok': True}, require=study.require, union_ok=lambda u: True)
            report = load_functions('four_arm_run.py', {'arm_report'}, {'frozen': frozen, 'Counter': Counter,
                'checked_snapshot_number': lambda s, k: s[k], 'trade_costs': lambda *a: {}})['arm_report']
            modules = {'scripts.research.gate1_compare': SimpleNamespace(compare_trade_events=lambda *a:
                    SimpleNamespace(ok=True, raw_count=0, parquet_count=0)),
                'scripts.research.walkforward_eval': SimpleNamespace(annualized_from_total_return=lambda *a: 0),
                'scripts.research.neighborhood_validation': SimpleNamespace(fee_kwargs=lambda *a: {'cost_config_resolver': None})}
            payload = {'account_evaluation': {'total_return': 0, 'max_drawdown': 0, 'turnover': 0},
                       'data_fingerprint': 'mini', 'policy_counters': None}
            with patch.dict('sys.modules', modules):
                self.assertTrue(report('A', root, payload, days, calendar, {'annual': 0})['coverage_complete'])
                self.assertEqual((root / 'A_union.json').read_bytes(), before)
                (root / 'A_union.json').write_text('{}')
                with self.assertRaises(ValueError):
                    report('A', root, payload, days, calendar, {'annual': 0})


class EpisodeAssociationTest(unittest.TestCase):
    def test_same_code_day_other_episode_order_is_unknown(self):
        rows = [{'kind': 'execution', 'update': {'trading_date': '2021-04-01', 'episode_id': 'OTHER',
            'order_id': 'OTHER_ORDER', 'trade': {'instrument_id': 'AAA', 'side': 'sell',
                                               'shares': 100, 'status': 'partial'}}},
            {'kind': 'exit_zero_request', 'trading_date': '2021-04-01',
             'episode': {'code': 'AAA', 'episode_id': 'CURRENT'}, 'exit_leg': 0,
             'exit_order_legs': {'CURRENT_ORDER': 0}, 'decision': {'kind': 'wait'}, 'reason': 'locked',
             'account': {'locked': {'AAA': 100}}}]
        event = associate(rows, 'fixture')['events'][0]
        self.assertIsNone(event['partial'])
        self.assertEqual(event['execution_refs'], [])

    def test_wrong_order_wrong_leg_and_future_update_do_not_cover_scene(self):
        import copy
        rows = [{'kind': 'execution', 'update': {'trading_date': '2021-04-01', 'episode_id': 'CURRENT',
            'order_id': 'ORDER', 'trade': {'instrument_id': 'AAA', 'side': 'sell', 'shares': 100, 'status': 'partial'}}},
            {'kind': 'exit_zero_request', 'trading_date': '2021-04-01',
             'episode': {'code': 'AAA', 'episode_id': 'CURRENT'}, 'exit_leg': 0,
             'exit_order_legs': {'ORDER': 0}, 'decision': {'kind': 'wait'}, 'reason': 'locked',
             'account': {'locked': {'AAA': 100}}}]
        self.assertTrue(associate(rows, 'fixture')['events'][0]['partial'])
        for failure in ('order', 'leg', 'future'):
            changed = copy.deepcopy(rows)
            if failure == 'order':
                changed[0]['update']['order_id'] = 'UNLINKED'
            elif failure == 'leg':
                changed[1]['exit_leg'] = 1
            else:
                changed.reverse()
            with self.subTest(failure=failure):
                event = associate(changed, 'fixture')['events'][0]
                self.assertIsNone(event['partial'])
                self.assertEqual(event['execution_refs'], [])


if __name__ == '__main__':
    unittest.main()
