import copy
import tempfile
import unittest
from pathlib import Path

from scripts.research import dynamic_position_study as study
from scripts.research.dynamic_position_consume import check_snapshots
from tests.unit.backtest.dynamic_study_fixtures import fixture


class TestDynamicStudyContract(unittest.TestCase):
    def setUp(self):
        parent = Path(__file__).resolve().parents[3] / 'tmp'
        parent.mkdir(exist_ok=True)
        self.temporary = tempfile.TemporaryDirectory(dir=parent)
        self.addCleanup(self.temporary.cleanup)
        self.plan, self.specs = fixture(self.temporary.name)

    def test_fixed_thirty_order_and_neighbours(self):
        self.assertEqual(len(self.plan['nodes']), 30)
        self.assertEqual(self.plan['order'][:10], ['K3:F' + str(n) for n in range(1, 11)])
        self.assertEqual(self.plan['nodes']['K2:F1']['requires'], ['K3:F10'])
        self.assertEqual(self.plan['nodes']['K4:F1']['requires'], ['K2:F10'])
        self.assertEqual(study.validate_plan(self.plan), self.plan)

    def test_resealed_missing_node_still_rejected(self):
        damaged = copy.deepcopy(self.plan)
        del damaged['nodes']['K3:F3']
        damaged['plan_sha256'] = study.digest({key: value for key, value in damaged.items() if key != 'plan_sha256'})
        with self.assertRaises(study.InputBlocked):
            study.validate_plan(damaged)

    def test_policy_parameter_change_is_not_a_K_neighbour(self):
        descriptor = copy.deepcopy(self.plan['descriptor'])
        descriptor['policy_identities']['2']['entry_weight'] = 0.06
        with self.assertRaises(study.InputBlocked):
            study.make_plan(descriptor)

    def test_declared_window_cannot_be_shortened_to_actual_trade_days(self):
        spec = copy.deepcopy(self.specs['F1'])
        spec['signal_start'] = spec['main_dates'][1]
        with self.assertRaises(study.InputBlocked):
            study.validate_prepared(spec, self.plan, 'K3:F1')

    def test_missing_history_date_is_rejected(self):
        spec = copy.deepcopy(self.specs['F1'])
        spec['trend_history'].pop(3)
        with self.assertRaises(study.InputBlocked):
            study.validate_prepared(spec, self.plan, 'K3:F1')

    def test_missing_or_extra_buffer_is_rejected(self):
        for delta in (-1, 1):
            with self.subTest(delta=delta):
                spec = copy.deepcopy(self.specs['F1'])
                if delta < 0:
                    spec['execution_calendar'].pop()
                else:
                    spec['execution_calendar'].append('2099-01-01')
                with self.assertRaises(study.InputBlocked):
                    study.validate_prepared(spec, self.plan, 'K3:F1')

    def test_unconsumed_predecessor_blocks_but_economic_failure_is_not_selection(self):
        from scripts.research.dynamic_position_artifacts import write

        with self.assertRaises(study.InputBlocked):
            study.check_predecessor(self.plan, 'K3:F2', None)
        path = Path(self.temporary.name) / 'failed_economics_consumed.json'
        write(path, {'node': 'K3:F1', 'plan_sha256': self.plan['plan_sha256'],
                     'artifact_status': 'PASS', 'producer_exit_code': 0, 'economic_status': 'FAIL'})
        with self.assertRaises(study.InputBlocked):
            study.check_predecessor(self.plan, 'K3:F2', {'path': str(path), 'sha256': study.sha(path)})
        self.assertEqual(self.plan['economic_failure'], 'KEEP_AND_CONTINUE')

    def test_missing_old_stat_is_a_recoverable_input_gate_without_remote_reads(self):
        from unittest.mock import patch

        with patch.object(study, 'checked', side_effect=AssertionError('must block before old/remote inputs')):
            with self.assertRaisesRegex(study.InputBlocked, 'stat/continuity'):
                study.check_source_inheritance(self.specs['F1']['inheritance'], 'must-not-open', ['000001.SZ'])

    def test_trusted_index_calendar_detects_omitted_main_day(self):
        spec = copy.deepcopy(self.specs['F1'])
        curve = {day: 100.0 for day in spec['calendar']}
        spec['main_dates'].pop(5)
        with self.assertRaises(study.InputBlocked):
            study.verify_benchmark_calendar(spec, curve)


class TestActualSnapshotReconciliation(unittest.TestCase):
    def snapshot(self):
        return {'date': '2025-01-02', 'cash': 100.0, 'available_cash': 90.0, 'receivables_value': 12.0,
            'gross_receivables_value': 15.0, 'withholding_payable_value': 3.0, 'nav': 152.0,
            'gross_cash_dividends_paid': 0.0, 'withheld_cash_dividends_paid': 0.0,
            'positions': {'A': {'shares': 2, 'price': 10.0, 'market_value': 20.0}},
            'unlisted_entitlements': {'E': {'shares': 4, 'price': 5.0, 'market_value': 20.0}}}

    def test_real_receivables_and_unlisted_are_included_once(self):
        check_snapshots([self.snapshot()], ['2025-01-02'])

    def test_dropping_unlisted_assets_from_nav_is_detected(self):
        row = self.snapshot()
        row['nav'] -= 20.0
        with self.assertRaises(study.InputBlocked):
            check_snapshots([row], ['2025-01-02'])

    def test_gross_receivable_double_count_is_detected(self):
        row = self.snapshot()
        row['nav'] += row['withholding_payable_value']
        with self.assertRaises(study.InputBlocked):
            check_snapshots([row], ['2025-01-02'])
