"""Small study contracts; no account, source-market, SQL or NPZ reads."""
import copy
import json
import tempfile
import unittest
from pathlib import Path

from scripts.research import four_arm_study as study
from scripts.research.four_arm_proof import CONSUMED_FILES
from scripts.research.walkforward_folds_v2 import folds_v2_for_protocol


def descriptor():
    inputs = {}
    cfg = fixture_config()
    run_settings = dict(zip(study.RUN_SETTINGS, ('rank_ic', False, False, None, 80, 60, 'relative', 10, 'excess'), strict=True))
    for index, fold in enumerate(folds_v2_for_protocol('half_year')):
        inputs[fold.name] = {'fold': fold.as_dict(), 'seed': 42,
            'science': study.science(cfg), 'run_settings': copy.deepcopy(run_settings),
            'training_head': f'{index:040x}',
            'artifacts': {kind: {'path': f'/{fold.name}/{kind}', 'sha256': f'{index+1:064x}'}
                          for kind in study.ARTIFACTS}}
    index = '/index/000300.SH.parquet'
    index_sha = study.digest('fixture index')
    return {'study_id': 'fixture', 'f1_generation': 'existing_f1', 'f1_coverage': None, 'a_mode': 'reuse', 'inputs': inputs,
            'core': {'version': '0.1.3', 'sources': {'core.py': 'a'*64}, 'wheels': {'core.whl': 'b'*64},
                     'dependencies': {k: '0.1.3' if k == 'backtest-core' else 'fixture'
                                      for k in study.DEPENDENCIES}},
            'execution_files': {p: study.digest('fixture source') for p in CONSUMED_FILES},
            'benchmark': {'symbol': '000300.SH', 'source_path': index, 'source_sha256': index_sha,
                          'snapshot_path': '/frozen/000300.SH.parquet', 'snapshot_sha256': index_sha},
            'source_identity': {'files': {'/db': {'exists': True, 'sha256': 'd'*64},
                                         index: {'exists': True, 'sha256': index_sha}},
                                'fold_codes': {f: ['AAA'] for f in inputs},
                                'fold_files': {f: ['/db', index] for f in inputs}}}


def fixture_config():
    return {'SEED': 42, 'MODEL': 'cnn_transformer', 'dropout': .3,
            'preprocessing': {'seed': 42, 'mode': 'relative', 'featurenum': 80, 'seq_len': 60,
                              'num_classes': 52, 'feature_cols_out': [str(i) for i in range(80)],
                              'feature_cols': [str(i) for i in range(52)]}}


class PlanTest(unittest.TestCase):
    def test_plan_cli_fixture_only_exclusive_output_and_failed_generation_retained(self):
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / 'descriptor.json'
            source.write_text(json.dumps(descriptor()))
            with patch.object(study, '__file__', str(root / 'scripts/research/four_arm_study.py')):
                args = ['plan', '--input', str(source), '--generation', 'one']
                self.assertEqual(study.main(args), 0)
                plan_path = root / 'tmp/four_arm_study/one/plan.json'
                study.validate_plan(study.read_json(plan_path))
                with self.assertRaises(FileExistsError):
                    study.main(args)
                source.write_text('{}')
                with self.assertRaises(ValueError):
                    study.main(['plan', '--input', str(source), '--generation', 'bad'])
                self.assertEqual(study.read_json(root / 'tmp/four_arm_study/bad/error.json')['status'], 'ERROR')

    def test_fixed_nodes_counts_and_no_fold_selection(self):
        plan = study.make_plan(descriptor())
        self.assertEqual(len(plan['nodes']), 49)
        self.assertEqual(plan['remaining_accounts'], 45)
        self.assertEqual(plan['folds'], [f'F{i}' for i in range(1, 11)])
        self.assertEqual(plan['nodes']['F2:B']['requires'], ['F2:G-A'])
        self.assertNotIn('A_deg', plan['report_arms'])

    def test_unknown_missing_and_replacement_rejected(self):
        for mutation in ('missing', 'extra', 'science', 'seed', 'source'):
            source = descriptor()
            if mutation == 'missing':
                del source['inputs']['F3']
            elif mutation == 'extra':
                source['inputs']['F11'] = source['inputs']['F1']
            elif mutation == 'science':
                source['inputs']['F2']['science']['dropout'] = .9
            elif mutation == 'seed':
                source['inputs']['F2']['seed'] = 123
            else:
                source['inputs']['F2']['fold']['name'] = 'F1'
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                study.make_plan(source)

    def test_distinct_checkpoints_and_training_heads_are_legal(self):
        source = descriptor()
        self.assertNotEqual(source['inputs']['F1']['artifacts'], source['inputs']['F2']['artifacts'])
        plan = study.make_plan(source)
        self.assertFalse(plan['claims']['same_training_commit'])
        self.assertEqual(study.validate_plan(plan), plan)
        changed = copy.deepcopy(plan)
        changed['nodes']['F2:B']['requires'] = []
        with self.assertRaises(ValueError):
            study.validate_plan(changed)


class SummaryTest(unittest.TestCase):
    def test_missing_stays_none_and_denominator_ten(self):
        result = study.summarize(study.make_plan(descriptor()), {})
        self.assertEqual(len(result['cells']), 40)
        self.assertIsNone(result['cells']['F2:B']['annual'])
        self.assertEqual(result['economics']['B']['denominator'], 10)
        self.assertFalse(result['complete'])
        self.assertIsNone(result['deltas']['B-A']['mean'])

    def test_failed_node_blocks_only_its_fold(self):
        plan = study.make_plan(descriptor())
        state = study.ready_nodes(plan, {'F2:G-A': 'FAIL', 'F3:G-A': 'PASS'})
        self.assertNotIn('F2:B', state)
        self.assertIn('F3:B', state)

    def test_missing_union_costs_and_income_do_not_become_zero(self):
        for report in ({}, {'annual': 0, 'excess': 1, 'max_drawdown': 0, 'turnover': 0}):
            evidence, passed = study.economics(report)
            self.assertFalse(evidence)
            self.assertIsNone(passed)

    def test_all_cells_preserved_threshold_strict_and_no_parameter_claim(self):
        reports = {f'{f}:{a}': valid_report() for f in study.FOLDS for a in study.ARMS}
        reports['F2:B']['excess'] = 0.0
        result = study.summarize(study.make_plan(descriptor()), reports)
        self.assertTrue(result['complete'])
        self.assertEqual(result['economics']['B']['observed_pass_folds'], 9)
        self.assertTrue(result['economics']['B']['joint_ge_8_of_10'])
        self.assertEqual(result['deltas']['B-A']['metrics']['annual']['positive'], 0)
        self.assertFalse(result['parameter_stability_verified'])
        del reports['F10:D']['costs_buffer']['totals']['commission']
        result = study.summarize(study.make_plan(descriptor()), reports)
        self.assertFalse(result['complete'])
        self.assertIsNone(result['economics']['D']['joint_ge_8_of_10'])


def valid_report():
    return {'annual': 0.0, 'excess': .1, 'max_drawdown': .1, 'turnover': 1.0,
        'generation_complete': True, 'coverage_complete': True, 'raw_parquet_selfcheck': {'ok': True},
        'formal_actual': False,
        'intent_provenance': {'ok': True}, 'orders': {'total': 1},
        'union': {'validity': 'ok', **{s: {'peak_union': 10, 'n_union_gt_max_holdings': 0, 'n_states': 1}
            for s in ('scope_row_post_state', 'scope_all_states_pre_post', 'scope_daily_decision')}},
        **{s: {'totals': {k: 0.0 for k in ('amount', 'commission', 'stamp_tax', 'transfer_fee', 'slippage_cost')}}
            for s in ('costs_main', 'costs_buffer')},
        'dividends': {'policy': 'pretax', **{s: {'gross_cash_dividends_paid': 0.0, 'withheld_cash_dividends_paid': 0.0}
                      for s in ('main', 'buffer')}}}


class ReportReferenceTest(unittest.TestCase):
    def test_pinned_rows_without_generation_and_ga_proof_are_incomplete(self):
        from scripts.research.four_arm_reports import read_bound_reports
        source = descriptor()
        plan = study.make_plan(source)
        entry = source['inputs']['F2']
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / plan['nodes']['F2:B']['generation']
            root.mkdir()
            report = {**valid_report(), 'arm': 'B', 'data_fingerprint': 'fixture'}
            day = entry['fold']['test_start']
            files = {'input_identity.json': {'metadata': {'fold': 'F2', 'per_day_counts': {day: 1}},
                'hashes': {v['path']: v['sha256'] for k, v in entry['artifacts'].items() if k != 'config'}},
                'code_identity.json': {'files': source['execution_files'], 'execution_git_head': 'a'*40,
                    'core_installed_sources': source['core']['sources'], 'core_wheels': source['core']['wheels'],
                    'dependency_versions': source['core']['dependencies']},
                'execution_inputs.json': {'codes': ['AAA'], 'files': source['source_identity']['files']},
                'execution_context.json': {a: {'calendar': [day]} for a in ('A', 'B')},
                'verdict.json': {'verdict': 'PASS', 'completion': 'COMPLETE'}, 'B_report.json': report,
                'B_union.json': report['union'], 'B/run.json': {'policy': study.policy('B'),
                    'data_fingerprint': 'fixture', 'strategy_factory': 'four_arm_batched_v2'}}
            for path, value in files.items():
                target = root / path
                target.parent.mkdir(exist_ok=True)
                target.write_text(json.dumps(value))
            raw = {'ledger': {'trading_date': day}, 'nav': {'date': day},
                   'trades_raw': {'shares': 100}, 'orders': {'status': 'filled'}}
            for name, value in raw.items():
                (root / 'B' / (name + '.jsonl')).write_text(json.dumps(value) + '\n')
            manifest = {'files': {str(p.relative_to(root)): study.sha(p) for p in root.rglob('*') if p.is_file()}}
            (root / 'manifest.json').write_text(json.dumps(manifest))
            references = {'F2:B': {'root': str(root), 'manifest_sha256': study.sha(root / 'manifest.json')}}
            loaded, _bindings = read_bound_reports(plan, references)
            self.assertFalse(study.economics(loaded['F2:B'])[0])
            self.assertIn('missing_evidence_files', loaded['F2:B'])
            (root / 'B_report.json').write_text('{}')
            with self.assertRaisesRegex(ValueError, 'file drift'):
                read_bound_reports(plan, references)


class BindingTest(unittest.TestCase):
    def test_reference_is_per_fold_and_policy_context_code_bound(self):
        from unittest.mock import patch

        from scripts.research import four_arm_reference as refs
        plan = study.make_plan(descriptor())
        saved = {'verdict.json': {'verdict': 'PASS', 'completion': 'COMPLETE'},
            'plan.json': {'fold': plan['descriptor']['inputs']['F2']['fold'],
                          'study_plan_sha256': plan['plan_sha256'], 'A_deg_policy': study.policy('A_deg')},
            'input_identity.json': {'hashes': {}}, 'code_identity.json': {'files': {}},
            'execution_context.json': {'A': {'period_id': 'F2'}, 'A_deg': {'period_id': 'F2'}},
            'comparison.json': {'ok': True}, 'A_report.json': valid_report(),
            'A_union.json': valid_report()['union'], 'execution_inputs.json': {}}
        root = Path(plan['nodes']['F2:G-A']['generation'])
        files = {'execution_inputs.json': 'a'*64, 'execution_context.json': 'b'*64}
        with patch('scripts.research.four_arm_proof.verify_gate1', return_value=(root, files, saved)), patch.object(refs, 'bind_sources'):
            result = refs.bind_reference(root, 'c'*64, plan, 'F2', {'hashes': {}}, {'reused_gate': {'files': {}}})
            self.assertEqual(result['fold'], 'F2')
            for key, change in (('plan.json', {'fold': plan['descriptor']['inputs']['F1']['fold']}),
                                ('code_identity.json', {'files': {'drift': 'x'}}),
                                ('execution_context.json', {'A': {}, 'A_deg': {'period_id': 'F1'}})):
                original = copy.deepcopy(saved[key])
                saved[key] = {**saved[key], **change}
                with self.subTest(key=key), self.assertRaises(ValueError):
                    refs.bind_reference(root, 'c'*64, plan, 'F2', {'hashes': {}}, {'reused_gate': {'files': {}}})
                saved[key] = original

    def test_reference_manifest_and_full_raw_coverage_required(self):
        from scripts.research import four_arm_reference as refs
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'manifest.json').write_text(json.dumps({'files': {}}))
            with self.assertRaisesRegex(ValueError, 'lacks full raw'):
                refs.load_reference(root, study.sha(root / 'manifest.json'))
            with self.assertRaisesRegex(ValueError, 'manifest replaced'):
                refs.load_reference(root, '0'*64)

    def test_real_tiny_file_binding_and_config_drift(self):
        from scripts.research import four_arm_reference as refs
        with tempfile.TemporaryDirectory() as tmp:
            source = descriptor()
            entry = source['inputs']['F2']
            filenames = dict(zip(study.ARTIFACTS, ('preds.npz', 'preds_meta.json', 'best.pth', 'run_identity.json', 'config.json'), strict=True))
            for kind in study.ARTIFACTS:
                path = Path(tmp) / filenames[kind]
                path.write_text(json.dumps(fixture_config()) if kind == 'config' else kind)
                entry['artifacts'][kind] = {'path': str(path), 'sha256': study.sha(path)}
            plan = study.make_plan(source)
            inputs = {'metadata': {'fold': 'F2', 'checkpoint': entry['artifacts']['checkpoint']['path'],
                      'train_identity': {'source_run_identity': entry['artifacts']['identity']['path']}},
                      'preds': entry['artifacts']['preds']['path'], 'source_repo': tmp,
                      'run_identity': {'git_head': entry['training_head'],
                      'seed': 42, **entry['run_settings']},
                      'hashes': {a['path']: a['sha256'] for k, a in entry['artifacts'].items() if k != 'config'}}
            core = source['core']
            code = {'dependency_versions': core['dependencies'], 'core_installed_sources': core['sources'],
                    'core_wheels': core['wheels'], 'files': source['execution_files']}
            refs.bind_inputs(plan, 'F2', inputs, code)
            Path(entry['artifacts']['config']['path']).write_text('{"SEED":123}')
            with self.assertRaisesRegex(ValueError, 'artifact drift'):
                refs.bind_inputs(plan, 'F2', inputs, code)

    def test_source_workset_must_match_shared_identity_and_fold_codes(self):
        from scripts.research import four_arm_reference as refs
        plan = study.make_plan(descriptor())
        workset = {'codes': ['AAA'], 'files': copy.deepcopy(plan['descriptor']['source_identity']['files'])}
        refs.bind_sources(plan, 'F2', workset)
        for changed in ({'codes': ['BBB'], 'files': workset['files']},
                        {'codes': ['AAA'], 'files': {**workset['files'], '/db': {'exists': True, 'sha256': 'e'*64}}}):
            with self.assertRaises(ValueError):
                refs.bind_sources(plan, 'F2', changed)

    def test_plan_input_drift_fails_before_account(self):
        from unittest.mock import Mock

        from scripts.research import four_arm_reference as refs
        run_account = Mock()
        plan = study.make_plan(descriptor())
        with self.assertRaises(ValueError):
            refs.bind_inputs(plan, 'F2', {'metadata': {'fold': 'F1'}}, {})
            run_account()
        run_account.assert_not_called()

    def test_explicit_replay_budget_and_serial_dependencies(self):
        source = descriptor()
        source['a_mode'] = 'replay'
        plan = study.make_plan(source)
        self.assertEqual(plan['remaining_accounts'], 54)
        self.assertEqual(sum(n['accounts'] for n in plan['nodes'].values()), 54)
        self.assertNotIn('F3:C', study.ready_nodes(plan, {'F3:G-A': 'PASS'}))
        self.assertIn('F3:C', study.ready_nodes(plan, {'F3:G-A': 'PASS', 'F3:B': 'PASS'}))


if __name__ == '__main__':
    unittest.main()
