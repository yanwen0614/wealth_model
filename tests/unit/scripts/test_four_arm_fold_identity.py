"""Exercise verbatim driver functions with stdlib bindings, without importing torch."""
import argparse
import ast
import copy
import json
import tempfile
import unittest
from datetime import date
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from scripts.research import four_arm_study as study
from scripts.research.walkforward_folds_v2 import FOLD_NAMES_V2, get_fold_v2_for_protocol

ROOT = Path(__file__).resolve().parents[3]


def load_functions(filename, names, bindings):
    source = ast.parse((ROOT / 'scripts/research' / filename).read_text(encoding='utf-8'))
    module = ast.Module(body=[n for n in source.body if isinstance(n, ast.FunctionDef) and n.name in names],
                        type_ignores=[])
    exec(compile(module, filename, 'exec'), bindings)
    return bindings


def identity_functions():
    bindings = {'Path': Path, 'date': date, 'argparse': argparse, '__doc__': 'test',
                'FOLD_NAMES_V2': FOLD_NAMES_V2, 'get_fold_v2_for_protocol': get_fold_v2_for_protocol,
                'read_json': study.read_json, 'sha': study.sha, 'require': lambda ok, message, **kw: study.require(ok, message),
                'execution_path_bindings': lambda args: {key: {'resolved': 'fixture', 'access': 'fixture'}
                    for key in ('raw_market_dir', 'status_db', 'index_dir')}}
    return load_functions('halfyear_gate1_run.py', {'parse_args', 'source_path', 'validate_windows', 'validate_inputs'}, bindings)


def mini_inputs(root, fold_name):
    fold = get_fold_v2_for_protocol(fold_name, 'half_year')
    run = root / fold_name / 'run'
    run.mkdir(parents=True)
    parquet, checkpoint = run / 'tiny.parquet', run / 'best.pth'
    parquet.write_bytes(b'fixture, not parquet')
    checkpoint.write_bytes(b'fixture, not weights')
    identity = {'fold': fold.as_dict(), 'fold_set': 'v2', 'train_protocol': 'half_year',
        **{window + '_window': {'start': getattr(fold, window + '_start'),
                               'end': getattr(fold, window + '_end'), 'read': False}
           for window in ('train', 'val', 'test')},
        'git_head': 'a'*40, 'best_epoch': 1, 'n_train': 1, 'predicted_horizon': 10,
        'label_mode': 'excess', 'parquet': {'path': str(parquet), 'size': parquet.stat().st_size}}
    rid = run / 'run_identity.json'
    rid.write_text(json.dumps(identity))
    preds = root / fold_name / 'preds.npz'
    preds.write_bytes(b'fixture, not NPZ')
    nested = {**identity, 'source_run_identity': str(rid), 'source_run_identity_sha256': study.sha(rid),
              'source_train_git_head': 'a'*40, 'source_best_epoch': 1, 'source_n_train': 1}
    meta = {'fold': fold_name, 'train_protocol': 'half_year', 'completed': True,
        'purpose': 'trading_inference', 'require_labels': False, 'sampling': 'none',
        'coverage': 'full_calendar', 'coverage_verified_against_calendar': True,
        'horizon': 10, 'label_mode': 'excess', 'y_ret_type': 'open_open', 'max_codes': 0,
        'preds_format': 'exp_ret/true_ret/dates/codes', 'train_identity': nested,
        'declared_window': {'start': fold.test_start, 'end': fold.test_end, 'trading_days': 1},
        'per_day_counts': {fold.test_start: 1}, 'n_samples': 1, 'n_labeled': 0, 'n_unlabeled': 1,
        'first_signal_date': fold.test_start, 'last_signal_date': fold.test_start, 'labels_present': 'partial',
        'checkpoint': str(checkpoint), 'preds_sha256': study.sha(preds), 'checkpoint_sha256': study.sha(checkpoint),
        'train_identity_sha256': study.sha(rid), 'parquet': str(parquet), 'parquet_size': parquet.stat().st_size}
    path = preds.with_name('preds_meta.json')
    path.write_text(json.dumps(meta))
    return SimpleNamespace(fold=fold_name, source_repo=str(root), preds=str(preds), parquet=None), path, meta


class FoldIdentityTest(unittest.TestCase):
    def test_all_folds_validate_their_own_windows_without_reading_arrays(self):
        functions = identity_functions()
        with tempfile.TemporaryDirectory() as tmp:
            for name in FOLD_NAMES_V2:
                args, _, _ = mini_inputs(Path(tmp), name)
                result = functions['validate_inputs'](args)
                self.assertEqual(result['metadata']['fold'], name)
                self.assertEqual(len(result['hashes']), 4)

    def test_wrong_fold_protocol_horizon_and_nested_identity_fail_closed(self):
        functions = identity_functions()
        with tempfile.TemporaryDirectory() as tmp:
            args, path, original = mini_inputs(Path(tmp), 'F2')
            for key, value in (('fold', 'F1'), ('train_protocol', 'expanding'), ('horizon', 9),
                               ('label_mode', 'absolute'), ('checkpoint_sha256', 'bad')):
                meta = copy.deepcopy(original)
                meta[key] = value
                path.write_text(json.dumps(meta))
                with self.subTest(key=key), self.assertRaises(ValueError):
                    functions['validate_inputs'](args)

    def test_default_f1_and_explicit_fold_no_all(self):
        parse = identity_functions()['parse_args']
        argv = ['--preds', 'p', '--source-repo', 's', '--generation', 'g']
        self.assertEqual(parse(argv).fold, 'F1')
        self.assertFalse(parse(argv).execute)
        self.assertEqual(parse(argv + ['--fold', 'F10']).fold, 'F10')
        import io
        from contextlib import redirect_stderr
        for extra in (['--all'], ['--entry-band', '100'], ['--execute', '--dry-run']):
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                parse(argv + extra)

    def test_default_f1_main_is_dry_and_preserves_legacy_reference_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = identity_functions()['parse_args'](['--preds', 'p', '--source-repo', 's', '--generation', 'g'])
            execute = Mock(side_effect=AssertionError('account forbidden'))
            legacy = Mock(return_value={})
            frozen = SimpleNamespace(parse_args=lambda argv: args, validate_inputs=lambda args: {},
                write_json=lambda path, data: path.write_text(json.dumps(data)), sha=study.sha, require=study.require,
                get_fold_v2_for_protocol=get_fold_v2_for_protocol)
            bindings = {'frozen': frozen, 'Path': Path, 'ARMS': ('A', 'B', 'C', 'D'), 'CONTRACT': {}, 'PARAMETERS': 'BCD',
                'claim_generation': lambda name: Path(tmp), 'code_identity': lambda: {}, 'assert_unchanged': Mock(),
                'gate_reference': legacy, 'policy_for': lambda arm: SimpleNamespace(as_dict=lambda: study.policy(arm)),
                'execute': execute}
            load_functions('four_arm_run.py', {'main'}, bindings)
            result = bindings['main']()
            self.assertEqual(result, 0, study.read_json(Path(tmp) / 'verdict.json'))
            execute.assert_not_called()
            legacy.assert_called_once()
            self.assertEqual(study.read_json(Path(tmp) / 'verdict.json')['completion'], 'NOT_EXECUTED')

    def test_reuse_a_runs_only_b_c_d_and_fold_failure_stops_later_arms(self):
        from tests.unit.scripts.test_four_arm_study import valid_report
        day = date(2021, 4, 1)
        dates = (date(2021, 3, 31), day, date(2021, 4, 2), date(2021, 4, 5), date(2021, 4, 6))
        context = SimpleNamespace(calendar=dates, evaluation_end=day, diagnostics={}, period_id='F2', states={},
            execution_config=SimpleNamespace(model_dump=lambda **kw: {}), actions=SimpleNamespace(fingerprint='CA'))
        prior = {'calendar': [str(d) for d in dates], 'evaluation_end': str(day), 'diagnostics': {},
                 'period_id': 'F2', 'execution_config': {}, 'actions_fingerprint': 'CA'}
        def write(path, data):
            with path.open('x') as handle:
                json.dump(data, handle)
        for failure in ('none', 'source_drift', 'B_coverage'):
            with self.subTest(failure=failure), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                ref, out = root / 'ref', root / 'out'
                ref.mkdir()
                out.mkdir()
                write(ref / 'execution_context.json', {'A': prior})
                write(ref / 'A_union.json', valid_report()['union'])
                calls = []
                def run(arm, common, output, ctx, evidence, calls=calls):
                    calls.append(arm)
                    evidence['on_update_count'] = 1
                    return {}
                def report(arm, *args, failure=failure):
                    value = valid_report()
                    value['union_observed_ok'] = True
                    value['end_strategy_counters'] = {'duplicate_event_count': 0, 'stale_snapshot_count': 0}
                    value['coverage_complete'] = not (failure == 'B_coverage' and arm == 'B')
                    return value
                check_source = Mock(side_effect=ValueError('drift') if failure == 'source_drift' else None)
                frozen = SimpleNamespace(validate_arrays=lambda *a: ((str(day),), {}), write_json=write,
                    sha=study.sha, require=study.require, read_json=study.read_json,
                    assert_execution_inputs=check_source, build_context=lambda *a: context)
                bindings = {'frozen': frozen, 'Path': Path, 'ARMS': ('A', 'B', 'C', 'D'),
                    'active_guard': lambda: SimpleNamespace(assert_clean=Mock()), 'assert_unchanged': Mock(),
                    'common_kwargs': Mock(return_value={}), 'run_arm': run, 'arm_report': report,
                    'finish_reports': lambda *a, **kw: {'verdict': 'PASS'}}
                load_functions('four_arm_run.py', {'execute_locked'}, bindings)
                modules = {'scripts.research.neighborhood_validation': SimpleNamespace(load_index=lambda *a: ([], [])),
                           'scripts.research.walkforward_eval': SimpleNamespace(benchmark_window=lambda *a: {})}
                reference = {'status': 'BOUND_PER_FOLD_BAND10', 'root': str(ref), 'manifest_sha256': 'a'*64,
                    'execution_context_sha256': study.sha(ref / 'execution_context.json'),
                    'saved': {'A_report.json': valid_report()}}
                args = SimpleNamespace(fold='F2', replay_a=False)
                inputs = {'metadata': {'declared_window': {'start': str(day), 'end': str(day)}}}
                with patch.dict('sys.modules', modules):
                    if failure == 'none':
                        bindings['execute_locked'](args, out, inputs, {}, {}, SimpleNamespace(index_dir='fixture'), {}, reference)
                        self.assertEqual(calls, ['B', 'C', 'D'])
                    else:
                        with self.assertRaises(ValueError):
                            bindings['execute_locked'](args, out, inputs, {}, {}, SimpleNamespace(index_dir='fixture'), {}, reference)
                        self.assertEqual(calls, [] if failure == 'source_drift' else ['B'])


if __name__ == '__main__':
    unittest.main()
