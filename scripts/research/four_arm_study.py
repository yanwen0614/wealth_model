"""Fixed band10 study plans and read-only summaries; never launches accounts."""
from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path

from scripts.research.walkforward_folds_v2 import folds_v2_for_protocol

FOLDS = tuple(f'F{i}' for i in range(1, 11))
ARMS = ('A', 'B', 'C', 'D')
ARTIFACTS = ('preds', 'metadata', 'checkpoint', 'identity', 'config')
DEPENDENCIES = ('backtest-core', 'numpy', 'pandas', 'pyarrow', 'pydantic', 'torch')
RUN_SETTINGS = ('early_stop_metric', 'loss_on_device', 'cudnn_benchmark', 'prefetch_factor',
                'featurenum', 'seq_len', 'normalize', 'predicted_horizon', 'label_mode')
SCOPE = {'fold_set': 'v2', 'train_protocol': 'half_year', 'entry_band': 10,
         'horizon': 10, 'label_mode': 'excess', 'y_ret_type': 'open_open', 'seed': 42, 'core_version': '0.1.3',
         'price': 'raw', 'fees': 'historical', 'CA': True, 'tax': 'pretax',
         'initial_capital': 1_000_000, 'target_size': 100, 'sell_buffer': 500,
         'interval': 3, 'exit_interval': 3, 'max_holdings': 10, 'cash_reserve': 0,
         'lot_size': 100, 'weight_mode': 'equal', 'terminal_buffer': 3}
NON_SCIENCE = frozenset({'DEVICE', 'PARQUET_PATH', 'SEED', 'TRAIN_START', 'TRAIN_END',
    'VAL_START', 'VAL_END', 'TEST_START', 'TEST_END', 'LOG_DIR', 'CACHE_ENABLED',
    'CACHE_DIR', 'REBUILD_CACHE', 'run_log_dir', 'preprocessing'})


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                    allow_nan=False).encode()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def sha(path):
    with Path(path).open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def science(config):
    """Compare every config key except explicitly fold/operation-specific keys."""
    require(type(config.get('SEED')) is int and config['SEED'] == 42, 'config seed')
    result = {key: value for key, value in config.items() if key not in NON_SCIENCE}
    preprocessing = dict(config['preprocessing'])
    require(preprocessing.pop('seed') == config['SEED'], 'preprocessing seed')
    require(preprocessing.get('mode') == 'relative' and preprocessing.get('featurenum') == 80 and
            preprocessing.get('seq_len') == 60 and preprocessing.get('num_classes') == 52 and
            len(preprocessing.get('feature_cols_out', [])) == 80 and
            len(preprocessing.get('feature_cols', [])) == 52, 'preprocessing science incomplete')
    result['preprocessing'] = preprocessing
    require(bool(result), 'empty science config')
    return result


def policy(arm):
    buys, sells = {'A_deg': (1, 1), 'B': (3, 1), 'C': (1, 2), 'D': (3, 2)}[arm]
    return {'name': 'gate1_degenerate' if arm == 'A_deg' else 'four_arm_band10_' + arm,
            'tranches': buys, 'exit_tranches': sells, 'weights': [1 / buys] * buys,
            'interval': 3, 'exit_interval': 3, 'entry_band': 10, 'exit_rank': 600,
            'cash_reserve': 0.0, 'max_holdings': 10, 'lot_size': 100, 'weight_mode': 'equal'}


def make_plan(source):
    from scripts.research.four_arm_benchmark import validate_reference
    from scripts.research.four_arm_proof import CONSUMED_FILES
    require(set(source) == {'study_id', 'inputs', 'core', 'execution_files', 'source_identity', 'benchmark', 'a_mode', 'f1_generation', 'f1_coverage'},
            'unknown or missing study field')
    if source['f1_coverage'] is not None:
        require(set(source['f1_coverage']) == {'manifest_sha256', 'code_identity_sha256'} and
                all(bool(re.fullmatch('[0-9a-f]{64}', h)) for h in source['f1_coverage'].values()), 'F1 exact coverage pin')
    require(source['a_mode'] in ('reuse', 'replay'), 'explicit A reuse/replay mode required')
    require(bool(re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,60}', source['study_id'])), 'study id')
    require(bool(re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,95}', source['f1_generation'])), 'F1 generation')
    require(set(source['inputs']) == set(FOLDS), 'exactly ten fixed folds required')
    baseline = source['inputs']['F1']['science']
    require(bool(baseline), 'empty science')
    for fold in folds_v2_for_protocol('half_year'):
        entry = source['inputs'][fold.name]
        require(set(entry) == {'fold', 'seed', 'science', 'run_settings', 'training_head', 'artifacts'}, 'input fields')
        require(entry['fold'] == fold.as_dict() and entry['seed'] == 42, 'fold/seed mismatch')
        require(entry['science'] == baseline, 'cross-fold science mismatch')
        require(set(entry['run_settings']) == set(RUN_SETTINGS) and
                entry['run_settings'] == source['inputs']['F1']['run_settings'], 'cross-fold run settings')
        require(bool(re.fullmatch('[0-9a-f]{40}', entry['training_head'])), 'training head')
        require(set(entry['artifacts']) == set(ARTIFACTS), 'artifact set')
        for artifact in entry['artifacts'].values():
            require(set(artifact) == {'path', 'sha256'} and bool(artifact['path']) and
                    bool(re.fullmatch('[0-9a-f]{64}', artifact['sha256'])), 'artifact identity')
    for kind in ARTIFACTS:
        paths = [source['inputs'][fold]['artifacts'][kind]['path'].replace('\\', '/').casefold() for fold in FOLDS]
        require(len(set(paths)) == 10, 'folds must have distinct source artifact paths: ' + kind)
    require(source['core']['version'] == '0.1.3' and source['core']['sources'] and
            source['core']['wheels'] and source['execution_files'], 'core/code identity')
    require(set(source['execution_files']) == CONSUMED_FILES, 'complete consumed code identity required')
    require(set(source['core']) == {'version', 'sources', 'wheels', 'dependencies'} and
            set(source['core']['dependencies']) == set(DEPENDENCIES) and
            source['core']['dependencies']['backtest-core'] == '0.1.3', 'dependency identity')
    for files in (source['core']['sources'], source['core']['wheels'], source['execution_files']):
        require(all(bool(re.fullmatch('[0-9a-f]{64}', v)) for v in files.values()), 'code digest')
    shared = source['source_identity']
    require(set(shared) == {'files', 'fold_codes', 'fold_files'}, 'source identity fields')
    require(set(source['source_identity']['fold_codes']) == set(FOLDS) and
            bool(source['source_identity']['files']), 'shared source identity incomplete')
    require(set(shared['fold_files']) == set(FOLDS) and
            set(shared['files']) == {p for paths in shared['fold_files'].values() for p in paths},
            'missing/unassigned shared source')
    for item in shared['files'].values():
        require(type(item['exists']) is bool and (not item['exists'] or
                bool(re.fullmatch('[0-9a-f]{64}', item.get('sha256', '')))), 'source digest')
    require(all(paths == sorted(set(paths)) and paths for paths in shared['fold_files'].values()), 'fold file set')
    validate_reference(source['benchmark'], shared)
    for codes in source['source_identity']['fold_codes'].values():
        require(bool(codes) and codes == sorted(set(codes)), 'source codes')
    nodes = {}
    for fold in FOLDS:
        for arm in ARMS:
            suffix = arm if fold == 'F1' else ('GA' if arm == 'A' and source['a_mode'] == 'reuse' else 'four')
            generation = source['f1_generation'] if fold == 'F1' else f'{source["study_id"]}_{fold}_{suffix}'
            nodes[f'{fold}:{arm}'] = {'generation': generation,
                'requires': [] if fold == 'F1' else [f'{fold}:' + {'A': 'G-A', 'B': 'G-A', 'C': 'B', 'D': 'C'}[arm]],
                'accounts': 0 if fold == 'F1' or (arm == 'A' and source['a_mode'] == 'reuse') else 1,
                'external': fold == 'F1'}
        if fold != 'F1':
            nodes[f'{fold}:G-A'] = {'generation': f'{source["study_id"]}_{fold}_GA',
                'requires': [], 'accounts': 2, 'external': False}
            if source['a_mode'] == 'replay':
                nodes[f'{fold}:B']['requires'] = [f'{fold}:A']
    payload = {'schema': 'four_arm_band10_v1', 'descriptor': source, 'scope': SCOPE,
        'policies': {a: policy(a) for a in ('A_deg', 'B', 'C', 'D')},
        'folds': list(FOLDS), 'report_arms': list(ARMS), 'nodes': nodes,
        'order': [f'{f}:{a}' for f in FOLDS[1:] for a in ('G-A', 'A', 'B', 'C', 'D')],
        'remaining_accounts': 45 if source['a_mode'] == 'reuse' else 54,
        'a_mode': source['a_mode'], 'replay_a_accounts': 54,
        'claims': {'same_training_commit': False, 'formal_actual': False,
                   'fresh_sample': False, 'cross_fold_carry': False, 'parameter_stability': False}}
    return {**payload, 'plan_sha256': digest(payload)}


def validate_plan(plan):
    require(make_plan(plan['descriptor']) == plan, 'plan mutated/unknown node or replacement')
    return plan


def ready_nodes(plan, states):
    validate_plan(plan)
    require(set(states) <= set(plan['nodes']), 'unknown state node')
    require(all(s in ('PASS', 'FAIL', 'ERROR', 'INCOMPLETE') for s in states.values()), 'unknown state')
    return [node for node in plan['order'] if node not in states and
            all(states.get(dep) == 'PASS' for dep in plan['nodes'][node]['requires'])]


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def economics(report):
    """Missing costs, union or coverage never become a zero-valued success."""
    required = ('annual', 'excess', 'max_drawdown', 'turnover')
    known = all(finite(report.get(k)) for k in required)
    unions = report.get('union', {})
    scopes = ('scope_row_post_state', 'scope_all_states_pre_post', 'scope_daily_decision')
    union_known = unions.get('validity') == 'ok' and all(
        type(unions.get(s, {}).get('peak_union')) is int and
        type(unions[s].get('n_union_gt_max_holdings')) is int and
        unions[s]['peak_union'] >= 0 and unions[s]['n_union_gt_max_holdings'] >= 0 and
        unions[s].get('n_states', 0) > 0 for s in scopes)
    costs = all(all(finite(report.get(segment, {}).get('totals', {}).get(k)) for k in
                  ('amount', 'commission', 'stamp_tax', 'transfer_fee', 'slippage_cost'))
                for segment in ('costs_main', 'costs_buffer'))
    dividends = all(all(finite(report.get('dividends', {}).get(segment, {}).get(k)) for k in
                       ('gross_cash_dividends_paid', 'withheld_cash_dividends_paid')) for segment in ('main', 'buffer'))
    orders = type(report.get('orders', {}).get('total')) is int and report['orders']['total'] >= 0
    evidence_ok = (known and union_known and costs and dividends and orders and report.get('formal_actual') is False
                   and report.get('dividends', {}).get('policy') == 'pretax' and report.get('generation_complete') is True
                   and report.get('coverage_complete') is True
                   and report.get('raw_parquet_selfcheck', {}).get('ok') is True
                   and report.get('intent_provenance', {}).get('ok') is True)
    passed = (known and union_known and report['annual'] >= 0 and report['excess'] > 0 and all(
        unions[s]['peak_union'] <= 10 and unions[s]['n_union_gt_max_holdings'] == 0 for s in scopes))
    return evidence_ok, bool(passed) if known and union_known else None


def summarize(plan, reports):
    validate_plan(plan)
    expected = {f'{f}:{a}' for f in FOLDS for a in ARMS}
    require(set(reports) <= expected, 'unknown report node')
    cells, economics_by_arm, deltas = {}, {}, {}
    for node in sorted(expected):
        report = reports.get(node)
        evidence, income = economics(report) if report is not None else (False, None)
        cells[node] = {'report': report, 'annual': None if report is None else report.get('annual'),
                       'evidence_complete': evidence, 'economic_pass': income}
    for arm in ARMS:
        members = [cells[f'{f}:{arm}'] for f in FOLDS]
        complete = all(c['evidence_complete'] for c in members)
        count = sum(c['economic_pass'] is True and c['evidence_complete'] for c in members)
        economics_by_arm[arm] = {'denominator': 10, 'observed_pass_folds': count,
            'missing_or_incomplete': sum(not c['evidence_complete'] for c in members),
            'joint_ge_8_of_10': count >= 8 if complete else None, 'complete': complete}
    for arm in ARMS[1:]:
        pairs = {f: (reports[f'{f}:{arm}']['excess'] - reports[f'{f}:A']['excess'])
                 for f in FOLDS if cells[f'{f}:{arm}']['evidence_complete'] and
                 cells[f'{f}:A']['evidence_complete']}
        values = list(pairs.values())
        deltas[arm + '-A'] = {'excess_by_fold': pairs, 'n': len(values),
            'positive': sum(v > 0 for v in values), 'negative': sum(v < 0 for v in values),
            'zero': sum(v == 0 for v in values), 'distribution': sorted(values),
            'mean': sum(values) / len(values) if values else None}
        deltas[arm + '-A']['metrics'] = {}
        for metric in ('annual', 'excess', 'max_drawdown', 'turnover'):
            differences = {f: reports[f'{f}:{arm}'][metric] - reports[f'{f}:A'][metric] for f in pairs}
            series = list(differences.values())
            deltas[arm + '-A']['metrics'][metric] = {'by_fold': differences,
                'positive': sum(v > 0 for v in series), 'negative': sum(v < 0 for v in series),
                'zero': sum(v == 0 for v in series), 'distribution': sorted(series),
                'mean': sum(series) / len(series) if series else None}
    return {'plan_sha256': plan['plan_sha256'], 'cells': cells, 'economics': economics_by_arm,
            'deltas': deltas, 'complete': all(c['evidence_complete'] for c in cells.values()),
            'scope': SCOPE, 'formal_actual': False, 'parameter_stability_verified': False,
            'same_execution_commit_claimed': False, 'cross_fold_carry_verified': False}


def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('plan', 'summary'))
    parser.add_argument('--input', required=True, help='descriptor or {plan,references} JSON')
    parser.add_argument('--generation', required=True)
    args = parser.parse_args(argv)
    require(bool(re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,95}', args.generation)), 'generation')
    root = Path(__file__).resolve().parents[2]
    base = root / 'tmp' / 'four_arm_study'
    for candidate in (root / 'tmp', base, base / args.generation):
        require(candidate.resolve() == candidate.absolute(), 'escaped study output')
    base.mkdir(parents=True, exist_ok=True)
    out = base / args.generation
    out.mkdir(exist_ok=False)
    try:
        source = read_json(args.input)
        if args.action == 'plan':
            result = make_plan(source)
        else:
            from scripts.research.four_arm_reports import read_bound_reports
            require(set(source) == {'plan', 'references'}, 'summary input fields')
            plan = validate_plan(read_json(source['plan']))
            reports, bindings = read_bound_reports(plan, source['references'])
            result = {**summarize(plan, reports), 'bindings': bindings}
    except Exception as exc:
        with (out / 'error.json').open('x', encoding='utf-8') as handle:
            json.dump({'status': 'ERROR', 'error_type': type(exc).__name__, 'error': str(exc)}, handle)
        raise
    with (out / (args.action + '.json')).open('x', encoding='utf-8') as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
