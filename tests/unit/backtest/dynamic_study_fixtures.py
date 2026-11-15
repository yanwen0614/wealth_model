"""纯metadata夹具；不访问原训练、远端行情或账户。"""
from datetime import date, timedelta
from pathlib import Path

from scripts.research import dynamic_position_study as study
from scripts.research.dynamic_position_artifacts import write


def reference(name, sha256='a' * 64):
    return {'path': str(name), 'sha256': sha256}


def fixture(root):
    days = []
    day = date(2019, 1, 1)
    while day <= date(2026, 9, 30):
        if day.weekday() < 5:
            days.append(day.isoformat())
        day += timedelta(days=1)
    inheritance = {'origin_manifest': reference('missing-origin', study.PREP_SHA),
                   'registry': reference('missing-registry', study.REGISTRY_SHA)}
    benchmark = {'reference': reference('missing-index-ref', study.HS300_REF_SHA),
                 'snapshot': reference('missing-index', study.HS300_SHA)}
    descriptor = {'schema': 'dynamic_descriptor_v1', 'study_id': 'fixture', 'execution_H': 'e' * 40,
        'dataset': {'end': '2026-09-30', 'row_count': 12404539, 'source_seal': reference('dataset')},
        'environment': {'core_version': '0.1.3', 'core_sources': {'dummy.py': reference('core')}},
        'execution_files': {'dummy.py': reference('code')}, 'inheritance': inheritance,
        'consumer_approval': reference('approved-consumer-manifest'),
        'training_inventory': {'manifest': reference('inventory-manifest', study.INPUT_MANIFEST_SHA),
                               'inventory': reference('inventory', study.INPUT_INVENTORY_SHA)},
        'benchmark': benchmark, 'policy_identities': {}, 'folds': {}}
    for k in (2, 3, 4):
        descriptor['policy_identities'][str(k)] = {**study.POLICY, 'confirmation_days': k,
            'reference_fee_model': {'version': 'historical_T_buy_v1', 'commission': {}}}
    specs = {}
    for fold in study.FOLDS:
        windows = study.windows(fold)
        main = [day for day in days if windows['test_start'] <= day <= windows['test_end']]
        first, last = days.index(main[0]), days.index(main[-1])
        refs = {key: reference(Path(root) / (fold + '_' + key)) for key in study.ARTIFACTS}
        spec = {'schema': 'dynamic_prepared_v1', 'fold': fold, 'windows': windows,
            'signal_start': windows['test_start'], 'evaluation_end': windows['test_end'],
            'seed': 42, 'train_protocol': 'half_year', 'label_mode': 'excess', 'target': 'open_open',
            'horizon': 10, 'features': 80, 'normalize': 'relative', 'dataset_end': '2026-09-30',
            'calendar': days, 'main_dates': main, 'execution_calendar': [days[first - 1], *main, *days[last + 1:last + 4]],
            'trend_history': days[first - 20:first], 'provider_window': {'signal_start': main[0],
                'signal_end': main[-1], 'execution_end': days[last + 3], 'history_bars': 20},
            'artifacts': refs, 'inheritance': inheritance, 'benchmark': benchmark, 'raw_codes': ['000001.SZ'],
            'raw_market_path': 'must-not-open'}
        spec['context_generator'] = reference('approved-generator-manifest')
        for key in ('states', 'actions', 'actions_history', 'context_seal', 'benchmark_curve'):
            spec[key] = reference('must-not-open-' + key)
        path = Path(root) / (fold + '_prepared.json')
        write(path, spec)
        descriptor['folds'][fold] = {'windows': windows, 'seed': 42, 'artifacts': refs,
                                    'context_generator': spec['context_generator'],
                                    'prepared': reference(path, study.sha(path))}
        specs[fold] = spec
    return study.make_plan(descriptor), specs
