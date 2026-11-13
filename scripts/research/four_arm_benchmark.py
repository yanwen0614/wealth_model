"""Trusted HS300 snapshot binding and declared-window benchmark reconstruction."""
from pathlib import Path

from scripts.research import four_arm_study as study
from scripts.research.walkforward_folds_v2 import get_fold_v2_for_protocol

BASE = ('start', 'end', 'n_days', 'n_periods', 'cumulative', 'annual')
RELATIVE_SNAPSHOT = 'benchmark_source/000300.SH.parquet'


def validate_reference(reference, source_identity):
    study.require(set(reference) == {'symbol', 'source_path', 'source_sha256', 'snapshot_path', 'snapshot_sha256'},
                  'benchmark reference fields missing/unknown')
    study.require(reference['symbol'] == '000300.SH' and
                  Path(reference['source_path']).name == '000300.SH.parquet' and
                  Path(reference['snapshot_path']).name == '000300.SH.parquet', 'benchmark symbol/path mismatch')
    source = source_identity['files'].get(reference['source_path'])
    study.require(source is not None and source.get('exists') is True and
                  source['sha256'] == reference['source_sha256'] == reference['snapshot_sha256'],
                  'benchmark ref not bound to independent source registry SHA')
    study.require(all(reference['source_path'] in paths for paths in source_identity['fold_files'].values()),
                  'benchmark source missing from a fold workset')


def snapshot_path(plan, root=None):
    reference = plan['descriptor']['benchmark']
    validate_reference(reference, plan['descriptor']['source_identity'])
    path = Path(reference['snapshot_path'])
    if root is not None:
        path = root / RELATIVE_SNAPSHOT
        entries = {p.replace('\\', '/'): h for p, h in study.read_json(root / 'manifest.json')['files'].items()}
        study.require(entries.get(RELATIVE_SNAPSHOT) == reference['source_sha256'], 'benchmark snapshot not manifest-bound')
        ref_path = root / 'benchmark_reference.json'
        study.require(ref_path.is_file() and entries.get('benchmark_reference.json') == study.sha(ref_path) and
                      study.read_json(ref_path) == reference, 'benchmark reference metadata missing/different')
    study.require(path.is_file() and study.sha(path) == reference['source_sha256'], 'benchmark source snapshot missing/changed')
    return path


def capture_benchmark(plan, out):
    from scripts.research.halfyear_gate1_run import write_json
    source = snapshot_path(plan)
    target = out / RELATIVE_SNAPSHOT
    target.parent.mkdir(parents=True, exist_ok=True)
    with source.open('rb') as reader, target.open('xb') as writer:
        import shutil
        shutil.copyfileobj(reader, writer)
    study.require(study.sha(target) == plan['descriptor']['benchmark']['source_sha256'], 'benchmark changed during capture')
    write_json(out / 'benchmark_reference.json', plan['descriptor']['benchmark'])


def trusted_benchmark(plan, fold, *, root=None):
    if fold == 'F1' and root is not None:
        return sealed_f1_benchmark(plan, root)
    import numpy as np

    from scripts.research.neighborhood_validation import load_index
    from scripts.research.walkforward_eval import benchmark_window
    path = snapshot_path(plan, root)
    before = path.stat()
    dates, close = load_index(str(path.parent), '000300.SH')
    window = get_fold_v2_for_protocol(fold, 'half_year')
    idates = np.asarray(dates).astype('datetime64[D]')
    selected = np.unique(idates[(idates >= np.datetime64(window.test_start)) & (idates <= np.datetime64(window.test_end))])
    study.require(len(selected) >= 2, 'benchmark window has insufficient source coverage')
    close_by_date = {}
    for index in np.argsort(idates, kind='stable'):
        if np.isfinite(close[index]):
            close_by_date[str(idates[index])] = float(close[index])
    study.require(all(str(d) in close_by_date and close_by_date[str(d)] > 0 for d in selected), 'benchmark close coverage missing/invalid')
    curve = [{'date': str(d), 'close': close_by_date[str(d)]} for d in selected]
    value = benchmark_window(dates, close, window.test_start, window.test_end, 242)
    after = path.stat()
    reference = plan['descriptor']['benchmark']
    study.require((before.st_size, before.st_mtime_ns, before.st_ino) ==
                  (after.st_size, after.st_mtime_ns, after.st_ino) and study.sha(path) == reference['source_sha256'],
                  'benchmark snapshot drift while reading')
    return {**value, 'symbol': '000300.SH', 'declared_window': {'start': window.test_start, 'end': window.test_end},
            'annualization_days': 242, 'first_close': curve[0]['close'], 'last_close': curve[-1]['close'],
            'source_path': reference['source_path'], 'source_sha256': reference['source_sha256'],
            'curve': curve, 'curve_sha256': study.digest(curve), 'authority': 'STUDY_BOUND_INDEX_SNAPSHOT'}


def sealed_f1_benchmark(plan, root):
    from scripts.research.four_arm_proof import F1_HEAD
    pin = plan['descriptor']['f1_coverage']
    if pin is None:
        raise ValueError('F1 external benchmark pin required')
    study.require(study.sha(root / 'manifest.json') == pin['manifest_sha256'] and
                  study.sha(root / 'code_identity.json') == pin['code_identity_sha256'], 'F1 external benchmark pin differs')
    code = study.read_json(root / 'code_identity.json')['reused_gate']
    study.require(code['execution_git_head'] == F1_HEAD and code['execution_git_dirty'] is False,
                  'F1 benchmark outside exact sealed c5 scope')
    files = {p.replace('\\', '/'): h for p, h in study.read_json(root / 'manifest.json')['files'].items()}
    study.require(study.sha(root / 'A_report.json') == files['A_report.json'], 'sealed F1 A benchmark changed')
    value = study.read_json(root / 'A_report.json')['benchmark']
    study.require(set(BASE) <= set(value) and value['n_days'] >= 2 and value['n_periods'] == value['n_days'] - 1,
                  'sealed F1 benchmark coverage missing')
    return {**{k: value[k] for k in BASE}, 'authority': 'SEALED_C5_F1_EXTERNAL_MANIFEST',
            'producer_manifest_sha256': pin['manifest_sha256'], 'report_sha256': files['A_report.json'],
            'quote_values': 'NOT_CAPTURED_IN_C5_REPORT; trusted only within explicit external manifest scope'}


def validate_report_benchmark(actual, expected):
    import math
    legacy = expected['authority'] == 'SEALED_C5_F1_EXTERNAL_MANIFEST'
    required = set(BASE) if legacy else set(expected)
    study.require(set(actual) == required, 'benchmark report identity/coverage fields differ')
    for key in required:
        if key in ('annual', 'cumulative', 'first_close', 'last_close'):
            study.require(study.finite(actual[key]) and math.isclose(actual[key], expected[key], rel_tol=1e-12, abs_tol=1e-12),
                          'benchmark report conflicts with trusted source: ' + key)
        else:
            study.require(study.digest(actual[key]) == study.digest(expected[key]),
                          'benchmark report identity/values differ: ' + key)
