"""Proof reconstruction for immutable results; declarations alone never establish completeness."""
from pathlib import Path

from scripts.research import four_arm_study as study

F1_HEAD = 'c5bb8e334d9ac0fbca1ff6bb1f9b1943c494c694'
F1_FILES = ('halfyear_gate1_run.py', 'gate1_run.py', 'halfyear_cpu_contract.py', 'halfyear_gate1_launch.ps1',
            'gate1_compare.py', 'c3_union_from_ledger.py', 'walkforward_eval.py',
            'four_arm_run.py', 'four_arm_evidence.py', 'four_arm_launch.ps1')
F1_ADAPTER = ('runner.py', 'target_strategy.py', 'batched_v2.py', 'occupancy.py', 'execution_ledger.py')
CONSUMED_FILES = frozenset(['scripts/research/' + p for p in F1_FILES] +
    ['backtest/cnn_adapter/' + p for p in F1_ADAPTER] + ['scripts/research/' + p for p in
    ('four_arm_study.py', 'four_arm_reference.py', 'four_arm_reports.py', 'four_arm_scenarios.py',
     'four_arm_proof.py', 'walkforward_folds_v2.py', 'walkforward_folds.py', 'neighborhood_validation.py')])
CONSUMED_FILES = CONSUMED_FILES | {'scripts/research/four_arm_benchmark.py', 'backtest/engine.py',
                                    'scripts/research/halfyear_gate1_launch.py'}


def source_blob(head, path):
    import subprocess
    return subprocess.run(['git', 'show', head + ':' + path], cwd=Path(__file__).resolve().parents[2],
                          capture_output=True, check=True).stdout


def source_hashes(blob):
    import hashlib
    lf = blob.replace(b'\r\n', b'\n')
    return {hashlib.sha256(b).hexdigest() for b in (lf, lf.replace(b'\n', b'\r\n'))}


def verify_source_record(head, relative, checksum, *, raw_path=None):
    """Preserve the declared raw SHA; only CRLF-to-LF content equivalence is permitted."""
    import hashlib
    blob = source_blob(head, relative)
    canonical = blob.replace(b'\r\n', b'\n')
    if raw_path is None and checksum in source_hashes(blob):
        return {'raw_sha256': checksum, 'git_head': head, 'path': relative,
                'canonical_sha256': hashlib.sha256(canonical).hexdigest(),
                'relation': 'EXACT_GIT_LF_OR_CRLF_SHA', 'raw_source': None}
    path = Path(raw_path) if raw_path is not None else Path(__file__).resolve().parents[2] / relative
    study.require(path.is_file(), 'corresponding raw source required: ' + relative)
    raw = path.read_bytes()
    study.require(hashlib.sha256(raw).hexdigest() == checksum, 'recorded raw source SHA differs: ' + relative)
    study.require(raw.replace(b'\r\n', b'\n') == canonical,
                  'source has a non-newline difference from recorded Git blob: ' + relative)
    return {'raw_sha256': checksum, 'git_head': head, 'path': relative,
            'canonical_sha256': hashlib.sha256(canonical).hexdigest(),
            'relation': 'RAW_SHA_AND_CRLF_TO_LF_BYTES_VERIFIED', 'raw_source': str(path),
            'crlf_count': raw.count(b'\r\n'), 'independent_lf_count': raw.count(b'\n') - raw.count(b'\r\n')}


def capture_sources(out, code):
    from scripts.research.halfyear_gate1_run import write_json
    reused = code.get('reused_gate', code)
    files = {**reused['files'], **code.get('driver_files', {})}
    source_root = Path(__file__).resolve().parents[2]
    relations = {}
    for relative, checksum in files.items():
        source = source_root / relative
        relation = verify_source_record(reused['execution_git_head'], relative, checksum, raw_path=source)
        target = out / 'source_snapshot' / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open('xb') as handle:
            handle.write(source.read_bytes())
        study.require(study.sha(target) == checksum, 'source changed during capture: ' + relative)
        relations[relative] = {**relation, 'raw_source': 'source_snapshot/' + relative}
    write_json(out / 'source_identity.json', relations)
    return relations


def required_files(arm, *, gate1=False):
    names = {'plan.json', 'study_plan.json', 'runtime_identity.json', 'comparison.json'}
    names |= {'benchmark_reference.json', 'benchmark_source/000300.SH.parquet'}
    if not gate1:
        names.add('gate1_reference.json')
    for member in ('A', 'A_deg') if gate1 else (arm,):
        names |= {f'{member}/{name}' for name in ('all_snapshots.jsonl', 'run.json', 'nav.jsonl',
            'trades_raw.jsonl', 'orders.jsonl', 'ledger.jsonl', 'result/manifest.json',
            'result/metrics.json', 'result/trades.parquet')}
        if member in ('B', 'C', 'D'):
            names.add(f'{member}/policy_execution_trace.jsonl')
    if gate1:
        names.add('candidate_evidence.jsonl')
    return names


def verify_contract(plan, fold, arm, root, code, identity, *, gate1=False):
    persisted = study.read_json(root / 'study_plan.json')
    study.require(persisted == plan and study.validate_plan(persisted), 'generation study plan differs')
    generation = study.read_json(root / 'plan.json')
    study.require(generation['fold'] == plan['descriptor']['inputs'][fold]['fold'] and
                  generation['study_plan_sha256'] == plan['plan_sha256'], 'generation plan identity differs')
    stage = 'gate1' if gate1 else 'four_arm'
    study.require(generation['stage'] == stage and generation['mode'] == 'execute', 'wrong generation stage/mode')
    node = fold + (':G-A' if gate1 else ':B')
    study.require(root.name == plan['nodes'][node]['generation'], 'unplanned generation')
    args = generation['arguments']
    study.require(args['fold'] == fold and args['generation'] == root.name and args['execute'] is True,
                  'generation arguments differ')
    if gate1:
        study.require(generation['A_deg_policy'] == plan['policies']['A_deg'], 'G-A policy differs')
    else:
        study.require(generation['policies'] == {a: plan['policies'][a] for a in ('B', 'C', 'D')} and
                      args['replay_a'] == (plan['a_mode'] == 'replay'), 'four-arm policy/replay differs')
    reused = code.get('reused_gate', code)
    files = {**reused['files'], **code.get('driver_files', {})}
    study.require(files == plan['descriptor']['execution_files'] and
                  reused['execution_git_dirty'] is False, 'unplanned/dirty execution code')
    relations = {}
    entries = study.read_json(root / 'manifest.json')['files']
    entries = {p.replace('\\', '/'): h for p, h in entries.items()}
    for path, checksum in files.items():
        snapshot = root / 'source_snapshot' / path
        if snapshot.exists():
            study.require(entries.get('source_snapshot/' + path) == checksum, 'raw source snapshot not manifest-bound')
        relations[path] = verify_source_record(reused['execution_git_head'], path, checksum,
                                               raw_path=snapshot if snapshot.exists() else None)
    relation_path = root / 'source_identity.json'
    if relation_path.exists():
        study.require(entries.get('source_identity.json') == study.sha(relation_path), 'source relation metadata not manifest-bound')
        declared = study.read_json(relation_path)
        study.require(set(declared) == set(relations), 'source relation coverage differs')
        for path, relation in relations.items():
            for key in ('raw_sha256', 'git_head', 'path', 'canonical_sha256'):
                study.require(declared[path][key] == relation[key], 'source normalization relation differs: ' + path)
    expected = plan['descriptor']['inputs'][fold]['artifacts']
    actual = {str(Path(k).resolve()).casefold(): v for k, v in identity['hashes'].items()}
    study.require(all(actual.get(str(Path(v['path']).resolve()).casefold()) == v['sha256']
                      for v in expected.values()), 'generation input/config identity differs')
    return relations


def verify_union_source(root, arm, recomputed, *, archive=None):
    relative = f'{arm}/ledger.jsonl'
    expected = (root / relative).resolve(strict=True)
    original_entries = study.read_json(root / 'manifest.json')['files']
    entries = {key.replace('\\', '/'): value for key, value in original_entries.items()}
    study.require(len(entries) == len(original_entries), 'union manifest path alias collision')
    for name in (relative, f'{arm}_union.json'):
        path = (root / name).resolve(strict=True)
        study.require(path.is_relative_to(root.resolve(strict=True)) and path.is_file() and
                      entries.get(name) == study.sha(path), 'union source not manifest-bound: ' + name)
    saved = study.read_json(root / f'{arm}_union.json')
    normalized = []
    for index, record in enumerate((recomputed, saved)):
        study.require(isinstance(record, dict) and isinstance(record.get('ledger'), str) and
                      bool(record['ledger']), 'union ledger source missing/wrong type')
        source = (archive.saved_ledger(root, arm, record['ledger']) if archive is not None and index == 1
                  else Path(record['ledger']))
        study.require(source.is_absolute(), 'union ledger source must be absolute')
        try:
            same_source = source.resolve(strict=True) == expected and source.samefile(expected)
        except (OSError, RuntimeError, ValueError) as exc:
            raise ValueError('union ledger source missing/invalid') from exc
        study.require(same_source, 'union ledger source differs from manifest-bound ledger')
        normalized.append({**record, 'ledger': str(expected)})
    study.require(study.digest(normalized[0]) == study.digest(normalized[1]), 'raw union proof differs')


def verify_raw(root, arm, identity, context, *, runtime, archive=None):
    from backtest_core.io import ResultStore

    from backtest.cnn_adapter.execution_ledger import compare_trade_events
    from scripts.research.four_arm_reports import read_rows
    from scripts.research.halfyear_gate1_run import intent_coverage, summarize_ledger, union_ok
    folder = root / arm
    nav, ledger, orders, trades, snapshots = (read_rows(root, f'{arm}/{name}.jsonl') for name in
        ('nav', 'ledger', 'orders', 'trades_raw', 'all_snapshots'))
    days = sorted(identity['metadata']['per_day_counts'])
    study.require([r['date'] for r in nav] == days and days and trades and snapshots, 'raw NAV/trade coverage missing')
    study.require(sorted({r['trading_date'] for r in ledger}) == context['calendar'], 'raw ledger calendar differs')
    marks = {r['date']: r for r in snapshots}
    study.require(set(context['calendar']) <= set(marks) and
                  all(r['nav'] == marks[r['date']]['nav'] for r in nav), 'NAV differs from account snapshots')
    store = ResultStore(folder / 'result')
    manifest = store.read_manifest(folder / 'result')
    stored = store.read(folder / 'result')
    study.require(bool(stored.account_metrics), 'ResultStore account metrics missing')
    main_metrics = verify_main_economics(root, arm, identity, context, stored=stored)
    run = study.read_json(folder / 'run.json')
    study.require(manifest.config_hash == run['config_hash'] and manifest.data_fingerprint == run['data_fingerprint']
                  and manifest.trades_location == 'result' and manifest.layer == 'account', 'ResultStore identity differs')
    comparison = compare_trade_events(folder / 'trades_raw.jsonl', folder / 'result')
    study.require(comparison.ok and comparison.raw_count > 0, 'raw trade/ResultStore proof failed')
    intents = intent_coverage(ledger, orders, trades, context['calendar'])
    study.require(intents['ok'], 'raw intent provenance failed')
    union = summarize_ledger(folder / 'ledger.jsonl')
    study.require(union_ok(union), 'raw union proof differs')
    verify_union_source(root, arm, union, archive=archive)
    if arm in ('B', 'C', 'D'):
        events = read_rows(root, f'{arm}/policy_execution_trace.jsonl')
        updates = [r['update'] for r in events if r['kind'] == 'execution']
        policies = [r for r in events if r['kind'] == 'policy_update']
        study.require(updates and runtime['on_update_count'] == len(updates) and
                      runtime['delegate_same_instance'] is True and runtime['occupancy_same_instance'] is True and
                      runtime['portfolio_top_n'] == 100 and runtime['policy'] == run['policy'], 'runtime callback proof failed')
        study.require(run['policy_counters']['duplicate_event_count'] == 0 and
                      run['policy_counters']['stale_snapshot_count'] == 0, 'runtime duplicate/stale callbacks')
        keys = ('event_id', 'sequence_no', 'phase', 'trading_date', 'episode_id', 'order_id', 'attempt_id', 'fill_id')
        study.require([[r.get(k) for k in keys] for r in updates] == [[r.get(k) for k in keys] for r in ledger],
                      'trace callbacks differ from execution ledger')
        study.require(len(policies) == len(updates) and
                      [(r['event_id'], r['sequence_no']) for r in policies] ==
                      [(r['event_id'], r['sequence_no']) for r in updates] and
                      policies[-1]['counters'] == run['policy_counters'], 'policy callback/counter trace differs')
    return {'union': union, 'intent_provenance': intents, 'raw_parquet_selfcheck': {
            'ok': True, 'raw_count': comparison.raw_count, 'parquet_count': comparison.parquet_count},
            'coverage_complete': True, 'main_metrics_recomputed': main_metrics}


def verify_main_economics(root, arm, identity, context, *, stored=None):
    """Core 0.1.3 metric_end/anchor semantics: main metrics exclude settlement buffer."""
    import math

    from backtest_core.evaluation import evaluate_account
    from backtest_core.io import ResultStore

    from scripts.research.four_arm_reports import read_rows
    if stored is None:
        stored = ResultStore(root / arm / 'result').read(root / arm / 'result')
    snapshots = read_rows(root, f'{arm}/all_snapshots.jsonl')
    days = sorted(identity['metadata']['per_day_counts'])
    calendar = context['calendar']
    study.require(days and calendar and context['evaluation_end'] == days[-1] and
                  [r['date'] for r in snapshots] == calendar, 'main metric snapshot/calendar coverage differs')
    study.require([d for d in calendar if calendar[0] < d <= days[-1]] == days, 'main metric window differs')
    initial = float(study.SCOPE['initial_capital'])
    study.require(snapshots[0]['nav'] == initial, 'fresh-account anchor differs from initial capital')
    main = [float(r['nav']) for r in snapshots if calendar[0] < r['date'] <= days[-1]]
    trades = read_rows(root, f'{arm}/trades_raw.jsonl')
    amounts = tuple(float(t['amount']) for t in trades
                    if t['execution_time'][:10] <= days[-1] and t['status'] in ('filled', 'partial'))
    # Same numeric vector and filled amounts as runner.py / account_runner metric_end.
    recomputed = evaluate_account([initial, *main], stored.methodology, trade_amounts=amounts)
    run = study.read_json(root / arm / 'run.json')
    for key in ('total_return', 'max_drawdown', 'turnover'):
        for label, values in (('ResultStore main', stored.account_metrics), ('run main', run['account_evaluation'])):
            value = values.get(key)
            if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value):
                raise ValueError(label + ' metric missing/nonfinite: ' + key)
            study.require(math.isclose(value, recomputed[key], rel_tol=1e-12, abs_tol=1e-12),
                          label + ' metric conflicts with raw main NAV/trades: ' + key)
    return {k: recomputed[k] for k in ('total_return', 'max_drawdown', 'turnover')}


def verify_gate1(plan, fold, reference, expected_code, *, archive=None):
    from scripts.research.four_arm_reference import bind_sources, load_reference
    from scripts.research.four_arm_reports import read_rows
    reference_root = (archive.reference_root(reference, fold, 'A', gate1=True) if archive is not None
                      else reference['root'])
    root, files, saved = load_reference(reference_root, reference['manifest_sha256'])
    study.require(required_files('A', gate1=True) <= set(files), 'G-A raw proof files missing')
    study.require(saved['code_identity.json'] == expected_code.get('reused_gate', expected_code), 'G-A execution identity differs')
    identity, code = saved['input_identity.json'], saved['code_identity.json']
    relations = verify_contract(plan, fold, 'A', root, code, identity, gate1=True)
    bind_sources(plan, fold, saved['execution_inputs.json'])
    contexts = saved['execution_context.json']
    study.require(contexts['A'] == contexts['A_deg'], 'G-A context mismatch')
    runtime = saved['runtime_identity.json']['A_deg']
    study.require(runtime['policy'] == plan['policies']['A_deg'] and runtime['on_update_count'] > 0 and
                  runtime['delegate_same_instance'] is True and runtime['occupancy_same_instance'] is True,
                  'G-A runtime/policy proof missing')
    study.require(runtime['on_update_count'] == len(read_rows(root, 'A_deg/ledger.jsonl')), 'G-A callback count differs')
    for arm in ('A', 'A_deg'):
        run = study.read_json(root / arm / 'run.json')
        study.require(run['strategy_factory'] is None if arm == 'A' else
                      run['policy'] == plan['policies']['A_deg'], 'G-A arm identity differs')
        verify_raw(root, arm, identity, contexts[arm], runtime=runtime, archive=archive)
        if arm == 'A_deg':
            counters = run['policy_counters']['strategy_counters']
            study.require(counters['duplicate_event_count'] == 0 and counters['stale_snapshot_count'] == 0,
                          'G-A duplicate/stale callback proof')
    verify_report_totals(root, 'A', saved['A_report.json'], identity, contexts['A'], plan=plan)
    from scripts.research.gate1_compare import (
        compare_intents,
        compare_nav,
        compare_trades,
        load_intent_rows,
        occupied_codes_at_decision,
    )
    study.require(compare_nav(read_rows(root, 'A/nav.jsonl'), read_rows(root, 'A_deg/nav.jsonl'))['ok'] and
                  compare_trades(left_raw=root / 'A/trades_raw.jsonl', right_parquet=root / 'A_deg/result')['ok'] and
                  compare_intents(load_intent_rows(root / 'A/ledger.jsonl'), load_intent_rows(root / 'A_deg/ledger.jsonl'))['ok'],
                  'G-A actual NAV/trade/intent equivalence failed')
    candidates = read_rows(root, 'candidate_evidence.jsonl')
    days = sorted(identity['metadata']['per_day_counts'])
    study.require([r['date'] for r in candidates] == days, 'G-A candidate coverage missing')
    occupied = occupied_codes_at_decision(root / 'A/ledger.jsonl')
    active = 0
    for row in candidates:
        held = occupied.get(row['date'])
        if held is None or sorted(held) != row['occupied']:
            raise ValueError('candidate occupied state differs')
        slots = max(10 - len(held), 0)
        ranking = row['ranking100']
        study.require(len(ranking) == len(set(ranking)) and len(ranking) <= 100, 'candidate ranks invalid')
        small = [c for c in ranking[:10] if c not in held][:slots]
        broad = [c for c in ranking if c not in held][:slots]
        study.require(small == broad and row['slots'] == slots, 'candidate equivalence failed')
        active += bool(slots and small)
    study.require(active > 0, 'G-A candidate evidence vacuous')
    saved['verified_source_relations'] = relations
    return root, files, saved


def write_candidates(path, ledger_path, days, ranking):
    import json

    from scripts.research.gate1_compare import occupied_codes_at_decision
    occupied = occupied_codes_at_decision(ledger_path)
    with path.open('x', encoding='utf-8') as handle:
        for day in days:
            study.require(day in occupied, 'candidate occupied day missing')
            held = occupied[day]
            handle.write(json.dumps({'date': day, 'occupied': sorted(held), 'slots': max(10 - len(held), 0),
                                     'ranking100': list(ranking(day)[:100])}) + '\n')


def verify_report_totals(root, arm, report, identity, context, *, plan=None):
    import math

    from scripts.research.four_arm_benchmark import trusted_benchmark, validate_report_benchmark
    from scripts.research.four_arm_reports import read_rows
    study.require(plan is not None, 'independent study-bound benchmark source/ref required')
    benchmark = trusted_benchmark(plan, identity['metadata']['fold'], root=root)
    validate_report_benchmark(report['benchmark'], benchmark)
    run = study.read_json(root / arm / 'run.json')
    recomputed = verify_main_economics(root, arm, identity, context)
    for key in ('total_return', 'max_drawdown', 'turnover'):
        study.require(report[key] == run['account_evaluation'][key] and study.finite(report[key]) and
                      math.isclose(report[key], recomputed[key], rel_tol=1e-12, abs_tol=1e-12),
                      'report metric conflicts with raw main NAV/trades: ' + key)
    days = sorted(identity['metadata']['per_day_counts'])
    periods = len(days) - 1
    study.require(periods > 0 and report['periods'] == periods and report['annualization_days'] == 242,
                  'report annualization coverage differs')
    annual = (1 + report['total_return']) ** (242 / periods) - 1
    study.require(math.isclose(report['annual'], annual, rel_tol=1e-12, abs_tol=1e-12) and
                  math.isclose(report['excess'], annual - benchmark['annual'], rel_tol=1e-12, abs_tol=1e-12),
                  'report annual/excess differs')
    trades = read_rows(root, f'{arm}/trades_raw.jsonl')
    for segment in ('main', 'buffer'):
        subset = [r for r in trades if (r['execution_time'][:10] <= days[-1]) == (segment == 'main')]
        filled = [r for r in subset if r['shares'] > 0]
        totals = {k: 0.0 for k in ('amount', 'commission', 'stamp_tax', 'transfer_fee', 'slippage_cost')}
        for row in filled:
            for key in totals:
                totals[key] += float(row[key])
        saved = report['costs_' + segment]
        study.require(saved['totals'] == totals and saved['filled_event_count'] == len(filled), 'raw cost totals differ')
    snapshots = {r['date']: r for r in read_rows(root, f'{arm}/all_snapshots.jsonl')}
    for segment, start, stop in (('main', context['calendar'][0], days[-1]),
                                  ('buffer', days[-1], context['calendar'][-1])):
        for key in ('gross_cash_dividends_paid', 'withheld_cash_dividends_paid'):
            study.require(report['dividends'][segment][key] == snapshots[stop][key] - snapshots[start][key],
                          'snapshot dividend totals differ')
    raw_annual = (1 + recomputed['total_return']) ** (242 / periods) - 1
    return {**recomputed, 'annual': raw_annual, 'excess': raw_annual - benchmark['annual'], 'benchmark': benchmark}


def verify_f1_coverage(plan, root, manifest_sha, code):
    """Only the explicit c5 source snapshot; no generic mismatch or AST exclusion waiver."""
    coverage = plan['descriptor']['f1_coverage']
    study.require(coverage is not None and coverage['manifest_sha256'] == manifest_sha and
                  coverage['code_identity_sha256'] == study.sha(root / 'code_identity.json'), 'F1 exact source pin missing')
    reused = code['reused_gate']
    study.require(reused['execution_git_head'] == F1_HEAD and reused['execution_git_dirty'] is False,
                  'F1 snapshot outside reviewed c5 source')
    paths = ['scripts/research/' + p for p in F1_FILES] + ['backtest/cnn_adapter/' + p for p in F1_ADAPTER]
    actual = {**reused['files'], **code['driver_files']}
    study.require(set(actual) == set(paths), 'F1 source coverage set differs')
    relations = {}
    for path in paths:
        relations[path] = verify_source_record(F1_HEAD, path, actual[path])
        if path.startswith('backtest/cnn_adapter/'):
            verify_source_record(F1_HEAD, path, plan['descriptor']['execution_files'][path])
    binding = study.read_json(root / 'gate1_reference.json')
    study.require(binding['status'] == 'BOUND_F1_BAND10_ONLY' and binding['generation'] ==
                  'f1_gate1_exec_6dbdf52_20261113_102527_d439e8c5', 'F1 closed G-A reference differs')
    return relations
