"""Synthetic persisted artifacts only; creates no account runner or market connection."""
import json
from datetime import UTC, datetime, timedelta

from scripts.research import four_arm_study as study
from tests.unit.scripts.test_four_arm_study import descriptor, valid_report


def put(root, name, value, *, lines=False):
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as handle:
        if lines:
            for row in value:
                handle.write(json.dumps(row) + '\n')
        else:
            json.dump(value, handle)


def seal(root):
    put(root, 'manifest.json', {'files': {str(p.relative_to(root)): study.sha(p)
        for p in root.rglob('*') if p.is_file() and p != root / 'manifest.json'}})
    return {'root': str(root), 'manifest_sha256': study.sha(root / 'manifest.json')}


def bind_index_snapshot(source, base, rows):
    import pyarrow as pa
    import pyarrow.parquet as pq
    original = base / 'index_source/000300.SH.parquet'
    snapshot = base / 'index_frozen/000300.SH.parquet'
    original.parent.mkdir()
    snapshot.parent.mkdir()
    pq.write_table(pa.Table.from_pylist([{'kline_time': datetime.fromisoformat(day), 'close': close}
                                       for day, close in rows]), original)
    with original.open('rb') as reader, snapshot.open('xb') as writer:
        writer.write(reader.read())
    old = source['benchmark']['source_path']
    shared = source['source_identity']
    del shared['files'][old]
    shared['files'][str(original)] = {'exists': True, 'sha256': study.sha(original)}
    for fold, paths in shared['fold_files'].items():
        shared['fold_files'][fold] = sorted([p for p in paths if p != old] + [str(original)])
    source['benchmark'] = {'symbol': '000300.SH', 'source_path': str(original),
        'source_sha256': study.sha(original), 'snapshot_path': str(snapshot), 'snapshot_sha256': study.sha(snapshot)}


def build_arm(root, arm, context, days, *, main_navs=None, buffer_navs=None, benchmark=None):
    from backtest_core.contracts import EventStatus, Side, TradeEvent
    from backtest_core.contracts.result import EvaluationResult, MetricMethodology
    from backtest_core.evaluation import evaluate_account
    from backtest_core.io import ResultStore, RunManifest

    from backtest.cnn_adapter.execution_ledger import raw_trade_record
    from scripts.research.c3_union_from_ledger import summarize_ledger
    if benchmark is None:
        raise ValueError('fixture requires an independent bound benchmark')
    execution = datetime.fromisoformat(days[0]).replace(hour=9, tzinfo=UTC)
    trade = TradeEvent(execution - timedelta(days=1), execution, 'AAA', Side.BUY,
        100, 1.0, 1.0, 100.0, 5.0, 0.0, .01, 0.0, .1, EventStatus.FILLED, None)
    raw = {**raw_trade_record(trade), 'order_id': 'order', 'fill_id': 'fill', 'sequence_no': 11}
    state = {'positions': {}, 'locked': {}, 'unlisted_entitlements': {}}
    rows = [{'trading_date': d, 'sequence_no': i, 'phase': 'snapshot', 'pre_state': state,
             'post_state': state} for i, d in enumerate(context['calendar'], 1)]
    sub = {'trading_date': days[0], 'sequence_no': 10, 'phase': 'submitted', 'order_id': 'order',
           'pre_state': state, 'post_state': state, 'active_orders': {'order': {'instrument_id': 'AAA', 'side': 'buy'}}}
    rows += [sub, {**sub, 'phase': 'fill', 'sequence_no': 11, 'fill_id': 'fill', 'trade': raw},
             {**sub, 'phase': 'terminal', 'sequence_no': 12, 'status': 'filled'}]
    for row in rows:
        row['event_id'] = 'event_' + str(row['sequence_no'])
    main_navs = [1_000_000.] * len(days) if main_navs is None else list(main_navs)
    buffer_navs = [1_000_000.] * (len(context['calendar']) - len(days) - 1) if buffer_navs is None else list(buffer_navs)
    values = dict(zip(context['calendar'], [1_000_000., *main_navs, *buffer_navs], strict=True))
    snapshots = [{'date': d, 'nav': values[d], 'gross_cash_dividends_paid': 0.,
                  'withheld_cash_dividends_paid': 0.} for d in context['calendar']]
    put(root, f'{arm}/nav.jsonl', [{'date': d, 'nav': values[d]} for d in days], lines=True)
    put(root, f'{arm}/ledger.jsonl', rows, lines=True)
    put(root, f'{arm}/trades_raw.jsonl', [raw], lines=True)
    put(root, f'{arm}/orders.jsonl', [{'order_id': 'order', 'instrument_id': 'AAA', 'side': 'buy',
                                    'filled_shares': 100, 'status': 'filled'}], lines=True)
    put(root, f'{arm}/all_snapshots.jsonl', snapshots, lines=True)
    method = MetricMethodology()
    metrics = evaluate_account([1_000_000., *main_navs], method, trade_amounts=(trade.amount,))
    result = EvaluationResult('1.3', 'fixture', 'fixture', 'run', 'model', {}, {}, metrics, method,
                              (trade,), (), {}, {'trades_location': 'result'})
    manifest = RunManifest('1.3', 'fixture', 'fixture', 'run', 'model', arm, 'fixture', method, execution)
    ResultStore(root / arm / 'result').write(result, manifest)
    counters = {'duplicate_event_count': 0, 'stale_snapshot_count': 0}
    put(root, f'{arm}/run.json', {'arm': arm, 'strategy_factory': None if arm == 'A' else 'batched',
        'policy': None if arm == 'A' else study.policy(arm), 'config_hash': arm,
        'account_evaluation': metrics, 'data_fingerprint': 'fixture',
        'policy_counters': {'strategy_counters': counters} if arm == 'A_deg' else counters})
    union = summarize_ledger(root / arm / 'ledger.jsonl')
    put(root, f'{arm}_union.json', union)
    annual = (1 + metrics['total_return']) ** (242 / (len(days) - 1)) - 1
    report = {**valid_report(), **metrics, 'arm': arm, 'data_fingerprint': 'fixture',
              'annual': annual, 'excess': annual - benchmark['annual'], 'benchmark': benchmark,
              'periods': len(days) - 1, 'annualization_days': 242}
    report['costs_main'] = {'filled_event_count': 1, 'totals': {k: raw[k] for k in
        ('amount', 'commission', 'stamp_tax', 'transfer_fee', 'slippage_cost')}}
    report['costs_buffer']['filled_event_count'] = 0
    put(root, f'{arm}_report.json', report)
    runtime = {'policy': None if arm == 'A' else study.policy(arm), 'on_update_count': len(rows),
        'delegate_same_instance': True, 'occupancy_same_instance': True, 'portfolio_top_n': 100}
    if arm in ('B', 'C', 'D'):
        events = []
        for row in rows:
            events += [{'kind': 'policy_update', 'event_id': row['event_id'], 'sequence_no': row['sequence_no'],
                        'counters': counters}, {'kind': 'execution', 'update': row}]
        put(root, f'{arm}/policy_execution_trace.jsonl', events, lines=True)
    return runtime


def complete_generations(base, *, main_navs=None, buffer_navs=None, main_days=None, buffer_days=None, index_rows=None):
    from scripts.research.four_arm_benchmark import capture_benchmark, trusted_benchmark
    source = descriptor()
    fold = 'F2'
    days = ['2021-04-01', '2021-04-02'] if main_days is None else main_days
    buffer_days = ['2021-04-05', '2021-04-06', '2021-04-07'] if buffer_days is None else buffer_days
    rows = [(days[0], 100.), (days[-1], 100 * .9 ** ((len(days)-1)/242))] if index_rows is None else index_rows
    bind_index_snapshot(source, base, rows)
    plan = study.make_plan(source)
    benchmark = trusted_benchmark(plan, fold)
    context = {'calendar': ['2021-03-31', *days, *buffer_days],
               'period_id': fold, 'evaluation_end': days[-1]}
    entry = source['inputs'][fold]
    identity = {'metadata': {'fold': fold, 'per_day_counts': {d: 1 for d in days}},
                'hashes': {v['path']: v['sha256'] for v in entry['artifacts'].values()}}
    code = {'execution_git_head': 'a'*40, 'execution_git_dirty': False, 'files': source['execution_files'],
            'core_installed_sources': source['core']['sources'], 'core_wheels': source['core']['wheels'],
            'dependency_versions': source['core']['dependencies']}
    workset = {'codes': ['AAA'], 'files': source['source_identity']['files']}
    ga = base / plan['nodes']['F2:G-A']['generation']
    four = base / plan['nodes']['F2:B']['generation']
    ga.mkdir()
    four.mkdir()
    for root, stage in ((ga, 'gate1'), (four, 'four_arm')):
        capture_benchmark(plan, root)
        put(root, 'study_plan.json', plan)
        put(root, 'input_identity.json', identity)
        put(root, 'code_identity.json', code)
        put(root, 'execution_inputs.json', workset)
        put(root, 'plan.json', {'stage': stage, 'mode': 'execute', 'fold': entry['fold'],
            'study_plan_sha256': plan['plan_sha256'], 'A_deg_policy': study.policy('A_deg'),
            'policies': {a: study.policy(a) for a in ('B', 'C', 'D')},
            'arguments': {'fold': fold, 'generation': root.name, 'execute': True, 'replay_a': False}})
        put(root, 'verdict.json', {'verdict': 'PASS', 'completion': 'COMPLETE',
            'runtime_identity_ok': True, 'comparison_ok': True})
        put(root, 'comparison.json', {'ok': True})
    deg = build_arm(ga, 'A_deg', context, days, main_navs=main_navs, buffer_navs=buffer_navs, benchmark=benchmark)
    build_arm(ga, 'A', context, days, main_navs=main_navs, buffer_navs=buffer_navs, benchmark=benchmark)
    put(ga, 'runtime_identity.json', {'identity_ok': True, 'A_deg': deg})
    put(ga, 'execution_context.json', {'A': context, 'A_deg': context})
    put(ga, 'candidate_evidence.jsonl', [{'date': d, 'occupied': [], 'slots': 10,
                                       'ranking100': ['AAA', 'BBB']} for d in days], lines=True)
    ga_ref = seal(ga)
    runtime = build_arm(four, 'B', context, days, main_navs=main_navs, buffer_navs=buffer_navs, benchmark=benchmark)
    put(four, 'runtime_identity.json', {'B': runtime})
    put(four, 'execution_context.json', {'A': context, 'B': context})
    put(four, 'gate1_reference.json', {**ga_ref, 'fold': fold, 'plan_sha256': plan['plan_sha256']})
    four_ref = seal(four)
    return plan, ga_ref, four_ref
