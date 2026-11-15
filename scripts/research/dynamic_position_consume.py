"""纯产物消费；不导入动态策略、不调用账户，不要求producer与旧A同H。"""
from __future__ import annotations

import argparse
import json
import math
from datetime import date
from pathlib import Path
from types import SimpleNamespace

from scripts.research import dynamic_position_study as study
from scripts.research.dynamic_account_checks import bridge_snapshots, check_intent_sources, check_raw_fill_identity
from scripts.research.dynamic_evidence_contracts import approved_manifest, bind_source_payload, producer_owner

SCOPES = ('scope_row_post_state', 'scope_all_states_pre_post', 'scope_daily_decision')
REQUIRED = {'account_returned.json', 'all_snapshots.jsonl', 'order_results.jsonl', 'nav_main.jsonl',
    'nav_buffer.jsonl', 'context.json', 'resolved_costs.jsonl', 'trades_raw.jsonl', 'ledger.jsonl',
    'decisions.jsonl', 'targets.jsonl', 'union.json', 'input_identity.json', 'run.json',
    'benchmark_main.json', 'benchmark_buffer.json', 'prepared.json', 'plan.json', 'producer_checks.json',
    'consumer_status.json', 'owner_template.json', 'benchmark_source.parquet', 'observed_A_comparison.json',
    'states.json', 'actions.json', 'actions_history.json', 'context_seal.json', 'benchmark_curve.json',
    'result/manifest.json', 'result/metrics.json', 'result/trades.parquet'}


def rows(path):
    with path.open(encoding='utf-8') as handle:
        return [json.loads(line) for line in handle if line.strip()]


def close(actual, expected, label):
    study.require(type(actual) in (int, float) and type(expected) in (int, float) and
                  math.isfinite(actual) and math.isfinite(expected) and
                  math.isclose(actual, expected, rel_tol=1e-9, abs_tol=1e-6), label)


def attributes(value):
    if isinstance(value, dict):
        return SimpleNamespace(**{key: attributes(item) for key, item in value.items()})
    if isinstance(value, list):
        return [attributes(item) for item in value]
    return value


def check_snapshots(snapshots, calendar):
    study.require([row['date'] for row in snapshots] == calendar, 'snapshot date coverage differs')
    for row in snapshots:
        study.require(all(type(row[key]) in (int, float) and math.isfinite(row[key]) and row[key] >= 0 for key in
            ('cash', 'available_cash', 'receivables_value', 'gross_receivables_value', 'withholding_payable_value',
             'gross_cash_dividends_paid', 'withheld_cash_dividends_paid', 'nav')), 'invalid real asset/cash counter')
        study.require(row['withheld_cash_dividends_paid'] <= row['gross_cash_dividends_paid'], 'invalid dividend counters')
        close(row['gross_receivables_value'], row['receivables_value'] + row['withholding_payable_value'],
              'receivable accounts differ')
        values = [row['cash'], row['receivables_value']]
        study.require(0 <= row['available_cash'] <= row['cash'], 'available cash invalid')
        for position in row['positions'].values():
            if position['market_value'] is not None:
                close(position['market_value'], position['shares'] * position['price'], 'position market value differs')
                values.append(position['market_value'])
        for item in row['unlisted_entitlements'].values():
            close(item['market_value'], item['shares'] * item['price'], 'unlisted entitlement market value differs')
            values.append(item['market_value'])
        close(row['nav'], sum(values), 'NAV cash+receivables+position+unlisted reconciliation failed')


def check_manifest(root, expected_sha):
    study.require(study.sha(root / 'manifest.json') == expected_sha, 'producer manifest SHA differs')
    manifest = study.read(root / 'manifest.json')
    study.require(manifest['schema'] == 'dynamic_account_artifacts_v1', 'unknown artifact schema')
    files = manifest['files']
    study.require(REQUIRED.issubset(files) and set(manifest['required']) == REQUIRED, 'required artifact omitted')
    actual = {path.relative_to(root).as_posix() for path in root.rglob('*') if path.is_file()}
    study.require(actual == set(files) | {'manifest.json'}, 'unsealed/missing artifact or technical failure')
    for name, witness in files.items():
        path = (root / name).resolve(strict=True)
        study.require(path.is_relative_to(root.resolve()) and path.is_file(), 'artifact path escape')
        study.require(study.sha(path) == witness['sha256'] and path.stat().st_size == witness['bytes'], 'changed artifact: ' + name)
    study.require(study.digest(files) == manifest['payload_sha256'], 'manifest payload identity differs')
    return manifest


def check_owner(owner_ref, root, manifest_sha, plan, node):
    return producer_owner(owner_ref, root, manifest_sha, plan, node)


def generic_module(name, relative):
    """只加载指定通用源码，避免包门面间接导入runner/策略。"""
    import importlib.util
    import sys

    path = Path(__file__).resolve().parents[2] / relative
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise study.InputBlocked('generic evidence module unavailable')
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def check_fees(root, context):
    from backtest_core.contracts.config import CostConfig
    from backtest_core.contracts.enums import Side

    historical = generic_module('_dynamic_generic_historical_costs', 'backtest/cnn_adapter/historical_costs.py')
    commission = CostConfig(**context['resolved']['commission'])
    resolved = {(row['date'], row['code']): row['config'] for row in rows(root / 'resolved_costs.jsonl')}
    seen = set()
    for trade in rows(root / 'trades_raw.jsonl'):
        key = (trade['execution_time'][:10], trade['instrument_id'])
        config = historical.resolve_historical_costs(execution_date=date.fromisoformat(key[0]),
            market=historical.infer_market(key[1]), commission=commission)
        study.require(resolved[key] == config.model_dump(mode='json'), 'resolved historical cost/slippage model differs')
        seen.add(key)
        if trade['status'] in ('filled', 'forced_exit'):
            expected = historical.calculate_historical_costs(execution_date=date.fromisoformat(key[0]),
                market=historical.infer_market(key[1]), side=Side(trade['side']), amount=trade['amount'], commission=commission)
            for name, value in zip(('commission', 'stamp_tax', 'transfer_fee'), expected, strict=True):
                close(trade[name], value, 'execution fee mismatch: ' + name)
            close(trade['amount'], trade['shares'] * trade['execution_price'], 'trade amount mismatch')
    study.require(set(resolved) == seen, 'missing/extra resolved cost identity')


def consume(root, manifest_sha, owner_ref, *, verify_certified_content=False):
    import subprocess

    import backtest_core

    manifest = check_manifest(root, manifest_sha)
    plan = study.validate_plan(study.read(root / 'plan.json'))
    approval_ref = plan['descriptor']['consumer_approval']
    approval = approved_manifest(approval_ref, 'consumer')
    repo = Path(__file__).resolve().parents[2]
    study.require(not subprocess.check_output(['git', 'status', '--porcelain'], cwd=repo).strip(), 'consumer tree is dirty')
    study.require(subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=repo, text=True).strip() == approval['H'],
                  'consumer H is not the independently approved frozen H')
    for name in approval['sources']:
        bind_source_payload(approval, name, repo / name)
    consumer_sources = {name: study.sha(repo / name) for name in approval['sources']}
    core_root = study.module_path(backtest_core).resolve().parent
    core_sources = {path.relative_to(core_root).as_posix(): study.sha(path) for path in core_root.rglob('*.py')}
    study.require(backtest_core.__version__ == '0.1.3' and core_sources ==
                  {name: value['sha256'] for name, value in plan['descriptor']['environment']['core_sources'].items()},
                  'consumer installed core differs from unchanged producer core')
    node = manifest['node']
    spec = study.read(root / 'prepared.json')
    study.validate_prepared(spec, plan, node)
    study.require(study.digest(spec) == study.digest(study.read(study.checked(plan['nodes'][node]['prepared']))),
                  'actual prepared input differs from plan')
    study.require(manifest['producer_H'] == plan['descriptor']['execution_H'], 'producer H differs')
    owner = check_owner(owner_ref, root, manifest_sha, plan, node)
    inherited = study.check_source_inheritance(spec['inheritance'], spec['raw_market_path'], spec['raw_codes'])
    recorded = study.read(root / 'input_identity.json')
    for key in ('states', 'actions', 'actions_history', 'context_seal', 'benchmark_curve'):
        study.require(study.sha(root / (key + '.json')) == spec[key]['sha256'], 'actual exported input bytes differ: ' + key)
    study.require(recorded['inheritance'] == {key: value for key, value in inherited.items() if key != 'files'},
                  'actual provider mapping differs from producer identity')
    context = study.read(root / 'context.json')
    study.require(json.loads(context['strategy_config_identity']) == plan['nodes'][node]['policy_identity'],
                  'resolved policy identity differs from frozen plan')
    study.require(context['main_dates'] == spec['main_dates'] and context['execution_calendar'] == spec['execution_calendar'],
                  'exported context calendar differs')
    with study.inherited_read_locks(inherited):
        if verify_certified_content:
            for witness in inherited['files'].values():
                if witness['exists']:
                    study.require(study.sha(witness['access_path']) == witness['sha256'], 'final actual input content mismatch')
        study.verify_training_inventory(plan, spec)
        study.validate_training(spec, verify_large=False)
        study.verify_context(spec)
        financial = consume_account_artifacts(root, spec)
    study.require(consumer_sources == {name: study.sha(repo / name) for name in consumer_sources},
                  'consumer source changed during verification')
    return {'schema': 'dynamic_consumption_report_v1', 'artifact_status': 'PASS', 'node': node,
        'artifact_root': str(root.resolve()), 'consumer_approval': approval_ref,
        'consumer_sources': consumer_sources,
        'consumer_installed_core': {'version': backtest_core.__version__, 'origin': str(core_root), 'sources': core_sources},
        'plan_sha256': plan['plan_sha256'], 'producer_H': manifest['producer_H'], 'producer_exit_code': owner['child_exit_code'],
        'manifest_sha256': manifest_sha, 'owner_reference': owner_ref, **financial,
        'final_source_content_proof': verify_certified_content, 'formal_actual': False,
        'certification_sha256': spec['inheritance'].get('certification', {}).get('sha256'),
        'comparison_kind': 'OBSERVED_POLICY_COMPARISON', 'same_H_with_old_A_required': False}


def check_trace(root, spec, ledger):
    trace = rows(root / 'decisions.jsonl')
    feedback = [row for row in trace if row['kind'] == 'feedback']
    keys = ('event_id', 'sequence_no', 'phase', 'order_id', 'fill_id')
    study.require([[row.get(key) for key in keys] for row in feedback] ==
                  [[row.get(key) for key in keys] for row in ledger], 'actual observer feedback differs from ledger')
    check_intent_sources(trace, rows(root / 'order_results.jsonl'), ledger)
    calendar = spec['calendar']
    for row in trace:
        if row['kind'] != 'decision':
            continue
        day = row['day']
        index = calendar.index(day)
        expected = calendar[index - 20:index]
        for value in row['source_cutoffs'].values():
            study.require(value['required_trend_dates'] == expected and value['requested_end'] == day and
                          value['trend_end'] == expected[-1] and
                          value['fresh_quote_day'] in (None, day), 'declared causal input cutoff differs')


def consume_account_artifacts(root, spec):
    """已核身份后的有限产物消费；真实入口与tiny artifact正例共用。"""
    snapshots = rows(root / 'all_snapshots.jsonl')
    check_snapshots(snapshots, spec['execution_calendar'])
    evidence = generic_module('_dynamic_generic_execution_ledger', 'backtest/cnn_adapter/execution_ledger.py')
    orders = attributes(rows(root / 'order_results.jsonl'))
    study.require(evidence.verify_ledger(root / 'ledger.jsonl', orders).ok, 'order/ledger mismatch')
    study.require(evidence.compare_trade_events(root / 'trades_raw.jsonl', root / 'result').ok, 'trade multiset mismatch')
    ledger = evidence.load_ledger(root / 'ledger.jsonl')
    bridge = bridge_snapshots(snapshots, ledger)
    raw_join = check_raw_fill_identity(rows(root / 'trades_raw.jsonl'), ledger)
    check_trace(root, spec, ledger)
    from scripts.research.c3_union_from_ledger import summarize_ledger

    union = summarize_ledger(root / 'ledger.jsonl')
    saved_union = study.read(root / 'union.json')
    study.require({key: value for key, value in union.items() if key != 'ledger'} ==
                  {key: value for key, value in saved_union.items() if key != 'ledger'}, 'exported union statistics differ')
    study.require(union['validity'] == 'ok' and all(union[key]['n_states'] > 0 and
        union[key]['peak_union'] <= 10 and union[key]['n_union_gt_max_holdings'] == 0 for key in SCOPES), 'cap10 evidence failed')
    study.require(set(spec['execution_calendar'][1:]).issubset({row['trading_date'] for row in ledger}), 'ledger misses execution days')
    check_fees(root, study.read(root / 'context.json'))
    economics = check_nav(root, spec, snapshots)
    comparison_status = check_old_A(root, spec, study.read(root / 'context.json'))
    return {**economics, 'old_A_comparison_status': comparison_status,
            'snapshot_ledger_bridge': bridge, 'raw_fill_identity_join': raw_join}


def check_old_A(root, spec, context):
    saved = study.read(root / 'observed_A_comparison.json')
    days = set(spec['execution_calendar'])
    execution_states = sorted((row for row in study.read(root / 'states.json') if row['trading_date'] in days),
                              key=lambda row: (row['trading_date'], row['instrument_id']))
    actual = {'predictions_sha256': spec['artifacts']['predictions']['sha256'],
        'raw_registry_sha256': spec['inheritance']['registry']['sha256'],
        'windows': spec['windows'], 'execution_calendar': spec['execution_calendar'],
        'states_execution_sha256': study.digest(execution_states),
        'actions_sha256': study.digest(study.read(root / 'actions.json')),
        'cost_model': context['resolved']['commission'], 'tax_policy': context['resolved']['tax_policy'],
        'execution': context['resolved']['execution'], 'valuation': 'RAW_MARK_NET_RECEIVABLES_UNLISTED',
        'benchmark_source_sha256': study.HS300_SHA,
        'benchmark_curve_sha256': study.read(root / 'benchmark_main.json')['curve_sha256'], 'core_version': '0.1.3'}
    study.require(saved['shared_execution_identity'] == actual and saved['dynamic_H'] == context['execution_H'],
                  'reported old A comparison does not match actual dynamic inputs')
    if not spec.get('observed_A'):
        study.require(saved['comparison_ready'] is False, 'old A comparison claimed without evidence')
        return 'OLD_A_IDENTITY_NOT_PROVIDED'
    old = study.read(study.checked(spec['observed_A']))
    study.require(old['schema'] == 'dynamic_observed_A_identity_v1' and old['evidence'], 'old A evidence missing')
    study.require(old['producer_H'] == study.OLD_A_H[spec['fold']], 'old A H differs')
    for value in old['evidence'].values():
        study.checked(value)
    from scripts.research.dynamic_evidence_contracts import old_a_audit

    old_a_audit(old)
    changes = [key for key in sorted(set(actual) | set(old['shared_execution_identity']))
               if actual.get(key) != old['shared_execution_identity'].get(key)]
    study.require(saved['changed_fields'] == changes and saved['comparison_ready'] == (not changes), 'comparison difference omitted')
    return 'EXTRA_CONTEXT_CHANGES' if changes else 'MATCHED'


def check_nav(root, spec, snapshots):
    import pyarrow.parquet as pq
    from backtest_core.evaluation import evaluate_account
    from backtest_core.io import ResultStore

    study.require(study.sha(root / 'benchmark_source.parquet') == study.HS300_SHA, 'actual benchmark source differs')
    curve = {}
    for batch in pq.ParquetFile(root / 'benchmark_source.parquet').iter_batches(columns=['kline_time', 'close']):
        for row in batch.to_pylist():
            day = str(row['kline_time'])[:10]
            study.require(day not in curve and row['close'] > 0 and math.isfinite(row['close']), 'benchmark close invalid')
            curve[day] = row['close']
    by_day = {row['date']: row for row in snapshots}
    study.verify_benchmark_calendar(spec, curve)
    end = spec['main_dates'][-1]
    buffer_days = [end, *[day for day in spec['execution_calendar'] if day > end]]
    run = study.read(root / 'run.json')
    store = ResultStore(root / 'result')
    stored = store.read(root / 'result')
    store_manifest = store.read_manifest(root / 'result')
    study.require(store_manifest.config_hash == run['config_hash'] and store_manifest.data_fingerprint == run['data_fingerprint']
                  and store_manifest.layer == 'account' and store_manifest.trades_location == 'result', 'ResultStore identity differs')
    trades = rows(root / 'trades_raw.jsonl')
    amounts = tuple(row['amount'] for row in trades if row['execution_time'][:10] <= end and
                    row['status'] in ('filled', 'forced_exit'))
    computed = evaluate_account([snapshots[0]['nav'], *[by_day[day]['nav'] for day in spec['main_dates']]],
                                stored.methodology, trade_amounts=amounts)
    for key, value in computed.items():
        close(stored.account_metrics[key], value, 'ResultStore main metric differs: ' + key)
        close(run['core_main_metrics'][key], value, 'core main metric differs: ' + key)
    for label, days, initial in (('main', spec['main_dates'], snapshots[0]['nav']), ('buffer', buffer_days, by_day[end]['nav'])):
        nav = rows(root / ('nav_' + label + '.jsonl'))
        study.require(nav == [{'date': day, 'nav': by_day[day]['nav']} for day in days], 'exported NAV differs from actual snapshots')
        benchmark = study.read(root / ('benchmark_' + label + '.json'))
        selected = [{'date': day, 'close': float(curve[day])} for day in days]
        study.require(benchmark['curve'] == selected and benchmark['curve_sha256'] == study.digest(selected), 'benchmark curve differs')
        index_total = curve[days[-1]] / curve[days[0]] - 1
        index_annual = (1 + index_total) ** (242 / (len(days) - 1)) - 1
        close(benchmark['annual'], index_annual, 'HS300 annualization differs')
        close(benchmark['cumulative'], index_total, 'HS300 cumulative differs')
        total = by_day[days[-1]]['nav'] / initial - 1
        periods = len(days) - 1
        annual = (1 + total) ** (242 / periods) - 1
        close(run[label + '_metrics']['total_return'], total, 'account total return differs')
        close(run[label + '_metrics']['annual'], annual, 'account annualization differs')
        if label == 'main':
            close(run['core_main_metrics']['total_return'], total, 'main total differs from unchanged core convention')
            close(run['main_metrics']['excess'], annual - index_annual, 'main excess differs')
            economic = 'PASS' if annual >= 0 and annual > index_annual else 'FAIL'
    study.require(run['evaluation_assets'] == by_day[end] and run['true_post_buffer_assets'] == snapshots[-1],
                  'end assets exclude/change real receivables or unlisted rights')
    for label, begin, stop in (('main', snapshots[0], by_day[end]), ('buffer', by_day[end], snapshots[-1])):
        for key in ('gross_cash_dividends_paid', 'withheld_cash_dividends_paid'):
            close(run['dividends'][label][key], stop[key] - begin[key], 'segment dividend counter differs')
    study.require(run['economic_status'] == economic, 'economic result differs from independent recomputation')
    return {'economic_status': economic, 'main_metrics': run['main_metrics'], 'buffer_metrics': run['buffer_metrics']}


def owned_consume(args):
    from scripts.research.dynamic_context_prepare import owned_process, reference
    from scripts.research.dynamic_evidence_contracts import seal_receipt
    from scripts.research.dynamic_position_artifacts import write

    plan = study.validate_plan(study.read(args.root / 'plan.json'))
    approval = approved_manifest(plan['descriptor']['consumer_approval'], 'consumer')
    study.require(args.reviewed_consumer_sha == approval['H'], 'owned consumer approval/H differs')
    command = [*approval['entry']['argv_prefix'], '--root', str(args.root.resolve()), '--manifest-sha', args.manifest_sha,
        '--owner-ref', str(args.owner_ref.resolve()), '--reviewed-consumer-sha', approval['H'], '--out', str(args.out.resolve())]
    if args.verify_certified_content:
        command.append('--verify-certified-content')
    owner = owned_process(command, approval.get('git_repo', Path(__file__).resolve().parents[2]),
                          args.out.with_suffix('.stdout'), args.out.with_suffix('.stderr'))
    if owner['child_exit_code'] != 0:
        write(args.out.with_suffix('.failed_owner.json'), owner)
        return owner['child_exit_code']
    report_ref = reference(args.out)
    report = study.read(args.out)
    owner.update({'schema': 'dynamic_owned_consumer_exit_v1', 'consumer_H': approval['H'], 'report_reference': report_ref,
                  'node': report['node'], 'plan_sha256': report['plan_sha256'], 'manifest_sha256': report['manifest_sha256']})
    owner_path = args.out.with_suffix('.owner.json')
    write(owner_path, owner)
    receipt_ref = seal_receipt(plan, report_ref, reference(owner_path), args.out.with_suffix('.receipt.json'))
    print(json.dumps({'receipt_reference': receipt_ref, 'child_exit_code': owner['child_exit_code']}))
    return 0


def main(argv=None):
    import subprocess
    import sys

    arguments = list(sys.argv[1:] if argv is None else argv)
    if '--recompute-old-a' in arguments:
        from scripts.research.dynamic_old_a import main as old_a_main

        return old_a_main(arguments)

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--manifest-sha', required=True)
    parser.add_argument('--owner-ref', type=Path, required=True)
    parser.add_argument('--reviewed-consumer-sha', required=True, help='independent reviewed consumer H; may differ from producer H')
    parser.add_argument('--out', type=Path, required=True, help='immutable report; real caller subsequently seals owned receipt')
    parser.add_argument('--verify-certified-content', action='store_true', help='large local IO; final source proof window required')
    parser.add_argument('--owned', action='store_true', help='own the actual consumer child and seal receipt after successful exit')
    args = parser.parse_args(arguments)
    if args.owned:
        return owned_consume(args)
    repo = Path(__file__).resolve().parents[2]
    study.require(subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=repo, text=True).strip() == args.reviewed_consumer_sha,
                  'consumer must run its independently reviewed frozen H')
    study.require(not args.out.resolve().is_relative_to(args.root.resolve()), 'consumer must not mutate producer artifacts')
    report = consume(args.root, args.manifest_sha, study.read(args.owner_ref),
                     verify_certified_content=args.verify_certified_content)
    report['consumer_H'] = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=repo, text=True).strip()
    study.require(report['consumer_H'] == args.reviewed_consumer_sha, 'consumer H changed during verification')
    report['consumer_source_sha256'] = study.sha(Path(__file__))
    report['output_report_path'] = str(args.out.resolve())
    with args.out.open('x', encoding='utf-8') as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
