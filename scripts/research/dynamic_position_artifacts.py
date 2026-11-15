"""动态账户证据schema；快照直接来自core，不能从ledger摘要补造NAV。"""
from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import fields, is_dataclass
from datetime import UTC, date, datetime
from enum import Enum
from pathlib import Path
from typing import TypedDict, cast

from scripts.research.dynamic_position_study import benchmark_window, digest, require, sha

SCHEMA = 'dynamic_account_artifacts_v1'


class SnapshotPayload(TypedDict):
    date: str
    cash: float
    positions: dict[str, object]
    nav: float
    receivables_value: float
    unlisted_entitlements: dict[str, object]
    available_cash: float
    gross_receivables_value: float
    withholding_payable_value: float
    gross_cash_dividends_paid: float
    withheld_cash_dividends_paid: float


REQUIRED = ('account_returned.json', 'all_snapshots.jsonl', 'order_results.jsonl', 'nav_main.jsonl',
    'nav_buffer.jsonl', 'context.json', 'resolved_costs.jsonl', 'trades_raw.jsonl', 'ledger.jsonl',
    'decisions.jsonl', 'targets.jsonl', 'union.json', 'input_identity.json', 'run.json',
    'benchmark_main.json', 'benchmark_buffer.json', 'prepared.json', 'plan.json', 'producer_checks.json',
    'consumer_status.json', 'owner_template.json', 'benchmark_source.parquet', 'observed_A_comparison.json',
    'states.json', 'actions.json', 'actions_history.json', 'context_seal.json', 'benchmark_curve.json',
    'result/manifest.json', 'result/metrics.json', 'result/trades.parquet')


def json_value(value):
    if is_dataclass(value):
        return {item.name: json_value(getattr(value, item.name)) for item in fields(value)}
    if isinstance(value, Mapping):
        return {str(key): json_value(item) for key, item in value.items()}
    if isinstance(value, Enum):
        return json_value(value.value)
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    if isinstance(value, (list, tuple)):
        return [json_value(item) for item in value]
    if isinstance(value, (set, frozenset)):
        return sorted(json_value(item) for item in value)
    return value


def write(path, value):
    import json

    with Path(path).open('x', encoding='utf-8') as handle:
        json.dump(json_value(value), handle, sort_keys=True, indent=2, allow_nan=False)


def write_rows(path, rows):
    import json

    with Path(path).open('x', encoding='utf-8') as handle:
        for row in rows:
            handle.write(json.dumps(json_value(row), sort_keys=True, allow_nan=False) + '\n')


def capture_return(out, outcome):
    """账户函数返回后第一步；后续写库失败也保留原始完整资产/订单。"""
    write_rows(out / 'all_snapshots.jsonl', outcome.result.account_snapshots)
    write_rows(out / 'order_results.jsonl', outcome.result.order_results)
    write(out / 'account_returned.json', {'schema': SCHEMA, 'status': 'ACCOUNT_FUNCTION_RETURNED',
        'observed_utc': datetime.now(UTC), 'process_exit_code': None, 'independent_audit': 'NOT_RUN',
        'note': 'function return is not process exit or audit pass'})


def nav_metrics(rows, initial, *, research_main=False):
    require(len(rows) >= 2 and initial > 0, 'NAV segment coverage/initial capital')
    total = rows[-1]['nav'] / initial - 1
    periods = len(rows) - 1
    return {'total_return': total, 'annual': (1 + total) ** (242 / periods) - 1,
            'n_days': len(rows), 'n_periods': periods, 'annualization_days': 242,
            'convention': 'RESEARCH_INITIAL_CAPITAL_RETURN_NMAIN_MINUS_1' if research_main else 'FIRST_NAV_TO_LAST_NAV'}


def finalize(out, outcome, strategy, spec, plan, node, curve, resolved):
    from backtest.cnn_adapter.execution_ledger import compare_trade_events, verify_ledger
    from scripts.research.c3_union_from_ledger import summarize_ledger

    # core AccountSnapshot 的全部 dataclass 字段由 json_value 原样递归输出。
    snapshots = [cast(SnapshotPayload, json_value(value)) for value in outcome.result.account_snapshots]
    require([row['date'] for row in snapshots] == spec['execution_calendar'], 'core snapshot calendar differs')
    by_day = {row['date']: row for row in snapshots}
    main = [{'date': day, 'nav': by_day[day]['nav']} for day in spec['main_dates']]
    end = spec['main_dates'][-1]
    buffer_days = [day for day in spec['execution_calendar'] if day > end]
    buffer = [{'date': day, 'nav': by_day[day]['nav']} for day in [end, *buffer_days]]
    write_rows(out / 'nav_main.jsonl', main)
    write_rows(out / 'nav_buffer.jsonl', buffer)
    write_rows(out / 'decisions.jsonl', strategy.trace)
    write_rows(out / 'targets.jsonl', (row for row in strategy.trace if row['kind'] in
        ('decision', 'terminal', 'ca_target_invalidated', 'cycle_closed', 'upgrade_no_order', 'half_zero_lot_not_executed')))
    write(out / 'benchmark_main.json', benchmark_window(curve, spec['main_dates']))
    write(out / 'benchmark_buffer.json', benchmark_window(curve, [end, *buffer_days]))
    costs = []
    seen = set()
    for trade in outcome.result.trades:
        key = (trade.execution_time.date(), trade.instrument_id)
        if key not in seen:
            config = resolved['cost_resolver'](*key)
            costs.append({'date': key[0].isoformat(), 'code': key[1], 'config': config.model_dump(mode='json')})
            seen.add(key)
    write_rows(out / 'resolved_costs.jsonl', costs)
    settings = {key: value for key, value in resolved.items() if key != 'cost_resolver'}
    write(out / 'context.json', {'schema': SCHEMA, 'node': node, 'execution_H': plan['descriptor']['execution_H'],
        'plan_sha256': plan['plan_sha256'], 'windows': spec['windows'], 'execution_calendar': spec['execution_calendar'],
        'main_dates': spec['main_dates'], 'buffer_dates': buffer_days, 'anchor': spec['execution_calendar'][0],
        'trend_history': spec['trend_history'], 'provider_window': spec['provider_window'],
        'resolved': settings, 'strategy_config_identity': outcome.provenance['strategy_config_identity'],
        'annualization_days': 242, 'buffer_nav_includes_E_anchor': True})
    context = json.loads((out / 'context.json').read_text(encoding='utf-8'))
    write(out / 'observed_A_comparison.json', observed_comparison(out, spec, context))
    union = summarize_ledger(out / 'ledger.jsonl')
    write(out / 'union.json', union)
    main_metrics = nav_metrics(main, snapshots[0]['nav'], research_main=True)
    buffer_metrics = nav_metrics(buffer, by_day[end]['nav'])
    benchmark = benchmark_window(curve, spec['main_dates'])
    main_metrics['excess'] = main_metrics['annual'] - benchmark['annual']
    scopes = ('scope_row_post_state', 'scope_all_states_pre_post', 'scope_daily_decision')
    cap = union['validity'] == 'ok' and all(union[key]['peak_union'] <= 10 and
        union[key]['n_union_gt_max_holdings'] == 0 and union[key]['n_states'] > 0 for key in scopes)
    orders_check = verify_ledger(out / 'ledger.jsonl', outcome.result.order_results)
    multiset = compare_trade_events(out / 'trades_raw.jsonl', out / 'result')
    write(out / 'producer_checks.json', {'source': 'PRODUCER_GENERIC_RECONCILIATION_NOT_INDEPENDENT_AUDIT',
        'calendar_complete': True, 'cap10': cap, 'union_validity': union['validity'],
        'order_alignment': {'ok': orders_check.ok, 'details': json_value(orders_check)},
        'result_store_multiset': {'ok': multiset.ok, 'details': json_value(multiset)}})
    counters = ('gross_cash_dividends_paid', 'withheld_cash_dividends_paid')
    dividends = {segment: {key: stop[key] - begin[key] for key in counters}
                 for segment, begin, stop in (('main', snapshots[0], by_day[end]),
                                             ('buffer', by_day[end], snapshots[-1]))}
    write(out / 'run.json', {'schema': SCHEMA, 'node': node, 'producer_H': plan['descriptor']['execution_H'],
        'config_hash': outcome.config_hash, 'data_fingerprint': outcome.data_fingerprint,
        'account_status': 'RETURNED', 'artifact_status': 'EXPORTED_PENDING_CONSUMPTION',
        'independent_audit': 'NOT_RUN', 'economic_status': 'PASS' if cap and main_metrics['annual'] >= 0
            and main_metrics['excess'] > 0 else 'FAIL', 'main_metrics': main_metrics, 'buffer_metrics': buffer_metrics,
        'core_main_metrics': outcome.account_evaluation, 'core_buffer_metrics': outcome.buffer_evaluation,
        'dividends': dividends, 'evaluation_assets': by_day[end], 'true_post_buffer_assets': snapshots[-1],
        'account_semantics': outcome.account_semantics, 'formal_actual': False,
        'zero_mark_sensitivity': 'NOT_VERIFIED', 'study_complete_claimed': False})
    write(out / 'consumer_status.json', {'status': 'NOT_RUN', 'independent_audit': 'NOT_RUN', 'consumer_H': None})
    write(out / 'owner_template.json', {'status': 'EXTERNAL_OWNED_POPEN_REQUIRED', 'pid': None,
        'parent_pid': None, 'native_creation_time': None, 'argv': None, 'started': None, 'ended': None, 'child_exit_code': None,
        'node': node, 'producer_H': plan['descriptor']['execution_H'], 'plan_sha256': plan['plan_sha256'],
        'artifact_root': str(out.resolve()), 'manifest_sha256': None,
        'exit_source': 'must be supplied by the actual holder of the process, never inferred from artifacts'})
    require(cap and orders_check.ok and multiset.ok, 'producer generic artifact checks failed; preserve technical failure')


def seal_manifest(out, execution_H, node):
    require(all((out / name).is_file() for name in REQUIRED), 'required account artifacts missing')
    files = {str(path.relative_to(out)).replace('\\', '/'): {'sha256': sha(path), 'bytes': path.stat().st_size}
             for path in sorted(out.rglob('*')) if path.is_file() and path != out / 'manifest.json'}
    write(out / 'manifest.json', {'schema': SCHEMA, 'producer_H': execution_H, 'node': node,
        'required': list(REQUIRED), 'files': files, 'payload_sha256': digest(files),
        'independent_audit': 'NOT_RUN', 'producer_process_exit_claimed': False})


def observed_comparison(out, spec, context):
    """逐项内容对照；新增趋势前史单列，缺旧A身份时不发表归因。"""
    import json

    days = set(spec['execution_calendar'])
    states = json.loads((out / 'states.json').read_text(encoding='utf-8'))
    execution_states = sorted((row for row in states if row['trading_date'] in days),
                              key=lambda row: (row['trading_date'], row['instrument_id']))
    shared = {'predictions_sha256': spec['artifacts']['predictions']['sha256'],
        'raw_registry_sha256': spec['inheritance']['registry']['sha256'],
        'windows': spec['windows'], 'execution_calendar': spec['execution_calendar'],
        'states_execution_sha256': digest(execution_states),
        'actions_sha256': digest(json.loads((out / 'actions.json').read_text(encoding='utf-8'))),
        'cost_model': context['resolved']['commission'], 'tax_policy': context['resolved']['tax_policy'],
        'execution': context['resolved']['execution'], 'valuation': 'RAW_MARK_NET_RECEIVABLES_UNLISTED',
        'benchmark_source_sha256': spec['benchmark']['snapshot']['sha256'],
        'benchmark_curve_sha256': json.loads((out / 'benchmark_main.json').read_text())['curve_sha256'],
        'core_version': '0.1.3'}
    result = {'kind': 'OBSERVED_POLICY_COMPARISON', 'dynamic_H': context['execution_H'],
        'shared_execution_identity': shared, 'additional_policy_inputs': {
            'trend_history': spec['trend_history'], 'actions_history': spec['actions_history'],
            'history_state_projection': 'SEPARATE_FROM_EXECUTION_STATE_PROJECTION'},
        'policy_only_attribution': False, 'status': 'OLD_A_IDENTITY_NOT_PROVIDED', 'comparison_ready': False}
    if spec.get('observed_A'):
        from scripts.research.dynamic_position_study import OLD_A_H, checked, read

        prior = read(checked(spec['observed_A']))
        require(prior['schema'] == 'dynamic_observed_A_identity_v1', 'unknown old A context evidence')
        require(prior['producer_H'] == OLD_A_H[spec['fold']], 'wrong old A execution H')
        for value in prior['evidence'].values():
            checked(value)
        require(bool(prior['evidence']), 'old A context lacks sealed evidence')
        from scripts.research.dynamic_evidence_contracts import old_a_audit

        old_a_audit(prior)
        old = prior['shared_execution_identity']
        changes = [key for key in sorted(set(shared) | set(old)) if shared.get(key) != old.get(key)]
        result.update({'old_A_H': prior['producer_H'], 'old_A_reference': spec['observed_A'],
            'status': 'MATCHED_CONTENT_PENDING_INDEPENDENT_AUDIT' if not changes else 'EXTRA_CONTEXT_CHANGES',
            'comparison_ready': not changes, 'changed_fields': changes})
    return result
