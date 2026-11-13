"""Single-fold band10 development comparison; default F1, dry by default."""
from __future__ import annotations

import argparse
import csv
import re
from collections import Counter
from pathlib import Path
from typing import Any

from scripts.research import gate1_run as gate
from scripts.research import halfyear_gate1_run as frozen
from scripts.research.four_arm_evidence import (
    Trace,
    attach_policy_trace,
    bind_eval_helper_source,
    json_value,
    policy_triggers,
    trade_costs,
)
from scripts.research.halfyear_cpu_contract import CONTRACT, CpuReplayGuard, active_guard

ROOT = Path(__file__).resolve().parents[2]
ARMS = ('A', 'B', 'C', 'D')
DRIVER_FILES = ('scripts/research/four_arm_run.py', 'scripts/research/four_arm_evidence.py',
                'scripts/research/four_arm_launch.ps1', 'scripts/research/four_arm_study.py',
                'scripts/research/four_arm_reference.py', 'scripts/research/four_arm_scenarios.py',
                'scripts/research/four_arm_reports.py', 'scripts/research/four_arm_proof.py',
                'scripts/research/four_arm_benchmark.py', 'backtest/engine.py')
REFERENCE = Path('D:/code/cnn_evidence/halfyear_gate1_f1_20261113')
REFERENCE_GENERATION = 'f1_gate1_exec_6dbdf52_20261113_102527_d439e8c5'
PARAMETERS = {'B': (3, 1), 'C': (1, 2), 'D': (3, 2)}


def policy_for(arm):
    buys, sells = PARAMETERS[arm]
    return gate.BatchedPolicyV2(name='four_arm_band10_' + arm, tranches=buys, interval=3,
                                weight_mode='equal', entry_band=10, exit_rank=600,
                                exit_tranches=sells, exit_interval=3, max_holdings=10,
                                cash_reserve=0.0, lot_size=100)


def claim_generation(name):
    frozen.require(bool(re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,95}', name)), 'unsafe generation')
    root = Path(frozen.path_key(ROOT.resolve(strict=True)))
    base = root / 'tmp/four_arm'
    for path in (root / 'tmp', base, base / name):
        frozen.require(frozen.path_key(path.resolve()) == frozen.path_key(path), 'escaped output ancestor')
    base.mkdir(parents=True, exist_ok=True)
    result = base / name
    result.mkdir(exist_ok=False)
    return result


def code_identity():
    return {'reused_gate': frozen.code_identity(),
            'driver_files': {name: frozen.sha(ROOT / name) for name in DRIVER_FILES}}


def assert_unchanged(inputs, code):
    frozen.assert_unchanged(inputs, code['reused_gate'])
    frozen.require({name: frozen.sha(ROOT / name) for name in DRIVER_FILES} == code['driver_files'],
                   'four-arm driver drift')


def gate_reference(inputs, code):
    frozen.require(frozen.sha(REFERENCE / 'SHA256SUMS.csv') ==
                   '1cfc463fb6a59ff969ef1d08140e1a20c9a605669cf56a17622fd0cbefd29464', 'G-A manifest drift')
    rows = {r['relative_path']: r for r in csv.DictReader(
        (REFERENCE / 'SHA256SUMS.csv').open(encoding='utf-8', newline=''))}
    prefix = 'source/tmp/halfyear_gate1/' + REFERENCE_GENERATION + '/'
    saved = {}
    for name in ('verdict.json', 'input_identity.json', 'code_identity.json', 'execution_inputs.json',
                 'execution_context.json'):
        key = prefix + name
        path = REFERENCE / key
        frozen.require(frozen.sha(path) == rows[key]['sha256'] and path.stat().st_size == int(rows[key]['bytes']),
                       'G-A pinned reference changed: ' + name)
        saved[name] = frozen.read_json(path)
    verdict = saved['verdict.json']
    frozen.require(verdict['verdict'] == 'PASS' and verdict['completion'] == 'COMPLETE', 'G-A not complete')
    frozen.require(saved['input_identity.json']['hashes'] == inputs['hashes'], 'G-A input hash mismatch')
    prior, current = saved['code_identity.json'], code['reused_gate']
    differences = {name for name in prior['files'] if prior['files'][name] != current['files'].get(name)}
    drift_review = None
    if differences:
        frozen.require(differences == {'scripts/research/walkforward_eval.py'}, 'unexpected reused code drift')
        drift_review = bind_eval_helper_source(REFERENCE / 'source/scripts/research/walkforward_eval.py',
                                              ROOT / 'scripts/research/walkforward_eval.py')
    for key in ('core_installed_sources', 'core_wheels', 'dependency_versions', 'core_loaded_origin'):
        frozen.require(prior[key] == current[key], 'G-A reused dependency changed: ' + key)
    return {'status': 'BOUND_F1_BAND10_ONLY', 'generation': REFERENCE_GENERATION,
            'runtime_input_manifest_sha256': rows[prefix + 'execution_inputs.json']['sha256'],
            'execution_context_sha256': rows[prefix + 'execution_context.json']['sha256'],
            'execution_commit': prior['execution_git_head'], 'inputs_identical': True,
            'whole_reused_file_set_identical': not differences, 'eval_entrypoint_drift_review': drift_review,
            'core_identical': True, 'new_driver_requires_separate_frozen_review': True,
            'not_covered': ['band100', 'other_folds', 'tranches>1 equivalence', 'active WAL', 'formal PIT'],
            'selection': 'fixed before results; not_fresh historical development; formal_actual=false'}


def make_factory(arm, evidence, trace, execution_states=None):
    policy = policy_for(arm)

    def constructor(delegate):
        original = delegate.on_update
        evidence['on_update_count'] = 0

        def on_update(update):
            original(update)
            evidence['on_update_count'] += 1
            trace.emit('policy_update', event_id=update.event_id, sequence_no=update.sequence_no,
                       trading_date=update.trading_date, phase=update.phase,
                       episodes=delegate.strategy.book.episodes, counters=delegate.strategy.counters)

        delegate.on_update = on_update

        def factory(request):
            frozen.require(request.occupancy is not None, 'missing CA occupancy')
            strategy = gate.BatchedOrdersStrategy(request.adapter, policy, occupancy=request.occupancy)
            delegate.strategy = strategy
            frozen.require(type(strategy) is gate.BatchedOrdersStrategy and
                           type(strategy.policy) is gate.BatchedPolicyV2 and
                           strategy._occupancy is request.occupancy, 'strategy/policy/occupancy mismatch')
            attach_policy_trace(strategy, trace, execution_states)
            evidence.update({'module': type(strategy).__module__, 'qualname': type(strategy).__qualname__,
                             'policy': policy.as_dict(), 'policy_module': type(policy).__module__,
                             'policy_qualname': type(policy).__qualname__, 'strategy_id': id(strategy),
                             'occupancy_same_instance': True, 'delegate_same_instance': delegate.strategy is strategy,
                             'portfolio_top_n': 100})
            return gate.StrategyBuildResult(strategy=strategy, portfolio_top_n=100)

        setattr(factory, 'policy', policy)
        factory.__qualname__ = f'four_arm_{arm}_band10_buy{policy.tranches}_sell{policy.exit_tranches}'
        return factory
    return constructor


def run_arm(arm, common, out, context, evidence):
    folder = out / arm
    folder.mkdir(exist_ok=False)
    trace = Trace(folder / 'policy_execution_trace.jsonl')
    delegate = gate._DelegateObserver() if arm != 'A' else None
    kwargs = dict(common)
    if delegate is not None:
        factory = make_factory(arm, evidence, trace, context.states)(delegate)
        kwargs['strategy_factory'] = factory
    kwargs['extra_observers'] = ([delegate] if delegate is not None else []) + [trace]
    try:
        outcome = gate.run_cnn_backtest(ledger_path=folder / 'ledger.jsonl',
                                       raw_trades_path=folder / 'trades_raw.jsonl', **kwargs)
    finally:
        trace.close()
    gate.write_cnn_result(outcome, folder / 'result')
    gate._write_jsonl(folder / 'orders.jsonl', gate._order_rows(outcome))
    gate._write_jsonl(folder / 'nav.jsonl', gate._nav_rows(outcome.result.account_snapshots,
        start_exclusive=context.calendar[0], end_inclusive=context.evaluation_end))
    gate._write_jsonl(folder / 'buffer_nav.jsonl', gate._nav_rows(outcome.result.account_snapshots,
        start_exclusive=context.evaluation_end, end_inclusive=context.calendar[-1]))
    gate._write_jsonl(folder / 'all_snapshots.jsonl', [json_value(s) for s in outcome.result.account_snapshots])
    counters = None
    if delegate is not None:
        strategy = delegate.strategy
        if strategy is None:
            raise frozen.EvidenceError('runtime_strategy_missing', 'delegate strategy was never constructed')
        counters = dict(strategy.counters)
    payload = {'arm': arm, 'strategy_factory': None if arm == 'A' else 'four_arm_batched_v2',
               'policy': None if arm == 'A' else policy_for(arm).as_dict(),
               'config_hash': outcome.config_hash, 'data_fingerprint': outcome.data_fingerprint,
               'account_evaluation': dict(outcome.account_evaluation), 'provenance': dict(outcome.result.provenance),
               'buffer_evaluation': json_value(outcome.buffer_evaluation),
               'account_semantics': json_value(outcome.account_semantics), 'end_state': json_value(outcome.end_state),
               'methodology': json_value(outcome.result.methodology),
               'suppressed_orders': json_value(outcome.suppressed_orders),
               'policy_counters': counters}
    frozen.write_json(folder / 'run.json', payload)
    return payload


def common_kwargs(cache, inputs, runtime, context):
    from scripts.research.neighborhood_validation import fee_kwargs
    return dict(pred_cache=cache, parquet_path=inputs['parquet']['resolved'], mode='target',
                target_size=100, sell_buffer=500, initial_capital=1_000_000.0,
                execution_calendar=context.calendar, evaluation_end=context.evaluation_end,
                raw_market_path=runtime.raw_market_dir, verified_execution_states=context.states,
                corporate_action_provider=context.actions, execution_config=context.execution_config,
                corporate_action_tax_policy='pretax', period_id=context.period_id,
                exit_on_nonpositive=False, strong_buy_threshold=0.0, min_edge=0.0,
                stop_half=None, stop_full=None, board_cap=None, ic_gate_window=None, ic_gate_min_ic=None,
                buy_budget_denominator='actual', rank_universe_lookup=None, buy_eligible_lookup=None,
                **fee_kwargs('historical'))


def arm_report(arm, out, payload, signal_days, calendar, benchmark):
    from scripts.research.gate1_compare import compare_trade_events
    from scripts.research.walkforward_eval import annualized_from_total_return
    folder = out / arm
    nav = frozen.load_jsonl(folder / 'nav.jsonl')
    ledger = frozen.load_jsonl(folder / 'ledger.jsonl')
    trades = frozen.load_jsonl(folder / 'trades_raw.jsonl')
    orders = frozen.load_jsonl(folder / 'orders.jsonl')
    union = frozen.summarize_ledger(folder / 'ledger.jsonl')
    union_path = out / (arm + '_union.json')
    if union_path.exists():
        import json
        if json.loads(union_path.read_text(encoding='utf-8')) != union:
            raise ValueError('existing union differs from re-derived ledger union: ' + arm)
    else:
        frozen.write_json(union_path, union)
    provenance = frozen.intent_coverage(ledger, orders, trades, calendar)
    raw_check = compare_trade_events(folder / 'trades_raw.jsonl', folder / 'result')
    coverage = (tuple(row['date'] for row in nav) == tuple(signal_days) and
                tuple(sorted({r['trading_date'] for r in ledger})) == tuple(calendar))
    from scripts.research.neighborhood_validation import fee_kwargs
    resolver = fee_kwargs('historical')['cost_config_resolver']
    end = signal_days[-1]
    main_trades = [t for t in trades if str(t['execution_time'])[:10] <= end]
    buffer_trades = [t for t in trades if str(t['execution_time'])[:10] > end]
    metrics = payload['account_evaluation']
    frozen.require(all(k in metrics for k in ('total_return', 'max_drawdown', 'turnover')), 'missing engine metric')
    annual = annualized_from_total_return(metrics['total_return'], len(signal_days) - 1)
    snapshots = frozen.load_jsonl(folder / 'all_snapshots.jsonl')
    initial = snapshots[0]
    final_main = next(s for s in snapshots if s['date'] == end)
    final_buffer = snapshots[-1]
    dividend_keys = ('gross_cash_dividends_paid', 'withheld_cash_dividends_paid')
    dividends = {segment: {key: checked_snapshot_number(stop, key) - checked_snapshot_number(start, key)
                           for key in dividend_keys}
                 for segment, start, stop in (('main', initial, final_main), ('buffer', final_main, final_buffer))}
    scenario_report = None
    if arm in ('C', 'D'):
        from scripts.research.four_arm_scenarios import associate
        scenario_report = associate(frozen.load_jsonl(folder / 'policy_execution_trace.jsonl'),
                                    f'{arm}/policy_execution_trace.jsonl')
        frozen.write_json(out / (arm + '_scenarios.json'), scenario_report)
    return {'arm': arm, 'coverage_complete': coverage, 'intent_provenance': provenance,
            'data_fingerprint': payload['data_fingerprint'],
            'end_strategy_counters': payload['policy_counters'],
            'raw_parquet_selfcheck': {'ok': raw_check.ok, 'raw_count': raw_check.raw_count,
                                     'parquet_count': raw_check.parquet_count},
            'union_observed_ok': frozen.union_ok(union),
            'policy_triggers': {'applicability': 'not applicable: default target'} if arm == 'A'
                               else policy_triggers(folder / 'policy_execution_trace.jsonl'),
            'annual': annual, 'excess': annual - benchmark['annual'],
            'benchmark': benchmark, 'annualization_days': 242, 'periods': len(signal_days) - 1,
            'total_return': metrics['total_return'], 'max_drawdown': metrics['max_drawdown'],
            'turnover': metrics['turnover'], 'turnover_basis': 'core account_evaluation, main trades only',
            'costs_main': trade_costs(main_trades, resolver), 'costs_buffer': trade_costs(buffer_trades, resolver),
            'dividends': {'unit': 'CNY; snapshot cumulative paid deltas, not summed snapshots',
                          'policy': 'pretax', 'formal_actual': False, **dividends},
            'orders': {'total': len(orders), 'statuses': dict(Counter(o['status'] for o in orders)),
                       'submitted_events_main': sum(r['phase'] == 'submitted' and r['trading_date'] <= end for r in ledger),
                       'submitted_events_buffer': sum(r['phase'] == 'submitted' and r['trading_date'] > end for r in ledger)},
            'G_C_observations': scenario_report,
            'zero_mark_sensitivity': {'status': 'NOT_COMPUTED',
                                      'reason': 'not a gate in original four-arm E.2-E.4; no missing fee/tax filled with zero'},
            'formal_actual': False, 'not_fresh': True}


def checked_snapshot_number(snapshot, key):
    from scripts.research.four_arm_evidence import checked_number
    return checked_number(snapshot, key)


def extra_competitors():
    import psutil
    result = []
    excluded = gate._self_and_ancestors()
    for process in psutil.process_iter(['pid', 'name']):
        if process.pid in excluded or 'python' not in str(process.info['name']).lower():
            continue
        try:
            argv = process.cmdline()
        except psutil.NoSuchProcess:
            continue
        frozen.require(bool(argv), 'unknown competing Python command line')
        text = ' '.join(argv).lower()
        if any(word in text for word in ('four_arm_run', 'seed_study', 'consumer')):
            result.append({'pid': process.pid, 'argv': argv})
    return result


def execute(args, out, inputs, code, reference):
    frozen.ensure_frozen_code(code['reused_gate'])
    guard = CpuReplayGuard()
    try:
        with guard:
            resource = frozen.resource_snapshot()
            resource['four_arm_competitors'] = extra_competitors()
            frozen.write_json(out / 'resource.json', resource)
            frozen.require(resource['satisfied'] and not resource['four_arm_competitors'], 'resource gate STOP')
            assert_unchanged(inputs, code)
            runtime = argparse.Namespace(**{**vars(args), **inputs['execution_access_paths']})
            identity_args = argparse.Namespace(**{**vars(args), **inputs['execution_paths']})
            cache = frozen.load_preds(inputs['preds'])
            workset = frozen.execution_input_identity(identity_args, cache['codes'],
                          access_bindings=inputs['execution_path_bindings'])
            frozen.write_json(out / 'execution_inputs.json', workset)
            prior = (Path(reference['root']) if reference.get('status') == 'BOUND_PER_FOLD_BAND10'
                     else REFERENCE / ('source/tmp/halfyear_gate1/' + REFERENCE_GENERATION))
            if reference.get('study_plan'):
                from scripts.research.four_arm_reference import bind_sources
                bind_sources(reference['study_plan'], args.fold, workset)
            frozen.require(frozen.sha(prior / 'execution_inputs.json') == reference['runtime_input_manifest_sha256'],
                           'G-A runtime manifest drift')
            frozen.require(frozen.read_json(prior / 'execution_inputs.json')['files'] == workset['files'],
                           'G-A runtime workset changed; equivalence coverage must be reassessed')
            with frozen.lock_execution_inputs(workset):
                frozen.write_json(out / 'execution_inputs_locked.json', {
                    'state': 'CONTENT_LOCKED', 'existing_files_held': sum(v['exists'] for v in workset['files'].values()),
                    'manifest_sha256': frozen.sha(out / 'execution_inputs.json')})
                result = execute_locked(args, out, inputs, code, cache, runtime, workset, reference)
            guard.assert_clean()
            return {**result, 'cpu_contract_state': 'ENFORCED'}
    finally:
        frozen.write_json(out / 'cpu_contract.json', guard.report())


def execute_locked(args, out, inputs, code, cache, runtime, workset, reference):
    from scripts.research.neighborhood_validation import load_index
    from scripts.research.walkforward_eval import benchmark_window
    index_dates, index_close = load_index(runtime.index_dir, '000300.SH')
    days, arrays = frozen.validate_arrays(cache, inputs['metadata'], index_dates)
    frozen.write_json(out / 'arrays.json', arrays)
    window = inputs['metadata']['declared_window']
    benchmark = benchmark_window(index_dates, index_close, window['start'], window['end'])
    if reference.get('study_plan'):
        from scripts.research.four_arm_benchmark import trusted_benchmark
        benchmark = trusted_benchmark(reference['study_plan'], args.fold)
        frozen.write_json(out / 'benchmark_preflight.json', benchmark)
    prior_file = ((Path(reference['root']) / 'execution_context.json')
                  if reference.get('status') == 'BOUND_PER_FOLD_BAND10' else
                  REFERENCE / ('source/tmp/halfyear_gate1/' + REFERENCE_GENERATION + '/execution_context.json'))
    frozen.require(frozen.sha(prior_file) == reference['execution_context_sha256'], 'G-A context reference drift')
    prior_context = frozen.read_json(prior_file)['A']
    contexts, reports, identity = {}, {}, {}
    reuse_a = reference.get('status') == 'BOUND_PER_FOLD_BAND10' and not args.replay_a
    if reuse_a:
        saved = reference['saved']
        reports['A'] = saved['A_report.json']
        identity['A'] = {'path': 'read-only bound G-A target', 'runtime_class_captured': False,
                         'source': reference['root'], 'manifest_sha256': reference['manifest_sha256']}
        contexts['A'] = prior_context
        frozen.write_json(out / 'A_report.json', reports['A'])
        frozen.write_json(out / 'A_union.json', frozen.read_json(Path(reference['root']) / 'A_union.json'))
        frozen.write_json(out / 'A_reference.json', {'root': reference['root'],
                                                   'manifest_sha256': reference['manifest_sha256']})
    for arm in ARMS:
        if arm == 'A' and reuse_a:
            continue
        active_guard().assert_clean()
        assert_unchanged(inputs, code)
        frozen.assert_execution_inputs(workset)
        context = frozen.build_context(cache, runtime, index_dates)
        calendar = tuple(d.isoformat() for d in context.calendar)
        frozen.require(tuple(d for d in calendar if days[0] <= d <= days[-1]) == days, 'main calendar drift')
        frozen.require(len([d for d in calendar if d < days[0]]) == 1 and
                       len([d for d in calendar if d > days[-1]]) == 3, 'anchor/buffer coverage')
        frozen.require(context.actions is not None and context.evaluation_end.isoformat() == days[-1], 'context endpoint')
        actions = context.actions
        if actions is None:
            raise frozen.EvidenceError('context_actions_missing', 'CA provider missing')
        contexts[arm] = {'calendar': list(calendar), 'evaluation_end': str(context.evaluation_end),
                         'diagnostics': dict(context.diagnostics), 'period_id': context.period_id,
                         'execution_config': context.execution_config.model_dump(mode='json'),
                         'actions_fingerprint': actions.fingerprint}
        frozen.require(contexts[arm] == prior_context, 'execution context differs from bound G-A')
        evidence: dict[str, Any] = {}
        payload = run_arm(arm, common_kwargs(cache, inputs, runtime, context), out, context, evidence)
        identity[arm] = {'path': 'default target factory=None', 'runtime_class_captured': False} if arm == 'A' else evidence
        reports[arm] = arm_report(arm, out, payload, days, calendar, benchmark)
        frozen.write_json(out / (arm + '_report.json'), reports[arm])
        if reference.get('status') == 'BOUND_PER_FOLD_BAND10':
            report = reports[arm]
            frozen.require(report['coverage_complete'] and report['intent_provenance']['ok'] and
                           report['raw_parquet_selfcheck']['ok'] and report['union_observed_ok'],
                           f'{arm} evidence failed; later arms blocked for this fold')
            if arm != 'A':
                frozen.require(evidence.get('on_update_count', 0) > 0 and
                    report['end_strategy_counters']['duplicate_event_count'] == 0 and
                    report['end_strategy_counters']['stale_snapshot_count'] == 0,
                    f'{arm} callback evidence failed; later arms blocked')
        frozen.assert_execution_inputs(workset)
        assert_unchanged(inputs, code)
    frozen.write_json(out / 'execution_context.json', contexts)
    frozen.write_json(out / 'runtime_identity.json', identity)
    return finish_reports(out, reports, identity, fold=getattr(args, 'fold', 'F1'))


def finish_reports(out, reports, identity, *, fold='F1'):
    source_ok = all(r['coverage_complete'] and r['intent_provenance']['ok'] and
                    r['raw_parquet_selfcheck']['ok'] for r in reports.values())
    observed_union = all(r['union_observed_ok'] for r in reports.values())
    fingerprints_equal = len({r['data_fingerprint'] for r in reports.values()}) == 1
    source_ok = source_ok and fingerprints_equal
    policy_ok = all(identity[a].get('on_update_count', 0) > 0 and
                    identity[a].get('policy') == policy_for(a).as_dict() and
                    reports[a]['end_strategy_counters']['duplicate_event_count'] == 0 and
                    reports[a]['end_strategy_counters']['stale_snapshot_count'] == 0
                    for a in PARAMETERS)
    costs_ok = all(r['costs_main']['filled_event_count'] > 0 for r in reports.values())
    summary = {'scope': f'{fold}/v2/half_year/band10/raw/historical/CA-on/pretax; development, not_fresh',
               'arms': reports, 'formal_actual': False,
               'gate1': f'BOUND_{fold}_BAND10_ONLY; not generalized',
               'gate2': f'COMPLETE_{fold}_ONLY' if source_ok and policy_ok else 'INCOMPLETE',
               'gate3': f'PASS_OBSERVED_{fold}_STATES_ONLY' if observed_union else 'FAIL',
               'gate3_uncovered': ['cross-fold carry', 'other folds', 'unobserved states'],
               'gate4': f'COMPLETE_{fold}_COST_DISCLOSURE' if costs_ok else 'INCOMPLETE',
               'gate5_reconciliation_ok': source_ok,
               'G_C_scenario_gate': 'NOT_VERIFIED; report actual observations, never infer absent scenes',
               'overall_baseline': '6/10 book, 5/10 zero-mark; formal tax budget open'}
    frozen.write_json(out / 'comparison.json', summary)
    complete = source_ok and policy_ok and observed_union and costs_ok
    return {'verdict': 'PASS' if complete else 'FAIL', 'completion': 'COMPLETE' if complete else 'INCOMPLETE',
            'meaning': f'fixed {fold} development evidence collection only; not all protocol gates globally passed',
            'source_ok': source_ok, 'policy_identity_ok': policy_ok, 'union_observed_ok': observed_union,
            'cost_disclosure_ok': costs_ok, 'formal_actual': False}


def main(argv=None):
    args = frozen.parse_args(argv)
    out = claim_generation(args.generation)
    try:
        study_plan = None
        if args.study_plan:
            from scripts.research.four_arm_study import read_json, validate_plan
            study_plan = validate_plan(read_json(args.study_plan))
        frozen.write_json(out / 'plan.json', {
            'arguments': vars(args), 'scope': f'{args.fold}/v2/half_year/band10 only', 'arms': list(ARMS),
            'fold': frozen.get_fold_v2_for_protocol(args.fold, 'half_year').as_dict(), 'stage': 'four_arm',
            'study_plan_sha256': None if study_plan is None else study_plan['plan_sha256'],
            'mode': 'execute' if args.execute else 'dry-run', 'execution_contract': CONTRACT,
            'common': {'target_size': 100, 'sell_buffer': 500, 'initial_capital': 1_000_000,
                       'tax': 'pretax', 'CA': True, 'fees': 'historical', 'price': 'raw'},
            'policies': {a: policy_for(a).as_dict() for a in PARAMETERS},
            'band100': 'future proposal, not inherited or automatically executed', 'formal_actual': False})
        if study_plan is not None:
            frozen.write_json(out / 'study_plan.json', study_plan)
        inputs = frozen.validate_inputs(args)
        code = code_identity()
        frozen.write_json(out / 'code_identity.json', code)
        if args.fold != 'F1' or args.study_plan:
            from scripts.research.four_arm_reference import bind_reference, request_plan
            plan = request_plan(args, inputs, code, 'four_arm')
            from scripts.research.four_arm_proof import capture_sources
            capture_sources(out, code)
            from scripts.research.four_arm_benchmark import capture_benchmark
            capture_benchmark(plan, out)
            benchmark_path = Path(plan['descriptor']['benchmark']['snapshot_path']).resolve()
            inputs['hashes'][str(benchmark_path)] = plan['descriptor']['benchmark']['source_sha256']
            inputs['hashes'][str(Path(args.study_plan).resolve())] = frozen.sha(args.study_plan)
            frozen.require(args.gate1_reference and args.gate1_manifest_sha256, 'per-fold G-A reference required')
            reference = bind_reference(args.gate1_reference, args.gate1_manifest_sha256,
                                       plan, args.fold, inputs, code)
        else:
            frozen.require(not args.replay_a and not args.gate1_reference, 'F1 retains its bound reference')
            reference = gate_reference(inputs, code)
        frozen.write_json(out / 'input_identity.json', inputs)
        frozen.write_json(out / 'gate1_reference.json', reference)
        result = execute(args, out, inputs, code, reference) if args.execute else {
            'verdict': 'DRY_RUN_VALIDATED', 'completion': 'NOT_EXECUTED',
            'runtime_workset': 'NOT_LOADED_OR_LOCKED; checked only on execute'}
        assert_unchanged(inputs, code)
    except Exception as exc:  # noqa: BLE001 -- retain every failed generation, never synthesize success
        result = {'verdict': 'ERROR', 'completion': 'INCOMPLETE', 'error_type': type(exc).__name__,
                  'error_code': getattr(exc, 'code', 'execution_error'), 'error': str(exc)}
    frozen.write_json(out / 'verdict.json', {**CONTRACT, **result})
    frozen.write_json(out / 'manifest.json', {'files': {
        str(p.relative_to(out)): frozen.sha(p) for p in sorted(out.rglob('*')) if p.is_file()}})
    return 0 if result['verdict'] in ('PASS', 'DRY_RUN_VALIDATED') else 1


if __name__ == '__main__':
    raise SystemExit(main())
