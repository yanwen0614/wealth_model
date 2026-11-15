"""固定30节点动态政策入口；默认只核计划，账户须单独授权。"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
import time
from datetime import date, datetime
from pathlib import Path

from scripts.research import dynamic_position_study as study
from scripts.research.dynamic_position_artifacts import capture_return, finalize, seal_manifest, write

ROOT = Path(__file__).resolve().parents[2]


def load_actions(path):
    from backtest.cnn_adapter.ca.corporate_actions import CorporateActionEvent, CorporateActionProvider

    events = []
    for saved in study.read(path):
        item = dict(saved)
        for name in ('record_date', 'ex_date', 'pay_date', 'listing_date', 'announced_date'):
            if item.get(name) is not None:
                item[name] = date.fromisoformat(item[name])
        if item.get('known_at') is not None:
            parser = datetime.fromisoformat if item.get('known_at_quality') == 'verified_timestamp' else date.fromisoformat
            item['known_at'] = parser(item['known_at'])
        events.append(CorporateActionEvent(**item))
    return CorporateActionProvider(events)


def load_scores(path, spec):
    import numpy as np

    with np.load(path, allow_pickle=False) as source:
        # 不加载true_ret；对整段预测核日期/code/exp_ret，不做缩窗mask。
        cache = {name: np.asarray(source[name]).copy() for name in ('dates', 'codes', 'exp_ret')}
    days = np.asarray(cache['dates'], dtype='datetime64[D]')
    study.require(days.ndim == 1 and cache['codes'].shape == cache['exp_ret'].shape == days.shape,
                  'prediction dimensions differ')
    study.require(sorted(set(map(str, days))) == spec['main_dates'], 'actual NPZ calendar differs')
    study.require(np.isfinite(cache['exp_ret']).all(), 'nonfinite prediction score')
    study.require(set(map(str, cache['codes'])).issubset(spec['raw_codes']), 'provider workset omitted prediction code')
    metadata = study.read(study.checked(spec['artifacts']['metadata']))
    counts = {str(day): int((days == day).sum()) for day in np.unique(days)}
    study.require(counts == metadata['per_day_counts'], 'NPZ/meta daily counts differ')
    pairs = list(zip(map(str, days), map(str, cache['codes']), strict=True))
    study.require(len(set(pairs)) == len(pairs), 'duplicate prediction date/code')
    return cache


def load_states(path, spec, seal):
    states = {}
    observed_days = set()
    for row in study.read(path):
        item = dict(row)
        key = (item.pop('instrument_id'), date.fromisoformat(item.pop('trading_date')))
        study.require(key not in states and key[0] in spec['raw_codes'], 'duplicate/unknown state identity')
        observed_days.add(key[1].isoformat())
        states[key] = item
    study.require(sorted(observed_days) == seal['state_dates'], 'actual state dates differ from context seal')
    return states


def execute(spec, out, plan, node, reviewed_sha):
    from scripts.research.dynamic_evidence_contracts import preload_schema

    preload_schema()
    import backtest_core
    from backtest_core.contracts.config import CostConfig, ExecutionConfig
    from backtest_core.contracts.enums import Side
    from backtest_core.policies.cost import AShareCostModel

    from backtest.cnn_adapter.common import UNIFIED_FEES
    from backtest.cnn_adapter.dynamic_inputs import DynamicInputs
    from backtest.cnn_adapter.dynamic_position import DynamicStrategyFactory
    from backtest.cnn_adapter.dynamic_targets import DynamicPolicy
    from backtest.cnn_adapter.historical_costs import build_cost_resolver
    from backtest.cnn_adapter.runner import run_cnn_backtest, write_cnn_result

    study.require(reviewed_sha == plan['descriptor']['execution_H'], 'reviewed H differs from plan')
    core_root = study.module_path(backtest_core).resolve().parent
    identity = study.execution_identity(ROOT, plan, core_root, backtest_core.__version__)
    study.validate_prepared(spec, plan, node)
    inherited = study.check_source_inheritance(spec['inheritance'], spec['raw_market_path'], spec['raw_codes'])
    refs, context_seal = study.verify_context(spec)
    local_paths = [value['path'] for value in spec['artifacts'].values()]
    local_paths.extend(refs.values())
    local_paths.extend(value['path'] for group in (identity['execution_files'], identity['core_sources'])
                       for value in group.values())
    local_paths.extend(value['path'] for value in spec['benchmark'].values())
    with study.inherited_read_locks(inherited, local_paths):
        training = study.validate_training(spec, verify_large=not bool(spec['inheritance'].get('certification')))
        inventory = study.verify_training_inventory(plan, spec)
        curve = study.load_benchmark(spec['benchmark'])
        study.verify_benchmark_calendar(spec, curve)
        study.require(study.read(refs['benchmark_curve']) == curve, 'prepared curve differs from trusted index')
        states = load_states(refs['states'], spec, context_seal)
        actions = load_actions(refs['actions'])
        historical = load_actions(refs['actions_history'])
        study.require({event.instrument_id for event in historical.events}.issubset(spec['raw_codes']),
                      'CA history omitted from raw workset')
        study.require(all(event in historical.events for event in actions.events), 'execution CA absent from history')
        # 历史CA可包含record_date早于账户anchor的事件；不能反向扩充旧共享执行bundle。
        cache = load_scores(spec['artifacts']['predictions']['path'], spec)
        commission = CostConfig(**UNIFIED_FEES)
        resolver = build_cost_resolver(commission=commission)

        def fee(day, code, shares, price):
            return sum(AShareCostModel(resolver(day, code)).calculate(Side.BUY, shares * price))

        def effective_ca(day):
            return ((event.instrument_id, event.ex_date) for event in historical.events
                    if event.ex_date is not None and event.ex_date <= day)

        inputs = DynamicInputs(tuple(map(date.fromisoformat, spec['calendar'])), ca_lookup=effective_ca,
            fee_estimator=fee, fee_identity={'version': 'historical_T_buy_v1',
                'commission': commission.model_dump(mode='json')}, source_identity={'prepared': spec, 'code': identity})
        policy = DynamicPolicy(plan['nodes'][node]['K'])
        policy_identity = {**policy.identity(), 'reference_fee_model': dict(inputs.fee_identity)}
        study.require(policy_identity == plan['nodes'][node]['policy_identity'], 'actual policy/fee identity drift')
        end = date.fromisoformat(spec['main_dates'][-1])
        factory = DynamicStrategyFactory(inputs, end, policy)
        write(out / 'input_identity.json', {'code': identity, 'training': training, 'inventory': inventory,
            'inheritance': {key: value for key, value in inherited.items() if key != 'files'},
            'source_inheritance': spec['inheritance'], 'context': context_seal,
            'python': {'executable': sys.executable, 'version': sys.version}, 'formal_actual': False})
        write(out / 'prepared.json', spec)
        write(out / 'plan.json', plan)
        for name, path in refs.items():
            shutil.copyfile(path, out / (name + '.json'))
        shutil.copyfile(spec['benchmark']['snapshot']['path'], out / 'benchmark_source.parquet')
        outcome = run_cnn_backtest(pred_cache=cache, parquet_path=spec['artifacts']['predictions']['path'], mode='target',
            execution_calendar=tuple(map(date.fromisoformat, spec['execution_calendar'])), evaluation_end=end,
            raw_market_path=Path(spec['raw_market_path']), verified_execution_states=states,
            corporate_action_provider=actions, period_id=spec['fold'],
            execution_config=ExecutionConfig(execution_mode='t1_open', final_liquidation='mark'),
            initial_capital=1_000_000.0, corporate_action_tax_policy='pretax',
            commission_rate_buy=UNIFIED_FEES['commission_rate_buy'],
            commission_rate_sell=UNIFIED_FEES['commission_rate_sell'],
            min_commission=UNIFIED_FEES['min_commission'],
            stamp_tax_rate=UNIFIED_FEES['stamp_tax_rate'],
            transfer_fee_rate=UNIFIED_FEES['transfer_fee_rate'],
            cost_config_resolver=resolver, strategy_factory=factory, extra_observers=(factory,),
            maintain_main_missing_signals=True, coordinated_terminal=True,
            ledger_path=out / 'ledger.jsonl', raw_trades_path=out / 'trades_raw.jsonl')
        capture_return(out, outcome)
        write_cnn_result(outcome, out / 'result')
        study.require(factory.strategy is not None, 'factory did not construct strategy')
        finalize(out, outcome, factory.strategy, spec, plan, node, curve, {'cost_resolver': resolver,
            'commission': commission.model_dump(mode='json'), 'tax_policy': 'pretax',
            'execution': ExecutionConfig(execution_mode='t1_open', final_liquidation='mark').model_dump(mode='json'),
            'initial_capital': 1_000_000.0, 'ca_fingerprint': actions.fingerprint,
            'ca_history_fingerprint': historical.fingerprint})
        study.execution_identity(ROOT, plan, core_root, backtest_core.__version__)
    seal_manifest(out, reviewed_sha, node)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--node', choices=study.ORDER, required=True)
    parser.add_argument('--generation', required=True)
    parser.add_argument('--predecessor', type=Path, help='SHA-pinned independent receipt reference JSON')
    parser.add_argument('--execute', action='store_true', help='requires separate resource/account authorization')
    parser.add_argument('--reviewed-code-sha')
    args = parser.parse_args(argv)
    plan = study.validate_plan(study.read(args.plan))
    node = plan['nodes'][args.node]
    study.require(bool(re.fullmatch(re.escape(node['generation_prefix']) + r'_[A-Za-z0-9_-]{1,40}', args.generation)),
                  'generation must retain the canonical study/K/fold prefix and unique attempt suffix')
    spec = study.read(study.checked(node['prepared']))
    study.validate_prepared(spec, plan, args.node)
    if not args.execute:
        print(json.dumps({'status': 'PLAN_ONLY', 'accounts_started': 0, 'node': args.node,
            'primary': node['K'] == 3, 'plan_sha256': plan['plan_sha256'],
            'execution_readiness': 'NOT_CHECKED', 'order': list(study.ORDER)}, sort_keys=True))
        return 0
    study.require(args.reviewed_code_sha == plan['descriptor']['execution_H'], 'reviewed new H required')
    predecessor = study.read(args.predecessor) if args.predecessor else None
    study.check_predecessor(plan, args.node, predecessor)
    import psutil

    from scripts.research.halfyear_cpu_contract import CpuReplayGuard

    base = ROOT / 'tmp/dynamic_position'
    base.mkdir(parents=True, exist_ok=True)
    study.require(base.resolve() == base.absolute(), 'redirected output ancestor')
    out = base / args.generation
    out.mkdir(exist_ok=False)
    lock = base / 'ACCOUNT_OWNER.lock'
    descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    try:
        process = psutil.Process()
        os.write(descriptor, json.dumps({'pid': process.pid, 'parent_pid': process.ppid(),
            'creation_time': process.create_time(), 'argv': process.cmdline()}).encode())
        memory = []
        for _ in range(3):
            memory.append(psutil.virtual_memory().available)
            time.sleep(0.05)
        write(out / 'resource.json', {'available_bytes_samples': memory, 'minimum_bytes': 4 * 1024**3})
        study.require(min(memory) >= 4 * 1024**3, 'startup memory below four GiB')
        with CpuReplayGuard() as guard:
            execute(spec, out, plan, args.node, args.reviewed_code_sha)
            guard.assert_clean()
    except BaseException as exc:
        write(out / 'technical_failure.json', {'status': 'FAILED_PRESERVE_ATTEMPT',
            'error_type': type(exc).__name__, 'message': str(exc), 'economic_result_usable': False})
        raise
    finally:
        os.close(descriptor)
        lock.unlink()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
