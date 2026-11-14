"""独立动态政策入口，默认只显示计划。

prepared JSON声明fold/seed/train_protocol、signal_start/evaluation_end、calendar与execution_calendar，
predictions/states/actions各为path+sha256，raw_market_path与raw_files绑定每个代码的真实provider文件。
states为含instrument_id/trading_date的已核验状态列表，actions为规范CorporateActionEvent列表。
执行必须另外授权、显式--execute及--reviewed-code-sha；入口不准备源数据、不训练、不选折。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from datetime import date, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOURCE_FILES = ('backtest/cnn_adapter/dynamic_targets.py', 'backtest/cnn_adapter/dynamic_inputs.py',
                'backtest/cnn_adapter/dynamic_position.py', 'backtest/cnn_adapter/runner.py',
                'backtest/cnn_adapter/execution_audit.py', 'scripts/research/dynamic_position_run.py')


def sha(path):
    with Path(path).open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def default_json(value):
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    raise TypeError(f"unsupported research JSON value: {type(value).__name__}")


def write(path, value):
    with path.open('x', encoding='utf-8') as handle:
        json.dump(value, handle, indent=2, allow_nan=False, default=default_json)


def checked_file(reference):
    path = Path(reference['path']).resolve(strict=True)
    if sha(path) != reference['sha256']:
        raise ValueError(f"input SHA mismatch: {path}")
    return path


def load_actions(path):
    from backtest.cnn_adapter.ca.corporate_actions import CorporateActionEvent, CorporateActionProvider

    events = []
    for saved in read(path):
        item = dict(saved)
        for name in ('record_date', 'ex_date', 'pay_date', 'listing_date', 'announced_date'):
            if item.get(name) is not None:
                item[name] = date.fromisoformat(item[name])
        if item.get('known_at') is not None:
            parser = datetime.fromisoformat if item.get('known_at_quality') == 'verified_timestamp' else date.fromisoformat
            item['known_at'] = parser(item['known_at'])
        events.append(CorporateActionEvent(**item))
    return CorporateActionProvider(events)


def load_scores(path, start, end):
    import numpy as np

    with np.load(path, allow_pickle=False) as source:
        dates = np.asarray(source['dates'], dtype='datetime64[D]')
        mask = (dates >= np.datetime64(start)) & (dates <= np.datetime64(end))
        cache = {name: np.asarray(source[name])[mask].copy() for name in ('dates', 'codes', 'exp_ret')}
    # 标签既不加载也不伪造；adapter仅按当日归属日向策略暴露预测。
    return cache


def execute(spec, out, policy, reviewed_sha):
    import backtest_core
    from backtest_core.contracts.config import CostConfig, ExecutionConfig
    from backtest_core.contracts.enums import Side
    from backtest_core.policies.cost import AShareCostModel

    from backtest.cnn_adapter.common import UNIFIED_FEES
    from backtest.cnn_adapter.dynamic_inputs import DynamicInputs
    from backtest.cnn_adapter.dynamic_position import DynamicStrategyFactory
    from backtest.cnn_adapter.historical_costs import build_cost_resolver
    from backtest.cnn_adapter.runner import run_cnn_backtest, write_cnn_result

    head = lambda: subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    if head() != reviewed_sha or subprocess.check_output(['git', 'diff', 'HEAD', '--name-only'], cwd=ROOT).strip():
        raise ValueError("execution requires the reviewed clean tracked commit")
    if backtest_core.__version__ != '0.1.3':
        raise ValueError("dynamic research requires unchanged core0.1.3")
    source_hashes = {name: sha(ROOT / name) for name in SOURCE_FILES}
    core_root = Path(backtest_core.__file__).resolve().parent
    core_sources = {str(path.relative_to(core_root)): sha(path) for path in core_root.rglob('*.py')}
    refs = {name: checked_file(spec[name]) for name in ('predictions', 'states', 'actions')}
    calendar = tuple(date.fromisoformat(day) for day in spec['calendar'])
    execution = tuple(date.fromisoformat(day) for day in spec['execution_calendar'])
    start, end = date.fromisoformat(spec['signal_start']), date.fromisoformat(spec['evaluation_end'])
    cache = load_scores(refs['predictions'], start, end)
    raw = Path(spec['raw_market_path']).resolve(strict=True)
    raw_refs = spec['raw_files']
    if not set(map(str, cache['codes'])).issubset(raw_refs):
        raise ValueError("raw registry omitted prediction codes")
    for code in raw_refs:
        provider_file = (raw / f'{code}.parquet').resolve(strict=True)
        if not provider_file.is_relative_to(raw) or checked_file(raw_refs[code]) != provider_file:
            raise ValueError("raw registry must bind every prediction code to its actual provider file")
    states = {}
    for row in read(refs['states']):
        item = dict(row)
        key = (item.pop('instrument_id'), date.fromisoformat(item.pop('trading_date')))
        if key in states:
            raise ValueError("duplicate verified state identity")
        states[key] = item
    actions = load_actions(refs['actions'])
    if not {event.instrument_id for event in actions.events}.issubset(raw_refs):
        raise ValueError("raw registry omitted company-action codes")
    commission = CostConfig(**UNIFIED_FEES)
    resolver = build_cost_resolver(commission=commission)

    def fee(day, code, shares, price):
        return sum(AShareCostModel(resolver(day, code)).calculate(Side.BUY, shares * price))

    def effective_ca(day):
        return ((event.instrument_id, event.ex_date) for event in actions.events if event.ex_date <= day)

    inputs = DynamicInputs(calendar, ca_lookup=effective_ca, fee_estimator=fee,
                           fee_identity={'version': 'historical_T_buy_v1', 'commission': commission.model_dump(mode='json')},
                           source_identity={'spec': spec, 'files': source_hashes})
    factory = DynamicStrategyFactory(inputs, end, policy)
    write(out / 'input_identity.json', {'spec': spec, 'source_files': source_hashes, 'execution_H': reviewed_sha,
        'installed_core': {'version': backtest_core.__version__, 'origin': str(core_root), 'sources': core_sources},
        'python': {'executable': sys.executable, 'version': sys.version},
        'scientific_metadata_status': 'DECLARED_INPUT_NOT_RETRAINING_OR_SOURCE_PIT_PROOF',
        'formal_actual': False, 'study_complete_claimed': False})
    outcome = run_cnn_backtest(pred_cache=cache, parquet_path=str(refs['predictions']), mode='target',
        execution_calendar=execution, evaluation_end=end, raw_market_path=raw,
        verified_execution_states=states, corporate_action_provider=actions, period_id=spec['fold'],
        execution_config=ExecutionConfig(execution_mode='t1_open', final_liquidation='mark'),
        initial_capital=1_000_000.0, corporate_action_tax_policy='pretax', **UNIFIED_FEES,
        cost_config_resolver=resolver, strategy_factory=factory, extra_observers=(factory,),
        maintain_main_missing_signals=True, coordinated_terminal=True,
        ledger_path=out / 'ledger.jsonl', raw_trades_path=out / 'trades_raw.jsonl')
    write_cnn_result(outcome, out / 'result')
    with (out / 'decisions.jsonl').open('x', encoding='utf-8') as handle:
        strategy = factory.strategy
        if strategy is None:
            raise ValueError("dynamic factory did not construct its strategy")
        for row in strategy.trace:
            handle.write(json.dumps(row, allow_nan=False, default=default_json) + '\n')
    if head() != reviewed_sha or source_hashes != {name: sha(ROOT / name) for name in SOURCE_FILES}:
        raise ValueError("execution source changed")
    if core_sources != {str(path.relative_to(core_root)): sha(path) for path in core_root.rglob('*.py')}:
        raise ValueError("installed core source changed")
    for reference in [spec[name] for name in refs] + list(raw_refs.values()):
        checked_file(reference)
    write(out / 'run.json', {'status': 'ACCOUNT_RETURNED_NOT_INDEPENDENTLY_AUDITED',
        'strategy_config_identity': outcome.provenance['strategy_config_identity'],
        'metrics': dict(outcome.account_evaluation), 'end_state': outcome.end_state,
        'account_semantics': outcome.account_semantics, 'buffer_evaluation': outcome.buffer_evaluation,
        'policy_role': 'primary' if policy.confirmation_days == 3 else 'neighbour', 'primary_confirmation_days': 3,
        'formal_actual': False, 'zero_mark_sensitivity': 'NOT_VERIFIED', 'study_complete_claimed': False})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True, help='pinned prepared spec; no source preparation')
    parser.add_argument('--generation', required=True)
    parser.add_argument('--confirmation-days', type=int, choices=(2, 3, 4), default=3)
    parser.add_argument('--execute', action='store_true', help='requires separate account/resource authorization')
    parser.add_argument('--reviewed-code-sha')
    args = parser.parse_args(argv)
    spec = read(args.input)
    science = {'seed': 42, 'train_protocol': 'half_year', 'label_mode': 'excess', 'target': 'open_open',
               'horizon': 10, 'features': 80, 'normalize': 'relative'}
    if any(spec.get(key) != value for key, value in science.items()):
        raise ValueError("prepared signals must declare the unchanged frozen scientific configuration")
    if (not re.fullmatch(r'F(?:[1-9]|10)', spec['fold']) or spec['seed'] != 42
            or spec['train_protocol'] != 'half_year' or not re.fullmatch(r'[A-Za-z0-9_-]{1,80}', args.generation)):
        raise ValueError("expected the fixed half_year seed42 fold and a safe generation")
    plan = {'status': 'PLAN_ONLY', 'fold': spec['fold'], 'confirmation_days': args.confirmation_days,
            'primary': args.confirmation_days == 3, 'whole_policy_comparison': True,
            'cross_fold_selection': False, 'formal_actual': False, 'accounts_started': 0}
    if not args.execute:
        print(json.dumps(plan, sort_keys=True))
        return 0
    if not args.reviewed_code_sha or not re.fullmatch(r'[0-9a-f]{40}', args.reviewed_code_sha):
        raise ValueError("--execute requires the exact reviewed committed code SHA")
    import psutil

    from backtest.cnn_adapter.dynamic_targets import DynamicPolicy
    from scripts.research.halfyear_cpu_contract import CpuReplayGuard

    base = ROOT / 'tmp/dynamic_position'
    base.mkdir(parents=True, exist_ok=True)
    if base.resolve() != base.absolute():
        raise ValueError("dynamic output ancestor must not be a redirected path")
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
        if min(memory) < 4 * 1024**3:
            raise ValueError("startup memory gate below four GiB")
        with CpuReplayGuard() as guard:
            execute(spec, out, DynamicPolicy(args.confirmation_days), args.reviewed_code_sha)
            guard.assert_clean()
    finally:
        os.close(descriptor)
        lock.unlink()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
