"""基于同字节本地父副本准备context；独立worker，不运行账户/训练。"""
from __future__ import annotations

import argparse
import ast
import json
import os
import subprocess
import sys
from datetime import UTC, date, datetime
from pathlib import Path
from typing import TYPE_CHECKING, cast

if TYPE_CHECKING:
    from backtest.cnn_adapter.ca.corporate_actions import CorporateActionProvider

from scripts.research import dynamic_position_study as study
from scripts.research.dynamic_evidence_contracts import approved_manifest, bind_source_payload
from scripts.research.dynamic_position_artifacts import json_value, write

ROOT = Path(__file__).resolve().parents[2]


def reference(path):
    return {'path': str(Path(path).resolve()), 'sha256': study.sha(path)}


def context_builder():
    """编译原文件的原类/函数/常量；不执行其推理/Torch顶层imports。"""
    from collections.abc import Mapping
    from dataclasses import dataclass
    from types import ModuleType
    from typing import Any

    import numpy as np
    import pandas as pd
    from backtest_core.contracts.config import ExecutionConfig

    from backtest.cnn_adapter.ca.raw_execution_states import RawExecutionStateLookup
    from scripts.research.walkforward_actions import build_execution_calendar, load_action_bundle

    path = ROOT / 'scripts/research/walkforward_eval.py'
    parsed = ast.parse(path.read_text(encoding='utf-8'))
    names = {'FoldExecutionContext', 'build_fold_execution_context', 'TERMINAL_BUFFER_DAYS',
             'DIVIDEND_TAX_POLICIES', 'DEFAULT_DIVIDEND_TAX_POLICY'}
    selected = []
    for node in parsed.body:
        name = getattr(node, 'name', None)
        if isinstance(node, ast.Assign):
            name = getattr(node.targets[0], 'id', None)
        elif isinstance(node, ast.AnnAssign):
            name = getattr(node.target, 'id', None)
        if name in names:
            selected.append(node)
    study.require(len(selected) == len(names), 'approved context builder definitions incomplete')
    module = ModuleType('_dynamic_original_context_builder')
    sys.modules[module.__name__] = module
    module.__dict__.update({'np': np, 'pd': pd, 'date': date, 'Any': Any, 'Mapping': Mapping,
        'dataclass': dataclass, 'ExecutionConfig': ExecutionConfig, 'RawExecutionStateLookup': RawExecutionStateLookup,
        'build_execution_calendar': build_execution_calendar, 'load_action_bundle': load_action_bundle})
    future = ast.parse('from __future__ import annotations').body
    exec(compile(ast.Module(body=future + selected, type_ignores=[]), str(path), 'exec'), module.__dict__)
    return module.__dict__['build_fold_execution_context']


def owned_process(command, cwd, stdout_path, stderr_path, on_started=None):
    """仅Popen实际持有者产生exit；native创建时间来自该process handle。"""
    import ctypes
    from ctypes import wintypes

    study.require(os.name == 'nt', 'owned preparation uses native Windows process identity')
    start = datetime.now(UTC).isoformat()
    with stdout_path.open('xb') as stdout, stderr_path.open('xb') as stderr:
        child = subprocess.Popen(command, cwd=cwd, stdout=stdout, stderr=stderr)
        times = [wintypes.FILETIME() for _ in range(4)]
        get_times = ctypes.windll.kernel32.GetProcessTimes
        get_times.argtypes = (wintypes.HANDLE, *([ctypes.POINTER(wintypes.FILETIME)] * 4))
        okay = get_times(wintypes.HANDLE(int(getattr(child, '_handle'))), *(ctypes.byref(value) for value in times))
        native = (times[0].dwHighDateTime << 32) | times[0].dwLowDateTime if okay else None
        if on_started is not None:
            on_started(child)
        code = child.wait()
    study.require(native is not None, 'native process creation time unavailable; no valid owner')
    return {'status': 'OWNED_CHILD_EXITED', 'pid': child.pid, 'parent_pid': os.getpid(),
        'native_creation_time': str(native), 'argv': command, 'started': start,
        'ended': datetime.now(UTC).isoformat(), 'child_exit_code': code}


def history_start(db, codes, first, last):
    import sqlite3

    earliest = first
    with sqlite3.connect(f'file:{Path(db).as_posix()}?mode=ro', uri=True) as connection:
        for offset in range(0, len(codes), 400):
            part = codes[offset:offset + 400]
            marks = ','.join('?' for _ in part)
            value = connection.execute('select min(股权登记日) from dividend where 方案进度 = ? '
                f'and 除权除息日 between ? and ? and 证券代码 in ({marks})',
                ['3', int(first.strftime('%Y%m%d')), int(last.strftime('%Y%m%d')), *part]).fetchone()[0]
            if value is not None:
                text = str(int(value))
                earliest = min(earliest, date(int(text[:4]), int(text[4:6]), int(text[6:8])))
    connection.close()
    return earliest


def dump_states(path, codes, calendar, execution, shared, historical):
    """按code查询LRU，使用本地scratch排序；不把全部code-day留在RAM。"""
    import hashlib
    import sqlite3

    scratch = path.with_suffix('.scratch.sqlite')
    count = 0
    selected = set(execution)
    with sqlite3.connect(scratch) as connection:
        connection.execute('create table states(day text, code text, payload text, shared integer, primary key(day,code))')
        for code in codes:
            batch = []
            for day in calendar:
                lookup = shared if day in selected else historical
                state = lookup.get((code, day))
                study.require(state is not None, f'actual execution state missing: {code} {day}')
                row = {'instrument_id': code, 'trading_date': day.isoformat(), **dict(state)}
                payload = json.dumps(json_value(row), sort_keys=True, separators=(',', ':'), allow_nan=False)
                batch.append((day.isoformat(), code, payload, int(day in selected)))
            connection.executemany('insert into states values (?,?,?,?)', batch)
            count += len(batch)
        connection.commit()
        shared_hash = hashlib.sha256(b'[')
        shared_count = 0
        with path.open('x', encoding='utf-8') as handle:
            handle.write('[')
            for index, (payload, is_shared) in enumerate(connection.execute('select payload,shared from states order by day,code')):
                handle.write((',' if index else '') + payload)
                if is_shared:
                    shared_hash.update(((',' if shared_count else '') + payload).encode())
                    shared_count += 1
            handle.write(']')
        shared_hash.update(b']')
    connection.close()
    scratch.unlink()
    return {'state_rows': count, 'shared_rows': shared_count, 'shared_states_sha256': shared_hash.hexdigest(),
            'memory_strategy': 'CODE_MAJOR_LRU_WITH_LOCAL_SQLITE_SORT', 'peak_memory_bytes': None}


def prepared_spec(fold, artifacts, curve, benchmark, raw_root, inheritance, generator):
    window = study.windows(fold)
    market = sorted(curve)
    main = [day for day in market if window['test_start'] <= day <= window['test_end']]
    first, last = market.index(main[0]), market.index(main[-1])
    study.require(first >= 20 and len(market) > last + 3, 'actual market history/buffer missing')
    execution = [market[first - 1], *main, *market[last + 1:last + 4]]
    study.require(execution[-1] <= '2026-09-30', 'prepared consumption exceeds cutoff')
    return {'schema': 'dynamic_prepared_v1', 'fold': fold, 'windows': window, 'seed': 42,
        'signal_start': window['test_start'], 'evaluation_end': window['test_end'], 'train_protocol': 'half_year',
        'label_mode': 'excess', 'target': 'open_open', 'horizon': 10, 'features': 80, 'normalize': 'relative',
        'dataset_end': '2026-09-30', 'artifacts': artifacts, 'calendar': market, 'main_dates': main,
        'execution_calendar': execution, 'trend_history': market[first - 20:first], 'raw_market_path': str(raw_root),
        'provider_window': {'signal_start': main[0], 'signal_end': main[-1], 'execution_end': execution[-1], 'history_bars': 20},
        'inheritance': inheritance, 'benchmark': benchmark, 'context_generator': generator}


def prepare_fold(recipe, stage, fold, out, approval_ref, parent_stage_ref):
    from scripts.research.dynamic_evidence_contracts import preload_schema

    preload_schema()
    import numpy as np

    from backtest.cnn_adapter.ca.raw_execution_states import RawExecutionStateLookup
    from backtest.cnn_adapter.ca.raw_market_inputs import read_raw_market_inputs
    from scripts.research.dynamic_position_run import load_scores
    from scripts.research.walkforward_actions import load_action_bundle

    approval = approved_manifest(approval_ref, 'context_generator')
    for name in approval['sources']:
        bind_source_payload(approval, name, ROOT / name)
    study.require(subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip() == approval['H'],
                  'prepare worker not at approved frozen H')
    paths = study.validate_closure_paths(Path(stage['generation_root']), stage['payloads'])
    locks = {'files': {name: {'exists': True, 'access_path': str(path),
        'stat_at_content_pass': stage['payloads'][name]['certified_stat']} for name, path in paths.items()}}
    out.mkdir(exist_ok=False)
    artifacts = stage['artifacts'][fold]
    benchmark = stage['benchmark']
    with study.inherited_read_locks(locks):
        curve = study.load_benchmark(benchmark)
        spec = prepared_spec(fold, artifacts, curve, benchmark, stage['raw_market_path'], recipe['inheritance'], approval_ref)
        with np.load(artifacts['predictions']['path'], allow_pickle=False) as source:
            spec['raw_codes'] = sorted(set(map(str, source['codes'])))
        cache = load_scores(artifacts['predictions']['path'], spec)
        codes = sorted(set(map(str, cache['codes'])))
        spec['raw_codes'] = codes
        builder = context_builder()
        shared = builder(cache, fold_name=fold, index_dates=np.asarray(sorted(curve), dtype='datetime64[D]'),
            raw_market_dir=stage['raw_market_path'], status_db=stage['status_db'], st_policy='roster',
            corporate_actions=True, dividend_tax_policy='pretax')
        execution = tuple(map(date.fromisoformat, spec['execution_calendar']))
        study.require(shared.calendar == execution, 'shared builder changed original anchor/main/buffer calendar')
        history = tuple(map(date.fromisoformat, spec['trend_history']))
        start = history_start(stage['status_db'], codes, history[0], execution[-1])
        bundle = load_action_bundle(db_path=stage['status_db'], raw_dir=stage['raw_market_path'], codes=codes,
                                    start=start, end=execution[-1], include_corporate_actions=True)
        historical = RawExecutionStateLookup(stage['raw_market_path'], calendar=history, roster=bundle.roster,
                                            st_policy='roster', ex_references=bundle.ex_references)
        state_dates = tuple(sorted(set(history + execution)))
        stats = dump_states(out / 'states.json', codes, state_dates, execution, shared.states, historical)
        shared_events = {event.event_id: event for event in shared.actions.events}
        # include_corporate_actions=True 构造 provider；事件构造器拒绝缺失 ex_date。
        provider = cast('CorporateActionProvider', bundle.provider)
        history_events = {event.event_id: event for event in provider.events if cast(date, event.ex_date) >= history[0]}
        for key, event in shared_events.items():
            study.require(key in history_events, 'history derivation omitted shared action')
            left = cast(dict[str, object], json_value(event))
            right = cast(dict[str, object], json_value(history_events[key]))
            study.require({k: v for k, v in left.items() if k != 'source_snapshot_hash'} ==
                          {k: v for k, v in right.items() if k != 'source_snapshot_hash'}, 'shared/history CA economic fields differ')
            history_events[key] = event
        write(out / 'actions.json', shared.actions.events)
        write(out / 'actions_history.json', sorted(history_events.values(), key=lambda value: value.event_id))
        write(out / 'benchmark_curve.json', curve)
        prefixes = {}
        for code in codes:
            raw = read_raw_market_inputs(Path(stage['raw_market_path']) / f'{code}.parquet', instrument_id=code,
                signal_start=date.fromisoformat(spec['main_dates'][0]), signal_end=date.fromisoformat(spec['main_dates'][-1]),
                execution_end=execution[-1], history_bars=20, allow_empty_window=True)
            first = min((row.trading_date for row in raw.records), default=None)
            complete = first is not None and first <= history[0] and len(raw.history) >= 20
            prefixes[code] = {'status': 'HAS_REQUIRED_PREFIX' if complete else 'MISSING_RAW_HISTORY',
                'first_record': first.isoformat() if first else None, 'rows_before_main': len(raw.history)}
    refs = {key: reference(out / (key + '.json')) for key in ('states', 'actions', 'actions_history', 'benchmark_curve')}
    spec.update(refs)
    seal = {'schema': 'dynamic_prepared_context_v1', 'generator_H': approval['H'], 'generator_manifest': approval_ref,
        'generator_files': {name: {'path': str(ROOT / name), 'sha256': value['raw_sha256']} for name, value in approval['sources'].items()},
        'source_registry_sha256': study.REGISTRY_SHA, 'parent_source_stage': parent_stage_ref, 'artifacts': refs,
        'provider_window': spec['provider_window'], 'raw_codes': codes, 'state_dates': [day.isoformat() for day in state_dates],
        'ca_history': {'complete': True, 'start': history[0].isoformat(), 'end': execution[-1].isoformat(), 'bundle_start': start.isoformat()},
        'raw_prefix': prefixes, 'shared_actions_fingerprint': shared.actions.fingerprint, 'state_statistics': stats}
    write(out / 'payload.json', {'spec': spec, 'seal': seal})
    return reference(out / 'payload.json')


def prepare_all(recipe_ref, stage_ref, out):
    """source certification caller owns ten serial preparation workers and writes real seals after exit."""
    recipe = study.read(study.checked(recipe_ref))
    approval_ref = recipe['context_generator']
    approval = approved_manifest(approval_ref, 'context_generator')
    out.mkdir(exist_ok=False)
    approval_input = out / 'generator_approval_ref.json'
    write(approval_input, approval_ref)
    folds = {}
    for fold in study.FOLDS:
        destination = out / fold
        command = [*approval['entry']['argv_prefix'], '--recipe', recipe_ref['path'], '--recipe-sha', recipe_ref['sha256'],
            '--parent-stage', stage_ref['path'], '--parent-stage-sha', stage_ref['sha256'],
            '--generator-approval', str(approval_input), '--fold', fold, '--out', str(destination)]
        owner = owned_process(command, approval.get('git_repo', ROOT), out / (fold + '.stdout'), out / (fold + '.stderr'))
        if owner['child_exit_code'] != 0:
            write(out / (fold + '_failed_owner.json'), owner)
            study.require(False, f'{fold} preparation child failed; preserve attempt')
        payload = study.read(destination / 'payload.json')
        seal, spec = payload['seal'], payload['spec']
        owner.update({'generator_H': approval['H'], 'artifacts': seal['artifacts'], 'parent_stage': stage_ref})
        owner_path = destination / 'prepare_owner.json'
        write(owner_path, owner)
        seal.update({'owner': reference(owner_path), 'producer_exit_code': owner['child_exit_code'],
                     'argv': command, 'output_dir': str(destination.resolve())})
        seal_path = destination / 'context_seal.json'
        write(seal_path, seal)
        spec['context_seal'] = reference(seal_path)
        spec_path = destination / 'prepared.json'
        write(spec_path, spec)
        study.verify_context(spec)
        folds[fold] = reference(spec_path)
    return {'schema': 'dynamic_certification_closure_v1', 'training_inventory': recipe['training_inventory'], 'folds': folds}


def main(argv=None):
    arguments = list(sys.argv[1:] if argv is None else argv)
    if '--approval-candidate' in arguments:
        return approval_candidate(arguments)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--recipe', type=Path, required=True)
    parser.add_argument('--recipe-sha', required=True)
    parser.add_argument('--parent-stage', type=Path, required=True)
    parser.add_argument('--parent-stage-sha', required=True)
    parser.add_argument('--generator-approval', type=Path, required=True)
    parser.add_argument('--fold', choices=study.FOLDS, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args(arguments)
    recipe = study.read(study.checked({'path': str(args.recipe), 'sha256': args.recipe_sha}))
    stage_ref = {'path': str(args.parent_stage), 'sha256': args.parent_stage_sha}
    stage = study.read(study.checked(stage_ref))
    study.require(stage['status'] == 'PARENT_BYTES_CERTIFIED_NOT_COMPLETE' and stage['registry_sha256'] == study.REGISTRY_SHA,
                  'prepare worker lacks certified parent bytes')
    approval_ref = study.read(args.generator_approval)
    study.require(approval_ref == recipe['context_generator'], 'worker invoked with wrong generator approval')
    prepare_fold(recipe, stage, args.fold, args.out, approval_ref, stage_ref)
    study.require('torch' not in sys.modules, 'context preparation unexpectedly imported Torch')
    return 0


def approval_candidate(argv):
    import hashlib

    from scripts.research.dynamic_evidence_contracts import git_blob, source_names

    parser = argparse.ArgumentParser(description='emit unreviewed frozen source manifest; no data reads')
    parser.add_argument('--approval-candidate', required=True, help='exact frozen CNN Git H')
    parser.add_argument('--role', choices=('consumer', 'context_generator'), required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args(argv)
    names = source_names(args.approval_candidate)
    sources = {}
    for name in sorted(names):
        raw, blob = (ROOT / name).read_bytes(), git_blob(args.approval_candidate, name)
        study.require(raw.replace(b'\r\n', b'\n') == blob.replace(b'\r\n', b'\n'), 'candidate does not describe frozen source')
        sources[name] = {'raw_sha256': hashlib.sha256(raw).hexdigest(), 'git_sha256': hashlib.sha256(blob).hexdigest()}
    module = 'scripts.research.' + ('dynamic_position_consume' if args.role == 'consumer' else 'dynamic_context_prepare')
    write(args.out, {'schema': f'dynamic_{args.role}_approval_v1', 'approval': 'UNREVIEWED_CANDIDATE',
        'H': args.approval_candidate, 'git_repo': str(ROOT), 'required_sources': sorted(names), 'sources': sources,
        'entry': {'module': module, 'source': module.replace('.', '/') + '.py', 'argv_prefix': [sys.executable, '-B', '-m', module]}})
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
