"""Serial owned tiny-fixture gate with application data guard and measured resource evidence."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import threading
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from scripts.research.dynamic_context_prepare import owned_process

ROOT = Path(__file__).resolve().parents[2]
PREFIX = 'tests.unit.backtest.'
GROUPS = {
    'policy': ['test_dynamic_targets', 'test_dynamic_inputs', 'test_dynamic_position', 'test_dynamic_entry'],
    'core': ['test_dynamic_core_contract'],
    'study': ['test_dynamic_study', 'test_dynamic_source_certify', 'test_dynamic_artifact_consumption',
               'test_dynamic_evidence_contracts', 'test_dynamic_prepare_contract'],
    'source': ['test_dynamic_source_certify', 'test_dynamic_empty_wal', 'test_dynamic_prepare_contract'],
    'closure': ['test_dynamic_evidence_contracts'],
    'regress': ['test_cnn_adapter_runner', 'test_execution_audit'],
}


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')


def sources():
    paths = set((ROOT / 'scripts/research').glob('dynamic*.py'))
    paths.add(ROOT / 'data/schema.py')
    paths.update((ROOT / 'tests/unit/backtest').glob('*dynamic*.py'))
    paths.update(ROOT / ('backtest/cnn_adapter/' + name + '.py') for name in
                 ('dynamic_targets', 'dynamic_inputs', 'dynamic_position', 'runner', 'execution_audit'))
    paths.update(ROOT / ('tests/unit/backtest/' + name + '.py') for name in GROUPS['regress'])
    return {path.relative_to(ROOT).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest() for path in sorted(paths)}


def child(group):
    import unittest

    from tests.unit.backtest.dynamic_test_guard import install

    print(json.dumps({'application_guard': install(ROOT)}), flush=True)
    suite = unittest.defaultTestLoader.loadTestsFromNames([PREFIX + name for name in GROUPS[group]])
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    print(json.dumps({'testsRun': result.testsRun, 'failures': len(result.failures), 'errors': len(result.errors),
                      'skipped': len(result.skipped), 'torch_loaded': 'torch' in sys.modules}), flush=True)
    return 0 if result.wasSuccessful() and 'torch' not in sys.modules else 1


def run_group(group, out, command, budget, timeout):
    import psutil

    available = []
    for _ in range(3):
        available.append(psutil.virtual_memory().available)
        time.sleep(5)
    write(out / (group + '_startup.json'), {'samples': available, 'interval_seconds': 5, 'minimum_bytes': 4 * 1024**3})
    if min(available) < 4 * 1024**3:
        return {'group': group, 'status': 'STARTUP_BLOCKED_NO_CHILD', 'child_exit_code': None}
    metrics: dict[str, Any] = {'rss_tree_peak_sampled': 0, 'host_min_available': min(available), 'violations': [], 'tree_samples': []}
    threads = []

    def started(process):
        def monitor_body():
            begin = time.monotonic()
            while process.poll() is None:
                entries = []
                try:
                    base = psutil.Process(process.pid)
                    for item in [base, *base.children(recursive=True)]:
                        try:
                            entries.append({'pid': item.pid, 'created': item.create_time(), 'argv': item.cmdline(),
                                            'rss': item.memory_info().rss})
                        except (psutil.NoSuchProcess, psutil.AccessDenied):
                            pass
                except psutil.NoSuchProcess:
                    pass
                rss = sum(item['rss'] for item in entries)
                metrics['rss_tree_peak_sampled'] = max(metrics['rss_tree_peak_sampled'], rss)
                metrics['host_min_available'] = min(metrics['host_min_available'], psutil.virtual_memory().available)
                metrics['tree_samples'].append({'elapsed': time.monotonic() - begin, 'processes': entries})
                if rss > budget or time.monotonic() - begin > timeout:
                    metrics['violations'].append('TREE_RSS_OVER_BUDGET' if rss > budget else 'TIMEOUT')
                    for record in reversed(entries):
                        try:
                            item = psutil.Process(record['pid'])
                            if item.create_time() == record['created']:
                                item.kill()
                        except (psutil.NoSuchProcess, psutil.AccessDenied):
                            pass
                    break
                time.sleep(.2)

        def monitor():
            try:
                monitor_body()
            except Exception as exc:  # noqa: BLE001
                metrics['violations'].append('MONITOR_ERROR:' + repr(exc))
                if process.poll() is None:
                    process.kill()
        thread = threading.Thread(target=monitor, daemon=True)
        thread.start()
        threads.append(thread)

    owner = owned_process(command, ROOT, out / (group + '.stdout'), out / (group + '.stderr'), on_started=started)
    for thread in threads:
        thread.join(timeout=2)
    record = {'group': group, **owner, **metrics, 'budget_bytes': budget, 'timeout_seconds': timeout,
              'status': 'PASS' if owner['child_exit_code'] == 0 and not metrics['violations'] else 'FAIL'}
    write(out / (group + '_owner.json'), record)
    return record


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--child-group', choices=GROUPS)
    parser.add_argument('--run-id')
    parser.add_argument('--groups', nargs='+', choices=[*GROUPS, 'types'], default=[*GROUPS, 'types'])
    args = parser.parse_args(argv)
    if args.child_group:
        return child(args.child_group)
    import psutil

    if not args.run_id or not args.run_id.replace('_', '').replace('-', '').isalnum():
        raise ValueError('safe unique run ID required')
    head = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    if subprocess.check_output(['git', 'status', '--porcelain'], cwd=ROOT).strip():
        raise ValueError('freeze a clean candidate before tests')
    before = sources()
    out = ROOT / 'tmp' / args.run_id
    out.mkdir(exist_ok=False)
    temporary = out / 'temps'
    temporary.mkdir()
    os.environ['TMP'] = os.environ['TEMP'] = str(temporary)
    write(out / 'STARTED.json', {'owner_pid': os.getpid(), 'owner_created': psutil.Process().create_time(), 'H': head,
        'source_sha256': before, 'groups': args.groups, 'started_utc': datetime.now(UTC).isoformat()})
    records = []
    for group in args.groups:
        write(out / 'STATUS.json', {'phase': group, 'completed_groups': [row['group'] for row in records], 'owner_pid': os.getpid()})
        if group == 'types':
            include = [str(ROOT / name) for name in before if name.startswith('scripts/research/') or
                       name.startswith('tests/unit/backtest/dynamic_') or name in
                       ('tests/unit/backtest/test_dynamic_artifact_consumption.py', 'tests/unit/backtest/test_dynamic_evidence_contracts.py',
                         'tests/unit/backtest/test_dynamic_prepare_contract.py', 'tests/unit/backtest/test_dynamic_empty_wal.py')]
            config = out / 'pyrightconfig.json'
            write(config, {'include': include, 'typeCheckingMode': 'basic', 'pythonVersion': '3.12', 'pythonPlatform': 'Windows',
                'venvPath': 'D:/code/cnn_full_20260905/cnn', 'venv': '.venv', 'extraPaths': [str(ROOT)]})
            command = [sys.executable, '-B', '-m', 'pyright', '--project', str(config)]
            budget, timeout = 1024**3, 120
        else:
            command = [sys.executable, '-B', '-u', '-m', 'scripts.research.dynamic_fixture_gate', '--child-group', group]
            budget, timeout = 512 * 1024**2, 60
        record = run_group(group, out, command, budget, timeout)
        record['source_stable'] = before == sources()
        record['H_stable'] = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip() == head
        records.append(record)
        print(json.dumps({key: record.get(key) for key in ('group', 'status', 'pid', 'child_exit_code', 'rss_tree_peak_sampled')}), flush=True)
        if record['status'] == 'STARTUP_BLOCKED_NO_CHILD' or not record['source_stable'] or not record['H_stable']:
            break
    clean = not subprocess.check_output(['git', 'status', '--porcelain'], cwd=ROOT).strip()
    okay = len(records) == len(args.groups) and clean and all(row['status'] == 'PASS' and row['source_stable'] and row['H_stable'] for row in records)
    write(out / 'REPORT.json', {'status': 'PASS' if okay else 'FAIL', 'H': head, 'source_sha256': before, 'clean_after': clean,
        'groups': records, 'real_source_or_training_authorized': False, 'application_guard_not_OS_sandbox': True})
    write(out / 'STATUS.json', {'phase': 'IDLE', 'status': 'PASS' if okay else 'FAIL', 'owner_pid': os.getpid()})
    return 0 if okay else 1


if __name__ == '__main__':
    raise SystemExit(main())
