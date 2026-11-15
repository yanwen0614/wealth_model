"""研究准备/独立消费的封存代码与真实owner契约；不导策略。"""
from __future__ import annotations

import hashlib
import re
import subprocess
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


@lru_cache(maxsize=512)
def git_blob(head, relative, repository=ROOT):
    from scripts.research.dynamic_position_study import InputBlocked

    try:
        return subprocess.check_output(['git', 'show', f'{head}:{relative}'], cwd=repository, stderr=subprocess.PIPE)
    except subprocess.CalledProcessError as exc:
        raise InputBlocked('approved H/source Git blob unavailable') from exc


@lru_cache(maxsize=16)
def source_names(head):
    from scripts.research.dynamic_position_study import InputBlocked

    try:
        files = subprocess.check_output(['git', 'ls-tree', '-r', '--name-only', head, '--', 'backtest',
            'scripts/__init__.py', 'scripts/research/__init__.py'], cwd=ROOT, text=True, stderr=subprocess.PIPE).splitlines()
    except subprocess.CalledProcessError as exc:
        raise InputBlocked('approved frozen Git H unavailable') from exc
    names = {name for name in files if name.endswith('.py') and
             (name.startswith('backtest/cnn_adapter/') or name.count('/') == 1 or name.endswith('/__init__.py'))}
    names.add('data/schema.py')
    names.update('scripts/research/' + name + '.py' for name in ('dynamic_position_consume', 'dynamic_position_study',
        'dynamic_position_run', 'dynamic_position_artifacts', 'dynamic_source_certify', 'dynamic_context_prepare',
        'dynamic_evidence_contracts', 'dynamic_account_checks', 'dynamic_sqlite_sidecar', 'dynamic_old_a', 'walkforward_folds_v2',
        'walkforward_eval', 'walkforward_actions', 'c3_union_from_ledger', 'halfyear_cpu_contract'))
    return tuple(sorted(names))


def preload_schema():
    """载入真实data.schema源码，避免非训练入口执行data包的训练重导出。"""
    import importlib.util
    import sys

    from scripts.research.dynamic_position_study import InputBlocked, module_path, require

    path = ROOT / 'data/schema.py'
    existing = sys.modules.get('data.schema')
    if existing is not None:
        require(module_path(existing).resolve() == path.resolve(), 'schema was loaded from another tree')
        return
    spec = importlib.util.spec_from_file_location('data.schema', path)
    if spec is None or spec.loader is None:
        raise InputBlocked('real schema module unavailable')
    module = importlib.util.module_from_spec(spec)
    sys.modules['data.schema'] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop('data.schema', None)
        raise


def approved_manifest(reference, role):
    from scripts.research import dynamic_position_study as study

    value = study.read(study.checked(reference))
    study.require(value['schema'] == f'dynamic_{role}_approval_v1' and value['approval'] == 'CODE_REVIEWED', 'unapproved code manifest')
    study.require(bool(re.fullmatch('[0-9a-f]{40}', value['H'])), 'approved H is not frozen')
    sources = value['sources']
    entry = value['entry']
    study.require(bool(sources) and sorted(sources) == value['required_sources'], 'incomplete approved source closure')
    study.require(tuple(sorted(sources)) == source_names(value['H']), 'approved manifest omitted necessary source entries')
    study.require(entry['source'] == entry['module'].replace('.', '/') + '.py' and entry['source'] in sources,
                  'approved entry is not in source closure')
    prefix = entry['argv_prefix']
    study.require(isinstance(prefix, list) and len(prefix) >= 3 and prefix[-2:] == ['-m', entry['module']], 'ambiguous approved entry argv')
    expected_module = 'scripts.research.' + ('dynamic_position_consume' if role == 'consumer' else 'dynamic_context_prepare')
    study.require(entry['module'] == expected_module, 'wrong approved executable entry')
    # 对共享CNN Git对象核源码；历史执行worktree可在保全后注销。
    repository = ROOT
    for relative, hashes in sources.items():
        path = Path(relative)
        study.require(not path.is_absolute() and '..' not in path.parts and '\\' not in relative, 'unsafe source entry')
        blob = git_blob(value['H'], relative, repository)
        study.require(hashlib.sha256(blob).hexdigest() == hashes['git_sha256'], 'approved H/source Git blob mismatch')
        study.require(bool(re.fullmatch('[0-9a-f]{64}', hashes['raw_sha256'])), 'missing raw source identity')
    return value


def bind_source_payload(approval, relative, path):
    from scripts.research import dynamic_position_study as study

    hashes = approval['sources'][relative]
    raw = Path(path).read_bytes()
    blob = git_blob(approval['H'], relative)
    study.require(hashlib.sha256(raw).hexdigest() == hashes['raw_sha256'] and
                  raw.replace(b'\r\n', b'\n') == blob.replace(b'\r\n', b'\n'), 'payload not associated with approved Git source')


def owned_exit(owner):
    from scripts.research.dynamic_position_study import require

    require(owner['status'] == 'OWNED_CHILD_EXITED' and type(owner['child_exit_code']) is int and owner['child_exit_code'] == 0,
            'missing real successful child exit')
    require(type(owner['pid']) is int and owner['pid'] > 0 and type(owner['parent_pid']) is int and owner['parent_pid'] > 0 and
            owner['native_creation_time'] and owner['started'] and owner['ended'] and isinstance(owner['argv'], list),
            'incomplete real native child identity')


def producer_owner(reference, root, manifest_sha, plan, node):
    from scripts.research import dynamic_position_study as study

    owner = study.read(study.checked(reference))
    owned_exit(owner)
    study.require(owner['manifest_sha256'] == manifest_sha and owner['node'] == node and
                  owner['plan_sha256'] == plan['plan_sha256'] and owner['producer_H'] == plan['descriptor']['execution_H'] and
                  Path(owner['artifact_root']).resolve() == root.resolve(), 'producer owner/output identity differs')
    command = owner['argv']
    study.require('scripts.research.dynamic_position_run' in command and '--execute' in command and
                  command[command.index('--node') + 1] == node and command[command.index('--generation') + 1] == root.name and
                  command[command.index('--reviewed-code-sha') + 1] == plan['descriptor']['execution_H'], 'producer owner argv differs')
    return owner


def validate_receipt(plan, reference, expected_node):
    from scripts.research import dynamic_position_study as study

    study.require(expected_node in plan['nodes'], 'receipt node is outside canonical study')
    envelope_path = study.checked(reference)
    envelope = study.read(envelope_path)
    study.require(envelope.get('schema') == 'dynamic_consumption_receipt_v1' and
                  {'report_reference', 'consumer_owner_reference'}.issubset(envelope), 'not an independently owned receipt envelope')
    report_ref = envelope['report_reference']
    report_path = study.checked(report_ref)
    report = study.read(report_path)
    study.require(report['schema'] == 'dynamic_consumption_report_v1' and report['artifact_status'] == 'PASS' and
                  report['node'] == expected_node and report['plan_sha256'] == plan['plan_sha256'] and
                  report['producer_H'] == plan['descriptor']['execution_H'] and report['producer_exit_code'] == 0 and
                  report['economic_status'] in ('PASS', 'FAIL'), 'consumer report identity/state differs')
    approval_ref = plan['descriptor']['consumer_approval']
    approval = approved_manifest(approval_ref, 'consumer')
    study.require(report['consumer_H'] == approval['H'] and report['consumer_approval'] == approval_ref and
                  report['consumer_source_sha256'] == approval['sources'][approval['entry']['source']]['raw_sha256'],
                  'consumer report not from approved frozen code')
    root = Path(report['artifact_root']).resolve(strict=True)
    study.require(not report_path.is_relative_to(root) and not envelope_path.is_relative_to(root) and
                  Path(report['output_report_path']).resolve() == report_path, 'consumer output source is producer data or wrong file')
    manifest_path = root / 'manifest.json'
    study.require(study.sha(manifest_path) == report['manifest_sha256'], 'receipt producer manifest changed')
    manifest = study.read(manifest_path)
    study.require(manifest['node'] == expected_node and manifest['producer_H'] == report['producer_H'], 'receipt wrong producer output')
    producer_owner(report['owner_reference'], root, report['manifest_sha256'], plan, expected_node)
    owner_path = study.checked(envelope['consumer_owner_reference'])
    study.require(not owner_path.is_relative_to(root), 'consumer owner is inside producer root')
    owner = study.read(owner_path)
    owned_exit(owner)
    study.require(owner['schema'] == 'dynamic_owned_consumer_exit_v1' and owner['report_reference'] == report_ref and
                  owner['consumer_H'] == approval['H'] and owner['node'] == expected_node and
                  owner['plan_sha256'] == plan['plan_sha256'] and owner['manifest_sha256'] == report['manifest_sha256'],
                  'real consumer owner/report binding differs')
    command = owner['argv']
    prefix = approval['entry']['argv_prefix']
    study.require(command[:len(prefix)] == prefix and command[command.index('--reviewed-consumer-sha') + 1] == approval['H'] and
                  Path(command[command.index('--out') + 1]).resolve() == report_path and
                  Path(command[command.index('--root') + 1]).resolve() == root and
                  command[command.index('--manifest-sha') + 1] == report['manifest_sha256'], 'consumer actual entry/output argv differs')
    study.require(report['final_source_content_proof'] is ('--verify-certified-content' in command), 'final proof lacks actual consumer argv')
    owner_input_ref = study.read(Path(command[command.index('--owner-ref') + 1]))
    study.require(owner_input_ref == report['owner_reference'], 'consumer actually used another producer owner input')
    return report


def seal_receipt(plan, report_reference, consumer_owner_reference, out):
    """仅真实caller在Popen.wait后调用；receipt不反写producer或consumer report。"""
    from scripts.research import dynamic_position_study as study
    from scripts.research.dynamic_position_artifacts import write

    report = study.read(study.checked(report_reference))
    value = {'schema': 'dynamic_consumption_receipt_v1', 'report_reference': report_reference,
             'consumer_owner_reference': consumer_owner_reference}
    write(out, value)
    ref = {'path': str(out.resolve()), 'sha256': study.sha(out)}
    validate_receipt(plan, ref, report['node'])
    return ref


def old_a_audit(identity):
    from scripts.research import dynamic_position_study as study

    audit = study.read(study.checked(identity['independent_consumption']))
    approval = approved_manifest(audit['consumer_approval'], 'consumer')
    report_ref = audit['report_reference']
    report_path = study.checked(report_ref)
    report = study.read(report_path)
    study.require(report['schema'] == 'dynamic_old_A_projection_report_v1' and audit['artifact_status'] == 'PASS' and
                  audit['scope'] == 'OLD_A_CONTEXT_IDENTITY_RECOMPUTED' and
                  audit['producer_H'] == identity['producer_H'] and audit['consumer_H'] == approval['H'] and
                  audit['shared_execution_identity_sha256'] == study.digest(identity['shared_execution_identity']) and
                  audit['evidence_sha256'] == study.digest(identity['evidence']), 'old A independent projection report differs')
    study.require(all(audit[key] == value for key, value in report.items()), 'old A report was altered by receipt')
    owner = study.read(study.checked(audit['consumer_owner_reference']))
    owned_exit(owner)
    study.require(owner['report_reference'] == report_ref and owner['consumer_H'] == approval['H'], 'old A owner output differs')
    command = owner['argv']
    prefix = approval['entry']['argv_prefix']
    study.require(command[:len(prefix)] == prefix and '--recompute-old-a' in command and
                  Path(command[command.index('--out') + 1]).resolve() == report_path.parent,
                  'old A actual independent entry/output differs')
    return audit
