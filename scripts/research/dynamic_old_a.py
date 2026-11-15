"""从旧A封存输入与认证父副本重算共享context；不运行账户、不导动态政策。"""
from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

from scripts.research import dynamic_position_study as study
from scripts.research.dynamic_context_prepare import ROOT, context_builder, dump_states, owned_process, reference
from scripts.research.dynamic_evidence_contracts import approved_manifest, bind_source_payload, git_blob
from scripts.research.dynamic_position_artifacts import json_value, write


def old_payloads(anchor):
    root = Path(anchor['root']).resolve(strict=True)
    manifest_ref = anchor['manifest']
    study.require(study.checked(manifest_ref) == root / 'manifest.json', 'old A manifest/root differs')
    declared = study.read(root / 'manifest.json')['files']
    expected = {name.replace('\\', '/'): value for name, value in declared.items()}
    names = ('execution_context.json', 'execution_inputs.json', 'input_identity.json', 'code_identity.json',
             'A/run.json', 'A/result/manifest.json', 'A/result/metrics.json')
    refs = {'manifest': manifest_ref}
    for name in names:
        path = root / name
        value = expected[name]
        checksum = value['sha256'] if isinstance(value, dict) else value
        refs[name] = {'path': str(path), 'sha256': checksum}
        study.checked(refs[name])
    return {name: study.read(refs[name]['path']) for name in names}, refs


def reconstruct(recipe, inheritance, fold, out, approval_ref):
    from scripts.research.dynamic_evidence_contracts import preload_schema

    preload_schema()
    import numpy as np
    from backtest_core.contracts.config import CostConfig

    from backtest.cnn_adapter.common import UNIFIED_FEES
    from scripts.research.dynamic_position_run import load_scores

    approval = approved_manifest(approval_ref, 'consumer')
    for name in approval['sources']:
        bind_source_payload(approval, name, ROOT / name)
    certificate = study.read(study.checked(inheritance['certification']))
    source = study.check_source_inheritance(inheritance, certificate['raw_provider_path'], [])
    closure = certificate['closure_files']
    spec = study.read(closure[fold + '/prepared']['certified_path'])
    for role in ('predictions', 'metadata', 'config', 'run_identity'):
        record = closure[fold + '/' + role]
        spec['artifacts'][role] = {'path': record['certified_path'], 'sha256': record['actual_sha256']}
    spec['benchmark'] = {key: {'path': closure[fold + '/benchmark_' + key]['certified_path'],
        'sha256': closure[fold + '/benchmark_' + key]['actual_sha256']} for key in ('reference', 'snapshot')}
    old, evidence = old_payloads(recipe['old_A'][fold])
    code = old['code_identity.json'].get('reused_gate', old['code_identity.json'])
    head = study.OLD_A_H[fold]
    study.require(code['execution_git_head'] == head and code['execution_git_dirty'] is False, 'old A code identity differs')
    for relative in ('backtest/cnn_adapter/ca/raw_execution_states.py', 'scripts/research/walkforward_actions.py',
                     'backtest/cnn_adapter/common.py', 'backtest/cnn_adapter/historical_costs.py'):
        study.require((ROOT / relative).read_bytes().replace(b'\r\n', b'\n') == git_blob(head, relative).replace(b'\r\n', b'\n'),
                      'old shared context implementation differs: ' + relative)
    import ast

    def builder_ast(raw):
        nodes = ast.parse(raw).body
        return ast.dump(next(node for node in nodes if isinstance(node, ast.FunctionDef) and node.name == 'build_fold_execution_context'),
                        include_attributes=False)

    study.require(builder_ast((ROOT / 'scripts/research/walkforward_eval.py').read_text(encoding='utf-8')) ==
                  builder_ast(git_blob(head, 'scripts/research/walkforward_eval.py').decode()), 'old shared builder definition differs')
    by_original = {key.casefold(): value for key, value in certificate['files'].items()}
    old_inputs = old['execution_inputs.json']
    for original, value in old_inputs['files'].items():
        if value['required'] and value['exists']:
            study.require(original.casefold() in by_original and by_original[original.casefold()]['source_sha256'] == value['sha256'],
                          'old A source content differs from certified parent: ' + original)
    out.mkdir(exist_ok=False)
    with study.inherited_read_locks(source):
        curve = study.load_benchmark(spec['benchmark'])
        study.verify_benchmark_calendar(spec, curve)
        cache = load_scores(spec['artifacts']['predictions']['path'], spec)
        codes = sorted(set(map(str, cache['codes'])))
        study.require(codes == old_inputs['codes'], 'old A prediction/code workset differs')
        database_key = recipe['status_db_original'].casefold()
        database = by_original[database_key]['certified_path']
        shared = context_builder()(cache, fold_name=fold, index_dates=np.asarray(sorted(curve), dtype='datetime64[D]'),
            raw_market_dir=certificate['raw_provider_path'], status_db=database, st_policy='roster', corporate_actions=True,
            dividend_tax_policy='pretax')
        recorded = old['execution_context.json']['A']
        study.require([day.isoformat() for day in shared.calendar] == recorded['calendar'] and
                      shared.actions.fingerprint == recorded['actions_fingerprint'], 'reconstructed old A calendar/CA differs')
        stats = dump_states(out / 'shared_states.json', codes, shared.calendar, shared.calendar, shared.states, shared.states)
        write(out / 'shared_actions.json', shared.actions.events)
    provenance = old['A/result/metrics.json']['provenance']
    study.require(provenance['cost_config_source'] == 'execution_date_resolver' and
                  provenance['corporate_action_tax_policy'] == 'pretax' and float(provenance['initial_capital']) == 1_000_000,
                  'old A actual fee/tax/capital context differs')
    study.require(spec['artifacts']['predictions']['sha256'] in old['input_identity.json']['hashes'].values(), 'old A NPZ identity differs')
    study.require(any(value.get('sha256') == study.HS300_SHA and '000300.SH.parquet'.casefold() in name.casefold()
                      for name, value in old_inputs['files'].items()), 'old A lacks same-byte HS300 source identity')
    commission = CostConfig(**UNIFIED_FEES).model_dump(mode='json')
    identity = {'predictions_sha256': spec['artifacts']['predictions']['sha256'], 'raw_registry_sha256': study.REGISTRY_SHA,
        'windows': spec['windows'], 'execution_calendar': recorded['calendar'], 'states_execution_sha256': stats['shared_states_sha256'],
        'actions_sha256': study.digest(json_value(shared.actions.events)), 'cost_model': commission,
        'tax_policy': provenance['corporate_action_tax_policy'], 'execution': recorded['execution_config'],
        'valuation': 'RAW_MARK_NET_RECEIVABLES_UNLISTED', 'benchmark_source_sha256': study.HS300_SHA,
        'benchmark_curve_sha256': study.benchmark_window(curve, spec['main_dates'])['curve_sha256'], 'core_version': '0.1.3'}
    write(out / 'identity_payload.json', {'schema': 'dynamic_observed_A_identity_v1', 'producer_H': head,
        'shared_execution_identity': identity, 'evidence': evidence,
        'scope': 'RECONSTRUCTED_SHARED_CONTEXT_NOT_HISTORICAL_RUNTIME_IO',
        'benchmark_scope': 'TRUSTED_SAME_BYTE_SOURCE_RECOMPUTED_NOT_OLD_CAPTURED_CURVE'})
    report = {'schema': 'dynamic_old_A_projection_report_v1', 'artifact_status': 'PASS',
        'scope': 'OLD_A_CONTEXT_IDENTITY_RECOMPUTED', 'producer_H': head, 'consumer_H': approval['H'],
        'consumer_approval': approval_ref, 'certification_sha256': inheritance['certification']['sha256'],
        'shared_execution_identity_sha256': study.digest(identity), 'evidence_sha256': study.digest(evidence)}
    write(out / 'projection_report.json', report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--recompute-old-a', action='store_true', required=True)
    parser.add_argument('--recipe', type=Path, required=True)
    parser.add_argument('--recipe-sha', required=True)
    parser.add_argument('--certified-inheritance', type=Path, required=True)
    parser.add_argument('--consumer-approval', type=Path, required=True)
    parser.add_argument('--fold', choices=study.FOLDS, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--owned', action='store_true')
    args = parser.parse_args(argv)
    approval_ref = study.read(args.consumer_approval)
    approval = approved_manifest(approval_ref, 'consumer')
    study.require(subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip() == approval['H'], 'old A consumer H differs')
    if args.owned:
        command = [*approval['entry']['argv_prefix'], '--recompute-old-a', '--recipe', str(args.recipe), '--recipe-sha', args.recipe_sha,
            '--certified-inheritance', str(args.certified_inheritance), '--consumer-approval', str(args.consumer_approval),
            '--fold', args.fold, '--out', str(args.out)]
        owner = owned_process(command, approval.get('git_repo', ROOT), args.out.with_suffix('.stdout'), args.out.with_suffix('.stderr'))
        if owner['child_exit_code'] != 0:
            write(args.out.with_suffix('.failed_owner.json'), owner)
            return owner['child_exit_code']
        report_ref = reference(args.out / 'projection_report.json')
        report = study.read(report_ref['path'])
        owner.update({'consumer_H': approval['H'], 'report_reference': report_ref})
        owner_path = args.out / 'consumer_owner.json'
        write(owner_path, owner)
        receipt_path = args.out / 'projection_receipt.json'
        write(receipt_path, {**report, 'report_reference': report_ref, 'consumer_owner_reference': reference(owner_path)})
        identity = study.read(args.out / 'identity_payload.json')
        identity['independent_consumption'] = reference(receipt_path)
        write(args.out / 'observed_A_identity.json', identity)
        return 0
    recipe = study.read(study.checked({'path': str(args.recipe), 'sha256': args.recipe_sha}))
    reconstruct(recipe, study.read(args.certified_inheritance), args.fold, args.out, approval_ref)
    return 0
