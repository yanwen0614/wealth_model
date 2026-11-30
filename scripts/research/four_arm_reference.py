"""Fail-closed per-fold study bindings and immutable G-A evidence references."""
from pathlib import Path

from scripts.research import four_arm_study as study


def canonical(path):
    return str(Path(path).resolve()).casefold()


def bind_sources(plan, fold, workset):
    study.validate_plan(plan)
    shared = plan['descriptor']['source_identity']
    study.require(workset['codes'] == shared['fold_codes'][fold], 'fold workset codes differ')
    expected = {canonical(k): v for k, v in shared['files'].items()}
    study.require(len(expected) == len(shared['files']), 'duplicate canonical source')
    study.require({canonical(v.get('resolved', k)) for k, v in workset['files'].items()} ==
                  {canonical(k) for k in shared['fold_files'][fold]}, 'fold source file set differs')
    for name, actual in workset['files'].items():
        wanted = expected.get(canonical(actual.get('resolved', name)))
        if wanted is None:
            raise ValueError('source outside frozen shared workset')
        for key in ('exists', 'sha256') if actual['exists'] else ('exists',):
            study.require(actual.get(key) == wanted.get(key), 'shared source content drift: ' + name)


def bind_inputs(plan, fold, inputs, code):
    study.validate_plan(plan)
    study.require(inputs['metadata']['fold'] == fold, 'fold input mismatch')
    entry = plan['descriptor']['inputs'][fold]
    root = Path(inputs['source_repo'])
    checkpoint = Path(inputs['metadata']['checkpoint'])
    checkpoint = checkpoint if checkpoint.is_absolute() else root / checkpoint
    identity_path = Path(inputs['metadata']['train_identity']['source_run_identity'])
    identity_path = identity_path if identity_path.is_absolute() else root / identity_path
    roles = {'preds': inputs['preds'], 'metadata': Path(inputs['preds']).with_name('preds_meta.json'),
             'checkpoint': checkpoint, 'identity': identity_path, 'config': checkpoint.parent / 'config.json'}
    study.require(all(canonical(entry['artifacts'][k]['path']) == canonical(v) for k, v in roles.items()),
                  'artifact role or checkpoint/config root mismatch')
    actual_hashes = {canonical(k): v for k, v in inputs['hashes'].items()}
    for kind, artifact in entry['artifacts'].items():
        path = Path(artifact['path']).resolve(strict=True)
        study.require(study.sha(path) == artifact['sha256'], 'planned artifact drift: ' + kind)
        if kind != 'config':
            study.require(actual_hashes.get(canonical(path)) == artifact['sha256'], 'input replacement: ' + kind)
    cfg = study.read_json(entry['artifacts']['config']['path'])
    study.require(study.science(cfg) == entry['science'], 'science config drift')
    study.require({k: inputs['run_identity'][k] for k in study.RUN_SETTINGS} == entry['run_settings'],
                  'run identity science mismatch')
    study.require(inputs['run_identity']['seed'] == entry['seed'], 'run identity seed')
    inputs['hashes'][str(Path(entry['artifacts']['config']['path']).resolve())] = entry['artifacts']['config']['sha256']
    study.require(inputs['run_identity']['git_head'] == entry['training_head'], 'training head drift')
    reused = code.get('reused_gate', code)
    expected = plan['descriptor']
    study.require(reused['dependency_versions']['backtest-core'] == expected['core']['version'], 'core version')
    study.require(reused['dependency_versions'] == expected['core']['dependencies'], 'dependency versions drift')
    study.require(reused['core_installed_sources'] == expected['core']['sources'] and
                  reused['core_wheels'] == expected['core']['wheels'], 'core fingerprint drift')
    files = {**reused['files'], **code.get('driver_files', {})}
    study.require(files == expected['execution_files'], 'frozen execution code coverage mismatch')


def load_reference(root, expected_manifest_sha):
    root = Path(root).resolve(strict=True)
    manifest = root / 'manifest.json'
    study.require(study.sha(manifest) == expected_manifest_sha, 'reference manifest replaced')
    original_files = study.read_json(manifest)['files']
    files = {k.replace('\\', '/'): v for k, v in original_files.items()}
    study.require(len(files) == len(original_files), 'reference path alias collision')
    for relative, digest in files.items():
        path = (root / relative).resolve(strict=True)
        study.require(path.is_relative_to(root) and path.is_file(), 'reference path escaped')
        study.require(study.sha(path) == digest, 'reference file drift: ' + relative)
    required = {'verdict.json', 'plan.json', 'input_identity.json', 'code_identity.json',
                'execution_context.json', 'execution_inputs.json', 'runtime_identity.json',
                'comparison.json', 'A/run.json', 'A/nav.jsonl', 'A/ledger.jsonl',
                'A/trades_raw.jsonl', 'A/orders.jsonl', 'A/all_snapshots.jsonl', 'A_report.json', 'A_union.json'}
    required |= {'A_deg/run.json', 'A_deg/nav.jsonl', 'A_deg/ledger.jsonl', 'A_deg/trades_raw.jsonl',
                 'A_deg/orders.jsonl', 'A_deg_union.json'}
    study.require(required <= set(files), 'G-A reference lacks full raw evidence')
    for arm in ('A', 'A_deg'):
        study.require(any(p.startswith(arm + '/result/') and p.endswith('/trades.parquet') for p in files),
                      'G-A ResultStore missing: ' + arm)
    saved = {key: study.read_json(root / key) for key in required if key.endswith('.json')}
    verdict = saved['verdict.json']
    study.require(verdict['verdict'] == 'PASS' and verdict['completion'] == 'COMPLETE' and
                  verdict['runtime_identity_ok'] is True and verdict['comparison_ok'] is True,
                  'G-A incomplete or failed')
    study.require(saved['runtime_identity.json']['identity_ok'] is True and
                  saved['A/run.json']['strategy_factory'] is None, 'G-A runtime identity invalid')
    return root, files, saved


def bind_reference(root, manifest_sha, plan, fold, inputs, code):
    from scripts.research.four_arm_proof import verify_gate1
    root, files, saved = verify_gate1(plan, fold, {'root': str(root), 'manifest_sha256': manifest_sha}, code)
    expected_generation = plan['nodes'][fold + ':G-A']['generation']
    study.require(root.name == expected_generation, 'G-A generation replacement')
    study.require(saved['plan.json']['fold'] == plan['descriptor']['inputs'][fold]['fold'], 'G-A wrong fold')
    study.require(saved['plan.json']['study_plan_sha256'] == plan['plan_sha256'], 'G-A different plan')
    study.require(saved['plan.json']['A_deg_policy'] == plan['policies']['A_deg'], 'G-A wrong policy')
    study.require({canonical(k): v for k, v in saved['input_identity.json']['hashes'].items()} ==
                  {canonical(k): v for k, v in inputs['hashes'].items()}, 'G-A input mismatch')
    study.require(saved['code_identity.json'] == code['reused_gate'], 'G-A execution code/core differs')
    study.require(saved['execution_context.json']['A'] == saved['execution_context.json']['A_deg'], 'G-A context differs')
    study.require(saved['comparison.json']['ok'] is True and
                  saved['A_report.json']['coverage_complete'] is True, 'G-A comparison/coverage incomplete')
    report = {**saved['A_report.json'], 'union': saved['A_union.json'], 'generation_complete': True}
    study.require(study.economics(report)[0], 'G-A A raw report incomplete; cannot reuse')
    bind_sources(plan, fold, saved['execution_inputs.json'])
    for relative, checksum in files.items():
        inputs['hashes'][str((root / relative).resolve())] = checksum
    inputs['hashes'][str(root / 'manifest.json')] = manifest_sha
    return {'status': 'BOUND_PER_FOLD_BAND10', 'root': str(root), 'files': files,
            'manifest_sha256': manifest_sha, 'saved': saved, 'fold': fold,
            'plan_sha256': plan['plan_sha256'], 'study_plan': plan,
            'runtime_input_manifest_sha256': files['execution_inputs.json'],
            'execution_context_sha256': files['execution_context.json']}


def request_plan(args, inputs, code, stage):
    study.require(bool(args.study_plan), 'F2-F10 require a frozen study plan')
    plan = study.validate_plan(study.read_json(args.study_plan))
    study.require(args.fold in study.FOLDS[1:], 'study execution supports remaining F2-F10 only')
    node = args.fold + (':G-A' if stage == 'gate1' else ':B')
    study.require(args.generation == plan['nodes'][node]['generation'], 'planned generation replacement')
    if stage == 'four_arm':
        study.require(args.replay_a == (plan['a_mode'] == 'replay'), 'A reuse/replay mode differs from plan')
    bind_inputs(plan, args.fold, inputs, code)
    return plan
