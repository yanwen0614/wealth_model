"""固定30节点与prepared契约；纯元数据校验，不启动账户或导入策略。"""
from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Iterable
from contextlib import contextmanager
from datetime import date
from pathlib import Path
from types import ModuleType

from scripts.research.walkforward_folds_v2 import get_fold_v2_for_protocol

FOLDS = tuple(f'F{number}' for number in range(1, 11))
ORDER = tuple(f'K{k}:{fold}' for k in (3, 2, 4) for fold in FOLDS)
ARTIFACTS = ('predictions', 'metadata', 'checkpoint', 'config', 'run_identity')
PREP_SHA = 'b9ca1187688303b2981067da84d987185e0bd773ead16deb862704537c8156c5'
REGISTRY_SHA = 'c31bc28d6c2e9272a2dd83a19a9dc5049709e894c4831e838eec634009284bac'
INPUT_MANIFEST_SHA = 'd8c1f133af4ed081d53cb68d8971a7e28c48342ddc5aaf89a135823be2e5ad9d'
INPUT_INVENTORY_SHA = '44ad79646395cf06b717717d766ba1abeb13c66ae884732853ad0a61a2f9c7b7'
HS300_SHA = '3b0fa1b8df3e24bbb26c7262447232b8c0418e105b863867a0729f1b4109edde'
HS300_REF_SHA = 'db06ae7a90ff991b9445f8030351fe900a32415b0c898b837a92d7b93ec39089'
OLD_A_H = {'F1': 'c5bb8e334d9ac0fbca1ff6bb1f9b1943c494c694',
           **{f'F{n}': '7da388071b8d58eeccf1ae281b4f2d7a1c103ea4' for n in range(2, 11)}}
POLICY = {'policy_version': 'dynamic_position_v1', 'entry_rank': 10, 'exit_rank': 600,
    'entry_weight': 0.05, 'confirmed_weight': 0.10, 'profit_threshold': 0.10,
    'trend_days': 20, 'weak_days': 2, 'lot_size': 100, 'max_holdings': 10, 'portfolio_top_n': 10,
    'fresh_mark': 'raw_T_equals_view_v1', 'ca': 'invalidate_nonzero_no_add_v1', 'retry': 'terminal_new_id_v1',
    'terminal': 'single_book_zero_target_v1', 'half': 'sell_floor_half_lot_v1',
    'confirmation': 'first_positive_fill_close_v1', 'budget': 'fees_in_reference_v1'}


class InputBlocked(ValueError):
    """缺来源/覆盖/不变性证据；不能降级成已验证。"""


def require(condition, message):
    if not condition:
        raise InputBlocked(message)


def module_path(module: ModuleType) -> Path:
    filename = module.__file__
    if filename is None:
        raise TypeError('module file path is required')
    return Path(filename)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def sha(path):
    with Path(path).open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def reference(value):
    require(isinstance(value, dict) and bool(value.get('path')) and
            bool(re.fullmatch('[0-9a-f]{64}', value.get('sha256', ''))), 'missing file/SHA reference')
    return value


def make_plan(descriptor):
    require(descriptor['schema'] == 'dynamic_descriptor_v1', 'descriptor schema')
    require(bool(re.fullmatch('[A-Za-z0-9_-]{1,60}', descriptor['study_id'])), 'unsafe study id')
    require(bool(re.fullmatch('[0-9a-f]{40}', descriptor['execution_H'])), 'execution H is not frozen')
    require(descriptor['execution_H'] not in ('7da388071b8d58eeccf1ae281b4f2d7a1c103ea4',
            'cf43dce79fda223d31d024bb18b988b5bf4be369',
            'c9f2dd9db35ff6c41ff1d8083519767f53768623'), 'new research wiring requires its new execution H')
    require(set(descriptor['folds']) == set(FOLDS), 'exact ten folds required')
    require(descriptor['dataset']['end'] == '2026-09-30' and descriptor['dataset']['row_count'] == 12404539,
            'wrong inherited dataset snapshot')
    reference(descriptor['dataset']['source_seal'])
    require(descriptor['environment']['core_version'] == '0.1.3', 'core version changed')
    reference(descriptor['consumer_approval'])
    require(bool(descriptor['environment']['core_sources']) and bool(descriptor['execution_files']), 'missing code/core seal')
    require(descriptor['inheritance']['origin_manifest']['sha256'] == PREP_SHA and
            descriptor['inheritance']['registry']['sha256'] == REGISTRY_SHA, 'untrusted prep5144 origin')
    require(descriptor['training_inventory']['manifest']['sha256'] == INPUT_MANIFEST_SHA and
            descriptor['training_inventory']['inventory']['sha256'] == INPUT_INVENTORY_SHA, 'untrusted fifty-input origin')
    require(descriptor['benchmark']['snapshot']['sha256'] == HS300_SHA and
            descriptor['benchmark']['reference']['sha256'] == HS300_REF_SHA, 'untrusted HS300 source')
    for value in descriptor['execution_files'].values():
        reference(value)
    for value in descriptor['environment']['core_sources'].values():
        reference(value)
    fees = []
    for key in ('2', '3', '4'):
        value = policy_identity(descriptor['policy_identities'][key], int(key))
        fees.append(value['reference_fee_model'])
    require(fees[0] == fees[1] == fees[2], 'K neighbours changed fee configuration')
    nodes = {}
    for fold in FOLDS:
        supplied = descriptor['folds'][fold]
        require(supplied['windows'] == windows(fold) and supplied['seed'] == 42, 'three-window/seed drift')
        require(set(supplied['artifacts']) == set(ARTIFACTS), 'incomplete five-artifact chain')
        for item in supplied['artifacts'].values():
            reference(item)
        reference(supplied['prepared'])
        reference(supplied['context_generator'])
    for ordinal, node in enumerate(ORDER):
        kpart, fold = node.split(':')
        k = int(kpart[1:])
        nodes[node] = {'node': node, 'ordinal': ordinal, 'fold': fold, 'K': k,
            'role': 'primary' if k == 3 else 'neighbour', 'windows': windows(fold),
            'prepared': descriptor['folds'][fold]['prepared'], 'artifacts': descriptor['folds'][fold]['artifacts'],
            'context_generator': descriptor['folds'][fold]['context_generator'],
            'policy_identity': descriptor['policy_identities'][str(k)],
            'policy_sha256': digest(descriptor['policy_identities'][str(k)]),
            'generation_prefix': f'{descriptor["study_id"]}_{kpart}_{fold}',
            'requires': [] if not ordinal else [ORDER[ordinal - 1]], 'state': 'NOT_EXECUTED'}
    payload = {'schema': 'dynamic_plan_v1', 'descriptor': descriptor, 'order': list(ORDER), 'nodes': nodes,
        'primary_K': 3, 'denominator_per_K': 10, 'accounts': 30, 'cross_fold_selection': False,
        'technical_failure': 'PAUSE_PRESERVE_NEW_ATTEMPT', 'economic_failure': 'KEEP_AND_CONTINUE',
        'claims': {'formal_actual': False, 'node_fresh_content_certification': False,
                   'once_fresh_source_certification_required': bool(descriptor['inheritance'].get('certification')),
                   'certification_verified_by_plan_only': False, 'fresh_sample': False,
                   'same_training_H': False, 'single_mechanism_attribution': False, 'continuous_account': False}}
    return {**payload, 'plan_sha256': digest(payload)}


def validate_plan(plan):
    require(make_plan(plan['descriptor']) == plan, 'plan mutation or missing canonical node')
    return plan


def dates(values: Iterable[str], label: str) -> tuple[date, ...]:
    result = tuple(date.fromisoformat(value) for value in values)
    require(bool(result) and result == tuple(sorted(set(result))), label + ' must be nonempty sorted distinct dates')
    return result


def checked(value):
    reference(value)
    path = Path(value['path']).resolve(strict=True)
    require(path.is_file() and sha(path) == value['sha256'], 'changed pinned file: ' + str(path))
    return path


def windows(fold):
    return get_fold_v2_for_protocol(fold, 'half_year').as_dict()


def policy_identity(value, k):
    require(set(value) == set(POLICY) | {'confirmation_days', 'reference_fee_model'}, 'incomplete policy identity')
    require(all(type(value[key]) is type(expected) and value[key] == expected for key, expected in POLICY.items()),
            'policy changed outside the fixed K neighbour')
    require(type(value['confirmation_days']) is int and value['confirmation_days'] == k, 'wrong K')
    require(value['reference_fee_model'].get('version') == 'historical_T_buy_v1', 'reference fee model')
    digest(value)
    return value


def validate_prepared(spec, plan, node):
    validate_plan(plan)
    expected = plan['nodes'][node]
    require(spec['schema'] == 'dynamic_prepared_v1' and spec['fold'] == expected['fold'], 'prepared schema/fold')
    fold = expected['windows']
    require(spec['windows'] == fold and spec['signal_start'] == fold['test_start'] and
            spec['evaluation_end'] == fold['test_end'], 'declared window was shortened/changed')
    science = {'seed': 42, 'train_protocol': 'half_year', 'label_mode': 'excess', 'target': 'open_open',
               'horizon': 10, 'features': 80, 'normalize': 'relative', 'dataset_end': '2026-09-30'}
    require(all(spec.get(key) == value for key, value in science.items()), 'prepared scientific identity')
    market = dates(spec['calendar'], 'market calendar')
    main: tuple[date, ...] = tuple(day for day in market if fold['test_start'] <= day.isoformat() <= fold['test_end'])
    if len(main) < 2 or list(map(date.isoformat, main)) != spec['main_dates']:
        raise InputBlocked('main calendar coverage')
    start, end = market.index(main[0]), market.index(main[-1])
    require(start >= 20 and len(market) > end + 3, 'missing trend history/anchor/buffer')
    history, buffer = market[start - 20:start], market[end + 1:end + 4]
    execution = (history[-1], *main, *buffer)
    require(execution[-1] <= date(2026, 9, 30), 'consumption exceeds research data cutoff')
    require(tuple(spec['execution_calendar']) == tuple(day.isoformat() for day in execution), 'anchor/buffer not exact')
    require(spec['trend_history'] == [day.isoformat() for day in history], 'trend history not exact twenty market days')
    provider = {'signal_start': main[0].isoformat(), 'signal_end': main[-1].isoformat(),
                'execution_end': buffer[-1].isoformat(), 'history_bars': 20}
    require(spec['provider_window'] == provider, 'actual runner provider cache window differs')
    require(spec['artifacts'] == expected['artifacts'], 'prepared prediction/training references differ')
    require(spec['context_generator'] == expected['context_generator'], 'prepared generator approval differs from fixed plan')
    require(spec['inheritance'] == plan['descriptor']['inheritance'], 'prepared source inheritance differs')
    require(all(spec['benchmark'][key]['sha256'] == plan['descriptor']['benchmark'][key]['sha256']
                for key in ('reference', 'snapshot')), 'prepared benchmark content differs')
    for key in ('states', 'actions', 'actions_history', 'context_seal', 'benchmark_curve'):
        reference(spec[key])
    require(bool(spec['raw_codes']) and spec['raw_codes'] == sorted(set(spec['raw_codes'])), 'raw code workset')
    return {'main_dates': list(spec['main_dates']), 'buffer_dates': [day.isoformat() for day in buffer],
            'anchor': history[-1].isoformat(), 'trend_history': spec['trend_history'], 'provider_window': provider}


def validate_training(spec, *, verify_large=True):
    """只读取五个声明文件；不读取parquet或训练/标签。大文件核验仅在获准窗口。"""
    refs = spec['artifacts']
    paths = {key: checked(refs[key]) for key in ARTIFACTS if verify_large or key not in ('checkpoint', 'predictions')}
    meta, identity, config = (read(paths[key]) for key in ('metadata', 'run_identity', 'config'))
    fold = spec['windows']
    for saved in (meta['train_identity'], identity):
        require(saved['fold'] == fold and saved['fold_set'] == 'v2' and saved['train_protocol'] == 'half_year',
                'training fold/protocol differs')
        for kind in ('train', 'val', 'test'):
            require(saved[kind + '_window']['start'] == fold[kind + '_start'] and
                    saved[kind + '_window']['end'] == fold[kind + '_end'], 'training three-window mismatch')
    require(identity['seed'] == config['SEED'] == 42 and identity['featurenum'] == 80 and
            identity['seq_len'] == 60 and identity['normalize'] == 'relative' and identity['predicted_horizon'] == 10
            and identity['label_mode'] == 'excess', 'training science mismatch')
    require(identity['test_window']['read'] is False, 'training declaration reports reading test')
    require(meta['completed'] is True and meta['coverage'] == 'full_calendar' and meta['sampling'] == 'none'
            and meta['purpose'] == 'trading_inference' and meta['require_labels'] is False, 'prediction mode')
    require(meta['preds_sha256'] == refs['predictions']['sha256'] and
            meta['checkpoint_sha256'] == refs['checkpoint']['sha256'] and
            meta['train_identity_sha256'] == refs['run_identity']['sha256'] ==
            meta['train_identity']['source_run_identity_sha256'], 'NPZ/checkpoint/run identity hash chain')
    require(meta['train_identity']['source_train_git_head'] == identity['git_head'], 'training H mismatch')
    require(meta['declared_window']['start'] == fold['test_start'] and meta['declared_window']['end'] == fold['test_end'],
            'metadata declared window mismatch')
    require(sorted(meta['per_day_counts']) == spec['main_dates'] and
            meta['first_signal_date'] == spec['main_dates'][0] and meta['last_signal_date'] == spec['main_dates'][-1],
            'prediction day coverage missing')
    preprocessing = config['preprocessing']
    require(preprocessing['featurenum'] == 80 and len(preprocessing['feature_cols_out']) == 80 and
            config['NORMALIZE'] == 'relative' and config['HORIZON'] == 10, 'config F80/normalization mismatch')
    require(identity['parquet']['row_count'] == 12404539 and '20260930' in identity['parquet']['path'] and
             identity['parquet']['size'] == meta['parquet_size'], 'dataset cutoff/identity mismatch')
    require(meta['label_mode'] == config['LABEL_MODE'] == 'excess' and meta['horizon'] == 10 and
            meta['y_ret_type'] == 'open_open' and config['SEQ_LEN'] == 60, 'signal/label identity mismatch')
    require(all(config[kind.upper() + '_' + edge.upper()] == fold[kind + '_' + edge]
                for kind in ('train', 'val') for edge in ('start', 'end')), 'config train/val mismatch')
    return {'training_H': identity['git_head'], 'artifacts': refs,
            'scope': 'HASH_CHAIN_AND_DECLARATIONS_NOT_RUNTIME_IO_OR_RETRAIN_PROOF'}


def file_stat(path):
    value = Path(path).stat()
    return {'size': value.st_size, 'mtime_ns': value.st_mtime_ns, 'dev': value.st_dev, 'ino': value.st_ino}


def verify_training_inventory(plan, spec):
    origin = plan['descriptor']['training_inventory']
    manifest = read(checked(origin['manifest']))
    inventory_path = checked(origin['inventory'])
    entries = {item['path']: item for item in manifest['files']}
    require(entries[inventory_path.name]['sha256'] == INPUT_INVENTORY_SHA, 'inventory not sealed by original manifest')
    inventory = read(inventory_path)['files']
    aliases = {'predictions': 'preds', 'metadata': 'meta', 'config': 'config',
               'run_identity': 'identity', 'checkpoint': 'checkpoint'}
    for key, suffix in aliases.items():
        prior = inventory[spec['fold'] + '/' + suffix]
        current = spec['artifacts'][key]
        require(prior['exists'] is True and prior['stable'] is True and prior['before'] == prior['after'],
                'original input content pass was not stable')
        path = Path(current['path']).resolve(strict=True)
        require(current['sha256'] == prior['sha256'], 'input content reference differs from fifty-input seal')
        certified = spec['inheritance'].get('certification')
        if certified and key != 'checkpoint':
            witness = read(checked(certified))['closure_files'][spec['fold'] + '/' + key]
            require(witness['original_path'].casefold() == prior['canonical_path'].casefold() and
                    path == Path(witness['certified_path']).resolve(strict=True) and
                    witness['actual_sha256'] == prior['sha256'] and file_stat(path) == witness['certified_stat'],
                    'certified training mapping/content/stat differs')
            continue
        require(path == Path(prior['canonical_path']).resolve(strict=True), 'input original path changed')
        actual = file_stat(path)
        require(all(actual[name] == prior['after'][name] for name in actual), 'local input stat drift')
    return {'status': 'INHERITED_FIFTY_FILE_CONTENT_SEAL_STAT_UNCHANGED', 'fresh_content_certification': False}


def check_source_inheritance(inheritance, raw_root, codes):
    if inheritance.get('certification'):
        return check_materialized(inheritance, raw_root, codes)
    require(inheritance['origin_manifest']['sha256'] == PREP_SHA and
             inheritance['registry']['sha256'] == REGISTRY_SHA, 'unknown prep5144 origin')
    require(isinstance(inheritance.get('stat_seal'), dict), 'BLOCKED: no trusted content-time stat/continuity seal')
    manifest_path = checked(inheritance['origin_manifest'])
    manifest = read(manifest_path)
    bound = {item['path'].replace('\\', '/'): item for item in manifest['files']}
    require(bound['producer/source_registry_identified.json']['sha256'] == REGISTRY_SHA, 'registry origin not sealed')
    registry = read(checked(inheritance['registry']))
    require('files' in registry and len(registry['files']) == 5144, 'unsupported/incomplete original registry format')
    seal = read(checked(inheritance['stat_seal']))
    require(seal['schema'] == 'dynamic_inherited_stat_v1' and seal['registry_sha256'] == REGISTRY_SHA and
            seal['origin_manifest_sha256'] == PREP_SHA, 'stat seal not bound to content origin')
    require(seal['basis'] == 'STAT_AT_ORIGINAL_CONTENT_PASS' and len(seal['files']) == 5144,
            'BLOCKED: later unbound stat observations are not original content identity')
    reference(seal['content_pass_evidence'])
    checked(seal['content_pass_evidence'])
    require(set(seal['files']) == set(registry['files']), 'stat/source coverage differs')
    for name, prior in registry['files'].items():
        witness = seal['files'][name]
        require(witness['sha256'] == prior.get('sha256') and witness['exists'] == prior['exists'], 'stat/content identity differs')
        access = Path(witness['access_path'])
        if not prior['exists']:
            require(not access.exists(), 'new optional WAL/journal or source appeared')
            continue
        require(witness['access_path'] == prior['path'] and
                witness['resolved_path'].casefold() == prior['resolved'].casefold(), 'source mapping differs from origin')
        require(access.resolve(strict=True) == Path(witness['resolved_path']).resolve(strict=True), 'provider access remapped')
        require(file_stat(access) == witness['stat_at_content_pass'], 'inherited source stat changed')
    root = Path(raw_root).resolve(strict=True)
    resolved = {Path(item['resolved_path']).resolve(strict=True) for item in seal['files'].values() if item['exists']}
    require(all((root / f'{code}.parquet').resolve(strict=True) in resolved for code in codes), 'provider raw workset not inherited')
    return {'mode': 'INHERITED_CONTENT_IDENTITY_NOT_FRESH_CERTIFICATION', 'files': seal['files'],
            'origin_manifest_sha256': PREP_SHA, 'source_registry_sha256': REGISTRY_SHA, 'raw_content_rehashes': 0}


def verify_context(spec):
    from scripts.research.dynamic_evidence_contracts import approved_manifest, bind_source_payload, owned_exit

    paths = {key: checked(spec[key]) for key in ('states', 'actions', 'actions_history', 'context_seal', 'benchmark_curve')}
    seal = read(paths['context_seal'])
    approval = approved_manifest(spec['context_generator'], 'context_generator')
    require(seal['generator_manifest']['sha256'] == spec['context_generator']['sha256'] and
            seal['generator_H'] == approval['H'] and set(seal['generator_files']) == set(approval['sources']),
            'context generator is not the approved complete source closure')
    require(seal['schema'] == 'dynamic_prepared_context_v1' and type(seal['producer_exit_code']) is int and
            seal['producer_exit_code'] == 0,
            'context lacks actual successful preparation owner')
    require(bool(seal['generator_files']) and bool(re.fullmatch('[0-9a-f]{40}', seal['generator_H'])), 'generator identity')
    certificate = spec['inheritance'].get('certification')
    certificate_data = read(checked(certificate)) if certificate else {}
    closure = certificate_data.get('closure_files', {})
    if certificate_data.get('parent_source_stage'):
        require(seal['parent_source_stage']['sha256'] == certificate_data['parent_source_stage']['sha256'],
                'context prepared from another certified parent stage')

    def context_reference(key, original):
        if not certificate:
            return checked(original)
        witness = closure[spec['fold'] + '/' + key]
        require(witness['original_path'].casefold() == str(Path(original['path']).resolve()).casefold() and
                witness['actual_sha256'] == original['sha256'], 'context evidence mapping changed')
        return checked({'path': witness['certified_path'], 'sha256': witness['actual_sha256']})

    for name, value in seal['generator_files'].items():
        source_path = context_reference('generator_' + digest(name), value)
        bind_source_payload(approval, name, source_path)
    require(seal['source_registry_sha256'] == REGISTRY_SHA, 'context source lineage differs')
    owner = read(context_reference('context_owner', seal['owner']))
    owned_exit(owner)
    command = owner['argv']
    prefix = approval['entry']['argv_prefix']
    require(command == seal['argv'] and command[:len(prefix)] == prefix and
            Path(command[command.index('--out') + 1]).resolve() == Path(seal['output_dir']).resolve() and
            command[command.index('--parent-stage-sha') + 1] == seal['parent_source_stage']['sha256'] == owner['parent_stage']['sha256'],
            'preparation actual entry/argv/output does not match approved generator')
    require(owner['status'] == 'OWNED_CHILD_EXITED' and type(owner['child_exit_code']) is int and
            owner['child_exit_code'] == 0 and owner['generator_H'] == seal['generator_H'] and
            owner['artifacts'] == seal['artifacts'] and owner['pid'] > 0 and owner['native_creation_time'] and
            owner['argv'] and owner['started'] and owner['ended'], 'context lacks actual preparation child ownership')
    for key in ('states', 'actions', 'actions_history', 'benchmark_curve'):
        require(seal['artifacts'][key]['sha256'] == spec[key]['sha256'], 'context payload not generator-sealed')
        if seal['artifacts'][key] != spec[key]:
            require(spec['inheritance'].get('certification'), 'context remapped without byte certification')
            witness = read(checked(spec['inheritance']['certification']))['closure_files'][spec['fold'] + '/' + key]
            require(witness['original_path'].casefold() == str(Path(seal['artifacts'][key]['path']).resolve()).casefold() and
                    Path(spec[key]['path']).resolve() == Path(witness['certified_path']).resolve() and
                    witness['actual_sha256'] == spec[key]['sha256'], 'remapped context lacks exact-byte parent')
    require(seal['provider_window'] == spec['provider_window'] and seal['raw_codes'] == spec['raw_codes'],
            'context provider/workset mismatch')
    expected_dates = sorted(set(spec['trend_history'] + spec['execution_calendar']))
    require(seal['state_dates'] == expected_dates and seal['ca_history']['complete'] is True and
            seal['ca_history']['start'] <= expected_dates[0] and seal['ca_history']['end'] >= expected_dates[-1],
            'missing state or CA historical coverage')
    require(set(seal['raw_prefix']) == set(spec['raw_codes']), 'missing per-code raw prefix evidence')
    for prefix in seal['raw_prefix'].values():
        require(prefix['status'] in ('HAS_REQUIRED_PREFIX', 'LISTED_LATER', 'MISSING_RAW_HISTORY'), 'unknown prefix state')
        if prefix['status'] == 'HAS_REQUIRED_PREFIX':
            require(prefix['first_record'] <= spec['trend_history'][0] and prefix['rows_before_main'] >= 20,
                    'provider prefix too short')
    return paths, seal


def check_materialized(inheritance, raw_root, codes):
    """继承一次fresh认证；每格只检查本地mapping/stat与锁，不读远端。"""
    import stat

    from scripts.research.dynamic_source_certify import registry_files
    from scripts.research.dynamic_sqlite_sidecar import validate_certificate

    registry = registry_files(inheritance)
    certificate_path = checked(inheritance['certification'])
    certificate = read(certificate_path)
    complete = read(certificate_path.parent / 'COMPLETE.json')
    require(complete['status'] == 'COMPLETE' and complete['certificate_sha256'] == inheritance['certification']['sha256'],
            'certification was not atomically published COMPLETE')
    require(not (certificate_path.parent / 'certification_failure.json').exists(), 'failed certification generation')
    require(certificate['schema'] == 'dynamic_source_certification_v1' and
            certificate['status'] == 'CONTENT_MATERIALIZED' and certificate['fresh_content_certification'] is True,
            'missing successful once-only fresh materialization')
    require(certificate['origin_manifest_sha256'] == PREP_SHA and certificate['registry_sha256'] == REGISTRY_SHA,
            'fresh certificate changed original data identity')
    validate_certificate(inheritance, registry, certificate)
    owner = read(checked(inheritance['certification_owner']))
    require(owner['status'] == 'OWNED_CHILD_EXITED' and type(owner['child_exit_code']) is int and owner['child_exit_code'] == 0 and
            owner['certificate_sha256'] == inheritance['certification']['sha256'] and owner['pid'] > 0 and
            owner['native_creation_time'] and owner['argv'] and owner['started'] and owner['ended'],
            'fresh certification lacks a real successful process owner receipt')
    require(owner['generator_H'] == certificate['generator_H'] == complete['generator_H'] and
            'scripts.research.dynamic_source_certify' in owner['argv'] and '--execute-materialize' in owner['argv'],
            'fresh certification owner has wrong code/operation')
    command = owner['argv']
    require(Path(command[command.index('--generation') + 1]).resolve() == certificate_path.parent.resolve(),
            'certification process actually targeted another generation')
    required = {key: row for key, row in registry.items() if row['required']}
    require(set(certificate['files']) == set(required) and certificate['required_count'] == len(required),
            'fresh certification required-source coverage differs')
    require(certificate['optional_sources_copied'] == 0, 'unexpected optional source expansion')
    files, provider_paths = {}, {}
    base = certificate_path.parent.resolve(strict=True)
    for original, prior in required.items():
        witness = certificate['files'][original]
        require(witness['original_path'] == original and witness['original_resolved'] == prior['resolved'] and
                witness['source_sha256'] == witness['declared_sha256'] == witness['certified_sha256'] == prior['sha256'],
                'certified bytes differ from original sealed source')
        require(witness['source_before'] == witness['opened_identity'] == witness['source_after'] and
                witness['bytes_read'] == witness['source_before']['size'] and witness['source_reads'] == 1,
                'unstable fresh certification read')
        path = Path(witness['certified_path']).resolve(strict=True)
        require(path == (base / witness['relative_path']).resolve(strict=True) and path.is_relative_to(base) and
                path.is_file() and not path.stat().st_mode & stat.S_IWRITE,
                'materialized source is redirected/outside generation/writable')
        require(file_stat(path) == witness['certified_stat'], 'materialized source stat changed; do not implicitly recertify')
        files[original] = {'access_path': str(path), 'resolved_path': str(path), 'exists': True,
            'sha256': prior['sha256'], 'stat_at_content_pass': witness['certified_stat']}
        provider_paths[str(path).casefold()] = original
    closure = certificate['closure_files']
    # 所有路径先通过无远端访问的本地门，之后才可读取context seal推导闭包。
    closure_paths = validate_closure_paths(base, closure)
    parent_stage = certificate.get('parent_source_stage')
    if parent_stage:
        witness = {'certified_path': parent_stage['path'], 'relative_path': 'parent_source_stage.json',
            'actual_sha256': parent_stage['sha256'], 'expected_sha256': parent_stage['sha256'],
            'certified_stat': parent_stage['stat'], 'source_before': parent_stage['stat'], 'source_after': parent_stage['stat']}
        stage_path = validate_closure_paths(base, {'parent_stage': witness})['parent_stage']
        require(sha(stage_path) == parent_stage['sha256'], 'parent source stage identity changed')
        files['metadata/parent_stage'] = {'exists': True, 'access_path': str(stage_path), 'sha256': parent_stage['sha256'],
                                         'stat_at_content_pass': parent_stage['stat']}
    expected_closure = {fold + '/' + key for fold in FOLDS for key in
        ('prepared', 'predictions', 'metadata', 'config', 'run_identity', 'states', 'actions', 'actions_history',
         'context_seal', 'context_owner', 'context_generator', 'benchmark_curve', 'benchmark_reference', 'benchmark_snapshot')}
    for fold in FOLDS:
        saved_seal = read(closure_paths[fold + '/context_seal'])
        expected_closure.update(fold + '/generator_' + digest(name) for name in saved_seal['generator_files'])
    require(set(closure) == expected_closure, 'certified input closure incomplete')
    for name, witness in closure.items():
        path = closure_paths[name]
        require(witness['actual_sha256'] == witness['expected_sha256'] and
                witness['source_before'] == witness['source_after'] and file_stat(path) == witness['certified_stat'],
                'closure identity/stat changed')
        files['closure/' + name] = {'access_path': str(path), 'resolved_path': str(path), 'exists': True,
            'sha256': witness['actual_sha256'], 'stat_at_content_pass': witness['certified_stat']}
    root = Path(raw_root).resolve(strict=True)
    require(root == Path(certificate['raw_provider_path']).resolve(strict=True) and root.is_relative_to(base),
            'actual provider root differs from fresh certified mapping')
    mapping = {}
    for code in codes:
        require(bool(re.fullmatch(r'[0-9]{6}\.(?:SZ|SH|BJ)', code)), 'unsafe raw code')
        path = (root / f'{code}.parquet').resolve(strict=True)
        require(str(path).casefold() in provider_paths, 'actual provider path is not certified')
        original = provider_paths[str(path).casefold()]
        mapping[code] = {'original': original, 'provider_path': str(path), 'sha256': required[original]['sha256']}
    return {'mode': 'INHERIT_ONCE_FRESH_CERTIFIED_LOCAL_MATERIALIZATION', 'files': files,
        'provider_mapping': mapping, 'certification': inheritance['certification'],
        'origin_manifest_sha256': PREP_SHA, 'source_registry_sha256': REGISTRY_SHA,
        'preparation_fresh_content_certification': True, 'node_fresh_content_certification': False,
        'raw_content_rehashes': 0, 'remote_source_accesses': 0}


def validate_closure_paths(base, closure):
    """先做纯词法containment，再逐段lstat拒绝reparse；不读取payload。"""
    import os
    import stat

    base = Path(base).absolute()
    result = {}
    for name, value in closure.items():
        raw = str(value['certified_path'])
        relative = Path(value['relative_path'])
        require(not raw.startswith(('\\\\', '//')) and not relative.is_absolute() and '..' not in relative.parts,
                'closure path is remote/outside certified generation')
        lexical = Path(raw).absolute()
        require(lexical.is_relative_to(base) and lexical == base / relative, 'closure lexical containment/mapping failed')
        current = base
        for part in relative.parts:
            current /= part
            info = os.lstat(current)
            require(not stat.S_ISLNK(info.st_mode) and not getattr(info, 'st_file_attributes', 0) & 0x400,
                    'closure path contains a symlink/junction/reparse point')
        require(current.is_file() and not current.stat().st_mode & stat.S_IWRITE and
                file_stat(current) == value['certified_stat'], 'closure local readonly/stat changed')
        require(value['actual_sha256'] == value['expected_sha256'] and value['source_before'] == value['source_after'],
                'closure local content identity changed')
        result[name] = current
    return result


def load_benchmark(binding):
    """只读可信本地HS300封存，不调用模型/策略或远端源。"""
    require(binding['reference']['sha256'] == HS300_REF_SHA, 'untrusted benchmark reference')
    reference_value = read(checked(binding['reference']))
    require(reference_value['symbol'] == '000300.SH' and reference_value['source_sha256'] ==
            reference_value['snapshot_sha256'] == binding['snapshot']['sha256'] == HS300_SHA, 'HS300 chain mismatch')
    path = checked(binding['snapshot'])
    import pyarrow.parquet as pq

    result = {}
    for batch in pq.ParquetFile(path).iter_batches(columns=['kline_time', 'close'], batch_size=1024):
        for row in batch.to_pylist():
            day = str(row['kline_time'])[:10]
            value = row['close']
            require(day not in result and type(value) in (int, float) and math.isfinite(value) and value > 0,
                    'duplicate/invalid trusted index close')
            result[day] = float(value)
    require(sha(path) == HS300_SHA, 'local benchmark changed while reading')
    return result


def benchmark_window(curve, market_dates):
    require(len(market_dates) >= 2 and all(day in curve for day in market_dates), 'benchmark window coverage')
    selected = [{'date': day, 'close': curve[day]} for day in market_dates]
    total = selected[-1]['close'] / selected[0]['close'] - 1
    return {'symbol': '000300.SH', 'dates': list(market_dates), 'curve': selected, 'curve_sha256': digest(selected),
            'n_days': len(selected), 'n_periods': len(selected) - 1, 'cumulative': total,
            'annual': (1 + total) ** (242 / (len(selected) - 1)) - 1, 'annualization_days': 242,
             'convention': 'FIRST_CLOSE_TO_LAST_CLOSE', 'source_sha256': HS300_SHA}


def verify_benchmark_calendar(spec, curve):
    market = sorted(curve)
    fold = spec['windows']
    main = [day for day in market if fold['test_start'] <= day <= fold['test_end']]
    require(main == spec['main_dates'], 'declared main calendar differs from trusted HS300 market days')
    first, last = market.index(main[0]), market.index(main[-1])
    require(first >= 20 and len(market) > last + 3, 'trusted index lacks required history/buffer')
    require(spec['trend_history'] == market[first - 20:first] and
            spec['execution_calendar'] == [market[first - 1], *main, *market[last + 1:last + 4]],
            'anchor/trend/buffer differ from independently sealed index calendar')


def execution_identity(root, plan, core_root, core_version):
    """核对实际消费代码；计划中自由填入的H不替代文件身份。"""
    import subprocess

    declared = plan['descriptor']
    head = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=root, text=True).strip()
    require(head == declared['execution_H'], 'execution H differs from canonical plan')
    require(not subprocess.check_output(['git', 'status', '--porcelain'], cwd=root).strip(), 'execution tree is dirty')
    require(core_version == declared['environment']['core_version'] == '0.1.3', 'core version changed')
    required = execution_source_names(root)
    supplied = declared['execution_files']
    require(set(supplied) == required, 'execution file closure missing/extra')
    for name, value in supplied.items():
        require(checked(value) == (root / name).resolve(strict=True), 'code loaded from wrong tree')
    installed = {str(path.relative_to(core_root)).replace('\\', '/') for path in core_root.rglob('*.py')}
    core = declared['environment']['core_sources']
    require(set(core) == installed, 'installed core source closure differs')
    for name, value in core.items():
        require(checked(value) == (core_root / name).resolve(strict=True), 'core source origin differs')
    return {'execution_H': head, 'execution_files': supplied, 'core_sources': core,
            'core_version': core_version}


def execution_source_names(root):
    required = {path.relative_to(root).as_posix() for path in (root / 'backtest/cnn_adapter').rglob('*.py')}
    required.add('data/schema.py')
    required.update('scripts/research/' + name + '.py' for name in ('dynamic_position_run', 'dynamic_position_study',
        'dynamic_position_artifacts', 'dynamic_position_consume', 'dynamic_source_certify', 'dynamic_account_checks',
        'dynamic_evidence_contracts', 'dynamic_context_prepare', 'dynamic_sqlite_sidecar', 'dynamic_old_a', 'walkforward_actions',
        'walkforward_eval', 'walkforward_folds_v2', 'halfyear_cpu_contract', 'c3_union_from_ledger'))
    return required


def check_predecessor(plan, node, receipt):
    expected = plan['nodes'][node]['requires']
    if not expected:
        require(receipt is None, 'first node must not use an unrelated predecessor')
        return
    require(receipt is not None, 'previous canonical node has not been independently consumed')
    from scripts.research.dynamic_evidence_contracts import validate_receipt

    validate_receipt(plan, receipt, expected[0])


def main(argv=None):
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--descriptor', type=Path)
    parser.add_argument('--bootstrap', type=Path, help='study_id/recipe/consumer approval/certified inheritance/old_A refs')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--certified-inheritance', type=Path,
                        help='publish rebased prepared specs and plan into a new output directory')
    args = parser.parse_args(argv)
    if args.bootstrap:
        value = read(args.bootstrap)
        prototype = bootstrap_descriptor(value)
        plan = publish_certified_plan(prototype, value['certified_inheritance'], args.out)
        print(json.dumps({'status': 'PREPARED_AND_PLAN_PUBLISHED_NOT_EXECUTED', 'plan_sha256': plan['plan_sha256'], 'accounts_started': 0}))
        return 0
    require(args.descriptor is not None, 'descriptor or bootstrap input required')
    if args.certified_inheritance:
        plan = publish_certified_plan(read(args.descriptor), read(args.certified_inheritance), args.out)
        print(json.dumps({'status': 'PREPARED_AND_PLAN_PUBLISHED_NOT_EXECUTED', 'accounts_started': 0,
                          'plan_sha256': plan['plan_sha256']}))
        return 0
    plan = make_plan(read(args.descriptor))
    with args.out.open('x', encoding='utf-8') as handle:
        json.dump(plan, handle, indent=2, allow_nan=False)
    print(json.dumps({'status': 'PLAN_ONLY', 'accounts_started': 0, 'nodes': list(ORDER),
                      'plan_sha256': plan['plan_sha256']}))
    return 0


def bootstrap_descriptor(value):
    import subprocess

    from scripts.research.dynamic_evidence_contracts import preload_schema

    preload_schema()

    import backtest_core
    from backtest_core.contracts.config import CostConfig

    from backtest.cnn_adapter.common import UNIFIED_FEES
    from backtest.cnn_adapter.dynamic_targets import DynamicPolicy

    root = Path(__file__).resolve().parents[2]
    require(not subprocess.check_output(['git', 'status', '--porcelain'], cwd=root).strip(), 'bootstrap requires frozen clean code')
    require(backtest_core.__version__ == '0.1.3', 'bootstrap core changed')
    recipe = read(checked(value['recipe']))
    core = module_path(backtest_core).resolve().parent
    ref = lambda path: {'path': str(path.resolve()), 'sha256': sha(path)}
    fee = {'version': 'historical_T_buy_v1', 'commission': CostConfig(**UNIFIED_FEES).model_dump(mode='json')}
    return {'schema': 'dynamic_descriptor_v1', 'study_id': value['study_id'],
        'execution_H': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=root, text=True).strip(),
        'dataset': {'end': '2026-09-30', 'row_count': 12404539, 'source_seal': value['certified_inheritance']['certification']},
        'environment': {'core_version': backtest_core.__version__,
                        'core_sources': {path.relative_to(core).as_posix(): ref(path) for path in core.rglob('*.py')}},
        'execution_files': {name: ref(root / name) for name in execution_source_names(root)},
        'consumer_approval': value['consumer_approval'], 'inheritance': value['certified_inheritance'],
        'training_inventory': recipe['training_inventory'], 'benchmark': recipe['benchmark'],
        'policy_identities': {str(k): {**DynamicPolicy(k).identity(), 'reference_fee_model': fee} for k in (2, 3, 4)},
        'folds': {fold: {'observed_A': value['old_A'][fold]} if fold in value.get('old_A', {}) else {} for fold in FOLDS}}


def publish_certified_plan(prototype, inheritance, out):
    """精确副本重绑定为独立prepared派生物；不沿用原prepared文件SHA。"""
    import copy

    from scripts.research.dynamic_position_artifacts import write

    require(not out.exists() and out.parent.is_dir(), 'prepared publication needs new local attempt directory')
    certificate = read(checked(inheritance['certification']))
    check_materialized(inheritance, certificate['raw_provider_path'], [])
    out.mkdir(exist_ok=False)
    descriptor = copy.deepcopy(prototype)
    descriptor['inheritance'] = inheritance
    for fold in FOLDS:
        closure = certificate['closure_files']
        source = closure[fold + '/prepared']
        spec = read(source['certified_path'])
        require(sha(source['certified_path']) == source['actual_sha256'], 'original prepared copy changed')

        def ref(key, entries=closure, current_fold=fold):
            value = entries[current_fold + '/' + key]
            return {'path': value['certified_path'], 'sha256': value['actual_sha256']}

        for key in ('predictions', 'metadata', 'config', 'run_identity'):
            spec['artifacts'][key] = ref(key)
        for key in ('states', 'actions', 'actions_history', 'context_seal', 'benchmark_curve'):
            spec[key] = ref(key)
        spec['context_generator'] = ref('context_generator')
        spec['benchmark'] = {'reference': ref('benchmark_reference'), 'snapshot': ref('benchmark_snapshot')}
        spec['raw_market_path'] = certificate['raw_provider_path']
        spec['inheritance'] = inheritance
        spec['derivation'] = {'kind': 'EXACT_PAYLOAD_REBINDING_WITH_NEW_PREPARED_IDENTITY',
            'parent_prepared_sha256': source['actual_sha256'], 'parent_certification': inheritance['certification'],
            'payload_bytes_cropped': False, 'historical_publication_attested': False}
        observed = prototype['folds'][fold].get('observed_A')
        if observed:
            checked(observed)
            spec['observed_A'] = observed
        path = out / (fold + '_prepared.json')
        write(path, spec)
        descriptor['folds'][fold] = {'windows': windows(fold), 'seed': 42, 'artifacts': spec['artifacts'],
                                    'context_generator': spec['context_generator'],
                                    'prepared': {'path': str(path.resolve()), 'sha256': sha(path)}}
    descriptor['benchmark'] = spec['benchmark']
    # 各折可使用同一可信指数的不同独占副本，内容相同，路径在prepared独立固定。
    for fold in FOLDS:
        path = Path(descriptor['folds'][fold]['prepared']['path'])
        spec = read(path)
        require(spec['benchmark']['reference']['sha256'] == descriptor['benchmark']['reference']['sha256'] and
                spec['benchmark']['snapshot']['sha256'] == descriptor['benchmark']['snapshot']['sha256'], 'index copies differ')
    plan = make_plan(descriptor)
    for node in ORDER:
        spec = read(descriptor['folds'][plan['nodes'][node]['fold']]['prepared']['path'])
        validate_prepared(spec, plan, node)
    write(out / 'descriptor.json', descriptor)
    write(out / 'plan.json', plan)
    return plan


def summarize_receipts(plan, receipt_references, final_source_reference):
    validate_plan(plan)
    require(set(receipt_references) == set(ORDER), 'all thirty canonical node receipts required')
    certificate = plan['descriptor']['inheritance'].get('certification')
    require(certificate is not None, 'complete research requires certified source generation')
    results = {}
    for node in ORDER:
        from scripts.research.dynamic_evidence_contracts import validate_receipt

        item = validate_receipt(plan, receipt_references[node], node)
        require(item['node'] == node and item['plan_sha256'] == plan['plan_sha256'] and
                item['producer_H'] == plan['descriptor']['execution_H'] and item['producer_exit_code'] == 0 and
                item['artifact_status'] == 'PASS' and item['economic_status'] in ('PASS', 'FAIL') and
                item['certification_sha256'] == certificate['sha256'], 'incomplete or mismatched node consumption')
        results[node] = item
    proof_envelope = read(checked(final_source_reference))
    proof_node = read(checked(proof_envelope['report_reference']))['node']
    proof = validate_receipt(plan, final_source_reference, proof_node)
    require(proof['plan_sha256'] == plan['plan_sha256'] and proof['artifact_status'] == 'PASS' and
            proof['final_source_content_proof'] is True and proof['certification_sha256'] == certificate['sha256'],
            'missing independently consumed final actual local input content proof')
    comparison_ready = all(item.get('old_A_comparison_status') == 'MATCHED' for item in results.values())
    return {'schema': 'dynamic_study_summary_v1', 'plan_sha256': plan['plan_sha256'], 'accounts': 30,
        'denominator_per_K': 10, 'primary_K': 3, 'technical_consumption': 'COMPLETE',
        'passes': {str(k): sum(results[f'K{k}:{fold}']['economic_status'] == 'PASS' for fold in FOLDS) for k in (3, 2, 4)},
        'node_receipts': receipt_references, 'final_source_proof': final_source_reference,
        'observed_A_comparison_complete': comparison_ready, 'study_complete': comparison_ready,
        'comparison_kind': 'OBSERVED_POLICY_COMPARISON', 'single_mechanism_attribution': False,
        'formal_actual': False, 'fresh_sample': False}


@contextmanager
def inherited_read_locks(inherited, local_paths=()):
    """Windows拒写/拒替换句柄；只读metadata，不重hash远端内容。"""
    import ctypes
    import os
    from ctypes import wintypes

    require(os.name == 'nt', 'enforced inherited-source locking requires Windows')
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    kernel.CreateFileW.argtypes = (wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p,
                                  wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE)
    kernel.CreateFileW.restype = wintypes.HANDLE
    kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
    paths = {Path(value['access_path']).resolve(strict=True) for value in inherited['files'].values() if value['exists']}
    paths.update(Path(path).resolve(strict=True) for path in local_paths)
    handles = []
    try:
        for path in sorted(paths):
            handle = kernel.CreateFileW(str(path), 0x80000000, 1, None, 3, 0x80, None)
            require(handle not in (None, ctypes.c_void_p(-1).value), 'source lock unavailable: ' + str(path))
            handles.append(handle)
        for value in inherited['files'].values():
            if value['exists']:
                require(file_stat(value['access_path']) == value['stat_at_content_pass'], 'source changed before lock')
            else:
                require(not Path(value['access_path']).exists(), 'optional source appeared before lock')
        yield
        for value in inherited['files'].values():
            require(file_stat(value['access_path']) == value['stat_at_content_pass'] if value['exists']
                    else not Path(value['access_path']).exists(), 'source metadata changed under read locks')
    finally:
        for handle in reversed(handles):
            kernel.CloseHandle(handle)


if __name__ == '__main__':
    raise SystemExit(main())
