"""显式一次性认证与本地materialization；默认只规划，不访问远端源。"""
from __future__ import annotations

import argparse
import hashlib
import os
import re
import shutil
import stat
from datetime import UTC, datetime
from pathlib import Path

from scripts.research import dynamic_position_study as study
from scripts.research.dynamic_position_artifacts import write
from scripts.research.dynamic_sqlite_sidecar import guarded_reader, resolution, validate_database_witness


def registry_files(inheritance):
    study.require(inheritance['origin_manifest']['sha256'] == study.PREP_SHA and
                  inheritance['registry']['sha256'] == study.REGISTRY_SHA, 'unknown original source version')
    manifest_path = study.checked(inheritance['origin_manifest'])
    manifest = study.read(manifest_path)
    sealed = {row['path'].replace('\\', '/'): row['sha256'] for row in manifest['files']}
    study.require(sealed['producer/source_registry_identified.json'] == study.REGISTRY_SHA, 'unsealed registry')
    registry = study.read(study.checked(inheritance['registry']))['files']
    study.require(len(registry) == 5144, 'incomplete original source registry')
    declared = resolution(inheritance, registry)
    for key, row in registry.items():
        study.require(key == row['path'] and type(row['required']) is bool and type(row['exists']) is bool,
                      'unsupported original source record')
        study.require(not row['required'] or row['exists'], 'original required source missing')
        study.require(row['required'] or not row['exists'] or not key.lower().endswith(('-wal', '-journal')) or
                      declared is not None and key == declared['wal']['original_path'],
                      'present SQLite sidecar needs explicit dependency resolution before copying database bytes')
    return registry


def certification_plan(inheritance, byte_budget, closure=None):
    """仅旧封存metadata；UNKNOWN不能伪装成已估算所需磁盘。"""
    entries = registry_files(inheritance)
    required = {key: row for key, row in entries.items() if row['required']}
    sizes = [row.get('size') for row in required.values()]
    known = all(type(size) is int and size >= 0 for size in sizes)
    training_bytes = None
    if closure:
        origin = closure['training_inventory']
        study.require(origin['inventory']['sha256'] == study.INPUT_INVENTORY_SHA and
                      origin['manifest']['sha256'] == study.INPUT_MANIFEST_SHA, 'unknown size estimate origin')
        manifest = study.read(study.checked(origin['manifest']))
        study.require(any(row['path'] == 'inventory.json' and row['sha256'] == study.INPUT_INVENTORY_SHA
                          for row in manifest['files']), 'size inventory lacks origin seal')
        saved = study.read(study.checked(origin['inventory']))['files']
        training_bytes = sum(saved[fold + '/' + key]['after']['size'] for fold in study.FOLDS
                             for key in ('preds', 'meta', 'config', 'identity'))
    return {'schema': 'dynamic_source_certification_plan_v1', 'source_registry_sha256': study.REGISTRY_SHA,
        'sqlite_sidecar_resolution': inheritance.get('sqlite_sidecar_resolution'),
        'origin_manifest_sha256': study.PREP_SHA, 'registry_count': len(entries), 'required_count': len(required),
        'required_bytes_from_saved_metadata': sum(sizes) if known else None,
        'prediction_identity_copy_bytes_from_sealed_inventory': training_bytes,
        'prediction_size_basis': 'SEALED_METADATA_NOT_FRESH_NOT_TOTAL_COPY_SIZE',
        'size_estimate_status': 'SAVED_METADATA' if known else 'UNKNOWN_OLD_REGISTRY_HAS_NO_SIZES',
        'explicit_copy_byte_budget': byte_budget, 'fresh_content_reads': 0, 'copies_started': 0,
        'optional_sources_copied': 0, 'runtime_mode': 'INHERIT_CERTIFIED_LOCAL_BYTES_WITH_LOCKS',
        'safety_claim': 'READONLY_FILES_AND_PER_RUN_DENY_WRITE_HANDLES_NOT_A_SANDBOX'}


def locked_reader(path):
    """打开源时拒写/删除；返回持有同一Windows句柄的binary流。"""
    import ctypes
    import msvcrt
    from ctypes import wintypes

    study.require(os.name == 'nt', 'source certification requires Windows read sharing enforcement')
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    kernel.CreateFileW.argtypes = (wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p,
                                  wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE)
    kernel.CreateFileW.restype = wintypes.HANDLE
    handle = kernel.CreateFileW(str(path), 0x80000000, 1, None, 3, 0x80, None)
    study.require(handle not in (None, ctypes.c_void_p(-1).value), 'source denied-write read unavailable')
    try:
        descriptor = msvcrt.open_osfhandle(handle, os.O_RDONLY | os.O_BINARY)
    except BaseException:
        kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
        kernel.CloseHandle(handle)
        raise
    return os.fdopen(descriptor, 'rb')


def stat_value(value):
    return {'size': value.st_size, 'mtime_ns': value.st_mtime_ns, 'dev': value.st_dev, 'ino': value.st_ino}


def destination(root, original, raw_root):
    import ntpath

    if ntpath.normcase(ntpath.dirname(original)) == ntpath.normcase(ntpath.normpath(raw_root)):
        name = ntpath.basename(original)
        study.require(bool(re.fullmatch(r'[0-9]{6}\.(?:SZ|SH|BJ)\.parquet', name, re.IGNORECASE)), 'unsafe raw filename')
        return root / 'raw' / name
    return root / 'sources' / hashlib.sha256(original.encode()).hexdigest() / ntpath.basename(original)


def closure_references(closure, *, parent_stage=None):
    study.require(closure['schema'] == 'dynamic_certification_closure_v1' and
                  set(closure['folds']) == set(study.FOLDS), 'certification needs all ten actual input closures')
    study.require(closure['training_inventory']['manifest']['sha256'] == study.INPUT_MANIFEST_SHA and
                  closure['training_inventory']['inventory']['sha256'] == study.INPUT_INVENTORY_SHA,
                  'closure training origin changed')
    inventory = study.read(study.checked(closure['training_inventory']['inventory']))['files']
    manifest = study.read(study.checked(closure['training_inventory']['manifest']))
    study.require(any(row['path'] == 'inventory.json' and row['sha256'] == study.INPUT_INVENTORY_SHA
                      for row in manifest['files']), 'fifty-input inventory unsealed')
    stage = None
    stage_paths = {}
    if parent_stage is not None:
        stage = study.read(study.checked(parent_stage))
        base = Path(stage['generation_root']).absolute()
        study.require(stage['status'] == 'PARENT_BYTES_CERTIFIED_NOT_COMPLETE' and
                      stage['registry_sha256'] == study.REGISTRY_SHA and
                      Path(parent_stage['path']).absolute() == base / 'parent_source_stage.json' and
                      set(stage['artifacts']) == set(study.FOLDS), 'closure parent stage identity differs')
        stage_paths = study.validate_closure_paths(base, stage['payloads'])
    result = {}
    aliases = {'predictions': 'preds', 'metadata': 'meta', 'config': 'config', 'run_identity': 'identity'}
    for fold, value in closure['folds'].items():
        prepared = study.read(study.checked(value))
        study.require(prepared['fold'] == fold and prepared['windows'] == study.windows(fold), 'closure fold windows drift')
        study.require(prepared['benchmark']['reference']['sha256'] == study.HS300_REF_SHA and
                      prepared['benchmark']['snapshot']['sha256'] == study.HS300_SHA, 'closure benchmark changed')
        result[fold + '/prepared'] = value
        for key, suffix in aliases.items():
            ref = prepared['artifacts'][key]
            expected = inventory[fold + '/' + suffix]
            anchored = {'path': ref['path'], 'sha256': ref['sha256']}
            study.require(ref['sha256'] == expected['sha256'], 'closure input anchor differs')
            if stage is None:
                study.require(Path(ref['path']).resolve() == Path(expected['canonical_path']).resolve(),
                              'closure input anchor differs')
            else:
                name = 'seed/' + fold + '/' + key
                witness = stage['payloads'][name]
                target = Path(stage['generation_root']) / 'seed/context' / (fold + '/' + key + Path(expected['canonical_path']).suffix)
                study.require(set(stage['artifacts'][fold]) == set(study.ARTIFACTS) and
                              stage['artifacts'][fold][key] == ref and
                              Path(ref['path']).resolve() == stage_paths[name] == target.resolve() and
                              Path(witness['original_path']) == Path(expected['canonical_path']) and
                              witness['expected_sha256'] == witness['actual_sha256'] == ref['sha256'],
                              'closure parent-stage role/path/SHA anchor differs')
                anchored['inventory_original_path'] = expected['canonical_path']
            result[fold + '/' + key] = anchored
        study.validate_training(prepared, verify_large=False)
        _, seal = study.verify_context(prepared)
        if stage is not None:
            study.require(seal['parent_source_stage'] == parent_stage, 'closure context used another parent stage')
        for key in ('states', 'actions', 'actions_history', 'context_seal', 'benchmark_curve'):
            result[fold + '/' + key] = prepared[key]
        result[fold + '/context_generator'] = prepared['context_generator']
        context_seal = study.read(study.checked(prepared['context_seal']))
        result[fold + '/context_owner'] = context_seal['owner']
        for name, ref in context_seal['generator_files'].items():
            result[fold + '/generator_' + study.digest(name)] = ref
        for key in ('reference', 'snapshot'):
            result[fold + '/benchmark_' + key] = prepared['benchmark'][key]
    return result


def copy_closure(references, root, final_root, *, expected_stats=None, byte_budget=None):
    copied = {}
    written = 0
    for name, ref in references.items():
        study.reference(ref)
        source_path = Path(ref['path'])
        target = root / 'context' / (name + source_path.suffix)
        target.parent.mkdir(parents=True, exist_ok=True)
        before = study.file_stat(source_path)
        study.require(expected_stats is None or before == expected_stats[name], 'closure changed since disk preflight')
        hasher = hashlib.sha256()
        count = 0
        with locked_reader(source_path) as source, target.open('xb') as output:
            study.require(before == stat_value(os.fstat(source.fileno())), 'closure changed before streamcopy')
            while chunk := source.read(1024 * 1024):
                count += len(chunk)
                written += len(chunk)
                study.require(byte_budget is None or written <= byte_budget, 'closure copy exceeded byte budget')
                hasher.update(chunk)
                output.write(chunk)
            output.flush()
            os.fsync(output.fileno())
            study.require(count == before['size'] and before == stat_value(os.fstat(source.fileno())) == study.file_stat(source_path),
                          'closure source changed during streamcopy')
        actual = hasher.hexdigest()
        study.require(actual == ref['sha256'], f'closure content mismatch {name}: expected {ref["sha256"]}, actual {actual}')
        study.require(study.sha(target) == actual, 'closure local bytes differ')
        target.chmod(stat.S_IREAD)
        copied[name] = {'original_path': ref.get('inventory_original_path', str(source_path.resolve())),
            'stream_source_path': str(source_path.resolve()), 'expected_sha256': ref['sha256'],
            'actual_sha256': actual, 'relative_path': target.relative_to(root).as_posix(),
            'certified_path': str(final_root / target.relative_to(root)), 'certified_stat': study.file_stat(target),
            'source_before': before, 'source_after': before, 'bytes': before['size'],
            'fresh_content_certification': True, 'derivation': 'EXACT_BYTE_COPY_NOT_CROPPED'}
    return copied


def recipe_inputs(recipe):
    study.require(recipe['schema'] == 'dynamic_prepare_recipe_v1', 'unknown real preparation recipe')
    origin = recipe['training_inventory']
    study.require(origin['manifest']['sha256'] == study.INPUT_MANIFEST_SHA and
                  origin['inventory']['sha256'] == study.INPUT_INVENTORY_SHA, 'recipe changed fifty-input identity')
    manifest = study.read(study.checked(origin['manifest']))
    study.require(any(row['path'] == 'inventory.json' and row['sha256'] == study.INPUT_INVENTORY_SHA
                      for row in manifest['files']), 'recipe input inventory is not sealed')
    inventory = study.read(study.checked(origin['inventory']))['files']
    aliases = {'predictions': 'preds', 'metadata': 'meta', 'config': 'config', 'run_identity': 'identity', 'checkpoint': 'checkpoint'}
    artifacts = {}
    seeds = {}
    for fold in study.FOLDS:
        artifacts[fold] = {}
        for role, suffix in aliases.items():
            old = inventory[fold + '/' + suffix]
            ref = {'path': old['canonical_path'], 'sha256': old['sha256']}
            artifacts[fold][role] = ref
            if role != 'checkpoint':
                seeds[fold + '/' + role] = ref
    study.require(recipe['benchmark']['reference']['sha256'] == study.HS300_REF_SHA and
                  recipe['benchmark']['snapshot']['sha256'] == study.HS300_SHA, 'recipe index version changed')
    for key, ref in recipe['benchmark'].items():
        seeds['benchmark/' + key] = ref
    return seeds, artifacts


def prepare_after_parent_copy(recipe, recipe_ref, root, final_root, files, seeds, artifacts, expected_stats, byte_budget):
    from scripts.research.dynamic_context_prepare import prepare_all, reference

    seed_root = root / 'seed'
    seed_root.mkdir(exist_ok=False)
    copied = copy_closure(seeds, seed_root, final_root / 'seed', expected_stats=expected_stats, byte_budget=byte_budget)
    payloads = {}
    for key, value in files.items():
        payloads[key] = {'certified_path': str((root / value['relative_path']).resolve()),
            'relative_path': value['relative_path'], 'actual_sha256': value['source_sha256'],
            'expected_sha256': value['declared_sha256'], 'certified_stat': value['certified_stat'],
            'source_before': value['source_before'], 'source_after': value['source_after']}
    for key, value in copied.items():
        local = seed_root / value['relative_path']
        payloads['seed/' + key] = {**value, 'certified_path': str(local.resolve()),
                                 'relative_path': local.relative_to(root).as_posix()}
        if key.startswith('F'):
            fold, role = key.split('/')
            artifacts[fold][role] = reference(local)
    database = next((root / value['relative_path'] for key, value in files.items()
                     if key.casefold() == recipe['status_db_original'].casefold()), None)
    if database is None:
        raise study.InputBlocked('recipe database is not an exact certified original source mapping')
    benchmark = {key: reference(seed_root / copied['benchmark/' + key]['relative_path']) for key in ('reference', 'snapshot')}
    stage = {'status': 'PARENT_BYTES_CERTIFIED_NOT_COMPLETE', 'registry_sha256': study.REGISTRY_SHA,
        'generation_root': str(root.resolve()), 'raw_market_path': str((root / 'raw').resolve()),
        'status_db': str(database.resolve()), 'artifacts': artifacts, 'benchmark': benchmark, 'payloads': payloads}
    stage_path = root / 'parent_source_stage.json'
    write(stage_path, stage)
    stage_path.chmod(stat.S_IREAD)
    stage_ref = reference(stage_path)
    closure = prepare_all(recipe_ref, stage_ref, root / 'prepared_native')
    return closure, {'path': str(final_root / stage_path.name), 'sha256': stage_ref['sha256'],
                      'stat': study.file_stat(stage_path)}, stage_ref


def materialize(inheritance, root, raw_root, byte_budget, closure=None, *, prepare_recipe=None):
    import ntpath
    import subprocess

    study.require(type(byte_budget) is int and byte_budget > 0, 'explicit positive copy byte budget required')
    study.require((prepare_recipe is not None) != (closure is not None), 'choose real preparation recipe or an existing complete closure')
    if closure is not None:
        study.require(closure.get('schema') == 'dynamic_certification_closure_v1' and
                      set(closure.get('folds', {})) == set(study.FOLDS), 'empty/incomplete closure cannot publish COMPLETE')
    entries = registry_files(inheritance)
    declared = resolution(inheritance, entries)
    required = {key: row for key, row in entries.items() if row['required']}
    raw_names = {ntpath.basename(key).casefold() for key in required if
                 ntpath.normcase(ntpath.dirname(key)) == ntpath.normcase(ntpath.normpath(raw_root))}
    study.require(bool(raw_names), 'original raw root must explicitly match a sealed registry directory; no alias guessing')
    final_root = root.absolute()
    study.require(root.parent.is_dir() and root.parent.resolve() == root.parent.absolute() and not root.exists(),
                  'generation must be new under an existing nonredirected local parent')
    study.require(not str(root.resolve()).startswith('\\\\'), 'certification destination must be local')
    root = root.with_name(root.name + '.partial')
    root.mkdir(exist_ok=False)
    repo = Path(__file__).resolve().parents[2]
    generator_H = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=repo, text=True).strip()
    study.require(not subprocess.check_output(['git', 'status', '--porcelain'], cwd=repo).strip(), 'certifier tree is dirty')
    source_files = {name: study.sha(repo / 'scripts/research' / name) for name in
                    ('dynamic_source_certify.py', 'dynamic_position_study.py', 'dynamic_position_artifacts.py', 'dynamic_sqlite_sidecar.py')}
    recipe_ref = prepare_recipe
    recipe = study.read(study.checked(recipe_ref)) if recipe_ref else None
    study.require(recipe is None or recipe['inheritance'] == inheritance, 'recipe source origin differs')
    write(root / 'plan.json', certification_plan(inheritance, byte_budget, recipe or closure))
    files, differences, sidecar_observations = {}, [], {}
    current_source = None
    try:
        # 显式执行模式中的metadata预检；不读内容，不宣告SHA身份。
        if recipe:
            extra, input_artifacts = recipe_inputs(recipe)
        else:
            extra = closure_references(closure)
        for ref in (closure or {}).get('folds', {}).values():
            prepared = study.read(study.checked(ref))
            study.require(all((code + '.parquet').casefold() in raw_names for code in prepared['raw_codes']),
                          'certification raw source list omitted a required prepared provider code')
        before = {key: study.file_stat(key) for key in required}
        extra_before = {key: study.file_stat(ref['path']) for key, ref in extra.items()}
        source_bytes = sum(value['size'] for value in before.values())
        total = source_bytes + sum(value['size'] for value in extra_before.values())
        free = shutil.disk_usage(root).free
        write(root / 'disk_preflight.json', {'required_bytes': total, 'free_bytes': free,
            'byte_budget': byte_budget, 'reserve_bytes': 1024**3, 'basis': 'FRESH_SOURCE_METADATA_ONLY'})
        study.require(total <= byte_budget and free >= total + 1024**3, 'copy size/disk budget insufficient')
        for key, original in required.items():
            current_source = {'original_path': key, 'expected_sha256': original['sha256'], 'before': before[key]}
            target = destination(root, key, raw_root)
            target.parent.mkdir(parents=True, exist_ok=True)
            study.require(not target.exists(), 'materialized destination collision')
            hasher = hashlib.sha256()
            count = 0
            with guarded_reader(key, declared, inheritance.get('sqlite_sidecar_resolution'),
                                sidecar_observations, locked_reader) as source, target.open('xb') as output:
                opened = stat_value(os.fstat(source.fileno()))
                current_source['opened_identity'] = opened
                study.require(opened == before[key], 'source changed between metadata pass and read: ' + key)
                while chunk := source.read(1024 * 1024):
                    hasher.update(chunk)
                    output.write(chunk)
                    count += len(chunk)
                output.flush()
                os.fsync(output.fileno())
                after = stat_value(os.fstat(source.fileno()))
                current_source['after'] = after
                study.require(opened == after == study.file_stat(key) and count == opened['size'], 'source changed during read: ' + key)
            actual = hasher.hexdigest()
            row = {'original_path': key, 'original_resolved': original['resolved'],
                'actual_resolved_path': str(Path(key).resolve(strict=True)),
                'relative_path': target.relative_to(root).as_posix(),
                'certified_path': str(final_root / target.relative_to(root)), 'declared_sha256': original['sha256'],
                'source_sha256': actual, 'source_before': before[key], 'opened_identity': opened,
                'source_after': after, 'bytes_read': count, 'source_reads': 1}
            if actual != original['sha256']:
                differences.append(row)
                write(root / 'source_differences.json', differences)
                study.require(False, 'source SHA differs from original; preserve diagnostic and stop')
            row['certified_sha256'] = study.sha(target)
            study.require(row['certified_sha256'] == actual, 'local materialization content differs')
            target.chmod(stat.S_IREAD)
            row['certified_stat'] = study.file_stat(target)
            row['readonly'] = not bool(target.stat().st_mode & stat.S_IWRITE)
            study.require(row['readonly'], 'local readonly attribute unavailable')
            if declared is not None and key == declared['database']['original_path']:
                proof = sidecar_observations[key]
                proof.update(database_source_sha256=actual, database_target_sha256=row['certified_sha256'],
                             database_target_stat=row['certified_stat'])
                validate_database_witness(declared, inheritance['sqlite_sidecar_resolution'], row, proof)
                row['sqlite_empty_wal'] = proof
            files[key] = row
        parent_stage = None
        if recipe:
            seed_bytes = sum(value['size'] for value in extra_before.values())
            closure, parent_stage, stage_ref = prepare_after_parent_copy(recipe, recipe_ref, root, final_root, files,
                extra, input_artifacts, extra_before, byte_budget - source_bytes)
            extra = closure_references(closure, parent_stage=stage_ref)
            extra_before = {key: study.file_stat(ref['path']) for key, ref in extra.items()}
            copied_bytes = source_bytes + seed_bytes
            remaining = byte_budget - copied_bytes
            study.require(sum(row['size'] for row in extra_before.values()) <= remaining,
                          'actual prepared closure exceeds remaining copy budget; preserve stage')
            study.require(shutil.disk_usage(root).free >= sum(row['size'] for row in extra_before.values()) + 1024**3,
                          'actual prepared closure disk budget insufficient')
        else:
            remaining = byte_budget - source_bytes
        closure_files = copy_closure(extra, root, final_root, expected_stats=extra_before, byte_budget=remaining)
        study.require(source_files == {name: study.sha(repo / 'scripts/research' / name) for name in source_files},
                      'certification generator code changed')
        write(root / 'certification.json', {'schema': 'dynamic_source_certification_v1',
            'status': 'CONTENT_MATERIALIZED', 'completed_utc': datetime.now(UTC),
            'origin_manifest_sha256': study.PREP_SHA, 'registry_sha256': study.REGISTRY_SHA,
            'fresh_content_certification': True, 'source_reads_per_required_file': 1,
            'generator_H': generator_H, 'generator_sources': source_files,
            'parent_source_stage': parent_stage,
            'sqlite_sidecar_resolution': inheritance.get('sqlite_sidecar_resolution'),
            'raw_provider_path': str(final_root / 'raw'), 'files': files, 'closure_files': closure_files,
            'closure': closure, 'scope_boundary': {'container': 'EXACT_SEALED_BYTES_INCLUDING_OUTSIDE_ROWS',
                'consume': 'PER_FOLD_T_T_MINUS_1_MAIN_ANCHOR_3BUFFER_CUTOFF_2026_09_30',
                'certification_time_is_historical_publication_time': False,
                'checkpoint': 'INHERITED_REFERENCE_UNLESS_EXPLICITLY_LISTED_IN_FRESH_FILES'},
            'required_count': len(required), 'required_bytes': total, 'optional_sources_copied': 0,
            'scope': 'REQUIRED_ORIGINAL_SOURCES_EXACT_SHA_NOT_SOURCE_PIT', 'producer_exit_code': None,
            'immutability': 'READONLY_ATTRIBUTE_PLUS_PER_NODE_DENY_WRITE_HANDLES_NOT_SANDBOX'})
        write(root / 'COMPLETE.json', {'status': 'COMPLETE', 'certificate_sha256': study.sha(root / 'certification.json'),
            'required_count': len(files), 'closure_count': len(closure_files), 'generator_H': generator_H})
        write(root / 'certification_owner_template.json', {'status': 'EXTERNAL_OWNED_POPEN_REQUIRED',
            'certificate_sha256': study.sha(root / 'certification.json'), 'pid': None, 'parent_pid': None,
            'generator_H': generator_H, 'generation': str(final_root),
            'native_creation_time': None, 'argv': None, 'started': None, 'ended': None, 'child_exit_code': None,
            'write_actual_owner_receipt_outside_generation': True})
        os.rename(root, final_root)
        return final_root / 'certification.json'
    except BaseException as exc:
        write(root / 'certification_failure.json', {'status': 'FAILED_NO_REUSABLE_CERTIFICATE',
            'error': type(exc).__name__, 'message': str(exc), 'completed_files': files,
            'current_source': current_source,
            'sqlite_sidecar_observations': sidecar_observations,
            'differences': differences, 'never_auto_replace_original_identity': True})
        raise


def main(argv=None):
    import json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inheritance', type=Path, required=True)
    parser.add_argument('--generation', type=Path)
    parser.add_argument('--original-raw-root')
    parser.add_argument('--byte-budget', type=int)
    parser.add_argument('--closure', type=Path, help='sealed ten-fold context/identity inputs; required for materialization')
    parser.add_argument('--prepare-recipe', type=Path, help='certify local parents, then run approved real preparation workers')
    parser.add_argument('--execute-materialize', action='store_true', help='separate large-IO authorization required')
    args = parser.parse_args(argv)
    inheritance = study.read(args.inheritance)
    if not args.execute_materialize:
        print(json.dumps(certification_plan(inheritance, args.byte_budget,
            study.read(args.closure or args.prepare_recipe) if args.closure or args.prepare_recipe else None), sort_keys=True))
        return 0
    study.require(args.generation is not None and args.original_raw_root and bool(args.closure) != bool(args.prepare_recipe),
                  'new local generation, original raw root and one preparation input required')
    recipe_ref = {'path': str(args.prepare_recipe.resolve()), 'sha256': study.sha(args.prepare_recipe)} if args.prepare_recipe else None
    certificate = materialize(inheritance, args.generation, args.original_raw_root, args.byte_budget,
        study.read(args.closure) if args.closure else None, prepare_recipe=recipe_ref)
    print(json.dumps({'status': 'CONTENT_MATERIALIZED_FUNCTION_RETURNED', 'certificate': str(certificate),
                      'sha256': study.sha(certificate), 'process_exit_claimed': False}))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
