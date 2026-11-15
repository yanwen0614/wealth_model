"""显式空WAL依赖：现场双锁验证与本地证书继承，不连接源SQLite。"""
from __future__ import annotations

import hashlib
import os
from contextlib import ExitStack, contextmanager

from scripts.research import dynamic_position_study as study

EMPTY_SHA = hashlib.sha256(b'').hexdigest()
ACTION = 'VALIDATE_EMPTY_WAL_DURING_DATABASE_COPY'
LOCK_POLICY = 'GENERIC_READ_FILE_SHARE_READ_ONLY_NO_WRITE_DELETE'


def resolution(inheritance, registry):
    ref = inheritance.get('sqlite_sidecar_resolution')
    if ref is None:
        return None
    value = study.read(study.checked(ref))
    study.require(set(value) == {'schema', 'origin_manifest_sha256', 'registry_sha256', 'database', 'wal',
                                'action', 'diagnostic_result', 'diagnostic_owner_report'}, 'unknown empty-WAL resolution fields')
    study.require(value['schema'] == 'dynamic_sqlite_empty_wal_resolution_v1' and value['action'] == ACTION and
                  value['origin_manifest_sha256'] == study.PREP_SHA and value['registry_sha256'] == study.REGISTRY_SHA,
                  'empty-WAL resolution origin/action differs')
    db, wal = value['database'], value['wal']
    study.require(set(db) == {'original_path', 'expected_sha256'} and
                  set(wal) == {'original_path', 'expected_sha256', 'expected_size'}, 'empty-WAL role schema differs')
    study.require(db['original_path'] in registry and wal['original_path'] == db['original_path'] + '-wal' and
                  wal['original_path'] in registry, 'empty-WAL exact dependency path differs')
    old_db, old_wal = registry[db['original_path']], registry[wal['original_path']]
    study.require(old_db['required'] is True and old_db['exists'] is True and
                  old_db['sha256'] == db['expected_sha256'] and old_wal['required'] is False and
                  old_wal['exists'] is True and old_wal['sha256'] == wal['expected_sha256'] == EMPTY_SHA and
                  type(wal['expected_size']) is int and wal['expected_size'] == 0, 'empty-WAL registry role/content differs')
    diagnostic = study.read(study.checked(value['diagnostic_result']))
    owner = study.read(study.checked(value['diagnostic_owner_report']))
    study.require(diagnostic['status'] == 'EMPTY_WAL_OBSERVED_UNDER_DENY_WRITE_HANDLES' and
                  diagnostic['DB_content_read'] is False and diagnostic['source_certification_claimed'] is False and
                  diagnostic['database'] == db['original_path'] and diagnostic['wal'] == wal['original_path'] and
                  diagnostic['expected_wal_sha256'] == diagnostic['actual_wal_sha256'] == EMPTY_SHA and
                  diagnostic['wal_before'] == diagnostic['wal_opened'] == diagnostic['wal_after'] and
                  diagnostic['wal_before']['size'] == 0, 'empty-WAL diagnostic subject/content differs')
    from scripts.research.dynamic_evidence_contracts import owned_exit

    study.require(owner['status'] == 'PASS', 'empty-WAL diagnostic owner was not successful')
    owned_exit({**owner, 'status': 'OWNED_CHILD_EXITED'})
    return value


def file_identity(value):
    return {'size': value.st_size, 'mtime_ns': value.st_mtime_ns, 'dev': value.st_dev, 'ino': value.st_ino}


def stable_identity(path, handle):
    opened = file_identity(os.fstat(handle.fileno()))
    study.require(all(type(value) is int and value >= 0 for value in opened.values()) and
                  opened['dev'] > 0 and opened['ino'] > 0 and study.file_stat(path) == opened,
                  'empty-WAL path/handle identity unavailable or changed')
    return opened


def empty_observation(path, handle):
    value = stable_identity(path, handle)
    study.require(value['size'] == 0, 'empty-WAL dependency is nonempty')
    handle.seek(0)
    data = handle.read(1)
    study.require(data == b'' and hashlib.sha256(data).hexdigest() == EMPTY_SHA, 'empty-WAL EOF/content differs')
    study.require(stable_identity(path, handle) == value, 'empty-WAL changed during EOF verification')
    return value


@contextmanager
def guarded_reader(path, declaration, ref, observations, reader):
    if declaration is None or path != declaration['database']['original_path']:
        with reader(path) as source:
            yield source
        return
    db_path, wal_path = declaration['database']['original_path'], declaration['wal']['original_path']
    proof = {'status': 'INCOMPLETE', 'resolution': ref, 'lock_policy': LOCK_POLICY, 'action': ACTION,
             'database_original': db_path, 'wal_original': wal_path, 'provider_payload': False}
    observations[db_path] = proof
    try:
        with ExitStack() as stack:
            database = stack.enter_context(reader(db_path))
            wal = stack.enter_context(reader(wal_path))
            proof['database_before'] = stable_identity(db_path, database)
            proof['wal_before'] = empty_observation(wal_path, wal)
            proof['database_opened'] = file_identity(os.fstat(database.fileno()))
            proof['wal_opened'] = file_identity(os.fstat(wal.fileno()))
            study.require(proof['database_before'] == proof['database_opened'] and
                          proof['wal_before'] == proof['wal_opened'], 'empty-WAL DB/WAL changed before stream')
            yield database
            proof['database_after'] = stable_identity(db_path, database)
            proof['wal_after'] = empty_observation(wal_path, wal)
            study.require(proof['database_before'] == proof['database_opened'] == proof['database_after'] and
                          proof['wal_before'] == proof['wal_opened'] == proof['wal_after'], 'empty-WAL DB/WAL changed during copy')
            proof.update(status='EMPTY_WAL_VALIDATED_NO_FRAMES', wal_sha256_before=EMPTY_SHA,
                         wal_sha256_after=EMPTY_SHA, locks_held_for_database_stream=True)
    except BaseException as exc:
        proof.update(status='FAILED_NO_REUSABLE_GUARD', error=type(exc).__name__, message=str(exc))
        raise


def validate_database_witness(declaration, ref, row, proof):
    study.require(isinstance(proof, dict) and {'status', 'resolution', 'action', 'lock_policy', 'locks_held_for_database_stream',
        'provider_payload', 'database_original', 'wal_original', 'database_before', 'database_opened', 'database_after',
        'wal_before', 'wal_opened', 'wal_after', 'wal_sha256_before', 'wal_sha256_after',
        'database_source_sha256', 'database_target_sha256', 'database_target_stat'} <= set(proof),
        'empty-WAL actual copy-window proof missing')
    study.require(proof['status'] == 'EMPTY_WAL_VALIDATED_NO_FRAMES' and proof['resolution'] == ref and
                  proof['action'] == ACTION and proof['lock_policy'] == LOCK_POLICY and
                  proof['locks_held_for_database_stream'] is True and proof['provider_payload'] is False and
                  proof['database_original'] == declaration['database']['original_path'] == row['original_path'] and
                  proof['wal_original'] == declaration['wal']['original_path'], 'empty-WAL copy-window proof missing/differs')
    study.require(proof['wal_before'] == proof['wal_opened'] == proof['wal_after'] and proof['wal_before']['size'] == 0 and
                  proof['wal_sha256_before'] == proof['wal_sha256_after'] == EMPTY_SHA,
                  'empty-WAL copy-window content/identity differs')
    study.require(proof['database_before'] == proof['database_opened'] == proof['database_after'] ==
                  row['source_before'] == row['opened_identity'] == row['source_after'] and row['bytes_read'] > 0 and
                  row['source_sha256'] == row['declared_sha256'] == row['certified_sha256'] == declaration['database']['expected_sha256'],
                  'empty-WAL DB stream/target identity differs')
    study.require(proof['database_source_sha256'] == row['source_sha256'] and
                  proof['database_target_sha256'] == row['certified_sha256'] and
                  proof['database_target_stat'] == row['certified_stat'], 'empty-WAL DB actual/target binding differs')


def validate_certificate(inheritance, registry, certificate):
    declaration = resolution(inheritance, registry)
    ref = inheritance.get('sqlite_sidecar_resolution')
    study.require(certificate.get('sqlite_sidecar_resolution') == ref, 'certificate empty-WAL resolution reference differs')
    if declaration is not None:
        row = certificate['files'][declaration['database']['original_path']]
        validate_database_witness(declaration, ref, row, row.get('sqlite_empty_wal'))
    else:
        study.require(not any('sqlite_empty_wal' in row for row in certificate['files'].values()),
                      'empty-WAL copy proof has no explicit resolution')
    return declaration
