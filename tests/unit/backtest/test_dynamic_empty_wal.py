"""仅本地字节/句柄夹具；不访问源DB/WAL或执行真实准备。"""
import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.research import dynamic_position_study as study
from scripts.research import dynamic_source_certify as certify
from scripts.research import dynamic_sqlite_sidecar as sidecar
from scripts.research.dynamic_position_artifacts import write
from tests.unit.backtest.dynamic_empty_wal_fixtures import EmptyWalFixture, reference


class TestEmptyWalResolution(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[3] / 'tmp')
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    def fixture(self, name='fixture', **kwargs):
        root = self.root / name
        root.mkdir()
        return EmptyWalFixture(root, **kwargs)

    def copy(self, fixture):
        prepared = fixture.root / 'prepared_boundary.json'
        write(prepared, {'raw_codes': ['000001.SZ'], 'fixture': 'CONTEXT_BOUNDARY_ONLY'})
        closure = {'schema': 'dynamic_certification_closure_v1', 'folds': dict.fromkeys(study.FOLDS, reference(prepared))}
        with patch.multiple(study, **fixture.pinned_constants()), \
                patch.object(certify, 'certification_plan', return_value={'fixture': 'SOURCE_COPY_BOUNDARY'}), \
                patch.object(certify, 'closure_references', return_value={'finite/context': reference(prepared)}), \
                patch.object(certify, 'locked_reader', side_effect=fixture.reader):
            return certify.materialize(fixture.inheritance, fixture.root / 'generation', str(fixture.raw), 1024 * 1024, closure)

    def failed(self, fixture, expected=(study.InputBlocked, OSError)):
        with self.assertRaises(expected):
            self.copy(fixture)
        self.assertFalse((fixture.root / 'generation').exists())
        partial = fixture.root / 'generation.partial'
        self.assertFalse((partial / 'COMPLETE.json').exists())
        self.assertFalse(fixture.open)

    def test_actual_stream_reads_hold_both_locks_and_certificate_inherits_exact_resolution(self):
        fx = self.fixture()
        certificate = study.read(self.copy(fx))
        self.assertGreater(fx.db_reads, 0)
        self.assertFalse(fx.open)
        row = certificate['files'][str(fx.database)]
        proof = row['sqlite_empty_wal']
        self.assertEqual(proof['status'], 'EMPTY_WAL_VALIDATED_NO_FRAMES')
        self.assertFalse(proof['provider_payload'])
        self.assertEqual(study.sha(row['certified_path']), fx.declaration['database']['expected_sha256'])
        self.assertEqual(certificate['sqlite_sidecar_resolution'], fx.inheritance['sqlite_sidecar_resolution'])
        self.assertEqual((len(fx.registry), certificate['required_count'], certificate['optional_sources_copied']), (5144, 2, 0))
        self.assertNotIn(str(fx.wal), certificate['files'])
        with patch.multiple(study, **fx.pinned_constants()):
            sidecar.validate_certificate(fx.inheritance, fx.registry, certificate)

    def test_default_guard_and_other_present_sidecars_are_not_exempted(self):
        for name in ('no_resolution', 'other_sidecar'):
            with self.subTest(name=name):
                fx = self.fixture(name, other_sidecar=name == 'other_sidecar')
                if name == 'no_resolution':
                    fx.inheritance.pop('sqlite_sidecar_resolution')
                with patch.multiple(study, **fx.pinned_constants()):
                    with self.assertRaisesRegex(study.InputBlocked, 'present SQLite sidecar'):
                        certify.registry_files(fx.inheritance)
                self.assertEqual(fx.reader_calls, [])

    def test_resolution_origin_path_role_SHA_and_diagnostic_pins_are_strict(self):
        for fault in ('registry', 'manifest', 'db_path', 'wal_path', 'role', 'db_sha', 'wal_sha', 'wal_size', 'diagnostic', 'owner'):
            with self.subTest(fault=fault):
                fx = self.fixture(fault)
                value = copy.deepcopy(fx.declaration)
                if fault in ('registry', 'manifest'):
                    value['registry_sha256' if fault == 'registry' else 'origin_manifest_sha256'] = '0' * 64
                elif fault in ('db_path', 'wal_path'):
                    value['database' if fault == 'db_path' else 'wal']['original_path'] += '.wrong'
                elif fault == 'role':
                    value['database'], value['wal'] = value['wal'], value['database']
                elif fault in ('db_sha', 'wal_sha'):
                    value['database' if fault == 'db_sha' else 'wal']['expected_sha256'] = '0' * 64
                elif fault == 'wal_size':
                    value['wal']['expected_size'] = True
                else:
                    value['diagnostic_result' if fault == 'diagnostic' else 'diagnostic_owner_report']['sha256'] = '0' * 64
                fx.resolution_path.write_text(json.dumps(value), encoding='utf-8')
                fx.inheritance['sqlite_sidecar_resolution'] = reference(fx.resolution_path)
                with patch.multiple(study, **fx.pinned_constants()):
                    with self.assertRaises(study.InputBlocked):
                        certify.registry_files(fx.inheritance)
                self.assertEqual(fx.reader_calls, [])

    def test_nonempty_missing_and_abnormal_EOF_WAL_block_before_DB_read(self):
        for fault in ('nonempty', 'missing', 'eof'):
            with self.subTest(fault=fault):
                fx = self.fixture(fault)
                if fault == 'nonempty':
                    fx.wal.write_bytes(b'active frame')
                elif fault == 'missing':
                    fx.wal.unlink()
                else:
                    fx.bad_eof = True
                self.failed(fx)
                self.assertEqual(fx.db_reads, 0)

    def test_either_deny_write_lock_failure_is_terminal_without_fallback(self):
        for role in ('database', 'wal'):
            with self.subTest(role=role):
                fx = self.fixture(role)
                fx.fail_lock = str(getattr(fx, role))
                self.failed(fx, PermissionError)
                self.assertEqual(fx.db_reads, 0)
                self.assertEqual(fx.reader_calls.count(fx.fail_lock), 1)

    def test_DB_or_WAL_stat_drift_during_DB_read_is_rejected(self):
        import os

        for role in ('database', 'wal'):
            with self.subTest(role=role):
                fx = self.fixture(role)

                def mutate(value, selected=role):
                    path = getattr(value, selected)
                    before = path.stat()
                    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns + 10_000_000))

                fx.callback = mutate
                self.failed(fx)
                failure = study.read(fx.root / 'generation.partial/certification_failure.json')
                self.assertIn(str(fx.database), failure['sqlite_sidecar_observations'])

    def test_same_size_and_mtime_but_changed_file_identity_is_rejected(self):
        fx = self.fixture()
        original = study.file_stat

        def identity(path):
            value = original(path)
            if str(path) == str(fx.wal) and fx.db_reads:
                return {**value, 'ino': value['ino'] + 1}
            return value

        with patch.object(study, 'file_stat', side_effect=identity):
            self.failed(fx)

    def test_DB_actual_hash_mismatch_never_replaces_old_expected(self):
        fx = self.fixture()
        expected = fx.declaration['database']['expected_sha256']
        fx.database.write_bytes(b'different finite DB bytes')
        self.failed(fx)
        differences = study.read(fx.root / 'generation.partial/source_differences.json')
        self.assertEqual(differences[0]['declared_sha256'], expected)
        self.assertNotEqual(differences[0]['source_sha256'], expected)

    def test_unknown_handle_identity_is_not_accepted_as_empty(self):
        fx = self.fixture()
        original = sidecar.file_identity

        def unknown(value):
            return {**original(value), 'ino': 0}

        with patch.object(sidecar, 'file_identity', side_effect=unknown):
            self.failed(fx)
        self.assertEqual(fx.db_reads, 0)

    def test_diagnostic_PASS_cannot_substitute_for_actual_copy_window_evidence(self):
        fx = self.fixture()
        certificate = study.read(self.copy(fx))
        row = certificate['files'][str(fx.database)]
        for fault in ('missing', 'status', 'flag', 'resolution', 'target_hash', 'target_stat'):
            with self.subTest(fault=fault):
                changed = copy.deepcopy(certificate)
                value = changed['files'][str(fx.database)]
                if fault == 'missing':
                    value.pop('sqlite_empty_wal')
                elif fault == 'target_hash':
                    value['certified_sha256'] = '0' * 64
                elif fault == 'target_stat':
                    value['sqlite_empty_wal']['database_target_stat']['ino'] += 1
                else:
                    proof = value['sqlite_empty_wal']
                    proof[{'status': 'status', 'flag': 'locks_held_for_database_stream', 'resolution': 'resolution'}[fault]] = {
                        'status': 'UNKNOWN', 'flag': False, 'resolution': {'path': 'wrong', 'sha256': '0' * 64}}[fault]
                with patch.multiple(study, **fx.pinned_constants()):
                    with self.assertRaises(study.InputBlocked):
                        sidecar.validate_certificate(fx.inheritance, fx.registry, changed)
        self.assertEqual(row['source_sha256'], fx.declaration['database']['expected_sha256'])
