import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from scripts.research import dynamic_position_study as study
from scripts.research import dynamic_source_certify as certify


class TestSourceCertification(unittest.TestCase):
    def setUp(self):
        parent = Path(__file__).resolve().parents[3] / 'tmp'
        parent.mkdir(exist_ok=True)
        self.temporary = tempfile.TemporaryDirectory(dir=parent)
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.source = self.root / '000001.SZ.parquet'
        self.source.write_bytes(b'original sealed source bytes')
        self.expected = study.sha(self.source)

    def test_saved_metadata_without_sizes_does_not_invent_copy_estimate(self):
        entries = {'source': {'required': True, 'exists': True, 'sha256': 'a' * 64}}
        with patch.object(certify, 'registry_files', return_value=entries):
            plan = certify.certification_plan({}, 4096)
        self.assertIsNone(plan['required_bytes_from_saved_metadata'])
        self.assertEqual(plan['fresh_content_reads'], 0)
        self.assertEqual(plan['copies_started'], 0)

    def test_exact_closure_copy_is_independent_and_has_own_path_identity(self):
        staging = self.root / 'staging'
        staging.mkdir()
        final = self.root / 'published'
        with patch.object(certify, 'locked_reader', side_effect=lambda path: Path(path).open('rb')):
            copied = certify.copy_closure({'F1/config': {'path': str(self.source), 'sha256': self.expected}}, staging, final)
        row = copied['F1/config']
        target = staging / row['relative_path']
        self.source.write_bytes(b'source later changed')
        self.assertEqual(study.sha(target), self.expected)
        self.assertNotEqual(target.resolve(), self.source.resolve())
        self.assertEqual(row['certified_path'], str(final / row['relative_path']))

    def test_wrong_expected_SHA_stops_without_replacing_identity(self):
        staging = self.root / 'failed'
        staging.mkdir()
        with patch.object(certify, 'locked_reader', side_effect=lambda path: Path(path).open('rb')):
            with self.assertRaisesRegex(study.InputBlocked, 'closure content mismatch'):
                certify.copy_closure({'F1/config': {'path': str(self.source), 'sha256': '0' * 64}}, staging, self.root / 'final')
        self.assertFalse((self.root / 'final').exists())
        self.assertEqual(study.sha(self.source), self.expected)

    def test_success_publishes_COMPLETE_after_independent_copy(self):
        entries = {str(self.source): {'path': str(self.source), 'resolved': str(self.source.resolve()),
                    'required': True, 'exists': True, 'sha256': self.expected}}
        final = self.root / 'generation'
        with patch.object(certify, 'registry_files', return_value=entries), \
                patch.object(certify, 'closure_references', return_value={}), \
                patch.object(certify, 'locked_reader', side_effect=lambda path: Path(path).open('rb')), \
                patch('subprocess.check_output', side_effect=['e' * 40, '']), \
                patch.object(certify.shutil, 'disk_usage', return_value=SimpleNamespace(free=1024**4)):
            certificate = certify.materialize({}, final, str(self.root), 1024 * 1024, {})
        self.assertTrue((final / 'COMPLETE.json').is_file())
        self.assertFalse(final.with_name('generation.partial').exists())
        saved = study.read(certificate)
        row = saved['files'][str(self.source)]
        self.assertEqual(study.sha(row['certified_path']), self.expected)
        self.assertEqual(row['source_before'], row['source_after'])
        self.assertEqual(study.read(final / 'COMPLETE.json')['certificate_sha256'], study.sha(certificate))

    def test_stat_drift_since_preflight_is_not_silently_recertified(self):
        staging = self.root / 'drifted'
        staging.mkdir()
        expected = study.file_stat(self.source)
        expected['mtime_ns'] -= 1
        with patch.object(certify, 'locked_reader', side_effect=AssertionError('must fail before reading')):
            with self.assertRaisesRegex(study.InputBlocked, 'preflight'):
                certify.copy_closure({'F1/config': {'path': str(self.source), 'sha256': self.expected}}, staging,
                                     self.root / 'final', expected_stats={'F1/config': expected})

    def test_stream_cannot_exceed_explicit_copy_budget(self):
        staging = self.root / 'budget'
        staging.mkdir()
        with patch.object(certify, 'locked_reader', side_effect=lambda path: Path(path).open('rb')):
            with self.assertRaisesRegex(study.InputBlocked, 'byte budget'):
                certify.copy_closure({'F1/config': {'path': str(self.source), 'sha256': self.expected}}, staging,
                                     self.root / 'final', byte_budget=1)
        self.assertFalse((self.root / 'final').exists())

    def test_source_SHA_mismatch_preserves_diagnostic_and_never_COMPLETE(self):
        entries = {str(self.source): {'path': str(self.source), 'resolved': str(self.source.resolve()),
                    'required': True, 'exists': True, 'sha256': '0' * 64}}
        final = self.root / 'mismatch'
        with patch.object(certify, 'registry_files', return_value=entries), \
                patch.object(certify, 'closure_references', return_value={}), \
                patch.object(certify, 'locked_reader', side_effect=lambda path: Path(path).open('rb')), \
                patch('subprocess.check_output', side_effect=['e' * 40, '']), \
                patch.object(certify.shutil, 'disk_usage', return_value=SimpleNamespace(free=1024**4)):
            with self.assertRaisesRegex(study.InputBlocked, 'source SHA differs'):
                certify.materialize({}, final, str(self.root), 1024 * 1024, {})
        self.assertFalse(final.exists())
        staging = final.with_name('mismatch.partial')
        self.assertFalse((staging / 'COMPLETE.json').exists())
        differences = study.read(staging / 'source_differences.json')
        self.assertEqual(differences[0]['source_sha256'], self.expected)
        self.assertEqual(differences[0]['declared_sha256'], '0' * 64)
        self.assertEqual(study.read(staging / 'certification_failure.json')['status'], 'FAILED_NO_REUSABLE_CERTIFICATE')
