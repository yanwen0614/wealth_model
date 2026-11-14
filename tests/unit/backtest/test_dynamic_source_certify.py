import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from scripts.research import dynamic_position_study as study
from scripts.research import dynamic_source_certify as certify
from scripts.research.dynamic_position_artifacts import write
from tests.unit.backtest.dynamic_source_fixtures import SourceFirstFixture, reference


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

    def test_empty_closure_never_publishes_COMPLETE(self):
        final = self.root / 'generation'
        with patch.object(certify, 'registry_files', side_effect=AssertionError('must reject before source lookup')):
            with self.assertRaisesRegex(study.InputBlocked, 'empty/incomplete closure'):
                certify.materialize({}, final, str(self.root), 1024 * 1024, {})
        self.assertFalse(final.exists())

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
        from scripts.research.dynamic_position_artifacts import write

        recipe = self.root / 'recipe.json'
        write(recipe, {'inheritance': {}})
        with patch.object(certify, 'registry_files', return_value=entries), \
                patch.object(certify, 'recipe_inputs', return_value=({}, {})), \
                patch.object(certify, 'certification_plan', return_value={}), \
                patch.object(certify, 'locked_reader', side_effect=lambda path: Path(path).open('rb')), \
                patch('subprocess.check_output', side_effect=['e' * 40, '']), \
                patch.object(certify.shutil, 'disk_usage', return_value=SimpleNamespace(free=1024**4)):
            with self.assertRaisesRegex(study.InputBlocked, 'source SHA differs'):
                certify.materialize({}, final, str(self.root), 1024 * 1024,
                    prepare_recipe={'path': str(recipe), 'sha256': study.sha(recipe)})
        self.assertFalse(final.exists())
        staging = final.with_name('mismatch.partial')
        self.assertFalse((staging / 'COMPLETE.json').exists())
        differences = study.read(staging / 'source_differences.json')
        self.assertEqual(differences[0]['source_sha256'], self.expected)
        self.assertEqual(differences[0]['declared_sha256'], '0' * 64)
        self.assertEqual(study.read(staging / 'certification_failure.json')['status'], 'FAILED_NO_REUSABLE_CERTIFICATE')


class TestSourceFirstClosure(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[3] / 'tmp')
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.fixture = SourceFirstFixture(self.root)
        raw = self.root / '000001.SZ.parquet'
        raw.write_bytes(b'finite raw boundary, not market data')
        (self.root / 'metadata').mkdir()
        database = self.root / 'metadata/status.sqlite'
        database.write_bytes(b'finite DB boundary, never connected')
        self.entries = {str(path): {'path': str(path), 'resolved': str(path.resolve()), 'sha256': study.sha(path),
                                  'required': True, 'exists': True} for path in (raw, database)}
        self.recipe = {'schema': 'dynamic_prepare_recipe_v1', 'inheritance': {},
            'training_inventory': self.fixture.origin, 'benchmark': self.fixture.benchmark,
            'status_db_original': str(database)}
        write(self.root / 'recipe.json', self.recipe)
        self.recipe_ref = reference(self.root / 'recipe.json')

    def boundaries(self, producer=None):
        from scripts.research import dynamic_context_prepare

        stack = ExitStack()
        stack.enter_context(patch.multiple(study, INPUT_MANIFEST_SHA=self.fixture.origin['manifest']['sha256'],
            INPUT_INVENTORY_SHA=self.fixture.origin['inventory']['sha256'],
            HS300_SHA=self.fixture.benchmark['snapshot']['sha256'], HS300_REF_SHA=self.fixture.benchmark['reference']['sha256']))
        stack.enter_context(patch.object(certify, 'registry_files', return_value=self.entries))
        stack.enter_context(patch.object(dynamic_context_prepare, 'prepare_all', side_effect=producer or self.fixture.prepare_boundary))
        stack.enter_context(patch.object(study, 'verify_context', side_effect=self.fixture.context_boundary))
        return stack

    def materialize(self, name):
        return certify.materialize({}, self.root / name, str(self.root), 1024 * 1024, prepare_recipe=self.recipe_ref)

    def test_source_first_real_small_copies_reach_COMPLETE_and_keep_inventory_origin(self):
        def producer(*args):
            closure = self.fixture.prepare_boundary(*args)
            # 原--closure仍拒绝这批staging引用；source-first必须提供独立固定SHA映射。
            with self.assertRaisesRegex(study.InputBlocked, 'closure input anchor differs'):
                certify.closure_references(closure)
            return closure

        with self.boundaries(producer):
            certificate_path = self.materialize('published')
            certificate = study.read(certificate_path)
            complete = study.read(certificate_path.parent / 'COMPLETE.json')
            self.assertEqual(complete['certificate_sha256'], study.sha(certificate_path))
            self.assertEqual(complete['status'], 'COMPLETE')
            rebound = {}
            for role, original in self.fixture.artifacts['F1'].items():
                if role == 'checkpoint':
                    rebound[role] = original
                    continue
                row = certificate['closure_files']['F1/' + role]
                self.assertEqual(row['original_path'], original['path'])
                self.assertNotEqual(row['stream_source_path'], original['path'])
                self.assertEqual(study.sha(row['certified_path']), original['sha256'])
                rebound[role] = reference(row['certified_path'])
            result = study.verify_training_inventory({'descriptor': {'training_inventory': self.fixture.origin}},
                {'fold': 'F1', 'artifacts': rebound, 'inheritance': {'certification': reference(certificate_path)}})
            self.assertFalse(result['fresh_content_certification'])

    def test_source_first_wrong_role_original_path_mapping_SHA_and_stat_are_rejected(self):
        copy = certify.copy_closure
        for fault in ('role', 'original', 'mapping', 'sha', 'stat'):
            with self.subTest(fault=fault):
                def corrupted(references, root, final_root, *, case=fault, **kwargs):
                    rows = copy(references, root, final_root, **kwargs)
                    if root.name != 'seed':
                        return rows
                    row = rows['F1/predictions']
                    if case == 'role':
                        rows['F1/predictions'], rows['F1/config'] = rows['F1/config'], row
                    elif case == 'original':
                        row['original_path'] = str(self.root / 'wrong_original.npz')
                    elif case == 'mapping':
                        row['relative_path'] = rows['F1/config']['relative_path']
                    elif case == 'sha':
                        row['actual_sha256'] = '0' * 64
                    else:
                        row['certified_stat']['mtime_ns'] -= 1
                    return rows

                final = self.root / ('bad_' + fault)
                expected = ('closure input anchor differs' if fault == 'role' else
                            'closure parent-stage role/path/SHA anchor differs' if fault == 'original' else
                            'closure local (?:readonly/stat|content identity) changed')
                with self.boundaries(), patch.object(certify, 'copy_closure', side_effect=corrupted):
                    with self.assertRaisesRegex(study.InputBlocked, expected):
                        self.materialize(final.name)
                self.assertFalse(final.exists())
                partial = final.with_name(final.name + '.partial')
                self.assertTrue((partial / 'certification_failure.json').exists())
                self.assertFalse((partial / 'COMPLETE.json').exists())

    def test_source_first_parent_stage_cannot_change_after_its_SHA_is_fixed(self):
        import stat

        def producer(*args):
            closure = self.fixture.prepare_boundary(*args)
            path = Path(args[1]['path'])
            value = study.read(path)
            value['changed_after_seal'] = True
            path.chmod(stat.S_IWRITE)
            path.unlink()
            write(path, value)
            path.chmod(stat.S_IREAD)
            return closure

        with self.boundaries(producer):
            with self.assertRaisesRegex(study.InputBlocked, 'changed pinned file'):
                self.materialize('changed_stage')
        self.assertFalse((self.root / 'changed_stage').exists())

    def test_context_cannot_claim_another_parent_stage(self):
        def producer(*args):
            closure = self.fixture.prepare_boundary(*args)
            path = Path(closure['folds']['F1']['path'])
            spec = study.read(path)
            seal_path = Path(spec['context_seal']['path'])
            seal = study.read(seal_path)
            seal['parent_source_stage'] = {**args[1], 'sha256': '0' * 64}
            seal_path.unlink()
            write(seal_path, seal)
            spec['context_seal'] = reference(seal_path)
            path.unlink()
            write(path, spec)
            closure['folds']['F1'] = reference(path)
            return closure

        with self.boundaries(producer):
            with self.assertRaisesRegex(study.InputBlocked, 'context used another parent stage'):
                self.materialize('wrong_context_parent')
        self.assertFalse((self.root / 'wrong_context_parent').exists())
