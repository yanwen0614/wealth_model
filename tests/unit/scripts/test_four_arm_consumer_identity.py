"""Filesystem attribution tests using isolated ModuleType objects, never Torch."""
import hashlib
import json
import tempfile
import unittest
from contextlib import chdir, contextmanager
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

from scripts.research import four_arm_archive as archive


class ConsumerIdentityTest(unittest.TestCase):
    def setUp(self):
        parent = Path(__file__).resolve().parents[3] / 'tmp'
        self.temporary = tempfile.TemporaryDirectory(prefix='identity_fixture_', dir=parent)
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    def file(self, relative, data=b'value = 1\n'):
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return path

    def module(self, name, filename=None):
        module = ModuleType(name)
        module.__dict__['__file__'] = filename
        return module

    @contextmanager
    def isolated(self, registry):
        def git(argv, **kwargs):
            return SimpleNamespace(stdout='f' * 40 if argv[1] == 'rev-parse' else '')
        with chdir(self.root), patch.object(archive, '__file__', str(self.root / 'scripts/research/four_arm_archive.py')), \
             patch.object(archive, 'sys', SimpleNamespace(modules=registry)), \
             patch.object(archive.subprocess, 'run', side_effect=git):
            yield

    def test_external_relative_missing_file_is_not_project_source(self):
        module = self.module('vendor.ops', '_ops.py')
        with self.isolated({'vendor.ops': module}):
            identity = archive.consumer_identity()
        self.assertEqual(identity['loaded_source_sha256'], {})

    def test_external_relative_existing_cwd_file_is_not_project_source(self):
        self.file('_ops.py', b'unrelated_cwd_file = True\n')
        module = self.module('vendor.ops', '_ops.py')
        with self.isolated({'vendor.ops': module}):
            identity = archive.consumer_identity()
        self.assertNotIn('_ops.py', identity['loaded_source_sha256'])

    def test_dynamic_external_file_lookup_is_not_executed_or_attributed(self):
        calls = []
        module = ModuleType('vendor.dynamic')
        def dynamic(name):
            calls.append(name)
            if name == '__file__':
                return '_ops.py'
            raise AttributeError(name)
        module.__dict__['__getattr__'] = dynamic
        self.file('_ops.py')
        with self.isolated({'vendor.dynamic': module}):
            identity = archive.consumer_identity()
        self.assertEqual(calls, [])
        self.assertNotIn('_ops.py', identity['loaded_source_sha256'])

    def test_absolute_project_and_local_helper_source_hashes_are_complete(self):
        project = self.file('scripts/research/exact.py', b'exact = 17\n')
        helper = self.file('tmp/helper.py', b'helper = 23\n')
        registry = {'scripts.research.exact': self.module('scripts.research.exact', str(project)),
                    'acceptance_helper': self.module('acceptance_helper', str(helper))}
        with self.isolated(registry):
            identity = archive.consumer_identity()
        self.assertEqual(identity['loaded_source_sha256'], {
            'scripts/research/exact.py': hashlib.sha256(b'exact = 17\n').hexdigest(),
            'tmp/helper.py': hashlib.sha256(b'helper = 23\n').hexdigest()})

    def test_class_level_external_file_like_torch_ops_is_excluded(self):
        class Ops(ModuleType):
            __file__ = '_ops.py'
        module = Ops('vendor.class_ops')
        for present in (False, True):
            if present:
                self.file('_ops.py')
            with self.subTest(present=present), self.isolated({'vendor.class_ops': module}):
                identity = archive.consumer_identity()
            self.assertEqual(identity['loaded_source_sha256'], {})
            self.assertEqual(identity['external_source_exclusions']['vendor.class_ops']['reason'], 'relative_file')

    def test_nonpath_dynamic_file_is_not_coerced(self):
        class DynamicFile:
            def __str__(self):
                raise RuntimeError('must not coerce a dynamic module filename')
        module = self.module('vendor.nonpath', DynamicFile())
        with self.isolated({'vendor.nonpath': module}):
            self.assertEqual(archive.consumer_identity()['loaded_source_sha256'], {})

    def test_relative_exclusion_does_not_remove_absolute_local_source(self):
        path = self.file('_ops.py')
        registry = {'vendor.ops': self.module('vendor.ops', '_ops.py'),
                    'absolute_helper': self.module('absolute_helper', str(path))}
        with self.isolated(registry):
            identity = archive.consumer_identity()
        self.assertEqual(identity['loaded_source_sha256']['_ops.py'], hashlib.sha256(path.read_bytes()).hexdigest())

    def test_project_namespaces_reject_another_tree(self):
        for name in ('scripts.foreign', 'backtest.foreign'):
            with self.subTest(name=name), self.isolated({name: self.module(name, json.__file__)}), \
                 self.assertRaisesRegex(ValueError, 'another tree'):
                archive.consumer_identity()

    def test_project_namespaces_reject_missing_absolute_source(self):
        for name in ('scripts.missing', 'backtest.missing'):
            with self.subTest(name=name), self.isolated({name: self.module(name, str(self.root / 'missing.py'))}), \
                 self.assertRaises((ValueError, FileNotFoundError)):
                archive.consumer_identity()

    def test_project_namespaces_reject_relative_or_absent_source(self):
        self.file('relative.py')
        for name in ('scripts.relative', 'backtest.relative'):
            for value in ('relative.py', None):
                with self.subTest(name=name, value=value), self.isolated({name: self.module(name, value)}), \
                     self.assertRaises(ValueError):
                    archive.consumer_identity()

    def test_project_registry_alias_cannot_bypass_tree_guard(self):
        module = self.module('vendor.alias', json.__file__)
        with self.isolated({'scripts.alias': module}), self.assertRaisesRegex(ValueError, 'another tree'):
            archive.consumer_identity()

    def test_missing_absolute_local_source_is_not_silently_ignored(self):
        module = self.module('acceptance_helper', str(self.root / 'missing.py'))
        with self.isolated({'acceptance_helper': module}), self.assertRaises((ValueError, FileNotFoundError)):
            archive.consumer_identity()

    def test_source_drift_after_proof_still_rejected(self):
        source = self.file('scripts/research/exact.py')
        plan = self.file('plan.json', b'{"plan_sha256":"pinned"}')
        registry = {'scripts.research.exact': self.module('scripts.research.exact', str(source))}
        def mutate(*args, **kwargs):
            source.write_bytes(b'value = 2\n')
            return {}, {}
        inputs = {'plan': str(plan), 'plan_file_sha256': hashlib.sha256(plan.read_bytes()).hexdigest(),
                  'plan_sha256': 'pinned', 'archives': [], 'references': {}}
        resolver = SimpleNamespace(generations=[], bindings=lambda: [])
        with self.isolated(registry), patch.object(archive.study, 'validate_plan', side_effect=lambda p: p), \
             patch.object(archive, 'ArchiveResolver', return_value=resolver), \
             patch.object(archive, 'read_bound_reports', side_effect=mutate), \
             self.assertRaisesRegex(ValueError, 'consumer source changed during proof'):
            archive.summarize_archive(inputs)

    def test_external_relative_exclusion_and_dependency_scope_are_explicit(self):
        module = self.module('vendor.ops', '_ops.py')
        self.file('_ops.py')
        with self.isolated({'vendor.ops': module}):
            identity = archive.consumer_identity()
        self.assertEqual(identity['external_source_exclusions']['vendor.ops']['reason'], 'relative_file')
        self.assertFalse(identity['dependency_reproducibility_claimed'])


if __name__ == '__main__':
    unittest.main()
