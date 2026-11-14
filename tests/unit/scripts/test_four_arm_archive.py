"""Small sealed archives exercise path provenance without importing account code."""
import copy
import csv
import json
import tempfile
import unittest
from pathlib import Path

from scripts.research import four_arm_study as study
from scripts.research.four_arm_proof import verify_union_source


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding='utf-8')


def archive_fixture(base, *, fold='F2', role='four_arm', generation_name=None):
    name = generation_name or fold + '_' + role
    original = 'D:/deleted/tree/tmp/' + name
    root = base / ('archive_' + role)
    relative = 'source/worktree/tmp/' + name
    generation = root / relative
    ledger = generation / 'A/ledger.jsonl'
    ledger.parent.mkdir(parents=True)
    ledger.write_text('tiny ledger', encoding='utf-8')
    union = {'ledger': original + '/A/ledger.jsonl', 'event_count': 2,
             'scope': {'peak_union': 10, 'locked': 0}}
    write_json(generation / 'A_union.json', union)
    write_json(generation / 'code_identity.json', {'execution_git_head': 'a' * 40})
    write_json(generation / 'verdict.json', {'verdict': 'FAIL', 'completion': 'INCOMPLETE'})
    files = {p.relative_to(generation).as_posix(): study.sha(p)
             for p in generation.rglob('*') if p.is_file()}
    write_json(generation / 'manifest.json', {'files': files})
    entries = [{'source': original + '/' + p.relative_to(generation).as_posix(),
                'relative_path': p.relative_to(root).as_posix(),
                'bytes': p.stat().st_size, 'sha256': study.sha(p)}
               for p in generation.rglob('*') if p.is_file()]
    spec = {'archive_root': str(root), 'generation_relative': relative,
            'original_root': original, 'fold': fold, 'role': role,
            'execution_head': 'a' * 40, 'manifest_sha256': study.sha(generation / 'manifest.json')}
    reseal(root, entries, spec)
    return spec, generation, union, entries


def reseal(root, entries, spec):
    write_json(root / 'provenance/source_map.json', {'entries': entries})
    rows = [{k: e[k] for k in ('relative_path', 'bytes', 'sha256')} for e in entries]
    path = root / 'provenance/source_map.json'
    rows.append({'relative_path': 'provenance/source_map.json',
                 'bytes': path.stat().st_size, 'sha256': study.sha(path)})
    with (root / 'SHA256SUMS.csv').open('w', encoding='utf-8', newline='') as handle:
        writer: csv.DictWriter[str] = csv.DictWriter(handle, fieldnames=('relative_path', 'bytes', 'sha256'))
        writer.writeheader()
        writer.writerows(rows)
    spec.update(catalog_sha256=study.sha(root / 'SHA256SUMS.csv'), source_map_sha256=study.sha(path))


def refresh_generation(spec, generation):
    files = {p.relative_to(generation).as_posix(): study.sha(p)
             for p in generation.rglob('*') if p.is_file() and p != generation / 'manifest.json'}
    write_json(generation / 'manifest.json', {'files': files})
    root = Path(spec['archive_root'])
    entries = [{'source': spec['original_root'] + '/' + p.relative_to(generation).as_posix(),
                'relative_path': p.relative_to(root).as_posix(), 'bytes': p.stat().st_size, 'sha256': study.sha(p)}
               for p in generation.rglob('*') if p.is_file()]
    spec['manifest_sha256'] = study.sha(generation / 'manifest.json')
    reseal(root, entries, spec)


class ArchivePathTest(unittest.TestCase):
    def setUp(self):
        temporary_root = Path(__file__).resolve().parents[3] / 'tmp'
        temporary_root.mkdir(exist_ok=True)
        self.temporary = tempfile.TemporaryDirectory(dir=temporary_root)
        self.addCleanup(self.temporary.cleanup)
        self.spec, self.root, self.union, self.entries = archive_fixture(Path(self.temporary.name))

    def resolver(self):
        from scripts.research.four_arm_archive_paths import ArchiveResolver
        return ArchiveResolver([self.spec])

    def test_deleted_source_resolves_exact_archive_and_preserves_bytes(self):
        resolver = self.resolver()
        before = {p: study.sha(p) for p in self.root.rglob('*') if p.is_file()}
        recomputed = {**self.union, 'ledger': str(self.root / 'A/ledger.jsonl')}
        verify_union_source(self.root, 'A', recomputed, archive=resolver)
        self.assertEqual(before, {p: study.sha(p) for p in before})
        self.assertFalse(Path(self.union['ledger']).exists())

    def test_external_pins_and_execution_head_fail_closed(self):
        for field in ('catalog_sha256', 'source_map_sha256', 'manifest_sha256', 'execution_head'):
            with self.subTest(field=field):
                original = self.spec[field]
                self.spec[field] = 'f' * len(original)
                with self.assertRaises(ValueError):
                    self.resolver()
                self.spec[field] = original

    def test_payload_tamper_and_size_rejected(self):
        path = self.root / 'A/ledger.jsonl'
        for data in (b'fake ledger', b'tiny ledger extra'):
            with self.subTest(data=data):
                path.write_bytes(data)
                with self.assertRaises(ValueError):
                    self.resolver()
        path.write_bytes(b'tiny ledger')

    def test_duplicate_traversal_wrong_role_generation_and_missing_mapping_rejected(self):
        original = copy.deepcopy(self.entries)
        ledger_index = next(i for i, e in enumerate(original) if e['source'].endswith('/A/ledger.jsonl'))
        def duplicate_source(entries):
            entries.append(copy.deepcopy(entries[ledger_index]))
        def duplicate_target(entries):
            entries.append({**entries[ledger_index], 'source': 'D:/other/ledger.jsonl'})
        mutations = [duplicate_source, duplicate_target,
                     lambda e: e[ledger_index].update(relative_path='../escape'),
                     lambda e: e[ledger_index].update(source=e[ledger_index]['source'].replace('/A/', '/B/')),
                     lambda e: e[ledger_index].update(source=e[ledger_index]['source'].replace('F2_four_arm', 'other')),
                     lambda e: e[ledger_index].update(relative_path=e[ledger_index]['relative_path'].replace('/A/', '/B/')),
                     lambda e: e[ledger_index].update(bytes=True),
                     lambda e: e.pop(ledger_index)]
        for mutate in mutations:
            with self.subTest(mutation=mutate):
                entries = copy.deepcopy(original)
                mutate(entries)
                reseal(Path(self.spec['archive_root']), entries, self.spec)
                with self.assertRaises(ValueError):
                    self.resolver()
        reseal(Path(self.spec['archive_root']), original, self.spec)

    def test_exact_saved_role_and_recomputed_physical_source_required(self):
        resolver = self.resolver()
        expected = str(self.root / 'A/ledger.jsonl')
        for source in ('D:/other/ledger.jsonl', self.union['ledger'].replace('/A/', '/B/'),
                       self.union['ledger'].replace('F2_four_arm', 'other'), expected, 'ledger.jsonl'):
            with self.subTest(source=source), self.assertRaises(ValueError):
                resolver.saved_ledger(self.root, 'A', source)
        other = self.root / 'other/ledger.jsonl'
        other.parent.mkdir()
        other.write_bytes((self.root / 'A/ledger.jsonl').read_bytes())
        with self.assertRaisesRegex(ValueError, 'ledger source'):
            verify_union_source(self.root, 'A', {**self.union, 'ledger': str(other)}, archive=resolver)

    def test_nonpath_union_values_and_types_remain_exact(self):
        resolver = self.resolver()
        for value in (3, 2.0, '2', True, None):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, 'raw union proof differs'):
                verify_union_source(self.root, 'A', {**self.union, 'event_count': value,
                    'ledger': str(self.root / 'A/ledger.jsonl')}, archive=resolver)

    def test_drive_syntax_only_posix_case_preserved(self):
        from scripts.research.four_arm_archive_paths import source_key
        self.assertEqual(source_key('d:\\Old\\A\\ledger.jsonl'), 'D:/Old/A/ledger.jsonl')
        self.assertNotEqual(source_key('/Old/A'), source_key('/old/A'))
        self.assertNotEqual(source_key('D:/Old/A'), source_key('D:/old/A'))
        resolver = self.resolver()
        self.assertEqual(resolver.saved_ledger(self.root, 'A', self.union['ledger'].replace('D:', 'd:')),
                         self.root / 'A/ledger.jsonl')

    def test_reference_fold_role_manifest_and_unpinned_generation_rejected(self):
        resolver = self.resolver()
        reference = {'root': self.spec['original_root'], 'manifest_sha256': self.spec['manifest_sha256']}
        self.assertEqual(resolver.reference_root(reference, 'F2', 'A'), self.root)
        self.assertEqual(resolver.bindings()[0]['execution_head'], 'a' * 40)
        for fold, arm, gate in (('F3', 'A', False), ('F2', 'A_deg', False), ('F2', 'A', True)):
            with self.subTest(fold=fold, arm=arm, gate=gate), self.assertRaises(ValueError):
                resolver.reference_root(reference, fold, arm, gate1=gate)
        for bad in ({**reference, 'root': 'D:/other/' + self.root.name},
                    {**reference, 'manifest_sha256': 'f' * 64}):
            with self.assertRaises(ValueError):
                resolver.reference_root(bad, 'F2', 'A')

    def test_recursive_a_reference_uses_sealed_child_and_rejects_wrong_fold(self):
        from scripts.research.four_arm_archive_paths import ArchiveResolver
        from scripts.research.four_arm_reports import read_bound_reports
        from tests.unit.scripts.test_four_arm_study import descriptor
        base = Path(self.temporary.name)
        parent, parent_root, _, _ = archive_fixture(base / 'recursive', generation_name='fixture_F2_four')
        child, child_root, _, _ = archive_fixture(base / 'recursive', role='gate1', generation_name='fixture_F2_GA')
        linked = {'root': child['original_root'], 'manifest_sha256': child['manifest_sha256']}
        write_json(parent_root / 'A_reference.json', linked)
        refresh_generation(parent, parent_root)
        plan = study.make_plan(descriptor())
        reference = {'root': parent['original_root'], 'manifest_sha256': parent['manifest_sha256']}
        resolver = ArchiveResolver([parent, child])
        # This fixture intentionally lacks financial proof: recursion must retain incompleteness.
        reports, bindings = read_bound_reports(plan, {'F2:A': reference}, archive=resolver)
        self.assertFalse(reports['F2:A']['generation_complete'])
        self.assertEqual(bindings['F2:A']['root'], str(child_root))
        self.assertEqual(len(resolver.bindings()), 2)
        child['fold'] = 'F3'
        with self.assertRaisesRegex(ValueError, 'fold/manifest'):
            read_bound_reports(plan, {'F2:A': reference}, archive=ArchiveResolver([parent, child]))
        child.update(fold='F2', role='four_arm')
        with self.assertRaisesRegex(ValueError, 'generation role'):
            read_bound_reports(plan, {'F2:A': reference}, archive=ArchiveResolver([parent, child]))
        with self.assertRaisesRegex(ValueError, 'not explicitly pinned'):
            read_bound_reports(plan, {'F2:A': reference}, archive=ArchiveResolver([parent]))

    def test_consumer_summary_preserves_dual_identity_and_incomplete_cells(self):
        from scripts.research.four_arm_archive import summarize_archive
        from tests.unit.scripts.test_four_arm_study import descriptor
        base = Path(self.temporary.name)
        spec, generation, _, _ = archive_fixture(base / 'summary', role='gate1', generation_name='fixture_F2_GA')
        plan_path = base / 'original_plan.json'
        plan = study.make_plan(descriptor())
        write_json(plan_path, plan)
        source = {'plan': str(plan_path), 'plan_file_sha256': study.sha(plan_path),
                  'plan_sha256': plan['plan_sha256'], 'archives': [spec],
                  'references': {'F2:A': {'root': spec['original_root'], 'manifest_sha256': spec['manifest_sha256']}}}
        before = {p: study.sha(p) for p in generation.rglob('*') if p.is_file()}
        result = summarize_archive(source)
        self.assertNotEqual(result['consumer']['consumer_head'], spec['execution_head'])
        self.assertEqual(result['producer_archives'][0]['execution_head'], 'a' * 40)
        self.assertEqual(result['plan_file_sha256'], study.sha(plan_path))
        self.assertFalse(result['complete'])
        self.assertEqual(len(result['cells']), 40)
        self.assertFalse(result['cells']['F2:A']['evidence_complete'])
        self.assertIsNone(result['economics']['A']['joint_ge_8_of_10'])
        self.assertEqual(before, {p: study.sha(p) for p in before})
        for key in ('plan_file_sha256', 'plan_sha256'):
            with self.subTest(key=key), self.assertRaises(ValueError):
                summarize_archive({**source, key: 'f' * 64})

    def test_catalog_map_and_manifest_drift_after_open_rejected(self):
        for name in ('SHA256SUMS.csv', 'provenance/source_map.json'):
            path = Path(self.spec['archive_root']) / name
            original = path.read_bytes()
            resolver = self.resolver()
            path.write_bytes(original + b' ')
            with self.subTest(name=name), self.assertRaises(ValueError):
                resolver.generations[0].verify_generation()
            path.write_bytes(original)

    def test_gate1_dependency_resolves_original_root_before_raw_completeness_check(self):
        from scripts.research.four_arm_archive_paths import ArchiveResolver
        from scripts.research.four_arm_proof import verify_gate1
        base = Path(self.temporary.name)
        spec, _, _, _ = archive_fixture(base / 'dependency', role='gate1')
        reference = {'root': spec['original_root'], 'manifest_sha256': spec['manifest_sha256']}
        resolver = ArchiveResolver([spec])
        # Path binding succeeds, then the unchanged financial-evidence gate rejects this tiny fixture.
        with self.assertRaisesRegex(ValueError, 'G-A reference lacks full raw evidence'):
            verify_gate1({}, 'F2', reference, {}, archive=resolver)
        self.assertEqual(resolver.bindings()[0]['original_root'], spec['original_root'])
        with self.assertRaisesRegex(ValueError, 'fold/manifest'):
            verify_gate1({}, 'F3', reference, {}, archive=resolver)
        spec['role'] = 'four_arm'
        with self.assertRaisesRegex(ValueError, 'arm/role'):
            verify_gate1({}, 'F2', reference, {}, archive=ArchiveResolver([spec]))

    def test_explicit_complete_archive_copy_keeps_original_sealed_mapping(self):
        import shutil

        from scripts.research.four_arm_archive_paths import ArchiveResolver
        clone = Path(self.temporary.name) / 'declared_archive_copy'
        shutil.copytree(self.spec['archive_root'], clone)
        spec = {**self.spec, 'archive_root': str(clone)}
        resolver = ArchiveResolver([spec])
        root = resolver.reference_root({'root': spec['original_root'],
                                       'manifest_sha256': spec['manifest_sha256']}, 'F2', 'A')
        self.assertNotEqual(root, self.root)
        verify_union_source(root, 'A', {**self.union, 'ledger': str(root / 'A/ledger.jsonl')}, archive=resolver)

    def test_archive_parser_not_part_of_frozen_producer_consumed_set(self):
        from scripts.research.four_arm_proof import CONSUMED_FILES
        self.assertNotIn('scripts/research/four_arm_archive.py', CONSUMED_FILES)
        self.assertNotIn('scripts/research/four_arm_archive_paths.py', CONSUMED_FILES)

    def test_live_reference_still_rejects_cross_head_and_cross_plan(self):
        from unittest.mock import patch

        from scripts.research.four_arm_reference import bind_reference
        from tests.unit.scripts.test_four_arm_study import descriptor
        plan = study.make_plan(descriptor())
        root = Path(plan['nodes']['F2:G-A']['generation'])
        saved = {'plan.json': {'fold': plan['descriptor']['inputs']['F2']['fold'],
                              'study_plan_sha256': plan['plan_sha256'], 'A_deg_policy': study.policy('A_deg')},
                 'input_identity.json': {'hashes': {}}, 'code_identity.json': {'execution_git_head': 'a' * 40}}
        with patch('scripts.research.four_arm_proof.verify_gate1', return_value=(root, {}, saved)) as proof:
            with self.assertRaisesRegex(ValueError, 'execution code/core differs'):
                bind_reference(root, 'c' * 64, plan, 'F2', {'hashes': {}},
                               {'reused_gate': {'execution_git_head': 'b' * 40}})
            self.assertNotIn('archive', proof.call_args.kwargs)
            saved['plan.json']['study_plan_sha256'] = 'f' * 64
            with self.assertRaisesRegex(ValueError, 'different plan'):
                bind_reference(root, 'c' * 64, plan, 'F2', {'hashes': {}},
                               {'reused_gate': {'execution_git_head': 'a' * 40}})

    def test_consumer_rejects_project_import_shadowed_by_another_tree(self):
        import sys
        from types import ModuleType
        from unittest.mock import patch

        from scripts.research.four_arm_archive import consumer_identity
        module = ModuleType('scripts.research.external_shadow')
        module.__file__ = json.__file__
        with patch.dict(sys.modules, {module.__name__: module}), self.assertRaisesRegex(ValueError, 'another tree'):
            consumer_identity()


if __name__ == '__main__':
    unittest.main()
