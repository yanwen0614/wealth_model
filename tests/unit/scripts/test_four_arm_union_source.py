"""Union provenance uses actual files; all remaining persisted fields stay exact."""
import copy
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.research import four_arm_study as study
from scripts.research.four_arm_proof import verify_gate1
from scripts.research.four_arm_reference import load_reference
from scripts.research.four_arm_reports import read_bound_reports
from tests.unit.scripts.four_arm_proof_fixture import complete_generations, seal


class UnionReferenceChainTest(unittest.TestCase):
    @unittest.skipUnless(os.name == 'nt', 'physical Windows drive spelling')
    def test_producer_drive_case_survives_full_resolved_reference_chain(self):
        temporary_root = Path(__file__).resolve().parents[3] / 'tmp'
        temporary_root.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=temporary_root) as temporary:
            plan, reference, _ = complete_generations(Path(temporary))
            root = Path(reference['root'])
            for arm in ('A', 'A_deg'):
                path = root / (arm + '_union.json')
                value = study.read_json(path)
                value['ledger'] = value['ledger'][0].lower() + value['ledger'][1:]
                path.write_text(json.dumps(value))
            (root / 'manifest.json').unlink()
            reference.update(seal(root))
            reference['root'] = str(root)[0].lower() + str(root)[1:]
            resolved, _, saved = load_reference(reference['root'], reference['manifest_sha256'])
            self.assertNotEqual(str(resolved)[0], saved['A_union.json']['ledger'][0])
            before = {str(p.relative_to(root)): study.sha(p) for p in root.rglob('*') if p.is_file()}
            with patch('scripts.research.four_arm_proof.source_blob', return_value=b'"fixture source"'):
                verify_gate1(plan, 'F2', reference, saved['code_identity.json'])
                reports, _ = read_bound_reports(plan, {'F2:A': reference})
            self.assertTrue(reports['F2:A']['proof_verified'])
            self.assertEqual(before, {str(p.relative_to(root)): study.sha(p) for p in root.rglob('*') if p.is_file()})


class UnionSourceTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.ledger = self.root / 'A/ledger.jsonl'
        self.ledger.parent.mkdir()
        self.ledger.write_text('bound ledger bytes')
        self.value = {'ledger': str(self.ledger), 'event_count': 2,
                      'scope': {'peak_union': 10, 'states': [{'union': 10, 'locked': 0}]}}
        self.saved = copy.deepcopy(self.value)

    def persist(self):
        union = self.root / 'A_union.json'
        union.write_text(json.dumps(self.saved))
        (self.root / 'manifest.json').write_text(json.dumps({'files': {
            'A/ledger.jsonl': study.sha(self.ledger), 'A_union.json': study.sha(union)}}))

    def verify(self):
        from scripts.research.four_arm_proof import verify_union_source
        self.persist()
        verify_union_source(self.root, 'A', self.value)

    def test_exact_source_and_all_fields_pass_without_mutation(self):
        before = copy.deepcopy(self.value)
        self.verify()
        self.assertEqual(before, self.value)

    def test_different_file_with_identical_basename_and_content_rejected(self):
        other = self.root / 'other/ledger.jsonl'
        other.parent.mkdir()
        other.write_bytes(self.ledger.read_bytes())
        self.saved['ledger'] = str(other)
        with self.assertRaisesRegex(ValueError, 'ledger source'):
            self.verify()

    def test_missing_relative_or_wrong_type_ledger_rejected(self):
        for value in (None, 3, {}, '', 'ledger.jsonl', str(self.root / 'missing/ledger.jsonl')):
            with self.subTest(value=value):
                self.saved = {**self.value, 'ledger': value}
                with self.assertRaises(ValueError):
                    self.verify()
        self.saved = copy.deepcopy(self.value)
        del self.saved['ledger']
        with self.assertRaises(ValueError):
            self.verify()

    def test_different_hardlink_path_is_not_a_ledger_reference_substitute(self):
        other = self.root / 'other_ledger.jsonl'
        try:
            os.link(self.ledger, other)
        except OSError as exc:
            self.skipTest(str(exc))
        self.saved['ledger'] = str(other)
        with self.assertRaisesRegex(ValueError, 'ledger source'):
            self.verify()

    def test_any_statistic_field_or_type_difference_rejected(self):
        mutations = [lambda v: v.update(event_count=3),
                     lambda v: v.update(event_count=2.0),
                     lambda v: v.update(event_count='2'),
                     lambda v: v['scope'].update(peak_union=9),
                     lambda v: v['scope']['states'][0].update(locked=1),
                     lambda v: v['scope']['states'][0].update(locked=False),
                     lambda v: v.update(extra='unexpected'),
                     lambda v: v.pop('scope')]
        for mutate in mutations:
            with self.subTest(mutate=mutate):
                self.saved = copy.deepcopy(self.value)
                mutate(self.saved)
                with self.assertRaisesRegex(ValueError, 'raw union proof differs'):
                    self.verify()

    def test_missing_or_changed_manifest_ledger_binding_rejected(self):
        from scripts.research.four_arm_proof import verify_union_source
        for binding in (None, '0' * 64):
            with self.subTest(binding=binding):
                self.persist()
                manifest = study.read_json(self.root / 'manifest.json')
                if binding is None:
                    del manifest['files']['A/ledger.jsonl']
                else:
                    manifest['files']['A/ledger.jsonl'] = binding
                (self.root / 'manifest.json').write_text(json.dumps(manifest))
                with self.assertRaisesRegex(ValueError, 'manifest'):
                    verify_union_source(self.root, 'A', self.value)

    @unittest.skipUnless(os.name == 'nt', 'physical Windows drive spelling')
    def test_windows_same_file_drive_case_accepted(self):
        self.saved['ledger'] = str(self.ledger)[0].lower() + str(self.ledger)[1:]
        self.verify()

    @unittest.skipIf(os.name == 'nt', 'physical case-sensitive POSIX files')
    def test_posix_distinct_case_files_are_not_folded(self):
        other = self.ledger.with_name('Ledger.jsonl')
        other.write_bytes(self.ledger.read_bytes())
        self.saved['ledger'] = str(other)
        with self.assertRaisesRegex(ValueError, 'ledger source'):
            self.verify()


if __name__ == '__main__':
    unittest.main()
