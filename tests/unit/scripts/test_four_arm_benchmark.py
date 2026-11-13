"""Independent source-index binding; no real account, SQL or remote source reads."""
import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.research import four_arm_study as study
from scripts.research.four_arm_benchmark import trusted_benchmark, validate_report_benchmark
from scripts.research.four_arm_reports import read_bound_reports
from tests.unit.scripts.four_arm_proof_fixture import build_arm, complete_generations, seal


def reseal(reference):
    root = Path(reference['root'])
    (root / 'manifest.json').unlink()
    reference.update(seal(root))


class TrustedBenchmarkTest(unittest.TestCase):
    def test_declared_index_window_excludes_anchor_and_buffer(self):
        with tempfile.TemporaryDirectory() as tmp:
            days = ['2021-04-01', '2021-07-01', '2021-09-30']
            buffers = ['2021-10-08', '2021-10-11', '2021-10-12']
            rows = [('2021-03-31', 1000.), (days[0], 100.), (days[1], 105.), (days[2], 110.),
                    (buffers[0], 5000.), (buffers[1], 25.), (buffers[2], 2000.)]
            plan, _, reference = complete_generations(Path(tmp), main_days=days, buffer_days=buffers,
                main_navs=[1_010_000., 1_020_000., 1_010_000.], buffer_navs=[990_000., 1_040_000., 980_000.], index_rows=rows)
            with patch('scripts.research.four_arm_proof.source_blob', return_value=b'"fixture source"'):
                reports, _ = read_bound_reports(plan, {'F2:B': reference})
            value = reports['F2:B']['benchmark']
            self.assertEqual((value['start'], value['end'], value['n_days'], value['n_periods']), (days[0], days[-1], 3, 2))
            self.assertEqual((value['first_close'], value['last_close']), (100., 110.))
            self.assertAlmostEqual(value['annual'], 1.1 ** (242 / 2) - 1, places=7)
            self.assertEqual([r['date'] for r in value['curve']], days)
            self.assertTrue(reports['F2:B']['proof_verified'])

    def test_only_two_report_fields_and_reseal_cannot_flip_economics(self):
        with tempfile.TemporaryDirectory() as tmp:
            plan, _, reference = complete_generations(Path(tmp))
            with patch('scripts.research.four_arm_proof.source_blob', return_value=b'"fixture source"'):
                baseline, _ = read_bound_reports(plan, {'F2:B': reference})
                self.assertTrue(study.economics(baseline['F2:B'])[0])
                root = Path(reference['root'])
                untouched = {str(p.relative_to(root)): study.sha(p) for p in root.rglob('*')
                             if p.is_file() and p not in (root / 'B_report.json', root / 'manifest.json')}
                report = study.read_json(root / 'B_report.json')
                report['benchmark']['annual'] = 0.
                report['excess'] = report['annual']
                (root / 'B_report.json').write_text(json.dumps(report))
                reseal(reference)
                with self.assertRaisesRegex(ValueError, 'trusted source'):
                    read_bound_reports(plan, {'F2:B': reference})
                self.assertTrue(all(study.sha(root / p) == h for p, h in untouched.items()))

    def test_snapshot_or_reference_tamper_and_missing_rejected(self):
        for failure in ('snapshot', 'reference', 'missing', 'coverage'):
            with self.subTest(failure=failure), tempfile.TemporaryDirectory() as tmp:
                rows = [('2021-04-01', 100.)] if failure == 'coverage' else None
                if failure == 'coverage':
                    with self.assertRaisesRegex(ValueError, 'insufficient source coverage'):
                        complete_generations(Path(tmp), index_rows=rows)
                    continue
                plan, _, reference = complete_generations(Path(tmp))
                root = Path(reference['root'])
                path = root / 'benchmark_source/000300.SH.parquet'
                if failure == 'missing':
                    path.unlink()
                elif failure == 'snapshot':
                    path.write_bytes(b'changed but resealed')
                else:
                    path = root / 'benchmark_reference.json'
                    metadata = study.read_json(path)
                    metadata['snapshot_path'] = 'UNTRUSTED/000300.SH.parquet'
                    path.write_text(json.dumps(metadata))
                reseal(reference)
                with patch('scripts.research.four_arm_proof.source_blob', return_value=b'"fixture source"'):
                    if failure == 'missing':
                        reports, _ = read_bound_reports(plan, {'F2:B': reference})
                        self.assertFalse(study.summarize(plan, reports)['cells']['F2:B']['evidence_complete'])
                    else:
                        with self.assertRaises(ValueError):
                            read_bound_reports(plan, {'F2:B': reference})

    def test_all_arms_consistently_fake_benchmark_still_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            plan, ga_ref, reference = complete_generations(Path(tmp))
            ga, root = Path(ga_ref['root']), Path(reference['root'])
            contexts = study.read_json(root / 'execution_context.json')
            runtime = study.read_json(root / 'runtime_identity.json')
            days = sorted(study.read_json(root / 'input_identity.json')['metadata']['per_day_counts'])
            benchmark = trusted_benchmark(plan, 'F2')
            for arm in ('C', 'D'):
                runtime[arm] = build_arm(root, arm, contexts['A'], days, benchmark=benchmark)
                contexts[arm] = contexts['A']
            (root / 'runtime_identity.json').write_text(json.dumps(runtime))
            (root / 'execution_context.json').write_text(json.dumps(contexts))
            for folder, arm in ((ga, 'A'), (root, 'B'), (root, 'C'), (root, 'D')):
                path = folder / (arm + '_report.json')
                report = study.read_json(path)
                report['benchmark']['annual'] = 0.
                report['excess'] = report['annual']
                path.write_text(json.dumps(report))
            reseal(ga_ref)
            dependency = study.read_json(root / 'gate1_reference.json')
            dependency.update(ga_ref)
            (root / 'gate1_reference.json').write_text(json.dumps(dependency))
            reseal(reference)
            with patch('scripts.research.four_arm_proof.source_blob', return_value=b'"fixture source"'), \
                    self.assertRaisesRegex(ValueError, 'trusted source'):
                read_bound_reports(plan, {'F2:A': ga_ref, 'F2:B': reference, 'F2:C': reference, 'F2:D': reference})

    def test_f1_legacy_benchmark_comes_from_external_pin_not_memory_report(self):
        from scripts.research.four_arm_proof import F1_HEAD
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            actual = {'start': '2020-10-09', 'end': '2021-03-31', 'n_days': 118,
                      'n_periods': 117, 'cumulative': .07, 'annual': .15}
            (root / 'A_report.json').write_text(json.dumps({'benchmark': actual}))
            (root / 'code_identity.json').write_text(json.dumps({'reused_gate': {
                'execution_git_head': F1_HEAD, 'execution_git_dirty': False}}))
            (root / 'manifest.json').write_text(json.dumps({'files': {'A_report.json': study.sha(root / 'A_report.json')}}))
            plan = {'descriptor': {'f1_coverage': {'manifest_sha256': study.sha(root / 'manifest.json'),
                                                  'code_identity_sha256': study.sha(root / 'code_identity.json')}}}
            trusted = trusted_benchmark(plan, 'F1', root=root)
            validate_report_benchmark(actual, trusted)
            wrong = copy.deepcopy(actual)
            wrong['annual'] = 0.
            with self.assertRaisesRegex(ValueError, 'trusted source'):
                validate_report_benchmark(wrong, trusted)


if __name__ == '__main__':
    unittest.main()
