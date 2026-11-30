"""Raw/source newline relations and core main-window metric binding regressions."""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.research import four_arm_study as study
from scripts.research.four_arm_proof import verify_source_record
from scripts.research.four_arm_reports import read_bound_reports
from tests.unit.scripts.four_arm_proof_fixture import complete_generations, seal


class SourceRelationTest(unittest.TestCase):
    def test_mixed_newlines_need_exact_raw_sha_and_equal_git_content(self):
        canonical = b'first\nsecond\nthird\n'
        with tempfile.TemporaryDirectory() as tmp:
            raw = Path(tmp) / 'archived.py'
            raw.write_bytes(b'first\r\nsecond\nthird\r\n')
            checksum = study.sha(raw)
            with patch('scripts.research.four_arm_proof.source_blob', return_value=canonical):
                relation = verify_source_record('a'*40, 'module.py', checksum, raw_path=raw)
                self.assertEqual(relation['raw_sha256'], checksum)
                self.assertEqual(relation['canonical_sha256'], hashlib.sha256(canonical).hexdigest())
                self.assertEqual((relation['crlf_count'], relation['independent_lf_count']), (2, 1))
                with self.assertRaisesRegex(ValueError, 'raw source SHA'):
                    verify_source_record('a'*40, 'module.py', '0'*64, raw_path=raw)
                raw.write_bytes(b'first\r\nCHANGED\nthird\r\n')
                with self.assertRaisesRegex(ValueError, 'non-newline difference'):
                    verify_source_record('a'*40, 'module.py', study.sha(raw), raw_path=raw)

    def test_historical_source_without_raw_copy_only_accepts_exact_git_sha(self):
        with patch('scripts.research.four_arm_proof.source_blob', return_value=b'line\n'):
            relation = verify_source_record('a'*40, 'does-not-exist.py', hashlib.sha256(b'line\r\n').hexdigest())
            self.assertEqual(relation['relation'], 'EXACT_GIT_LF_OR_CRLF_SHA')
            with self.assertRaisesRegex(ValueError, 'raw source required'):
                verify_source_record('a'*40, 'does-not-exist.py', '1'*64)


def reseal(reference):
    root = Path(reference['root'])
    (root / 'manifest.json').unlink()
    return seal(root)


class MainEconomicsTest(unittest.TestCase):
    def test_nonconstant_main_and_different_buffer_use_main_scope(self):
        with tempfile.TemporaryDirectory() as tmp:
            plan, _, reference = complete_generations(Path(tmp), main_navs=[1_020_000., 1_010_000.],
                                                     buffer_navs=[1_030_000., 980_000., 1_040_000.])
            with patch('scripts.research.four_arm_proof.source_blob', return_value=b'"fixture source"'):
                reports, _ = read_bound_reports(plan, {'F2:B': reference})
            report = reports['F2:B']
            self.assertTrue(study.economics(report)[0])
            self.assertAlmostEqual(report['total_return'], .01)
            self.assertAlmostEqual(report['max_drawdown'], 1 - 1_010_000 / 1_020_000)
            self.assertAlmostEqual(report['turnover'], 100 / (2 * 1_010_000))
            self.assertNotAlmostEqual(report['total_return'], 1_040_000 / 1_000_000 - 1)

    def test_joint_report_run_forgery_cannot_override_main_nav(self):
        for key, wrong in (('total_return', .01), ('max_drawdown', .25), ('turnover', .5)):
            with self.subTest(key=key), tempfile.TemporaryDirectory() as tmp:
                plan, _, reference = complete_generations(Path(tmp))
                root = Path(reference['root'])
                run = study.read_json(root / 'B/run.json')
                report = study.read_json(root / 'B_report.json')
                run['account_evaluation'][key] = report[key] = wrong
                report['annual'] = (1 + report['total_return']) ** 242 - 1
                report['excess'] = report['annual'] - report['benchmark']['annual']
                (root / 'B/run.json').write_text(json.dumps(run))
                (root / 'B_report.json').write_text(json.dumps(report))
                reference = reseal(reference)
                with patch('scripts.research.four_arm_proof.source_blob', return_value=b'"fixture source"'), \
                        self.assertRaisesRegex(ValueError, 'raw main NAV/trades'):
                    read_bound_reports(plan, {'F2:B': reference})

    def test_resultstore_conflict_or_missing_metric_is_rejected(self):
        for failure in ('return', 'drawdown', 'turnover', 'missing'):
            with self.subTest(failure=failure), tempfile.TemporaryDirectory() as tmp:
                plan, _, reference = complete_generations(Path(tmp))
                root = Path(reference['root'])
                path = root / 'B/result/metrics.json'
                stored = study.read_json(path)
                if failure == 'missing':
                    del stored['account_metrics']['turnover']
                else:
                    key = {'return': 'total_return', 'drawdown': 'max_drawdown', 'turnover': 'turnover'}[failure]
                    stored['account_metrics'][key] = .25
                path.write_text(json.dumps(stored))
                reference = reseal(reference)
                with patch('scripts.research.four_arm_proof.source_blob', return_value=b'"fixture source"'), \
                        self.assertRaisesRegex(ValueError, 'ResultStore main'):
                    read_bound_reports(plan, {'F2:B': reference})


if __name__ == '__main__':
    unittest.main()
