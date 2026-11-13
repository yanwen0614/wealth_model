"""Tiny real ResultStore artifacts; no account runner, source market or SQL."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.research import four_arm_study as study
from scripts.research.four_arm_reports import read_bound_reports
from tests.unit.scripts.four_arm_proof_fixture import complete_generations, seal
from tests.unit.scripts.test_four_arm_study import descriptor


class PersistedProofTest(unittest.TestCase):
    def test_f1_requires_exact_c5_source_pair_pin_not_arbitrary_head(self):
        from scripts.research.four_arm_proof import (
            F1_ADAPTER,
            F1_FILES,
            F1_HEAD,
            source_blob,
            source_hashes,
            verify_f1_coverage,
        )
        paths = ['scripts/research/' + p for p in F1_FILES] + ['backtest/cnn_adapter/' + p for p in F1_ADAPTER]
        files = {p: sorted(source_hashes(source_blob(F1_HEAD, p)))[0] for p in paths}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            code = {'reused_gate': {'execution_git_head': F1_HEAD, 'execution_git_dirty': False, 'files': files},
                    'driver_files': {}}
            (root / 'code_identity.json').write_text(json.dumps(code))
            (root / 'gate1_reference.json').write_text(json.dumps({'status': 'BOUND_F1_BAND10_ONLY',
                'generation': 'f1_gate1_exec_6dbdf52_20261113_102527_d439e8c5'}))
            source = descriptor()
            for name in F1_ADAPTER:
                source['execution_files']['backtest/cnn_adapter/' + name] = files['backtest/cnn_adapter/' + name]
            source['f1_coverage'] = {'manifest_sha256': 'e'*64,
                                   'code_identity_sha256': study.sha(root / 'code_identity.json')}
            verify_f1_coverage(study.make_plan(source), root, 'e'*64, code)
            code['reused_gate']['execution_git_head'] = 'b'*40
            (root / 'code_identity.json').write_text(json.dumps(code))
            source['f1_coverage']['code_identity_sha256'] = study.sha(root / 'code_identity.json')
            with self.assertRaisesRegex(ValueError, 'outside reviewed c5'):
                verify_f1_coverage(study.make_plan(source), root, 'e'*64, code)

    def test_complete_dependency_and_real_resultstore_proof_pass(self):
        with tempfile.TemporaryDirectory() as tmp:
            plan, _, reference = complete_generations(Path(tmp))
            with patch('scripts.research.four_arm_proof.source_blob', return_value=b'"fixture source"'):
                reports, bindings = read_bound_reports(plan, {'F2:B': reference})
            self.assertTrue(study.economics(reports['F2:B'])[0])
            self.assertTrue(reports['F2:B']['proof_verified'])
            self.assertTrue(bindings['F2:B']['same_execution_files'])
            self.assertFalse(study.summarize(plan, reports)['complete'])

    def test_unplanned_code_wrong_ga_and_missing_resultstore_never_complete(self):
        for failure in ('code', 'dependency', 'missing_resultstore'):
            with self.subTest(failure=failure), tempfile.TemporaryDirectory() as tmp:
                plan, _, reference = complete_generations(Path(tmp))
                root = Path(reference['root'])
                if failure == 'code':
                    path = root / 'code_identity.json'
                    code = study.read_json(path)
                    code['files'] = {'UNPLANNED.py': 'f'*64}
                    path.write_text(json.dumps(code))
                elif failure == 'dependency':
                    path = root / 'gate1_reference.json'
                    dependency = study.read_json(path)
                    dependency['fold'] = 'F1'
                    path.write_text(json.dumps(dependency))
                else:
                    (root / 'B/result/metrics.json').unlink()
                (root / 'manifest.json').unlink()
                reference = seal(root)
                with patch('scripts.research.four_arm_proof.source_blob', return_value=b'"fixture source"'):
                    if failure == 'missing_resultstore':
                        reports, _ = read_bound_reports(plan, {'F2:B': reference})
                        result = study.summarize(plan, reports)
                        self.assertFalse(result['cells']['F2:B']['evidence_complete'])
                        self.assertEqual(result['economics']['B']['denominator'], 10)
                    else:
                        with self.assertRaises(ValueError):
                            read_bound_reports(plan, {'F2:B': reference})

    def test_rehashed_raw_trade_lie_rejected_by_actual_parquet(self):
        with tempfile.TemporaryDirectory() as tmp:
            plan, _, reference = complete_generations(Path(tmp))
            root = Path(reference['root'])
            path = root / 'B/trades_raw.jsonl'
            trade = json.loads(path.read_text())
            trade['execution_price'] = 2.0
            path.write_text(json.dumps(trade) + '\n')
            (root / 'manifest.json').unlink()
            reference = seal(root)
            with patch('scripts.research.four_arm_proof.source_blob', return_value=b'"fixture source"'), self.assertRaises(ValueError):
                read_bound_reports(plan, {'F2:B': reference})


if __name__ == '__main__':
    unittest.main()
