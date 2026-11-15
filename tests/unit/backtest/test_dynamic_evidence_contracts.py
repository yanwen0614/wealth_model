import copy
import tempfile
import unittest
from pathlib import Path

from scripts.research import dynamic_position_study as study
from scripts.research.dynamic_context_prepare import reference
from scripts.research.dynamic_evidence_contracts import ROOT, approved_manifest, source_names, validate_receipt
from scripts.research.dynamic_position_artifacts import write
from tests.unit.backtest.dynamic_artifact_fixtures import rewrite
from tests.unit.backtest.dynamic_contract_fixtures import approval, owner
from tests.unit.backtest.dynamic_study_fixtures import fixture


class TestOwnedConsumptionReceipt(unittest.TestCase):
    def setUp(self):
        parent = Path(__file__).resolve().parents[3] / 'tmp'
        parent.mkdir(exist_ok=True)
        self.temporary = tempfile.TemporaryDirectory(dir=parent)
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.approval_ref, self.approved = approval(self.root, 'consumer')
        science = self.root / 'science'
        science.mkdir()
        plan, _ = fixture(science)
        plan['descriptor']['consumer_approval'] = self.approval_ref
        self.plan = study.make_plan(plan['descriptor'])
        producer = self.root / 'fixture_K3_F1_attempt1'
        producer.mkdir()
        write(producer / 'manifest.json', {'node': 'K3:F1', 'producer_H': 'e' * 40})
        manifest_sha = study.sha(producer / 'manifest.json')
        producer_owner = owner(['python', '-m', 'scripts.research.dynamic_position_run', '--execute', '--node', 'K3:F1',
            '--generation', producer.name, '--reviewed-code-sha', 'e' * 40])
        producer_owner.update({'artifact_root': str(producer), 'manifest_sha256': manifest_sha, 'node': 'K3:F1',
                               'producer_H': 'e' * 40, 'plan_sha256': self.plan['plan_sha256']})
        write(self.root / 'producer_owner.json', producer_owner)
        producer_ref = reference(self.root / 'producer_owner.json')
        write(self.root / 'producer_owner_ref.json', producer_ref)
        self.report_path = self.root / 'report.json'
        self.report = {'schema': 'dynamic_consumption_report_v1', 'artifact_status': 'PASS', 'node': 'K3:F1',
            'economic_status': 'FAIL', 'plan_sha256': self.plan['plan_sha256'], 'producer_H': 'e' * 40,
            'producer_exit_code': 0, 'manifest_sha256': manifest_sha, 'owner_reference': producer_ref,
            'consumer_H': self.approved['H'], 'consumer_approval': self.approval_ref,
            'consumer_source_sha256': self.approved['sources'][self.approved['entry']['source']]['raw_sha256'],
            'artifact_root': str(producer), 'output_report_path': str(self.report_path), 'final_source_content_proof': False}
        write(self.report_path, self.report)
        self.report_ref = reference(self.report_path)
        command = [*self.approved['entry']['argv_prefix'], '--reviewed-consumer-sha', self.approved['H'],
            '--out', str(self.report_path), '--root', str(producer), '--manifest-sha', manifest_sha,
            '--owner-ref', str(self.root / 'producer_owner_ref.json')]
        self.consumer_owner = owner(command)
        self.consumer_owner.update({'schema': 'dynamic_owned_consumer_exit_v1', 'report_reference': self.report_ref,
            'consumer_H': self.approved['H'], 'node': 'K3:F1', 'plan_sha256': self.plan['plan_sha256'], 'manifest_sha256': manifest_sha})
        write(self.root / 'consumer_owner.json', self.consumer_owner)
        self.envelope = {'schema': 'dynamic_consumption_receipt_v1', 'report_reference': self.report_ref,
                         'consumer_owner_reference': reference(self.root / 'consumer_owner.json')}
        self.receipt_path = self.root / 'receipt.json'
        write(self.receipt_path, self.envelope)

    def test_owned_approved_economic_failure_can_advance(self):
        checked = validate_receipt(self.plan, reference(self.receipt_path), 'K3:F1')
        self.assertEqual(checked['economic_status'], 'FAIL')
        study.check_predecessor(self.plan, 'K3:F2', reference(self.receipt_path))

    def test_minimal_self_reported_PASS_rejected(self):
        rewrite(self.receipt_path, {'node': 'K3:F1', 'plan_sha256': self.plan['plan_sha256'],
            'artifact_status': 'PASS', 'producer_exit_code': 0, 'economic_status': 'PASS'})
        with self.assertRaises(study.InputBlocked):
            study.check_predecessor(self.plan, 'K3:F2', reference(self.receipt_path))

    def test_unapproved_consumer_H_rejected(self):
        changed = copy.deepcopy(self.report)
        changed['consumer_H'] = 'f' * 40
        rewrite(self.report_path, changed)
        self.envelope['report_reference'] = reference(self.report_path)
        rewrite(self.receipt_path, self.envelope)
        with self.assertRaisesRegex(study.InputBlocked, 'approved frozen'):
            validate_receipt(self.plan, reference(self.receipt_path), 'K3:F1')

    def test_consumer_real_exit_and_output_binding_required(self):
        changed = copy.deepcopy(self.consumer_owner)
        changed['child_exit_code'] = 1
        rewrite(self.root / 'consumer_owner.json', changed)
        self.envelope['consumer_owner_reference'] = reference(self.root / 'consumer_owner.json')
        rewrite(self.receipt_path, self.envelope)
        with self.assertRaisesRegex(study.InputBlocked, 'real successful child exit'):
            validate_receipt(self.plan, reference(self.receipt_path), 'K3:F1')

    def test_consumer_output_from_another_node_cannot_advance(self):
        changed = copy.deepcopy(self.consumer_owner)
        changed['argv'][changed['argv'].index('--out') + 1] = str(self.root / 'foreign.json')
        rewrite(self.root / 'consumer_owner.json', changed)
        self.envelope['consumer_owner_reference'] = reference(self.root / 'consumer_owner.json')
        rewrite(self.receipt_path, self.envelope)
        with self.assertRaisesRegex(study.InputBlocked, 'entry/output argv'):
            validate_receipt(self.plan, reference(self.receipt_path), 'K3:F1')


class TestFrozenGeneratorApproval(unittest.TestCase):
    def setUp(self):
        parent = Path(__file__).resolve().parents[3] / 'tmp'
        parent.mkdir(exist_ok=True)
        self.temporary = tempfile.TemporaryDirectory(dir=parent)
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.ref, self.value = approval(self.root, 'context_generator')

    def test_frozen_entry_and_complete_Git_sources_validate(self):
        self.assertEqual(approved_manifest(self.ref, 'context_generator')['H'], self.value['H'])

    def test_made_up_generator_H_cannot_be_two_matching_declarations(self):
        self.value['H'] = 'f' * 40
        rewrite(Path(self.ref['path']), self.value)
        with self.assertRaises(study.InputBlocked):
            approved_manifest(reference(self.ref['path']), 'context_generator')

    def test_omitted_source_entry_rejected_even_if_declared_list_is_resealed(self):
        del self.value['sources'][self.value['entry']['source']]
        self.value['required_sources'] = sorted(self.value['sources'])
        rewrite(Path(self.ref['path']), self.value)
        with self.assertRaises(study.InputBlocked):
            approved_manifest(reference(self.ref['path']), 'context_generator')

    def test_empty_WAL_helper_is_in_both_formal_source_closures(self):
        name = 'scripts/research/dynamic_sqlite_sidecar.py'
        self.assertIn(name, source_names(self.value['H']))
        self.assertIn(name, study.execution_source_names(ROOT))

    def test_approved_roles_reject_omitted_WAL_helper_with_resealed_required_list(self):
        name = 'scripts/research/dynamic_sqlite_sidecar.py'
        for role in ('context_generator', 'consumer'):
            with self.subTest(role=role):
                folder = self.root / role
                folder.mkdir()
                ref, value = approval(folder, role)
                approved_manifest(ref, role)
                del value['sources'][name]
                value['required_sources'] = sorted(value['sources'])
                rewrite(Path(ref['path']), value)
                with self.assertRaisesRegex(study.InputBlocked, 'omitted necessary source entries'):
                    approved_manifest(reference(ref['path']), role)

    def test_execution_identity_rejects_missing_WAL_helper_after_positive_full_closure(self):
        name = 'scripts/research/dynamic_sqlite_sidecar.py'
        files = {relative: reference(ROOT / relative) for relative in study.execution_source_names(ROOT)}
        core = self.root / 'core_fixture'
        core.mkdir()
        (core / 'fixture.py').write_text('# synthetic core namespace; no real engine execution\n', encoding='utf-8')
        plan = {'descriptor': {'execution_H': self.value['H'], 'execution_files': files,
            'environment': {'core_version': '0.1.3', 'core_sources': {'fixture.py': reference(core / 'fixture.py')}}}}
        result = study.execution_identity(ROOT, plan, core, '0.1.3')
        self.assertIn(name, result['execution_files'])
        del files[name]
        with self.assertRaisesRegex(study.InputBlocked, 'execution file closure missing/extra'):
            study.execution_identity(ROOT, plan, core, '0.1.3')
