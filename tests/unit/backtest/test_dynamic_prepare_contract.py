import tempfile
import unittest
from datetime import date
from pathlib import Path
from unittest.mock import patch

from scripts.research import dynamic_position_study as study
from scripts.research.dynamic_context_prepare import dump_states, reference
from scripts.research.dynamic_position_artifacts import write
from tests.unit.backtest.dynamic_artifact_fixtures import rewrite
from tests.unit.backtest.dynamic_contract_fixtures import ROOT, approval, owner
from tests.unit.backtest.dynamic_study_fixtures import fixture


class TestRealPrepareSourceBinding(unittest.TestCase):
    def setUp(self):
        parent = ROOT / 'tmp'
        parent.mkdir(exist_ok=True)
        self.temporary = tempfile.TemporaryDirectory(dir=parent)
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.ref, self.approved = approval(self.root, 'context_generator')
        science = self.root / 'science'
        science.mkdir()
        _, specs = fixture(science)
        self.spec = specs['F1']
        self.spec['context_generator'] = self.ref
        output = self.root / 'prepared'
        output.mkdir()
        refs = {}
        for name in ('states', 'actions', 'actions_history', 'benchmark_curve'):
            write(output / (name + '.json'), [])
            refs[name] = reference(output / (name + '.json'))
        self.spec.update(refs)
        stage = {'path': str(output / 'stage.json'), 'sha256': 'b' * 64}
        command = [*self.approved['entry']['argv_prefix'], '--out', str(output), '--parent-stage-sha', stage['sha256']]
        owned = owner(command)
        owned.update({'generator_H': self.approved['H'], 'artifacts': refs, 'parent_stage': stage})
        write(output / 'prepare_owner.json', owned)
        self.owner_path = output / 'prepare_owner.json'
        self.seal = {'schema': 'dynamic_prepared_context_v1', 'generator_H': self.approved['H'],
            'producer_exit_code': 0, 'generator_manifest': self.ref, 'source_registry_sha256': study.REGISTRY_SHA,
            'generator_files': {name: {'path': str(ROOT / name), 'sha256': value['raw_sha256']}
                                for name, value in self.approved['sources'].items()},
            'owner': reference(self.owner_path), 'argv': command, 'output_dir': str(output), 'artifacts': refs,
            'parent_source_stage': stage, 'provider_window': self.spec['provider_window'], 'raw_codes': ['000001.SZ'],
            'state_dates': sorted(set(self.spec['trend_history'] + self.spec['execution_calendar'])),
            'ca_history': {'complete': True, 'start': self.spec['trend_history'][0], 'end': self.spec['execution_calendar'][-1]},
            'raw_prefix': {'000001.SZ': {'status': 'MISSING_RAW_HISTORY'}}}
        self.seal_path = output / 'context_seal.json'
        write(self.seal_path, self.seal)
        self.spec['context_seal'] = reference(self.seal_path)

    def test_source_and_owner_bound_positive(self):
        self.assertEqual(study.verify_context(self.spec)[1]['generator_H'], self.approved['H'])

    def test_two_matching_fake_generator_Hs_are_not_enough(self):
        self.seal['generator_H'] = 'f' * 40
        owned = study.read(self.owner_path)
        owned['generator_H'] = 'f' * 40
        rewrite(self.owner_path, owned)
        self.seal['owner'] = reference(self.owner_path)
        rewrite(self.seal_path, self.seal)
        self.spec['context_seal'] = reference(self.seal_path)
        with self.assertRaises(study.InputBlocked):
            study.verify_context(self.spec)

    def test_owner_actual_entry_cannot_be_an_unreviewed_module(self):
        owned = study.read(self.owner_path)
        owned['argv'][owned['argv'].index('-m') + 1] = 'scripts.research.unreviewed'
        self.seal['argv'] = owned['argv']
        rewrite(self.owner_path, owned)
        self.seal['owner'] = reference(self.owner_path)
        rewrite(self.seal_path, self.seal)
        self.spec['context_seal'] = reference(self.seal_path)
        with self.assertRaisesRegex(study.InputBlocked, 'actual entry'):
            study.verify_context(self.spec)


class TestClosureReadOrdering(unittest.TestCase):
    def test_all_closure_paths_prevalidated_before_any_context_payload_read(self):
        with tempfile.TemporaryDirectory(dir=ROOT / 'tmp') as temporary:
            base = Path(temporary)
            for index, malicious in enumerate((str(base.parent / 'outside_context.json'), r'\\invalid-server\share\context.json')):
                with self.subTest(malicious=malicious):
                    target = base / str(index)
                    target.mkdir()
                    value = {'certified_path': malicious, 'relative_path': 'context.json', 'certified_stat': {},
                        'actual_sha256': 'a' * 64, 'expected_sha256': 'a' * 64, 'source_before': {}, 'source_after': {}}
                    certificate = {'schema': 'dynamic_source_certification_v1', 'status': 'CONTENT_MATERIALIZED',
                        'fresh_content_certification': True, 'origin_manifest_sha256': study.PREP_SHA, 'registry_sha256': study.REGISTRY_SHA,
                        'generator_H': 'e' * 40, 'files': {}, 'required_count': 0, 'optional_sources_copied': 0,
                        'closure_files': {'F1/context_seal': value}}
                    write(target / 'certification.json', certificate)
                    cert_ref = reference(target / 'certification.json')
                    write(target / 'COMPLETE.json', {'status': 'COMPLETE', 'certificate_sha256': cert_ref['sha256'], 'generator_H': 'e' * 40})
                    owned = owner(['python', '-m', 'scripts.research.dynamic_source_certify', '--execute-materialize', '--generation', str(target)])
                    owned.update({'generator_H': 'e' * 40, 'certificate_sha256': cert_ref['sha256']})
                    write(base / f'owner{index}.json', owned)
                    inheritance = {'certification': cert_ref, 'certification_owner': reference(base / f'owner{index}.json')}
                    original_read = study.read

                    def read_guard(path, forbidden=malicious, reader=original_read):
                        if str(path) == forbidden:
                            raise AssertionError('unsafe context payload was read before containment rejection')
                        return reader(path)

                    with patch('scripts.research.dynamic_source_certify.registry_files', return_value={}), \
                            patch.object(study, 'read', side_effect=read_guard):
                        with self.assertRaisesRegex(study.InputBlocked, 'closure'):
                            study.check_materialized(inheritance, 'must-not-touch', [])

    def test_state_preparation_queries_explicit_keys_and_preserves_shared_overlap(self):
        class Lazy:
            def __init__(self, marker):
                self.marker, self.calls = marker, []

            def __iter__(self):
                raise AssertionError('must not iterate a lazy state mapping')

            def get(self, key):
                self.calls.append(key)
                return {'marker': self.marker}

        with tempfile.TemporaryDirectory(dir=ROOT / 'tmp') as temporary:
            shared, historical = Lazy('original_shared'), Lazy('trend_history')
            dates = (date(2025, 1, 2), date(2025, 1, 3))
            path = Path(temporary) / 'states.json'
            stats = dump_states(path, ['A', 'B'], dates, dates[1:], shared, historical)
            rows = study.read(path)
            expected = [{'instrument_id': code, 'trading_date': dates[1].isoformat(), 'marker': 'original_shared'} for code in ('A', 'B')]
            self.assertEqual(stats['shared_states_sha256'], study.digest(expected))
            self.assertEqual([row['marker'] for row in rows], ['trend_history', 'trend_history', 'original_shared', 'original_shared'])
            self.assertEqual(shared.calls, [('A', dates[1]), ('B', dates[1])])
            self.assertEqual(historical.calls, [('A', dates[0]), ('B', dates[0])])
