"""Metadata adapter equivalence and no-sampling partial dispatch, no real updates."""
import unittest
from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
from backtest_core.contracts.predecision import PredecisionSnapshot

from backtest.cnn_adapter.portfolio_pilot import FixturePoint, ObservationPoint, build_observation
from backtest.cnn_adapter.portfolio_streaming import ReferencedPilot
from scripts.research.portfolio_vjp_experiment import CODES, fresh_policy, make_owner, owned_cases
from training.portfolio_updater import PartialUpdateError, content_identity


class TestReferencedConsumer(unittest.TestCase):
    def test_foreign_terminal_result_rejected_without_sampling(self):
        batch = Mock()
        pilot = ReferencedPilot(batch, 'registered-run', Mock(), generator=torch.Generator().manual_seed(42),
                                quantity_resolver=Mock(), prospective_execution_date=Mock(), cost_resolver=Mock())
        result = SimpleNamespace(run_id='other-run', model_id='owned-reference-vjp-synthetic', account_snapshots=())
        with self.assertRaisesRegex(ValueError, 'different public-core'):
            pilot.finish(result, datetime(2021, 1, 5, tzinfo=UTC).date())
        batch.finish_referenced.assert_not_called()

    def test_metadata_only_matches_old_tensor_observation(self):
        policy, critic = fresh_policy()
        owner = make_owner(policy, critic, 'A')
        case = owned_cases('unit-metadata-no-rollout')[0]
        day = case.dates[0]
        cutoff = datetime.combine(day, datetime.min.time(), tzinfo=UTC)
        snapshot = Mock(spec=PredecisionSnapshot, run_id='unit', decision_ordinal=0, info_cutoff=cutoff, trading_date=day,
            components=SimpleNamespace(authoritative_nav=100000., valuation_status='known', net_receivables=0.,
                                       cashbook_liabilities=0., blocked_cash=0.),
            active_pending_orders=(), unlisted_entitlements={}, listed_valuations={},
            account=SimpleNamespace(positions={}, locked={}, cash=100000., available_cash=100000.))
        bars = {code: case.market.get_bar(code, day) for code in CODES}
        known = {code: cutoff for code in CODES}
        windows = torch.from_numpy(case.store.gather(case.store.day_refs(day.isoformat(), CODES).refs, max_windows=3))
        old = FixturePoint('unit', 0, cutoff, CODES, CODES, windows, cutoff, bars, known, (True, True, True))
        new = ObservationPoint('unit', 0, cutoff, CODES, CODES, cutoff, bars, known, (True, True, True))
        self.assertEqual(content_identity(build_observation(snapshot, old, owner.policy)),
                         content_identity(build_observation(snapshot, new, owner.policy)))

    def test_partial_dispatch_fault_without_sampling_or_optimizer_mutation(self):
        policy, critic = fresh_policy()
        owner = make_owner(policy, critic, 'A')
        record = SimpleNamespace(stamp=SimpleNamespace(token='unit-dispatch-only'), baseline=0., critic_features=torch.zeros(16))
        batch = Mock(episode_ids=('unit-0', 'unit-1', 'unit-2', 'unit-3'))
        preparation = (((record, .1),), 'policy-before', 'critic-before', 0., True, 0., 0.)
        with patch.object(owner, '_prepare_update', return_value=preparation), \
                patch.object(owner.actor_optimizer, 'step') as step, \
                patch.object(owner, '_fit_critic', side_effect=ValueError('unit-declared post-actor failure')):
            with self.assertRaises(PartialUpdateError) as raised:
                owner.update(batch)
            self.assertEqual(raised.exception.receipt.status, 'partial_critic_failed')
            self.assertEqual((raised.exception.receipt.actor_steps, raised.exception.receipt.critic_steps), (1, 0))
            step.assert_called_once()
        self.assertTrue(owner._halted)
        self.assertEqual(batch.phase, 'consumed')
        with self.assertRaises(ValueError):
            owner.begin_batch('cannot-restart')
