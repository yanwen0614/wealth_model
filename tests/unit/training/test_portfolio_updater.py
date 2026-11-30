"""Tiny synthetic MC checks. Live test class performs exactly two batch updates."""
import math
import sys
import unittest
from copy import deepcopy
from dataclasses import replace
from datetime import UTC, datetime
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

import torch

from backtest.cnn_adapter.quantity_rules import QuantityRule
from models.cnn_transformer.config import ModelConfig
from models.cnn_transformer.model import CNNTransformer
from models.portfolio_policy import UNIT_SCHEMA, EncoderPolicy, Observation, PortfolioActor
from training.portfolio_trajectory import PortfolioTrajectory, SamePointBinding, Transition
from training.portfolio_updater import (
    MonteCarloUpdater,
    PartialUpdateError,
    ValueCritic,
    content_identity,
    module_identity,
    returns_to_go,
)


def make_updater(arm='A', freeze_actor=False):
    torch.manual_seed(42)
    cfg = ModelConfig(featurenum=80, seq_len=60, num_classes=52, d_model=8, nhead=2,
                      num_encoder_layers=1, cnn_out_channels=8, cnn_kernel_sizes=[1], gate_head=True)
    policy = EncoderPolicy(CNNTransformer(cfg), PortfolioActor(8, 7, 2), arm=arm)
    if freeze_actor:
        policy.actor.requires_grad_(False)
    critic = ValueCritic(8, 2)
    return MonteCarloUpdater(policy, critic, init_identity='fresh-synthetic-common-seed42')


def inputs(policy, nav):
    windows = torch.linspace(-.1, .1, 2 * 80 * 60).reshape(2, 80, 60)
    obs = Observation(('A', 'B'), torch.zeros(2, policy.actor.embedding_dim), torch.zeros(2, 7),
                      torch.ones(2, dtype=torch.bool), torch.zeros(2, dtype=torch.bool), (),
                      torch.tensor([nav, 0.]), nav, (), nav, 0., UNIT_SCHEMA,
                      torch.full((2,), 10.), torch.ones(2, dtype=torch.bool),
                      ('cash_total', 'blocked_cash'), ('amount', 'amount'))
    return windows, obs


def episode(batch, name, rewards=(.01, -.02, .03), initial=.07, finish=True):
    nav = 100.
    trajectory = PortfolioTrajectory(nav * math.exp(-initial))
    generator = torch.Generator().manual_seed(batch._updater.seed + 4 * batch._updater._updates + len(batch._episodes))
    for ordinal, reward in enumerate(rewards):
        windows, obs = inputs(batch._updater.policy, nav)
        raw, trace, stamp = batch.sample((name, ordinal), windows, obs, generator=generator)
        binding = SamePointBinding(name, ordinal, 'synthetic-cutoff', content_identity(windows),
                                   content_identity(obs.reference_mark), 'synthetic_declared')
        transition = Transition(binding, Mock(), windows, obs, raw, trace, Mock(), sampling_stamp=stamp)
        trajectory.append(transition)
        nav *= math.exp(reward)
    if finish:
        trajectory.finish(nav)
    return trajectory


def collect(updater, *, rewards=(.01, -.02, .03)):
    batch = updater.begin_batch('batch-0')
    trajectories = []
    for index in range(4):
        trajectory = episode(batch, f'episode-{index}', rewards, initial=(.07, -.11, 0., .2)[index])
        batch.finish_episode(trajectory)
        trajectories.append(trajectory)
    return batch, trajectories


class TestUpdaterContracts(unittest.TestCase):
    def test_returns_exclude_initial(self):
        self.assertEqual(returns_to_go((.01, -.02, .03)), (.019999999999999997, .009999999999999998, .03))
        for initial in (0., .7, -1.):
            # Initial economic gain is deliberately absent from this API.
            self.assertAlmostEqual(sum((initial, .01, -.02, .03)), initial + .02)
        with self.assertRaises(ValueError):
            returns_to_go((math.nan,))

    def test_owned_sealed_inputs_old_zero_baseline_and_targets(self):
        updater = make_updater()
        batch, trajectories = collect(updater)
        steps = updater.preflight(batch)
        self.assertNotEqual(float(updater.critic(steps[0][0].critic_features).detach()), 0.)
        for index, (record, target) in enumerate(steps):
            self.assertEqual(record.baseline, 0.)
            self.assertAlmostEqual(target, (.02, .01, .03)[index % 3])
            self.assertFalse(record.windows.requires_grad)
            self.assertFalse(record.critic_features.requires_grad)
            self.assertFalse(record.trace.z.requires_grad)
        # Changing the old mutable trajectory cannot rewrite the sealed episode.
        trajectories[0].transitions[0].windows.add_(9.)
        trajectories[0].transitions[0].reward = 99.
        self.assertEqual(len(updater.preflight(batch)), 12)
        self.assertNotEqual(content_identity(steps[0][0].rng_before), content_identity(steps[0][0].rng_after))

    def test_collection_detects_parameter_buffer_mode_optimizer_and_init_changes(self):
        for kind in ('parameter', 'buffer', 'critic', 'mode', 'dtype', 'requires_grad', 'optimizer', 'init'):
            with self.subTest(kind=kind):
                updater = make_updater()
                batch = updater.begin_batch('guard')
                with torch.no_grad():
                    if kind == 'parameter':
                        next(updater.policy.actor.parameters()).add_(.01)
                    elif kind == 'buffer':
                        next(updater.policy.encoder.buffers()).add_(1)
                    elif kind == 'critic':
                        next(updater.critic.parameters()).add_(.01)
                    elif kind == 'mode':
                        updater.policy.actor.train()
                    elif kind == 'dtype':
                        updater.policy.double()
                    elif kind == 'requires_grad':
                        next(updater.policy.actor.parameters()).requires_grad_(False)
                    elif kind == 'optimizer':
                        updater.actor_optimizer.param_groups[0]['lr'] = .5
                    else:
                        updater.init_identity = 'different-init'
                windows, obs = inputs(updater.policy, 100.)
                with self.assertRaises(ValueError):
                    batch.sample(('e', 0), windows, obs, generator=torch.Generator().manual_seed(42))

    def test_explicit_paired_rng_and_autograd_computation_contract(self):
        updater = make_updater()
        batch = updater.begin_batch('rng')
        windows, obs = inputs(updater.policy, 100.)
        with self.assertRaisesRegex(ValueError, 'RNG'):
            batch.sample(('e', 0), windows, obs, generator=torch.Generator().manual_seed(9))
        generator = torch.Generator().manual_seed(42)
        with torch.no_grad():
            with self.assertRaises(ValueError):
                batch.sample(('e', 0), windows, obs, generator=generator)
        with torch.autocast('cpu', dtype=torch.bfloat16):
            with self.assertRaises(ValueError):
                batch.sample(('e', 0), windows, obs, generator=generator)
        batch.sample(('e', 0), windows, obs, generator=generator)
        with self.assertRaisesRegex(ValueError, 'RNG'):
            batch.sample(('e', 1), windows, obs, generator=torch.Generator().manual_seed(42))
        batch.sample(('e', 1), windows, obs, generator=generator)

    def test_missing_stamp_tampered_trace_inputs_and_reward_rejected_before_step(self):
        for kind in ('stamp', 'windows', 'mask', 'z', 'reward', 'partial'):
            with self.subTest(kind=kind):
                updater = make_updater()
                batch = updater.begin_batch('bad-episode')
                trajectory = episode(batch, 'e', rewards=(.02,), finish=kind != 'partial')
                transition = trajectory.transitions[0]
                if kind == 'stamp':
                    transition.sampling_stamp = None
                elif kind == 'windows':
                    transition.windows.add_(1.)
                elif kind == 'mask':
                    transition.observation.eligible[0] = False
                elif kind == 'z':
                    transition.trace = replace(transition.trace, z=torch.tensor([9.]))
                elif kind == 'reward':
                    transition.reward = 9.
                with patch.object(updater.actor_optimizer, 'step') as step:
                    with self.assertRaises(ValueError):
                        batch.finish_episode(trajectory)
                    step.assert_not_called()

    def test_four_distinct_complete_training_episodes_required(self):
        updater = make_updater()
        for role in ('validation', 'test', 'train'):
            with self.assertRaises(ValueError):
                updater.begin_batch('foreign', role=role)
        batch = updater.begin_batch('short')
        trajectory = episode(batch, 'e')
        frozen = batch.finish_episode(trajectory)
        with self.assertRaises(ValueError):
            batch.finish_episode(trajectory)
        with self.assertRaises(ValueError):
            updater.update(batch)
        frozen.records[0].windows.add_(1.)
        self.assertNotEqual(content_identity(frozen), batch._episode_ids['e'])
        self.assertEqual(content_identity(batch._episodes['e']), batch._episode_ids['e'])

    def test_accumulated_gradient_matches_sum_and_fresh_zero_advantage(self):
        updater = make_updater()
        batch, _ = collect(updater)
        loss, has_path = updater.accumulate_actor(batch)
        self.assertTrue(has_path)
        parameters = [p for group in updater.actor_optimizer.param_groups for p in group['params']]
        accumulated = [None if p.grad is None else p.grad.clone() for p in parameters]
        updater.actor_optimizer.zero_grad(set_to_none=True)
        terms = []
        for record, target in updater.preflight(batch):
            terms.append(-updater.policy.evaluate_actions(record.windows, record.observation, record.trace).joint
                         * (target - record.baseline) / 4)
        summed = torch.stack(terms).sum()
        self.assertAlmostEqual(float(summed.detach()), loss, places=6)
        summed.backward()
        for expected, parameter in zip(accumulated, parameters, strict=True):
            if expected is None:
                self.assertIsNone(parameter.grad)
            else:
                assert parameter.grad is not None
                torch.testing.assert_close(parameter.grad, expected, atol=1e-6, rtol=1e-5)
        fresh = make_updater()
        zero, _ = collect(fresh, rewards=(0., 0., 0.))
        loss, has_path = fresh.accumulate_actor(zero)
        self.assertTrue(has_path)
        self.assertEqual(loss, 0.)
        self.assertTrue(all(p.grad is None or torch.equal(p.grad, torch.zeros_like(p.grad))
                            for p in fresh.policy.parameters()))
        self.assertFalse(fresh.actor_optimizer.state)
        # No step is skipped or simulated as a real update to satisfy this check.

    def test_sealed_cache_tamper_preflight_fails_without_step(self):
        updater = make_updater()
        batch, _ = collect(updater)
        record = batch._episodes['episode-0'].records[0]
        record.critic_features.add_(1.)
        with patch.object(updater.actor_optimizer, 'step') as step:
            with self.assertRaisesRegex(ValueError, 'Sealed'):
                updater.update(batch)
            step.assert_not_called()

    def test_state_drift_after_all_episodes_rejected_before_step(self):
        updater = make_updater()
        batch, _ = collect(updater)
        with torch.no_grad():
            next(updater.policy.actor.parameters()).add_(.01)
        with patch.object(updater.actor_optimizer, 'step') as step:
            with self.assertRaisesRegex(ValueError, 'identity changed'):
                updater.update(batch)
            step.assert_not_called()

    def test_no_grad_path_and_partial_failure_fault_injection_without_real_steps(self):
        updater = make_updater('B', freeze_actor=True)
        batch, _ = collect(updater)
        with patch.object(updater.actor_optimizer, 'step') as actor_step, \
                patch.object(updater.critic_optimizer, 'step') as critic_step:
            receipt = updater.update(batch)
            self.assertEqual(receipt.status, 'no_grad_path')
            self.assertEqual((receipt.actor_steps, receipt.critic_steps), (0, 0))
            actor_step.assert_not_called()
            critic_step.assert_not_called()
        updater = make_updater()
        batch, _ = collect(updater)
        with patch.object(updater.actor_optimizer, 'step') as actor_step, \
                patch.object(updater, '_fit_critic', side_effect=ValueError('injected critic failure')):
            with self.assertRaises(PartialUpdateError) as captured:
                updater.update(batch)
            actor_step.assert_called_once()
            receipt = captured.exception.receipt
            self.assertEqual(receipt.status, 'partial_critic_failed')
            self.assertEqual((receipt.actor_steps, receipt.critic_steps), (1, 0))
            self.assertTrue(updater._halted)
            with self.assertRaises(ValueError):
                updater.begin_batch('cannot-restart')
        # The second receipt records the injected call path, not an actual Adam mutation.

    def test_controlled_keep_stock_cash_sampling_uses_same_batch_contract(self):
        template = make_updater()
        with torch.no_grad():
            template.policy.actor.branch_head.weight.zero_()
            template.policy.actor.branch_head.bias.copy_(torch.tensor([-30., 30.]))
            for head, value in ((template.policy.actor.keep_head, 30.),
                                (template.policy.actor.end_keep_head, -30.),
                                (template.policy.actor.selection_head, 30.), (template.policy.actor.stop_head, -30.)):
                head.weight.zero_()
                head.bias.fill_(value)
        updater = MonteCarloUpdater(template.policy, template.critic, init_identity='fresh-controlled-fixture')
        batch = updater.begin_batch('controlled')
        windows, obs = inputs(updater.policy, 100.)
        inventory = obs.inventory.clone()
        inventory[0] = torch.tensor([1., 1., 0., 10., 10., 0., 0.])
        obs = replace(obs, inventory=inventory, listed_held=torch.tensor([True, False]),
                      available_cash=90., account=torch.tensor([90., 0.]))
        raw, trace, _stamp = batch.sample(('e', 0), windows, obs, generator=torch.Generator().manual_seed(42))
        self.assertEqual(raw.keep, (('A', 1.),))
        self.assertEqual(tuple(c for c, _ in raw.targets), ('B',))
        assert raw.residual_cash is not None
        self.assertGreater(raw.residual_cash, 0.)
        updater.policy.evaluate_actions(windows, obs, trace)

    def test_optional_pilot_hook_mocked_without_core_account_execution(self):
        # Installed core lacks this annotation-only DTO; no engine is run.
        annotation_module = ModuleType('backtest_core.contracts.predecision')
        setattr(annotation_module, 'PredecisionSnapshot', object)
        with patch.dict(sys.modules, {'backtest_core.contracts.predecision': annotation_module}):
            from backtest.cnn_adapter import portfolio_pilot
        for hooked in (False, True):
            updater = make_updater()
            batch = updater.begin_batch('hook') if hooked else None
            windows, obs = inputs(updater.policy, 100.)
            cutoff = datetime(2026, 1, 5, 15, tzinfo=UTC)
            snapshot = SimpleNamespace(run_id='e', decision_ordinal=0, info_cutoff=cutoff,
                                       trading_date=cutoff.date(), signal_time=cutoff, account=object(),
                                       active_pending_orders=(), availability_status='unknown')
            point = portfolio_pilot.FixturePoint('e', 0, cutoff, obs.codes, obs.codes, windows, cutoff,
                                                  {}, {}, (True, True))
            rules = {c: QuantityRule(100, 100, 1000000, 'synthetic-mock', cutoff.date(), cutoff.date()) for c in obs.codes}
            projection = Mock(commitments=(), orders=())
            pilot = portfolio_pilot.PortfolioPilot(updater.policy, lambda _, point=point: point,
                                                   generator=torch.Generator().manual_seed(42), rules=rules,
                                                   costs=Mock(), execution=Mock(), initial_nav=100.,
                                                   sampling_hook=batch.sample if batch else None)
            with patch.object(portfolio_pilot, 'build_observation', return_value=obs), \
                    patch.object(portfolio_pilot, 'project_intent', return_value=projection):
                pilot.predecision_callback(snapshot)
                pilot.orders_for(trading_date=snapshot.trading_date, signal_time=cutoff,
                                 account=snapshot.account, market=None)
            transition = pilot.trajectory.transitions[0]
            if batch:
                self.assertIsNotNone(transition.sampling_stamp)
                pilot.trajectory.finish(102.)
                batch.finish_episode(pilot.trajectory)
            else:
                self.assertIsNone(transition.sampling_stamp)


class TestBindingIdentity(unittest.TestCase):
    CASES = ('policy_assign', 'critic_assign', 'policy_buffer', 'critic_buffer',
             'actor_clones', 'critic_clones', 'actor_permutation', 'critic_permutation',
             'actor_duplicate', 'actor_wrong_member', 'actor_extra_group')

    @staticmethod
    def fresh():
        template = make_updater()
        template.critic.register_buffer('known_state', torch.zeros(1))
        return MonteCarloUpdater(template.policy, template.critic, init_identity='fresh-binding-regression')

    @staticmethod
    def drift(updater, kind):
        if kind == 'policy_assign':
            updater.policy.load_state_dict(updater.policy.state_dict(), assign=True)
        elif kind == 'critic_assign':
            updater.critic.load_state_dict(updater.critic.state_dict(), assign=True)
        elif kind == 'policy_buffer':
            name, value = next(updater.policy.named_buffers())
            parent, _, leaf = name.rpartition('.')
            updater.policy.get_submodule(parent).register_buffer(leaf, value.clone())
        elif kind == 'critic_buffer':
            updater.critic.register_buffer('known_state', updater.critic.known_state.clone())
        elif kind in ('actor_clones', 'critic_clones'):
            optimizer = updater.actor_optimizer if kind == 'actor_clones' else updater.critic_optimizer
            for group in optimizer.param_groups:
                group['params'] = [torch.nn.Parameter(p.detach().clone(), requires_grad=p.requires_grad)
                                   for p in group['params']]
        elif kind in ('actor_permutation', 'critic_permutation'):
            optimizer = updater.actor_optimizer if kind == 'actor_permutation' else updater.critic_optimizer
            optimizer.param_groups[0]['params'].reverse()
        elif kind == 'actor_duplicate':
            group = updater.actor_optimizer.param_groups[0]
            group['params'].append(group['params'][0])
        elif kind == 'actor_wrong_member':
            updater.actor_optimizer.param_groups[0]['params'][0] = next(updater.policy.encoder.fc_cls.parameters())
        elif kind == 'actor_extra_group':
            group = updater.actor_optimizer.param_groups[0].copy()
            group['params'] = []
            updater.actor_optimizer.param_groups.append(group)

    def test_rebinding_rejected_at_begin_sample_preflight_update(self):
        for boundary in ('begin', 'sample', 'preflight', 'update'):
            for kind in self.CASES:
                with self.subTest(boundary=boundary, kind=kind):
                    updater = self.fresh()
                    batch = None
                    if boundary == 'sample':
                        batch = updater.begin_batch('binding')
                    elif boundary in ('preflight', 'update'):
                        batch, _ = collect(updater, rewards=(.02,))
                    self.drift(updater, kind)
                    with patch.object(updater.actor_optimizer, 'step') as actor_step, \
                            patch.object(updater.critic_optimizer, 'step') as critic_step:
                        with self.assertRaisesRegex(ValueError, 'binding'):
                            if boundary == 'begin':
                                updater.begin_batch('binding')
                            else:
                                assert batch is not None
                                if boundary == 'sample':
                                    windows, obs = inputs(updater.policy, 100.)
                                    batch.sample(('e', 0), windows, obs, generator=torch.Generator().manual_seed(42))
                                elif boundary == 'preflight':
                                    updater.preflight(batch)
                                else:
                                    updater.update(batch)
                        actor_step.assert_not_called()
                        critic_step.assert_not_called()
                    if boundary == 'sample':
                        assert batch is not None
                        self.assertFalse(batch._records)

    def test_assign_false_preserves_objects_and_valid_accumulation(self):
        updater = self.fresh()
        original = tuple(updater.policy.parameters()) + tuple(updater.policy.buffers())
        original += tuple(updater.critic.parameters()) + tuple(updater.critic.buffers())
        updater.policy.load_state_dict(updater.policy.state_dict(), assign=False)
        updater.critic.load_state_dict(updater.critic.state_dict(), assign=False)
        batch = updater.begin_batch('assign-false')
        identity = updater._state_id()
        updater.policy.load_state_dict(updater.policy.state_dict(), assign=False)
        updater.critic.load_state_dict(updater.critic.state_dict(), assign=False)
        self.assertEqual(updater._state_id(), identity)
        current = tuple(updater.policy.parameters()) + tuple(updater.policy.buffers())
        current += tuple(updater.critic.parameters()) + tuple(updater.critic.buffers())
        self.assertTrue(all(a is b for a, b in zip(original, current, strict=True)))
        for index in range(4):
            batch.finish_episode(episode(batch, f'legal-{index}', rewards=(.02,)))
        with patch.object(updater.actor_optimizer, 'step') as actor_step, \
                patch.object(updater.critic_optimizer, 'step') as critic_step:
            loss, has_path = updater.accumulate_actor(batch)
            self.assertTrue(math.isfinite(loss))
            self.assertTrue(has_path)
            self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0
                                for group in updater.actor_optimizer.param_groups for p in group['params']))
            actor_step.assert_not_called()
            critic_step.assert_not_called()


class TestLiveUpdates(unittest.TestCase):
    def test_two_actual_updates_a_and_b_common_initialization(self):
        a = make_updater()
        b_policy = EncoderPolicy(deepcopy(a.policy.encoder), deepcopy(a.policy.actor), arm='B')
        b = MonteCarloUpdater(b_policy, deepcopy(a.critic), init_identity=a.init_identity)
        for name, value in a.policy.state_dict().items():
            self.assertTrue(torch.equal(value, b.policy.state_dict()[name]))
        for updater in (a, b):
            batch, _ = collect(updater)
            policy_hash = module_identity(updater.policy)
            steps = updater.preflight(batch)
            first = steps[0][0]
            original_joint = float(first.trace.joint)
            buffers = {n: x.clone() for n, x in updater.policy.encoder.named_buffers()}
            encoder = {n: x.clone() for n, x in updater.policy.encoder.state_dict().items()}
            features = [record.critic_features.clone() for record, _ in steps]
            events = []
            original_actor_step = updater.actor_optimizer.step
            original_critic_step = updater.critic_optimizer.step
            original_fit = updater._fit_critic

            def actor_step(*args, _events=events, _step=original_actor_step, **kwargs):
                _events.append('actor')
                return _step(*args, **kwargs)

            def critic_step(*args, _events=events, _step=original_critic_step, **kwargs):
                _events.append('critic')
                return _step(*args, **kwargs)

            def fit(cached, _events=events, _updater=updater, _features=features, _fit=original_fit):
                _events.append('fit')
                before_grad = [None if p.grad is None else p.grad.clone() for p in _updater.policy.parameters()]
                for index, (record, _target) in enumerate(cached):
                    self.assertFalse(record.critic_features.requires_grad)
                    self.assertTrue(torch.equal(record.critic_features, _features[index]))
                with patch.object(_updater.policy, 'forward', side_effect=AssertionError('critic reencoded')):
                    result = _fit(cached)
                for old, parameter in zip(before_grad, _updater.policy.parameters(), strict=True):
                    if old is None:
                        self.assertIsNone(parameter.grad)
                    else:
                        assert parameter.grad is not None
                        self.assertTrue(torch.equal(old, parameter.grad))
                return result

            with patch.object(updater.actor_optimizer, 'step', side_effect=actor_step), \
                    patch.object(updater.critic_optimizer, 'step', side_effect=critic_step), \
                    patch.object(updater, '_fit_critic', side_effect=fit):
                receipt = updater.update(batch)
            self.assertEqual(events, ['actor', 'fit', 'critic'])
            self.assertEqual(receipt.status, 'complete')
            self.assertEqual(receipt.policy_before, policy_hash)
            self.assertEqual(receipt.policy_after, module_identity(updater.policy))
            self.assertEqual((receipt.actor_steps, receipt.critic_steps), (1, 1))
            self.assertTrue(all(baseline == 0 for baseline in receipt.baselines))
            self.assertLessEqual(receipt.clipped_grad_norm, 1.000001)
            self.assertGreater(receipt.grad_norm, 0.)
            self.assertNotEqual(receipt.policy_before, receipt.policy_after)
            self.assertNotEqual(receipt.critic_before, receipt.critic_after)
            for name, value in updater.policy.encoder.named_buffers():
                self.assertTrue(torch.equal(value, buffers[name]), name)
            for name, parameter in updater.policy.encoder.named_parameters():
                if name.startswith(('fc_cls.', 'fc_reg.', 'fc_gate.')) or updater.policy.arm == 'B':
                    self.assertIsNone(parameter.grad)
                    self.assertTrue(torch.equal(parameter, encoder[name]))
            if updater.policy.arm == 'A':
                self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0
                                    for p in updater.policy.encoder.parameters()))
            else:
                self.assertNotIn('encoder', [g['name'] for g in updater.actor_optimizer.param_groups])
                for name, value in updater.policy.encoder.state_dict().items():
                    self.assertTrue(torch.equal(value, encoder[name]))
            raw, new_trace = updater.policy.sample(first.windows, first.observation,
                                                  generator=torch.Generator().manual_seed(42))
            self.assertGreater(abs(float(new_trace.joint) - original_joint), 1e-7)
            self.assertIn(raw.branch, ('NO_NEW_ORDER', 'RETARGET'))
            with self.assertRaises(ValueError):
                updater.update(batch)
            with self.assertRaises(ValueError):
                updater.begin_batch('batch-0')
            # Inspect the next collection's frozen old baseline without another update.
            following = updater.begin_batch('batch-1')
            future = episode(following, 'next', rewards=(.25,))
            following.finish_episode(future)
            record = following._episodes['next'].records[0]
            expected = float(updater.critic(record.critic_features).detach())
            self.assertAlmostEqual(record.baseline, expected, places=7)
            self.assertNotEqual(record.baseline, 0.)
            self.assertFalse(record.critic_features.requires_grad)
            self.assertNotEqual(record.baseline, .25)
            self.assertTrue(all(p.grad is None for p in following._old_critic.parameters()))
            print(f'LIVE_UPDATE arm={updater.policy.arm} actor_loss={receipt.actor_loss:.9g} '
                  f'grad_norm={receipt.grad_norm:.9g} clip_norm={receipt.clipped_grad_norm:.9g} '
                  f'critic_loss={receipt.critic_loss} raw_logp_delta={float(new_trace.joint) - original_joint:.9g}',
                  flush=True)


if __name__ == '__main__':
    unittest.main()
