"""No-step unit oracles; the two declared market cases live in the experiment CLI."""
import unittest
from copy import deepcopy
from typing import Any, cast
from unittest.mock import patch

import torch

from models.portfolio_policy import UNIT_SCHEMA, Observation
from scripts.research.portfolio_vjp_experiment import CODES, fresh_policy, make_owner, owned_cases
from training.portfolio_references import ObservationState, WindowReference
from training.portfolio_streaming import ReferencedBatch, StreamingUpdater
from training.portfolio_updater import CollectionBatch, returns_to_go


class TestReferencedVJP(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = owned_cases('unit-static-inputs-no-rollout')

    def fixture(self):
        policy, critic = fresh_policy()
        owner = make_owner(policy, critic, 'A')
        case = self.cases[0]
        source = WindowReference(case.store, case.store.day_refs(case.dates[0].isoformat(), CODES).refs)
        obs = Observation(CODES, torch.zeros(3, 8), torch.zeros(3, 7), torch.ones(3, dtype=torch.bool),
            torch.zeros(3, dtype=torch.bool), (), torch.tensor([100000., 0.]), 100000., (), 100000., 0., UNIT_SCHEMA,
            torch.full((3,), 10.), torch.ones(3, dtype=torch.bool), ('cash_total', 'blocked_cash'), ('amount', 'amount'))
        return owner, source, obs

    def test_owned_reference_state_and_gather_bounds(self):
        owner, source, obs = self.fixture()
        state = ObservationState.capture(obs)
        self.assertNotIn('embeddings', dict(state.metadata))
        self.assertTrue(all(type(payload) is bytes for _name, _dtype, _shape, payload in state.arrays))
        first = tuple(source.blocks(2))
        self.assertEqual([len(x) for _, x in first], [2, 1])
        first[0][1].add_(1.)
        self.assertFalse(torch.equal(first[0][1], tuple(source.blocks(2))[0][1]))
        latent, digest = owner.encode_reference(source)
        restored = state.materialize(latent)
        owner.policy.actor._validate(restored)
        self.assertEqual(state.identity, ObservationState.capture(restored).identity)
        self.assertEqual(digest, owner.encode_reference(source)[1])

    def test_connected_branch_and_chunk_encoder_vjp(self):
        owner, source, obs = self.fixture()
        latent, _ = owner.encode_reference(source)
        connected, _ = owner.encode_reference(source, connected=True)
        self.assertTrue(torch.equal(latent, connected.detach()), 'measured no-grad/grad hash blocker')
        state = ObservationState.capture(obs)

        def loss(embedding):
            _rows, context = owner.policy.actor._features(state.materialize(embedding))
            hidden = owner.policy.actor.gru(context, context.new_zeros(128))
            return -torch.log_softmax(owner.policy.actor.branch_head(hidden), 0)[0]

        parameters = [p for group in owner.actor_optimizer.param_groups for p in group['params']]
        expected = torch.autograd.grad(loss(connected), parameters, allow_unused=True)
        leaf = latent.detach().requires_grad_(True)
        loss(leaf).backward()
        self.assertIsNotNone(leaf.grad)
        assert leaf.grad is not None
        self.assertTrue((leaf.grad.abs().sum(1) > 0).all())
        for start, windows in source.blocks(2):
            owner.policy.encoder.encode(windows).backward(leaf.grad[start:start + len(windows)])
        for parameter, gradient in zip(parameters, expected, strict=True):
            self.assertEqual(parameter.grad is None, gradient is None)
            if gradient is not None:
                torch.testing.assert_close(parameter.grad, gradient, atol=1e-5, rtol=1e-5)

    def test_binding_and_legacy_caps_remain(self):
        owner, _source, _obs = self.fixture()
        owner.policy.load_state_dict(owner.policy.state_dict(), assign=True)
        with self.assertRaisesRegex(ValueError, 'binding'):
            owner.begin_batch('invalid-binding')
        with self.assertRaises(ValueError):
            returns_to_go((1., 2., 3., 4.))

    def test_public_registry_views_cannot_accept_fabricated_records(self):
        owner, _source, _obs = self.fixture()
        batch = owner.begin_batch('readonly-registry')
        for index, case in enumerate(self.cases):
            batch.register_episode(f'episode-{index}', case.store, tuple(d.isoformat() for d in case.dates),
                                   case.calendar[-1].isoformat(), case.capital)
        with self.assertRaises(TypeError):
            cast(Any, batch.episodes)['forged'] = object()
        with self.assertRaises(TypeError):
            cast(Any, batch.records)[('forged', 0)] = object()
        with self.assertRaises(TypeError):
            cast(Any, batch.registrations)['forged'] = object()
        self.assertFalse(batch.episodes)

    def test_owner_alias_cannot_transfer_batch_to_shared_policy_foreign_owner(self):
        owner, _source, _obs = self.fixture()
        critic = deepcopy(owner.critic)
        with torch.no_grad():
            next(critic.parameters()).add_(.125)
        foreign = StreamingUpdater(owner.policy, critic, seed=owner.seed + 1, init_identity='foreign-init')
        batch = owner.begin_batch('owner-identity-no-sampling')
        for index, case in enumerate(self.cases):
            batch.register_episode(f'episode-{index}', case.store, tuple(d.isoformat() for d in case.dates),
                                   case.calendar[-1].isoformat(), case.capital)
        self.assertIs(owner._require(batch), batch)
        self.assertIs(foreign.policy, owner.policy)
        self.assertIsNone(foreign._active)
        self.assertIsNot(foreign.critic, owner.critic)
        self.assertIsNot(foreign.actor_optimizer, owner.actor_optimizer)
        self.assertIsNot(foreign.critic_optimizer, owner.critic_optimizer)
        # An empty stub isolates ownership dispatch without a sampled or fabricated episode.
        with patch.object(batch, 'referenced_steps', return_value=()) as steps:
            batch.__dict__['owner'] = foreign
            with self.assertRaisesRegex(ValueError, 'Foreign or legacy'):
                foreign.preflight(batch)
            steps.assert_not_called()
            del batch.__dict__['owner']
            with self.assertRaises(AttributeError):
                cast(Any, batch).owner = foreign
            self.assertIs(batch.owner, owner)
            self.assertEqual(owner.preflight(batch), ())
            steps.reset_mock()
            with patch.object(ReferencedBatch, 'owner', property(lambda _batch: foreign)):
                foreign._active = batch
                try:
                    with self.assertRaisesRegex(ValueError, 'Foreign or legacy'):
                        foreign.preflight(batch)
                    steps.assert_not_called()
                finally:
                    foreign._active = None
        owner._active = None
        try:
            with self.assertRaisesRegex(ValueError, 'Foreign or legacy'):
                owner._require(batch)
        finally:
            owner._active = batch
        with self.assertRaisesRegex(ValueError, 'Foreign or legacy'):
            owner._require(CollectionBatch(owner, 'legacy-owner-guard'))
        self.assertIs(owner._require(batch), batch)

    def test_old_single_block_point_golden_without_market_episode(self):
        owner, source, obs = self.fixture()
        windows = torch.cat([block for _start, block in source.blocks(3)])
        state = ObservationState.capture(obs)
        for seed in (42, 43, 44, 45):
            old_raw, old_trace = owner.policy.sample(windows, obs, generator=torch.Generator().manual_seed(seed))
            with torch.no_grad():
                latent, _digest = owner.encode_reference(source)
                new_raw, new_trace = owner.policy.actor.sample(state.materialize(latent), generator=torch.Generator().manual_seed(seed))
            self.assertEqual(old_raw.branch, new_raw.branch)
            self.assertEqual(old_trace.tokens, new_trace.tokens)
            torch.testing.assert_close(old_trace.joint, new_trace.joint, atol=1e-5, rtol=1e-5)
            for old, new in zip(old_trace.per_term, new_trace.per_term, strict=True):
                torch.testing.assert_close(old, new, atol=1e-5, rtol=1e-5)

    def test_live_saved_graph_bytes_do_not_accumulate_with_decisions(self):
        owner, source, obs = self.fixture()
        state = ObservationState.capture(obs)

        class Saved:
            def __init__(self, tensor, counter):
                self.tensor, self.counter = tensor.detach(), counter
                self.size = tensor.numel() * tensor.element_size()
                counter[0] += self.size
                counter[1] = max(counter[0], counter[1])

            def __del__(self):
                self.counter[0] -= self.size

        peaks = []
        for length in (1, 16):
            counter = [0, 0]
            owner.actor_optimizer.zero_grad(set_to_none=True)
            with torch.autograd.graph.saved_tensors_hooks(lambda tensor, c=counter: Saved(tensor, c), lambda saved: saved.tensor):
                for _ in range(length):
                    latent, _digest = owner.encode_reference(source)
                    latent.requires_grad_(True)
                    _rows, context = owner.policy.actor._features(state.materialize(latent))
                    hidden = owner.policy.actor.gru(context, context.new_zeros(128))
                    loss = -torch.log_softmax(owner.policy.actor.branch_head(hidden), 0)[0]
                    loss.backward()
                    assert latent.grad is not None
                    for start, windows in source.blocks(2):
                        output = owner.policy.encoder.encode(windows)
                        output.backward(latent.grad[start:start + len(windows)])
                        del output, windows
                    del latent, context, hidden, loss, _rows
            peaks.append(counter[1])
            self.assertEqual(counter[0], 0)
        self.assertEqual(peaks[0], peaks[1])
        print(f'SAVED_GRAPH_BYTES_T1={peaks[0]} T16={peaks[1]}', flush=True)
