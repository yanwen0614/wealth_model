"""Explicitly selected device oracles; importing this module never probes CUDA."""
import unittest
from copy import deepcopy
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch

from backtest.cnn_adapter.portfolio_collector import _observation
from scripts.research.portfolio_vjp_experiment import CODES, fresh_policy, owned_cases
from training.portfolio_references import ObservationState, WindowReference
from training.portfolio_streaming import StreamingUpdater
from training.portfolio_updater import COMPUTATION, MonteCarloUpdater, content_identity, execution_device, module_identity


def device_fixture(device='cpu', arm='A'):
    policy, critic = fresh_policy()
    policy.arm = arm
    for name, parameter in policy.encoder.named_parameters():
        parameter.requires_grad_(arm == 'A' and not name.startswith(('fc_cls.', 'fc_reg.', 'fc_gate.')))
    with torch.no_grad():
        for head, biases in ((policy.actor.branch_head, [-80., 80.]),):
            head.weight.zero_()
            head.bias.copy_(torch.tensor(biases))
        policy.actor.stop_head.weight.zero_()
        policy.actor.stop_head.bias.fill_(-80.)
        policy.actor.selection_head.weight.zero_()
        policy.actor.selection_head.bias.fill_(80.)
    owner = StreamingUpdater(policy, critic, init_identity='cuda-backend-mechanism-fixture-v1',
                             device=device, chunk_windows=2)
    cases = owned_cases('cuda-backend-mechanism-fixture-v1')
    source = WindowReference(cases[0].store, cases[0].store.day_refs(cases[0].dates[0].isoformat(), CODES).refs)
    rows = tuple(NS(code=code, shares=0, sellable=0, locked=0, mark=10., cost=0., pending_shares=0,
                    eligible=True) for code in CODES)
    values = NS(rows=rows, carry=(), cash=100000., blocked_cash=0., nav=100000., fixed_equity=(),
                available_cash=100000., commitments=0.)
    return owner, cases, source, values


class CPUZeroStepTests(unittest.TestCase):
    def test_explicit_cpu_default_identity_and_compact_roundtrip(self):
        owner, _cases, source, values = device_fixture()
        explicit = StreamingUpdater(deepcopy(owner.policy), deepcopy(owner.critic),
            init_identity=owner.init_identity, chunk_windows=2, device='cpu')
        self.assertEqual(owner._state_id(), explicit._state_id())
        legacy_id = content_identity(COMPUTATION, owner.init_identity, owner.seed, owner.policy.arm, owner._updates,
            (owner.policy.actor.embedding_dim, owner.policy.actor.inventory_dim, owner.policy.actor.account_dim),
            vars(owner.policy.encoder.config), module_identity(owner.policy), module_identity(owner.critic),
            owner.actor_optimizer.state_dict(), owner.critic_optimizer.state_dict(), str(torch.__version__),
            torch.get_default_dtype(), torch.get_num_threads(), torch.get_float32_matmul_precision(),
            torch.are_deterministic_algorithms_enabled(), torch.backends.mkldnn.enabled)
        self.assertEqual(MonteCarloUpdater._state_id(owner), legacy_id)
        state = ObservationState.capture(_observation(values, owner.policy))
        self.assertNotIn('__source_device__', dict(state.metadata))
        latent, digest = owner.encode_reference(source)
        connected, repeated = owner.encode_reference(source, connected=True)
        self.assertEqual(digest, repeated)
        self.assertTrue(torch.equal(latent, connected.detach()))
        self.assertEqual(state.identity, ObservationState.capture(state.materialize(latent)).identity)

    def test_selector_and_foreign_owner_reject_without_cuda_query_or_step(self):
        with patch.object(torch.cuda, 'is_available', side_effect=AssertionError('CUDA query forbidden')):
            self.assertEqual(str(execution_device()), 'cpu')
            for invalid in ('cuda', 'auto', 'cuda:01', 'cpu:0'):
                with self.subTest(device=invalid), self.assertRaises(ValueError):
                    execution_device(invalid)
            policy, critic = fresh_policy()
            with self.assertRaisesRegex(ValueError, 'referenced'):
                MonteCarloUpdater(policy, critic, init_identity='no-run', device='cuda:0')
            owner, _cases, _source, _values = device_fixture()
            batch = owner.begin_batch('owner-no-sample')
            foreign = StreamingUpdater(owner.policy, deepcopy(owner.critic), init_identity='foreign')
            with self.assertRaises(AttributeError):
                setattr(batch, 'owner', foreign)
            with self.assertRaisesRegex(ValueError, 'Foreign or legacy'):
                foreign.preflight(batch)
            owner._active = None
            with self.assertRaisesRegex(ValueError, 'Foreign or legacy'):
                owner.preflight(batch)


def collect_mechanism_batch(owner, cases, values):
    """Owned synthetic schedules and declared NAVs; no market/account execution."""
    batch = owner.begin_batch('cuda-mechanism-only')
    for slot, case in enumerate(cases):
        batch.register_episode(f'episode-{slot}', case.store, tuple(day.isoformat() for day in case.dates),
                               case.calendar[-1].isoformat(), 100000.)
    for slot, case in enumerate(cases):
        generator = torch.Generator(device=owner.device).manual_seed(owner.seed + slot)
        if slot == 0 and owner.device.type == 'cuda':
            source = WindowReference(case.store, case.store.day_refs(case.dates[0].isoformat(), CODES).refs)
            try:
                batch.sample_referenced(('episode-0', 0), source, _observation(values, owner.policy),
                                        generator=torch.Generator().manual_seed(owner.seed))
            except ValueError as exc:
                if 'generator' not in str(exc):
                    raise
            else:
                raise AssertionError('CPU generator entered CUDA sampling')
        for ordinal, day in enumerate(case.dates):
            source = WindowReference(case.store, case.store.day_refs(day.isoformat(), CODES).refs)
            batch.sample_referenced((f'episode-{slot}', ordinal), source,
                                    _observation(values, owner.policy), generator=generator)
        batch.finish_referenced(f'episode-{slot}', 200000., case.calendar[-1].isoformat())
    return batch


def oracle_before_update(owner, batch):
    """Fullgraph gradients, global clipping and first-Adam predictions; zero steps."""
    parameters = [p for group in owner.actor_optimizer.param_groups for p in group['params']]
    full_loss = owner.connected_loss(batch)
    full_gradients = torch.autograd.grad(full_loss, parameters, allow_unused=True)
    owner.accumulate_actor(batch)
    for parameter, expected in zip(parameters, full_gradients, strict=True):
        if (parameter.grad is None) != (expected is None):
            raise AssertionError('Fullgraph/VJP parameter path mismatch')
        if expected is not None:
            torch.testing.assert_close(parameter.grad, expected, atol=1e-5, rtol=1e-5)
    present = [gradient for gradient in full_gradients if gradient is not None]
    norm = torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(gradient) for gradient in present]))
    scale = (1. / (norm + 1e-6)).clamp(max=1.)
    actor_expected, offset = [], 0
    for group in owner.actor_optimizer.param_groups:
        for parameter in group['params']:
            gradient = full_gradients[offset]
            offset += 1
            clipped = None if gradient is None else gradient * scale
            updated = parameter.detach().clone() if clipped is None else (
                parameter.detach() - group['lr'] * clipped / (clipped.abs() + group['eps']))
            actor_expected.append(updated)
    steps = batch.referenced_steps()
    critic_parameters = tuple(owner.critic.parameters())
    cached = tuple(record.critic_features.detach().clone() for record, _target in steps)
    critic_loss = torch.stack([(owner.critic(features) - target).square() / 4
                              for features, (_record, target) in zip(cached, steps, strict=True)]).sum()
    critic_gradients = torch.autograd.grad(critic_loss, critic_parameters)
    group = owner.critic_optimizer.param_groups[0]
    critic_expected = [parameter.detach() - group['lr'] * gradient / (gradient.abs() + group['eps'])
                       for parameter, gradient in zip(critic_parameters, critic_gradients, strict=True)]
    return actor_expected, critic_expected, cached, float(norm)


class CUDAZeroStepTests(unittest.TestCase):
    def test_same_device_latent_fullgraph_vjp_and_cached_critic(self):
        import os

        device = os.environ.get('PORTFOLIO_CUDA_TEST_DEVICE')
        if device is None:
            self.skipTest('An explicitly authorized PORTFOLIO_CUDA_TEST_DEVICE is required')
        owner, cases, source, values = device_fixture(device)
        latent, digest = owner.encode_reference(source)
        connected, repeated = owner.encode_reference(source, connected=True)
        self.assertEqual(digest, repeated)
        self.assertTrue(torch.equal(latent, connected.detach()), 'Exact same-device latent bytes are mandatory')
        state = ObservationState.capture(_observation(values, owner.policy))
        self.assertEqual(dict(state.metadata)['__source_device__'], device)
        self.assertTrue(all(type(payload) is bytes for _name, _dtype, _shape, payload in state.arrays))
        self.assertEqual(state.identity, ObservationState.capture(state.materialize(latent)).identity)
        self.assertTrue(all(block.device.type == 'cpu' for _start, block in source.blocks(2)))
        batch = collect_mechanism_batch(owner, cases, values)
        with patch.object(torch.optim.Adam, 'step', side_effect=AssertionError('No optimizer permission')):
            _actor, _critic, cached, _norm = oracle_before_update(owner, batch)
        self.assertTrue(all(features.device == owner.device for features in cached))
        self.assertEqual(owner._updates, 0)
