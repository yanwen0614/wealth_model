"""CPU-only replay and rollback checks on owned synthetic references."""
import unittest
from dataclasses import replace
from unittest.mock import patch

import torch

from tests.unit.training.test_portfolio_cuda_backend import collect_mechanism_batch, device_fixture
from training.portfolio_updater import MonteCarloUpdater, content_identity, module_identity


class TestReplayFusion(unittest.TestCase):
    def test_a_and_b_match_separate_preflight_and_accumulation(self):
        for arm in ('A', 'B'):
            with self.subTest(arm=arm):
                original, cases, _, values = device_fixture(arm=arm)
                fused, _, _, _ = device_fixture(arm=arm)
                original_batch = collect_mechanism_batch(original, cases, values)
                fused_batch = collect_mechanism_batch(fused, cases, values)
                decisions = len(original_batch.records)
                rng = torch.get_rng_state()
                encoder_before = module_identity(fused.policy.encoder)
                with patch.object(original, '_prepare_update', MonteCarloUpdater._prepare_update.__get__(original)), \
                     patch.object(original, 'encode_reference', wraps=original.encode_reference) as old_encode, \
                     patch.object(fused, 'encode_reference', wraps=fused.encode_reference) as new_encode:
                    expected = original.update(original_batch)
                    actual = fused.update(fused_batch)
                self.assertEqual(expected, actual)
                self.assertEqual((actual.actor_steps, actual.critic_steps), (1, 1))
                self.assertEqual(original._state_id(), fused._state_id())
                self.assertEqual(module_identity(fused.policy.encoder) != encoder_before, arm == 'A')
                self.assertEqual(original_batch._validated, fused_batch._validated)
                self.assertEqual((old_encode.call_count, new_encode.call_count), (2 * decisions, decisions))
                self.assertTrue(torch.equal(torch.get_rng_state(), rng))
                expected_grads = tuple(p.grad for p in (*original.policy.parameters(), *original.critic.parameters()))
                actual_grads = tuple(p.grad for p in (*fused.policy.parameters(), *fused.critic.parameters()))
                self.assertEqual(content_identity(expected_grads), content_identity(actual_grads))

    def test_late_invalid_trace_restores_existing_grad_refs_and_validation(self):
        owner, cases, _, values = device_fixture()
        batch = collect_mechanism_batch(owner, cases, values)
        owner.preflight(batch)
        owner.accumulate_actor(batch)
        parameters = tuple(owner.policy.parameters()) + tuple(owner.critic.parameters())
        next(owner.critic.parameters()).grad = torch.ones_like(next(owner.critic.parameters()))
        original_grads = tuple(p.grad for p in parameters)
        grad_identity = content_identity(original_grads)
        before = owner._state_id()
        validated = batch._validated
        expected = owner._expected
        rng = torch.get_rng_state()
        episode_id = batch.episode_ids[-1]
        clean_episode = batch.episodes[episode_id]
        clean_tail = clean_episode.records[-1]
        bad_tail = replace(clean_tail, trace=replace(clean_tail.trace, seal='corrupt'))
        bad_episode = replace(clean_episode, records=(*clean_episode.records[:-1], bad_tail))
        # Preserve the outer seal so the last no-grad replay reaches the trace check.
        batch._ref_episodes[episode_id] = bad_episode
        batch._ref_episode_seals[episode_id] = bad_episode.identity
        evaluate = owner.policy.actor.evaluate_actions

        def verify_partial_accumulation(observation, trace):
            if trace is bad_tail.trace:
                self.assertFalse(torch.is_grad_enabled())
                self.assertTrue(any(p.grad is not None and p.grad is not old
                                    for p, old in zip(parameters, original_grads, strict=True)))
            return evaluate(observation, trace)

        with patch.object(owner.policy.actor, 'evaluate_actions', side_effect=verify_partial_accumulation), \
             patch.object(owner.actor_optimizer, 'step') as actor_step, \
             patch.object(owner.critic_optimizer, 'step') as critic_step:
            with self.assertRaisesRegex(ValueError, 'Tampered action trace'):
                owner.update(batch)
            actor_step.assert_not_called()
            critic_step.assert_not_called()
        self.assertEqual(content_identity(tuple(p.grad for p in parameters)), grad_identity)
        for parameter, original in zip(parameters, original_grads, strict=True):
            self.assertIs(parameter.grad, original)
        self.assertEqual(owner._state_id(), before)
        self.assertEqual(owner._expected, expected)
        self.assertEqual(batch._validated, validated)
        self.assertEqual(batch.phase, 'ready')
        self.assertIs(owner._active, batch)
        self.assertEqual(owner._updates, 0)
        self.assertFalse(owner._halted)
        self.assertTrue(torch.equal(torch.get_rng_state(), rng))
