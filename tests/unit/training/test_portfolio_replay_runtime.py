"""CPU checks for runtime changes during fused replay preparation."""
import unittest
from unittest.mock import patch

import torch

from tests.unit.training.test_portfolio_cuda_backend import collect_mechanism_batch, device_fixture
from training.portfolio_updater import content_identity


class TestFusedReplayRuntime(unittest.TestCase):
    def test_final_actor_replay_cannot_train_encoder_batchnorm(self):
        for grad_enabled in (False, True):
            with self.subTest(grad_enabled=grad_enabled):
                owner, cases, _, values = device_fixture()
                batch = collect_mechanism_batch(owner, cases, values)
                owner.preflight(batch)
                owner.accumulate_actor(batch)
                parameters = tuple(owner.policy.parameters()) + tuple(owner.critic.parameters())
                original_grads = tuple(p.grad for p in parameters)
                grad_identity = content_identity(original_grads)
                before = owner._state_id()
                validated = batch._validated
                rng = torch.get_rng_state()
                encoder = owner.policy.encoder
                norm = next(m for m in encoder.modules() if isinstance(m, torch.nn.BatchNorm1d))
                buffers = content_identity(tuple(encoder.buffers()))
                final = batch.episodes[batch.episode_ids[-1]].records[-1].trace
                evaluate = owner.policy.actor.evaluate_actions
                replay_modes = []

                def change_mode(observation, trace):
                    result = evaluate(observation, trace)
                    if trace is final:
                        mode = torch.is_grad_enabled()
                        replay_modes.append(mode)
                        if mode == grad_enabled:
                            norm.train()
                    return result

                with patch.object(owner.policy.actor, 'evaluate_actions', side_effect=change_mode), \
                     patch.object(owner.actor_optimizer, 'step') as actor_step, \
                     patch.object(owner.critic_optimizer, 'step') as critic_step:
                    try:
                        with self.assertRaises(ValueError) as raised:
                            owner.update(batch)
                    finally:
                        norm.eval()
                    actor_step.assert_not_called()
                    critic_step.assert_not_called()
                self.assertEqual(content_identity(tuple(encoder.buffers())), buffers, 'BatchNorm buffers mutated')
                self.assertEqual(str(raised.exception), 'All policy/critic modules must remain eval')
                self.assertEqual(replay_modes, [False, True] if grad_enabled else [False])
                self.assertEqual(content_identity(tuple(p.grad for p in parameters)), grad_identity)
                for parameter, original in zip(parameters, original_grads, strict=True):
                    self.assertIs(parameter.grad, original)
                self.assertEqual(owner._state_id(), before)
                self.assertEqual(batch._validated, validated)
                self.assertEqual(batch.phase, 'ready')
                self.assertIs(owner._active, batch)
                self.assertEqual(owner._updates, 0)
                self.assertFalse(owner._halted)
                self.assertTrue(torch.equal(torch.get_rng_state(), rng))
