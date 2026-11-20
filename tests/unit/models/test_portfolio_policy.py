"""Synthetic CPU checks for the raw policy; no account or execution integration."""
import math
import unittest
from copy import deepcopy
from dataclasses import replace
from unittest.mock import patch

import torch

from models.cnn_transformer.config import ModelConfig
from models.cnn_transformer.model import CNNTransformer
from models.portfolio_policy import UNIT_SCHEMA, EncoderPolicy, FixedEquity, Observation, PortfolioActor


def observation(n=3, held=0, **kwargs):
    inventory = torch.zeros(n, 7)
    inventory[:held, 0] = 1
    inventory[:held, 1] = 1
    inventory[:held, 3] = 10
    return Observation(codes=tuple(f'C{i:02}' for i in range(n)),
                       embeddings=torch.randn(n, 8), inventory=inventory,
                       eligible=torch.ones(n, dtype=torch.bool),
                       listed_held=torch.arange(n) < held, carry=(),
                       account=torch.ones(2), nav=100., fixed_equity=(),
                       available_cash=20., commitments=0., unit_schema=UNIT_SCHEMA,
                       reference_mark=torch.full((n,), 10.), reference_mark_known=torch.ones(n, dtype=torch.bool),
                       account_fields=('state_0', 'state_1'), account_units=('dimensionless', 'dimensionless'), **kwargs)


class TestTokenPolicy(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(5)
        self.actor = PortfolioActor(8, 7, 2)

    def retarget(self, keep=False, select=True):
        with torch.no_grad():
            self.actor.branch_head.weight.zero_()
            self.actor.branch_head.bias.copy_(torch.tensor([-30., 30.]))
            for head, bias in ((self.actor.keep_head, 30. if keep else -30.),
                               (self.actor.end_keep_head, -30. if keep else 30.),
                               (self.actor.selection_head, 30. if select else -30.),
                               (self.actor.stop_head, -30. if select else 30.)):
                head.weight.zero_()
                head.bias.fill_(bias)

    def test_sample_replay_explicit_generator(self):
        obs = observation(4, 2)
        first, trace = self.actor.sample(obs, generator=torch.Generator().manual_seed(9))
        torch.manual_seed(999)
        second, other = self.actor.sample(obs, generator=torch.Generator().manual_seed(9))
        self.assertEqual(first, second)
        self.assertEqual(trace.tokens, other.tokens)
        replay = self.actor.evaluate_actions(obs, trace)
        torch.testing.assert_close(replay.joint.detach(), trace.joint, atol=1e-5, rtol=1e-5)
        self.assertFalse(trace.z.requires_grad)

    def test_reject_bad_observation(self):
        obs = observation()
        for bad in (replace(obs, known=False), replace(obs, codes=('x', 'x', 'z')),
                    replace(obs, nav=-1.), replace(obs, available_cash=float('nan'))):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    self.actor.decode(bad)

    def test_no_new_order_has_no_replacement_or_pending(self):
        with torch.no_grad():
            self.actor.branch_head.weight.zero_()
            self.actor.branch_head.bias.copy_(torch.tensor([30., -30.]))
        obs = replace(observation(3, 2), commitments=19.)
        intent, trace = self.actor.sample(obs, generator=torch.Generator().manual_seed(1))
        self.assertEqual(intent.branch, 'NO_NEW_ORDER')
        self.assertEqual((intent.keep, intent.targets, intent.exits), ((), (), ()))
        self.assertIsNone(intent.residual_cash)
        self.assertEqual(len(trace.tokens), 1)
        self.assertEqual(len(trace.per_term), 1)
        self.assertEqual(obs.commitments, 19.)

    def test_empty_all_cash_and_forced_tokens(self):
        self.retarget()
        for n in (0, 3):
            obs = replace(observation(n), eligible=torch.zeros(n, dtype=torch.bool))
            intent, trace = self.actor.sample(obs, generator=torch.Generator().manual_seed(2))
            self.assertEqual(intent.residual_cash, 100.)
            self.assertEqual(intent.targets, ())
            self.assertEqual(trace.z.numel(), 0)
            self.assertEqual(trace.logw.tolist(), [0.])
            self.assertEqual([t.forced for t in trace.tokens], [False, True, True])
            self.assertEqual([float(t) for t in trace.per_term[1:]], [0., 0., 0.])
            self.actor.evaluate_actions(obs, trace)

    def test_ineligible_keep_quantity_and_carry_union(self):
        self.retarget(keep=True)
        obs = replace(observation(12, 10), eligible=torch.zeros(12, dtype=torch.bool), carry=('C00',))
        intent, trace = self.actor.sample(obs, generator=torch.Generator().manual_seed(2))
        self.assertEqual(len(intent.keep), 10)
        self.assertTrue(all(q == 1 for _, q in intent.keep))
        self.assertEqual(intent.allocatable_nav, 0.)
        self.assertEqual(intent.residual_cash, 0.)
        self.assertTrue(trace.tokens[-1].forced)
        self.assertEqual(len(set(obs.carry) | {c for c, _ in intent.keep}), 10)

    def test_r_is_nav_not_cash_and_exit_is_explicit(self):
        self.retarget(select=False)
        obs = replace(observation(3, 2), fixed_equity=(FixedEquity('receivable', 25.),), available_cash=1.)
        intent = self.actor.decode(obs)
        self.assertEqual(intent.allocatable_nav, 75.)
        self.assertEqual(intent.residual_cash, 75.)
        self.assertEqual(intent.exits, ('C00', 'C01'))

    def test_manual_normal_jacobian_includes_cash(self):
        z = torch.tensor([math.log(3.)], requires_grad=True)
        mu = torch.tensor([.2], requires_grad=True)
        logsigma = torch.tensor([0.], requires_grad=True)
        density, logw = self.actor.allocation_log_density(z, mu, logsigma)
        normal = -.5 * (math.log(3.) - .2) ** 2 - .5 * math.log(2 * math.pi)
        expected = normal - math.log(.75) - math.log(.25)
        self.assertAlmostEqual(float(density.detach()), expected, places=5)
        torch.testing.assert_close(logw.exp(), torch.tensor([.75, .25]))
        density.backward()
        self.assertIsNone(z.grad)
        assert mu.grad is not None
        self.assertAlmostEqual(float(mu.grad), math.log(3.) - .2, places=5)
        for extreme in (-1000., 1000.):
            result, weights = self.actor.allocation_log_density(torch.tensor([extreme]), mu, logsigma)
            self.assertTrue(torch.isfinite(result))
            self.assertTrue(torch.isfinite(weights).all())

    def test_manual_token_probability_and_allocation(self):
        with torch.no_grad():
            for parameter in self.actor.parameters():
                parameter.zero_()
        obs = observation(1)
        # Seed search observes only synthetic draws; no policy/model selection.
        trace = None
        for seed in range(30):
            intent, candidate = self.actor.sample(obs, generator=torch.Generator().manual_seed(seed))
            if len(intent.targets) == 1:
                trace = candidate
                break
        self.assertIsNotNone(trace)
        assert trace is not None
        self.assertEqual([t.choice for t in trace.tokens], ['RETARGET', 'END_KEEP', 'C00', 'STOP'])
        expected = [-math.log(2), 0., -math.log(2), 0.]
        for value, reference in zip(trace.per_term, expected):
            self.assertAlmostEqual(float(value), reference, places=6)
        z = float(trace.z[0])
        allocation = -.5 * z * z - .5 * math.log(2 * math.pi) - float(trace.logw.sum())
        self.assertAlmostEqual(float(trace.per_term[-1]), allocation, places=5)
        self.assertAlmostEqual(float(trace.joint), -2 * math.log(2) + allocation, places=5)

    def test_slot_masks_and_tie_code_order(self):
        self.retarget()
        obs = replace(observation(3), codes=('Z', 'A', 'M'), carry=tuple(f'X{i}' for i in range(9)))
        intent = self.actor.decode(obs)
        self.assertEqual(tuple(c for c, _ in intent.targets), ('A',))
        obs = replace(obs, carry=('A',) + tuple(f'X{i}' for i in range(9)))
        intent = self.actor.decode(obs)
        self.assertEqual(tuple(c for c, _ in intent.targets), ('A',))

    def test_replay_gathers_candidate_rows_once_per_nonempty_token(self):
        self.retarget(keep=True)
        obs = replace(observation(6, held=2), codes=('Z', 'B', 'X', 'A', 'M', 'D'))
        with torch.no_grad():
            self.actor.keep_head.weight.normal_(std=.01)
            self.actor.selection_head.weight.normal_(std=.01)
            _, trace = self.actor.sample(obs, generator=torch.Generator().manual_seed(9))
        ordered_indices = [tuple(obs.codes.index(code) for code in token.legal[:-1])
                           for token in trace.tokens if token.stage in ('keep', 'stock') and not token.forced]
        self.assertEqual(ordered_indices[0], (1, 0))
        self.assertIn((3, 5, 4, 2), ordered_indices)

        gathered = []
        index_select = torch.Tensor.index_select

        def record_gather(rows, dim, indices):
            self.assertEqual(dim, 0)
            self.assertEqual(indices.dtype, torch.long)
            gathered.append(tuple(indices.tolist()))
            return index_select(rows, dim, indices)

        obs.embeddings.requires_grad_()
        with patch.object(torch.Tensor, 'index_select', record_gather):
            replay = self.actor.evaluate_actions(obs, trace)
        self.assertEqual(gathered, ordered_indices)
        torch.testing.assert_close(replay.joint.detach(), trace.joint, atol=0, rtol=0)
        replay.joint.backward()
        gradient = obs.embeddings.grad
        assert gradient is not None
        self.assertTrue(torch.isfinite(gradient).all())

    def test_same_code_listed_and_unlisted_equity(self):
        for keep in (False, True):
            self.retarget(keep=keep)
            obs = replace(observation(2, 1), available_cash=80., carry=('C00',),
                          fixed_equity=(FixedEquity('unlisted', 10., 'C00'),))
            intent, trace = self.actor.sample(obs, generator=torch.Generator().manual_seed(3))
            decoded = self.actor.decode(obs)
            replay = self.actor.evaluate_actions(obs, trace)
            torch.testing.assert_close(replay.joint.detach(), trace.joint, atol=1e-5, rtol=1e-5)
            for action in (intent, decoded):
                self.assertEqual(action.branch, 'RETARGET')
                self.assertEqual(action.keep, (('C00', 1.),) if keep else ())
                h = 10. if keep else 0.
                self.assertEqual(action.allocatable_nav, 100. - 10. - h)
                assert action.residual_cash is not None
                self.assertAlmostEqual(10. + h + sum(v for _, v in action.targets)
                                       + action.residual_cash, 100., places=4)
                codes = set(obs.carry) | {c for c, _ in action.keep} | {c for c, _ in action.targets}
                self.assertEqual(len(codes), 2)
        with torch.no_grad():
            self.actor.branch_head.bias.copy_(torch.tensor([30., -30.]))
        intent, trace = self.actor.sample(obs, generator=torch.Generator().manual_seed(3))
        self.assertEqual(intent.branch, 'NO_NEW_ORDER')
        self.assertEqual(self.actor.decode(obs).branch, 'NO_NEW_ORDER')
        self.actor.evaluate_actions(obs, trace)

    def test_same_code_unlisted_full_keep_carry_overlap(self):
        self.retarget(keep=True)
        obs = replace(observation(12, 10), nav=200., available_cash=90.,
                      carry=tuple(f'C{i:02}' for i in range(10)),
                      fixed_equity=(FixedEquity('unlisted', 10., 'C00'),))
        intent, trace = self.actor.sample(obs, generator=torch.Generator().manual_seed(3))
        self.actor.evaluate_actions(obs, trace)
        for action in (intent, self.actor.decode(obs)):
            self.assertEqual(len(action.keep), 10)
            self.assertEqual(action.targets, ())
            self.assertEqual(action.allocatable_nav, 90.)
            self.assertEqual(action.residual_cash, 90.)
            assert action.residual_cash is not None
            self.assertEqual(len(set(obs.carry) | {c for c, _ in action.keep}), 10)
            self.assertEqual(10. + 100. + action.residual_cash, 200.)
        self.assertEqual(trace.tokens[-1].legal, ('STOP',))
        self.assertTrue(trace.tokens[-1].forced)

    def test_disclosed_unlisted_requires_carry_membership(self):
        self.retarget()
        obs = replace(observation(2), codes=('A', 'B'),
                      carry=tuple(f'X{i}' for i in range(8)), available_cash=90.,
                      fixed_equity=(FixedEquity('unlisted', 10., 'U'),))
        for operation in ('sample', 'decode'):
            with self.subTest(operation=operation):
                with self.assertRaisesRegex(ValueError, 'carry'):
                    if operation == 'sample':
                        self.actor.sample(obs, generator=torch.Generator().manual_seed(3))
                    else:
                        self.actor.decode(obs)
        valid = replace(obs, carry=(*obs.carry, 'U'))
        intent, trace = self.actor.sample(valid, generator=torch.Generator().manual_seed(3))
        replay = self.actor.evaluate_actions(valid, trace)
        torch.testing.assert_close(replay.joint.detach(), trace.joint, atol=1e-5, rtol=1e-5)
        for action in (intent, self.actor.decode(valid)):
            self.assertEqual(len(action.targets), 1)
            self.assertLessEqual(len(set(valid.carry) | {c for c, _ in action.targets}), 10)
            self.assertEqual(action.allocatable_nav, 90.)
            assert action.residual_cash is not None
            self.assertAlmostEqual(10. + sum(v for _, v in action.targets)
                                   + action.residual_cash, 100., places=4)
        self.assertEqual(trace.tokens[-1].legal, ('STOP',))
        with self.assertRaisesRegex(ValueError, 'carry'):
            self.actor.evaluate_actions(obs, trace)

    def test_invalid_budget_inventory_and_reserved_codes(self):
        obs = observation(3, 2)
        cases = [replace(obs, nav=19.), replace(obs, eligible=torch.ones(3)),
                 replace(obs, codes=('STOP', 'B', 'C')),
                 replace(obs, carry=tuple(str(i) for i in range(11))),
                 replace(obs, fixed_equity=(FixedEquity('listed_locked', 1.),)),
                 replace(obs, fixed_equity=(FixedEquity('unlisted', 1.),)),
                 replace(obs, fixed_equity=(FixedEquity('unlisted', 1., ''),)),
                 replace(obs, fixed_equity=(FixedEquity('unlisted', 1., 'STOP'),))]
        inv = obs.inventory.clone()
        inv[0, 2] = 1
        cases.append(replace(obs, inventory=inv))
        for bad in cases:
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    self.actor.decode(bad)

    def test_trace_rejects_tamper_reorder_masks_and_identity(self):
        self.retarget()
        obs = observation(3, 1)
        _, trace = self.actor.sample(obs, generator=torch.Generator().manual_seed(3))
        tokens = list(trace.tokens)
        stock_indices = [i for i, t in enumerate(tokens) if t.stage == 'stock' and t.choice != 'STOP']
        a, b = stock_indices[:2]
        tokens[a], tokens[b] = tokens[b], tokens[a]
        modified = [replace(trace, tokens=tuple(tokens)),
                    replace(trace, tokens=trace.tokens[:-1]),
                    replace(trace, initial_gru=torch.ones(128)),
                    replace(trace, z=torch.empty(0)),
                    replace(trace, z=trace.z.double()),
                    replace(trace, z=trace.z.clone().requires_grad_()),
                    replace(trace, logw=trace.logw + 1),
                    replace(trace, per_term=(torch.tensor(float('nan')), *trace.per_term[1:]))]
        token = replace(trace.tokens[1], forced=not trace.tokens[1].forced)
        modified.append(replace(trace, tokens=(trace.tokens[0], token, *trace.tokens[2:])))
        for bad in modified:
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    self.actor.evaluate_actions(obs, bad)
                # Also exercise teacher-force validation beyond the integrity checksum.
                bad = replace(bad, seal=self.actor._seal(bad))
                with self.assertRaises(ValueError):
                    self.actor.evaluate_actions(obs, bad)
        for bad_obs in (replace(obs, codes=tuple(reversed(obs.codes))),
                        replace(obs, available_cash=19.), replace(obs, account=obs.account + 1)):
            with self.assertRaises(ValueError):
                self.actor.evaluate_actions(bad_obs, trace)

    def test_r_zero_stops_before_any_stock_even_with_candidates(self):
        self.retarget()
        obs = replace(observation(3), fixed_equity=(FixedEquity('receivable', 100.),))
        intent, trace = self.actor.sample(obs, generator=torch.Generator().manual_seed(3))
        self.assertEqual(intent.targets, ())
        self.assertEqual(intent.allocatable_nav, 0.)
        self.assertEqual(trace.tokens[-1].legal, ('STOP',))
        self.assertEqual(trace.z.numel(), 0)

    def test_full_keep_slots_with_positive_r_and_listed_locked(self):
        self.retarget(keep=True)
        obs = replace(observation(12, 10), nav=200.)
        inventory = obs.inventory.clone()
        inventory[0, 1] = 0
        inventory[0, 2] = 1
        obs = replace(obs, inventory=inventory, carry=('C00',))
        intent = self.actor.decode(obs)
        self.assertEqual(len(intent.keep), 10)
        self.assertEqual(intent.targets, ())
        self.assertEqual(intent.allocatable_nav, 100.)
        self.assertEqual(intent.residual_cash, 100.)

    def test_state_and_market_inputs_change_conditional_probabilities(self):
        self.retarget()
        obs = observation(2)
        _, trace = self.actor.sample(obs, generator=torch.Generator().manual_seed(3))
        changed_market = replace(obs, embeddings=obs.embeddings + 2)
        changed_account = replace(obs, available_cash=1., account=obs.account + 2)
        _, market_trace = self.actor.sample(changed_market, generator=torch.Generator().manual_seed(3))
        _, account_trace = self.actor.sample(changed_account, generator=torch.Generator().manual_seed(3))
        self.assertFalse(torch.allclose(trace.per_term[-1], market_trace.per_term[-1]))
        self.assertFalse(torch.allclose(trace.per_term[-1], account_trace.per_term[-1]))
        self.assertNotEqual(trace.observation_id, market_trace.observation_id)
        decoded = self.actor.decode(obs)
        assert decoded.residual_cash is not None
        self.assertAlmostEqual(sum(v for _, v in decoded.targets) + decoded.residual_cash, 100., places=4)


class TestInventoryUnits(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.actor = PortfolioActor(8, 7, 2)

    @staticmethod
    def capital_observation(scale):
        obs = observation(10, 10)
        inv = obs.inventory.clone()
        inv[:, 4] = 10.
        inv[:, [0, 1, 2, 3, 5, 6]] *= scale
        return replace(obs, inventory=inv, nav=200. * scale, available_cash=100. * scale)

    def conditional_logits(self, obs):
        rows, context = self.actor._features(obs)
        state = self.actor.gru(context, context.new_zeros(128))
        paired = torch.cat((rows, state.expand(len(obs.codes), -1)), dim=1)
        return (rows, context, self.actor.branch_head(state), self.actor.keep_head(paired),
                self.actor.selection_head(paired), self.actor.mu_head(paired), self.actor.logsigma_head(paired),
                self.actor.end_keep_head(state), self.actor.stop_head(state))

    def test_capital_scaling_keeps_features_and_conditional_logits(self):
        low = self.capital_observation(1.)
        high = self.capital_observation(10000.)
        high = replace(high, embeddings=low.embeddings.clone())
        self.actor._validate(low)
        self.actor._validate(high)
        for first, second in zip(self.conditional_logits(low), self.conditional_logits(high), strict=True):
            torch.testing.assert_close(first, second, atol=1e-5, rtol=1e-5)

    def test_million_fixture_embedding_gradient_and_distinct_rows(self):
        obs = self.capital_observation(10000.)
        emb = obs.embeddings.clone().requires_grad_()
        obs = replace(obs, embeddings=emb)
        self.actor._validate(obs)
        rows, context = self.actor._features(obs)
        state = self.actor.gru(context, context.new_zeros(128))
        logp = torch.log_softmax(self.actor.branch_head(state), dim=0)[0]
        gradient, = torch.autograd.grad(logp, emb)
        self.assertTrue(torch.isfinite(gradient).all())
        self.assertGreater(float(gradient.norm()), 0.)
        self.assertGreater(float((rows - rows[0]).abs().max().detach()), 0.)

    def test_signed_inventory_features_and_raw_keep_budget_scaling(self):
        obs = observation(2, 2)
        inventory = torch.tensor([[2., 1., 1., 20., 8., 5., .5],
                                  [4., 2., 2., 80., 25., -7., -1.]])
        low = replace(obs, inventory=inventory, reference_mark=torch.tensor([10., 20.]),
                      nav=200., available_cash=100.)
        self.actor._validate(low)
        expected = torch.tensor([[.1, .05, .05, .1, -.2, .025, .025],
                                 [.4, .2, .2, .4, .25, -.035, -.1]])
        torch.testing.assert_close(self.actor._inventory_features(low), expected, atol=1e-6, rtol=1e-5)
        large_inventory = inventory.clone()
        large_inventory[:, [0, 1, 2, 3, 5, 6]] *= 10000.
        high = replace(low, inventory=large_inventory, nav=2e6, available_cash=1e6)
        self.actor._validate(high)
        torch.testing.assert_close(self.actor._inventory_features(high), expected, atol=1e-6, rtol=1e-5)
        for first, second in zip(self.conditional_logits(low), self.conditional_logits(high), strict=True):
            torch.testing.assert_close(first, second, atol=1e-5, rtol=1e-5)
        with torch.no_grad():
            for head, bias in ((self.actor.keep_head, 30.), (self.actor.end_keep_head, -30.)):
                head.weight.zero_()
                head.bias.fill_(bias)
            self.actor.branch_head.weight.zero_()
            self.actor.branch_head.bias.copy_(torch.tensor([-30., 30.]))
        for state, scale in ((low, 1.), (high, 10000.)):
            original = state.inventory.clone()
            intent, trace = self.actor.sample(state, generator=torch.Generator().manual_seed(3))
            self.actor.evaluate_actions(state, trace)
            decoded = self.actor.decode(state)
            for action in (intent, decoded):
                self.assertEqual(dict(action.keep), {'C00': 2. * scale, 'C01': 4. * scale})
                self.assertEqual(action.allocatable_nav, 100. * scale)
                self.assertEqual(action.residual_cash, 100. * scale)
            self.assertTrue(torch.equal(state.inventory, original))

    def test_account_units_scale_amounts_only(self):
        low = replace(self.capital_observation(1.), account=torch.tensor([50., .25]),
                      account_fields=('reserved_amount', 'risk_fraction'), account_units=('amount', 'dimensionless'))
        high = self.capital_observation(10000.)
        high = replace(high, embeddings=low.embeddings.clone(), account=torch.tensor([500000., .25]),
                       account_fields=low.account_fields, account_units=low.account_units)
        self.actor._validate(low)
        self.actor._validate(high)
        for first, second in zip(self.conditional_logits(low), self.conditional_logits(high), strict=True):
            torch.testing.assert_close(first, second, atol=1e-5, rtol=1e-5)
        changed = replace(low, account=torch.tensor([50., .5]))
        self.assertFalse(torch.allclose(self.conditional_logits(low)[1], self.conditional_logits(changed)[1]))

    def test_empty_missing_marks_and_unheld_cost_feature(self):
        for missing in (0., float('nan')):
            obs = replace(observation(3), reference_mark=torch.full((3,), missing),
                          reference_mark_known=torch.zeros(3, dtype=torch.bool))
            self.actor._validate(obs)
            self.assertTrue(torch.equal(self.actor._inventory_features(obs), torch.zeros(3, 7)))
            _, trace = self.actor.sample(obs, generator=torch.Generator().manual_seed(3))
            self.actor.evaluate_actions(obs, trace)
            self.actor.decode(obs)
        obs = observation(1)
        inventory = obs.inventory.clone()
        inventory[0, 4] = 999999.
        obs = replace(obs, inventory=inventory)
        self.actor._validate(obs)
        self.assertEqual(float(self.actor._inventory_features(obs)[0, 4]), 0.)
        empty = observation(0)
        self.actor._validate(empty)
        self.assertEqual(self.actor._inventory_features(empty).shape, (0, 7))

    def test_bad_units_marks_and_account_contract_rejected(self):
        obs = observation(1, 1)
        cases = [replace(obs, unit_schema='unknown'),
                 replace(obs, account_units=('amount', 'unknown')),
                 replace(obs, account_units=('dimensionless',)),
                 replace(obs, account_fields=('same', 'same')),
                 replace(obs, reference_mark=torch.tensor([0.])),
                 replace(obs, reference_mark=torch.tensor([-1.])),
                 replace(obs, reference_mark=torch.tensor([float('nan')])),
                 replace(obs, reference_mark=torch.tensor([float('inf')])),
                 replace(obs, reference_mark=torch.tensor([20.])),
                 replace(obs, reference_mark=torch.tensor([0.]), reference_mark_known=torch.tensor([False]))]
        pending = observation(1)
        inventory = pending.inventory.clone()
        inventory[0, 6] = -2.
        cases.append(replace(pending, inventory=inventory, reference_mark=torch.tensor([0.]),
                             reference_mark_known=torch.tensor([False])))
        for bad in cases:
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    self.actor.decode(bad)

    def test_new_metadata_is_part_of_replay_identity(self):
        obs = observation(2)
        _, trace = self.actor.sample(obs, generator=torch.Generator().manual_seed(3))
        for changed in (replace(obs, reference_mark=torch.full((2,), 20.)),
                        replace(obs, reference_mark=torch.zeros(2), reference_mark_known=torch.zeros(2, dtype=torch.bool)),
                        replace(obs, account_fields=('renamed', 'state_1')),
                        replace(obs, account_units=('amount', 'dimensionless'))):
            self.actor._validate(changed)
            with self.assertRaisesRegex(ValueError, 'identity'):
                self.actor.evaluate_actions(changed, trace)


class TestEncoderPolicy(unittest.TestCase):
    def test_ab_replay_gradients_and_frozen_buffers(self):
        torch.manual_seed(42)
        cfg = ModelConfig(featurenum=80, seq_len=60, num_classes=52, d_model=16,
                          nhead=4, num_encoder_layers=1, cnn_out_channels=16,
                          cnn_kernel_sizes=[1, 3, 5], gate_head=True)
        encoder = CNNTransformer(cfg)
        actor = PortfolioActor(16, 7, 2)
        with torch.no_grad():
            actor.branch_head.bias.copy_(torch.tensor([-30., 30.]))
            actor.selection_head.bias.fill_(10.)
            actor.stop_head.bias.fill_(-10.)
        a = EncoderPolicy(encoder, actor, arm='A')
        b = EncoderPolicy(deepcopy(encoder), deepcopy(actor), arm='B')
        raw = observation(3)
        obs = replace(raw, embeddings=torch.randn(3, 16))
        windows = torch.randn(3, 80, 60)
        frozen = {k: v.clone() for k, v in b.encoder.state_dict().items()}
        buffers = {k: v.clone() for k, v in a.encoder.named_buffers()}
        a.train()
        b.train()
        self.assertTrue(all(not m.training for m in a.modules()))
        self.assertTrue(all(not m.training for m in b.modules()))
        ia, ta = a.sample(windows, obs, generator=torch.Generator().manual_seed(3))
        ib, tb = b.sample(windows, obs, generator=torch.Generator().manual_seed(3))
        self.assertEqual(ta.tokens, tb.tokens)
        self.assertEqual(tuple(c for c, _ in ia.targets), tuple(c for c, _ in ib.targets))
        torch.testing.assert_close(ta.joint, tb.joint, atol=1e-5, rtol=1e-5)
        for policy, trace in ((a, ta), (b, tb)):
            replay = policy.evaluate_actions(windows, obs, trace)
            for actual, saved in zip(replay.per_term, trace.per_term, strict=True):
                torch.testing.assert_close(actual.detach(), saved, atol=1e-5, rtol=1e-5)
            (-replay.joint * 1.25).backward()
            grads = [p.grad for p in policy.actor.parameters() if p.grad is not None]
            self.assertTrue(grads and all(torch.isfinite(g).all() for g in grads))
            self.assertTrue(any(g.abs().sum() > 0 for g in grads))
        backbone_grads = [p.grad for p in a.encoder.parameters() if p.requires_grad]
        self.assertTrue(any(g is not None and g.abs().sum() > 0 for g in backbone_grads))
        self.assertTrue(all(g is None or torch.isfinite(g).all() for g in backbone_grads))
        for name, p in a.encoder.named_parameters():
            if name.startswith(('fc_cls.', 'fc_reg.', 'fc_gate.')):
                self.assertIsNone(p.grad)
        self.assertTrue(all(p.grad is None for p in b.encoder.parameters()))
        for key, value in b.encoder.state_dict().items():
            self.assertTrue(torch.equal(value, frozen[key]), key)
        for key, value in a.encoder.named_buffers():
            self.assertTrue(torch.equal(value, buffers[key]), key)


if __name__ == '__main__':
    unittest.main()
