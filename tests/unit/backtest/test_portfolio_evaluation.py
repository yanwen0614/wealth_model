"""Independent fixed-decode public-core cases; no referenced updater dependency.

These tests are authored only. CPU execution requires the main slot release.
"""
import builtins
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path
from unittest import mock

from tests.unit.backtest.test_portfolio_collector import public_fixture


class FixedEvaluationTests(unittest.TestCase):
    def setUp(self):
        import torch

        from models.cnn_transformer.config import ModelConfig
        from models.cnn_transformer.model import CNNTransformer
        from models.portfolio_policy import EncoderPolicy, PortfolioActor

        root = Path(__file__).resolve().parents[3]/'tmp/portfolio_evaluation_fixtures'
        root.mkdir(parents=True, exist_ok=True)
        directory = tempfile.TemporaryDirectory(dir=root)
        self.addCleanup(directory.cleanup)
        self.spec, self.store, self.market = public_fixture(Path(directory.name), main_days=9)[0]
        torch.manual_seed(42)
        self.policy = EncoderPolicy(CNNTransformer(ModelConfig(featurenum=80, seq_len=60,
            cnn_out_channels=4, cnn_kernel_sizes=[1], d_model=4, nhead=1,
            num_encoder_layers=1, dropout_rate=.1)), PortfolioActor(4, 7, 2), arm='A')
        # Large deterministic gaps exercise native orders without choosing by return.
        with torch.no_grad():
            for head, bias in ((self.policy.actor.branch_head, (-40., 40.)),
                               (self.policy.actor.keep_head, (-40.,)),
                               (self.policy.actor.end_keep_head, (40.,)),
                               (self.policy.actor.selection_head, (40.,)),
                               (self.policy.actor.stop_head, (-40.,)),
                               (self.policy.actor.mu_head, (0.,))):
                head.weight.zero_()
                head.bias.copy_(torch.tensor(bias))

    def test_fixed_public_decode_no_rng_batch_or_update_and_eight_decisions(self):
        import torch

        from backtest.cnn_adapter.portfolio_collector import FIXED_DECODE_VERSION, evaluate_bound_episode
        before = {name:value.detach().clone() for name, value in self.policy.state_dict().items()}
        flags = tuple(module.training for module in self.policy.modules())
        rng = torch.get_rng_state().clone()
        original_import = builtins.__import__
        def guarded_import(name, *args, **kwargs):
            if name in ('training.portfolio_streaming', 'training.portfolio_references'):
                raise AssertionError('Fixed evaluation must not depend on the referenced training ABI')
            return original_import(name, *args, **kwargs)
        with mock.patch('builtins.__import__', side_effect=guarded_import), mock.patch.object(
                self.policy.actor, 'sample', side_effect=AssertionError('Random sampling is forbidden')):
            first = evaluate_bound_episode(self.policy, self.store, self.market,
                initial_nav=self.spec.initial_nav, chunk_windows=1)
            second = evaluate_bound_episode(self.policy, self.store, self.market,
                initial_nav=self.spec.initial_nav, chunk_windows=1)
        self.assertEqual(asdict(first), asdict(second))
        self.assertEqual(first.version, FIXED_DECODE_VERSION)
        self.assertEqual(len(first.decisions), 8)
        self.assertEqual(first.execution.final_day, self.market.main_end)
        self.assertLessEqual(first.execution.occupied_peak, 10)
        self.assertTrue(any(decision.orders for decision in first.decisions))
        self.assertFalse(hasattr(first, 'episode'))
        for decision in first.decisions:
            for forbidden in ('stamp', 'trace', 'windows', 'embeddings', 'inputs'):
                self.assertFalse(hasattr(decision, forbidden))
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        self.assertEqual(flags, tuple(module.training for module in self.policy.modules()))
        self.assertTrue(all(torch.equal(before[name], value) for name, value in self.policy.state_dict().items()))
        self.assertTrue(all(parameter.grad is None for parameter in self.policy.parameters()))

    def test_bounded_all_code_latents_match_public_full_encoder_oracle(self):
        import torch

        from backtest.cnn_adapter.portfolio_collector import evaluate_bound_episode
        captured, calls = [], []
        original_forward = self.policy.forward
        original_decode = self.policy.actor.decode
        store_type = type(self.store)
        original_gather = store_type.gather
        def gather(store, refs, max_windows):
            self.assertIs(store, self.store)
            self.assertEqual(max_windows, 1)
            self.assertLessEqual(len(refs), 1)
            return original_gather(store, refs, max_windows)
        def forward(windows, observation):
            self.assertFalse(torch.is_grad_enabled())
            self.assertLessEqual(len(windows), 1)
            calls.append(observation.codes)
            return original_forward(windows, observation)
        def decode(observation):
            self.assertFalse(torch.is_grad_enabled())
            if not captured:
                captured.append(observation)
            return original_decode(observation)
        with mock.patch.object(store_type, 'gather', new=gather), mock.patch.object(
                self.policy, 'forward', side_effect=forward), mock.patch.object(
                self.policy.actor, 'decode', side_effect=decode), mock.patch.object(
                self.policy.encoder.fc_cls, 'forward', side_effect=AssertionError('No prediction heads')):
            result = evaluate_bound_episode(self.policy, self.store, self.market,
                initial_nav=self.spec.initial_nav, chunk_windows=1)
        observation = captured[0]
        self.assertEqual(tuple(code for chunk in calls[:len(observation.codes)] for code in chunk), observation.codes)
        refs = self.store.day_refs(self.market.decision_dates[0].isoformat(), list(observation.codes)).refs
        # Independent two-code synthetic oracle only; production never gathers N windows.
        windows = torch.from_numpy(original_gather(self.store, refs, max_windows=len(refs)))
        with torch.no_grad():
            expected = original_forward(windows, observation).embeddings
        self.assertTrue(torch.allclose(observation.embeddings, expected, rtol=1e-5, atol=1e-6))
        self.assertEqual(result.decisions[0].feature_count, len(observation.codes))
        self.assertTrue(all(not value.requires_grad for value in (observation.embeddings, expected)))

    def test_no_precision_mode_or_chunk_coercion(self):
        import torch

        from backtest.cnn_adapter.portfolio_collector import evaluate_bound_episode
        for size in (0, -1, True):
            with self.assertRaisesRegex(ValueError, 'bounded gather'):
                evaluate_bound_episode(self.policy, self.store, self.market,
                    initial_nav=self.spec.initial_nav, chunk_windows=size)
        self.policy.actor.train()
        with self.assertRaisesRegex(ValueError, 'eval'):
            evaluate_bound_episode(self.policy, self.store, self.market,
                initial_nav=self.spec.initial_nav, chunk_windows=1)
        self.assertTrue(self.policy.actor.training)
        self.policy.eval()
        self.policy.double()
        with self.assertRaisesRegex(ValueError, 'non-FP32'):
            evaluate_bound_episode(self.policy, self.store, self.market,
                initial_nav=self.spec.initial_nav, chunk_windows=1)
        self.assertTrue(all(parameter.dtype == torch.float64 for parameter in self.policy.parameters()))
