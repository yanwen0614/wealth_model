"""LEARN_VJP_0001 owned synthetic account/gradient experiment; no real E1 execution."""
import argparse
import json
import math
import os
from copy import deepcopy
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import pandas as pd
import torch
from backtest_core.contracts.config import CostConfig
from backtest_core.testing.synthetic import SyntheticMarketProvider, make_bar

from backtest.cnn_adapter.portfolio_pilot import ObservationPoint
from backtest.cnn_adapter.portfolio_streaming import ReferencedPilot, ReferencedPoint, run_referenced_synthetic
from backtest.cnn_adapter.quantity_rules import QuantityRule
from data.portfolio_episode_inputs import EpisodeRowStore, EpisodeSpec, ProjectionIdentity, freeze_episode_rows
from data.schema import APPROVED_RAW_FEATURES
from models.cnn_transformer.config import ModelConfig
from models.cnn_transformer.model import CNNTransformer
from models.portfolio_policy import EncoderPolicy, PortfolioActor
from training.portfolio_references import WindowReference
from training.portfolio_streaming import StreamingUpdater
from training.portfolio_updater import ValueCritic, content_identity, module_identity

LENGTHS = (4, 5, 6, 7)
CODES = ('SYN_A.SZ', 'SYN_B.SH', 'SYN_C.SH')
TOLERANCE = 1e-5


@dataclass(frozen=True)
class OwnedCase:
    store: EpisodeRowStore
    market: SyntheticMarketProvider
    calendar: tuple[date, ...]
    dates: tuple[date, ...]
    capital: float


def owned_cases(nonce='LEARN_VJP_0001'):
    cases = []
    for index, length in enumerate(LENGTHS):
        start = date(2021, 1, 4) + timedelta(days=100 * index)
        calendar = tuple(start + timedelta(days=i) for i in range(length + 1))
        rows, bars = [], []
        for ci, code in enumerate(CODES):
            for offset in range(-59, length + 1):
                day = start + timedelta(days=offset)
                price = (10. + ci) * (1.8 - .15 * ci) ** max(offset, 0)
                row: dict[str, Any] = {name: .01 * (ci + 1) for name in APPROVED_RAW_FEATURES}
                for name in ('open', 'high', 'low', 'close'):
                    row[name] = price
                row.update(code=code, kline_time=pd.Timestamp(day), is_trading=True,
                           _source_row=len(rows), _transform_context=day < start, volume=1e6)
                rows.append(row)
                if offset >= 0:
                    bars.append(make_bar(code, day, price))
        frame = pd.DataFrame(rows)
        projection = ProjectionIdentity(f'synthetic://{nonce}/{index}', content_identity(nonce, index),
                                        len(frame), 'complete_trading_cross_section')
        store = freeze_episode_rows(frame, projection, EpisodeSpec(f'{nonce}-{index}',
            start.isoformat(), calendar[-1].isoformat()))
        cases.append(OwnedCase(store, SyntheticMarketProvider(bars), calendar, calendar[:-1], 100000.))
    return tuple(cases)


def fresh_policy(seed=42):
    torch.manual_seed(seed)
    config = ModelConfig(featurenum=80, seq_len=60, num_classes=52, d_model=8, nhead=2,
                         num_encoder_layers=1, cnn_out_channels=8, cnn_kernel_sizes=[1], gate_head=True)
    return EncoderPolicy(CNNTransformer(config), PortfolioActor(8, 7, 2), arm='A'), ValueCritic(8, 2)


def make_owner(policy, critic, arm, *, chunk=2, read_only=False, init_identity='LEARN_VJP_0001-fresh-common-seed42'):
    cloned = EncoderPolicy(deepcopy(policy.encoder), deepcopy(policy.actor), arm=arm)
    return StreamingUpdater(cloned, deepcopy(critic), init_identity=init_identity,
                             chunk_windows=chunk, max_decisions=7, read_only=read_only)


def collect_owned(owner, cases, arm, *, case_id='collection'):
    batch = owner.begin_batch(f'{case_id}-{arm}')
    names = tuple(f'{case_id}-{arm}-{i}' for i in range(4))
    for name, case in zip(names, cases, strict=True):
        batch.register_episode(name, case.store, tuple(d.isoformat() for d in case.dates),
                               case.calendar[-1].isoformat(), case.capital)
    results = []
    for index, (name, case) in enumerate(zip(names, cases, strict=True)):
        def inputs(snapshot, _case=case):
            daily = _case.store.day_refs(snapshot.trading_date.isoformat(), CODES)
            if daily.issues or daily.candidates != CODES:
                raise ValueError('Owned complete fixture unexpectedly lacks a candidate window')
            source = WindowReference(_case.store, daily.refs)
            bars = {code: _case.market.get_bar(code, snapshot.trading_date) for code in CODES}
            point = ObservationPoint(snapshot.run_id, snapshot.decision_ordinal, snapshot.info_cutoff,
                CODES, CODES, snapshot.info_cutoff, bars, {code: snapshot.info_cutoff for code in CODES},
                tuple(True for _ in CODES))
            return ReferencedPoint(source, point)

        def quantity(day, code, _case=case):
            return QuantityRule(100, 100, 1000000, 'owned-fixed-grid', _case.calendar[0], _case.calendar[-1])

        costs = CostConfig(commission_rate=.0003, min_commission=5., stamp_tax_rate=.001, transfer_fee_rate=.00001)
        pilot = ReferencedPilot(batch, name, inputs,
            generator=torch.Generator().manual_seed(owner.seed + 4 * owner._updates + index),
            quantity_resolver=quantity,
            prospective_execution_date=lambda day, _case=case: _case.calendar[_case.calendar.index(day) + 1],
            cost_resolver=lambda day, code, _costs=costs: _costs)
        result, episode = run_referenced_synthetic(pilot, case.market, case.calendar, case.dates, case.calendar[-1])
        results.append({'episode_id': name, 'decisions': len(episode.records), 'final_nav': episode.final_nav,
            'total_return': episode.final_nav / case.capital - 1, 'initial_reward': episode.initial_reward,
            'action_reward': sum(episode.rewards), 'peak_occupancy': pilot.peak_union,
            'actual_orders': len(result.order_results), 'projections': pilot.projections,
            'raw_actions': pilot.raw_actions, 'fills': pilot.fills, 'actual_fees': pilot.actual_fees})
    return batch, results


def connected_oracle(owner, batch):
    """Independent connected graph over the same sealed draws, no reference optimizer step."""
    batch._check()
    terms, ordered = [], []
    for episode in batch.episodes.values():
        for record in episode.records:
            target = math.log(episode.final_nav / record.state.nav)
            pieces = [owner.policy.encoder.encode(windows) for _start, windows in record.source.blocks(owner.chunk_windows)]
            embeddings = torch.cat(pieces, dim=0)
            replay = owner.policy.actor.evaluate_actions(record.state.materialize(embeddings), record.trace)
            terms.append(-replay.joint * (target - record.baseline) / 4)
            ordered.append((record, target))
    loss = torch.stack(terms).sum()
    parameters = [p for group in owner.actor_optimizer.param_groups for p in group['params']]
    gradients = torch.autograd.grad(loss, parameters, allow_unused=True)
    norm = math.sqrt(sum(float(g.detach().double().square().sum()) for g in gradients if g is not None))
    values = {id(p): p.detach().clone() for p in parameters}
    total_loss = float(loss.detach())
    del loss, terms
    actual_loss, has_path = owner.accumulate_actor(batch)
    if not has_path or abs(actual_loss - total_loss) > TOLERANCE:
        raise AssertionError('Connected and streaming objective/gradient path differ')
    maximum = 0.
    for parameter, expected in zip(parameters, gradients, strict=True):
        actual = parameter.grad
        if (actual is None) != (expected is None):
            raise AssertionError('Zero and absent policy gradients differ')
        if expected is not None:
            maximum = max(maximum, float((actual - expected).abs().max()))
            torch.testing.assert_close(actual, expected, atol=TOLERANCE, rtol=TOLERANCE)
    # Match the standard global clip's FP32 norm and epsilon, not per-group clipping.
    float_norm = torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(g.detach())
                                                     for g in gradients if g is not None]))
    scale = min(1., float(1. / (float_norm + 1e-6)))
    expected_actor = {}
    cursor = 0
    for group in owner.actor_optimizer.param_groups:
        for parameter in group['params']:
            gradient = gradients[cursor]
            expected = values[id(parameter)]
            if gradient is not None:
                clipped = gradient.detach() * scale
                expected = expected - group['lr'] * clipped / (clipped.abs() + group['eps'])
            expected_actor[id(parameter)] = expected
            cursor += 1
    features = torch.stack([r.critic_features.detach() for r, _ in ordered])
    targets = features.new_tensor([g for _, g in ordered])
    critic_loss = (owner.critic(features) - targets).square().sum() / 4
    critic_parameters = list(owner.critic.parameters())
    critic_gradients = torch.autograd.grad(critic_loss, critic_parameters)
    expected_critic = {id(p): p.detach() - 3e-4 * g.detach() / (g.detach().abs() + 1e-8)
                       for p, g in zip(critic_parameters, critic_gradients, strict=True)}
    return {'loss': total_loss, 'grad_norm': norm, 'clip_scale': scale, 'max_gradient_error': maximum,
            'critic_loss': float(critic_loss.detach())}, expected_actor, expected_critic


def branch_logprob(owner, record):
    with torch.no_grad():
        latent, _digest = owner.encode_reference(record.source)
        _rows, context = owner.policy.actor._features(record.state.materialize(latent))
        state = owner.policy.actor.gru(context, context.new_zeros(128))
        logits = owner.policy.actor.branch_head(state)
        return float(torch.log_softmax(logits, 0)[0 if record.raw.branch == 'NO_NEW_ORDER' else 1])


class StepBudget:
    def __init__(self, path, maximum=8):
        self.path, self.maximum = Path(path), maximum

    def events(self):
        if not self.path.exists():
            return []
        return [json.loads(line) for line in self.path.read_text().splitlines()]

    def append(self, event):
        with self.path.open('a', encoding='utf-8') as output:
            output.write(json.dumps(event, sort_keys=True) + '\n')

    def wrap(self, optimizer, role):
        original = optimizer.step

        def step(*args, **kwargs):
            attempt = sum(e['event'] == 'attempt' for e in self.events())
            if attempt >= self.maximum:
                raise RuntimeError('Author real optimizer mutation budget exhausted')
            self.append({'event': 'attempt', 'role': role, 'ordinal': attempt + 1})
            try:
                result = original(*args, **kwargs)
            except Exception as exc:  # noqa: BLE001
                self.append({'event': 'failed', 'role': role, 'error': repr(exc)})
                raise
            self.append({'event': 'completed', 'role': role, 'ordinal': attempt + 1})
            return result

        optimizer.step = step


def apply_checked(owner, batch, budget, role):
    oracle, expected_actor, expected_critic = connected_oracle(owner, batch)
    original_fit = owner._fit_critic
    cached = tuple((r.stamp.token, content_identity(r.critic_features)) for r, _ in batch.referenced_steps())

    def fit(steps):
        current = tuple((r.stamp.token, content_identity(r.critic_features)) for r, _ in steps)
        if current != cached or any(r.critic_features.requires_grad for r, _ in steps):
            raise AssertionError('Critic did not use cached pre-action detached features')
        before = [None if p.grad is None else p.grad.clone() for p in owner.policy.parameters()]
        value = original_fit(steps)
        for saved, parameter in zip(before, owner.policy.parameters(), strict=True):
            if (saved is None) != (parameter.grad is None) or saved is not None and not torch.equal(saved, parameter.grad):
                raise AssertionError('Critic fit changed policy gradients')
        return value

    owner._fit_critic = fit
    budget.wrap(owner.actor_optimizer, role + ':actor')
    budget.wrap(owner.critic_optimizer, role + ':critic')
    first = batch.referenced_steps()[0][0]
    before_probability = branch_logprob(owner, first)
    encoder = {n: v.clone() for n, v in owner.policy.encoder.state_dict().items()}
    receipt = owner.update(batch)
    actor_error = max(float((p.detach() - expected_actor[id(p)]).abs().max())
                      for group in owner.actor_optimizer.param_groups for p in group['params'])
    critic_error = max(float((p.detach() - expected_critic[id(p)]).abs().max()) for p in owner.critic.parameters())
    if max(actor_error, critic_error) > TOLERANCE or abs(receipt.critic_loss - oracle['critic_loss']) > TOLERANCE:
        raise AssertionError('Actual Adam or critic result differs from independent oracle')
    for name, value in owner.policy.encoder.state_dict().items():
        frozen = owner.policy.arm == 'B' or name.startswith(('fc_cls.', 'fc_reg.', 'fc_gate.'))
        frozen = frozen or name in dict(owner.policy.encoder.named_buffers())
        if frozen and not torch.equal(value, encoder[name]):
            raise AssertionError('Frozen prediction heads, encoder or buffers changed')
    return {'oracle': oracle, 'actor_Adam_max_error': actor_error, 'critic_Adam_max_error': critic_error,
            'actor_loss': receipt.actor_loss, 'gradient_norm': receipt.grad_norm, 'clipped_norm': receipt.clipped_grad_norm,
            'status': receipt.status, 'actor_steps': receipt.actor_steps, 'critic_steps': receipt.critic_steps,
            'raw_branch_logprob_delta': branch_logprob(owner, first) - before_probability}


def momentum_boundary(budget):
    zero, absent = torch.nn.Parameter(torch.tensor([1.])), torch.nn.Parameter(torch.tensor([2.]))
    optimizer = torch.optim.Adam([zero, absent], lr=1e-4, weight_decay=0.)
    for parameter in (zero, absent):
        optimizer.state[parameter] = {'step': torch.tensor(1.), 'exp_avg': torch.tensor([.2]), 'exp_avg_sq': torch.tensor([.3])}
    zero.grad, absent.grad = torch.zeros_like(zero), None
    expected = 1. - 1e-4 * (.18 / (1 - .9 ** 2)) / (math.sqrt(.2997 / (1 - .999 ** 2)) + 1e-8)
    budget.wrap(optimizer, 'boundary:zero-versus-None-momentum')
    optimizer.step()
    if abs(float(zero.detach()) - expected) > 1e-7 or float(absent.detach()) != 2.:
        raise AssertionError('Zero/None Adam momentum semantics differ')
    return {'zero_after': float(zero.detach()), 'none_after': float(absent.detach()), 'expected': expected}


def run_experiment(out: Path):
    out.parent.mkdir(parents=True, exist_ok=True)
    claim = out.with_suffix('.claim')
    descriptor = os.open(claim, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    os.close(descriptor)
    policy, critic = fresh_policy()
    cases = owned_cases('LEARN_VJP_0001')
    budget = StepBudget(out.with_suffix('.steps.jsonl'))
    owners = {'A': make_owner(policy, critic, 'A'), 'B': make_owner(policy, critic, 'B'),
              'C': make_owner(policy, critic, 'A', read_only=True)}
    results = {}
    for arm, owner in owners.items():
        batch, collection = collect_owned(owner, cases, arm)
        before = module_identity(owner.policy)
        update = apply_checked(owner, batch, budget, arm) if arm != 'C' else {'status': 'zero_update', 'actor_steps': 0, 'critic_steps': 0}
        if arm == 'C' and module_identity(owner.policy) != before:
            raise AssertionError('Zero-update control changed')
        evaluation = make_owner(owner.policy, owner.critic, owner.policy.arm, read_only=True,
                                init_identity='post-one-update:' + module_identity(owner.policy))
        _evaluation_batch, post = collect_owned(evaluation, cases, arm, case_id='post_one_update')
        results[arm] = {'collection': collection, 'update': update, 'post_one_update': post,
                       'peak_encoder_windows': owner.peak_encoder_windows, 'peak_actor_stocks': owner.peak_actor_stocks}
    results['zero_None_momentum'] = momentum_boundary(budget)
    results['partial_failure'] = 'Inherited no-rollback dispatch covered by no-sampling fault-injection unit; no extra market case'
    differences = {}
    for comparator in ('B', 'C'):
        differences['A-' + comparator] = [a['total_return'] - b['total_return'] for a, b in
            zip(results['A']['post_one_update'], results[comparator]['post_one_update'], strict=True)]
    completed = [e for e in budget.events() if e['event'] == 'completed']
    payload = {'status': 'synthetic_mechanism_only', 'results': results, 'post_return_differences': differences,
               'actual_optimizer_steps': len(completed), 'budget': 8, 'tolerance': TOLERANCE,
               'real_E1': 'NOT_RUN; fixed development card only, no economic PASS claim'}
    out.write_text(json.dumps(payload, indent=2), encoding='utf-8')
    print(json.dumps({'status': payload['status'], 'actual_optimizer_steps': len(completed),
                      'post_return_differences': differences}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    run_experiment(args.out)
