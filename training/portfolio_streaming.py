"""Opt-in referenced MC with current-parameter latent leaves and chunk encoder VJP."""
import math
from collections.abc import Mapping
from dataclasses import dataclass
from hashlib import sha256
from types import MappingProxyType
from typing import cast

import torch

from models.portfolio_policy import ActionTrace, Observation, RawIntent
from training.portfolio_references import ObservationState, WindowReference
from training.portfolio_trajectory import SamplingStamp
from training.portfolio_updater import (
    CollectionBatch,
    LearningRecord,
    MonteCarloUpdater,
    _critic_features,
    _owned,
    _runtime_check,
    content_identity,
    module_identity,
)

STREAM_VERSION = 'referenced_f80_fixed_chunk_nograd_latent_vjp_v1'


@dataclass(frozen=True)
class ReferencedDecision:
    stamp: SamplingStamp
    source: WindowReference
    state: ObservationState
    raw: RawIntent
    trace: ActionTrace
    baseline: float
    critic_features: torch.Tensor
    window_digest: str
    rng_before: torch.Tensor
    rng_after: torch.Tensor

    @property
    def identity(self):
        return content_identity(self.stamp, self.source.identity, self.state.identity, self.raw, self.trace,
                                self.baseline, self.critic_features, self.window_digest, self.rng_before, self.rng_after)


@dataclass(frozen=True)
class EpisodeRegistration:
    source: object
    dates: tuple[str, ...]
    terminal_date: str
    initial_nav: float


@dataclass(frozen=True)
class ReferencedEpisode:
    records: tuple[ReferencedDecision, ...]
    rewards: tuple[float, ...]
    initial_reward: float
    final_nav: float

    @property
    def identity(self):
        return content_identity(tuple(r.identity for r in self.records), self.rewards, self.initial_reward, self.final_nav)


class ReferencedBatch(CollectionBatch):
    def __init__(self, updater: 'StreamingUpdater', batch_id):
        super().__init__(updater, batch_id)
        self._registrations: dict[str, EpisodeRegistration] = {}
        self._ref_records: dict[tuple[str, int], ReferencedDecision] = {}
        self._ref_record_seals: dict[tuple[str, int], str] = {}
        self._ref_episodes: dict[str, ReferencedEpisode] = {}
        self._ref_episode_seals: dict[str, str] = {}
        self._validated: str | None = None

    @property
    def owner(self) -> 'StreamingUpdater':
        return cast('StreamingUpdater', self._updater)

    @property
    def registrations(self) -> Mapping[str, EpisodeRegistration]:
        return MappingProxyType(self._registrations)

    @property
    def records(self) -> Mapping[tuple[str, int], ReferencedDecision]:
        return MappingProxyType(self._ref_records)

    @property
    def episodes(self) -> Mapping[str, ReferencedEpisode]:
        return MappingProxyType(self._ref_episodes)

    @property
    def episode_ids(self):
        return tuple(self.episodes)

    def register_episode(self, name, store, dates, terminal_date, initial_nav):
        self._check()
        if (self.phase != 'collecting' or name in self.registrations or len(self.registrations) >= 4
                or not name or type(dates) is not tuple or not dates or dates != tuple(sorted(set(dates)))
                or len(dates) > self.owner.max_decisions or dates[-1] >= terminal_date
                or dates[0] < store.spec.start_date or terminal_date != store.spec.end_date
                or not math.isfinite(initial_nav) or initial_nav <= 0):
            raise ValueError('Explicit complete episode schedule and terminal main close required')
        self._registrations[name] = EpisodeRegistration(store, dates, terminal_date, initial_nav)

    def sample(self, *args, **kwargs):
        raise ValueError('Referenced batches require sample_referenced, never tensor adoption')

    def sample_referenced(self, key, source: WindowReference, observation: Observation, *, generator):
        self._check()
        name, ordinal = key
        registration = self.registrations.get(name)
        previous = [record for (episode, _), record in self.records.items() if episode == name]
        if (self.phase != 'collecting' or len(self.registrations) != 4 or registration is None
                or name in self.episodes or ordinal != len(previous) or ordinal >= len(registration.dates)
                or source.store is not registration.source or source.cutoff != registration.dates[ordinal]
                or source.codes != observation.codes):
            raise ValueError('Unregistered, reordered or mismatched reference decision')
        slot = tuple(self.registrations).index(name)
        seed = self.owner.seed + 4 * self.owner._updates + slot
        if not isinstance(generator, torch.Generator) or generator.device != self.owner.device:
            raise ValueError('Sampling generator must match the bound owner device')
        before = generator.get_state().clone()
        seeded = torch.Generator() if self.owner.device.type == 'cpu' else torch.Generator(device=self.owner.device)
        expected = previous[-1].rng_after if previous else seeded.manual_seed(seed).get_state()
        if generator.initial_seed() != seed or not torch.equal(before, expected):
            raise ValueError('Paired RNG stream changed')
        self.owner.policy.actor._validate(observation)
        state = ObservationState.capture(observation)
        with torch.no_grad():
            latent, digest = self.owner.encode_reference(source)
            encoded = state.materialize(latent)
            features = _critic_features(self.owner.policy, encoded)
            baseline = float(self._old_critic(features)) if self._baseline_ready else 0.
            raw, trace = self.owner.policy.actor.sample(encoded, generator=generator)
        self._check()
        if not math.isfinite(baseline):
            raise ValueError('Nonfinite old baseline')
        after = generator.get_state().clone()
        token_parts = (self.collection_id, name, ordinal, source.identity, state.identity,
                       digest, trace, baseline, features, before, after)
        token = content_identity(*token_parts) if self.owner.device.type == 'cpu' else content_identity(
            *token_parts, str(generator.device))
        stamp = SamplingStamp(self.batch_id, self.collection_id, name, ordinal, token)
        record = ReferencedDecision(stamp, source, state, raw, _owned(trace), baseline, features,
                                    digest, before, after)
        self._ref_records[key] = record
        self._ref_record_seals[key] = record.identity
        return raw, trace, stamp

    def finish_referenced(self, name, final_nav, terminal_date):
        self._check()
        registration = self.registrations[name]
        records = tuple(r for (episode, _), r in self.records.items() if episode == name)
        if (name in self.episodes or len(records) != len(registration.dates)
                or terminal_date != registration.terminal_date or not math.isfinite(final_nav) or final_nav <= 0):
            raise ValueError('Incomplete episode or wrong authoritative terminal close')
        if any(r.identity != self._ref_record_seals[(name, i)] for i, r in enumerate(records)):
            raise ValueError('Changed referenced record')
        navs = tuple(r.state.nav for r in records) + (final_nav,)
        rewards = tuple(math.log(b / a) for a, b in zip(navs[:-1], navs[1:], strict=True))
        initial = math.log(navs[0] / registration.initial_nav)
        if not math.isclose(initial + sum(rewards), math.log(final_nav / registration.initial_nav), abs_tol=1e-10, rel_tol=1e-10):
            raise ValueError('Log NAV reconciliation failed')
        episode = ReferencedEpisode(records, rewards, initial, final_nav)
        self._ref_episodes[name] = episode
        self._ref_episode_seals[name] = episode.identity
        if len(self.episodes) == 4:
            self.phase = 'ready'
        return episode

    def referenced_steps(self):
        self._check()
        if self.phase != 'ready' or len(self.episodes) != 4:
            raise ValueError('Four complete referenced episodes required')
        steps = []
        for name, episode in self.episodes.items():
            if episode.identity != self._ref_episode_seals[name]:
                raise ValueError('Changed sealed episode')
            total, targets = 0., []
            for reward in reversed(episode.rewards):
                total += reward
                targets.append(total)
            steps.extend(zip(episode.records, reversed(targets), strict=True))
        return tuple(steps)


class StreamingUpdater(MonteCarloUpdater):
    def __init__(self, policy, critic, *, init_identity, seed=42, chunk_windows=2, max_decisions=7,
                 read_only=False, device='cpu'):
        if type(chunk_windows) is not int or chunk_windows < 1 or type(max_decisions) is not int or max_decisions < 1:
            raise ValueError('Explicit positive gather and episode bounds required')
        self.chunk_windows, self.max_decisions = chunk_windows, max_decisions
        self.read_only = read_only
        self.peak_encoder_windows = 0
        self.peak_actor_stocks = 0
        super().__init__(policy, critic, init_identity=init_identity, seed=seed, device=device)

    def _state_id(self):
        return content_identity(super()._state_id(), STREAM_VERSION, self.chunk_windows, self.max_decisions, self.read_only)

    def begin_batch(self, batch_id, *, role='training') -> ReferencedBatch:
        _runtime_check(self.policy, self.critic, self.device)
        if (role != 'training' or not batch_id or batch_id in self._batch_names or self._halted
                or self._active is not None or self._updates >= 2 or self._state_id() != self._expected):
            raise ValueError('New unchanged training owner and bounded update allowance required')
        batch = ReferencedBatch(self, batch_id)
        self._active = batch
        self._batch_names.add(batch_id)
        return batch

    def encode_reference(self, source: WindowReference, *, connected=False):
        pieces = []
        digest = sha256(source.identity.encode())
        with torch.enable_grad() if connected else torch.no_grad():
            for start, windows in source.blocks(self.chunk_windows):
                self.peak_encoder_windows = max(self.peak_encoder_windows, len(windows))
                digest.update(content_identity(start, windows).encode())
                model_windows = windows if self.device.type == 'cpu' else windows.to(self.device)
                pieces.append(self.policy.encoder.encode(model_windows))
                del windows, model_windows
            latent = torch.cat(pieces, dim=0)
        self.peak_actor_stocks = max(self.peak_actor_stocks, len(latent))
        return latent, digest.hexdigest()

    def _require(self, batch: CollectionBatch) -> ReferencedBatch:
        if (not isinstance(batch, ReferencedBatch) or batch._updater is not self
                or self._active is not batch):
            raise ValueError('Foreign or legacy batch cannot enter streaming update')
        batch._check()
        return batch

    def _replay(self, record: ReferencedDecision, *, connected=False, leaf=False, validate=False):
        latent, digest = self.encode_reference(record.source, connected=connected)
        if digest != record.window_digest:
            raise ValueError('Window bytes or source reference changed')
        if validate:
            with torch.no_grad():
                self.policy.actor.evaluate_actions(record.state.materialize(latent), record.trace)
            _runtime_check(self.policy, self.critic, self.device, check_tensors=False)
        if leaf:
            latent = latent.detach().requires_grad_(self.policy.arm == 'A')
        replay = self.policy.actor.evaluate_actions(record.state.materialize(latent), record.trace)
        return latent, replay

    def preflight(self, batch: CollectionBatch) -> tuple[tuple[LearningRecord, float], ...]:
        referenced = self._require(batch)
        steps = referenced.referenced_steps()
        with torch.no_grad():
            for record, _target in steps:
                self._replay(record)
        referenced._check()
        referenced._validated = content_identity(referenced.collection_id, tuple((r.identity, g) for r, g in steps))
        return steps

    def accumulate_actor(self, batch: CollectionBatch) -> tuple[float, bool]:
        referenced = self._require(batch)
        steps = referenced.referenced_steps()
        validation = content_identity(referenced.collection_id, tuple((r.identity, g) for r, g in steps))
        if referenced._validated != validation:
            self.preflight(referenced)
        return self._accumulate_steps(referenced, steps)

    def _accumulate_steps(self, referenced: ReferencedBatch, steps, *, validate=False) -> tuple[float, bool]:
        self.actor_optimizer.zero_grad(set_to_none=True)
        total_loss = 0.
        for record, target in steps:
            latent, replay = self._replay(record, leaf=True, validate=validate)
            loss = -replay.joint * (target - record.baseline) / 4
            if not torch.isfinite(loss):
                raise ValueError('Nonfinite streaming actor loss')
            total_loss += float(loss.detach())
            if loss.requires_grad:
                loss.backward()
            del replay, loss
            if self.policy.arm == 'A' and latent.grad is not None:
                direction = latent.grad.detach()
                for start, windows in record.source.blocks(self.chunk_windows):
                    model_windows = windows if self.device.type == 'cpu' else windows.to(self.device)
                    if validate:
                        # Actor or previous encoder chunk hooks can change mode before this forward.
                        _runtime_check(self.policy, self.critic, self.device, check_tensors=False)
                    output = self.policy.encoder.encode(model_windows)
                    if not torch.equal(output.detach(), latent.detach()[start:start + len(windows)]):
                        raise ValueError('No-grad/grad encoder bytes differ; no straight-through or relaxed hash allowed')
                    output.backward(direction[start:start + len(windows)])
                    del output, windows, model_windows
                del direction
            if validate:
                # The final chunk or a backward hook can change mode before the next decision.
                _runtime_check(self.policy, self.critic, self.device, check_tensors=False)
            del latent
        referenced._check()
        parameters = [p for group in self.actor_optimizer.param_groups for p in group['params']]
        if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in parameters):
            raise ValueError('Nonfinite accumulated VJP gradient')
        return total_loss, any(p.grad is not None for p in parameters)

    def _prepare_update(self, batch: CollectionBatch):
        referenced = self._require(batch)
        steps = referenced.referenced_steps()
        validation = content_identity(referenced.collection_id, tuple((r.identity, g) for r, g in steps))
        policy_before, critic_before = module_identity(self.policy), module_identity(self.critic)
        parameters = [p for group in self.actor_optimizer.param_groups for p in group['params']]
        # Accumulate into fresh buffers so any precommit failure can restore the original gradients.
        saved_grads = [p.grad for p in parameters]
        prepared = False
        try:
            actor_loss, any_path = self._accumulate_steps(referenced, steps, validate=True)
            norm, clipped = self._clip_actor(referenced, any_path)
            result = steps, policy_before, critic_before, actor_loss, any_path, norm, clipped
            referenced._validated = validation
            prepared = True
        finally:
            if not prepared:
                for parameter, grad in zip(parameters, saved_grads, strict=True):
                    parameter.grad = grad
        return result

    def connected_loss(self, batch: CollectionBatch, *, max_oracle_stocks=32, max_oracle_decisions=32):
        """Tiny complete-connected-graph oracle, using original sealed traces unchanged."""
        referenced = self._require(batch)
        self.preflight(referenced)
        steps = referenced.referenced_steps()
        if len(steps) > max_oracle_decisions or any(len(r.source.codes) > max_oracle_stocks for r, _ in steps):
            raise ValueError('Connected graph reference is restricted to explicitly tiny oracles')
        losses = []
        for record, target in steps:
            _latent, replay = self._replay(record, connected=True)
            losses.append(-replay.joint * (target - record.baseline) / 4)
        referenced._check()
        return torch.stack(losses).sum()

    def _fit_critic(self, steps: tuple[tuple[LearningRecord, float], ...]) -> float:
        self.critic_optimizer.zero_grad(set_to_none=True)
        total = 0.
        for record, target in steps:
            loss = (self.critic(record.critic_features.detach()) - target).square() / 4
            if not torch.isfinite(loss) or not loss.requires_grad:
                raise ValueError('Invalid streaming critic loss')
            total += float(loss.detach())
            loss.backward()
        if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in self.critic.parameters()):
            raise ValueError('Nonfinite streaming critic gradient')
        self._assert_bindings()
        self.critic_optimizer.step()
        return total

    def update(self, batch: CollectionBatch):
        if self.read_only:
            raise ValueError('Read-only paired control/evaluation owner cannot update')
        return super().update(batch)
