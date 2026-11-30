"""One/two synthetic MC batches of four complete, at-most-three-decision episodes.

Collection owns detached inputs and binds state before sampling. This module
does not load initializations, run accounts, or project/price orders.
"""
import hashlib
import math
import re
from copy import deepcopy
from dataclasses import dataclass, fields, is_dataclass, replace
from typing import Protocol, cast

import torch
from torch import nn

from models.portfolio_policy import ActionTrace, EncoderPolicy, Observation, RawIntent
from training.portfolio_trajectory import PortfolioTrajectory, SamplingStamp

COMPUTATION = 'cpu_fp32_eval_autograd_single_stock_block_v1'


def content_identity(*values: object) -> str:
    digest = hashlib.sha256()

    def visit(value):
        if isinstance(value, torch.Tensor):
            tensor = value.detach().cpu().contiguous()
            digest.update(str((tensor.dtype, tuple(tensor.shape), value.device)).encode())
            digest.update(tensor.numpy().tobytes())
        elif is_dataclass(value) and not isinstance(value, type):
            digest.update(type(value).__qualname__.encode())
            for item in fields(value):
                visit((item.name, getattr(value, item.name)))
        elif isinstance(value, dict):
            for key in sorted(value, key=repr):
                visit((key, value[key]))
        elif isinstance(value, (tuple, list)):
            digest.update(type(value).__name__.encode())
            for item in value:
                visit(item)
        else:
            digest.update(repr(value).encode())
        digest.update(b'\0')

    visit(values)
    return digest.hexdigest()


def _owned[T](value: T) -> T:
    if isinstance(value, torch.Tensor):
        return cast(T, value.detach().clone())
    if is_dataclass(value) and not isinstance(value, type):
        return cast(T, replace(value, **{f.name: _owned(getattr(value, f.name)) for f in fields(value)}))
    if isinstance(value, tuple):
        return cast(T, tuple(_owned(v) for v in value))
    return deepcopy(value)


def module_identity(module: nn.Module) -> str:
    return content_identity(tuple((n, p.requires_grad, p) for n, p in module.named_parameters()),
                            tuple((n, b.requires_grad, b) for n, b in module.named_buffers()),
                            tuple((n, type(m).__qualname__, m.training) for n, m in module.named_modules()))


def returns_to_go(rewards: tuple[float, ...]) -> tuple[float, ...]:
    if not 1 <= len(rewards) <= 3 or not all(math.isfinite(r) for r in rewards):
        raise ValueError('One through three finite action-after rewards required')
    result, total = [], 0.
    for reward in reversed(rewards):
        total += reward
        result.append(total)
    return tuple(reversed(result))


class ValueCritic(nn.Module):
    """Independent value baseline on detached pre-action normalized features."""
    def __init__(self, embedding_dim: int, account_dim: int):
        super().__init__()
        self.feature_dim = embedding_dim + account_dim + 6
        self.network = nn.Sequential(nn.Linear(self.feature_dim, 128), nn.Tanh(),
                                     nn.Linear(128, 128), nn.Tanh(), nn.Linear(128, 1))
        self.eval()

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.network(features).squeeze(-1)


@dataclass(frozen=True)
class RecordedDecision:
    stamp: SamplingStamp
    windows: torch.Tensor
    observation: Observation
    raw: RawIntent
    trace: ActionTrace
    baseline: float
    critic_features: torch.Tensor
    rng_before: torch.Tensor
    rng_after: torch.Tensor


class LearningRecord(Protocol):
    @property
    def stamp(self) -> SamplingStamp: ...

    @property
    def baseline(self) -> float: ...

    @property
    def critic_features(self) -> torch.Tensor: ...


@dataclass(frozen=True)
class FrozenEpisode:
    episode_id: str
    records: tuple[RecordedDecision, ...]
    initial_nav: float
    initial_reward: float
    final_nav: float
    rewards: tuple[float, ...]
    next_navs: tuple[float, ...]


@dataclass(frozen=True)
class UpdateReceipt:
    batch_id: str
    collection_id: str
    arm: str
    init_identity: str
    status: str
    episode_ids: tuple[str, ...]
    stamp_ids: tuple[str, ...]
    returns: tuple[float, ...]
    baselines: tuple[float, ...]
    advantages: tuple[float, ...]
    actor_loss: float
    critic_loss: float | None
    grad_norm: float
    clipped_grad_norm: float
    actor_steps: int
    critic_steps: int
    policy_before: str
    policy_after: str
    critic_before: str
    critic_after: str
    optimizer_groups: tuple[tuple[str, float, float], ...]


class PartialUpdateError(RuntimeError):
    def __init__(self, receipt: UpdateReceipt):
        super().__init__(receipt.status)
        self.receipt = receipt


def _critic_features(policy: EncoderPolicy, observation: Observation) -> torch.Tensor:
    policy.actor._validate(observation)
    emb = observation.embeddings
    mean = emb[observation.eligible].mean(0) if observation.eligible.any() else emb.new_zeros(policy.actor.embedding_dim)
    account = torch.stack([v / observation.nav if u == 'amount' else v
                           for v, u in zip(observation.account, observation.account_units, strict=True)])
    budget = emb.new_tensor((1., observation.fixed_value / observation.nav,
                            observation.available_cash / observation.nav, observation.commitments / observation.nav))
    inventory = policy.actor._inventory_features(observation)[:, [3, 5]].sum(0)
    result = torch.cat((mean, account, budget, inventory)).detach().clone()
    if not torch.isfinite(result).all():
        raise ValueError('Nonfinite critic input')
    return result


def execution_device(device: str | torch.device = 'cpu') -> torch.device:
    """Resolve an explicit device without querying availability or changing defaults."""
    requested = str(device)
    if re.fullmatch(r'cpu|cuda:(0|[1-9][0-9]*)', requested) is None:
        raise ValueError('Use cpu or a canonical explicit cuda:N device')
    return torch.device(device)


def _runtime_check(policy: EncoderPolicy, critic: nn.Module, device: str | torch.device = 'cpu',
                   *, check_tensors: bool = True) -> None:
    device = execution_device(device)
    if (not torch.is_grad_enabled() or torch.is_inference_mode_enabled() or torch.is_autocast_enabled('cpu')
            or device.type == 'cuda' and torch.is_autocast_enabled('cuda')):
        message = ('CPU FP32 eval with autograd and no autocast required' if device.type == 'cpu'
                   else 'CUDA FP32 eval with autograd and no autocast required')
        raise ValueError(message)
    for module in (policy, critic):
        if any(m.training for m in module.modules()):
            raise ValueError('All policy/critic modules must remain eval')
        if not check_tensors:
            continue
        for value in (*module.parameters(), *module.buffers()):
            if value.device != device or (value.is_floating_point() and value.dtype != torch.float32):
                message = 'CPU FP32 parameters/buffers required' if device.type == 'cpu' else f'{device} FP32 parameters/buffers required'
                raise ValueError(message)
            if not torch.isfinite(value).all():
                raise ValueError('Nonfinite parameters/buffers')


class CollectionBatch:
    def __init__(self, updater: 'MonteCarloUpdater', batch_id: str):
        self._updater = updater
        self.batch_id = batch_id
        self.collection_id = updater._state_id()
        self._old_critic = deepcopy(updater.critic)
        self._old_critic.requires_grad_(False)
        self._old_critic.zero_grad(set_to_none=True)
        self._old_id = module_identity(self._old_critic)
        self._baseline_ready = updater._updates > 0
        self._records: dict[tuple[str, int], RecordedDecision] = {}
        self._record_ids: dict[tuple[str, int], str] = {}
        self._issued: dict[tuple[str, int], tuple[ActionTrace, SamplingStamp]] = {}
        self._episodes: dict[str, FrozenEpisode] = {}
        self._episode_ids: dict[str, str] = {}
        self.phase = 'collecting'

    @property
    def episode_ids(self) -> tuple[str, ...]:
        return tuple(self._episodes)

    def _check(self) -> None:
        updater = self._updater
        if updater._halted or updater._active is not self or self.phase not in ('collecting', 'ready'):
            raise ValueError('Inactive, consumed or stopped collection batch')
        _runtime_check(updater.policy, updater.critic, updater.device)
        if (updater._state_id() != self.collection_id or module_identity(self._old_critic) != self._old_id
                or self._baseline_ready != (updater._updates > 0)):
            raise ValueError('Collection policy/critic/optimizer/computation identity changed')

    def sample(self, decision_key: tuple[str, int], windows: torch.Tensor, observation: Observation,
               *, generator: torch.Generator) -> tuple[RawIntent, ActionTrace, SamplingStamp]:
        """Use seed + 4*completed_batches + first-seen episode slot; retain stream continuity."""
        self._check()
        if (self.phase != 'collecting' or not isinstance(decision_key, tuple) or len(decision_key) != 2
                or not isinstance(decision_key[0], str) or not decision_key[0]
                or type(decision_key[1]) is not int or decision_key[1] < 0):
            raise ValueError('Named episode and nonnegative ordinal required before sampling')
        episode_id, ordinal = decision_key
        previous = [key[1] for key in self._records if key[0] == episode_id]
        if (episode_id in self._episodes or decision_key in self._records or len(previous) >= 3
                or (previous and ordinal != previous[-1] + 1)
                or len({key[0] for key in self._records} | {episode_id}) > 4):
            raise ValueError('Four distinct episodes, one through three ordered decisions required')
        if windows.device.type != 'cpu' or windows.dtype != torch.float32:
            raise ValueError('Single-block CPU FP32 windows required')
        if not isinstance(generator, torch.Generator):
            raise TypeError('Explicit sampling generator required')
        names = tuple(dict.fromkeys(key[0] for key in self._records))
        slot = names.index(episode_id) if episode_id in names else len(names)
        seed = self._updater.seed + 4 * self._updater._updates + slot
        expected_rng = (self._records[(episode_id, previous[-1])].rng_after if previous
                        else torch.Generator().manual_seed(seed).get_state())
        if generator.initial_seed() != seed or not torch.equal(generator.get_state(), expected_rng):
            raise ValueError('Paired episode RNG seed/continuity mismatch')
        owned_windows, owned_obs = _owned(windows), _owned(observation)
        encoded = self._updater.policy(owned_windows, owned_obs)
        features = _critic_features(self._updater.policy, encoded)
        with torch.no_grad():
            baseline = float(self._old_critic(features)) if self._baseline_ready else 0.
        if not math.isfinite(baseline):
            raise ValueError('Nonfinite old baseline')
        rng_before = generator.get_state().clone()
        raw, trace = self._updater.policy.actor.sample(encoded, generator=generator)
        rng_after = generator.get_state().clone()
        self._check()
        token = content_identity(self.batch_id, self.collection_id, decision_key, owned_windows,
                                 owned_obs, trace, features, baseline, rng_before, rng_after)
        stamp = SamplingStamp(self.batch_id, self.collection_id, episode_id, ordinal, token)
        record = RecordedDecision(stamp, owned_windows, owned_obs, raw, _owned(trace), baseline,
                                  features, rng_before, rng_after)
        self._records[decision_key] = record
        self._record_ids[decision_key] = content_identity(record)
        self._issued[decision_key] = (trace, stamp)
        return raw, trace, stamp

    def finish_episode(self, trajectory: PortfolioTrajectory) -> FrozenEpisode:
        self._check()
        transitions = trajectory.transitions
        if (self.phase != 'collecting' or not 1 <= len(transitions) <= 3 or trajectory.final_nav is None
                or trajectory.initial_reward is None or not math.isfinite(trajectory.initial_nav)
                or trajectory.initial_nav <= 0 or not math.isfinite(trajectory.final_nav) or trajectory.final_nav <= 0):
            raise ValueError('Complete short trajectory required')
        episode_id = transitions[0].binding.run_id
        keys = [(t.binding.run_id, t.binding.decision_ordinal) for t in transitions]
        if (episode_id in self._episodes or keys != [k for k in self._records if k[0] == episode_id]):
            raise ValueError('Missing, duplicated or reordered sampled decisions')
        records = []
        rewards, next_navs = [], []
        for index, (transition, key) in enumerate(zip(transitions, keys, strict=True)):
            record = self._records[key]
            if (content_identity(record) != self._record_ids[key]
                    or transition.trace is not self._issued[key][0]
                    or transition.sampling_stamp is not self._issued[key][1]
                    or content_identity(transition.windows, transition.observation, transition.raw, transition.trace)
                    != content_identity(record.windows, record.observation, record.raw, record.trace)):
                raise ValueError('Sampling stamp, trace or owned input mismatch')
            nav = transitions[index + 1].observation.nav if index + 1 < len(transitions) else trajectory.final_nav
            expected = math.log(nav / record.observation.nav)
            if (transition.next_nav is None or transition.reward is None
                    or not math.isfinite(transition.reward)
                    or not math.isclose(transition.next_nav, nav, rel_tol=1e-10, abs_tol=1e-10)
                    or not math.isclose(transition.reward, expected, rel_tol=1e-10, abs_tol=1e-10)):
                raise ValueError('Inconsistent action-after NAV/reward')
            records.append(_owned(record))
            rewards.append(transition.reward)
            next_navs.append(nav)
        expected_initial = math.log(records[0].observation.nav / trajectory.initial_nav)
        if (not math.isclose(trajectory.initial_reward, expected_initial, rel_tol=1e-10, abs_tol=1e-10)
                or not math.isclose(trajectory.initial_reward + sum(rewards),
                                    math.log(trajectory.final_nav / trajectory.initial_nav),
                                    rel_tol=1e-10, abs_tol=1e-10)):
            raise ValueError('Initial economic reconciliation failed')
        episode = FrozenEpisode(episode_id, tuple(records), trajectory.initial_nav,
                                trajectory.initial_reward, trajectory.final_nav, tuple(rewards), tuple(next_navs))
        self._episodes[episode_id] = episode
        self._episode_ids[episode_id] = content_identity(episode)
        if len(self._episodes) == 4:
            self.phase = 'ready'
        return _owned(episode)

    def _steps(self) -> tuple[tuple[RecordedDecision, float], ...]:
        self._check()
        if self.phase != 'ready' or len(self._episodes) != 4:
            raise ValueError('Exactly four completed distinct episodes required')
        steps = []
        for name, episode in self._episodes.items():
            if content_identity(episode) != self._episode_ids[name]:
                raise ValueError('Sealed episode contents changed')
            steps.extend(zip(episode.records, returns_to_go(episode.rewards), strict=True))
        return tuple(steps)


class MonteCarloUpdater:
    """A bounded synthetic optimizer; callers must collect before any update."""
    def __init__(self, policy: EncoderPolicy, critic: ValueCritic, *, init_identity: str, seed: int = 42,
                 device: str | torch.device = 'cpu'):
        if (not isinstance(init_identity, str) or not init_identity or type(seed) is not int
                or not 0 <= seed < 2 ** 63 - 8):
            raise ValueError('Explicit initialization identity and seed required')
        self.device = execution_device(device)
        if self.device.type == 'cuda':
            if type(self) is MonteCarloUpdater:
                raise ValueError('CUDA execution requires the referenced StreamingUpdater backend')
            index = self.device.index
            if index is None:
                raise ValueError('An explicit CUDA ordinal is required')
            if not torch.cuda.is_available() or index >= torch.cuda.device_count():
                raise RuntimeError(f'Requested CUDA device is unavailable: {self.device}')
            policy.to(self.device)
            critic.to(self.device)
        _runtime_check(policy, critic, self.device)
        if policy.arm not in ('A', 'B') or critic.feature_dim != policy.actor.embedding_dim + policy.actor.account_dim + 6:
            raise ValueError('Compatible A/B policy and independent critic required')
        if {id(p) for p in policy.parameters()} & {id(p) for p in critic.parameters()}:
            raise ValueError('Critic must not share policy parameters')
        for name, parameter in policy.encoder.named_parameters():
            expected = policy.arm == 'A' and not name.startswith(('fc_cls.', 'fc_reg.', 'fc_gate.'))
            if parameter.requires_grad != expected:
                raise ValueError('Encoder arm/prediction-head freeze contract violated')
        self.policy, self.critic = policy, critic
        self.init_identity, self.seed = init_identity, seed
        groups = [{'params': [p for p in policy.actor.parameters() if p.requires_grad],
                   'lr': 1e-4, 'weight_decay': 0., 'name': 'actor'}]
        if policy.arm == 'A':
            groups.append({'params': [p for p in policy.encoder.parameters() if p.requires_grad],
                           'lr': 1e-5, 'weight_decay': 0., 'name': 'encoder'})
        self.actor_optimizer = torch.optim.Adam(groups)
        self.critic_optimizer = torch.optim.Adam(critic.parameters(), lr=3e-4, weight_decay=0.)
        self._updates = 0
        self._halted = False
        self._active: CollectionBatch | None = None
        self._batch_names: set[str] = set()
        self._module_bindings = tuple((module, tuple(module.named_parameters(remove_duplicate=False)),
                                       tuple(module.named_buffers(remove_duplicate=False))) for module in (policy, critic))
        self._optimizer_bindings = (
            (self.actor_optimizer, tuple(tuple(group['params']) for group in groups)),
            (self.critic_optimizer, (tuple(critic.parameters()),)),
        )
        self._expected = self._state_id()

    def _assert_bindings(self) -> None:
        """Strong references bind live objects; serialized handles attest only state."""
        for live_module, (original, parameters, buffers) in zip(
                (self.policy, self.critic), self._module_bindings, strict=True):
            if live_module is not original:
                raise ValueError('Policy/critic module binding changed')
            current = (tuple(live_module.named_parameters(remove_duplicate=False)),
                       tuple(live_module.named_buffers(remove_duplicate=False)))
            for named, expected in zip(current, (parameters, buffers), strict=True):
                if (len(named) != len(expected)
                        or any(name != old_name or value is not old_value
                               for (name, value), (old_name, old_value) in zip(named, expected, strict=True))):
                    raise ValueError('Named parameter/buffer binding changed')
        for optimizer, (original_optimizer, expected_groups) in zip(
                (self.actor_optimizer, self.critic_optimizer), self._optimizer_bindings, strict=True):
            if optimizer is not original_optimizer or len(optimizer.param_groups) != len(expected_groups):
                raise ValueError('Optimizer/group binding changed')
            for group, expected in zip(optimizer.param_groups, expected_groups, strict=True):
                members = group.get('params')
                if (not isinstance(members, (list, tuple)) or len(members) != len(expected)
                        or any(member is not wanted for member, wanted in zip(members, expected, strict=True))):
                    raise ValueError('Optimizer parameter binding/order changed')

    def _state_id(self) -> str:
        self._assert_bindings()
        identity = (COMPUTATION, self.init_identity, self.seed, self.policy.arm, self._updates,
                                (self.policy.actor.embedding_dim, self.policy.actor.inventory_dim, self.policy.actor.account_dim),
                                vars(self.policy.encoder.config), module_identity(self.policy), module_identity(self.critic),
                                self.actor_optimizer.state_dict(), self.critic_optimizer.state_dict(),
                                str(torch.__version__), torch.get_default_dtype(), torch.get_num_threads(),
                                torch.get_float32_matmul_precision(), torch.are_deterministic_algorithms_enabled(),
                                torch.backends.mkldnn.enabled)
        if self.device.type == 'cpu':
            return content_identity(*identity)
        return content_identity('referenced_cuda_fp32_v1', str(self.device), *identity[1:],
            torch.version.cuda, torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32,
            torch.backends.cudnn.benchmark, torch.backends.cudnn.deterministic)

    def begin_batch(self, batch_id: str, *, role: str = 'training') -> CollectionBatch:
        if self.device.type != 'cpu':
            raise ValueError('Legacy tensor collection remains CPU-only')
        _runtime_check(self.policy, self.critic)
        if (role != 'training' or not isinstance(batch_id, str) or not batch_id or batch_id in self._batch_names
                or self._halted or self._active is not None or self._updates >= 2):
            raise ValueError('New training batch required; two-update synthetic limit')
        if self._state_id() != self._expected:
            raise ValueError('Policy/critic changed outside the controlled update')
        batch = CollectionBatch(self, batch_id)
        self._active = batch
        self._batch_names.add(batch_id)
        return batch

    def preflight(self, batch: CollectionBatch) -> tuple[tuple[LearningRecord, float], ...]:
        if batch._updater is not self:
            raise ValueError('Foreign collection batch')
        steps = batch._steps()
        for record, _target in steps:
            replay = self.policy.evaluate_actions(record.windows, record.observation, record.trace)
            if len(replay.per_term) != len(record.trace.per_term):
                raise ValueError('Recomputed probability term count changed')
            for actual, saved in (*zip(replay.per_term, record.trace.per_term, strict=True),
                                  (replay.joint, record.trace.joint)):
                if not torch.isfinite(actual).all() or not torch.allclose(actual.detach(), saved, atol=1e-5, rtol=1e-5):
                    raise ValueError('Teacher-force probability mismatch')
        batch._check()
        return steps

    def accumulate_actor(self, batch: CollectionBatch) -> tuple[float, bool]:
        """Preflight all episodes, then recompute/accumulate without stepping."""
        steps = self.preflight(batch)
        self.actor_optimizer.zero_grad(set_to_none=True)
        loss_value, any_path = 0., False
        for record, target in steps:
            record = cast(RecordedDecision, record)
            replay = self.policy.evaluate_actions(record.windows, record.observation, record.trace)
            loss = -replay.joint * (target - record.baseline) / 4
            if not torch.isfinite(loss):
                raise ValueError('Nonfinite actor loss')
            loss_value += float(loss.detach())
            if loss.requires_grad:
                loss.backward()
                any_path = True
        batch._check()
        if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in self.policy.parameters()):
            raise ValueError('Nonfinite actor gradient')
        any_path = any_path and any(p.grad is not None for group in self.actor_optimizer.param_groups for p in group['params'])
        return loss_value, any_path

    def _fit_critic(self, steps: tuple[tuple[LearningRecord, float], ...]) -> float:
        self.critic_optimizer.zero_grad(set_to_none=True)
        features = torch.stack([record.critic_features.detach() for record, _ in steps])
        targets = features.new_tensor([target for _, target in steps])
        loss = (self.critic(features) - targets).square().sum() / 4
        if not torch.isfinite(loss) or not loss.requires_grad:
            raise ValueError('Invalid critic loss/gradient path')
        loss.backward()
        if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in self.critic.parameters()):
            raise ValueError('Nonfinite critic gradients')
        self._assert_bindings()
        self.critic_optimizer.step()
        return float(loss.detach())

    def _clip_actor(self, batch: CollectionBatch, any_path: bool) -> tuple[float, float]:
        parameters = [p for group in self.actor_optimizer.param_groups for p in group['params']]
        norm = float(nn.utils.clip_grad_norm_(parameters, 1., error_if_nonfinite=True)) if any_path else 0.
        clipped = math.sqrt(sum(float(p.grad.detach().double().square().sum()) for p in parameters if p.grad is not None))
        batch._check()
        return norm, clipped

    def _prepare_update(self, batch: CollectionBatch):
        steps = self.preflight(batch)
        policy_before, critic_before = module_identity(self.policy), module_identity(self.critic)
        actor_loss, any_path = self.accumulate_actor(batch)
        norm, clipped = self._clip_actor(batch, any_path)
        return steps, policy_before, critic_before, actor_loss, any_path, norm, clipped

    def update(self, batch: CollectionBatch) -> UpdateReceipt:
        steps, policy_before, critic_before, actor_loss, any_path, norm, clipped = self._prepare_update(batch)

        def receipt(status: str, actor_steps: int, critic_steps: int, critic_loss: float | None) -> UpdateReceipt:
            targets = tuple(target for _, target in steps)
            baselines = tuple(record.baseline for record, _ in steps)
            groups = tuple((str(g['name']), float(g['lr']), float(g['weight_decay']))
                           for g in self.actor_optimizer.param_groups)
            groups += (('critic', 3e-4, 0.),)
            return UpdateReceipt(batch.batch_id, batch.collection_id, self.policy.arm, self.init_identity, status,
                                 batch.episode_ids, tuple(r.stamp.token for r, _ in steps), targets, baselines,
                                 tuple(g - b for g, b in zip(targets, baselines, strict=True)), actor_loss, critic_loss,
                                 norm, clipped, actor_steps, critic_steps, policy_before, module_identity(self.policy),
                                 critic_before, module_identity(self.critic), groups)

        batch.phase = 'consumed'
        if not any_path:
            self._halted = True
            return receipt('no_grad_path', 0, 0, None)
        try:
            self._assert_bindings()
            self.actor_optimizer.step()
        except Exception as exc:  # noqa: BLE001
            self._halted = True
            raise PartialUpdateError(receipt('partial_actor_step_failed', 0, 0, None)) from exc
        try:
            _runtime_check(self.policy, self.critic, self.device)
            actor_after = module_identity(self.policy)
            critic_loss = self._fit_critic(steps)
            _runtime_check(self.policy, self.critic, self.device)
            if module_identity(self.policy) != actor_after:
                raise ValueError('Critic fitting changed policy state')
        except Exception as exc:  # noqa: BLE001
            self._halted = True
            raise PartialUpdateError(receipt('partial_critic_failed', 1, 0, None)) from exc
        self._updates += 1
        self._expected = self._state_id()
        self._active = None
        return receipt('complete', 1, 1, critic_loss)
