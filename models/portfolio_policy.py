"""Raw ordered portfolio policy. Targets require a separate real execution shell.

Inventory columns are quantity, sellable, locked, market_value, cost,
unrealized_pnl, pending_quantity. Codes identify rows, never predictive inputs.
Sampling/replay use the caller's same autograd mode, precision and chunk order.
"""
import hashlib
import math
from dataclasses import dataclass, replace

import torch
from torch import nn

from models.cnn_transformer.model import CNNTransformer

INVENTORY_FIELDS = ('quantity', 'sellable', 'locked', 'market_value', 'cost', 'unrealized_pnl', 'pending_quantity')
UNIT_SCHEMA = 'shares_currency_per_share_pnl_amount_v1'
MARK_RTOL = 1e-5
MARK_ATOL = 1e-6


@dataclass(frozen=True)
class FixedEquity:
    """Net non-configurable equity; listed locked shares must stay in inventory."""
    kind: str
    value: float
    code: str | None = None


@dataclass(frozen=True)
class Observation:
    """Single-cutoff raw state, with an explicit mark at that same cutoff.

    Quantity/sellable/locked/pending are shares; pending is signed net buys
    minus sells, not a complete occupancy record. MV/PNL and account 'amount'
    fields use NAV currency; cost/mark are currency per share. Account fields
    name caller-declared state columns with units 'amount' or 'dimensionless';
    unknown units are rejected. No raw amount may be declared dimensionless.
    Missing mark is explicitly known=False with zero or NaN, on empty rows only.
    Held MV/quantity must match mark with rtol=1e-5, atol=1e-6 per share.
    """
    codes: tuple[str, ...]
    embeddings: torch.Tensor
    inventory: torch.Tensor
    eligible: torch.Tensor
    listed_held: torch.Tensor
    carry: tuple[str, ...]
    account: torch.Tensor
    nav: float
    fixed_equity: tuple[FixedEquity, ...]
    available_cash: float
    commitments: float
    unit_schema: str
    reference_mark: torch.Tensor
    reference_mark_known: torch.Tensor
    account_fields: tuple[str, ...]
    account_units: tuple[str, ...]
    known: bool = True
    inventory_fields: tuple[str, ...] = INVENTORY_FIELDS

    @property
    def fixed_value(self) -> float:
        return sum(item.value for item in self.fixed_equity)


@dataclass(frozen=True)
class RawIntent:
    branch: str
    keep: tuple[tuple[str, float], ...] = ()
    targets: tuple[tuple[str, float], ...] = ()
    exits: tuple[str, ...] = ()
    residual_cash: float | None = None
    allocatable_nav: float | None = None


@dataclass(frozen=True)
class Token:
    stage: str
    choice: str
    legal: tuple[str, ...]
    forced: bool


@dataclass(frozen=True)
class ActionTrace:
    observation_id: str
    tokens: tuple[Token, ...]
    initial_gru: torch.Tensor
    z: torch.Tensor
    logw: torch.Tensor
    per_term: tuple[torch.Tensor, ...]
    joint: torch.Tensor
    seal: str = ''


@dataclass(frozen=True)
class LogProbBreakdown:
    per_term: tuple[torch.Tensor, ...]
    joint: torch.Tensor


def _digest(*items: object) -> str:
    digest = hashlib.sha256()
    for item in items:
        if isinstance(item, torch.Tensor):
            value = item.detach().cpu().contiguous()
            digest.update(str((value.dtype, tuple(value.shape))).encode())
            digest.update(value.numpy().tobytes())
        else:
            digest.update(repr(item).encode())
        digest.update(b'\x00')
    return digest.hexdigest()


class PortfolioActor(nn.Module):
    """Two shared 128-wide MLP layers and a within-decision 128 GRU.

    ``decode`` uses conditional argmax and z=mu, not the weight-density mode.
    No fee/cash/slot legality or pending-order mutation is performed here.
    """
    def __init__(self, embedding_dim: int, inventory_dim: int, account_dim: int):
        super().__init__()
        if embedding_dim <= 0 or inventory_dim != len(INVENTORY_FIELDS) or account_dim <= 0:
            raise ValueError('Explicit positive dimensions and inventory schema required')
        self.embedding_dim = embedding_dim
        self.inventory_dim = inventory_dim
        self.account_dim = account_dim
        # Account includes normalized authoritative V/F/cash/commitments explicitly.
        width = embedding_dim * 2 + inventory_dim + account_dim + 4
        self.shared = nn.Sequential(nn.Linear(width, 128), nn.Tanh(), nn.Linear(128, 128), nn.Tanh())
        self.gru = nn.GRUCell(128, 128)
        self.branch_head = nn.Linear(128, 2)
        self.keep_head = nn.Linear(256, 1)
        self.selection_head = nn.Linear(256, 1)
        self.end_keep_head = nn.Linear(128, 1)
        self.stop_head = nn.Linear(128, 1)
        self.mu_head = nn.Linear(256, 1)
        self.logsigma_head = nn.Linear(256, 1)
        self.end_token = nn.Parameter(torch.zeros(128))
        self.retarget_token = nn.Parameter(torch.zeros(128))
        self.eval()

    def _validate(self, obs: Observation) -> None:
        if not isinstance(obs, Observation) or obs.known is not True:
            raise ValueError('Unknown observation')
        n = len(obs.codes)
        reserved = {'NO_NEW_ORDER', 'RETARGET', 'END_KEEP', 'STOP'}
        if (not isinstance(obs.codes, tuple) or any(not isinstance(c, str) or not c or c in reserved for c in obs.codes)
                or len(set(obs.codes)) != n or obs.inventory_fields != INVENTORY_FIELDS):
            raise ValueError('Invalid code table or inventory schema')
        if obs.unit_schema != UNIT_SCHEMA:
            raise ValueError('Unknown inventory unit schema')
        if (not isinstance(obs.account_fields, tuple) or not isinstance(obs.account_units, tuple)
                or len(obs.account_fields) != self.account_dim or len(obs.account_units) != self.account_dim
                or len(set(obs.account_fields)) != self.account_dim
                or any(not isinstance(name, str) or not name for name in obs.account_fields)
                or any(unit not in ('amount', 'dimensionless') for unit in obs.account_units)):
            raise ValueError('Explicit named account fields and known units required')
        shapes = ((obs.embeddings, (n, self.embedding_dim)),
                  (obs.inventory, (n, self.inventory_dim)), (obs.account, (self.account_dim,)))
        parameter = next(self.parameters())
        for value, shape in shapes:
            if (value.shape != shape or value.dtype != parameter.dtype or value.device != parameter.device
                    or not torch.isfinite(value).all()):
                raise ValueError('Invalid observation tensor shape/dtype/device/finite values')
        for mask in (obs.eligible, obs.listed_held, obs.reference_mark_known):
            if mask.shape != (n,) or mask.dtype != torch.bool or mask.device != parameter.device:
                raise ValueError('Invalid observation mask')
        if not isinstance(obs.carry, tuple) or len(set(obs.carry)) != len(obs.carry) or len(obs.carry) > 10:
            raise ValueError('Invalid carry occupancy')
        if any(not isinstance(c, str) or not c for c in obs.carry):
            raise ValueError('Unknown carry code')
        values = (obs.nav, obs.available_cash, obs.commitments, obs.fixed_value)
        if any(not math.isfinite(v) for v in values) or obs.nav <= 0 or min(values[1:3]) < 0:
            raise ValueError('Invalid account budget')
        for item in obs.fixed_equity:
            if item.kind not in ('receivable', 'unlisted', 'liability') or not math.isfinite(item.value):
                raise ValueError('Invalid fixed equity; listed locked inventory cannot be fixed equity')
            if item.kind == 'unlisted' and (not isinstance(item.code, str) or not item.code or item.code in reserved):
                raise ValueError('Unlisted equity requires a valid actual code')
            if item.kind == 'unlisted' and item.code not in obs.carry:
                raise ValueError('Unlisted equity code must be covered by carry occupancy')
        inv = obs.inventory
        if ((inv[:, [0, 1, 2, 3, 4]] < 0).any() or (inv[:, 1] + inv[:, 2] > inv[:, 0]).any()
                or not torch.equal(inv[:, 0] > 0, obs.listed_held)
                or (inv[~obs.listed_held, 3] != 0).any()):
            raise ValueError('Inconsistent holding quantities or valuation')
        if obs.nav - obs.fixed_value - float(inv[obs.listed_held, 3].sum()) < 0:
            raise ValueError('Negative allocatable NAV; no budget clamping')
        mark = obs.reference_mark
        known = obs.reference_mark_known
        if mark.shape != (n,) or mark.dtype != parameter.dtype or mark.device != parameter.device:
            raise ValueError('Invalid reference mark shape/dtype/device')
        if (not torch.isfinite(mark[known]).all() or (mark[known] <= 0).any()
                or not (torch.isnan(mark[~known]) | (mark[~known] == 0)).all()
                or (inv[~known] != 0).any()):
            raise ValueError('Positive finite reference mark required for every nonempty inventory/order row')
        held = obs.listed_held
        if not torch.isclose(mark[held], inv[held, 3] / inv[held, 0], rtol=MARK_RTOL, atol=MARK_ATOL).all():
            raise ValueError('Held reference mark disagrees with market_value/quantity')

    def _identity(self, obs: Observation) -> str:
        return _digest(obs.codes, obs.embeddings, obs.inventory, obs.eligible, obs.listed_held,
                       obs.carry, obs.account, obs.nav, obs.fixed_equity,
                       obs.available_cash, obs.commitments, obs.known, obs.inventory_fields,
                       obs.unit_schema, obs.reference_mark, obs.reference_mark_known,
                       obs.account_fields, obs.account_units)

    @staticmethod
    def _seal(trace: ActionTrace) -> str:
        return _digest(trace.observation_id, trace.tokens, trace.initial_gru, trace.z,
                       trace.logw, *trace.per_term, trace.joint)

    @staticmethod
    def _inventory_features(obs: Observation) -> torch.Tensor:
        """Dimensionless views only; raw amounts/quantities remain authoritative."""
        inv = obs.inventory
        mark = torch.where(obs.reference_mark_known, obs.reference_mark, torch.zeros_like(obs.reference_mark))
        cost = inv.new_zeros(len(obs.codes))
        held = obs.listed_held
        cost[held] = inv[held, 4] / mark[held] - 1
        derived = torch.stack((inv[:, 0] * mark / obs.nav, inv[:, 1] * mark / obs.nav,
                               inv[:, 2] * mark / obs.nav, inv[:, 3] / obs.nav,
                               cost, inv[:, 5] / obs.nav, inv[:, 6] * mark / obs.nav), dim=1)
        if not torch.isfinite(derived).all():
            raise ValueError('Nonfinite derived inventory features')
        return derived

    def _features(self, obs: Observation) -> tuple[torch.Tensor, torch.Tensor]:
        emb = obs.embeddings
        mean = emb[obs.eligible].mean(0) if obs.eligible.any() else emb.new_zeros(self.embedding_dim)
        budget = emb.new_tensor((1., obs.fixed_value / obs.nav,
                                 obs.available_cash / obs.nav, obs.commitments / obs.nav))
        account_state = torch.stack([value / obs.nav if unit == 'amount' else value
                                     for value, unit in zip(obs.account, obs.account_units, strict=True)])
        account = torch.cat((account_state, budget))
        inventory = self._inventory_features(obs)
        n = len(obs.codes)
        rows = self.shared(torch.cat((emb, mean.expand(n, -1), inventory,
                                      account.expand(n, -1)), dim=1))
        context = self.shared(torch.cat((mean, mean, inventory.sum(0), account)))
        return rows, context

    @staticmethod
    def allocation_log_density(z: torch.Tensor, mu: torch.Tensor,
                               logsigma: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Density on stock+cash simplex, without an amount/R Jacobian."""
        if z.ndim != 1 or z.shape != mu.shape or z.shape != logsigma.shape:
            raise ValueError('Allocation shape mismatch')
        if any(not torch.isfinite(t).all() for t in (z, mu, logsigma)):
            raise ValueError('Nonfinite allocation parameters')
        fixed_z = z.detach()
        logw = torch.log_softmax(torch.cat((fixed_z, fixed_z.new_zeros(1))), dim=0)
        scale = logsigma.clamp(-2, 1)
        normal = -.5 * ((fixed_z - mu) / scale.exp()).square() - scale - .5 * math.log(2 * math.pi)
        density = normal.sum() - logw.sum() if z.numel() else mu.sum() * 0
        if not torch.isfinite(density):
            raise ValueError('Nonfinite allocation density')
        return density, logw

    def sample(self, observation: Observation, *, generator: torch.Generator) -> tuple[RawIntent, ActionTrace]:
        if not isinstance(generator, torch.Generator):
            raise TypeError('Explicit sampling generator required')
        intent, trace, _ = self._run(observation, generator=generator)
        return intent, trace

    def decode(self, observation: Observation) -> RawIntent:
        return self._run(observation, deterministic=True)[0]

    def evaluate_actions(self, observation: Observation, trace: ActionTrace) -> LogProbBreakdown:
        self._validate(observation)
        if not isinstance(trace, ActionTrace) or trace.seal != self._seal(trace):
            raise ValueError('Tampered action trace')
        parameter = next(self.parameters())
        for value in (trace.z, trace.logw, trace.initial_gru, trace.joint, *trace.per_term):
            if (not isinstance(value, torch.Tensor) or value.requires_grad
                    or value.dtype != parameter.dtype or value.device != parameter.device
                    or not torch.isfinite(value).all()):
                raise ValueError('Trace must contain finite detached tensors of the policy dtype/device')
        if (trace.z.ndim != 1 or trace.logw.shape != (trace.z.numel() + 1,)
                or trace.initial_gru.shape != (128,) or trace.joint.ndim != 0
                or any(t.ndim != 0 for t in trace.per_term)):
            raise ValueError('Invalid trace tensor dimensions')
        if trace.observation_id != self._identity(observation):
            raise ValueError('Observation identity mismatch')
        return self._run(observation, replay=trace)[2]

    def _run(self, obs: Observation, *, generator: torch.Generator | None = None,
             deterministic: bool = False, replay: ActionTrace | None = None
             ) -> tuple[RawIntent, ActionTrace, LogProbBreakdown]:
        self._validate(obs)
        rows, context = self._features(obs)
        initial = context.new_zeros(128)
        if replay is not None and not torch.equal(initial, replay.initial_gru):
            raise ValueError('Invalid initial GRU state')
        state = self.gru(context, initial)
        tokens: list[Token] = []
        terms: list[torch.Tensor] = []
        indices = {code: i for i, code in enumerate(obs.codes)}

        def choose(stage: str, legal: tuple[str, ...], logits: torch.Tensor) -> str:
            if logits.shape != (len(legal),) or not torch.isfinite(logits).all():
                raise ValueError('Nonfinite or malformed token logits')
            logp = torch.log_softmax(logits, dim=0)
            if replay is not None:
                if len(tokens) >= len(replay.tokens):
                    raise ValueError('Truncated trace')
                saved = replay.tokens[len(tokens)]
                if saved.stage != stage or saved.legal != legal or saved.forced != (len(legal) == 1):
                    raise ValueError('Invalid conditional mask or forced marker')
                if saved.choice not in legal:
                    raise ValueError('Illegal action token')
                index = legal.index(saved.choice)
            elif deterministic:
                index = int(logits.argmax())
            else:
                index = int(torch.multinomial(logp.exp(), 1, generator=generator))
            tokens.append(Token(stage, legal[index], legal, len(legal) == 1))
            terms.append(logp[index])
            return legal[index]

        branch = choose('branch', ('NO_NEW_ORDER', 'RETARGET'), self.branch_head(state))
        keep: list[str] = []
        selected: list[str] = []
        z = context.new_empty(0)
        logw = context.new_zeros(1)
        intent = RawIntent(branch)
        if branch == 'RETARGET':
            state = self.gru(self.retarget_token, state)
            held = {c for c in obs.codes if bool(obs.listed_held[indices[c]])}
            occupied = set(obs.carry)

            def candidates(pool: set[str], used: list[str]) -> tuple[str, ...]:
                return tuple(sorted(c for c in pool - set(used)
                                    if len(occupied | {c}) <= 10))

            def stock_logits(codes: tuple[str, ...], head: nn.Linear, end: nn.Linear) -> torch.Tensor:
                if not codes:
                    return torch.stack((end(state).squeeze(-1),))
                # Gather once so backward scatters to the full row table once per token.
                # Keep the scalar linear calls to preserve their FP32 logits.
                row_indices = torch.tensor([indices[code] for code in codes], dtype=torch.long, device=rows.device)
                candidates = rows.index_select(0, row_indices).unbind(0)
                values = [head(torch.cat((row, state))).squeeze(-1) for row in candidates]
                return torch.stack((*values, end(state).squeeze(-1)))

            while True:
                possible = candidates(held, keep)
                token = choose('keep', (*possible, 'END_KEEP'),
                               stock_logits(possible, self.keep_head, self.end_keep_head))
                if token == 'END_KEEP':
                    state = self.gru(self.end_token, state)
                    break
                keep.append(token)
                occupied.add(token)
                state = self.gru(rows[indices[token]], state)
            h = sum(float(obs.inventory[indices[c], 3]) for c in keep)
            remaining = obs.nav - obs.fixed_value - h
            if remaining < 0:
                raise ValueError('Negative allocatable NAV')
            eligible = {c for c in obs.codes if bool(obs.eligible[indices[c]])} - set(keep)
            while True:
                possible = candidates(eligible, selected) if remaining > 0 else ()
                token = choose('stock', (*possible, 'STOP'),
                               stock_logits(possible, self.selection_head, self.stop_head))
                if token == 'STOP':
                    break
                selected.append(token)
                occupied.add(token)
                state = self.gru(rows[indices[token]], state)
            if selected:
                allocation_features = torch.stack([torch.cat((rows[indices[c]], state)) for c in selected])
                mu = self.mu_head(allocation_features).squeeze(-1)
                logsigma = self.logsigma_head(allocation_features).squeeze(-1).clamp(-2, 1)
                if replay is not None:
                    z = replay.z
                elif deterministic:
                    z = mu.detach()
                else:
                    noise = torch.randn(mu.shape, dtype=mu.dtype, device=mu.device, generator=generator)
                    z = (mu + logsigma.exp() * noise).detach()
                density, logw = self.allocation_log_density(z, mu, logsigma)
                terms.append(density)
            else:
                terms.append(context.sum() * 0)
            weights = logw.detach().exp()
            intent = RawIntent(branch, tuple((c, float(obs.inventory[indices[c], 0])) for c in keep),
                               tuple((c, remaining * float(weights[i])) for i, c in enumerate(selected)),
                               tuple(sorted(held - set(keep) - set(selected))),
                               remaining * float(weights[-1]), remaining)
        joint = torch.stack(terms).sum()
        if not torch.isfinite(joint):
            raise ValueError('Nonfinite joint log probability')
        if replay is not None:
            if len(tokens) != len(replay.tokens) or len(terms) != len(replay.per_term):
                raise ValueError('Extra trace tokens or probability terms')
            if replay.z.shape != z.shape or not torch.equal(replay.z, z):
                raise ValueError('Invalid allocation z')
            comparisons = ((*zip(terms, replay.per_term, strict=True), (joint, replay.joint), (logw, replay.logw)))
            for current, saved in comparisons:
                if (current.shape != saved.shape or saved.requires_grad or not torch.isfinite(saved).all()
                        or not torch.allclose(current.detach(), saved, atol=1e-5, rtol=1e-5)):
                    raise ValueError('Trace probability mismatch')
            return intent, replay, LogProbBreakdown(tuple(terms), joint)
        trace = ActionTrace(self._identity(obs), tuple(tokens), initial.detach().clone(), z.detach().clone(),
                            logw.detach().clone(), tuple(t.detach().clone() for t in terms), joint.detach().clone())
        trace = replace(trace, seal=self._seal(trace))
        return intent, trace, LogProbBreakdown(tuple(terms), joint)


class EncoderPolicy(nn.Module):
    """A: differentiable backbone; B: frozen backbone. Both always eval.

    Prediction heads never participate. Inputs and all intermediate observations
    are synthetic in this slice; no checkpoint or account adapter is supplied.
    """
    def __init__(self, encoder: CNNTransformer, actor: PortfolioActor, *, arm: str):
        super().__init__()
        if arm not in ('A', 'B') or encoder.config.d_model != actor.embedding_dim:
            raise ValueError('Expected compatible A/B encoder and actor')
        self.encoder = encoder
        self.actor = actor
        self.arm = arm
        for name, parameter in encoder.named_parameters():
            parameter.requires_grad_(arm == 'A' and not name.startswith(('fc_cls.', 'fc_reg.', 'fc_gate.')))
        self.train(False)

    def train(self, mode: bool = True) -> 'EncoderPolicy':
        # Deliberately pin every Dropout/BatchNorm, while preserving autograd.
        super().train(False)
        return self

    def forward(self, windows: torch.Tensor, observation: Observation) -> Observation:
        cfg = self.encoder.config
        if windows.shape != (len(observation.codes), cfg.featurenum, cfg.seq_len):
            raise ValueError('Windows must match the ordered observation code table')
        if not torch.isfinite(windows).all():
            raise ValueError('Unknown/nonfinite model inputs')
        if len(observation.codes):
            embeddings = self.encoder.encode(windows)
        else:
            embeddings = windows.new_empty((0, cfg.d_model))
        return replace(observation, embeddings=embeddings)

    def sample(self, windows: torch.Tensor, observation: Observation, *, generator: torch.Generator
               ) -> tuple[RawIntent, ActionTrace]:
        return self.actor.sample(self(windows, observation), generator=generator)

    def evaluate_actions(self, windows: torch.Tensor, observation: Observation,
                         trace: ActionTrace) -> LogProbBreakdown:
        return self.actor.evaluate_actions(self(windows, observation), trace)

    def decode(self, windows: torch.Tensor, observation: Observation) -> RawIntent:
        return self.actor.decode(self(windows, observation))
