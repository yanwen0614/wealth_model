# Agent Note: bounded synthetic portfolio MC updater

Status: implemented — four complete short synthetic episodes per batch, at most two updates per updater

## Problem

Raw action probability equality does not attest the policy that collected an
action. Mutable trajectories also cannot establish that an old baseline was
known before the action or that an episode is complete. The learning owner needs
these boundaries independently of the account bridge described in
[the pilot note](../../proposed/feature/2026-11-17-portfolio-pilot-bridge.md).

## Decision

MonteCarloUpdater owns independent Adam optimizers and CollectionBatch owns the
collection lifecycle. begin_batch binds policy/critic parameter and buffer
contents, modes, gradient flags, dtype/device, arm, initialization declaration,
optimizer state and the selected-device FP32 eval/autograd computation contract.
The default CPU identity is retained. Referenced streaming also accepts an explicit
canonical `cuda:N` selector; policy and critic transfer before optimizer binding.
Unavailable devices, dtype/device mismatches and autocast fail without fallback.
The legacy tensor collector remains CPU-only.
The owner retains strong references to original named parameters/buffers and
intended ordered optimizer members. The unified identity check requires the live
modules, named objects and optimizer bindings to remain those exact objects;
both optimizer steps also check bindings. Equal-content in-place copies remain
legal, while replacing objects or reordering/replacing group members is rejected.
Every sample checks this identity before and after sampling, copies detached
inputs, freezes the old baseline and critic input, records explicit Generator
states and issues a stamp. Episode streams derive from seed + four times the
completed-batch count + first-seen episode slot and must remain continuous.

finish_episode requires the actually issued stamp/trace objects and unchanged
sample contents. It checks all action-after NAV/rewards, initial economic gain
and final NAV, then owns a separate sealed copy. It accepts one through three
decisions; update requires four distinct completed training episodes. Hashes
guard normal mutation at these boundaries, not arbitrary hostile Python access.

The actor loss is the sum of ordered raw teacher-forced log probabilities times
detached gamma-one return minus old baseline, divided by four episodes. Initial
pre-action gain is reconciliation only. All four episodes pass replay before
per-decision gradient recomputation/accumulation. One global norm-one clip precedes
one actor Adam step. Only then does one independent critic step fit the cached
detached pre-action features to action-after returns. The first batch baseline
is zero; subsequent batches use a frozen copy of the previously fitted critic.

An actor step followed by critic failure is an explicit partial update and
halts the owner. No rollback or automatic replay is asserted. A genuine absent
policy gradient path is reported as no_grad_path without stepping either
optimizer and stops collection. A graph whose gradients are numerically zero
still follows the normal Adam step; previous momentum can change parameters.

## Alternatives considered

- Attaching identities to already collected traces cannot prove sampling-time
  state or baseline availability, so the collection owner issues stamps first.
- Content hashes and serialized optimizer integer handles do not establish live
  object binding. Strong named references and ordered `is` checks retain that
  obligation without relying on recyclable object ids or misclassifying a stale
  optimizer as an absent policy gradient path.
- Reconstructing policy probability from projected/fill weights loses the raw
  ordered action density. The updater uses the actor's original fixed-z replay.
- A current-batch return mean/variance or refitted baseline would change the
  frozen REINFORCE estimator. Baselines precede sampling and current targets fit
  the critic only after the actor update.
- Re-encoding critic inputs after the actor step changes the baseline feature
  definition inside one batch. Detached sampling-time features remain owned.
- Treating a post-actor critic failure as a clean transaction hides a changed
  policy. The owner records partial status and forbids further collection.
- Automatic CUDA selection or CPU fallback would silently change the execution
  contract. CUDA requires a declared ordinal and a matching device-bound generator;
  CPU and CUDA RNG state encodings are never treated as interchangeable.

## Consequences

Trajectory's core/shell imports are annotation-only so pure synthetic MC checks
do not require executing or importing an account implementation. The pilot's
sampling hook is optional and its default sampling path is unchanged. Core
version/DTO compatibility remains a separate interface obligation.

The updater loads no initialization or data and does not establish the truth of
caller initialization/source/cutoff declarations. Fresh common synthetic A/B
weights are supplied by the caller. This bounded optimizer has no half-year
trajectory support, evaluation runner, economic/tax acceptance, or effective
learning claim. The account shell and Trainer/training entry remain separate.

## Referenced streaming computation

The opt-in StreamingUpdater owns EpisodeRowStore references and light state bytes,
with all four complete schedules registered before sampling. The legacy short
tensor API remains unchanged. A referenced batch exposes its original private
updater through a read-only owner property. Streaming consumption requires that
private updater to be the consuming updater and its active batch to be this exact
batch. A separate mutable owner alias cannot establish collection ownership:
shared policy objects or equal action probabilities do not bind the critic,
initialization declaration, RNG seed, optimizers or active collection lifecycle.
Rollout and replay use fixed chunked no-grad latent
encoding and original ActionTrace identities. A differentiates the complete latent
actor graph, then routes its latent gradient through freshly gathered encoder
chunks by the chain rule. Cached pre-action critic features remain detached.
One encoder chunk graph is live at a time; latent/actor memory is O(Nd), and
metadata grows with episode length. Read-only paired owners cannot update.
No new real-data, initialization, account or economic qualification is implied.

## Explicit device binding

`portfolio_real_e1.E1RunSpec.device` defaults to `cpu` and accepts `cuda:N` without
probing hardware during spec validation. The accepted common checkpoint still
loads and verifies on CPU; fresh cloned A/B/C policies transfer only for explicit
CUDA execution. Both A/B updaters and the independent fixed evaluation receive the
same device. The real collector creates same-device observation tensors and a
same-device paired generator, while owned rows, references and compact sealed
observation bytes remain on CPU. CUDA receipts declare backend, device, generator
device and chunk bound; CPU receipt serialization is retained.

Each canonical CPU chunk is still hashed before transfer, and the full candidate
universe is encoded before the actor runs. CUDA computation identities also bind
TF32/cuDNN execution flags. No flags are silently changed. Critic features remain
detached sampling-time tensors on the critic device. Strong ownership, seals,
global clipping, Adam order, update bounds and original ActionTrace replay remain
unchanged. Strict same-device `torch.equal` checks reject no-grad/VJP latent
differences; sequence-first attention excludes the batch-first MHA inference
fastpath but does not prove CUDA forward/backward equality.

Static implementation does not qualify GPU execution, full-universe throughput or
economic learning. Target-device exact latent checks, per-parameter fullgraph/VJP,
global clip, first-Adam and cached-critic oracles require a separately authorized
bounded execution. No CPU/GPU bitwise equality is asserted.
