# Agent Note: owned-reference episode collection boundary

Status: implementation complete in the collector worktree; focused CPU validation passes and independent main review is pending

## Problem

Portfolio collection needs complete registered schedules, generation-bound feature
references and bounded re-gathering while preserving the native account boundary.
The public `EpisodeRowStore.day_refs/gather` contract supplies owned references and
bounded independent feature copies; the public referenced updater owns samples,
stamps, rewards and episode acceptance.

## Proposal

The collector entry is
`collect_bound_episode(policy, episode_rows, bound_market, *, sampling_batch, collector_spec)`.
The implementation follows the frozen LEARN public contract SHA256
`501c8ff6645b9b711a993eb5352597f653360080686a698e10b2b68ca88276fc`, now present
in main as `training.portfolio_streaming` and `training.portfolio_references`.

- The training runner creates `StreamingUpdater.begin_batch(batch_id, role='training')`.
  `register_bound_episodes` validates four complete plans before registering them
  with `batch.register_episode(name, store, dates, terminal_date, initial_nav)`.
  Slots0..3 determine seeds `owner_seed+4*completed_updates+slot`; the owner checks
  exact RNG continuity. Runtime/schedule authority remains separate from the ABI.
- At each actual core callback, core ordinal must equal registered ordinal+1 and
  the date must match the full plan. Construct `WindowReference(store, tuple(refs))`
  directly from original DayRefs. Source codes/cutoff must equal raw Observation.
- Call `batch.sample_referenced((name, ordinal), source, observation, generator=...)`
  in ordinary autograd. Its return is `(RawIntent, ActionTrace, SamplingStamp)`.
  The owner alone owns baseline/RNG/trace seals, internal no_grad and bounded gather.
  The collector retains no windows/embeddings or encoder graphs and creates no issuer.
- Raw intent goes through the unchanged dated raw-order projection and bound public
  account entry. Orders consume the identical native AccountView once; adapter
  debit estimates clear on public fill/terminal feedback. Native audit checks the
  complete main calendar, event prefix, occupancy and unique final known mark.
- Only after that terminal certification, call
  `batch.finish_referenced(name, actual_final_nav, terminal_date)` once. It returns
  the owner's read-only accepted ReferencedEpisode; no external trajectory is adopted.
  `CollectorResult` retains that opaque episode, execution summary, compact per-point
  metadata/issued trace/stamp, and genuine final native state/pending-order metadata.
  Only the training runner may call update; the collector never does.

Candidate code order comes from current eligible row references, separately from
held/locked/unlisted/active-buy occupancy. Missing-current-bar listed holdings use
only cutoff-bounded authoritative core valuation with explicit source date; they
do not become new-buy candidates. No fake current bar or zero-filled owned window
is introduced. Missing required history/valuation remains explicit. Fixed/unlisted
equity and active buys retain occupancy even when outside candidate feature rows.
Cap10 is the actual union at callbacks and execution updates; final NAV comes
only from the unique authoritative main-end mark, without a buffer sale.

## Fixed evaluation boundary

`evaluate_bound_episode(policy, episode_rows, bound_market, *, initial_nav,
chunk_windows)` is independent fixed decode, tagged
`fixed_actor_decode_argmax_mu_v1`. CPU FP32/eval is required, not coerced. This
entry alone owns no_grad; it never creates a training batch or sampling generator,
issues a stamp, calls update, or returns an accepted learning episode.

Original DayRefs are gathered in explicit bounded chunks. Existing public
EncoderPolicy.forward encodes every code in stable order; only after the complete
N-latent table is populated does the existing actor.decode form its global context.
Its conditional argmax and z=mu semantics are preserved. Prediction heads do not
participate, no subset is selected before encoding, and no encoder graph is retained.
Raw intent still uses the same closed dated quantity projection and native account
shell; terminal NAV/occupancy use the same public audit. Evaluation metadata retains
only selected-order/quantity audits, current occupancy, held-mark provenance and
issue counts, not full-market windows, references, latents or a training trajectory.

A read_only ReferencedBatch remains stochastic and owns training records; it is
therefore not a fixed-decode evaluation substitute. The independent evaluation
tests use genuine public market/row/snapshot objects without importing either
new reference-training module. Their synthetic8decision schedule tests freedom
from the old3decision/mini7caps; it does not certify a real half-year experiment.

## Alternatives considered

- Reusing short `sample/finish_episode` cannot meet length or storage requirements.
- Calling `policy.sample` directly bypasses issued-stamp, baseline and batch identity.
- Fabricating a long object with `windows=None` fails the frozen acceptance contract
  and would falsely advertise updater support.
- Reading/copying active LEARN implementation would couple two writers before a
  frozen interface exists; only frozen main source is consulted.

## Consequences

The training collector and independent fixed evaluation both use CPU FP32 and
the public bound account shell. The training collector additionally requires the
released referenced updater; fixed evaluation remains independent of it.
The independent module currently exposes `prepare_decision_inputs`, a compact
`OccupancyAudit`, and `summarize_execution`. These retain original references and
require cutoff valuations, a contiguous event prefix and complete main-calendar
close coverage. They issue no stamps or owned learning episodes. Pending-only
codes without feature history remain explicit compact orders/carry occupancy.
Focused value doubles exercise helper values only. A real public snapshot, bound
market and owned DayRefs case checks the native object boundary. The referenced
integration case uses genuine StreamingUpdater/ReferencedBatch with four complete
synthetic plans and read_only=True; it verifies terminal NAV/reward reconciliation
and rejects a wrong terminal date. Its optimizer-step count is zero. Independent
fixed evaluation has separate eight-decision public-decode checks. These bounded
synthetic checks do not certify a real source, half-year schedule, optimizer update,
learning result or economic outcome.
