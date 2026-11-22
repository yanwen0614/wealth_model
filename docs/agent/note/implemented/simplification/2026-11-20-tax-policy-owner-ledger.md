# Agent Note: Policy-owned tax ledger feedback

Status: implemented — focused component equivalence, paired benchmark and targeted Ruff passed

## Problem

StatutoryTaxCashPolicy advances consecutive facts from snapshots it has just published.
Repeating complete public restore for every such fact duplicates decode, replay and canonical work.
External payloads still require that complete validation; value equality is not provenance.

## Decision

The policy retains its own last published `_work_ledger` and exact `_work_state` strong references.
A feedback starts from a private fork only when its entry state is that exact published state,
its ledger is that owner's current immutable snapshot, and the account matches this policy.
Otherwise its first commit restores the foreign snapshot through the unchanged public V1/V2 path.
A replaced equal state, equal new snapshot or another policy's published state cannot acquire this provenance.

The ledger's private `_fork()` accepts no snapshot and shares only its own immutable snapshot with a new,
calendar-matched ledger. Existing mutations replace snapshots; an unpublished failed draft cannot mutate
the preceding published owner. Frozen records and nested tuples are assumed not to be mutated in place;
private-field tampering, object.__setattr__, concurrency and reentrant mutation are outside this internal contract.

Tax execution uses one fact-commit implementation and one knowledge/pending/date/group advancement body.
Public `advance_tax` keeps its signature and complete per-commit restore. Policy-private callbacks supply
the local ledger without adding trusted flags, global caches, date exemptions or arbitrary payload bypasses.
An unexpected snapshot in a private feedback is fully restored before reuse.

### Publication boundaries

- `operations_for` publishes tax state and owner together only after its final `_local_view` succeeds.
  Its pending-close assignment remains before that view; failure retains the assigned pending-close.
- `on_update` publishes successful quantity state and owner before its pending-close `_local_view`.
  A later view failure retains that quantity publication and pending-close. A successful view updates owner
  state provenance again, then clears pending-close.
- Observer-active and receivable capture remain early side effects in their original order. They are not
  cloned or rewound. Prior successful feedbacks and core's actual failed journal are never rolled back.
- Before phases remain pure; an empty quantity path returns immediately. Nonempty quantity timing is preserved.

The wrapper independently performs a complete public restore and complete canonical comparison after
core returns successfully, before returning a successful result. It does not replace policy owner state.
Validation errors propagate. Core exceptions retain their actual state/journal and do not reach success publication.

## Alternatives considered

- Global identity/value caches, trusted=True or date-based exemption: cannot establish the exact policy source chain.
- Skipping public validation or final verification: weakens the external payload and result contracts.
- Whole-feedback rollback of auxiliary fields or already published quantity: changes observable failure behavior.
- Generic transaction classes, locks or resumable frameworks: unnecessary for this synchronous private draft.
- Optimizing V2 constructors: would change their validation boundary and is outside this implementation.

## Consequences

Known V1 owner facts avoid repeated internal full restore; first/foreign facts and final verification retain it.
V2 state constructors retain their complete post-init checks, so equivalent V2 speed is not promised.
Tests cover provenance fallback, complete state/plan/canonical equivalence, pending failures, original
publication points, pure preflight, binding rejection and final validator failure. Runtime uses actual base
policy and base advance functions sharing unchanged state/contract class identity.
Independent EQ completed in 9.062s: 72 tests passed, all 65 feedback states/canonical ledgers/operations/plans/cash
matched, internal restore calls fell from 18 to 1, and both paths performed one final complete public restore.
Three benchmark pairs matched in 17.938s: median advance was 1.815724s baseline / 0.175411s owner;
median final verification was 0.279926s / 0.314281s. Both runs closed with actual/launcher/outer native exits 0.
Operator receipt SHA256: `46d6be2ac703fd2a2f1c9bfab020d5b51d82f3736e018e05e8c2a50660d1d6b2`.
This is a component optimization, not formal economic acceptance or a prediction of account completion time.
