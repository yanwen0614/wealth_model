# Agent Note: Bounded retry for Windows bound-report atomic replacement

Status: implemented

## Problem

PhaseLedger serializes a new snapshot to `bound_initialization.pending` and publishes it by same-directory replacement of `bound_initialization.json`. A Windows handle that does not share delete access can deny that replacement even while both files contain valid JSON. An immediate rename error can therefore interrupt otherwise progressing work.

Controlled owned-file reproduction distinguishes two observed cases: holding the destination with read/write sharing but no delete sharing returns WinError 5; holding the pending file with the same sharing flags returns WinError 32. In both cases the old destination and new pending remain valid, and closing the owned handle permits replacement. The original profile's WinError 5 is consistent with this mechanism; its actual lock holder remains UNKNOWN. Reading a stage report near the failure is correlation, not proof of ownership or causation.

## Decision

PhaseLedger retains its serialize-once, pending-then-atomic-replace publication. Only replacement errors carrying Windows codes 5 or 32 receive a retry. The retry window is the earlier of 250 ms from replacement start and the existing run deadline. Each requested backoff is at most 10 ms. A first publication attempt is still permitted after a deadline so error reporting can make a best-effort atomic publish; no retry sleep is permitted once the deadline has expired.

If the retry window expires, the first observed replacement exception is raised again with its original code/path information. Other Windows codes, PermissionError without a supported winerror, serialization errors and KeyboardInterrupt are not retried. Code 33 is outside this supported set because no owned reproduction established a need for it.

WinError 5 can also represent permanent access denial. The publisher cannot infer the cause from that code, so permanent code-5 failures receive only the same bounded attempts and then fail. It never changes ACLs or attributes, deletes the destination, writes the final JSON in place, suppresses failure, or marks a failed publication successful. Existing caller phase/partial handling remains responsible for business state. On persistent denial the old final snapshot may be stale; the newer pending snapshot is retained, including partial state when the phase failed.

## Alternatives considered

- Immediate failure for every code-5/32 error: rejected because an owned short-lived deny-delete handle reproduces the observed failure and release permits the same atomic operation.
- In-place writes to the final JSON: rejected because readers could observe partial JSON instead of either complete snapshot.
- Broad OSError retry or unbounded waiting: rejected because missing files, invalid paths and persistent permission failures must remain visible and the run deadline must not be extended.
- ACL changes, lock-holder discovery or terminating readers: rejected because the publisher does not own external readers or their access policies.

## Consequences

Successful replacement preserves the complete-snapshot boundary. Sustained denial fails within the retry policy and preserves both old JSON and the attempted pending snapshot. The time bound controls requested waits and retry admission; it is not a hard bound on kernel calls or operating-system scheduling. Concurrent writers to the same run remain unsupported; this change introduces no new lock or logger architecture.

The [device protocol](../feature/2026-11-17-bound-device-protocol.md) retains its synchronization, ownership and resource semantics. Source IO charging, training steps, receipt confirmation and checkpoint selection are unchanged. Verification uses only CPU publication tests, owned Windows handles and injected clocks/errors. It establishes no successful GPU profile, checkpoint, second epoch or reload for the original interrupted run.
