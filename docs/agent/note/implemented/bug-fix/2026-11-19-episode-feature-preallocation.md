# Agent Note: Episode feature preallocation

Status: implemented — feature assembly uses one preallocated matrix

## Problem

Retaining every transformed code array through concatenation keeps an additional
full F80 payload alive while immutable feature bytes are created.

## Decision

`freeze_episode_rows` allocates one little-endian float32 matrix for all cooked
rows, fills each validated code group at its existing offsets, and verifies final
coverage before creating immutable bytes. Cross-sectional computation, relative
transforms, ordered codes, row identity and public APIs retain their semantics.

This allocation choice complements the [label-free row-store contract](../feature/2026-11-17-label-free-episode-rows.md).
The store remains process-local immutable bytes shared by live consumers; no new
persistent format or account-readiness guarantee follows from source quantification.

## Alternatives considered

- Keep group arrays plus concatenate: retains an avoidable full feature payload.
- Persist rows for later accounts: changes the storage contract and is outside this
  allocation decision; live source reconstruction and sharing remain the current path.

## Consequences

The removed payload overlap is not a measured reduction in process peak RSS.
Earlier allocations, dataframe sharing and allocator residency can still determine
the peak; neither real-source completion nor a 2 GiB fit is established here.
Exact preimage-AST parity checks cover synthetic content and supported ownership
behavior, excluding each freeze's fresh generation UUID.
