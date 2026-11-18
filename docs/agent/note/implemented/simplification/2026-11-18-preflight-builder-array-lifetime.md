# Agent Note: Release private builder arrays at their last use

Status: implemented — private group arrays and the mutable flat feature matrix have explicit release points

## Problem

Private generation construction copies per-code FP32 features into a flat matrix and then into owned immutable bytes. Retaining the builder groups through serialization keeps the first representation alive alongside the other two. Retaining the flat matrix through bundle construction also overlaps it with metadata freezing and qualification.

## Decision

`_freeze_generation` consumes its private assembly groups: it clears the group dictionary after every required feature row and mapping has been copied, before store serialization. It deletes the local mutable flat feature matrix after the complete immutable store has been constructed. The store continues to own exact immutable bytes.

Captured contributor arrays, the window index, projection evidence, IO evidence, contributor enumeration and metadata construction retain their existing behavior. Feature arithmetic, dtypes, ordering, source selection and binding schemas are unchanged. Both qualified generations remain live for the initialization entry.

## Alternatives considered

- Clear groups only after returning from the freeze function: rejected because this leaves the three feature representations overlapping during serialization.
- Remove the immutable byte copy: rejected because retained mutable builder aliases would violate the owned immutable store contract.
- Combine dates reuse, absolute-return release, reader changes or metadata digest optimization: deferred because those introduce independent lifetime or equivalence questions beyond the two established last-use boundaries.
- Reduce admission thresholds or stage estimates using array byte counts: rejected because payload liveness does not establish native RSS reduction or available-memory headroom.

## Consequences

Mutation isolation tests save strong array references before freezing and mutate those saved arrays afterward. Separate lifetime tests retain only weak references and observe group-array death at feature serialization and flat-matrix death at bundle freezing. Full store and bundle-array parity compares dtype, shape and bytes, including contributors without model windows. Tests do not equate source-bound generation digests across dependency changes.

For N selected rows, the mutable flat F80 FP32 matrix has exactly `320*N` payload bytes. For Ng rows belonging to retained groups, group features have `320*Ng` payload bytes; short-history contributors mean Ng need not equal N. Object release does not promise an equal RSS reduction, and native peak and admission guards remain authoritative.

The [initialization entry decision](../feature/2026-11-17-bound-initialization-entry.md) owns the two live qualified generations. The [RSS projection decision](../bug-fix/2026-11-18-projection-rss-current-working-set.md) owns current versus lifetime-peak measurements. This note owns only private builder-array last-use boundaries and does not supersede either decision.
