# Agent Note: Separate current working set from lifetime peak in projections

Status: implemented — projection planning uses current resident working set and runtime guards retain lifetime peak

## Problem

The wide projection estimate treated process lifetime peak RSS as if that memory were still resident when the next stage began. That can overstate projected live memory after temporary allocations have been released. The lifetime peak still matters as an independent hard cap, so it cannot be discarded.

## Decision

`process_memory_usage()` exposes current resident working set and lifetime peak as distinct measurements, with an explicit platform measurement label. Unsupported platforms fail closed. Projection planning uses current working set as its runtime baseline, then adds owned inventory bytes and the largest estimated stage. Runtime budget checks continue to compare the lifetime peak, including declared reservations, with the hard RSS limit.

The bound initialization ledger records current and peak working set at process saves and phase boundaries. Narrow inventory and wide planning phases record inventory owned bytes; the wide generation phase records generation and combined live owned payload bytes. These values describe Python owned payloads and sampled process residency, not an OS memory quota or a complete transient allocation bound.

## Alternatives considered

- Keep using lifetime peak as the projection baseline: rejected because it can include released allocations and thus is not a measurement of current live residency.
- Remove the lifetime peak check and rely on the projection: rejected because stage estimates do not guarantee native transient allocations or total process residency.
- Use allocation counters or recursively estimated object sizes: rejected because allocator/native memory and package objects are not fully covered, while current process working set is directly observable on the supported platforms.

## Consequences

Current working set and lifetime peak are separately reported. The minimum 512 MiB projection baseline, inventory resident add-on, stage estimates, declared training reserve, and independent peak hard cap remain in force. Source identities, selected rows, feature schema and labels are unaffected. The [fresh initialization entry](../feature/2026-11-17-bound-initialization-entry.md) owns the overall same-process build and consumption lifecycle; this note owns the RSS measurement distinction used by its projection gates.
