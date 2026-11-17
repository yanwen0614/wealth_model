# Agent Note: Explicit bound device protocol and synchronized resource observations

Status: implemented

## Problem

An explicit device selector needs a declared backend policy, GPU resource budgets and completion boundaries. Asynchronous submission alone cannot establish successful batch consumption. Loading an entire checkpoint onto a live training GPU also duplicates optimizer tensors even though fresh initialization only needs the selected model state.

## Decision

`BoundRunSpec.device` defaults to `cpu` and also accepts canonical `cuda:N`. CPU selection does not inspect or initialize CUDA. A CUDA request requires positive `gpu_max_reserved_peak_bytes` and `gpu_min_free_bytes` in `InitializationBudget`, plus explicit `cublas_workspace_config` of `:4096:8` or `:16:8`. Availability and ordinal checks precede any source build. Invalid selection, unavailable hardware and initialization errors propagate without fallback.

CUDA requests require an uninitialized process CUDA context. The requested CUBLAS workspace value is installed in the process environment before availability/context calls; conflicting workspace or enabled TF32 environment overrides are rejected. Before selecting the device, the entry sets cuDNN benchmark false, deterministic true, both cuDNN and matmul TF32 false, and strict deterministic algorithms with warn-only false. Unsupported operations fail rather than changing that policy. Selected ordinal/name/memory, policy and CPU/selected CUDA RNG digests are recorded. Seed remains 42; model initialization, optimizer and loaders remain fresh. CPU seeding uses the public CPU Generator/state APIs without CUDA seeding side effects.

The device observer synchronizes the selected device and records allocated/reserved bytes, their separate peaks and whole-device free/total memory. Observations cover context, model/criterion, each backward and Adam step, validation consumption, checkpoint save, selected-model reload and successful phase closure. Process peak RSS and elapsed time remain separate counters. CUDA synchronization failures retain UNKNOWN unreturned memory metrics and partial state. Phase native exit, OS IO and import IO retain their original UNKNOWN meaning; source logical IO charging is unchanged.

Trainer accepts an optional callback only with explicit bound supervision. Backward/step callbacks precede training receipt confirmation, and validation callbacks precede validation confirmation. Errors stop the run. A step may already have updated parameters when its synchronization fails; this is an unconfirmed partial run, not rollback or resumable training. Save/reload boundary failure leaves overall bound completion false.

When this explicit observer is present and the bound device is CUDA, Trainer loads the complete best-checkpoint payload with CPU map_location and copies model state through the existing checkpoint API. It does not restore optimizer/RNG or reload again in the entry. Legacy Trainer and bound callers without this extension retain their existing map_location and execution behavior.

The [fresh entry decision](2026-11-17-bound-initialization-entry.md) remains the authority for same-process dual-role ownership, one final configuration publication and build-only semantics. Both live generations/datasets/loaders remain strongly held. Build-only creates no model or optimizer step. Device observation owns only the additional execution policy; it supplies no directory restore or old-reference admission.

## Alternatives considered

- Auto selection or CPU fallback: rejected because failure would silently change the declared experiment device.
- Turning off deterministic algorithms after an unsupported operation: rejected because that changes the run protocol after execution starts.
- Mapping checkpoint optimizer tensors onto the live training GPU: rejected because selected-model loading needs no second GPU optimizer payload.
- AMP, smaller batches or smaller models after resource failure: rejected because those change the declared training protocol.
- Treating allocator counters or device free memory as exclusive ownership or a hard allocation gate: rejected because other processes and transient allocations remain outside these sampled boundaries.

## Consequences

Resource guards can reject measured excess but cannot prevent every transient allocation, OOM or long kernel. Whole-device free memory includes other consumers. Strict policy and per-boundary synchronization can affect performance; no throughput claim follows from this interface.

Validation is limited to CPU synthetic execution and mocked CUDA behavior. Actual GPU profiling is NOT_RUN; target-model FP32 batch memory, GPU reproducibility and real-source GPU training readiness remain unverified and require a separately authorized execution budget. CPU/GPU bitwise parity is not promised.
