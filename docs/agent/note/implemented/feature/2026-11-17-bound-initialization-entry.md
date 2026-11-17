# Agent Note: Explicit fresh bound initialization in train.py

Status: implemented

## Problem

Fresh generation qualification and bound Trainer consumption need a common lifetime. A completed directory does not expose a public reconstruction API for `PreparedGeneration`, and its files alone do not establish ownership of the qualified in-memory objects.

## Decision

`train.py --bound_supervised_init --bound_run_spec <JSON>` is the explicit entry. `training.bound_initialization` builds separate training and validation inventories and v2 generations, binds each expected role, creates actual bound DataLoaders, and passes canonical supervision to the existing Trainer. `PreparedInitialization` strongly holds both generations, datasets and loaders through consumption. The default CLI branch retains its existing behavior.

Each split receives its own calendar and end bound through the public builder. Historical context remains input only; validation labels and H10 endpoints are constrained by the validation domain. The entry does not splice training-tail labels into validation or construct a test dataset.

LoggerManager creates the run directory before generation work. After actual F80, preprocessing identities and frozen LoaderSpecs are known, its public `save_config` publishes one JSON-safe snapshot. Build-only publishes that configuration but creates no model, optimizer or training receipt and never claims training completion.

Training uses CPU, one torch thread, workers zero, pinning disabled, seed 42, learning rate 1.2e-3, fresh AdamW, EMD, CosineWarmup and RankIC maximization. Model dimensions and batch size can be explicitly reduced for a synthetic mini run. Trainer owns epoch execution and selected checkpoint loading; the entry does not reload that checkpoint.

The phase ledger records source, narrow, wide planning, wide build, binding, configuration, model, training and closure. Public logical IO is charged cumulatively; planning prechecks remaining IO, RSS and artifact budgets, including training and checkpoint reservations. Model and optimizer hooks check measured process peak RSS, elapsed time and artifact sizes around consumption. Exceptions, including KeyboardInterrupt, propagate and leave partial business state. Completion requires completed actual role receipts and records the selected checkpoint digest.

Runtime metadata records the Python executable, environment prefix, torch origin/version and installed core distribution location/version. Core distribution metadata is not a claim that its account engine executed. Native exit belongs to the external supervisor; per-phase native exit, OS IO and import IO remain UNKNOWN.

## Alternatives considered

- Directory or pickle recovery: rejected because no public recovery contract exists and serialized metadata cannot recreate the same qualified live objects.
- Build, terminate and later consume the directory: rejected for this entry because ownership cannot survive process termination without a separate supported recovery design.
- Extend the default training branch with inferred adapters: rejected because bound supervision requires explicit identities and actual indexed batch metadata.
- Modify Trainer or cast the metadata adapter to ParquetDataset: rejected because the existing canonical bound interface already defines consumption and preprocessing ownership.

## Consequences

Both stores remain live while validation builds and training runs; the second build plans from the current measured process footprint. Reservations are declared estimates, checked against actual model size and runtime measurements, rather than a proof against every transient native allocation. Logical source counters do not measure all operating-system reads. An external supervisor must enforce wall time, output and process limits and retain its actual wait result separately.

Only local synthetic execution establishes the entry behavior. It does not establish real-source wide-read safety, point-in-time validity, economic success or permission for a production run. A build-only result is not resumable training evidence.

The [generation decision](../../proposed/feature/2026-11-17-bound-training-generation.md) describes the underlying generation/binding mechanism. This note owns the explicit initialization entry and object-lifetime decision; the frozen generation note remains unchanged.
