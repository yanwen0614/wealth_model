# Agent Note: immutable phase-local corporate-action source bindings

Status: implemented — a pure source-binding module retains explicit phase scope and unverified provenance claims

## Problem

Corporate-action event arrays describe source coverage, while economic eligibility, execution calendars and ownership belong to independent phase/account scopes. Treating a source's prediction roster or a producer's completeness declaration as phase eligibility would silently change the experiment. Serialized projections also need a trusted identity outside the projection itself.

## Decision

`backtest/cnn_adapter/ca/phase_facts.py` binds caller-authorized immutable bytes to explicit artifact size/SHA256 references and a `PhaseScope`. It performs no IO, account execution, tax calculation or universe selection. Source event codes and the caller's economic roster remain separate; caller coverage and eligibility declarations never become verified claims.

The supported format is `walkforward_events_v2` with an exact event field set and producer version. Dates and nullable terms remain source values; `announced_date` never supplies `known_at`. All stage dates are retained and classified against history, anchor, main, buffer and outside-calendar boundaries without filtering events out.

Typed canonical trees encode finite float64 values by their big-endian bits. They distinguish signed zero, integers, floats and decimal source text. Same-ID identical typed content merges references, including file-relative row offsets; conflicting typed content is rejected. The `source_snapshot_hash` role is a separate artifact declaration, never inferred from the artifact file SHA.

Strict detached roundtrip requires external `expected_scope_digest`, complete `expected_sources` and `expected_binding_digest`. The binding digest must originate in a trusted byte-checked build or equally trusted record. Recomputing a tampered projection's self-declared digest does not authorize it. Identity checking does not certify source facts, point-in-time availability or completeness.

This module does not replace the account execution decision in [real E1 statutory account execution](2026-11-18-real-e1-tax-runner.md). It neither adds an execution owner nor expands that runner's cash/share tax domain.

## Alternatives considered

- Reusing the tax ledger checkpoint registry would mix source binding with account-derived state and change the existing v1/v2 decoding domain. A separate schema keeps their responsibilities independent.
- Restoring against only source SHA strings and a self-declared projection digest cannot prove that the facts came from those bytes. An external binding digest closes that identity gap without retaining raw source payloads or doing implicit IO.
- Ordinary Python numeric equality merges `0`, `0.0` and signed zero. Typed bit encoding retains the producer representation and keeps the existing Decimal/binary64 amount domain intact.
- Requiring equal source rosters across phases, filling missing components with zero, or deriving knowledge dates from announcements would manufacture business claims. Those values remain separate and unresolved.

## Consequences

The module can be validated through direct loading with only the standard library. That scope does not establish ordinary parent-package import behavior or integration with the account runner. Adding a source format/version is an explicit schema change; unsupported fields and versions are rejected rather than silently projected away.

Roundtrip callers must retain trusted expected identities outside the received payload. Source file pins, row-provenance hashes and phase scope identity have distinct roles. Positive execution capability, event completeness and economic results require their own evidence and are not outputs of this module.
