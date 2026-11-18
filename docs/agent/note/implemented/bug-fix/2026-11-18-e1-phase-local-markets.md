# Agent Note: E1 phase-local market and source assembly

Status: implemented — E1 v2 binds each F3 phase independently and retains within-phase ordered identity checks

## Problem

F3 train, validation and test can have different historical source domains. A
global market code declaration forces each independent label-free projection to
equal one list and can make supervised or prediction coverage appear to define
the executable universe. Code counts from those sources do not grant eligibility.

## Decision

`portfolio_real_e1.py` accepts only `e1_phase_local_runtime_v2`. Market and account
maps require exactly train/validation/test. Each market identity explicitly binds
its split, fixed F3 logical dates and sorted ordered codes. Each phase has four
explicit account contracts with matching split and ordered complete openings.
The three source inventory references must be distinct explicit paths; the raw
source file may be shared. Each source remains the label-free/past-only producer.

Within a phase A/B/C share rows, market and schedules, while each episode has a
fresh mutable tax policy. E1Episode checks its own phase row id, code order,
market membership, ordered tax opening codes, dates and tax scope. Account/collector
state resets between episodes; policies are constructed once and trained A/B parameters continue into
validation/test. Evaluation does not dispatch an updater.

Canonical authorization hashing covers the v2 schema and every phase's business
inputs. Old global contracts are rejected, never broadcast or inferred. Receipt
v2 records the phase market run_id and code digest alongside its row-store and
inventory association. Caller metadata cannot overwrite bound market identity.

The [statutory account execution decision](../feature/2026-11-18-real-e1-tax-runner.md)
continues to own the single account pass and tax scope. The independent
[CA phase-facts contract](../feature/2026-11-18-ca-phase-facts.md) binds source facts;
neither contract supplies policy eligibility.

## Alternatives considered

- A future union/intersection or copied prediction/coverage list changes the
  experiment's source domain and cannot repair a phase binding.
- Broadcasting the old global wire makes missing phase authorization implicit.
  Strict rejection requires new explicit phase declarations and a matching GO.
- Changing actor dimensions or adding fixed stock slots is unnecessary: the
  existing encoder/actor/critic operate on each observation's current N.

## Consequences

This is assembly validation, not source/PIT certification or an economic result.
Source coverage, opening provenance, exclusion timing and actual CA/tax evidence
remain independent requirements. Candidate/history/current-trading rules,
full-cross-section features, fees, legality, ten-name occupancy and learning math
retain their existing implementations. No-usable-row decisions still fail closed.
