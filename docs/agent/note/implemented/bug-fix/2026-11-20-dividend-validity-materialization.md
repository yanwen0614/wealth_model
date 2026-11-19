# Agent Note: Bound repeated dividend date classification

Status: implemented — the frozen dividend source-view reader uses validity-only materialization; this is not an account or whole-CA certification

## Problem

The fixed F3 dividend source view classifies the original 4,057-code universe.
Its indexed query computes date-validity flags that feed several stage, carry,
retention and audit expressions. SQLite can inline the validity CTE and repeat
these expressions. A bounded source attempt reached its 50-million VM limit
after 23 completed chunks; partial coverage cannot establish the full domain.

## Decision

The frozen source-view query materializes only the `validity` CTE. It preserves the original columns,
classification, retained references, NULL values, ordering and audit outputs.
Its execution packet has a 75-million conservative VM stop cap and retains the
existing statement, plan-row, source-row, time, RSS and output caps. Source
execution authorization is specific to the frozen packet, not inherited by
accounts, factor queries or subsequent source reads.

The budget permits a bounded full-domain attempt after the measured partial
failure. It is not a completion prediction: the synthetic cost ratio does not
bound the unmeasured distribution of the remaining source rows.

## Alternatives considered

- Keep the query unchanged and rerun: does not address repeated computation.
- Materialize both `validity` and `routes`: equivalent in the synthetic cases,
  but consumes more VM steps than materializing `validity` alone.
- Keep the 50-million VM cap: remains a valid stop limit, but the approximately
  19% synthetic reduction does not establish that the full fixed domain fits.
  The distinct packet instead has an explicit bounded 75-million allocation.

## Consequences

`tmp/F3_DIVIDEND_CLASSIFICATION_VM_0001/` in the CA owner worktree contains the
single-line delta and a 609-row, 30-case in-memory comparison. All three variants
produce identical serialized 41-column outputs, flags and audits. SELECT VM
intervals are 429,000–429,999 for the original, 346,000–346,999 for validity-only,
and 370,000–370,999 for validity plus routes. Index and plan guards pass there.

The accepted frozen source execution completed all 32 chunks for 4,057 codes in
one transaction: 182 retained rows, including 144 implementation and 38 unresolved
rows, with all original 139 references freshly reconciled. It consumed a
conservative 42,032,960 VM steps and returned actual native exit 0. Main acceptance
is recorded in `tmp/ca_source_view_0003_main_acceptance.json`.

These results establish this source-view domain and the observed computation
mechanism. They do not certify cross-host PIT, complete CA coverage, typed tax
capability for unresolved rows, future resource fit or strategy economics.
Materialization may use SQLite transient storage; native IO remains unmeasured.
Other partial source attempts retain their own scope and costs, rather than
becoming absence or zero-entitlement proof.
