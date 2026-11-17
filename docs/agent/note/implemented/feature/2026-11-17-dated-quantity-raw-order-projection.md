# Agent Note: dated quantity rules and raw-order target projection

Status: implemented

## Problem

Different sourced instruments and dates require different minimum, step and
single-order maximum quantities. Rounding the total target to a global lot loses
legal deltas: actual200 and target401 under minimum200/step1 must buy201.
The legal shell must also state which allocation order consumes scarce cash and
slots, since different projections are not equivalent experiments.

## Decision

The dated projection is `raw_order_integer_target_dated_delta_v1`. All four
comparison arms use this same projection for the first real run; the choice is
fixed independently of returns. It preserves model action order, then explicit
exits, with sequential scratch cash/slots. It gives no anticipated sell cash or
slot credit. A rejected candidate does not advance scratch state or commitments.

This explicitly supersedes the proportional-cash and code-order proposal in
the frozen experiment protocol `PILOT_PROTOCOL.md:31` for that first-run
projection. The frozen protocol remains unchanged. The projection version is
stored in `Projection.version` and dated order identities, hence actual order
receipts retain it. The raw actor action and probability are unchanged.

Selected mark amounts become integer targets, then deltas from actual inventory.
Only each delta is projected onto minimum+k*step and capped by single-order max.
KEEP retains actual quantity, including201; existing inventory is never rerounded
or constrained by a per-order maximum. Public core `floor_quantity`,
`max_affordable_shares` and `apply_buy` share the converted rule in scratch planning.
An optional dated fee resolver supplies the same prospective execution date.

The pilot requires an explicit prospective execution-date mapper with the dated
source resolver. Observation keeps actual locked/sellable quantities; ordinary T1
unlock-before-next-open is only a planning estimate. Core uses its real prestate
and execution-day resolver for final availability, fees, capacity, preview and
commit. Missing/expired rules fail explicitly without a100 fallback. Neither
future tradability flags nor code688 exclusion changes candidate admission.

The adapter source object owns source_id and effective interval. Its thin
converter validates date and Side before producing the neutral core grid; BUY
and SELL do not acquire invented source differences. Dated projection rows and
market-result provenance retain the source/date/grid audit.

## Alternatives considered

- A single global lot cannot express200/1 or200/3. Post-fill validation cannot
  legalize a fill already committed by a global-lot broker.
- Rounding total holdings rather than the requested delta changes KEEP and can
  incorrectly suppress legal increases of odd holdings.
- Proportional cash allocation and code sorting change scarce-cash winners. The
  existing raw-order sequence is retained with an explicit new version and a
  discriminating oracle rather than a claim of all-input equivalence.
- Expected sale proceeds or released slots would assume execution success. The
  compiler keeps current occupancy and cash until actual core feedback.

## Consequences

The no-resolver compiler retains `raw_amount_legal_quantity_delta_v2_market` and
its100-lot algorithm. This partially supersedes the quantity/projection domain in
[the pilot note](../../proposed/feature/2026-11-17-portfolio-pilot-bridge.md) and
[the market binding note](2026-11-17-portfolio-market-binding.md); their same-point
and thin-input-reuse decisions remain applicable.
Quantity support does not establish a real raw-feature/mark/pilot runner, complete
historical-fee wiring, formal tax, learning, half-year or economic readiness.
