# Agent Note: synthetic portfolio actor/core bridge

Status: proposed — implemented pilot awaits independent review; economic validation is outside its support domain

## Problem

The raw portfolio actor needs a short, real CPU account execution path before an
economic experiment can be evaluated. A sampled raw allocation is not an executed
portfolio, and execution constraints must not silently change its probability.

## Decision

The legacy no-resolver100-lot support domain below remains separate from the
[dated quantity and raw-order projection](../../implemented/feature/2026-11-17-dated-quantity-raw-order-projection.md).
That note owns the sourced-grid extension and first-run projection decision;
same-point account identity, raw-action probabilities and actual-state boundaries
described here continue to apply. The old synthetic helper's0.2.1 guard remains.

The bridge consumes core 0.2.1's public predecision callback and passes that exact
snapshot account object to the immediately following orders_for. Run identity,
ordinal, cutoff, ordered windows and reference marks bind every sampled trace.
Fixture clocks establish synthetic input availability only. Core's snapshot
availability_status remains unknown; this is not real-data PIT certification.
The synthetic runner binds every input universe to the complete provider code
set. All candidates are statically admitted under explicit, dated ordinary
100-share QuantityRules and known inputs. Occupancy-only codes outside the
candidate universe are not new-buy candidates. Arbitrary eligibility blacklists
are rejected. Signal-day limit-up/down, suspension and other instantaneous flags
do not establish next-open admission; core uses its actual execution-day bar.

The inventory has the actor's seven declared raw columns. Locked listed shares
remain inside full listed quantity; observed sellable is quantity minus locked. Fixed
equity contains net receivables, unlisted value, and negative independent cashbook
liabilities. Pending cash, reservations and blocked cash are not extra NAV debits.
Signed pending quantity is a feature; unlisted and buy-pending occupancy are
carried separately. Pending cash_amount orders are rejected because their actual
quantity cannot be inferred from a reference mark.

The legal shell converts selected amounts at the same-cutoff mark to target
quantity, preserves KEEP actual quantity, and records each clipped delta in raw
order. It uses core's public affordability and apply_buy helpers and AShareCostModel.
Supported quantities are ordinary 100-share lots with explicit QuantityRule
sources, dates and maxima. New orders are fixed shares with limit_price=None;
actual-price cash, tradability, fees, capacity and T+1 are adjudicated by core.
The quantity budget uses mark times (1 + slip_max) as an estimate only. Slip_max
does not bound an overnight gap, so actual debit can exceed that estimate and
an otherwise submitted order can be rejected for insufficient real cash.
Ordinary core T1 buy locks are guaranteed to unlock before the next scheduled
open. Sell planning and QuantityRule available_shares therefore use current
listed quantity at that execution clock, while the observation preserves current
quantity/locked/sellable unchanged. This permits next-day submission while still
requiring actual next-day execution. It adds no unlisted entitlement shares and
does not support unknown long-term locks or assume arbitrary future releases.

The compiler gives no slot or cash credit for an unexecuted sell. This can buy
less than core's sell-first execution would permit and is a conservative budget
choice. There is no ranking, stop-loss, fixed position weight or timing signal in
the shell. Adapter-only commitments are debit estimates, not real core reserves
or maximum-debit guarantees. Terminal feedback, including partial results, removes
only the corresponding estimate and never credits cash. Partial residuals are not
retried automatically.

The normal daily T1_OPEN runner executes and removes previous orders before
predecision. Its snapshots therefore have no cross-day pending orders. NO_NEW_ORDER
emits no new orders. A defensive RETARGET_BLOCKED_PENDING_NO_CANCEL branch leaves
existing tickets untouched and activates no new target; only detached snapshot
contract fixtures exercise pending-at-predecision, not a claimed reachable core
path. No cancellation API or private pending mutation is used.

Trajectory rewards use log(Vnext/Vpre) with final main-window close NAV. Initial
log(Vpre0/Vinitial) is separate and does not enter the first action return. Buffer
dates supply execution calendar only and are neither sampled nor backfilled.
Raw sample and trace stay unchanged through projection, and evaluate_actions
recomputes the raw probability. A and B copy one synthetic state, both stay eval;
A permits encoder gradients and B freezes the encoder. Prediction heads do not
participate, buffers are checked, and no optimizer step occurs.
Execution fixtures explicitly schedule head settings to reach selected branches;
those are controlled fixtures, not learning. The probability equality and A/B
checks use fixed parameters for both sampling and replay.

## Alternatives considered

- Reconstructing action probabilities from executed weights loses the raw
  conditional sequence and is rejected.
- Crediting expected sales for cash or name slots assumes successful execution;
  preserving actual occupancy avoids a suspended sell opening an eleventh name.
- Treating the pending cancellation API as a prerequisite would add an unreachable
  requirement to this daily T1 support domain. The pilot instead tests the actual
  previous-order execution before the next snapshot.
- Reimplementing approximate costs or lots would diverge from broker behavior;
  the shell uses public core helpers and explicitly rejects other lot domains.
- A price ceiling relative to the signal mark would reject legal gap-up fills
  even when cash and quantity constraints permit them; fixed-share market orders
  avoid adding this price condition. Cash_amount would require an additional
  actual-fill quantity-maximum proof, so the pilot retains fixed shares.
- Signal-close tradability cannot determine next-open tradability. Static
  candidate admission stays separate from the broker's execution-day decisions.
- Requiring current-close T1 locks to be zero before submitting a next-open sell
  would impose an extra holding interval despite the known unlock-before-fill
  order. Planning at the execution clock preserves actual core T+1 enforcement.

## Consequences

This is an integration pilot, not evidence of economic success, real tax budgeting,
half-year performance, parameter neighborhood stability, or learned alpha. It uses
only synthetic windows, calendars, quotes and corporate actions and at most three
decisions. Constant cost configuration, CPU, T1_OPEN and final mark are required.
Missing reference marks, input timing, supported units or static quantity rules
are rejected. Absolute exchange-price bounds are not a bridge precondition for
market orders. Shared CNN's installed core may remain 0.1.3; verification must report
the actual imported core origin and use the separately authorized 0.2.1 source or
isolated wheel overlay. No real checkpoint, data source, database or GPU is used.
