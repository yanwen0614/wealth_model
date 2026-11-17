# Agent Note: Portfolio market binding and common execution lot

Status: implemented

## Problem

An episode account needs existing raw prices, verified execution states, corporate
actions, historical fees and a benchmark under one main-window calendar. Rebuilding
these inputs would duplicate unit conversion and execution semantics. The public
core account API accepts a dated per-side quantity resolver. Source QuantityRule
retains provenance that the neutral core grid does not carry.

## Decision

`backtest/cnn_adapter/portfolio_market_binding.py` retains the existing provider,
state lookup, CA provider and resolvers. It calls the public order-account API,
uses the existing calendar helper with zero buffer, and ends with a main-end mark.
The sole CA route is `account_operations_for_day` with pretax operations.

The entry passes a sourced-rule converter at the actual core execution date and
Side, and retains source_id/effective interval/grid in result provenance.
Submission checks use the prospective execution day. Core owns final quantity
projection, preview and commit; fixed-share cash insufficiency remains native.
The quantity and raw-order version decision is owned by the
[dated projection note](2026-11-17-dated-quantity-raw-order-projection.md).

## Alternatives considered

- A second market producer duplicates the existing reader's price and volume/amount
  semantics and the state lookup's UNKNOWN behavior; the binding reuses them.
- Global lot 1 plus pre/post QuantityRule validation allows native capacity clipping
  to fill a quantity outside the rule. A later exception cannot legalize or undo
  that fill. Post-fill validation is only an audit.
- A duplicated local budget or execution engine would diverge from core preview,
  capacity and actual cash adjudication. The entry uses core's public resolver.

## Consequences

The dated domain includes differing sourced quantity grids. Missing rules fail
explicitly rather than falling back to100. The input identity is caller-declared provenance, not a PIT
attestation. Benchmark calculation reuses the existing same-window helper.
`formal_actual` is false; synthetic account parity does not establish learning,
formal tax accounting, half-year execution or economic success.
