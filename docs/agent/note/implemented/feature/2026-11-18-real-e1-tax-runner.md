# Agent Note: real E1 statutory account execution

Status: implemented — an explicit F3 run spec assembles portfolio episodes for one bound statutory CA/tax account pass

## Problem

The referenced portfolio collector originally called the pretax market account runner directly. A real E1 collection or fixed evaluation must carry statutory cash tax and corporate actions through the same account execution that produces its terminal NAV and obligations.

## Decision

`collect_bound_episode` and `evaluate_bound_episode` accept an optional account runner. Omitting it preserves the existing market-bound runner. The E1 runner supplies `run_statutory_ca_backtest` with the exact `BoundEpisodeMarket`, policy strategy, callback and observer. The tax runner owns the sole `CorporateActionContext` and runs one account pass. No pretax result is adjusted afterward.

The `--run-spec` entry point requires a main GO receipt bound to the canonical business-input digest and common-init identity, plus SHA-pinned checkpoint/config assets. The digest retains the authorization path and ID and all business inputs, while setting the GO file SHA and the digest field itself to null to avoid circular hashing. Execution parses the run-spec JSON once, requires the parsed `E1RunSpec` to compare equal to the supplied object, then uses that parsed object as the sole execution input. This preserves JSON value types even where Python equality treats nested values such as `0` and `False` as equal. The digest is computed from the same parsed JSON value, and the computed digest, spec declaration, and digest in the unchanged GO must match before source/model execution imports. It builds label-free split rows through the accepted episode source producer, binds the raw market/HS300/quantity/fee inputs and corporate-action snapshot, and creates a fresh mutable statutory tax policy for every episode. It clones one loaded common initialization into A/B learners and a zero-update C policy, registers four complete training accounts before sampling, and writes E-date tax/NAV receipts alongside collector/evaluator records. Receipts preserve `formal_actual=false` and outstanding obligations.

F3 logical periods retain their configured calendar dates. Benchmark trading dates inside each period define the actual execution start/end; the prior benchmark trading day is the T+1 anchor. Decisions, source rows and tax scope use the actual execution window, while market identity and episode tax receipts retain both logical and actual periods. The HS300 summary uses only in-window trading closes.

Before the first account run, all training and evaluation episodes are checked together. Mutable policy instances must be unique and unused; each initial tax state must be pristine, have a cutoff before its account window, and contain openings for that account. Immutable pristine state baselines and frozen binding scopes are not rejected solely because their object identities are shared.

## Alternatives considered

- Running the existing pretax account and adding calculated tax afterward does not execute tax cash flows or corporate actions in the account that produces NAV.
- Replacing the collector's default runner would change already accepted callers and synthetic behavior; the optional injection preserves those calls.
- Building a second tax-side corporate-action context alongside the statutory runner would create duplicate ownership of account actions.
- Requiring the logical F3 endpoints to be benchmark trading days rejects valid fixed periods that begin or end on weekends/holidays.
- Extending the economic/reporting window to nearby benchmark dates changes the authorized F3 period; the logical dates therefore remain explicit while execution uses only benchmark dates within them.
- Including the GO file hash in the digest creates a circular dependency because the GO contains that digest; omitting the GO's digest check would allow a caller to recompute a modified spec's self-declared digest without obtaining a matching GO.
- Trusting only the caller-supplied spec object would let execution consume inputs different from the file whose digest is authorized; the runner therefore rejects object/file disagreement before external input work.
- Continuing to execute the caller object after an equality check can preserve caller-only Python types that compare equal to JSON-parsed values; the parsed file object is therefore selected before digesting or external input access.

## Consequences

Parameter validation, digest/GO binding, checkpoint hash binding and collector wiring can be exercised with synthetic inputs and zero optimizer updates. A real run reads the explicit source, market and tax assets only after the main authorization check. The runner does not grant RUN_GO or promote candidate tax accounting to formal actual tax results.

The separately authorized [bounded pretax training experiment](../process/2026-11-20-f3-pretax-training-priority.md) uses a private core runner and explicit non-statutory receipts. Its development results do not satisfy this public statutory execution contract or the final actual-after-tax objective.
