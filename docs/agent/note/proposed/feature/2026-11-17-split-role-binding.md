# Agent Note: Explicit split-role sample binding

Status: proposed — synthetic foundation contract awaiting independent CODE review

## Problem

Supervised training protocol dates and validation-label dates have different
meanings. Relabeling a validation bundle as training obscures that distinction;
extending a validation endpoint into a later split admits unavailable supervision.
Existing v1 canonical outputs and receipts must retain their training-only meaning.

## Proposal

Keep BindingSpec/sample_binding_v1 and its fields unchanged. BindingSpecV2 uses
sample_binding_v2 and adds a required immutable SplitBounds containing label_start,
label_end and endpoint_cutoff. train_start/end retain the supervised training
protocol interval. The same bounds helper governs window and active-contributor
date checks. Bounds satisfy label_start <= endpoint_cutoff <= label_end.

Training bounds stay entirely within train_start/end. Validation label_start is
strictly after train_end; its endpoints cannot exceed its own declared cutoff or
label_end. Context can supply earlier input rows, including training-period rows,
but never a sample label. With u=s+59, base=u+1 and end=u+11, the final eleven rows
have no eligible complete endpoint; future rows cannot be borrowed to fill them.

For the synthetic F3 example, training is 2020-10-01..2021-03-31 and validation is
2021-04-01..2021-09-30. These are distinct bundle roles/generations. This example
does not build a test dataset or consume market data.

Role, version and bounds enter the v2 spec and digest. Only ManifestV2 and ReceiptV2
add their explicit role/scope fields. Legacy manifests and receipts acquire no
nullable fields or validation credit. Consumer binding keeps expected_spec and
generation checks, and requires expected_role explicitly for v2. Public product
replacement cannot change the captured original producer association.

## Alternatives considered

- Accept validation by relaxing the v1 role string: rejected because v1 receipts
  and train_start/end would acquire a different meaning without a new contract.
- Add optional split fields to BindingSpec and all manifests: rejected because
  absent/None fields would change legacy canonical payloads and hashes.
- Explicit v2 subclass and versioned products: selected to share common metadata
  validation while retaining the exact v1 serialization and call compatibility.

## Consequences

V1 consumers can retain their existing call. V2 callers must declare their role,
spec, generation and split bounds; there is no role inference, loader fallback or
persistent resume. Four fixed v1 vectors cover PASS, validation rejection, cutoff
failure and missing-evidence UNKNOWN. Split-role tests also cover context labels,
tail endpoints, nonwindow excess contributors and train/validation substitution.

Source verification levels remain caller assertions. Binding receipts establish
only same-process metadata association, not trainer consumption, optimizer steps,
source/PIT certification, historical checkpoint identity or real training READY.
Loader/shuffle, RankIC, training-loop integration and actual execution belong to
their respective callers; this contract does not implement or certify them.
