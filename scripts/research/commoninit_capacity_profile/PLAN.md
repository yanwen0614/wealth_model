# Common-init setup capacity profile

Status: PREPARED_NOT_RUN; layered observation candidate awaits independent review and separate GO.
Control: `control_draft.json`, status `DRAFT_NOT_AUTHORIZED`.
Decision: [proposed capacity note](../../../docs/agent/note/proposed/process/2026-11-18-commoninit-capacity-profile.md).

## Frozen inputs and ownership

Production base is commit `50c2956a1b45551b22d9636ce5714cb6ad0944ff`,
tree `30e8edbddb6da004820928bc33d1927c966e38b7`.
No production source, old native/controller, GO13, or implemented envelope is edited.
F3 training 2020-10-01..2021-03-31; validation 2021-04-01..2021-09-30.
Full stock set, past_only_v1, relative F80/T60/H10, FP32, bs1024, seed42.
Source path and original model dimensions are explicit in the draft control.
Both fresh narrow inventories and wide generations must be built in the same process.
No old generation, checkpoint, receipt, or on-disk object is a constructor.

## Execution sequence

`launch.py` implements the executable entry. Current control remains DRAFT;
only a separately signed runtime GO with the committed execution leaf can run it.
Entry/import/ownership decisions are in the [entry note](../../../docs/agent/note/proposed/process/2026-11-18-capacity-profile-entry-ownership.md).

1. Start one whole-chain absolute1200s deadline before verification/readiness/imports.
   CPU readiness is included and at most600s; it does not reserve memory.
   Any future launch requires new authorization and frozen source/control bindings.
2. Candidate admission: CPU Available4026531840B; readiness4160749568B if the
   original128MiB margin is retained. Original GPU free1073741824B,
   GPU reserved peak5905580032B, disk free8589934592B remain candidate gates.
   `admission.py` supplies the lazy native provider and checked fresh3x5 loop;
   neither native admission nor T/K is exercised by PREPARE verification.
3. Create one fresh base/venv actual process; use its existing Popen handle.
   Its stdlib prefix publishes nonce/job/PID/creation/image/direct-parent identity.
   The private launcher duplicates that owned handle, compares all fields and samples lifetime
   RSS/private-commit peaks. Before ACK it rejects any existing job, creates its
   own unnamed job (process-commit K=2952790016B, ActiveProcessLimit1,
   flags8456/no breakaway/kill-on-close), assigns only actual and verifies job
   getters/membership/counts. It sets WS minimum1MiB/maximum T=2684354560B,
   flags6, verifies exact getter values, then ACKs. No silent fallback.
   Before actual ACK, the launcher transfers an actual-handle duplicate to the
   outer, which attests it and durably accepts. Timeout stops held actual before
   launcher; kill-on-close adds protection without supplying missing native proof.
   Heavy imports/source/CUDA follow release. All these real configuration calls
   remain unexecuted; fake adapters/layout tests supply only functional credit.
4. `prepare_bound_initialization` performs device initialization, fresh train
   narrow/wide, fresh validation narrow/wide, public binding and loaders.
   Private phase wrappers check before/after each public phase; the original
   ledger and source build checks remain in force. These are sampled checks.
5. Keep the resulting PreparedInitialization and both generations strongly live.
   Prepare original loader order; collate one real1024x80x60 training batch,
   retain CPU batch and CUDA payload, and use public model/criterion/optimizer/
   scheduler factories. No Trainer instance or train call is made.
   Model/criterion/module forward, Tensor/autograd backward/grad, AdamW.step,
   Trainer.train and torch.save are denied during this blueprint's setup.
6. Before every explicit setup allocation boundary, check absolute deadline and
   historical peak; maintain20ms held-history polling independently. Final peak
   must be queried after observed native exit, before closing the handle.
   Separate private-commit and job-commit counters remain separate from RSS.
   Late closure, unknown/error, native nonzero or any cap excess is failure.
   After held exit, final RSS/private peak and private-job peak/counts are read
   before closing the private job and then actual handle. Count violations fail.
   Measurement closure alone never permits a capacity success seal.
7. `closure.py` combines completed setup facts, readiness/admission, sourceIO,
   whole-root artifacts, GPU records, both held native0 exits and final RSS,
   private and two job commit domains into an observation under specified T/K.
   Consumer acceptance also requires an independently held entry-process native0
   and timely exit with matching binding/identity. The entry does not self-attest
   that exit; a seal alone is insufficient. Any late/failure marker rejects it.

## Runtime assets and command

The prepared `materials.json`, production43 binding and runtime GO draft are
review artifacts under `tmp/capacity_profile_entry_0002_frozen_v3/`. The draft
status is `DRAFT_NOT_AUTHORIZED`, so executing it does not authorize a run.
Main supplies execution commit/tree in a new external GO after precise commit,
without rewriting source to its own future commit. The prepared material hash
binds source/controller files and fixed library versions; no env fallback exists.

Command shape (DRAFT_NOT_AUTHORIZED; do not execute during PREPARE):

```text
<absolute-base-python> -I -S -B <absolute-launch.py> --go-file <new-runtime-GO.json> --go-sha256 <raw-GO-sha256>
```

The caller must independently hold that entry process for consumer acceptance.
`closure.consumer_acceptance` checks its binding, identity, native exit and
exit time against the seal and `OUTER_HELD.json`. It does not accept tmux pane0.

## Measurement and budgets

Candidate actual lifetime RSS ceiling2952790016B; external Available reserve1GiB.
Logical source IO≤12GiB, artifacts≤2GiB; wait included within total≤1200s.
Candidate cap is predeclared and may fail; no adaptive cap/retry/refund.
`build_only=True` is explicit: public prepare applies **zero effective internal
training reserve**. The declared1GiB remains in the spec as provenance; it is
not applied during profile build. This is setup-only, not formal training.
Formal production continues historical peak+1GiB internal reserve; neither
formal RSS3892314112B nor CPU4966055936B/readiness5100273664B changes.
Setup omits gradients, Adam states, full validation accumulation, checkpoint
save/reload and selected-model behavior. Fresh formal execution must rebuild
everything; retained profile objects cannot be reused.

## Layered observation and residual risk

20ms detection has no deterministic bound on an allocation between polls.
Phase checks do not bound internal library allocations or locked CUDA pages.
The fixed own-child experiment set32MiB maximum, getter flags6/bounds correct,
but exit-final historical peak33562624B exceeded33554432B by8192B.
Two children completed native0; remaining negative case was not launched.
No parameters were changed and no mechanism retry is authorized. The strict
trial remains FAIL; native0 cannot change it. No official8KiB tolerance exists.
The small64MiB touched-page bound controls that experiment's failure cost only.
It does not bound Torch, commit, GPU or kernel memory. A separate layered setup
observation may be considered after QG; perfect allocation-before-use RSS
enforcement is not a universal prerequisite. R=2952790016B is the successful
lifetime RSS ceiling. T<R has predeclared256MiB operating headroom, not a
derived overshoot bound or extra spend allowance. K controls a different
private-commit domain; it cannot certify RSS/shared/locked/kernel/GPU memory.
ProcessMemoryLimit does not retroactively examine pre-assignment operations;
record pre-assignment private peak and reject observed lifetime private>K.
The external1GiB safety margin addresses supervisor overhead, nonprivate
residency and detection/stop pressure. Available is not reserved, and neither
maximum polling gap nor aggregate host pressure during stop is established.
20ms is nominal, not a scheduling/termination latency guarantee. These residual
risks require main/QG acceptance, not a fabricated deterministic overshoot bound.
Paging-constrained success means RSS/commit/time under the specified T/K.
It is not natural source savings. Formal runs without the same constraints
cannot use it to lower admission; setup does not prove training-state capacity.

## Quality-gate entry

Review only this frozen package, its test file, proposed note and evidence pins.
Author fake tests import no production model/data/Torch and read no formal data.
The RED stub failure, mechanism failure, and GREEN closure receipts are separate
immutable evidence. Do not rerun ws_probe.py: its directory is CREATE_NEW and
its one mechanism attempt is consumed. Main assigns the original Sol reviewer.
Entry tests have a separate120s/256MiB fake/prefix budget and120s/1GiB static
budget. Prefix-only real children query only own identity/job membership/memory;
their observed context is not future Torch/TK compatibility. Earlier component
30/26 suites and the WS trial are carried, not rerun by the entry suite.
Independent test/tool budgets require their own explicit accounting.
