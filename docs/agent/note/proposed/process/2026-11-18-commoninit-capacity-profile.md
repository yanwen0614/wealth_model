# Agent Note: Setup capacity observation and OS working-set qualification

Status: proposed

## Problem

Real common initialization has no completed epoch or selected checkpoint.
CPU admission failures do not establish that its declared RSS envelope can be
reduced. The two lifetime releases in the fixed50c source have unmeasured benefit.
The [formal envelope](../../implemented/process/2026-11-18-real-common-init-memory-envelope.md)
continues to own production budgets. This proposal does not replace or edit it.

`build_only=True` removes the internal training reserve and returns before model
creation. Formal model setup checks historical peak plus1GiB internal reserve;
that reserve is separate from the1GiB external Available margin. A smaller
build-only PASS cannot establish smaller full-training requirements.

## Proposal

Keep the candidate experiment named and separate: actual lifetime RSS2.75GiB,
external Available reserve1GiB, candidate CPU4026531840B, optional readiness
4160749568B. Budget1200s includes waiting≤600s, source logical IO12GiB,
artifacts2GiB, disk8GiB and unchanged GPU limits. These are unproven candidate
numbers, not authority, natural demand measurements, or new formal thresholds.

The setup blueprint retains both fresh public-prepared generations, public
bindings and one original F80/T60/bs1024 batch, then original public model,
criterion and empty optimizer/scheduler construction. It explicitly uses
build-only's zero effective internal training reserve and does not refactor
production reserve logic. Random initialization, CUDA context and transfer
would require explicit future real-RUN permission. Train, forward/backward,
step, RankIC and weight publication remain excluded; all objects are discarded
at process closure and cannot be reused for formal training.

Private held monitoring uses lifetime peak from process startup, phase checks,
20ms nominal polling and mandatory post-exit final peak before handle closure.
Unknown, query failure, late closure or observed excess prevents measurement
credit. Sampling is detection, not a bound on allocation/stop latency. A perfect
instantaneous RSS cap is not required for every observation experiment.

The layered candidate separates R=2.75GiB successful lifetime RSS ceiling,
T=2.5GiB OS WS target and K=2.75GiB private commit ProcessMemoryLimit.
The256MiB T-to-R gap is predeclared operating headroom, not a measured maximum
overshoot or extra budget. A new unnamed job permits only the attested actual,
ActiveProcessLimit1, no breakaway, and kill-on-close. Existing-job membership
is rejected before release; no parent/external job is modified or nested.
T/K/flags/getters/membership are checked before heavy imports and source access.
Any failure consumes the attempted authorization without heavy release.

The private-commit domain does not include all resident/shared/kernel/GPU
memory and cannot replace RSS. Pre-assignment operations are not retroactively
examined by AssignProcessToJobObject; record initial private peak and retain
independent lifetime private-peak rejection above K. Final held RSS/private
peak and job commit/counts precede job closure and actual-handle closure.
Real layered configuration and Torch applicability remain unexecuted.

The fixed own-child mechanism result is **failure of the strict32MiB peak
assertion**. SetProcessWorkingSetSizeEx returned success; getter flags6 and
bounds1MiB/32MiB matched, but exit-final peak33562624B exceeded33554432B by8192B.
The experiment stopped without changing parameters or running its remaining
negative case. This is not proof of a generally bounded8192B overshoot.
There is no documented8KiB tolerance, and this result supplies no universal
overshoot bound. It does not prohibit a separately reviewed layered observation.

## Alternatives considered

- Lowering formal admission based on build-only: its reserve/model coverage
  differs, and full gradients/Adam/validation/checkpoint peaks remain unknown.
- Calling20ms terminate-after-observation a hard RSS cap: first allocations can
  exceed the limit before detection; phase checks do not constrain library internals.
- Relying solely on successful hard-WS setter/getter: the fixed small-child
  experiment fails the declared lifetime-peak assertion despite correct readback.
- Replacing RSS with private commit/job limits: these metrics differ. The
  candidate uses them as additional constraints, retaining independent RSS
  success and failure accounting; real job applicability is not yet validated.
- Retuning WS bounds after failure: would adapt the cap to the observation;
  preserve the consumed attempt instead. No new limit attempt is proposed.
- Keeping formal gates and waiting for resources: remains an available route.
  Real allocation-lifetime improvements require separate parity review and
  measurement; reader changes are outside this proposal.

## Consequences and acceptance

Entry identity, one-shot consumption, import activation and held ownership are
owned by the [entry note](2026-11-18-capacity-profile-entry-ownership.md); this note owns the R/T/K observation contract.

Preparation remains `DRAFT_NOT_AUTHORIZED`; CLI rejects real execution pending
frozen QG and a separately signed profile GO. This is a reviewable candidate,
not a universal hard-limit prerequisite or current execution permission.
No parent, foreign process, external job, global-resource API, source or GPU is
used by the small-child experiment. Its64MiB distinct touched-page bound limits
only that experiment's failure cost. Lower observed WS through paging does not
mean natural algorithm savings, lower commit, or a bound on Torch/CUDA/locked
and kernel memory. The external1GiB safety margin addresses supervisor cost,
nonprivate residency and detection/termination pressure; it is not extra allowed
consumption or reserved Available. Maximum scheduling/termination delay and
aggregate host pressure cannot be quantified here and require explicit main/QG
risk acceptance. Even a constrained setup PASS would not prove complete
training capacity or authorize a formal admission reduction.

Microsoft documents the hard-maximum flag as enforcing the WS maximum and
distinguishes working-set resident pages from commit charge. The observed
strict-peak mismatch is retained rather than normalized away.

- [SetProcessWorkingSetSizeEx](https://learn.microsoft.com/en-us/windows/win32/api/memoryapi/nf-memoryapi-setprocessworkingsetsizeex)
- [GetProcessWorkingSetSizeEx](https://learn.microsoft.com/en-us/windows/win32/api/memoryapi/nf-memoryapi-getprocessworkingsetsizeex)
- [PROCESS_MEMORY_COUNTERS](https://learn.microsoft.com/en-us/windows/win32/api/psapi/ns-psapi-process_memory_counters)
- [Private commit counters](https://learn.microsoft.com/en-us/windows/win32/api/psapi/ns-psapi-process_memory_counters_ex)
- [Job ProcessMemoryLimit](https://learn.microsoft.com/en-us/windows/win32/api/winnt/ns-winnt-jobobject_extended_limit_information)
- [Assignment and pre-assignment operations](https://learn.microsoft.com/en-us/windows/win32/api/jobapi2/nf-jobapi2-assignprocesstojobobject)

Independent review must distinguish fake functional coverage, measured own-child
failure, and all unexecuted real setup stages. It grants no actual epoch,
RankIC, economic result, formal reserve change or next execution authority.
