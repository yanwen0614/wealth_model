# Agent Note: CPU readiness under the caller's absolute deadline

Status: implemented — reusable helper and mocked caller contract; real holder wiring is not enabled.

## Problem

Available host memory changes between observations. A readiness result followed by a separate approval or launch cannot establish the resources available at admission. It also cannot reserve memory from other processes. Repeatedly creating an execution identity does not close that observation-to-admission gap.

## Decision

[`scripts/research/resource_readiness.py`](../../../../../scripts/research/resource_readiness.py) provides a stdlib-only CPU observation helper. It receives the holder's existing absolute monotonic deadline. Its local wait deadline is the earlier of that deadline and the helper's wait start plus at most 600 seconds. Waiting consumes the caller's remaining budget; the helper neither creates a new four-hour clock nor changes epoch limits.

The readiness line is 5,100,273,664 available bytes, the existing 4,966,055,936-byte CPU admission minimum plus 128 MiB. Five consecutive observations, at least five seconds apart, are required. At most 120 samples include the initial sample at time zero. A zero-cost unready sequence therefore ends after its sample at 595 seconds without a 121st query. The line, five-sample requirement and five-second interval are fixed; configured time/sample bounds may only shorten the wait.

Configuration types are strict. Booleans do not act as integers; unknown, non-finite, negative or out-of-range CPU observations fail. A genuine integer zero is a known unready observation. API errors emit an unknown CPU value rather than an invented zero. Telemetry errors propagate; no output fallback grants readiness.

Both CPU provider completion and telemetry completion must remain before the local and caller deadlines. Equality with a deadline rejects readiness. The helper checks before polling, after emission, around sleep and before returning its receipt. Deadline failure may retain failure evidence, but cannot return READY.

The Windows wrapper uses only `GlobalMemoryStatusEx` when explicitly called. Importing the module performs no resource observation and imports no model/data framework. The helper has no training launcher, GPU probe, process cleanup or admission retry loop.

The [memory-envelope decision](../process/2026-11-18-real-common-init-memory-envelope.md) retains ownership of the actual-run budgets and original three-sample all-resource admission. This helper does not replace that decision. The caller owns the transition to original admission and actual launch. Unit tests exercise that transition with mocked callbacks; no real controller is wired by this module.

## Alternatives considered

- A separate watcher followed by a new approval and process launch: the result can become stale during that handoff.
- Treating READY as resource ownership or skipping fresh admission: a CPU-only observation cannot establish GPU/disk readiness or reserve host memory.
- Restarting a four-hour timer after READY: that excludes the waiting cost from the declared complete-chain limit.
- Re-entering readiness after original admission fails: that changes a single fresh authorization into an implicit retry policy.
- Repeatedly copying a controller bundle to add waiting logic: reusable source and fake-clock tests give the timing decision one owner without changing frozen execution artifacts.

## Consequences

READY is an observation receipt only. A caller that uses it still needs the original single three-by-five-second GPU/CPU/disk admission, existing source/pin checks and signed execution authority. No model, precision, feature count, universe, dates or resource thresholds are changed here.

Guard and holder timers remain distinct. The helper receives only the holder deadline and cannot read an unpassed guard clock. An external held-holder exit within the unchanged guard's limit remains a separate necessary success condition.

Checks are cooperative: Python cannot interrupt a blocked provider, sleep or output operation. A late return is rejected, while an external supervisor remains responsible for bounded process closure. No memory reservation, RSS reduction or successful real training follows from the helper or mocked tests.
