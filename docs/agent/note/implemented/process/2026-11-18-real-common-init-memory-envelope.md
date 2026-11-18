# Agent Note: Memory envelope for real common initialization

Status: implemented

## Problem

The real F3 common-initialization attempt 0003 completed the full 687,357-row training store, then failed while freezing validation. Its closed actual/root pair (actual 31,296; root 20,188) took 233.625 seconds and performed zero optimizer updates. The observed lifetime peak was 2,715,967,488 bytes, exceeding the 2.5 GiB build cap (2,684,354,560 bytes) by 31,612,928 bytes. This was a build-cap exceedance, not an exceedance of the 3.5 GiB total cap and not an OOM. No data, model, date range or alpha changed. The run's `MAIN_RESULT.json` is at `D:/code/cnn_evidence/real_f3_common_init_20261118_0003/MAIN_RESULT.json`.

## Decision

GO0004 is signed; its authorization JSON is `tmp/real_common_init_run_go_0004.json` (SHA-256 `86c25ee9c3356bbbff538ac5b50b55c29b584cb3adad6ab7adfc274db42ca02e`). For the authorized fresh F3 common-initialization run, use a 3.625 GiB total cap (3,892,314,112 bytes) with the existing 1 GiB training reserve (1,073,741,824 bytes) unchanged. The derived build cap is 2,818,572,288 bytes, 102,604,800 bytes above the observed attempt-0003 peak. Fresh CPU Available memory must be at least the total cap, 3.625 GiB (3,892,314,112 bytes), plus 1 GiB, 4,966,055,936 bytes, across three 5-second samples. Attempt 0003's 5,271,375,872-byte minimum is historical evidence only, not a fresh admission guarantee. The signed authorization does not replace fresh admission; current actual-run completion is unconfirmed.

Keep the native peak guard, final source-identity verification, same-process fresh training and validation builds, and no resume from an old store. Keep the 12 GiB logical-IO, 4-hour, 2 GiB artifact, 32 MiB log and 12,000-update limits. Keep the full fixed F3 protocol unchanged. The [RSS measurement decision](../bug-fix/2026-11-18-projection-rss-current-working-set.md) owns current-working-set versus lifetime-peak semantics; the [initialization entry decision](../feature/2026-11-17-bound-initialization-entry.md) owns the same-process build and consumption lifecycle.

This run-specific envelope is not a global code default. It grants no economic, PIT or tax success and is not evidence of a completed real initialization. The separate synthetic GPU profile does not supply real-data or economic credit.

## Alternatives considered

- Keep the previous 3.5 GiB total / 2.5 GiB build budget: rejected because its 2.5 GiB build allowance is below attempt 0003's observed lifetime peak; the 3.5 GiB total cap itself is above that peak.
- Shrink the model, data or date range: rejected because it changes the fixed F3 protocol.
- Lower the 1 GiB training reserve: rejected because it reduces declared headroom instead of accommodating the observed build peak.
- Disable the native peak guard: rejected because the observed peak remains a hard runtime boundary.

## Consequences

The run-specific build allowance accommodates the observed peak with 102,604,800 bytes of margin while enforcing the declared 3.625 GiB total cap and keeping the 1 GiB training reserve, native guard and fixed F3 inputs. Fresh admission remains required, and this decision does not establish actual-run completion. This run-specific envelope is not a global code default and provides no economic, PIT or tax success.
