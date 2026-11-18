# Agent Note: Explicit past-only context source inventories

Status: proposed — supervised extension awaiting its focused validation and independent review

## Problem

A supervised calendar keeps history only for codes that trade somewhere in its
entire main interval. Consequently a context-only H is absent, but adding an H
trade at the future end of that interval makes its historical context reappear.
CS/MKT features for another code at an earlier cutoff can then change. Future-label
filtering is not needed for this violation: the future live-code selection suffices.

## Proposal

Keep the supervised reader mode as the default, including its existing live-code
filter, and preserve source_inventory_v1 fields and hash algorithms. Introduce an
explicit label_free reader mode that retains each code's last 59 context rows
without consulting future main-window presence. It retains short codes and all
in-range trading rows, including the trailing H10 rows.

LabelFreeInventoryConfig has its own versioned field layout, relative/seq60 settings,
explicit dates, complete feature flags and an explicit exclusion policy. It has no
training/validation role, horizon, require_labels or label-valid domain. Separate
plan/build entrypoints produce LabelFreeInventoryPlan and LabelFreeSourceInventory
with schema label_free_source_inventory_v1. The v1 context-only guard remains for
v1; the new schema allows context-only rows only after its separate config checks.
The supervised builder rejects the new plan type. The public projection validates
each exact inventory type against its corresponding configuration snapshot.

The producer uses public inventory plan/build/projection APIs, then
[the owned row-store interface](../../implemented/feature/2026-11-17-label-free-episode-rows.md).
Projection requests all 52 approved raw columns plus code/date/trading and the
volume/TOT_SHARE market inputs, not y or label-valid flags. CS/MKT use the complete
selected context and main frame before per-code transforms. EpisodeSpec and source
dates/schema must agree. Fresh inventory files are audit artifacts; they do not
create a supervised receipt, implicit source role, Dataset resume or optimizer step.

Supervised ParquetDataConfig and BoundRunSpec expose context_membership with
legacy_future_live_v1 as the reproducible default. Explicit past_only_v1 reuses
the same per-code past59 algorithm as label-free selection. Both calendar and
time-filter validate/propagate the mode. The streaming Dataset uses the physical
calendar path for this mode rather than an active-code-derived global cutoff.
It rejects all dataset cache options. Labels, u/base/end, valid main windows and
the excess contributor formula retain their supervised meaning.

Supervised past-only plans/inventories have their own exact types and schema
source_inventory_past_only_v1, preserving real training/validation roles and labels.
They cannot consume a label-free inventory. The mode and inventory schema bind
wide config digest and preprocessing metadata, then the existing generation and
binding identities. Default legacy mode is omitted from canonical cfg metadata,
retaining the v1 layout/hash protocol. Label-free's fixed past-only property adds
no field to its serialized v1 cfg. Mixed inventory/mode/prepared identities reject.

BoundRunSpec propagates the explicit choice to both role configs, with cacheFalse.
Real initialization must explicitly request past_only_v1 and epochs12; patience
remains the existing default10 and RankIC selection remains max. Legacy replay is
not promoted to a no-future-function statement. No training execution follows
from selecting or validating these fields.

## Alternatives considered

- Relabel an existing inventory as RL or disable its context-only guard: rejected
  because those operations disguise the supervised contract or admit invalid v1 data.
- Keep the supervised live set and claim narrower completeness: rejected because
  it preserves the demonstrated backward influence on historical CS/MKT features.
- Build inventory payloads privately in the producer: rejected because the public
  source identity, row, config and IO checks must remain the authority.
- Independent label-free config/types/schema with shared guarded IO: selected so
  the new causal context rule is explicit without changing old serialized inputs.
- Relabel label-free objects as supervised inventories: rejected because both
  provenance and label/window contracts must remain typed and role-specific.
- Silently change the supervised default or reuse its cache: rejected because
  legacy results must remain reproducible and differing context cannot alias caches.

## Consequences

The focused mini compares H-context-only and future-H variants at an early cutoff:
code-local dates/physical ids, candidates and gathered F80 bytes must match. Their
source/projection/store identities and generations may differ and cannot be crossed.
V1 snapshot/hash/schema and default live-selection controls remain separate tests.
Supervised focused cases cover both splits' future-H inputs, unchanged labels and
window eligibility, same-bundle bounded retrieval, cache rejection and typed identity
mixing. Physical ids are source locators, not model information; semantic code/date
and input content, rather than a new source's global offsets/digest, define equality.
CPU execution, real-wide budgets and common initialization require their own grant;
written tests are not evidence of a run. Reports distinguish metadata planning,
decoded projection, owned rows, estimates, actual RSS and logical IO. Source identity
covers metadata/footer and actual selected projection bytes, not source-wide content
or PIT truth. No real market, learning, encoder consumption or economic credit follows.
