# Agent Note: Label-free episode row store

Status: implemented — explicit-frame data layer and bounded synthetic CPU integration accepted

## Problem

Future-label validity is not a causal daily decision domain. A new code can have
exactly sixty historical rows without a future return; the last H10 decision dates
also lack future labels. Dropping either category changes the RL observation domain.
Duplicating the relative transformation would allow supervised and episode inputs
to drift, while materializing every window multiplies row memory by sixty.

## Decision

reader.transform_relative_group exposes the current raw→RelativeScaler→CS/MKT
neutral-fill/concatenation→float32 operation, preserving supplied code row order.
Its caller supplies already computed full-cross-section sidecars. The supervised
relative branch delegates to it; other normalization branches retain their logic.
Strict episode-domain validation belongs to the new interface, not this helper.

freeze_episode_rows accepts only an explicit DataFrame, ProjectionIdentity and
EpisodeSpec. The projection declares complete_trading_cross_section and a physical
source-row upper bound. This is a caller assertion, not a new source producer or
an existing supervised source role. Required context flags identify pre-start
rows exactly, with at most 59 per code. Main rows stay within the declared episode.
Nontrading rows are filtered; CS/MKT then use every remaining row, including context
and codes without model windows. Labels/label-valid flags are neither computed nor
stored. Short codes remain in the owned row inventory.

The store owns immutable bytes for dates, physical identities, context and F80
features, with immutable code/offset tuples. Properties reconstruct new read-only
views. Its identity binds projection, episode, schema, preprocessing configuration
and ordered row/feature content. Each freeze creates a fresh process-local generation.
Public store/ref construction and dataclasses.replace are rejected; refs capture
the exact owning store. These are supported-API constraints, not reflection/native
write or monkeypatch protection, and require no global identity registry.

day_refs(cutoff,codes) selects the latest sixty code-local rows at or before cutoff.
Context cannot end a decision window. Unknown codes, insufficient history and
context-only codes have explicit reasons. A stale historical window remains usable
for a held code but is excluded from candidates and reports no_current_trading_row.
Candidates require a noncontext trading row exactly on cutoff and sufficient history.
This separation prevents supervised future flags from defining the daily universe.

gather(refs,max_windows) validates owner/generation/code/local bounds/cutoff, rejects
duplicate code windows, then copies only B windows to [B,80,60] float32 NumPy output.
Different cutoffs sharing the same stale code window are also duplicates within one
gather. Four episodes can retain the same store and gather separately without cloning
all windows. Output mutation cannot modify the store or retain an encoder graph.

## Alternatives considered

- Reuse supervised valid_starts: rejected because future labels exclude IPO/tail rows.
- Copy the scaler/CS/MKT algorithms into episode code: rejected because output parity
  would become dependent on maintaining two transformation implementations.
- Store every episode window or duplicate the row store per episode: rejected because
  bounded gathers supply the required payload with O(rows×80) persistent storage.
- Global ref authorization registry: rejected because factory-only immutable refs and
  same-store capture satisfy the normal public API scope without global mutable state.

## Consequences

Synthetic build_groups F80 golden bytes provide an independent transformation check.
Caller frames and returned views/tensors are untrusted mutable aliases, never backing
storage. This API does not open parquet, establish market completeness/PIT, change
training/validation require_labels, implement a market, rollout, reward or MC update,
or certify real-source encoder/training consumption. The accepted bounded synthetic
CPU integration checks actual DataLoader→Trainer consumption and episode F80 parity;
it does not run an MC update. Its supervised allowance is used. Real source production,
fresh production initialization, GPU execution, half-year learning, source PIT and
economic success remain outside this acceptance.
