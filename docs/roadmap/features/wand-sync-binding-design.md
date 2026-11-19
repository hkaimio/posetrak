# Wand timing configuration binding to sequences, trials and runs

**Status:** binding background. The normative plan is [Predicted wand timing](wand-predicted-timing-design.md): v2, predicted/unqualified timing on by default, immutable run-pinned config use, and exact source-frame retiming. Trial-effective history and shared-decode refinement remain deferred to their implementation increments.

## Existing schema facts

- `pose_observation_sequences.sync_config_id` and `pose_observations.timestamp_s` describe timing used when the sequence rows were built. Preserve them as build provenance.
- `pose_observations` stores `camera_instance_id` and `video_frame` but not `shot_video_id`. `sync_observation_spaces` binds sequence frame spaces to source videos, ledgers and verified index spaces.
- `pose_observation_edits` keys edits by sequence/camera/frame. `tracking_runs` stores the sequence, optional trial and the exact sync config used.
- `capture_sync_selections` is capture-level and is not a trial pointer or sequence rewrite.

## Binding policy

1. Build sequences after a capture sync config exists. Never mutate the sequence config, stored timestamps or time bounds when a later config is used.
2. Capture selection may retain the existing acknowledgement flags, timestamp and optional note. Posetrak has no user identity; do not add actor or audit machinery.
3. At tracking launch, refine the entire requested trial range from the coarse parent, including long occlusions. Prefer to share the exact native decode feeding tracking, tapping full-resolution frames/LED ROIs before resizing. Use a separately measured bounded decode only if no shared frame producer is available.
4. Refinement creates a new immutable child, not an in-place config version. It records parent, trial/range, source/mode/ledger, evidence and qualification. It may narrow unqualified support or add observed evidence, but does not widen the validated prediction envelope without separate qualification/review.
5. Publish a complete child and update a per-trial effective-config pointer/history atomically. Then resolve that pointer and create the tracking run, pinning the exact config ID before tracking begins. A failed/cancelled refinement leaves the prior pointer and configs unchanged. A rerun is the upgrade path.
6. Reader re-times each observation in memory from `tracking_runs.sync_config_id` and exact verified `sync_observation_spaces` source-frame identity. Do so before timestamp sorting/grouping and `ObservationSequence::get_in_range()`. Do not persist new timestamps into old sequence rows.
7. Existing sequences, edits and completed runs stay unchanged. An old sequence can be re-timed under another config only if every frame maps uniquely and verifiably to a source ledger; otherwise use its build-time config or refuse the override. Never infer from FPS or nearest timestamps.
8. Ordinary tracking can consume observed, predicted and unqualified candidate times with visible support status. Strict consumers explicitly filter support classes and report exclusions.

Rebinding/rebuilding sequences in place is not recommended: it would erase which config produced stored timestamps, alter filter-step membership, and risk detaching edits. Timing-only refinement can instead use run-time remapping from verified source-frame identity. If materialized timestamps are later required for an export, create a distinct immutable sequence version with explicit supersession and edit-transfer rules.

A child inherits capture-use acknowledgement only if it preserves source/epoch/reference and narrows or preserves the acknowledged scope. Wider support or changed identity requires review. The canonical note defines UI states, capability negotiation, migrations, transfer/cleanup closure and tests.
