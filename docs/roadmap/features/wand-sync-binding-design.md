# Binding selected wand timing to observation sequences

## Purpose and current state

A selected optical-wand configuration is an explicit capture-level choice recorded by `capture_sync_selections`. Selection does not itself change a pose sequence. The current legacy GUI synchronization path excludes policy time maps, and native tracking reads the `sync_config_id` already stored on `pose_observation_sequences`; `tracking_runs` also records the exact `sync_config_id` used. A producer/sequence sync context verifies source, frame-index-space, camera, common reference and epoch before observations are loaded. This design describes how a future workflow could connect these pieces. It makes no code or schema change.

A sequence is not a live view over the current capture selection. Its observation timestamps and the sync config used to build it form a reproducible input. Existing sequence rows may also have `pose_observation_edits`, and prior tracking runs must continue to describe the observations and timing they actually used.

## When a selection becomes a sequence binding

Two product choices are possible:

| Option | Behavior | Advantages | Risks/cost |
|---|---|---|---|
| Explicit user action | After reviewing a selected capture sync, the user invokes an action such as “build/rebuild sequences using this sync”. The action records its selected config ID and creates new sequence rows (or a new detection/finalization output) bound to it. | Clear review point; selection and ingestion remain non-destructive; easy to explain and audit. | Adds an explicit workflow step; UI/CLI must show why sequence rebuilding is available or required. |
| Automatic after selection | A newly selected config immediately schedules sequence rebuild/rebinding for eligible finalized observations. | Fewer clicks and faster use of accepted timing. | Selection can unexpectedly alter downstream work, race with edits/runs, and make “selected” mean both chosen and applied. Requires stronger lifecycle, cancellation, progress and rollback semantics. |

Recommend **explicit user action** first. Keep selection as a capture-level pointer, and have a separate apply/rebuild action state the target config and affected sequences before making new derived sequences available. If later automation is desired, make it an explicit opt-in policy and retain the same immutable outputs and audit trail.

Never rewrite a sequence's `sync_config_id`, `pose_observations.timestamp_s`, or its producer/index-space provenance in place once the sequence has been used by a tracking run or has edits. Prefer a new immutable sequence version, with a recorded parent/supersedes relationship if the schema supports it. Preserve the old sequence and its edits exactly. For a sequence not yet used or edited, in-place rebinding may appear convenient, but using one rule for all sequences is safer and avoids races; the initial design should still create a new sequence. A new `tracking_run` records the exact sync config and sequence ID it consumed; an old run must never be relabeled to the newly selected config.

## Unsupported frames and excluded intervals

When the selected map marks a frame unsupported (including an excluded interval, gap, contradiction, or uncalibrated domain), there are three policy choices:

1. **Drop unsupported observations from the new sequence.** This matches the current policy reader's fail-closed frame support rule. It may create visible time gaps and fewer poses, but no observation is assigned a fabricated or stale time.
2. **Keep timestamps from the previous sync.** This preserves more rows but mixes timing contracts inside one sequence, and hides which map timed each observation. Do not use this for a sequence advertised as synchronized under the newly selected config.
3. **Keep source observations but flag them separately by consumer.** This preserves diagnostics/raw data but requires an explicit validity status on rows/frames and every reader, tracker and UI to honor it consistently. It is a larger schema and consumer-contract change.

Recommend **drop them from the newly synchronized sequence, while retaining original detection/source data and a per-camera/per-reason exclusion report**. Never silently fall back to the prior sync for just the unsupported frames. The UI should show unsupported gaps and their reason distinctly from “no detection”; tracker input should omit those frames, and tracking results should retain the exact sequence/config IDs so the omissions are reproducible. If users need to inspect unsynchronized observations, expose them as raw/source observations or a clearly separate unsynchronized view, not as valid inputs to the new common timeline.

Edits are attached to sequence/frame identity. Because timing-based dropping changes which observations enter a new sequence, do not copy edits by frame number alone. A future rebuild can carry an edit only when the source detection/frame identity maps unambiguously and the user-visible semantics remain the same; otherwise report it as not transferred for review. Never delete or mutate an edit on the old sequence. Tracking runs keep their sequence and sync IDs and remain reproducible regardless of later selection changes.

## Partial selections and acknowledgement ownership

A partial wand selection can contain explicitly excluded intervals and unknown physical uncertainty. Selection currently requires acknowledgement flags, but acknowledgement is supplied by the caller; it must not be treated as an implied property of the analysis or later sequence builder.

The design question is who owns that acknowledgement: (a) the operator who explicitly selects the partial config, (b) a downstream sequence-application action that asks again because it is a distinct use, or (c) both, with a durable audit record of what was acknowledged at each transition. Recommend the operator owns the initial acknowledgement at selection, while applying it to build tracking sequences displays the exclusions and uncertainty again and records an application-use acknowledgement if project policy requires it. The audit record should bind actor, time, capture, selected config ID, qualification/manifest identity, acknowledged exclusion IDs/reasons, uncertainty status, and the action (selection versus sequence application). Do not infer consent from a config's `partial` status or from an earlier unrelated action. Whether one acknowledgement can validly cover both steps is an operator/product decision.

## UI and tracker behavior

The capture/session UI should distinguish “wand analysis stored”, “configuration selected”, and “configuration applied to this observation sequence”. It should show selected config identity, readiness/partial status, unsupported intervals, and unknown uncertainty. For an applied sequence, expose omitted ranges and enough provenance to inspect them.

The tracker should bind one immutable sync config to a sequence/run, resolve each frame once under that contract, and omit unsupported frames. It must not switch to the capture's latest selection mid-run, time an excluded interval with the prior config, or turn unknown uncertainty into zero. Any future consumer choosing a different unsupported-frame policy must declare it explicitly and carry it through the run record.

## Migration, tests, and open decisions

No migration is proposed here. An implementation may need a new immutable sequence/revision link, a selected-config application record and acknowledgement audit data. Before schema design, inspect whether existing sequence IDs, detection runs and finalization provenance can express the new output without mutating prior rows. Existing `capture_sync_selections`, `pose_observation_sequences.sync_config_id`, and `tracking_runs.sync_config_id` should remain semantically distinct: selected intent, sequence timing, and run-used timing.

Required tests for a later implementation:

- Select a full and partial config; verify selection alone does not modify sequences, timestamps, edits, or runs.
- Explicit apply creates a new sequence with the requested config and stable producer/ledger/index-space bindings; repeat, cancel, and failure cannot partially publish multiple-camera outputs.
- Unsupported gaps/contradictions are omitted with per-camera reason counts; supported frames use the selected config; no frame falls back to old sync.
- Existing edited and tracked sequences remain byte/logically unchanged; edits are never matched by frame number when source identity is ambiguous.
- Old tracking runs retain original sequence/config IDs; new runs store the new ones.
- Partial selection and application acknowledgements are explicit, bound to the immutable config/evidence, auditable, and cannot be satisfied by a stale candidate.
- UI distinguishes analyzed/selected/applied and displays unsupported gaps; tracker behavior matches the declared policy.
- Migration preserves existing rows and defaults old sessions to not-applied, without silently binding historical selections.

Operator decisions before implementation:

1. Approve explicit apply/rebuild as the initial workflow, or require automatic application after selection?
2. Confirm unsupported frames are dropped from new synchronized sequences with reason reporting, rather than retained under old timing or supported by a new per-frame validity model.
3. Decide whether partial acknowledgement at selection is sufficient for sequence application, or whether the application step requires a second acknowledgement; define the required audit record and actor identity.
4. Decide how sequence supersession/versioning should be represented and how edits may be carried when source frame identity is provably unchanged.
5. Decide what the UI should expose for stored, selected and applied configurations before enabling tracking.
