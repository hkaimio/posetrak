# Predicted-time support and trial-refined wand timing

**Status:** design proposal following operator approval of a predicted-time support class. Documentation only; no code or wire change is made here. This is the normative design for predicted frame timing, sequence binding, refinement, and acknowledgement. It supersedes conflicting recommendations in `wand-whole-take-timing-design.md`, `wand-timing-api-refinements.md`, and `wand-sync-binding-design.md`; those remain historical evidence or API context.

## Goal and evidence boundary

Every frame in a selected camera take should have a time estimate and support/reliability statement, including frames where the wand is occluded. The value is the shared timeline used by tracking, not automatically physical exposure-time truth. Direct LED evidence, model prediction within a tested envelope, and prediction beyond that envelope remain distinct. Unknown physical, shutter, exposure, and shared-reference uncertainty stays unknown, never zero.

Current evidence is modest. Endpoint-only refits changed sampled times by about 0.004–0.039 ms at tested distances up to 18 s from anchors. Pairwise relative offsets had p95 differences around 0.2–0.25 ms where comparisons existed. These are internal optical/model-consistency checks, not physical error measurements. They do not qualify prediction inside the 13 s camera-02 no-signal interval, or any 30–60 s blackout bracketed by anchors. Some earlier selected-window residual checks were made 18?36 s from a training window, but they are not blind gap tests. Separate endpoint-only refit sensitivity evidence reaches 18 s; this is a candidate study limit, not a certified accuracy bound. Evidence: sync-device `artifacts/repository-admission/step35-report.md` and `D:/mocap/sync-device/doc/wand-capture-20261118-results.md`.

## Estimate and support model

For each source-qualified native frame in a camera/video PTS domain, a query returns:

```text
FrameTimeEstimate {
  candidate_time_s,
  support_kind: observed | predicted | unqualified,
  model_id, config_id, source_id, native_frame_id, pts_domain_id,
  reference_id, epoch_id,
  nearest_anchor_ids[], nearest_anchor_distance_s,
  bracketing_anchor_span_s?, tested_distance_limit_s?,
  camera_mode_and_profile, optical_consistency_summary?,
  physical_uncertainty: unknown, systematic_uncertainty: unknown
}
```

`candidate_time_s` is required whenever the selected config has a finite candidate affine mapping for that video domain. Lack of optical observations alone does not drop a frame. Frames get predicted or unqualified estimates. If no source-bound clock candidate exists, the configuration is unusable for that camera and run admission fails; do not invent time from nominal FPS or another camera.

`observed` means the frame's own accepted optical evidence supports the model under existing observed qualification. `predicted` means a clock model supplies a candidate without direct frame evidence, within tested conditions for that camera mode/reference. `unqualified` means a candidate exists but the distance/gap or evidence conditions exceed the envelope, or a non-fatal ambiguity prevents qualified prediction. Qualification is derived from `support_kind`; do not duplicate it in a `qualification_status` field. Hard source/domain/epoch contradictions refuse the config/run via a refusal result; `invalid` is not a per-frame state. This is not an ordinary occlusion.

Qualification is condition-specific:

- For interpolation gaps, record both nearest-anchor distance and full bracketing gap. A gap qualifies only when gap length, anchor placement and camera/reference/profile conditions have passed held-out tests at least as difficult. Bracketing evidence is required; one-sided tests do not imply interior validity.
- Extrapolation beyond the first/last anchor is separate and needs endpoint holdout tests. Do not reuse an interpolation limit as an extrapolation limit.
- Per-camera envelopes key camera mode, decoder/detector profile, model/reference, epoch and validation set. Per-camera-pair relative envelopes are qualified independently; two individually qualified cameras do not imply a qualified relative offset. Pair qualification requires joint-overlap anchors bracketing the pair query and a separately held-out maximum full bracketing gap, inclusive at the tested limit. This pair limit is independent of each camera's envelope; fixture coverage includes cameras whose individual limits pass while the pair joint-gap limit fails.
- Publish empirical p50/p95/max held-out consistency residuals and sample counts as validation summaries, not per-frame error bars or probabilistic confidence intervals. Physical accuracy stays `unknown` without independent timing truth and a covariance/systematics model.
- Up to 18 s currently has endpoint-refit evidence in some samples. That is not yet a shipped prediction allowance. The camera-02 13 s no-signal span and 30–60 s occlusions remain unqualified until directly tested.

Strict consumers declare acceptable support classes. Ordinary tracking accepts observed, predicted and unqualified candidates after capture-use acknowledgement, with reliability visible. Extrinsics/other strict consumers filter to their declared classes and report ignored windows. No policy silently treats unqualified as observed.

## Whole-take qualification

A capture config may be selected for tracking only when its candidate models establish the required common relative timeline:

1. Validate source hashes, camera/mode/intrinsics, canonical ledger, native PTS/time-base segments and producer index-space bindings.
2. Resolve coarse code epoch and fine-cycle uniqueness per camera; require shared compatible epoch/reference. Coarse-only, unresolved alias, incompatible epoch, unbound source, malformed PTS and hard contradictions remain refusals.
3. Distribute anchor windows over the take. Report anchor times, bank/camera, selected/omitted windows, largest unanchored span and whether the requested trial range is bracketed. Sparse scan samples do not prove intervening visibility.
4. Run leave-one-anchor-window-out refits and held-out-gap tests. Refit without whole windows/gaps, then evaluate withheld evidence without refitting on it. Record residuals, clock movement, cycle errors and tested distance/gap; validate per camera and per pair.
5. Require a connected camera graph over capture and trial range. A brief connected overlap does not qualify every long gap.
6. Keep contradictions explicit. They split/invalidate affected prediction under a defined rule; they are not normal occlusion. Chapter boundaries, PTS resets and mode changes start new domains.
7. For every modeled native frame, emit a time and support label. Report observed, predicted-qualified and unqualified counts/ranges/reasons. Unselected or unexamined frames are not evidence of optical absence.

The clock is affine and anchored by coarse/fine observations. On wand reacquisition, compare fresh LED phase to the prediction: agreement adds evidence; disagreement flags/splits or invalidates affected prediction and may make the config unusable. Never silently bend historical configs.

## Wire, storage, migration and reader compatibility

The current `posetrak.time-map.v1` / `policy-time-map-v1` is observed-support oriented; normalized intervals use values such as `observed-supported`, `interpolated`, `extrapolated`, and `invalid`. Predicted support must be a versioned extension, not an implicit reinterpretation.

- Add a versioned support representation and required capability `predicted-time-support-v1`. Wire intervals carry candidate model linkage, support kind, anchor refs, distance/gap and tested-envelope identity. Hard validation failures refuse the config/run rather than becoming a frame state. Detailed validation/evidence refs belong in immutable qualification/manifest data, not duplicated per interval.
- Version the wire schema with the new support semantics. Update JSON schema, Python and C++ typed values/validators, normalized SQL IO, and CLI inspection together. Capability negotiation must happen before intervals are interpreted. Readers lacking the capability refuse the whole config with an actionable error, including review/import paths that interpret timing.
- Keep current observed-only candidates immutable with unchanged IDs and meaning. A predicted config is new and immutable, with parent ID/content digest. Refinements are child configs. Do not convert old candidates in place.
- Extend schema-driven transfer and cleanup closure for support-evidence/lineage tables. Transfer must retain parent/child configs, qualification, validation manifests, ledgers, acknowledgement and trial-effective binding. Add export/import round trips and delete-closure fixtures. External media stays referenced by content hash under existing lifecycle rules.
- Use the next available session migration at implementation time (inspected baseline is schema 78); do not pre-assign a migration number.

A `FrameTimeEstimate` preserves unknown physical uncertainty and systematics. `predicted` does not mean observed, certain or within a physical error bound. Consumers requiring a qualified physical error bound continue to refuse until that separate capability exists.

## Sequence timing and tracking-run binding

### Existing identity and provenance

In the inspected schema, `pose_observation_sequences` stores `id`, `shot_id`, `sync_config_id`, and `time_start_s`/`time_end_s`. Its `sync_config_id` means the config effective when the sequence was built and its stored `pose_observations.timestamp_s` values assigned. Each pose row identifies sequence, camera, integer `video_frame`, person and source, but has no source-video ID. `pose_observation_edits` keys edits by sequence/camera/frame. `sync_observation_spaces(sequence_id, shot_video_id, ledger_id, index_space_id, verification_json)` binds sequence frame spaces to exact sources and ledgers. `tracking_runs` already stores `observation_sequence_id`, `trial_id`, and the run's `sync_config_id`.

Resolve every observation through `sync_observation_spaces` and exact source/ledger/index-space validation. Map camera/frame to exactly one source video and canonical frame. Zero or multiple matches refuse an override. Never infer video from FPS, nearest timestamp, sort order or camera name. If current sequence constraints cannot prove uniqueness, a future schema must add an explicit source-video/frame-space key per observation; do not guess.

### Approved binding policy

1. **Build-time provenance is immutable.** A sequence is built after a capture sync config exists. Its `sync_config_id` says what timed the stored rows. Do not rewrite its timestamps/config or time bounds when a later config is selected.
2. **Acknowledge once at capture use selection.** The operator selects a qualified capture config after seeing coverage, predicted/unqualified ranges and unknown physical uncertainty. Persist an append-only record bound to actor, time, capture, exact config, qualification/manifest digest, policy version and acknowledged warning/range summary. Selection alone is not acknowledgement.
3. **Maintain a trial-effective config pointer/history.** Capture-level coarse timing is the parent. At tracking launch, refine the requested trial range using that parent, then set the trial's effective pointer to the coarse config or a complete refined child. This is not a sequence rebuild/rebind.
4. **Create the child before tracker time grouping.** Prefer a tap on the same native decode used to produce tracking/pose data: consume exact full-resolution frames or bounded LED ROIs before resizing, reusing the frame ledger. The refiner spans the whole trial, including long occlusions, uses the parent model/epoch as prior, and writes a new immutable child with parent, trial/range, source/mode/ledger hashes, selected/omitted windows, evidence hashes, qualification and per-frame support. It may promote predictions to observed on accepted direct evidence and narrow unqualified ranges. It cannot widen the parent's validated envelope without separate qualification/review. If no common decode boundary exists, use a bounded second pass and measure it separately.
5. **Publish, point, then pin.** Atomically publish a complete child and update the per-trial effective-config pointer/history. Resolve the pointer and validate membership, capability and acknowledgement before tracker execution; create `tracking_runs` with the exact effective config ID at run start. A run never follows later pointer changes. If refinement fails/cancels, leave the old pointer unchanged; use the acknowledged parent only if its policy allows, otherwise refuse. Never consume partial child output.
6. **Re-time in memory by source frame identity.** The reader takes `tracking_runs.sync_config_id`, resolves every row through the verified sequence space, and asks the run config for its estimate. Apply the time in memory before sorting/grouping and before `ObservationSequence::get_in_range()` partitions filter steps. Revalidate order. Keep stored timestamps and sequence provenance unchanged. Ordinary tracking uses observed, predicted and unqualified times with status available to diagnostics; strict consumers filter explicitly.
7. **Preserve sequences, edits and runs.** Existing sequences, their `pose_observations`, `pose_observation_edits`, and completed runs remain unchanged. A legacy sequence may be re-timed under override only when source-frame mapping is exact, verified and unambiguous for every row and covered by the run config. Otherwise use its build-time behavior or refuse the override. No FPS/nearest-time guess. Rerunning to upgrade creates a new run pinned to the latest effective config; old runs remain reproducible.

### Why not mutate/rebind sequences?

Changing `pose_observations.timestamp_s`, sequence `sync_config_id`, or time bounds erases which config produced stored times and can change filter-step membership for existing consumers. Rebuilding/rebinding adds edit-carryover and partial-publication risks without being necessary for timing-only refinement. Runtime re-timing by verified frame identity preserves source detections and edits, while each tracker run pins the config it uses. If a future export needs materialized refined timestamps, create a distinct immutable sequence version with explicit parent/supersession and edit-transfer rules; never change an existing one.

### Effective-config pointer and acknowledgement inheritance

Use normalized per-trial config history plus a current pointer. The pointer may name the capture parent until refinement succeeds, then a child. Child publication and pointer update are atomic; failure leaves the previous pointer. A run resolves and pins before consuming observations.

The capture-use acknowledgement covers the selected config's declared predicted/unqualified scope. A child inherits it only if source, epoch and reference stay fixed and its result narrows or preserves the acknowledged scope. A child that widens support, changes the envelope or changes source/epoch/reference needs review. Always record exact child and run IDs even when acknowledgement is inherited.

## UI and acknowledgement

Show distinct states:

- **Analyzed:** immutable coarse/refined evidence exists; display sources/modes, cameras, anchors, observed/predicted/unqualified spans, tested distance and empirical residual summaries.
- **Selected for capture use:** acknowledgement is bound to exact config and qualification. Show actor/time, acknowledged uncertainty and unqualified spans. Changing selection never rewrites history.
- **Effective for trial/run:** per-trial pointer names parent or child; each run pins its config when created, unaffected by later pointer updates.

For each frame/range show support kind, distance to nearest validated anchor, bracketing gap, tested-distance status and that residuals describe optical consistency, not physical accuracy. Unqualified spans are visible warnings; ordinary tracker inputs do not drop them. Strict consumers state which classes they accept and report exclusions.

A child inherits acknowledgement only if it preserves or narrows the acknowledged envelope and source/epoch/reference. Wider or materially changed support requires fresh review. Acknowledgement is not an accuracy claim.

## Two-stage workflow

**Ingestion:** sparsely scan the entire finalized capture and decode enough windows for coarse common epochs. Create the immutable capture-level parent. Select it only after reviewing coverage/caveats. Every modeled frame gets a candidate estimate and support label, despite sparse anchors.

**Tracking start:** use trial bounds and coarse times to plan additional windows throughout the complete trial interval, including gaps. Prefer the shared tracking decode before timestamp grouping. Validate new evidence against the parent. Store a complete child without overwriting parent/earlier children; update the trial pointer and pin the run. Use a second decode only as a bounded fallback, with wall-time/RAM measurement. A rerun is the upgrade path.

## Qualification gaps and required data

No result currently qualifies long-gap prediction. The 13 s camera-02 no-signal span is not bracketed by independent observations within it, and no controlled 30–60 s blackout has valid anchors on both sides. To expand the envelope, use a stationary wand and same camera mode/target/profile; record clean pre/post anchors around deliberately blocked intervals at graded lengths (e.g. 10, 20, 30, 45, 60 s), reserving another anchor window for holdout. Repeat across cameras and pair overlaps to preserve graph connectivity. Refit without holdout, predict the gap, then evaluate withheld phase/cycle evidence without refitting. Report rate/offset movement, per-camera and pair residuals, coarse-cycle agreement and reacquisition discontinuity. Only lengths/distances no harder than successful tests qualify. A moving real take is useful external-validity evidence but does not replace controlled stationary gap tests.

## Staged implementation plan

Approximate size: S focused, M subsystem, L storage/readers/tracker/UI. Each stage preserves old observed-only configs and does not silently enable automatic selection.

| # | Increment / demonstration | Scope | Exit gates | Review |
|---:|---|---|---|---|
| 0 | Contract/fixtures: estimate/support, anchor distances, unknown uncertainty, immutable lineage and build-vs-run binding | Docs/fixtures, S | Golden cases: observed, predicted through tested 18 s edge, just-beyond unqualified, bracketed gap, one-sided extrapolation, contradiction, PTS reset, ambiguous epoch and exact source mapping. Same expected values/reasons consumable by Python/C++. | Review vocabulary and fixtures |
| 1 | Versioned wire/storage and safe readers | JSON schema, Python/C++ types, capability gates, migration, normalized IO, transfer/cleanup closure; M/L | Python/C++ round trip; old-reader emulation refuses before intervals; old observed-only maps retain meaning; migration preserves IDs; import/export and transfer/delete closure retain lineage/evidence/ack/pointer; uncertainty remains unknown. | Review wire/migration before coding; migration fixture before merge |
| 2 | Compiler and whole-take qualification | Existing bundles to predicted parent, M | Deterministic output; separate interpolation/extrapolation rules; leave-window/gap-out tests; camera/pair envelopes; epoch/cycle and connected graph checks; contradictions/domains refuse or stay unqualified; no physical-accuracy claim; Python/C++ golden parity. | Review envelope labels/refusals |
| 3 | Run-pinned config and reader re-timing | Python/C++ sequence loaders and tracker launch, M/L | Run config used before sorting/get_in_range; exact verified source-frame resolution; stored sequence timestamps/config unchanged; ambiguous mapping refuses; support metadata preserved; old run replays old config; edits untouched; rerun makes new run. | Review provenance and API |
| 4 | Trial pointer and shared-decode refinement | Trial config history, orchestration/ROI tap, M/L | Full trial refinement before time grouping; shared-decode path has exact ledger/PTS equivalence to reference pass; atomic child+pointer; cancel/failure preserves prior pointer; child immutable; fallback second pass measured against budget. | Review lifecycle/fallback |
| 5 | Acknowledgement and reliability UI | UI/API/audit, M | Analyzed/selected/effective states distinct; acknowledgement binds actor/time/config/qualification; inheritance only for preserved/narrowed envelope; wider support asks review; per-frame status shown; normal tracker consumes all estimates; strict consumer filters visibly. | Review copy/UX |
| 6 | Expand long-gap qualification | Capture protocol/held-out analysis, M | Controlled bracketed blackout series with unused holdout, each camera and connected pairs; demonstrate reacquisition; increase max only to validated cases. Failed tests leave spans unqualified. | Review captures/proposed limit |

Pause at any stage with observed-only maps still usable. Predicted values do not become a default consumer contract until stages 1–5 pass and the operator reviews the behavior. Validated maximum gap may remain below 18 s.

## Decisions and remaining questions

Approved direction: no apply/rebuild step; sequence build timing stays provenance; each run pins the config it uses; frames are not dropped merely for missing optical evidence; ordinary tracking receives unqualified candidate times with reliability visible; strict consumers filter explicitly; one acknowledgement is bound to capture-config qualification at selection.

Recommended details to confirm before implementation:

1. New top-level `posetrak.time-map.v2` or versioned support object in v1 with required-capability refusal? **Recommend v2**, since semantics/readers change materially.
2. Per-trial effective config as a field on `trials` plus history, or normalized history with current pointer? **Recommend normalized history and one current pointer keyed by trial.**
3. Which principal is recorded for acknowledgement (`user_id`, authenticated session principal, or explicit operator label), and should an envelope-expanding child require new acknowledgement? **Recommend authenticated principal, else explicit label; new acknowledgement only if child widens acknowledged scope or changes source/epoch/reference.**
4. Should predicted support be selectable immediately or shipped opt-in while default selection remains observed-only? **Recommend opt-in until controlled gap qualification demonstrates the intended envelope.**

These product/schema choices do not block fixture work, but should be settled before migration IDs or selection tables are fixed.
