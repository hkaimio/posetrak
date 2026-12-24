# Optical synchronization integration

## Problem and decisions

Independent cameras need a common timeline before their observations can be
combined. A list of frame/time anchors can describe an offset and a rate, but it
cannot identify which decoded image an integer names, distinguish measured timing
from interpolation, or say that an occlusion or clock reset makes an interval
unusable. Treating a missing anchor as permission to use FPS can therefore produce
plausible timestamps for the wrong images or unsupported periods.

A **policy configuration** stores frame identity, a clock mapping, its evidence,
permitted support and uncertainty together. Its counterpart, a **legacy-anchor
configuration**, retains the existing anchor/FPS interpretation. Consumers declare
which format they understand; a policy configuration is never converted to an
empty list of anchors. Synchronization establishes a common relative time origin;
it does not require UTC or a calibrated absolute shutter time.

The tracker assigns one time to all observations from one camera frame. For
optical timing, that time represents the beacon's effective image response. The
tracker propagates and updates one state per frame, so per-pixel times would need
a different state-propagation and relative-measurement model. Unknown sensor-row
offsets, exposure-centre offsets and optical response delays remain unknown;
clock-fit covariance alone is not total physical synchronization uncertainty.

The session database contains the timing configuration, frame identities,
producer registrations, observations, edits, calibration and tracking inputs.
Numerical consumers can operate after videos and analysis caches have gone away.
It does not contain a complete copy of every video image: decoding, detection,
scrubbing and image-based editing require retained media. Stored crops can cover
some views, but do not establish a complete video archive.

Posetrak owns the generic clock contract, persistence and frame identities. The
optional sync-device decoder supplies optical measurements and qualification
evidence. Posetrak owns result conversion at its import boundary.
The [policy API](policy-time-maps.md) describes the typed queries and their
JSON boundary. [Legacy sync JSON](../sync-metadata-format.md) and the
[video synchronization guide](../user-guide/synchronizing-videos.md) describe the
anchor-based workflows; their FPS fallback is not a policy-timing rule.

## Data flow and file access

```mermaid
flowchart TB
  C[Camera capture] --> V[Retained chapter files]
  V --> I[Ingestion: import calibration, hash, decode, build frame ledger]
  X[Registry and calibration or geometry inputs] --> I
  I --> A[Shared marker observations and optional optical analysis]
  A --> R[Neutral optical result: temporary JSON or in-memory data]
  R --> P[Posetrak validation and clock compilation]
  I --> DB[(Self-contained session database)]
  P --> DB
  DB --> D[Detection and finalisation: image-ingestion work]
  V --> D
  D --> DB
  DB --> T[Tracking and numerical analysis: database only]
  T --> DB
  DB --> G[GUI: metadata, timing, observations and 3D results]
  DB --> Q[GUI: image review, scrubbing and keypoint editing]
  V --> Q
  Q --> DB
```

| Activity | External inputs | Persisted result |
|---|---|---|
| Capture and collection | Camera files and camera-control connections | Video locators, collection/provenance records |
| Timing ingestion | Video bytes, optional decoder/profile and transient analysis/index/intensity files | Verified frame ledgers, translations, clock models, support, policy and reference evidence |
| Detection, re-detection and finalisation | Video images and detector resources; stored frame bindings and calibration | New detection run, observation sequence and producer registration |
| Numerical tracking/retracking | Session DB; application executable and libraries | Tracking configuration bindings, numerical results and diagnostics in DB |
| Metadata/3D result GUI | Session DB | Optional selection/annotation changes |
| Image review/editing | Session DB and accessible matching media; optional stored crops | Edit overlays and review decisions in DB |

Detection is image-ingestion work even when launched after the timing import.
Reading or displaying an image does not make numerical tracking depend on a media
path. New detection attempts are new runs; edits have their own stored overlays.

## Glossary

| Term | Definition | Example |
|---|---|---|
| Ledger | Immutable enumeration of a video's decoded presentation frames, with native timestamp, continuity domain and source identity. | Ordinal 12 has PTS 1250 with time base 1/1000, in segment 0. |
| Index space | A producer's rule for numbering frames, identified independently of image coordinates. | The canonical ledger digest, or a qualified foreign-decoder translation ID. |
| PTS segment | A continuity domain for presentation timestamps; resets separate domains. | Frames before a timestamp reset are segment 0; frames after it are segment 1. |
| Support | Whether a model-backed frame time is observed, predicted or unqualified. Unqualified still has a candidate time; no interval means no candidate clock. | Ordinary tracking retains an unqualified time with its label; strict consumers filter it. |
| Frame reference | The physical or operational event the reported frame time estimates. | Beacon-effective response at a specified image location, rather than every pixel's exposure centre. |
| Qualification | Evidence and limits allowing a particular timing claim or operation. | An identified gap profile allows interpolation up to a specified duration. |
| Clock model | A mapping from native PTS seconds to shared seconds within a continuity domain, with parameter uncertainty. | `shared_s = rate * native_pts_s + offset_s`. |
| Optical bank | One physical LED strip on a wand face, containing its fine and coarse timing emitters. | One 14-LED strip: 12 fine-sequence emitters and two coarse emitters; the signal can be replicated on other faces. |
| Producer | The decoder/detector/importer that assigned frame numbers to stored measurements. | A native decoder or a separately verified decoder with missing prefix frames. |

An ordinal is an identity, not a timestamp. Image rotation, crop and undistortion
are separate coordinate transforms; proving frame identity does not prove that a
keypoint is expressed in the calibration's pixel coordinates.

## Consumer interface

Python and C++ use immutable clocks, explicit producer bindings and returned
timing reports. The Python entry point reads body labels. Native tracker readers
share one context for labels, dots, keypoint candidates and keypoint choice.
Legacy-only consumers use the repository admission helper.

### Configuration and job binding

The configuration repository returns an explicit legacy/policy variant
from `load(config_id, requirements)`. Thin
`load_legacy(config_id)` and `load_policy(config_id)` helpers select the required
alternative and raise `UnsupportedSyncFormat` for a mismatch. Legacy-only consumers
call `load_legacy`: it is the single rejection point replacing scattered admission
guards. The legacy adapter retains anchor/FPS semantics and unknown physical quality.

A `ProducerBinding` identifies verified producer numbering and provenance; a bare
index-space string is not proof. A multi-camera job context loads one immutable
configuration snapshot, validates its producer bindings and checks the common epoch
and reference **once**. Its bound video clocks share that snapshot rather than
reloading complete ledgers or repeating cross-camera compatibility checks.

| Type | Fields / contract | Python | C++ |
|---|---|---|---|
| `FrameAddress` | `video_id`, `ordinal`, `index_space_id`, optional `pts`, `time_base`, `pts_segment` | Implemented frozen/slotted value | Implemented |
| `NativeFrame` | `ordinal`, exact integer `pts`, rational-string `time_base`, `pts_segment` | Implemented | Implemented |
| `FrameLedger` | `id`, `source_sha256`, `decoder`, `stream_index`, `transform_id`, tuple `frames`, tuple `translations` | Implemented | Implemented |
| `IndexSpace` | `id`, `source_sha256`, `decoder`, tuple `rows`; each translation row adds `canonical_ordinal` to native identity | Implemented | Implemented |
| `EmissionEpoch` | Emission group, run, shift seconds and epoch identity; parsed at the boundary | Implemented | Implemented |
| `TimeReference` | `id`, `kind`, typed `epoch`, optional tuple `location`, `calibration_status`, opaque `wire_json` | Implemented | Implemented |
| `TimingUncertainty` | optional tuple covariance, `reference_pts_s`, `systematic_status`, opaque `wire_json`, optional `evaluated_clock_variance_s2`, `evaluated`, optional `readout_spread_s` | Implemented | Implemented |
| `ClockModel` | `id`, `pts_segment`, `rate`, `offset_s`, enum `source_kind`, typed `reference`, `uncertainty`, optional `temporal_calibration`, opaque `wire_json` | Implemented | Implemented |
| `SupportInterval` | `first_frame`, `end_frame`, optional `model_id`, enum `support`, `evidence`, typed `reason`, optional `qualification`, opaque `wire_json` | Implemented | Implemented |
| `TimeEstimate` | `usable`, typed `reason`, optional typed `frame_address`, optional `producer_ordinal`, accepted/candidate seconds, optional tuple integration interval/location, reference/support/evidence/calibration/model/policy/qualification identities, typed uncertainty, optional selection offset | Implemented | Implemented |
| `Policy` | `id`, existing boolean flags, opaque `wire_json` retaining supplied fields | Implemented | Implemented |
| `ImageLocation` | `u`, `v`, coordinate domain, transform ID, optional tuple footprint | Implemented | Implemented |
| `TimingReason` | `wire_reason`, derived enum code; custom unsupported reasons round-trip unchanged | Implemented | Implemented |
| `ReasonCode`, `SupportKind`, `SourceKind`, `SelectionMode` | Enumerated reason/support/source/selection conventions | Implemented | Implemented |
| `SyncConfig` | Legacy/policy variant with configuration identity and capabilities | Implemented repository dispatch | Implemented |
| `LegacyConfig` | config_id, capture_id, immutable anchors and per-video FPS; legacy table factory | Implemented | Implemented |
| `PolicyConfig` | config_id, capture_id, immutable configuration snapshot and worker clock factory | Implemented | Implemented |
| `ConsumerRequirements` | Supported `capabilities`, optional `reference_kind`, `reference_id`, `epoch_id`; repository-format admission remains separate | Implemented | Implemented |
| `ProducerBinding` | Video/camera, producer space and canonical ledger IDs, owner kind/ID, transform and immutable verification provenance | Implemented | Implemented |
| `SyncJobContext` | Configuration ID/snapshot, producer set, epoch and reference requirements; checked once by `build` | Implemented | Implemented |
| `BoundFrameClock` | Verified producer and worker evaluator sharing the job snapshot | Implemented | Implemented |
| `FrameSupportRange` | Canonical half-open bounds, domain, support, usability/reason, optional sampled-time bounds/reference | Implemented | Implemented |
| `TimingReport` | `sequence_id`, `reader`, `input_frames`, `kept_frames`, `outside_window_frames`, frozen `counts`, bounded `estimate_samples`, `samples_truncated` | Implemented | Implemented |
| `ObservationQuery` | Sequence, mutually exclusive person/subject selector, source set (Python) or source selector (C++), optional half-open shared window | Implemented | Implemented |
| `SharedTimeWindow` | `start_s`, `end_s`; half-open interval | Implemented | Implemented |
| `TimingCount`, `TimingSample` | Camera/video/reason/frame count; bounded video/producer-ordinal/estimate sample | Implemented | Implemented |
| Reader result | Python `ObservationReadResult`: raw body frames, image-domain flag and report. Native `TimedReadResult<Payload>`: existing tracker payload and immutable report | Implemented for body source | Implemented for four readers |
| `TimedFrameStream`, `TimedFrameChunk` | Bounded delivery, ordered merge and completion reports | Proposed, deferred | Proposed, deferred |

Python values are frozen slotted dataclasses with tuples or other immutable values;
no mutable dict/list is retained in a query result. Read-only field access supports
metadata callers migrating from wire dictionaries. Unused extensible metadata and
provenance are opaque canonical JSON strings, thawed only for explicit boundary
serialization. The small original model/reference/interval records retain opaque
wire text to preserve optional fields; the native frame graph is stored as typed
values, not a retained multi-camera JSON object. No recursively tagged metadata
hierarchy is introduced.

The private `ParsedTimeMap(metadata_json, policy, videos)` owns immutable
`VideoTiming(video_id, camera_id, mode_id, ledger, models, intervals,
coordinate_transforms, metadata_json)` values. `ReadoutCalibration` carries only
the ID/status/mode/transform, row/column seconds per pixel, integration/exposure
verification flags and optional correction/exposure seconds used by the clock.
`Qualification` carries ID/status and the gap/anchor/prediction limits used by
support queries. Coordinate transforms retain the ID/domain and immutable matrix.
These auxiliary values serve existing clock queries rather than new wire formats.

`TimeMap(document)` validates native identity, support, covariance and mapped
representability while constructing this snapshot. Finite affine parameters that
collapse successive supported frame times, including an offset of `1e16`, raise
`SyncLoadError(code="numeric_precision", path=...)` at parse. Exact rational native
ordering is checked before conversion. Unknown variance remains unknown. The
existing digest bytes and native time-base spelling are preserved.

Python clock API:

```python
clock = TimeMap(document)                  # wire input and typed validation
clock.videos                             # immutable typed metadata view
clock.policy                             # immutable Policy
clock.time_for_frame(address, policy=typed_policy)
clock.time_for_observation(address, location, policy=typed_policy)
clock.frame_at_time(video_id, seconds, selection=SelectionMode.NEAREST)
wire_document = clock.document            # explicit serialization boundary
wire_result = estimate.to_dict()          # existing golden wire fields
```

Compatibility policy dictionaries are normalized at the wire boundary; job loops
use the typed policy. The worker-owned `TimeMap` evaluator retains a bounded inverse
cache, separate from the immutable snapshot. Cross-worker inverse use is rejected;
`TimeMap.from_snapshot(snapshot)` binds a fresh evaluator without reparsing. Query
results and ordinary metadata access construct no JSON. Serialization remains
explicit, including in golden-fixture IO and compatibility camera archives.

Python job and labelled-reader API:

```python
SyncJobContext.build(timeline: TimeMap, producers: tuple[ProducerBinding, ...],
                     *, config_id: str,
                     requirements: ConsumerRequirements | None = None) -> SyncJobContext
job.bind_video(video_id: str) -> BoundFrameClock
clock.time_for_frame(producer_ordinal: int) -> TimeEstimate
clock.time_for_observation(producer_ordinal: int, location: ImageLocation) -> TimeEstimate
clock.frame_at_time(shared_seconds: float, selection: SelectionMode = SelectionMode.NEAREST) -> TimeEstimate
clock.support_intervals() -> tuple[FrameSupportRange, ...]

build_sync_job(connection, sequence_id, *, video_ids=None, requirements=None) -> SyncJobContext
read_labelled_observations(connection, query: ObservationQuery, job: SyncJobContext,
                          *, sample_limit: int = 0) -> ObservationReadResult
```

`build_sync_job` uses the existing DB loader once, reads verified producer
registrations and builds the job before a reader starts. All bound clocks share
its immutable snapshot. Binding an already selected video does not repeat epoch,
reference or source checks. Common-reference comparison considers usable support;
a selected camera with entirely unusable support retains explicit unusable outcomes.
Emission epoch data is parsed with each reference. Job construction compares typed values without reparsing model, reference or provenance wire JSON.
Optional declared emission epoch/run/shift metadata is checked together with the
physical reference identity. No UTC origin is inferred.

`read_labelled_observations` accepts the `body` source only. It resolves a person
index or its existing sequence subject assignment, maps each frame using the bound
producer clock, applies the shared window after lookup, and returns frames sorted
by mapped time. Stored timestamps and reported FPS are not timing inputs. Geometry
and observation edits are outside this raw labelled-source entry point; no
DataFrame or guarded visualization-loader migration is implied. The result retains
whether source pixels are already undistorted. Unsupported frames produce counts
and optional bounded samples. All-rejected input returns an empty payload with its
report. `ObservationReadError` retains a partial report when a malformed payload
prevents completion. Nothing writes a timing summary to stderr in this entry point.

The repository is implemented; chunked delivery remains proposed. Legacy-only
consumers call load_legacy with their consumer name; manual timing meanings are unchanged.

Native clock API:

```cpp
TimeMap clock(wire_document);
auto address = clock.canonical_address(video_id, native_ordinal);
TimeEstimate estimate = clock.estimate_frame(address);
auto pixel = clock.estimate_observation(address, typed_location);
auto selected = clock.estimate_at_time(video_id, shared_seconds, SelectionMode::Nearest);
auto const& fields = estimate.value();
auto wire_result = to_wire(estimate);       // explicit serialization boundary
```

Native published values own `shared_ptr<const Data>` with const accessors. A
handle can be replaced without mutating its copies; nested frames, covariance and
coordinates have no mutable access through a published value. Native frames cache
validated rational components and native seconds. The immutable snapshot contains
no JSON frame graph. The `TimeMap` facade owns bounded inverse scratch for one
worker and rejects cross-worker inverse calls; rebinding a snapshot creates a new
evaluator without validation or ledger parsing. The old JSON query names are
compatibility serializers, not the typed clock entry points.

Camera setup loads and shares the typed snapshot. For policy timing,
`SessionReader::build_sync_job(sequence_id, cameras, requirements)` checks the
sequence/configuration and selected video registrations, then calls
`SyncJobContext::build(TimeMap const&, std::vector<ProducerBinding>, ConsumerRequirements)`.
Legacy configurations return a null context. No map is reconstructed during
job binding. `job.bind_video(video_id)` creates a worker-owned `BoundFrameClock`
with typed frame, pixel and inverse queries. `support_intervals()` returns
immutable range values in a vector owned by the caller.

The four native `read_*` methods take `ObservationQuery const&`, the job pointer
and the camera map. Labelled, keypoint-candidate and keypoint-choice reads also
take a skeleton; labelled reads accept `LabelledReadOptions`, and
keypoint-candidate reads accept a confidence threshold. All four accept a
rejection sample limit and return `TimedReadResult<Payload>`. The labelled
selector keeps the existing source overlays; `Body` selects only the body layer.
The dots selector is scene-wide and rejects person or subject selectors.

`SyncConfigRepository` (including its legacy/policy variant and format admission),
`TimedFrameStream` and `TimedFrameChunk` remain proposed.

### Errors, selection and support

| Outcome | Representation | Consumer action |
|---|---|---|
| Configuration has an unsupported/wrong format | `UnsupportedSyncFormat` from both repository loaders, preserving named legacy-consumer refusals. | Refuse that consumer/configuration combination. |
| Missing/corrupt stored policy, invalid schema or unsupported required capability | Exception `SyncLoadError`, with code and path, in both languages. | Report a configuration load failure; do not substitute anchors/FPS. |
| Unverified producer, wrong video/ledger/owner or transform binding | `ProducerBindingError` in Python and C++. | Stop the job and obtain a verified producer registration. |
| Incompatible common epoch/reference across the selected cameras | `SyncReferenceError` at context construction in Python and C++. | Refuse fusion of that camera set. |
| Valid input has unsupported, contradictory or forbidden predicted time | Returned `TimeEstimate(usable=false, reason=...)`. | Skip the measurement; the reader records it in `TimingReport`. |
| Diagnostic pixel query lacks compatible temporal calibration/coordinates | Returned unusable `TimeEstimate`, preserving its reason and uncertainty. | Retain the diagnostic outcome; frame-reference queries remain independent. |

`usable=true` guarantees a finite accepted `time_s`. A candidate time on a rejected
estimate is diagnostic only. Forward ordinals belong to the bound producer.
Inverse queries return the canonical address and, if that frame is represented in
the bound producer's space, its `producer_ordinal`; otherwise that optional ordinal
is absent. Canonical timing can be usable even when the producer did not retain
that frame. Image consumers decode with the canonical source, never reinterpret a
canonical ordinal as a foreign decoder's index. Nearest ties choose the earlier
frame; at-or-before selection is explicit. Selection does not fill support holes.

`support_intervals()` exposes both usable and unusable ranges with reasons so a
scrubber can draw gaps. Its ranges use canonical ordinals and identify the PTS
segment. Shared-time bounds are the closed envelope of retained sample times
and are absent without a valid mapping. Canonical ordinal ranges are half-open.
The bounds describe samples, not exposure intervals. Returned range values own
their data.

### Worked consumer loops

The Python body-label reader uses one job context across the selected camera set.
It materializes its result; it is not a chunked-stream or pipeline integration.

```python
job = build_sync_job(connection, sequence_id, video_ids=video_ids,
                     requirements=tracking_requirements)
query = ObservationQuery(sequence_id=sequence_id, person_id=person_id,
                         sources=("body",), shared_window=shared_window)
result = read_labelled_observations(connection, query, job, sample_limit=8)
for frame in result.frames:
    consume_labelled_frame(frame)
return result.report
```

The native tracker shares one context across all reads of the sequence,
including the keypoint-choice reload:

```cpp
auto cameras = reader.load_cameras_for_sequence(sequence_id);
auto job = reader.build_sync_job(sequence_id, cameras);
ObservationQuery labelled{sequence_id, person_id, {}, ObservationSource::Labelled, window};
auto observations = reader.read_observations(labelled, job.get(), cameras, skeleton);
ObservationQuery dots{sequence_id, {}, {}, ObservationSource::Dots, window};
auto candidates = reader.read_unlabeled_candidates(dots, job.get(), cameras);
```

Reports distinguish frames with unusable timing from frames outside the window.
Counts are per camera/video and rejection reason; retained samples are bounded
and keep the typed estimate and producer ordinal. Counts describe frame timing
before keypoint confidence or skeleton filtering. A native labelled read that
cannot produce observations preserves the legacy failure and attaches the report
to `ObservationReadError`. The tracker and the old `load_*` wrappers can print
reports through an explicit transitional adapter; the typed readers themselves
do not print timing diagnostics.


## Storage inventory

The inventory below names the **existing** sync tables and their columns, plus
the companion numerical-consumer tables. It is not a proposed schema. Column definitions, null meanings, blob encodings and constraints
are specified in [session SQL](../../python/posetrak/db/sql/session_schema.sql) and
[embedded registry SQL](../../python/posetrak/db/sql/registry_schema.sql), with the
relationships explained in [data model and storage](../data-model-and-storage.md).
`create_session` installs both schemas, so registry-derived tables are present in
the session itself; a tracker does not have to reopen the registry.

In the tables, ingestion includes collection, import, calibration, detection and
finalisation. Review edits and tracking results have their own writers, named
explicitly. `shot_id` and `shot_video_id` are existing column names: they reference
`captures.id` and `capture_videos.id`. Shared time is in seconds; frame ranges use
native ordinals or their registered producer space. Policy intervals are half-open
`[first_frame, end_frame)`. A stored observation's `timestamp_s` is not authoritative
for a policy query; its frame address is remapped through the selected configuration.

### Timing identity, evidence and manual anchors

| Existing table | Stored row | Writer | Reader | Actual columns |
|---|---|---|---|---|
| `sync_configs` | One named timing configuration for a capture; `format` selects anchors or policy storage. | Manual/automatic import creates a new configuration. | Selection UI, repository and sequence/tracking loaders. | `id`, `shot_id`, `created_by`, `notes`, `format` |
| `sync_map_policies` | One policy header; schema, capabilities, query policy and top-level metadata. | Policy importer. | Policy loader in Python and C++. | `sync_config_id`, `schema_id`, `policy_json`, `metadata_json` |
| `sync_frame_ledgers` | One immutable canonical ledger; payload contains native frames, PTS/time bases, segments, stream/decoder/transform identity. | Verified native-index ingestion. | All policy queries and producer validation. | `id`, `source_sha256`, `payload_json` |
| `sync_index_translations` | One immutable qualified foreign-to-canonical ordinal mapping with source/index provenance. | Decoder-translation verification. | Policy loader and producer-address resolution. | `id`, `payload_json` |
| `sync_map_videos` | One video outcome per configuration, including ledger binding, camera/mode/source metadata, translation IDs and unavailable outcomes. | Policy importer. | Camera binding and policy loader. | `sync_config_id`, `shot_video_id`, `ledger_id`, `metadata_json` |
| `sync_clock_models` | One clock model in one PTS segment; payload includes rate/offset, reference, uncertainty and optional temporal calibration. | Policy importer from validated timing evidence. | Frame/pixel-time queries. | `sync_config_id`, `shot_video_id`, `model_id`, `pts_segment`, `payload_json` |
| `sync_time_intervals` | One ordered support interval; payload includes evidence, qualification and rejection reason as applicable. | Policy importer. | Support admission and inverse selection. | `sync_config_id`, `shot_video_id`, `ordinal`, `first_frame`, `end_frame`, `model_id`, `support`, `payload_json` |
| `sync_observation_spaces` | One immutable final sequence/video producer registration, including verified index-space and ledger identities. | Finalisation/import after producer verification. | Native observation loaders. | `sequence_id`, `shot_video_id`, `ledger_id`, `index_space_id`, `verification_json` |
| `sync_points` | One legacy anchor for a video/camera/configuration. | Manual anchor solver and legacy import. | Legacy adapters and listed direct readers. | `sync_config_id`, `camera_instance_id`, `shot_video_id`, `video_frame`, `timestamp_s` |
| `sync_anchors` | One shared visual event in a capture. | Manual synchronization UI. | Manual anchor solving/editing. | `id`, `shot_id`, `notes` |
| `sync_anchor_observations` | One video-frame/subframe observation of a shared anchor. | Manual synchronization UI. | Manual anchor solving/editing. | `id`, `sync_anchor_id`, `shot_video_id`, `video_frame`, `subframe` |

### Other numerical-consumer tables

Only the sync-table inventory above enumerates columns here. Other inputs and
outputs are grouped below; the linked SQL files define their actual columns,
null meanings and encodings. A consumer reads the subset required by its job.

| Purpose | Existing tables | Why a numerical consumer needs them | Column reference |
|---|---|---|---|
| Capture and media identity | `mocap_sessions`, `captures`, `capture_videos`, `camera_instances`, `session_cameras`, `trials` | Bind capture, physical camera, video, shared-time window and selected calibration/configuration. Media paths are locators, not tracking inputs. | [Session SQL](../../python/posetrak/db/sql/session_schema.sql), [registry SQL](../../python/posetrak/db/sql/registry_schema.sql) |
| Calibration and rigid geometry | `camera_models`, `camera_modes`, `intrinsics_calibrations`, `extrinsic_calibrations`, `extrinsic_entries`, `marker_body_definitions`, `scene_marker_bodies` | Projection/undistortion, camera pose and copied marker-body geometry. Complete definitions and calibration arrays are stored in the session. | [Session SQL](../../python/posetrak/db/sql/session_schema.sql), [registry SQL](../../python/posetrak/db/sql/registry_schema.sql) |
| Observations and edits | `detection_runs`, `detection_keypoints`, `person_detections`, `person_tracks`, `detection_track_assignments`, `pose_observation_sequences`, `sequence_persons`, `pose_sequence_keypoints`, `pose_observations`, `pose_observation_edits`, `keypoint_obs_quality`, `frame_cache_entries` | Source/run/subject provenance, finalised measurements, model-slot manifests, edit overlays and optional stored crops. Detection rows are ingestion inputs to finalisation; tracking reads final sequences and applicable overlays. | [Session SQL](../../python/posetrak/db/sql/session_schema.sql) |
| Tracking inputs | `skeletons`, `tracker_configs`, `tracker_config_stages`, `capture_persons`, `capture_objects`, `capture_subjects`, `seg_quality_runs`, `seg_quality_run_subjects`, `seg_mask_revisions`, `seg_masks`, `dot_assignment_proposals`, `dot_assignment_edits` | Stored skeleton/configuration contents, subject identity, pinned mask revisions and assignment constraints; no external skeleton/configuration/mask directory is required for numerical tracking. | [Session SQL](../../python/posetrak/db/sql/session_schema.sql), [registry SQL](../../python/posetrak/db/sql/registry_schema.sql) |
| Tracking results | `tracking_runs`, `tracking_run_persons`, `tracking_results`, `tracking_obs_results`, `tracking_run_stages`, `tracking_assignment_trace`, `tracking_kp_picks`, `run_progress` | Reproduce run bindings, decode states/measurement results and inspect diagnostics/progress from the DB. | [Session SQL](../../python/posetrak/db/sql/session_schema.sql) |

### Data-transfer and identity-maintenance inventory

| Path | Reads/writes | Policy data retained today |
|---|---|---|
| `posetrak/db/trial_export.py` | Resolves and validates a fixed-point owned row plan for policy exports/imports through the timing repository. Captures without policy timing are copied table by table from the same ownership links, and what the result lacks is listed. | Missing dependencies, incomplete skips, schema mismatch and conflicting immutable IDs raise typed TransferError before copying. A session write is atomic; optional registry mirroring has an explicit independent boundary. |
| `posetrak/db/reassign_camera.py` | Refuses captures referenced by any stored policy configuration before mutation. Legacy reassignment reads capture videos/camera models/modes/result references and updates video/anchor camera IDs and session membership. | `PolicyCameraReassignError` names the capture and configuration. Policy bindings, intrinsics, anchors, runs and transaction state remain unchanged; recomputation confirmation does not bypass refusal. |

### Stored content and bindings

| Required content | Actual storage |
|---|---|
| Policy and capabilities | `sync_map_policies.policy_json`; top-level metadata in `metadata_json`. |
| Native frame identities | `sync_frame_ledgers.payload_json`; source fingerprint also in `source_sha256`. |
| Qualified foreign ordinals | `sync_index_translations.payload_json`, referenced by `_ledger_translation_ids` in `sync_map_videos.metadata_json`. |
| Video/camera/mode and result outcome | `capture_videos` links plus `sync_map_videos.metadata_json`. |
| Clock, reference and uncertainty | `sync_clock_models.payload_json`, including reference/calibration and uncertainty objects. |
| Support, evidence and qualification | `sync_time_intervals.payload_json`, with bounds/support/model also held in the named SQL columns. |
| Final observation producer | `sync_observation_spaces`, including source/verification method in `verification_json`. |
| Measurements and coordinate meaning | `pose_observations` plus `pose_sequence_keypoints`, sequence `pixels_are_undistorted`, camera calibration and registered ledger/transform metadata. |
| Edited measurements | `pose_observation_edits.kp_blob` and `kp_mask`, applied over stored observations. |
| Projection and geometry | `intrinsics_calibrations`, `extrinsic_entries`, `skeletons.yaml_content`, and stored marker-body definitions/poses when needed. |
| Run reproducibility | `tracking_runs` configuration IDs, `tracking_run_persons`, pinned mask revisions and stored assignment/edit decisions. |

There is no separate finalized manifest column in `sync_configs`: the current
loader reconstructs a document from these tables. Model/interval SQL metadata and
payloads are checked for consistency. A consumer may not drop one representation
or synthesize missing rows.

`sync_observation_spaces` registers final sequences; the current schema does not
supply an equivalent mandatory per-detection-run/video frame-space registration.
The target `ProducerBinding` must not pretend that a detection run's free-form
`config_json` already proves native frame identity. Old observation integers keep
their original meaning; no canonical identity is inferred from equal frame counts.

## Consumer compatibility

The table describes valid `legacy-anchors` and `policy-time-map-v2` configurations
in the current implementation. Corrupt/missing policy storage can fail earlier
with the policy loader's validation error. Python paths below are relative to
`python/`; native paths are relative to the repository root. Repeated functions
are shown where they represent different reader entry points.

### Explicit legacy-only consumers

For these rows, the format accepted for timing is legacy anchors. Each error is
the exact `ValueError` message raised for a valid policy configuration. Detection
or image processing may still require external media independently of format.

| Consumer | Policy error | Dependency for policy support |
|---|---|---|
| `app/pose/cutie_init_panel.py :: CutieInitPanel._build_sync_table` | `Cutie OpenCV frame producer requires a validated native frame-index producer for policy timing` | Bind its decoder and masks to the canonical ledger; use qualified inverse selection and registered frame/transform identities. |
| `app/pose/filmstrip_stitcher.py :: _build_frame_to_time` | `Stitcher frame/FPS adapter requires a validated native frame-index producer for policy timing` | Replace anchor/FPS conversion with a bound clock and preserve frame identity through spans, crops and edits. |
| `app/pose/finalise.py :: finalise_to_db` | `Detection finalisation requires a validated native frame-index producer for policy timing` | Copy verified detection frame/transform provenance into the sequence and register its producer; map time without FPS gap filling. |
| `app/pose/finalise.py :: finalise_object_to_db` | `Object detection finalisation requires a validated native frame-index producer for policy timing` | Preserve marker/dot frame provenance and register the final sequence producer while copying observations. |
| `app/pose/stitcher.py :: _build_frame_to_time` | `Stitcher frame/FPS adapter requires a validated native frame-index producer for policy timing` | Replace anchor/FPS conversion with a bound clock and preserve frame identity through spans, crops and edits. |
| `app/setup/box_video.py :: load_capture_cameras` | `Box-video OpenCV decoder requires a validated native frame-index producer for policy timing` | Decode identified native frames and bind calibrated image coordinates before querying shared time. |
| `app/ui/content_panels.py :: CapturePanel._build` | `Capture scrubber OpenCV decoder requires a validated native frame-index producer for policy timing` | Use a ledger-bound image reader, qualified inverse selection and `support_intervals()` to display usable and unusable ranges with reasons. |
| `app/ui/content_panels.py :: CapturePanel._refresh_sync` | `Capture scrubber OpenCV decoder requires a validated native frame-index producer for policy timing` | Use a ledger-bound image reader, qualified inverse selection and `support_intervals()` to display usable and unusable ranges with reasons. |
| `app/ui/content_panels.py :: PersonCropGridWidget._build` | `Sequence view OpenCV decoder requires a validated native frame-index producer for policy timing` | Bind the sequence producer and image reader; keep crop, mask and edited-keypoint identities consistent. |
| `posetrak/calibration/session_cameras.py :: load_sync_table` | `Calibration OpenCV producer requires a validated native frame-index producer for policy timing` | Supply verified producer frames and image transforms to the calibration consumer. |
| `posetrak/db/import_pose_json.py :: import_pose_json` | `Legacy OpenPose importer requires a validated native frame-index producer for policy timing` | Validate the external OpenPose frame space against the native ledger and persist its sequence registration. |
| `posetrak/db/load_session.py :: load_sync_from_session` | `Legacy visualization sync adapter requires a validated native frame-index producer for policy timing` | Load explicit policy estimates instead of constructing an anchor-only visualization clock. |
| `posetrak/db/load_session.py :: load_observations_from_session` | `Legacy stored-observation visualization requires a validated native frame-index producer for policy timing` | Use stored producer metadata and mapped frame times; report unusable frames rather than trusting stored timestamps. |
| `posetrak/db/video_export.py :: plan_clip` | `Legacy clip export requires a validated native frame-index producer for policy timing` | Resolve time boundaries to qualified real frames and declare how unsupported intervals are represented in the output. |
| `posetrak/detection/assign_run.py :: load_sync` | `Detection assignment frame producer requires a validated native frame-index producer for policy timing` | Use registered detector/frame provenance and quality-aware time selection when assigning tracks. |
| `posetrak/detection/marker_pipeline.py :: MarkerDetectionPipeline._load_cameras` | `OpenCV detection producer requires a validated native frame-index producer for policy timing` | Use a canonical native frame source, retain image transforms and persist a verified detection producer binding. |
| `posetrak/detection/pipeline.py :: DetectionPipeline._load_cameras` | `OpenCV detection producer requires a validated native frame-index producer for policy timing` | Use a canonical native frame source, retain image transforms and persist a verified detection producer binding. |
| `app/pose/main.py :: PoseExtractionWindow._load_cameras_for_shot` | `Pose preview OpenCV decoder requires a validated native frame-index producer for policy timing` | Bind preview image decoding and frame selection to the verified clock instead of first-anchor/FPS defaults. |
| `app/ui/content_panels.py :: ObjectCropGridWidget._build` | `Object sequence view OpenCV decoder requires a validated native frame-index producer for policy timing` | Bind object observations, crop/image transforms and canonical frame selection to the sequence producer. |
| `tools/visualize_tracking.py :: _load_sync_from_db` | `Tracking visualization sync adapter requires a validated native frame-index producer for policy timing` | Load the selected policy and observation producer through the common repository. |
| `tools/spot_check_box_calibration.py :: main` | `Box calibration spot-check decoder requires a validated native frame-index producer for policy timing` | Bind canonical images and policy time; import geometry from `BOX_YAML_PATH` into stored marker-body/scene definitions for DB-backed numerical work. |
| `tools/blender/make_blender_proxy_videos.py :: main` | `Blender proxy decoder requires a validated native frame-index producer for policy timing` | Qualified inverse selection and output-to-source frame mapping; proxy creation still needs media. |
| `tools/prototypes/prototype_dot_blob_detector.py :: main` | `Dot prototype decoder requires a validated native frame-index producer for policy timing` | Use a verified producer and policy-aware repository to enable the experiment for policy timing. |

The calibration row above retains the existing intrinsic-calibration backend and
parameters. Policy support requires frame identity and coordinate consistency,
not a second intrinsic calibration tool.

### Dispatching readers and policy-aware native readers

| Reader | Accepted formats today | Exact policy error or behavior | Dependency for complete consumer support |
|---|---|---|---|
| `posetrak/db/sync_lookup.py :: load_sync_table` and `app/setup/db_context.py :: DBContext.load_sync_config` | Legacy and policy, dispatched by format | Policy returns `PolicySyncTable`; no policy-format error on load. A provenance-free forward call raises `ValueError: unverified_frame_index_space: optical/policy observations need producer index metadata`. A lookup without the canonical ledger ID raises `ValueError: unverified_frame_index_space: select frames using the canonical decoder ledger`. | Callers must provide verified producer identity; use the bound-clock interface for new consumers. |
| `app/pose/main.py :: _load_sync_table` and `app/pose/stitcher_panel.py :: _load_sync_table` | Legacy and policy via the reader above | Same adapter errors as above; these wrappers add no policy-specific error. | Downstream crop/frame services must bind their own producer instead of assuming adapter load implies image compatibility. |
| `cpp/src/db/session_reader.cpp :: SessionReader::load_cameras` | Legacy and policy | The legacy `sync_points` query is followed by policy binding. Multiple policy outcomes for a camera raise `std::runtime_error: Policy camera requires exactly one chapter-specific video outcome`. | Chapter-aware addressing/admission; a shared validated timing context avoids repeated reconstruction. |
| `SessionReader::read_observations`, `read_unlabeled_candidates`, `read_keypoint_candidates`, `read_keypoint_choice_data` | Legacy and policy | Missing sequence/video registration raises `ProducerBindingError` at job construction. Unusable estimates are excluded and reported by camera/video/reason. | Production detection and finalisation must provide the verified registration. |
| `Camera::get_timestamp` | Legacy ordinal-only calls | Policy calls raise `std::invalid_argument: unverified_frame_index_space: explicit producer metadata required`. | Use an explicitly bound policy clock rather than an ordinal-only camera API. |

`DBContext.get_active_sync` excludes policy configurations from automatic legacy
selection. That prevents implicit selection in its callers; it is not evidence
that every direct SQL path supports an explicitly supplied policy configuration.

### Trial transfer and camera reassignment

| Operation | Formats/behavior today | Policy consequence/error | Dependency for policy-safe operation |
|---|---|---|---|
| `posetrak/db/trial_export.py :: export_trials` | Preserves complete policy, ledger, translation, producer, calibration and tracker-input closure with IDs unchanged. | TransferError refuses invalid closure, skips or conflicts without destination mutation. | Implemented; CLI validates a staged standalone DB and atomically publishes without replacing an existing output. |
| `posetrak/db/trial_export.py :: import_trials` | Validates the same policy closure before an owner-controlled transaction/savepoint and validates the copied graph before commit. Only what the session does not have is written; see "Importing into a session that has some of the source". | Typed dependency/SQL failures roll back the session write. Another version of an item that is there is listed or refused alone. A committed optional registry mirror is explicitly reported if the session later fails. | Implemented; database-only source/export/re-import native and actual tracker gates pass. |
| `posetrak/db/reassign_camera.py :: reassign_cameras` | Refuses a capture named by a policy header or one of its stored video bindings before assignment validation or writes. Legacy reassignment and recomputation confirmation retain their meaning. | Raises typed `PolicyCameraReassignError` with capture/configuration IDs, including for unselected policies and no-op requests. No database or transaction change occurs. | Implemented refusal. A separate future rebind operation would create and validate new policy bindings and registrations while preserving existing configurations. |

#### Importing into a session that has some of the source

`transfer_writer.import_new` compares the complete plan with the session, reduces it to the rows
that are new, and gives that to the same writers, all in one transaction. The rules are the tables
of `capture_db` (`ITEMS`, `RESULTS`, `SHARED`), so `capture import` and `posetrak import` agree on what
an item is and which columns make another version of it.

- **An item that is there with the same content** is skipped; new items under it are added.
- **An item that a person changes** (a trial, person, video, note) and that differs keeps the version
  of the session and is listed. `--use-source` takes the source's. There is no record of earlier
  imports, so which side changed is not known and is not guessed.
- **A result** (a detection run, sequence, tracking run, timing, mask revision) is one group of rows.
  If one of them differs, or one side has more of them, it is another version: nothing of it is
  written, nor is anything that depends on it. Rows of two versions are never mixed.
- **A new item with a unique value that another one has** (such as a person's name) is refused with its
  dependents. Two values are changed instead, and listed: a person or prop whose mask number is taken gets
  the next free one, and a camera mode whose name is taken is called "name (2)".
- **Masks hold the bare number of a subject.** Where a subject has another number in the session, its
  segmentations get a row of `seg_quality_run_subjects` that keeps the number theirs
  (`manage_subject.implied_numbers`, as for a capture folder). If masks that were in the session before
  show the number as somebody else, that is listed, and `--use-source` takes the source's person. A
  segmentation is refused if its pixels have the number of a subject that is refused.
- **Paths make no difference** (of a video, or of a timing's evidence folder, also in the record of the
  analysis), as a copied session has other ones. A new video of a source that was moved comes with the
  path at which `moved_session.find_moved` finds it.
- **A new timing or sequence that does not fit the videos of the session** (one was changed there) is
  refused, and the import repeated without it before anything is committed.
- **An item that was deleted in the session** comes back, as no record of the deletion exists.

A dry run makes the import and rolls it back, so it reports the same and needs write access.

Historical migration `_migrate_session_v1_to_v2` copies `sync_points` while changing
storage; it is not a frame-time consumer. Deletion/maintenance statements in the
session tree and synchronization editor likewise do not interpret timing. They
are distinct from the direct readers above.

### Legacy JSON boundaries

| Boundary | Policy envelope behavior | Dependency |
|---|---|---|
| `posetrak/db/import_sync_json.py` | Raises `ValueError: Policy timeline JSON requires import_analysis_time_map and explicit video bindings`. | Use the policy importer with explicit capture/video/camera bindings. |
| `cpp/src/io/sync_loader.cpp` | Raises `std::runtime_error: Policy time-map JSON requires the policy reader and explicit video bindings`. | Use policy-aware configuration loading and verified frame bindings. |

## Lifecycle and database independence

| Event | Required behavior |
|---|---|
| Media ingestion | Verify file hashes, stream/mode/dimensions, native frame identity, timestamp domains and image transforms. Validate foreign producer translations from actual frame evidence. Persist the verified content and associations in the session. |
| Optical-result import | Validate capture/video/camera, source, epoch, reference and capability bindings. Verify source bytes while ingestion inputs are available. Store a new configuration; selecting it is a separate action and existing manual configurations keep their meaning. |
| Configuration load / tracking | Read ledgers, translations, models, support, policy, producer registration, observations and calibration from the DB. Validate stored consistency; do not reopen or rehash a video or read an analysis-result/index/intensity cache. |
| Media relocation | Update a locator only after matching the replacement media to stored identity during an explicit relink/ingestion operation. Renaming a path does not change a ledger or reinterpret existing observation ordinals. |
| Missing media | Numerical time queries, stored-observation tracking and 3D/result analysis remain available. Image features report missing media and can use a stored crop only where an appropriate cache entry exists; they cannot supply absent frames by FPS guessing. |
| Editing / reprocessing | Preserve prior configurations/runs and original observations. Store edit overlays or new runs, with explicit configuration/provenance bindings. |

The DB-only guarantee requires the complete policy dependency graph. Trial export
and import preserve and validate that graph with calibration and tracker inputs,
producing self-contained tracking databases. The
compatibility tables identify the consumers requiring verified frame provenance
and the data operations requiring policy-aware handling. Legacy external-file workflows, including geometry-loading diagnostic
tools, do not satisfy that guarantee by virtue of having a session DB argument.

Offline result import and numerical consumption require neither the optical decoder
nor GUI packages. sync-device emits its own neutral analysis-result v3, containing
observed outcomes, native indexes and optical gap qualifications.
`posetrak.sync.from_analysis` validates their source, emission epoch and physical
reference bindings, selects the common reference and compiles Posetrak capabilities,
models and support. `posetrak.db.time_maps` imports that document transactionally.
Previously exported v2 envelopes remain readable without the decoder.

`posetrak.calibration.fiducial_markers` and `marker_domain` own the shared detector
and domain objects. `posetrak.analysis.shared_pass` uses those headless modules;
application compatibility imports resolve to the same implementations and settings.
This extraction covers the shared-pass path, not every calibration module.
`posetrak.calibration.rigid_marker_body` still imports `app.setup.db_context`,
`app.setup.extrinsics_solver` and `app.setup.fiducial_markers`;
`session_cameras` still imports `app.setup.db_context` and
`app.setup.extrinsics_solver`; `video_marker_body` still imports
`app.setup.extrinsics_solver` and `app.setup.fiducial_markers`.
These are known application dependencies outside the headless shared-pass boundary.
The [wire contract](time-map-contract.md) specifies identity and validation at
the boundary of the [typed policy API](policy-time-maps.md).

## Multi-chapter recordings

The current policy camera loader requires exactly one video outcome per camera.
A camera/frame observation key cannot distinguish several files' local ordinal
zero without an explicit mapping. File concatenation, a video-addressed key and a
virtual recording are alternative designs:

| Option | Identity and decode model | Cost and continuity requirements |
|---|---|---|
| Canonical combined file | Remux/concatenate ordered chapters before building the authoritative ledger; detection/review use the combined file. | Full-capture IO and another media-sized copy if originals are kept; the combined file must remain available for image review unless original-chapter decoding is also implemented. Validate retained images, stream compatibility and discontinuities; remuxing does not recover missing timing evidence. |
| Video-addressed observation keys | Keep original chapter files and per-file ledgers; observation keys explicitly identify their video. | Broad schema, joins, cache, edit, reader and sequence changes. Avoids a combined copy and represents local identities directly. |
| Virtual camera recording | Keep original files; store ordered chapters, their native ledgers/domains and an immutable mapping from chapter/local ordinal to camera-wide ordinal. One resolver handles sequential/random decode. | Adds recording/segment identity and resolver integration across detection, caches, review and native binding; preserves the camera/frame key's shape and avoids a combined file. It does not preserve readers that assume one ordinal is a local-file index. |

For a virtual recording, consecutive ordinals enumerate retained frames, not a
claim of uninterrupted time. An optical signal spanning a join can provide
independent timing evidence; test its ability to distinguish a missing frame rather
than accepting a low fit residual alone. Reset PTS/cadence cannot prove continuity.
A join without usable beacon evidence remains unsupported for optical bridging;
missing frames are not synthesized. Changing chapter membership/order creates a
new recording/index-space identity. Persist the mapping and support in the DB so
numerical tracking does not need the original files.

## Reader loading and memory

The shared job context and native reader migration remove redundant reconstruction;
configuration storage and format-admission consolidation remain separate work.
Producer binding and common epoch/reference checks belong to context construction,
not lazy video binding. Immutable snapshots may be shared; mutable query scratch
and report accumulation belong to one worker. Existing guarded visualization
loaders retain their behavior.

The following counts describe one sequence/configuration with five selected
single-chapter cameras, all four native readers called once, and nonempty keypoint
manifests. Early-returning empty readers do less work.

| Native path | Work for five policy videos |
|---|---|
| Camera setup: `load_cameras_for_sequence` -> `load_cameras` -> `load_policy_map` | 1 complete map load and 5 canonical ledger parses |
| `build_sync_job` -> registration lookup -> `SyncJobContext::build` | Verify each producer and common epoch/reference against the already loaded snapshot |
| Labelled, dots, keypoint candidates and keypoint choice -> `load_instance_camera_map` -> bound frame clock | Check sequence/configuration and snapshot identity; no reconstruction, ledger parsing or whole-document comparison |
| **Total** | **1 complete load, 5 ledger parses, 0 whole-document comparisons** |

Each reader resolves one frame time per camera/frame before using it for any
points in that frame. Policy readers ignore stored SQL timestamps and apply shared
windows after the typed lookup. Labelled output is sorted by mapped time; dots
and candidate collections retain camera/frame order. The legacy readers still
use legacy timestamps. See the [native database benchmark](policy-time-map-benchmark.md)
for comparison with the reconstruction baseline and measured peak memory.

The existing Python visualization and ingestion paths have different loading costs:

| Current Python path | Work for five policy videos |
|---|---|
| `sync_lookup.load_sync_table` or `DBContext.load_sync_config` -> `load_time_map` -> `TimeMap` -> `PolicySyncTable` | 1 map reconstruction and 5 ledger parses per call; no cross-camera whole-document comparison |
| load_session.load_sync_from_session -> repository.load_legacy | Header-only policy refusal before anchor or ledger loading |
| load_session.load_observations_from_session -> repository.load_legacy | Header-only policy refusal before observation loading |
| `register_observation_space` -> `load_time_map` | 1 map/5 ledger parses per registration; five separate video registrations mean 5 maps/25 parses. This is ingestion, not a tracking reader job. |

The Python loader decodes the stored wire payload once; `TimeMap` validates it
and constructs immutable values without retaining or deep-copying a complete JSON
frame graph. `videos` metadata access returns a read-only typed view. Explicit
`document` access serializes a fresh wire document. Python has no native-style
whole-document camera equality test. `sequence_dots.add_dots_to_sequence` uses
`load_sync_table` once but lacks producer metadata for a policy forward call;
that image-ingestion path is not enabled by the typed query work.

The implemented Python typed entry point is separate from those legacy visualization
loaders. It loads one snapshot in `build_sync_job`, then reads the body-labelled
source through `ObservationQuery` and returns `TimingReport`. Repeated reads with
the same job never reparse a policy.

### Bounded windows and memory

At 120 fps, five cameras over ten minutes have 72,000 frames each, **360,000 total**,
not 360,000 per camera. There is no single peak-memory number determined by that
count: observation cardinality, source payload, edits, candidates, translations,
inverse caches and simultaneous retained reader outputs all change it.

A disposable database probe of the JSON/deep-copy loading baseline used five distinct
source/ledger identities, 72,000 frames each, no translations, no observations,
no models and no inverse queries. The five stored ledger payloads total 23,650,155
bytes (22.55 MiB). With 64-bit CPython 3.13, process working set was 33.9 MiB before
loading, 221.2 MiB after, and peak working set was **276.8 MiB** during that single
load. This measures the timing-only path and its transient JSON/deep-copy/hash
allocations, not a full tracker peak, native memory or an optimized reader benchmark.
The fixture is reproducible with ordinal/PTS `0..71999`, time base `1/120`, domain
zero, and one unsupported coverage gap per video. Source hashes distinguish videos.

The new design retains one timing snapshot. A simple C++ frame value with inline
rational and original time-base spelling is roughly 72-80 bytes before allocator
and collection overhead: about 25-28 MiB for these native frame values. Python
slotted frames reusing immutable time-base values are roughly 128 bytes including
ordinal/PTS integer objects and tuple slots: about 44 MiB. These are layout budgets,
not measured implementation peaks. Transient parse memory, immutable metadata,
translations and working outputs must still be measured; one context does not make
whole-capture observation materialization bounded.

For example, body blobs alone with 133 float32 `(x,y,confidence)` triples consume
548 MiB at 360,000 frames before decoded point objects. Expanding each into native
observation records at an estimated 128-256 bytes per record consumes roughly
5.7-11.4 GiB, before copies, vectors, dot maxima, choice rows or edit tables. The
native readers use SQLite stepping, but collect full `ObservationSet`, dot vectors,
`KeypointCandidates` or `KeypointChoiceData`; Python's visualization loader uses
`fetchall`, a record list and a DataFrame. None is a bounded-memory stream today.

SQL-restricted windows and chunked delivery are separate reader/performance work.
The typed core preserves post-lookup shared-time filtering and gives dots the same
window parameter; it does not tighten SQL ranges. `TimedFrameStream` and
`TimedFrameChunk` remain deferred. A chunk iterator
wrapped around those retained collections would add an interface without reducing
peak memory. Real streaming also needs mapped-time ordering, source/subject merge
rules, relative/velocity history and keypoint-choice lookahead, plus tracker caller
integration. Those changes exceed a typed-core migration and require a separate
decision. The unrestricted query remains available for existing small captures;
it is not advertised as a bounded-memory ten-minute tracking run.

A later SQL-window change can scan qualified support/models for conservative
canonical ranges, translate to producer ordinals and restrict source/subject/video
SQL without trusting stored timestamps. Holes, PTS domains, relative/velocity
boundary context, scoped edits and timing of rows with unplaceable shared time all
need explicit equivalence checks. For labelled, dot, keypoint and choice readers,
the restricted result must equal the unwindowed result filtered to the same shared
window. Any `window_membership=unknown` reporting is part of that separate change.
A windowed API alone does not establish bounded materialization or streaming.

### Verification

The cross-language conformance and digest vectors exercise the boundary
serializers. Native database fixtures exercise all four readers with canonical
and translated producer ordinals, supported and rejected timing, stale stored
timestamps and mapped windows. The source-level checks guard the typed clock and
measurement paths against wire-node construction. The benchmark measures the
four real readers with camera setup included.

## Repository admission and portable trial design

The Python and native repositories and core-owned legacy types are implemented.
Legacy-only consumer admission, policy transfer and normalized-body storage are implemented. This
interface does not
enable policy timing in image producers, change capture/detection behavior, or
change the database schema. SQL-restricted windows and streaming remain separate.

### Repository and format admission

Python provides `posetrak.db.sync_repository.SyncConfigRepository(connection)` with
`load(config_id, requirements) -> LegacyConfig | PolicyConfig`,
`load_legacy(config_id, *, consumer) -> LegacyConfig` and
`load_policy(config_id, requirements) -> PolicyConfig`. C++ provides the same repository
over a borrowed `sqlite3*`, returning `std::variant<LegacyConfig, PolicyConfig>`
or the selected alternative. The connection must outlive a load; returned values
own their data and retain no statements or borrowed SQLite text.

`LegacyConfig` owns configuration/capture identities, typed video/camera anchors
and the recorded FPS used by the existing legacy interpolation and extrapolation.
Its adapter preserves manual timing meanings and unknown uncertainty.
`PolicyConfig` owns configuration/capture identities and the immutable parsed
timing snapshot. Its clock factory creates a worker-owned evaluator without
revalidation. `ConsumerRequirements` supplies supported capabilities and optional
reference kind/ID/epoch requirements. Format/capability admission happens in the
repository; common-reference compatibility of the selected producers happens once
in `SyncJobContext.build`.

The thin helpers are the single format-rejection boundary.
`UnsupportedSyncFormat(SyncLoadError)` carries requested and actual formats plus
configuration identity. An absent configuration raises `SyncLoadError`; unknown
format values raise `UnsupportedSyncFormat`. A known policy requested through
`load_legacy` is refused before anchor access. Its required consumer name is
preserved in the existing refusal message. Legacy loading takes no ConsumerRequirements. `load` and `load_policy` validate
the complete policy graph and raise `SyncLoadError` for corruption. There is no
fallback from corrupt policy to anchors or FPS. A pre-policy schema without the
format column is admitted only by the explicit legacy schema adapter. Existing
`require_legacy_consumer` callers use `load_legacy`, rather than keeping a
second independent format check.

No process-global cache is added. Camera setup loads one repository result, the
job keeps its snapshot, and all four readers reuse it. `load_time_map` and
`load_sync_table` remain compatibility entry points delegating to the repository.
The GUI package is not the owner of the repository or its legacy anchor types.

The following inventory names each guarded consumer or direct numerical reader.
Repeated rows in one UI module represent distinct panels. The migrated legacy
consumers obtain anchors from the returned `LegacyConfig`, never SQL.

| Current consumer | Target |
|---|---|
| `posetrak/db/sync_lookup.py: load_sync_table` | Repository `load`; retain legacy/policy facade dispatch |
| `app/setup/db_context.py: load_sync_config` | Same repository dispatch; move anchor ownership out of the GUI |
| `posetrak/db/time_maps.py: load_time_map` | Repository `load` compatibility wrapper; low-level storage decoding private to repository |
| `posetrak/db/timed_observations.py: build_sync_job` | Repository `load_policy` once, then typed producer binding |
| `cpp/src/db/session_reader.cpp: load_cameras` | Native repository `load` once; install the selected typed clock or legacy anchors |
| `SessionReader::build_sync_job` and the legacy admission in `load_instance_camera_map` | Reuse the repository result for policy jobs; delegate legacy format admission to the repository and remove `requires_policy` as a second owner |
| `posetrak/db/load_session.py: load_sync_from_session` | `load_legacy`, preserve visualization refusal |
| `posetrak/db/load_session.py: load_observations_from_session` | `load_legacy` admission, preserve stored legacy timestamps |
| `posetrak/db/import_pose_json.py: import_pose_json` | `load_legacy`; no unverified policy producer import |
| `posetrak/db/video_export.py: plan_clip` | `load_legacy`; retain existing clip semantics |
| `posetrak/calibration/session_cameras.py: load_sync_table` | `load_legacy`; OpenCV producer remains unqualified |
| `posetrak/detection/assign_run.py: load_sync` | `load_legacy` |
| `posetrak/detection/pipeline.py: _load_cameras` | `load_legacy` for anchors and video selection; remove both direct anchor queries |
| `posetrak/detection/marker_pipeline.py: _load_cameras` | Same target, including its anchor-based video-selection subquery |
| `app/pose/main.py: _load_cameras_for_shot` | `load_legacy`, retain preview refusal |
| `app/pose/cutie_init_panel.py: _build_sync_table` | `load_legacy` |
| `app/pose/stitcher.py: _build_frame_to_time` | `load_legacy` |
| `app/pose/filmstrip_stitcher.py: _build_frame_to_time` | `load_legacy` |
| `app/pose/finalise.py: finalise_to_db` | `load_legacy` |
| `app/pose/finalise.py: finalise_object_to_db` | `load_legacy` |
| `app/setup/box_video.py: load_capture_cameras` | `load_legacy` |
| `app/ui/content_panels.py: capture panel _build and _refresh_sync` | `load_legacy` in both paths |
| `app/ui/content_panels.py: sequence panel _build` | `load_legacy` |
| `app/ui/content_panels.py: object-sequence panel _build` | `load_legacy` |
| `tools/visualize_tracking.py: _load_sync_from_db` | `load_legacy` |
| `tools/spot_check_box_calibration.py: main` | `load_legacy` |
| `tools/blender/make_blender_proxy_videos.py: main` | `load_legacy` |
| `tools/prototypes/prototype_dot_blob_detector.py: main` | `load_legacy`; being a prototype does not exempt its active timing reader |

Legacy-only consumers call load_legacy directly. The obsolete compatibility
forwarder has been removed; no internal call sites remain.
Legacy JSON file loaders remain explicit legacy wire adapters, not database
repository substitutes. Camera archive parsing remains a serialization boundary.

### Raw-anchor bypass gate

The literal-SQL gate scans Python application, library and tool sources, native
source/header literals and SQL files beneath those source roots. Python AST
constants join adjacent literals; static f-string portions are also checked.
Native ordinary, adjacent and raw string literals are scanned. A SELECT reading
sync_points through FROM or JOIN is rejected outside the exact read exceptions
below.

| Allowed read location | Operation and reason |
|---|---|
| Python repository _legacy; native repository source | Read anchors after format admission |
| db.py: _migrate_session_v1_to_v2; SQL migration files | Historical table copy/upgrade |
| trial_export.py: _snapshot_rows | Row copy for both transfer paths |

Persistence and deletion in import_sync_json, import_session_yaml, page_sync,
db_context and session_tree are writes, not read exceptions. Injecting a SELECT
there fails. Reassignment has no raw anchor read exemption: it performs only
legacy writes after refusing policy-referenced captures. A negative case injects
a read into reassignment to enforce this boundary. Transfer redesign remains
deferred.

This is a literal scan, not a SQL parser. It cannot prove fully dynamic SQL,
macro-generated queries or external query builders. Those boundaries need code
review; the test does not claim to resolve table names passed into helpers.
Tests reject injected reads in an ordinary consumer, a write-only location,
adjacent literals, native SQL and a nested SELECT inside a write. Positive cases
cover repository reads, historical migration and a write without anchor reads.
The gate runs in the full Python suite and is registered with Meson when its
Python test environment is available. No consumer becomes policy-aware merely
by replacing its guard.

### Portable trial dependency closure

The current migration creates seven policy-related tables: six configuration
dependencies plus producer registrations. Transfer includes the existing
`sync_configs` header as well; no extra unnamed policy table is assumed.

| Table | Transfer scope |
|---|---|
| `sync_configs` | Every selected or referenced configuration and listing metadata |
| `sync_map_policies` | Schema, capabilities, query policy and provenance |
| `sync_map_videos` | All outcomes of each selected configuration, including unusable cameras |
| `sync_frame_ledgers` | Every referenced immutable canonical ledger |
| `sync_index_translations` | Every translation named by a transferred ledger/video outcome or producer registration |
| `sync_clock_models` | All models of transferred outcomes, including uncertainty and physical references |
| `sync_time_intervals` | All ordered model-backed intervals and their support metadata |
| `sync_observation_spaces` | Every registration of each transferred observation sequence/video |

Closure is computed to a fixed point: a selected sequence selects its config and
capture; a config selects all video outcomes and their ledger/translation graph;
registrations must resolve to those identities. A configuration is not truncated
to just the camera that triggered selection. Immutable identities are deduplicated
only when their complete stored contents agree.

The tracking-input closure also contains the session, trial, captures and videos;
camera models, instances and modes; intrinsics and extrinsics with their entries;
skeletons, tracker configurations (including capture/trial defaults without prior
runs) and their stage overrides; observation sequences,
sequence persons, capture persons/objects/subjects, pose keypoint manifests,
observations and edits. Include detection-run provenance and assignments referenced
by these rows. A reproducible rerun also needs any selected segmentation revision,
masks/subject mappings, stored keypoint picks and tracklet decisions it consumes.
Existing tracking runs, run-person bindings and result tables are copied when
the requested scope includes results. The transfer planner inventories the actual
reader queries rather than treating the old table-copy list as complete.

Policy transfer includes all seven policy dependencies and producer registrations,
keypoint manifests, subject identity and edits, tracker stages, stored picks and
assignment decisions, masks/revisions and their referenced inputs. Both public
APIs validate the fixed-point closure before mutation and reject required-table
skips. Policy rows are never downgraded to per-table copy warnings. Legacy
transfers retain their existing adapter and explicit skip behavior.

Import validates schema/storage versions and format/capabilities, every ledger
and translation content digest, model/domain/interval consistency, foreign keys,
capture/video/camera/mode associations and every producer registration. It builds
the typed job for each transferred sequence. Media absence is permitted: validation
checks stored source identity and existing evidence without pretending to hash or
redecode missing files. Unknown uncertainty remains null.

Initial policy transfer preserves IDs. Existing identical immutable rows may be
reused; any conflicting ID with different contents aborts the transaction.
Automatic collision renaming is refused. If a later interface explicitly supplies
an ID map, it must rewrite every relational reference and typed embedded
camera/video/owner reference before rebuilding and validating the policy.
Canonical ledger and translation digests stay unchanged when encoded source/index
contents stay unchanged. Physical reference IDs and epoch origins must not be
renamed as camera aliases. Opaque provenance cannot be safely rewritten by string
replacement, so unsupported nonidentity mappings are refused.

Build and validate the complete transfer plan before writing. Full policy transfer
cannot skip required dependency tables: `--skip-tables` must refuse an incomplete
closure, including in dry run. Apply session writes in one owner-controlled
transaction/savepoint and validate before commit; copy failures must roll back
instead of being downgraded to per-table warnings. Validate optional registry
mirroring before session commit, or use a staging-and-publish protocol that reports
the two-database boundary explicitly. Never claim atomic commit across two unrelated
SQLite connections. CLI export writes a temporary destination and publishes only
after validation, removing refused temporary outputs without deleting a preexisting
destination. Dry run performs resolution/validation and leaves destination
databases byte-for-byte unchanged.

Camera reassignment refuses any capture referenced by a policy header or stored
policy video binding before changing cameras, modes, intrinsics, anchors or runs.
PolicyCameraReassignError carries both capture and configuration IDs. The check
also applies to unselected policies, no-op requests and recomputation confirmation;
it does not commit or roll back the caller transaction. Reassignment changes qualified camera/mode bindings and can invalidate
readout calibration; metadata relabelling alone is insufficient. A later explicit
rebind can create a new validated configuration and producer registrations with
provenance. It must not mutate the old immutable graph. Legacy reassignment retains
its existing behavior.

### Storage consolidation choice

| Option | Concrete cost | Concrete benefit |
|---|---|---|
| Keep normalized tables, remove duplicate payload fields and replace live SQL-text migration rewriting | Version the stored payload encoding; validate old JSON/column agreement once, then write model/interval body payloads without duplicate keys and hydrate wire records from authoritative SQL columns. Ledger/translation digest validation remains. Add a forward conversion and rollback tests. | Reuses existing identities, foreign keys and transfer closure; no configuration-sized JSON rewrite when one structural relationship is read. Removes repeated JSON-versus-column reconciliation without dropping corruption checks. |
| One validated manifest per configuration, listing summary in `sync_configs` | New manifest table/column and explicit migration of every imported policy; decide embedded versus shared ledgers/translations and registration ownership. Both loaders, importer, transfer and cleanup must change together. A complete embedded manifest duplicates ledgers across configurations; external blobs keep a dependency graph. | One authoritative payload and simpler reconstruction/transaction boundary; fewer column/payload duplicates and fewer SQL reads. It does not by itself provide bounded memory or eliminate registration validation. |

The storage choice is normalized tables with versioned model and interval bodies.
`sync_clock_models.payload_json` contains a `posetrak.sync-model-body.v1`
envelope with a body excluding `id` and `pts_segment`. Their SQL columns are
authoritative. `sync_time_intervals.payload_json` contains a
`posetrak.sync-interval-body.v1` envelope whose body excludes `first_frame`,
`end_frame`, `model_id` and `support`. Its boolean `model_reference_present`
preserves the wire distinction between an absent optional model reference and
an explicit null. It does not store the reference value. Both repositories
hydrate the wire records from these columns, reject unknown envelopes and
repeated structural fields, and retain all evidence, provenance and unknown
uncertainty. Ledger and translation identities/digests remain unchanged.

Complete old payloads require the explicit `convert_policy_bodies(connection)`
prototype conversion. Normal repository reads and opening a database never
reinterpret them. The conversion validates every JSON/SQL relationship and
complete wire map before updating bodies, preserves identities and null
uncertainty, then checks wire equality again. An owned immediate transaction
or caller-preserving savepoint covers validation, all writes and hydration;
any refusal or late failure rolls it back. Only copies of recorded imports
are used for conversion verification.

Policy storage uses session schema 75 and native detection producer ownership
uses schema 76. The migration
installs tables and converts any existing prototype bodies using individual
statements in the migration owner's transaction. No live path rewrites DDL or
uses `executescript`. The historical format-column helper is frozen and is not
an active upgrade path; new conversion code does not call it.

### Database-only transfer fixture and comparison

The implemented test fixture and oracle are in
`python/tests/db/transfer_fixture.py` and `test_policy_transfer_fixture.py`, with
`cpp/tests/transfer_reader.cpp` providing native snapshots. The fixture uses three
calibrated cameras and a moving rigid triangle, canonical and qualified translated
producer indices, explicit invalid timing, null uncertainty, manifests and human
edits. All media locators are absent and no analysis cache is created.

A complete SQLite backup is the positive control: all four reader payloads,
camera parameters, frame estimates and rejection reports must match exactly.
Each reader admits 62 of 75 frame groups and rejects 13 clock-reset groups.
The actual tracker CLI runs independently on both databases with a fixed root
seed and manual settings. Only new run IDs count. States, covariance and projected
observations are compared within 1e-9; camera/marker ordering, frame identities,
inlier/outlier decisions, modes and tracking status match exactly. A changed state
is rejected by the comparison. Binary and settings digests are retained.

The backup control is supplemented by passing public API and CLI source/export/
re-import gates. Fresh tracker runs are required in every database. Missing
ledgers, translations, registrations, manifests or calibration inputs and
conflicting immutable IDs raise TransferError before destination changes;
required skips refuse both real and dry runs. Copying only the policy header and
anchors fails. Native readers can still silently lose bindings without manifests
or substitute missing intrinsics, so the transfer boundary validates those inputs
explicitly. CLI tests cover late copy failure, cleanup, publication races and
byte-for-byte preservation of existing files in dry runs.

The fixture tests require POSETRAK_TRANSFER_READER and POSETRAK_TRACKER to name
the built probe and CLI; missing configuration fails rather than silently skipping.
Policy transfer has no expected-failure exemption. Meson registers the same suite with
both targets as dependencies. The normal tracker runtime libraries must be on the
process library path; on Windows this includes the configured Pinocchio runtime.


Create a disposable session using the real schema and current import/registration
APIs. Include three cameras with consistent intrinsics/extrinsics, an explicit
manual tracker configuration and a small deterministic rigid skeleton/trajectory.
Provide a usable common-reference policy with known accepted frames, an explicit
unqualified candidate span and a true coverage gap, plus null uncertainty; register canonical and qualified translated
producer spaces; populate labelled points, dots, keypoint manifests/candidates and
required subject assignments/edits. Use missing media locators from the beginning
and create no analysis caches or GUI state.

Run the actual C++ tracker CLI on the source under fixed settings and seed, then
export and run it from the exported database, then import into another disposable
session and run again. Use an isolated result namespace for each run so copied
results cannot masquerade as rerun output. Compare the four native reader payloads,
accepted/rejected frame sets, mapped frame times and reason counts exactly; compare
tracker states and numeric results with absolute/relative tolerance 1e-9 on the same binary/platform and fixed seed, with matching
discrete assignments and initialization outcome. Store a normalized configuration
digest and settings in each comparison. Paths, generated run IDs and timestamps
are excluded only as metadata, never camera/frame identities or accepted data.
The policy frame/clock and its null uncertainty must also round-trip identically
through Python import and native loading.

The negative fixture contains only `sync_configs` and `sync_points` for the
policy header: repository load and native tracking must fail before admitting
observations, with a missing-policy-dependency error. Separately remove a ledger,
translation, registration, manifest and calibration dependency to prove each is
required. Exercise direct export/import APIs and CLI, dry runs, required-table
skips, conflicting IDs, refused-output cleanup and failures during writes.
Snapshot schema and data before injected failures and require equality after
rollback; verify `foreign_key_check` and connection transaction state afterward.

Public policy transfer is admitted by the passing positive and negative gates.
Full Python and native suites gate every implementation commit. No single-file
three-camera integration or image-producer migration is included here.

Python legacy anchor and interpolation types live in posetrak.sync.legacy. The
setup application retains compatibility imports; core repository loading does not
import the GUI for these types. load_sync_table and load_time_map delegate format
admission to the repository. UnsupportedSyncFormat is also a ValueError and legacy
refusals preserve the consumer name and existing message format.

Native SyncConfigRepository.inspect returns a validated identity/format summary
for already-loaded camera bindings, without reconstructing a ledger. Camera setup
uses load once; SessionReader delegates subsequent format checks to that same
repository owner. Legacy anchor reads live in db/sync_repository.cpp; the
requires_policy helper is removed. Returned snapshots and anchor values own their
data and the repository adds no process-global cache.

LegacyConfig retains immutable anchor, FPS and video/label snapshots. Its records
and first_record adapters preserve the data projections, ordering and filters used
by compatibility readers without exposing raw anchor SQL. File locators are kept as
values; numerical admission does not resolve or open media. Consumer-specific FPS
fallbacks and the visualization empty result for an unknown configuration remain
unchanged. No require_legacy_consumer call sites remain.


The policy transfer planner in posetrak.db.transfer_plan owns immutable table-row
snapshots. prepare_policy_transfer expands semantic children and declared/explicit
parents to a fixed point under a read snapshot, then validates repository timing,
producer registrations, explicit manifests and calibration inputs. It refuses
nonempty required-table skips, missing dependencies and incompatible destination
schemas or immutable identities with TransferError. Snapshot rows preserve storage
values, including null uncertainty; they are not a second numerical timing API.
The raw anchor copy remains in trial_export._snapshot_rows, an operation-scoped
storage exception. Public policy export and import consume this same validated plan.


The policy snapshot writer applies one immutable plan under BEGIN IMMEDIATE, or a
savepoint when the caller already owns a transaction. It checks primary and unique
identities before insertion and again under the write lock. SQL, progress-callback
and final-validation failures roll back the complete write unit; caller-owned work
and transaction/foreign-key settings are preserved. Deferred constraints allow
cyclic dependencies without disabling foreign-key enforcement. Subject-label
triggers reconcile only newly generated rows, preserving interleaved people,
objects and tombstones. A dry run validates the same snapshot and returns the same
logical row counts without writing. Registry-only application is a separate
connection/transaction boundary. Candidate writer controls compare all four native
readers and independent actual tracker reruns across source and two copied DBs;
the public API and CLI gates exercise the same writer.


Optional registry mirroring is preflighted along with the session, then committed
on its own idle connection before the session write. There is no cross-connection
atomicity claim: a later session failure leaves the registry mirror committed,
rolls back the session and raises registry_committed_session_failed. Dry runs
leave both unchanged. The CLI opens existing import targets without implicit
migrations; a dry run writes the session inside a transaction that it rolls back. Export stages in an owned directory beside the
requested output, checkpoints/closes a standalone SQLite database, then publishes
with an atomic no-replace hard link. Publication failure removes only staging;
preexisting or concurrently created output files are preserved. The filesystem
must support hard links; failure is reported without replacing the destination.


The schema-driven transfer drift guard classifies every session table, including
embedded registry tables, against the actual CHILDREN/SOFT_PARENTS/REGISTRY_TABLES
rules and declared SQLite foreign keys. Exact named exceptions distinguish
optional/manual traversal from omitted machine-local settings, transports and
worker heartbeats. Every undeclared _id/_ids column or documented table reference
must have a soft-parent edge or a reasoned exact column exception. Local detector
indices, packed arrays, composite model/revision keys and polymorphic identities
are explicitly explained. Stale links/exceptions and injected future tables,
columns or documented references fail with their names. New children and
self-references cannot classify themselves; excluded tables do not make their
parents portable. Registry additions also require mirror classification.
The guard scans column-adjacent and explicit named schema comments; it does not
infer IDs inside arbitrary JSON or unfamiliar documentation syntax.

### Single-file marker pipeline: readiness and implementation design

This design covers three-camera ArUco object detection, finalisation and tracking
from a policy time map. It authorizes no implementation by itself. Chapter
recordings and body/Cutie workflows remain separate. Old runs retain their
legacy identity; a canonical run is always a new attempt.

#### Real-recording gate prerequisites

A tracking session needs explicit camera instances and exact-mode intrinsics,
a registered metric marker body with dictionary/IDs/corner geometry, a compatible
rigid skeleton and landmark manifest, a capture object and scene/subject setup,
and accepted camera extrinsics in one shared frame. Each selected camera must
have one source file and a source-qualified policy/producer binding. Timing-only
imports are not spatial calibration sessions.

Use independent calibration/setup views and held-out checks. A static object
reconstructed with camera poses fitted to that same object can exercise software
admission, but cannot independently establish spatial or physical synchronization
accuracy. A moving-target gate needs independently qualified geometry and spatial
calibration. Occlusion tests must distinguish clock recovery from marker visibility;
never synthesize measurements because a clock recovered. Any provisional spatial
setup requires explicit review acceptance before the existing-recordings gate.

Capture-specific inventories, calibration candidates and support intervals belong
in the sync-device evidence repository: [recording readiness](../../../sync-device/doc/reviews/single-file-marker-recording-readiness.md).

#### Frame-identity boundaries and proposed ownership

Paths below are relative to the Posetrak repository unless stated otherwise.

| Boundary | Existing behavior | Required work for policy marker runs |
|---|---|---|
| Job creation | `cli/detect.py::cmd_run` constructs `MarkerDetectionPipeline`; its `_load_cameras` deliberately calls `SyncConfigRepository.load_legacy`. C++ `SessionReader::load_cameras` has a defensive one-outcome check. | One shared typed preflight at marker job construction, reached by CLI and direct callers, counts selected source files per physical camera and rejects duplicates before a run row, worker, decoder or detector is started. Name the camera/files and explain that verified chapter support is unavailable and a validated single-file recording is required. Require three distinct cameras for the demonstrator; a three-file/two-camera input is insufficient. Do not weaken the current refusal before native provenance is available. |
| Full-file native decode | `analysis/native_video.py::VideoFrames` counts presentation ordinals sequentially, retains integer PTS/rational time base, starts domains on reset/duplicate PTS or shape changes, checks cancellation and owns container close. It rejects undeclared rotation. `analysis/shared_pass.py::SharedAruco` can share typed native-frame detections. | Reuse/consolidate this Posetrak-owned source for the marker path, with a completed source-qualified ledger and explicit decoder/version identity. An interrupted partial index is not a completed ledger. No second FPS-based ordinal implementation. Domain assignment records a discontinuity; it does not by itself qualify an ambiguous seek or clock bridge. |
| Selected decode and seek | `detection/frame_source.py::_seek_av`, `_iter_frames_av` and `iter_frames_at` use FPS/PTS arithmetic and can label a post-seek image with the requested integer. `frame_readers.py` transports only integer/image pairs. | Use typed decoded identities matched against the stored ledger. Sequential-from-start is the first correctness fallback; optimize seeking only after exact ordinal/PTS/domain matching passes. Never label an image merely because its PTS is at or after a target. Reject unresolved duplicates/reset-domain selection. Preserve cancellation, bounded transport and safe early close in both supported reader modes. No OpenCV ordinal-only fallback for canonical runs. |
| Image coordinates | `calibration/fiducial_markers.py::ArucoDetector` returns raw image corners. `MarkerKeypointWriter` stores ordered float32 corner blobs. Native analysis reports `native-v1` / native distorted pixels; the old detection source silently applies rotation. | Carry an explicit immutable image-view transform and coordinate convention alongside frame identity. Start with the identity native distorted view; declare/reject other views until their mapping and intrinsics compatibility are tested. Frame space and pixel transform are distinct identities. Preserve marker order, corner winding, confidence/NaN conventions and `pixels_are_undistorted=0`; never substitute the undistorted K for raw-pixel K. |
| Detection persistence | `app/pose/db_cache.py::create_marker_detection_run` stores detector settings and ordered marker IDs. `MarkerKeypointWriter.add_frame` stores only run/video/integer plus corner blobs; there is no immutable per-run/video ledger producer binding. | Persist a typed per-run/video producer association before admitting canonical rows: source ledger/index-space identity, image transform/coordinate convention and decoder/producer versions. Derive source hash through the ledger instead of treating a path as identity. Use dedicated relational ownership, not an ad hoc `config_json` capability flag. Update schema docs, transfer closure and drift tests with any new table. Missing metadata means legacy/unqualified, never inferred canonical from equal frame counts. Local detections may be retained without a usable shared clock. |
| Crops/masks/cache | The ArUco-only path needs full frames and no person crops/masks. Optional dot/mask paths and `app/pose/wide_crop_cache.py`, `detection/proxy_cache.py` and `app/pose/frame_cache.py` include ordinal-only or old-domain assumptions. `SharedAruco` is a bounded source-qualified external analysis cache, not run provenance. | Disable incompatible optional cache/mask paths for the initial policy marker slice or version their keys with source/index-space/transform identities before allowing them. No reuse by filename and integer. Add a negative stale-cache test even for the cache-free marker default. Do not claim full body/Cutie cache support in this slice. |
| Finalisation | `app/pose/finalise.py::finalise_object_to_db` calls `load_legacy`, makes a `SyncTable`, converts each integer to shared time and copies blobs to `source='markers'`; current re-finalisation can replace an untracked sequence. | Create a new policy sequence with the exact source producer association copied/validated into its per-video binding, preserving native ordinals and blob bytes. Load the policy once and bind each producer once; use frame-reference time, never per-corner timing or FPS. Apply the shared-time window after mapping; skip/report unusable frames by reason. Persist sequence association and observations atomically. Preserve local detections and existing sequences/runs. A legacy detection run cannot be promoted to canonical by finalisation. |
| Stored producer/clock attachment | `sync/from_analysis.py::compile_time_map` compiles neutral optical evidence; `db/time_maps.py::import_analysis_time_map` imports through `import_time_map`. `register_observation_space` validates sequence/video/ledger bindings. `db/timed_observations.py::build_sync_job` creates a typed `SyncJobContext` from these rows. | Attach compiled policy models/support to the same Posetrak source ledger used by detection; compare immutable ledger/transform identities, not frame counts or FPS. Add typed producer repository APIs for detection admission and finalisation; storage codecs may encode bodies, but public/job interfaces take typed values, not JSON maps. Carry the full detection verification into the sequence binding; do not synthesize it only after detection. Optical JSON is an import boundary, not a per-frame consumer API. |
| C++ input | `cpp/src/db/sync_repository.cpp` loads the policy snapshot; `SessionReader::build_sync_job`, `observation_clock` and `read_observations` bind each video clock once, use `time_for_frame`, filter unsupported/windowed frames and report reasons. Marker points use the labelled-observation path. | Retain these semantics and prove them with real finalized `source='markers'` rows from all three cameras. No timing-core redesign is needed merely to pass a new producer binding. Keep the camera-loader restriction as defense after the earlier job preflight. Assert actual tracker input/result rows, not just a successful clock lookup. |

The sequence binding remains `sync_observation_spaces`. A new detection binding
must carry equivalent immutable source/index/transform ownership, but its exact
SQL name and schema number require the implementation's migration review. Its
repository returns owned immutable producer values, reusable by the detector,
finaliser and job builder; no live SQLite cursor or configuration-sized JSON
object crosses those interfaces. The source/index identity is valid independently
of a solved optical clock. Attach a clock only when its source-qualified ledger
matches or an explicitly validated translation is available.

#### Deterministic three-video fixture

Render a rigid board with three distinct DICT_4X4_1000 tags of known 0.16 m
sides and known corner transforms. Use a 960 x 720 native distorted-pixel domain
with supplied pinhole intrinsics (for the baseline, zero distortion), focal
length about 850 px, three non-collinear camera centers around x=-0.7/0/+0.7 m
looking at a target near z=2.5 m. Choose tag spacing and camera poses so every
view has several decodable, roughly 50 px-wide tags. Store exact camera poses,
marker-body/skeleton definition and an analytic smooth SE(3) trajectory with
translation in x/y/z and small rotation. Project each tag with its full corner
geometry and rasterize with a white margin, correct corner winding and visibility.
Add an independent binary image/frame identifier outside the target; never
substitute it for actual ArUco detection. Use exact pose initialization and fixed
tracker settings so the test measures ingestion and filtering rather than a
separate initializer or random-seed experiment.

Encode lossless FFV1 in Matroska through PyAV, explicitly setting encoder and
stream time bases to 1/1000 s. Use modest-duration files with baseline 40 ms
cadence. Probe the resulting native PTS and independently verify decoded image
hashes/barcodes against the render manifest; a muxer rebasing or rounding the
requested PTS fails fixture generation, not the pipeline under test. Truth is
rendered at each camera's physical sampling time; camera PTS origin is not world
time. The typed ledger uses dense presentation ordinals over retained images.

| Fixture variation | Construction and assertions |
|---|---|
| Baseline three-camera path | Native decode, actual ArUco detection, marker finalisation and optimized C++ tracking all run. Assert each of three cameras contributes nonempty accepted observations, correct marker slot/blob geometry and bounded pose/reprojection error against independent rendered truth. Keep numeric spatial tolerances separate from exact frame/provenance equality. |
| Nonzero-origin CFR | Camera A starts at +2700 ticks with 40-tick steps. Its first decoded image is ordinal zero, not FPS times the origin. Shared clock subtracts that origin. |
| Zero-origin VFR | Camera B starts at zero with a repeated cadence such as 40/20/60/80/40 ticks. Ordinal counts decoded images; every native PTS and image identifier matches the manifest. |
| Combined origin/VFR | Camera C starts at +5300 ticks with a different VFR pattern. Run all three together, not only as isolated unit variants. Exact native integer/rational timestamps survive persistence. |
| Skipped frames | Omit selected rendered samples before encoding while retaining their physical time/PTS gaps; the surviving ordinal is dense but is not the original render-sample number. Separately use detector stride and selected-decode requests to skip processing without compacting ordinals. Assert image ID, native ordinal and stored row identity at both sides of every gap. |
| Random access | A fixed-seed request list includes zero, keyframe neighborhoods, forward/backward requests, duplicates and last/out-of-range ordinals. Compare every delivered image/identity with an independent full sequential decode. Sequential fallback is valid; an approximate seek is not. |
| Source replacement | Use another file with the same dimensions, frame count and nominal rate but different pixels/hash. Refuse binding/reuse before canonical rows or a successful run are published. Test changed mode/transform and stale caches separately. |
| Ambiguous PTS | Encode an explicit duplicate PTS pair and a reset-domain variant; verify the demuxed identities contain those conditions. Reject unresolved selected lookup across the ambiguity, or use a full sequential ordinal/domain match with explicit unsupported boundary timing. Do not equate a repeated PTS with a unique ordinal. If the muxer rejects/normalizes this negative fixture, generate controlled Matroska packet timecodes or stop for fixture review; a mock-only case does not count as the actual decode gate. |
| Unsupported interval | Mark a known physical-time span invalid in the policy, with supported observations before/after; retain local marker detections there. Finalisation/tracker receive no gap measurements and report the exact frame IDs/reasons. A separate qualified-interpolation case tests both policy settings; do not fill the invalid span through FPS or a tracker prediction. |
| Lifecycle and immutability | Cancel during index/decode/detection and close early; no completed canonical provenance or successful partial run is published. A retry creates a new run. Reopen the DB, compare persisted run/sequence associations and byte-identical corner blobs, and prove legacy rows are unchanged. Multi-file input fails before detector/decode invocation and before any run row. |

The required per-frame evidence is the rendered image identifier, decoded native
identity, producer binding, persisted detection/observation key and C++ acceptance
or rejection reason. Track predictions through a gap may exist, but they are
not measurements and must not appear as accepted observations there.

#### Delivery order and gates

Each implementation commit keeps both full Python and native suites green,
without tag filters; include positive and negative regressions with the behavior
introduced. Keep a not-yet-supported path explicitly refused rather than adding
a broad expected failure to existing working gates.

1. **Fixture and native source contract.** Add generated images/videos, truth and
   decode/seek/transform/lifecycle tests; consolidate the marker source behind
   typed frame identities. Keep policy marker admission refused while its stored
   provenance is not ready. Freeze independent image/PTS truth before wiring
   storage. No GPU dependency.
2. **Producer persistence and job admission.** Add immutable per-run/video binding
   storage/repository, migration/rollback/schema/transfer drift tests and the
   early single-file preflight. Only a verified native producer may tag a new
   run canonical. Preserve the legacy path and optional-cache refusals.
3. **Marker production and finalisation.** Integrate actual ArUco detection and
   exact sequence binding copy, atomic finalisation, mapped-window/support reports
   and byte preservation. Complete the deterministic three-camera tracker gate;
   none of its required cases is a permanent expected failure.
4. **Existing-recordings gate.** Build disposable S1/O1 spatial sessions only after
   the provisional-versus-qualified calibration choice is reviewed. Use the
   actual optical result, new detection runs and new sequences, with all three
   selected cameras contributing accepted S1 measurements. Verify O1 invalid,
   interpolated and recovered support without inventing observations under an
   occlusion. Report timing/coverage separately from spatial calibration and
   independent physical timing accuracy.
5. **Database-independence gate.** Save a files-present baseline, then make all
   source videos and external result/index/intensity/marker/crop caches
   unavailable to a fresh process. From the session DB alone, compare policy
   estimates, accepted/rejected frame/corner keys and reason counts exactly, and
   new tracker outputs under fixed settings/seed and the established numeric
   tolerance. Distinguish newly generated outputs from copied tracking rows.
   No path existence check or source rehash may be required after admission.
   Image display is outside this DB-only computation. Restore test inputs after
   the gate; never delete original capture data.

Policy marker jobs use the verified native source and immutable detection/video
producer rows. Finalisation creates a new sequence, preserves corner bytes and
native ordinals, copies the exact producer verification, and reports timing
exclusions. Native distorted pixels are supported. Reflective-dot detection runs
on the same verified frames and is refused for a recording with several files per
camera; finalisation copies dot rows with the frame times of their camera, and
every camera of the configuration gets a producer row even if the run decodes only
some of them. Masks numbered by unqualified frames are refused. A run processes the
frames timed within its range. The parallel entry point uses the cancellable sequential
native implementation until a qualified parallel producer is available. The
generated-video gate includes an optimized tracker run and fresh-process DB-only
comparison. Existing-recording spatial validation remains subject to its explicit
calibration acceptance gate.

The offline prototype-copy conversion utility belongs to sync-device/tools and
is not a new Posetrak command, ingestion step or startup migration.

## Native decode performance proposal

[Native marker decode performance](native-marker-decode-performance.md) describes
isolated measurements, implemented bounded software threading and its run audit,
and alternative single-pass completion/publication and hardware designs. Thread
configuration does not enter producer identity; the two-pass verified native
source and publication contract remain unchanged.

## Proposed virtual chapter recordings

See [Virtual camera recordings and verified chapter boundaries](virtual-camera-recordings.md)
for the design proposal, schema, boundary evidence gates and implementation order,
and its [caller inventory](chapter-recording-callers.md) for the reader/workflow scope.
Chapter support remains rejected pending implementation and all admission gates.
