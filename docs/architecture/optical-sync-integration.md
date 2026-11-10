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
The [current policy API](policy-time-maps.md) documents the transitional JSON-based
implementation. [Legacy sync JSON](../sync-metadata-format.md) and the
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
| Support | Whether a mapping is observed, interpolated, extrapolated or invalid, distinct from the evidence that justifies it. | A bracketed occlusion can be qualified interpolation; an unqualified prediction is unusable extrapolation. |
| Frame reference | The physical or operational event the reported frame time estimates. | Beacon-effective response at a specified image location, rather than every pixel's exposure centre. |
| Qualification | Evidence and limits allowing a particular timing claim or operation. | An identified gap profile allows interpolation up to a specified duration. |
| Clock model | A mapping from native PTS seconds to shared seconds within a continuity domain, with parameter uncertainty. | `shared_s = rate * native_pts_s + offset_s`. |
| Optical bank | One physical LED strip on a wand face, containing its fine and coarse timing emitters. | One 14-LED strip: 12 fine-sequence emitters and two coarse emitters; the signal can be replicated on other faces. |
| Producer | The decoder/detector/importer that assigned frame numbers to stored measurements. | A native decoder or a separately verified decoder with missing prefix frames. |

An ordinal is an identity, not a timestamp. Image rotation, crop and undistortion
are separate coordinate transforms; proving frame identity does not prove that a
keypoint is expressed in the calibration's pixel coordinates.

## Consumer interface

Python clock values, parsing, job binding, returned reports and a typed body-label
DB reader are implemented. Native clock values and parsing are implemented;
native job/reader bindings remain proposed in the status table below. Configuration repositories and chunked streams are separate proposed
boundaries. Existing legacy admission guards remain active.

### Configuration and job binding

`load(config_id, requirements)` returns an explicit legacy/policy variant. Thin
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
| `FrameAddress` | `video_id`, `ordinal`, `index_space_id`, optional `pts`, `time_base`, `pts_segment` | Implemented frozen/slotted value | Proposed |
| `NativeFrame` | `ordinal`, exact integer `pts`, rational-string `time_base`, `pts_segment` | Implemented | Implemented |
| `FrameLedger` | `id`, `source_sha256`, `decoder`, `stream_index`, `transform_id`, tuple `frames`, tuple `translations` | Implemented | Implemented |
| `IndexSpace` | `id`, `source_sha256`, `decoder`, tuple `rows`; each translation row adds `canonical_ordinal` to native identity | Implemented | Implemented |
| `TimeReference` | `id`, `kind`, optional tuple `location`, `calibration_status`, opaque `wire_json` | Implemented | Implemented |
| `TimingUncertainty` | optional tuple covariance, `reference_pts_s`, `systematic_status`, opaque `wire_json`, optional `evaluated_clock_variance_s2`, `evaluated`, optional `readout_spread_s` | Implemented | Implemented |
| `ClockModel` | `id`, `pts_segment`, `rate`, `offset_s`, enum `source_kind`, typed `reference`, `uncertainty`, optional `temporal_calibration`, opaque `wire_json` | Implemented | Implemented |
| `SupportInterval` | `first_frame`, `end_frame`, optional `model_id`, enum `support`, `evidence`, typed `reason`, optional `qualification`, opaque `wire_json` | Implemented | Implemented |
| `TimeEstimate` | `usable`, typed `reason`, optional typed `frame_address`, optional `producer_ordinal`, accepted/candidate seconds, optional tuple integration interval/location, reference/support/evidence/calibration/model/policy/qualification identities, typed uncertainty, optional selection offset | Implemented | Implemented |
| `Policy` | `id`, existing boolean flags, opaque `wire_json` retaining supplied fields | Implemented | Implemented |
| `ImageLocation` | `u`, `v`, coordinate domain, transform ID, optional tuple footprint | Implemented | Implemented |
| `TimingReason` | `wire_reason`, derived enum code; custom unsupported reasons round-trip unchanged | Implemented | Implemented |
| `ReasonCode`, `SupportKind`, `SourceKind`, `SelectionMode` | Enumerated reason/support/source/selection conventions | Implemented | Implemented |
| `SyncConfig` | Legacy/policy variant with configuration identity and capabilities | Proposed repository API | Proposed |
| `ConsumerRequirements` | Supported `capabilities`, optional `reference_kind`, `reference_id`, `epoch_id`; repository-format admission remains separate | Implemented | Proposed |
| `ProducerBinding` | Video/camera, producer space and canonical ledger IDs, owner kind/ID, transform and immutable verification provenance | Implemented | Proposed |
| `SyncJobContext` | Configuration ID/snapshot, producer set, epoch and reference requirements; checked once by `build` | Implemented | Proposed |
| `BoundFrameClock` | Context, video ID and verified producer; owns the worker's evaluator | Implemented | Proposed |
| `FrameSupportRange` | Canonical half-open bounds, domain, support, usability/reason, optional sampled-time bounds/reference | Implemented | Proposed |
| `TimingReport` | `sequence_id`, `reader`, `input_frames`, `kept_frames`, `outside_window_frames`, frozen `counts`, bounded `estimate_samples`, `samples_truncated` | Implemented | Proposed |
| `ObservationQuery` | Sequence, mutually exclusive person/subject selector, source set, optional half-open shared window | Implemented | Proposed |
| `SharedTimeWindow` | `start_s`, `end_s`; half-open interval | Implemented | Proposed |
| `TimingCount`, `TimingSample` | Camera/video/reason/frame count; bounded video/producer-ordinal/estimate sample | Implemented | Proposed |
| `ObservationReadResult` | Immutable labelled `frames` and `report`; raw point indices/coordinates/confidences and image-domain flag retained | Implemented for body source | Proposed |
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

The Python repository and chunked delivery interfaces remain proposed. Current
`require_legacy_consumer` guards and legacy loader behavior are unchanged.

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

Camera setup reads typed metadata and binds a typed snapshot. Native DB
measurement loops still use the compatibility serializers until the job-context
reader migration; no JSON-free measurement-loop claim applies to that adapter path.
The legacy camera archive remains an explicit boundary serializer.

Proposed C++ signatures (ID wrappers, immutable structs and enums are implied):

```cpp
using SyncConfig = std::variant<LegacyConfig, PolicyConfig>;
class SyncConfigRepository {
 public:
    SyncConfig load(SyncConfigId const&, ConsumerRequirements const&) const;
    LegacyConfig load_legacy(SyncConfigId const&) const;
    PolicyConfig load_policy(SyncConfigId const&) const;
    ProducerBinding sequence_producer(SequenceId const&, VideoId const&) const;
};
class SyncJobContext {
 public:
    static SyncJobContext build(PolicyConfig const&, std::span<ProducerBinding const>,
                                ConsumerRequirements const&);
    BoundFrameClock bind_video(VideoId const&) const;
};
class BoundFrameClock {
 public:
    TimeEstimate time_for_frame(std::uint64_t producer_ordinal) const;
    TimeEstimate frame_at_time(double shared_seconds,
                               SelectionMode selection = SelectionMode::Nearest) const;
    TimeEstimate time_for_observation(std::uint64_t producer_ordinal,
                                     ImageLocation const&) const;
    std::span<FrameSupportRange const> support_intervals() const;
};
struct ObservationQuery {
    SequenceId sequence_id;
    std::optional<int> person_id;
    std::optional<SubjectId> subject_id;
    std::vector<ObservationSource> sources;
    std::optional<SharedTimeWindow> shared_window;
};
class ObservationReader {
 public:
    TimedFrameStream read_chunks(ObservationQuery const&, BoundFrameClock const&,
                                 std::size_t chunk_frames = 256) const;
};
class TimedFrameStream {
 public:
    std::optional<TimedFrameChunk> next_chunk();
    TimingReport report() const;
};
```

### Errors, selection and support

| Outcome | Proposed representation | Consumer action |
|---|---|---|
| Configuration has an unsupported/wrong format | Exception `UnsupportedSyncFormat`; also used by both thin loaders. | Refuse that consumer/configuration combination. |
| Missing/corrupt stored policy, invalid schema or unsupported required capability | Exception `SyncLoadError`, with code and path, in both languages. | Report a configuration load failure; do not substitute anchors/FPS. |
| Unverified producer, wrong video/ledger/owner or transform binding | Python exception `ProducerBindingError`; native equivalent proposed. | Stop the job and obtain a verified producer registration. |
| Incompatible common epoch/reference across the selected cameras | Python exception `SyncReferenceError` from `SyncJobContext.build`; native equivalent proposed. | Refuse fusion of that camera set. |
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
segment. Shared-time bounds can be absent when no valid mapping exists. Python bounds are
the closed envelope of retained sample times, while canonical ordinal ranges are
half-open; they do not claim an exposure interval beyond the last retained frame. C++ spans
reference immutable data whose lifetime is retained by the bound clock/context.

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

The following native loop includes proposed repository and streaming APIs. A real
streaming merge must bound per-video buffers and retain the history/lookahead
needed by its consumers before it replaces materialized reads.

C++ policy branch:

```cpp
std::vector<ProducerBinding> producers;
for (auto const& video : video_ids)
    producers.push_back(repository.sequence_producer(sequence_id, video));
auto job = SyncJobContext::build(policy_config, producers, tracking_requirements);
ObservationQuery query{sequence_id, person_id, std::nullopt,
                       {ObservationSource::Body}, shared_window};
std::vector<TimedFrameStream> streams;
for (auto const& video : video_ids)
    streams.push_back(observation_reader.read_chunks(query, job.bind_video(video)));
for (auto const& frame : merge_in_shared_time(streams)) {
    if (!frame.estimate.usable)
        continue;
    tracker.add_frame_observations(frame.observations, *frame.estimate.time_s);
}
std::vector<TimingReport> reports;
for (auto const& stream : streams)
    reports.push_back(stream.report());
return reports;
```

Each returned `TimingReport` carries rejected reasons and retained estimates/
uncertainty to the job result or GUI. Unknown variance is not replaced with zero.
A completed report covers consumed input; cancellation returns a partial report
marked incomplete rather than implying that unread frames were accepted.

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
| `posetrak/db/trial_export.py` | Resolves the selected capture/trial dependency graph before copying. Export admits legacy configurations only. Import still uses the existing copy plan. | Export refuses policy configurations before destination changes, including dry runs. The transfer plan lacks `sync_map_policies`, `sync_map_videos`, `sync_frame_ledgers`, `sync_index_translations`, `sync_clock_models`, `sync_time_intervals` and `sync_observation_spaces`. |
| `posetrak/db/reassign_camera.py` | Reads capture videos/camera models/modes/result references; writes `capture_videos`, legacy `sync_points` camera IDs and `session_cameras`. | Leaves stored policy video camera/mode metadata, ledgers and producer registrations unchanged. |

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

The table describes valid `legacy-anchors` and `policy-time-map-v1` configurations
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
| `posetrak/db/sync_lookup.py :: load_sync_table` and `app/setup/db_context.py :: DBContext.load_sync_config` | Legacy and policy, dispatched by format | Policy returns `PolicySyncTable`; no policy-format error on load. A provenance-free forward call raises `ValueError: unverified_frame_index_space: optical/policy observations need producer index metadata`. A lookup without the canonical ledger ID raises `ValueError: unverified_frame_index_space: select frames using the canonical decoder ledger`. | Callers must provide verified producer identity; adopting the proposed typed interface removes the legacy-looking signature mismatch. |
| `app/pose/main.py :: _load_sync_table` and `app/pose/stitcher_panel.py :: _load_sync_table` | Legacy and policy via the reader above | Same adapter errors as above; these wrappers add no policy-specific error. | Downstream crop/frame services must bind their own producer instead of assuming adapter load implies image compatibility. |
| `cpp/src/db/session_reader.cpp :: SessionReader::load_cameras` | Legacy and policy | The legacy `sync_points` query is followed by policy binding. Multiple policy outcomes for a camera raise `std::runtime_error: Policy camera requires exactly one chapter-specific video outcome`. | Chapter-aware addressing/admission; a shared validated timing context avoids repeated reconstruction. |
| `SessionReader::load_observations`, `load_unlabeled_candidates`, `load_keypoint_candidates`, `load_keypoint_choice_data` | Legacy and policy | A missing sequence/video registration raises `std::runtime_error: unverified_frame_index_space: sequence producer metadata required`. Unusable frame estimates are excluded and reported by camera/reason. | Upstream production detection/finalisation must provide that verified registration. |
| `Camera::get_timestamp` | Legacy ordinal-only calls | Policy calls raise `std::invalid_argument: unverified_frame_index_space: explicit producer metadata required`. | Use an explicitly bound policy clock rather than an ordinal-only camera API. |

`DBContext.get_active_sync` excludes policy configurations from automatic legacy
selection. That prevents implicit selection in its callers; it is not evidence
that every direct SQL path supports an explicitly supplied policy configuration.

### Trial transfer and camera reassignment

| Operation | Formats/behavior today | Policy consequence/error | Dependency for policy-safe operation |
|---|---|---|---|
| `posetrak/db/trial_export.py :: export_trials` | Admits legacy timing; checks the selected dependency graph before destination mutation or dry-run copying. | Raises `ValueError: Trial export refuses policy configuration {config_id}: complete policy-table transfer is not supported`. | Transfer and validate the full policy/ledger/translation/producer dependency graph before admitting policy export. |
| `posetrak/db/trial_export.py :: import_trials` | Uses the existing dependency copy plan without policy admission. | An incomplete policy transfer can later fail loading with `ValueError: Policy configuration has no required policy data`. | Preserve and validate policy closure and observation/calibration dependencies, including DB-only tracking in the destination. |
| `posetrak/db/reassign_camera.py :: reassign_cameras` | No policy admission. Changes video/camera and legacy anchor associations, optionally mode/intrinsics; policy video metadata is not rebound. Existing results require recomputation confirmation. | The stored policy can name a different camera from the video. With replacement extrinsics available, native binding then raises `std::runtime_error: Policy camera requires exactly one chapter-specific video outcome`. | Reject incompatible policy reassignment or create/revalidate new policy bindings and affected producer registrations; preserve prior configurations and run meaning. |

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
does not preserve that graph and therefore refuses policy configurations. Policy
transfer requires preserving and validating the complete graph before it can
produce a self-contained tracking input. The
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
The [wire contract](time-map-contract.md) specifies identity and validation. The
[current JSON API](policy-time-maps.md) remains the implemented interface; the typed
reader and job-context interfaces above are proposals.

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

| Current path | Policy reconstruction and comparisons | Counts for that job |
|---|---|---|
| `load_cameras_for_sequence` -> `load_cameras` -> `load_policy_map` | Read policy/video metadata and parse each ledger; construct `TimeMap`; share its pointer among cameras | 1 complete map load, 5 ledger parses |
| `load_observations` -> `load_instance_camera_map` -> `load_policy_map` | Reconstruct and validate the complete map, compare `required_map->document()` with each camera's `policy_document()`, then build instance lookup | 1 map load, 5 ledger parses, 5 whole-map comparisons |
| `load_unlabeled_candidates` -> same helpers | Same reconstruction/comparisons before dot decoding | 1 map load, 5 ledger parses, 5 whole-map comparisons |
| `load_keypoint_candidates` -> manifest -> same helpers | Same reconstruction/comparisons before candidate decoding | 1 map load, 5 ledger parses, 5 whole-map comparisons |
| `load_keypoint_choice_data` -> manifest -> same helpers | Same reconstruction/comparisons before choice-frame/row accumulation | 1 map load, 5 ledger parses, 5 whole-map comparisons |
| **Total** | No process-global map cache currently prevents those reconstructions | **5 complete loads, 25 ledger parses, 20 whole-map comparisons** |

Each reader creates its own `observation_clock`. Its `spaces` lookup lazily reads
one `sync_observation_spaces` index-space ID per visited video, so all four readers
can issue 20 registration lookups. It resolves each input row's frame time through
`Camera::time_for_frame` -> `TimeMap::time_for_frame`; several source rows may name
the same frame. The result is JSON today. A row's decoded points share its mapped
time. Policy cameras bypass stale SQL timestamp filters and apply shared-time
windows to the mapped result. Labelled output is sorted by mapped time; dots and
candidate collections are retained in camera/frame order. A destructor currently
writes rejection counts to stderr.

After migration, a job loads one map through the existing database loading path,
builds one context and passes it to all four readers. The expected totals are one
map load, five ledger parses, zero whole-document comparisons, and one verified
registration per selected producer. `load_instance_camera_map` checks the context's
already bound sequence/camera identities without reloading ledgers. Changing the
selected configuration creates another job context, not a cache invalidation guess.
The required optimized database-path benchmark must distinguish these initial
camera-load costs from the four redundant reconstructions and report both totals.

Python has different current paths; there is no already working equivalent policy
observation job hidden behind the visualization loaders:

| Current Python path | Work for five policy videos |
|---|---|
| `sync_lookup.load_sync_table` or `DBContext.load_sync_config` -> `load_time_map` -> `TimeMap` -> `PolicySyncTable` | 1 map reconstruction and 5 ledger parses per call; no cross-camera whole-document comparison |
| `load_session.load_sync_from_session` -> `require_legacy_consumer` -> `load_time_map` | 1 map reconstruction and 5 ledger parses, then refusal before legacy anchor loading |
| `load_session.load_observations_from_session` -> sequence config -> same guard | 1 map reconstruction and 5 ledger parses, then refusal before `fetchall`; no policy observations returned |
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
the same job never reparse a policy. Native readers will take the same query/context
contract while retaining skeleton/noise/relative-measurement options separately.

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
zero, and one invalid support interval per video. Source hashes distinguish videos.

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

### Migration and verification sequence

Each change is independently reviewable and preserves the existing wire format;
compatibility adapters stay outside the migrated measurement loop.

1. Add the corresponding C++ values/parser and compatibility boundary serializers,
   then the job context. Reuse one typed configuration through camera loading and
   all four native readers; migrate each reader's parameter normalization to
   `ObservationQuery`. Keep a compiling compatibility forwarding overload while
   its callers migrate. Golden harnesses serialize typed results only at test IO.
   Validate bindings once and remove reconstruction/equality from instance lookup.
   Keep any worker-local cache explicitly owned by that worker.
2. Return `TimingReport` with each reader payload and let callers decide how to
   display it. A still-needed stderr adapter is explicit and transitional, consumes
   that returned report and never recounts observations. Update all reader callers
   and test report counts, including all-rejected inputs and exceptions carrying
   the report. No destructor side effect is required by the typed core.
3. Update signatures/type tables and the wire-contract error description in the
   same commits as behavior. Mark only implemented pieces as implemented; the
   repository, admission consolidation and chunked stream remain proposals.

Before each implementation commit, run the full C++ and Python suites without tag
filters. Retain all 897 golden outcomes and five fixed digest vectors; compare the
real S1/O1 maps and support results through typed serialization. Test optional
`producer_ordinal`, unknown uncertainty, unusable ranges and build-time reference
failures. Inspect the four reader loops and query call graph for JSON construction;
keep a source-level regression gate that distinguishes boundary serializers from
query/measurement code. There is no indexed-lookup or concurrency rewrite in this
sequence.

The [real-path benchmark](policy-time-map-benchmark.md) uses one disposable session, five distinct source ledgers,
ten minutes per camera and specified observation counts for all four readers.
Record map-load/ledger-parse counters, whole-document comparisons, elapsed time and
process peak memory for camera setup plus all readers, before and after, with the
same outputs retained. SQL-restricted windows and their separate equivalence/benchmark gate remain deferred.
Use an optimized existing approved build if available; a new build directory needs
confirmation of its F-Secure exclusion. The Python timing-only probe above does not
satisfy this native benchmark gate. Storage consolidation and unsupported legacy
consumer admission remain outside this implementation sequence.
