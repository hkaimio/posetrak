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
evidence. The intended boundary converts that neutral result inside Posetrak.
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
| Optical bank | A physically grouped set of fine and coarse timing emitters. | One wand face's sequencing LEDs and complementary coarse emitters. |
| Producer | The decoder/detector/importer that assigned frame numbers to stored measurements. | A native decoder or a separately verified decoder with missing prefix frames. |

An ordinal is an identity, not a timestamp. Image rotation, crop and undistortion
are separate coordinate transforms; proving frame identity does not prove that a
keypoint is expressed in the calibration's pixel coordinates.

## Consumer interface proposal

**This section proposes an interface for agreement; these types and methods are
not implemented APIs.** Existing `TimeMap` and `Camera` queries exchange JSON or
dictionary fields. That representation is transitional, not the target consumer
interface.

### Bind once and query typed values

The repository loads one immutable configuration snapshot from the session DB.
All readers in a consumer job share it; they do not reconstruct and compare every
camera's complete ledger on each observation-loading call. A policy clock binds
a video and its verified producer index space once. A producer registration comes
from stored ingestion verification; copying a ledger ID onto unverified observations
cannot create one.

| Proposed value | Contents and invariant |
|---|---|
| `SyncConfig` | Explicit `LegacyConfig` or `PolicyConfig` alternative, with configuration ID and capabilities. Format selection happens before interpretation. |
| `ConsumerRequirements` | Accepted formats, capabilities and time-reference requirements. It cannot silently relax a stored policy. |
| `ProducerBinding` | Video, producer index-space ID, canonical ledger ID, owner/run identity and verified transform/provenance. A sequence binding is loaded from its immutable registration. |
| `FrameAddress` | Video ID, canonical ordinal, ledger/index-space ID, native PTS, rational time base and PTS segment. Rejected/ambiguous inputs may have no resolved address. |
| `TimeEstimate` | `usable`, typed reason, optional accepted/candidate time, resolved address, support/evidence, model/policy/qualification identities, frame reference and uncertainty. |
| `TimingUncertainty` | Optional evaluated clock variance, systematic-status description, reference/readout terms when known; absence means unknown, never zero. |
| `TimeReference` | Reference identity/kind/location and any supported physical calibration. Cross-camera fusion requires compatible shared epoch/reference bindings. |

Proposed Python signatures:

```python
class SyncConfigRepository:
    def load(self, config_id: SyncConfigId,
             requirements: ConsumerRequirements) -> LegacyConfig | PolicyConfig: ...
    def sequence_producer(self, sequence_id: SequenceId,
                          video_id: VideoId) -> ProducerBinding: ...

class PolicyConfig:
    def bind_video(self, video_id: VideoId,
                   producer: ProducerBinding) -> BoundFrameClock: ...

class BoundFrameClock:
    def time_for_frame(self, producer_ordinal: int) -> TimeEstimate: ...
    def frame_at_time(self, shared_seconds: float,
                      selection: SelectionMode = SelectionMode.NEAREST) -> TimeEstimate: ...
    def time_for_observation(self, producer_ordinal: int,
                             location: ImageLocation) -> TimeEstimate: ...
```

Proposed C++ signatures (ID wrappers, enums and immutable value structs are implied):

```cpp
using SyncConfig = std::variant<LegacyConfig, PolicyConfig>;

class SyncConfigRepository {
 public:
    SyncConfig load(SyncConfigId const&, ConsumerRequirements const&) const;
    ProducerBinding sequence_producer(SequenceId const&, VideoId const&) const;
};
class PolicyConfig {
 public:
    BoundFrameClock bind_video(VideoId const&, ProducerBinding const&) const;
};
class BoundFrameClock {
 public:
    TimeEstimate time_for_frame(std::uint64_t producer_ordinal) const;
    TimeEstimate frame_at_time(double shared_seconds,
                               SelectionMode selection = SelectionMode::Nearest) const;
    TimeEstimate time_for_observation(std::uint64_t producer_ordinal,
                                     ImageLocation const&) const;
};
```

Configuration/registration corruption, missing capabilities and binding a producer
to the wrong video are load/bind errors. Unsupported timing for a valid input frame
is a returned unusable estimate. A rejected estimate can preserve a candidate time
for diagnostics, but that candidate is not an accepted measurement timestamp.

Forward input ordinals belong to the bound producer. Returned resolved addresses,
including inverse selection, identify canonical frames. An image consumer must use
the canonical decoder or an exact verified translation; it cannot reinterpret a
returned canonical integer in another decoder's space. Nearest selection chooses
the earlier frame on a tie; at-or-before is explicit. Neither fills a support hole.

A legacy configuration is handled by an explicit legacy adapter branch. Its
anchor/FPS behavior remains available to a consumer that accepts it, with unknown
physical reference/quality. It is not relabelled as a canonical or optical producer.

### Worked consumer loops

These loops concern stored observations. `source.frames` supplies grouped input
frames in the registered producer's space; `diagnostics` retains references,
uncertainty and rejection counts for the run. The Python example is pseudocode
using the proposed types:

```python
config = repository.load(config_id, tracking_requirements)
if isinstance(config, LegacyConfig):
    return run_with_explicit_legacy_adapter(config, source)

producer = repository.sequence_producer(sequence_id, video_id)
clock = config.bind_video(video_id, producer)
for frame in source.frames(sequence_id, video_id):
    estimate = clock.time_for_frame(frame.ordinal)
    if not estimate.usable:
        diagnostics.reject_frame(video_id, frame.ordinal, estimate.reason)
        diagnostics.keep_estimate(estimate)  # retains candidate time and uncertainty
        continue
    diagnostics.keep_estimate(estimate)
    assert estimate.time_s is not None
    tracker.add_frame_observations(frame.observations, estimate.time_s)
diagnostics.report_by_camera_and_reason()
```

The C++ policy branch has the same failure path:

```cpp
auto producer = repository.sequence_producer(sequence_id, video_id);
auto clock = policy_config.bind_video(video_id, producer);
for (auto const& frame : source.frames(sequence_id, video_id)) {
    TimeEstimate estimate = clock.time_for_frame(frame.ordinal);
    diagnostics.keep_estimate(estimate);
    if (!estimate.usable) {
        diagnostics.reject_frame(video_id, frame.ordinal, estimate.reason);
        continue;
    }
    tracker.add_frame_observations(frame.observations, *estimate.time_s);
}
diagnostics.report_by_camera_and_reason();
```

`usable=true` guarantees an accepted finite time. Unknown uncertainty remains
attached as unknown; these loops do not invent a noise variance. Diagnostic
pixel-time queries additionally require compatible image coordinates and temporal
calibration; missing calibration makes that query unusable without invalidating
the frame-reference query.

### Questions for interface agreement

1. Should the repository expose the explicit legacy/policy union above, or separate
   `load_legacy`/`load_policy` entry points? Both keep legacy acceptance deliberate;
   the proposal uses a union to make configuration selection visible.
2. Is a separate `ProducerBinding` preferable to passing an index-space ID? The
   proposal requires the binding so a bare string cannot be mistaken for proof of
   the observation producer's identity.
3. Should inverse queries always return canonical addresses as proposed, or select
   only frames available in the bound producer's space? Canonical selection keeps
   one selection rule; producer-space selection needs its own tie/missing-frame rules.
4. Should rejection/uncertainty diagnostics be delivered through a caller-owned
   collector as above or a returned load report? The proposal separates them from
   measurement values and counts frames rather than keypoints.
5. Should common epoch/reference compatibility be enforced when constructing a
   multi-camera job context or passed through `ConsumerRequirements` at each bind?
   The proposal requires a shared compatible reference before fusion in either case.

These choices can be assessed from signatures and examples. If executable behavior
is needed to settle inverse-selection or diagnostic ownership, an isolated prototype
needs a separate decision; it is not assumed by this interface proposal.

## Storage inventory

The inventory below names the **existing** session tables and columns. It is not
a proposed schema. Column definitions, null meanings, blob encodings and constraints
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

### Capture identity, media and calibration

| Existing table | Stored row | Writer | Reader | Actual columns |
|---|---|---|---|---|
| `mocap_sessions` | One session and descriptive metadata. | Session creation/import. | Capture/calibration association and GUI. | `id`, `recorded_at`, `location`, `notes` |
| `captures` | One recording event; links chosen extrinsics and default tracking configuration. | Capture collection/setup. | Sequence, calibration and job selection. | `id`, `session_id`, `extrinsic_calibration_id`, `capture_number`, `label`, `notes`, `default_tracker_config_id` |
| `capture_videos` | One collected media file and its camera/mode/intrinsics binding; paths are locators, SHA/verification fields are provenance. | Collection, mode assignment and file verification. | Video association; image consumers use the path, numerical loaders use stored identities/calibration. | `id`, `shot_id`, `camera_instance_id`, `file_path`, `first_video_frame`, `last_video_frame`, `actual_fps`, `camera_mode_id`, `intrinsics_calibration_id`, `collected_at`, `source_path`, `sha256`, `verify_status`, `verify_notes` |
| `camera_models` | One copied camera-model definition. | Registry import into the session. | Mode and camera interpretation. | `id`, `manufacturer`, `model_name`, `sensor_size` |
| `camera_modes` | One copied image/capture mode; capture settings and calibration defaults are stored here. | Registry/mode import. | Camera dimensions and calibration selection. | `id`, `camera_model_id`, `width_px`, `height_px`, `nominal_fps`, `codec`, `notes`, `default_intrinsics_calibration_id`, `name`, `capture_settings` |
| `camera_instances` | One physical camera identity and label. | Registry/capture import. | Camera association and deterministic ordering. | `id`, `camera_model_id`, `serial_number`, `label` |
| `session_cameras` | One camera membership/label in a session. | Session setup. | Session/camera UI and association. | `session_id`, `camera_instance_id`, `label` |
| `intrinsics_calibrations` | One copied intrinsic solution; focal/principal-point pixels, distortion and original/undistorted matrices/maps. | Existing intrinsic calibration/import. | Image coordinate interpretation, undistortion and camera projection. | `id`, `camera_mode_id`, `calibrated_at`, `calibration_tool`, `distortion_model`, `fx`, `fy`, `cx`, `cy`, `dist_coeffs`, `rms_error`, `notes`, `image_width`, `image_height`, `matrix_original`, `undistort_mapx`, `undistort_mapy` |
| `extrinsic_calibrations` | One session extrinsic-calibration solution header. | Calibration solver/import. | Capture/sequence/tracking calibration selection. | `id`, `session_id`, `calibrated_at`, `method`, `rms_error` |
| `extrinsic_entries` | One camera pose in a solution: row-major float64 R and float64 t, world-to-camera `X_cam = R X_world + t`; t in metres. | Calibration solver/import. | Projection and triangulation. | `extrinsic_calibration_id`, `camera_instance_id`, `R`, `t` |
| `marker_body_definitions` | One copied complete marker-body geometry YAML definition. | Registry/import. | Object calibration and skeleton generation without an external geometry YAML. | `id`, `name`, `yaml_content`, `source`, `created_at`, `notes` |
| `scene_marker_bodies` | One positioned session marker body/anchor, including marker geometry association and pose. | Calibration/setup. | Scene calibration and display. | `id`, `session_id`, `label`, `group_name`, `marker_body_definition_id`, `marker_type`, `dictionary`, `marker_id`, `marker_size`, `R`, `t`, `is_primary_anchor`, `source_extrinsic_calibration_id`, `updated_at` |

### Detection, observations and edit provenance

| Existing table | Stored row | Writer | Reader | Actual columns |
|---|---|---|---|---|
| `detection_runs` | One append-only detector invocation, its parameters, model versions, selection and source/segmentation bindings. | Detection/re-detection launch and completion. | Finalisation and review. | `id`, `shot_id`, `sync_config_id`, `trial_id`, `time_start_s`, `time_end_s`, `detector_model`, `pose_model`, `detector_version`, `pose_version`, `detector_conf`, `pose_conf_threshold`, `pose_input_width`, `pose_input_height`, `status`, `created_at`, `completed_at`, `detector_type`, `config_json`, `capture_object_id`, `seg_quality_run_id`, `seg_revision`, `source_detection_run_id` |
| `detection_keypoints` | One detection frame/track/region payload with coordinates and noise scale. | Detector. | Finalisation and image overlays. | `detection_run_id`, `shot_video_id`, `video_frame`, `track_id`, `region_type`, `keypoints`, `noise_scale` |
| `person_detections` | One detected region/bounding box for a track/frame. | Detector. | Track assignment, cropping and review. | `detection_run_id`, `shot_video_id`, `video_frame`, `track_id`, `region_type`, `model_name`, `bbox_x`, `bbox_y`, `bbox_w`, `bbox_h`, `confidence` |
| `person_tracks` | One track span within a detection run/video. | Detector/track processing. | Assignment and stitching. | `id`, `detection_run_id`, `shot_video_id`, `track_id`, `first_frame`, `last_frame` |
| `detection_track_assignments` | One track/span-to-subject assignment. | Assignment UI/automation. | Finalisation and review. | `detection_run_id`, `shot_video_id`, `track_id`, `person_name`, `capture_person_id`, `subject_id`, `first_frame`, `last_frame` |
| `pose_observation_sequences` | One finalised observation set, linked to capture, sync configuration and detection run; includes pixel-domain convention. | Finalisation/import. | Camera/timing binding and numerical tracking. | `id`, `shot_id`, `sync_config_id`, `time_start_s`, `time_end_s`, `name`, `pose_model`, `notes`, `pixels_are_undistorted`, `detection_run_id` |
| `sequence_persons` | One subject index within a sequence, linked to capture person/subject identity. | Finalisation/import. | Subject selection and tracking. | `sequence_id`, `person_id`, `person_name`, `capture_person_id`, `subject_id` |
| `pose_sequence_keypoints` | One source/keypoint-slot manifest entry identifying its model-qualified landmark. | Finalisation/import. | Skeleton-to-observation binding; indices alone are insufficient. | `sequence_id`, `obs_source`, `keypoint_idx`, `name`, `source` |
| `pose_observations` | One sequence/camera/frame/person/source payload; `kp_blob` stores labelled points or source-specific candidates, `noise_scale` is measurement scale. | Finalisation/import. | Native observation/candidate readers and stored-observation views. | `sequence_id`, `camera_instance_id`, `video_frame`, `timestamp_s`, `person_id`, `source`, `detection_run_id`, `kp_blob`, `noise_scale` |
| `pose_observation_edits` | One keypoint edit overlay with replacement payload and bitmask; original observations remain separate. | Review editor. | Edited numerical observation loading and image review. | `id`, `sequence_id`, `camera_instance_id`, `video_frame`, `kp_blob`, `kp_mask`, `created_at` |
| `frame_cache_entries` | One stored crop/image-cache entry with dimensions and source rectangle. | Image/crop ingestion. | Review acceleration; incomplete caches do not replace all video frames. | `shot_video_id`, `frame_idx`, `cache_type`, `track_id`, `region_type`, `width_px`, `height_px`, `image_data`, `detection_run_id`, `src_x`, `src_y`, `src_w`, `src_h` |
| `keypoint_obs_quality` | One frame/track quality payload associated with a segmentation quality run. | Segmentation/quality analysis. | Quality display/filtering. | `seg_run_id`, `shot_video_id`, `video_frame`, `track_id`, `quality_blob` |

### Subjects, masks and assignment decisions

| Existing table | Stored row | Writer | Reader | Actual columns |
|---|---|---|---|---|
| `trials` | One named shared-time interval within a capture and its default tracking configuration. | Capture review/setup. | Job/window selection. | `id`, `capture_id`, `name`, `time_start_s`, `time_end_s`, `notes`, `default_tracker_config_id` |
| `capture_persons` | One capture person and default skeleton association. | Capture setup/import. | Sequence/subject and default-skeleton selection. | `id`, `capture_id`, `name`, `default_skeleton_id`, `notes`, `created_at` |
| `capture_objects` | One rigid capture object and marker-body geometry association. | Capture setup/import. | Object finalisation, skeleton generation and tracking. | `id`, `capture_id`, `name`, `marker_body_definition_id`, `notes`, `created_at` |
| `capture_subjects` | One stable capture-scoped subject identity/label, including deletion state. | Subject management. | Detection, masks, assignments and tracking association. | `id`, `capture_id`, `kind`, `label`, `name`, `deleted` |
| `seg_quality_runs` | One segmentation/quality run and its subject metadata; `mask_dir` is a locator rather than the DB tracker mask source. | Segmentation launch/analysis. | Revision selection and review. | `id`, `shot_id`, `trial_id`, `time_start_s`, `time_end_s`, `created_at`, `quality_source`, `erosion_px`, `mask_dir`, `notes`, `persons_json`, `name` |
| `seg_quality_run_subjects` | One segmentation-label-to-subject binding. | Segmentation setup. | Mask/subject resolution. | `seg_quality_run_id`, `label`, `subject_id` |
| `seg_mask_revisions` | One mask revision and its open/closed lifecycle. | Segmentation editor closes immutable revisions. | A job pins a closed revision for reproducibility. | `seg_quality_run_id`, `revision`, `created_at`, `closed_at`, `note` |
| `seg_masks` | One stored mask PNG/blob for a video/frame/revision. | Segmentation ingestion/editor. | DB-only tracker mask gates and review; no mask-directory dependency. | `seg_quality_run_id`, `shot_video_id`, `frame_idx`, `revision`, `mask_blob` |
| `capture_segmentation_hints` | One capture/video/time segmentation hint. | Capture review. | Segmentation setup. | `id`, `capture_id`, `shot_video_id`, `time_s`, `note`, `created_at` |
| `dot_assignment_proposals` | One automated tracklet-to-slot suggestion with evidence, costs and provenance. | Assignment analysis. | Assignment review and proposal selection. | `id`, `detection_run_id`, `subject_id`, `camera_instance_id`, `tracklet_id`, `first_frame`, `last_frame`, `slot_name`, `cost_px`, `margin_px`, `support`, `confidence`, `pose_run_id`, `proposal_set`, `created_at` |
| `dot_assignment_edits` | One explicit tracklet assignment/exclusion decision over a span. | Assignment editor. | Native tracking assignment constraints. | `id`, `trial_id`, `detection_run_id`, `subject_id`, `camera_instance_id`, `tracklet_id`, `first_frame`, `last_frame`, `kind`, `slot_name`, `created_at` |

### Tracking inputs, results and diagnostics

| Existing table | Stored row | Writer | Reader | Actual columns |
|---|---|---|---|---|
| `skeletons` | One complete skeleton YAML and its stored lineage/identity. | Registry import, subject calibration or object-skeleton generation. | Tracker loads `yaml_content`, not an external skeleton file. | `id`, `name`, `parent_id`, `person_label`, `source`, `yaml_content`, `created_at`, `notes` |
| `tracker_configs` | One complete tracker parameter configuration and lineage; full parameter columns follow this table. | Registry/configuration import or configuration editor. | Tracker numerical settings. | See full column list below. |
| `tracker_config_stages` | One group-specific hierarchical solver override in a configuration. | Configuration editor/import. | Hierarchical tracker configuration. | `tracker_config_id`, `group_name`, `process_noise_std`, `process_noise_vel_std`, `velocity_half_life_s`, `pose_noise_std`, `calib_noise_std`, `outlier_threshold`, `min_inliers_ratio`, `max_innovation_norm`, `init_joint_std`, `init_velocity_std` |
| `tracking_runs` | One tracker invocation with configuration/calibration/sync bindings and status. | Tracking launch/completion. | Results selection, provenance and numerical review. | `id`, `observation_sequence_id`, `tracker_config_id`, `skeleton_id`, `extrinsic_calibration_id`, `sync_config_id`, `ran_at`, `posetrak_version`, `active_camera_ids`, `marker_names`, `notes`, `trial_id`, `name`, `status`, `completed_at`, `failure` |
| `tracking_run_persons` | One tracked subject, skeleton and pinned segmentation binding for a run. | Tracking launch. | Result decoding and reproducible subject/mask selection. | `run_id`, `person_id`, `skeleton_id`, `capture_object_id`, `subject_id`, `seg_quality_run_id`, `seg_mask_label`, `seg_revision` |
| `tracking_results` | One state/result sample per subject/step/smoothing choice. | Tracker result writer. | Numerical analysis, export and 3D display. | `run_id`, `person_id`, `tracker_step`, `is_smoothed`, `timestamp_s`, `tracking_lost`, `n_inlier_observations`, `cov_condition_number`, `nis_value`, `nis_dof`, `state`, `cov_diag` |
| `tracking_obs_results` | One observation-result blob per subject/step. | Tracker result writer. | Measurement diagnostics and review. | `run_id`, `person_id`, `tracker_step`, `obs_blob` |
| `tracking_run_stages` | One per-subject hierarchical group execution status. | Tracker result writer. | Progress/result completeness display. | `run_id`, `person_id`, `group_name`, `status`, `started_at`, `completed_at` |
| `tracking_assignment_trace` | One candidate-to-marker assignment trace entry and costs/exclusion outcome. | Tracker diagnostic writer. | Assignment diagnostics. | `run_id`, `person_id`, `tracker_step`, `camera_idx`, `candidate_row`, `tracklet_id`, `candidate_x`, `candidate_y`, `marker_idx`, `mahal_cost`, `final_cost`, `excluded_by`, `in_final_assignment` |
| `tracking_kp_picks` | One stored candidate-choice array set for a camera/subject/run. | Tracker result writer. | Candidate-choice diagnostics and reproducibility. | `run_id`, `person_id`, `camera_instance_id`, `n_frames`, `n_keypoints`, `video_frames`, `tracklet_ids`, `ranks`, `n_candidate_keypoint_frames`, `n_filter_emptied`, `n_picked` |
| `run_progress` | One run heartbeat timestamp. | Active job. | Progress/stale-job detection. | `run_id`, `updated_at` |

### Operational metadata

| Existing table | Stored row | Writer | Reader | Actual columns |
|---|---|---|---|---|
| `settings` | One application/session key-value setting. | Configuration/import. | Settings readers; not a replacement for explicit run bindings. | `key`, `value` |
| `control_endpoints` | One physical camera control method/address record. | Camera setup/import. | Capture control; not numerical timing ingestion. | `camera_instance_id`, `method`, `gopro_serial`, `ble_mac`, `wake_payload`, `adb_serial`, `notes` |
| `capture_events` | One camera start/stop command/confirmation record and mode/settings evidence. | Capture control/collection. | Capture audit and mode verification; command time alone does not establish optical synchronization. | `capture_id`, `camera_instance_id`, `start_cmd_ts`, `start_ack_ts`, `start_confirm_ts`, `stop_cmd_ts`, `stop_ack_ts`, `stop_confirm_ts`, `confidence`, `status`, `notes`, `camera_mode_id`, `settings_json` |

### Tracker configuration columns

`tracker_configs` has the following actual columns; its parameter values are stored
in the session and do not require a separate tracker configuration file:

`id`, `name`, `parent_id`, `created_at`, `alpha`, `beta`,
`kappa`, `process_noise_std`, `process_noise_vel_std`, `velocity_half_life_s`, `measurement_noise_std`, `outlier_threshold`,
`tracker_fps`, `ik_max_iterations`, `ik_tolerance`, `init_position_std`, `init_orientation_std`, `init_joint_std`,
`init_velocity_std`, `min_cameras_for_init`, `velocity_mode_camera_ids`, `velocity_measurement_noise_std`, `notes`, `pose_noise_std`,
`use_relative_observations`, `relative_min_confidence`, `cross_pair_max_px`, `cross_pair_max_n`, `process_noise_vel_gain_joint`, `process_noise_vel_ref_joint`,
`process_noise_vel_gain_root`, `process_noise_vel_ref_root`, `process_noise_vel_joint_names`, `pose_reg_joint_names`, `pose_reg_equal_split_noise_std`, `pose_reg_rest_pose_noise_std`,
`nis_feedback_scopes`, `nis_feedback_window`, `nis_feedback_threshold`, `nis_feedback_max_multiplier`, `process_noise_vel_scopes`, `soft_limit_joint_names`,
`soft_limit_margin_rad`, `soft_limit_noise_std`, `near_limit_damping_joint_names`, `near_limit_margin_rad`, `near_limit_spread_sigma`, `near_limit_damping_factor`,
`edited_kp_noise_std`, `cross_person_max_world_mm`, `cross_person_min_confidence`, `cross_person_max_n`, `is_named`, `dot_streak_velocity_enabled`,
`dot_streak_k_window`, `dot_streak_k_min_samples`, `dot_streak_min_displacement_px`, `dot_streak_min_elongation_px`, `dot_streak_velocity_noise_std`, `process_noise_vel_max_multiplier`,
`dot_assignment_gate_mahalanobis`, `dot_tracklet_gate_multiplier`, `confidence_threshold_marker_names`, `confidence_threshold_override`, `dot_reacquire_gap_frames`, `dot_reacquire_max_px`,
`dot_cross_view_corroboration_px`, `dot_corroboration_gate_multiplier`, `dot_camera_noise_scale`, `dot_seg_mask_enabled`, `dot_seg_mask_dilate_px`, `dot_seg_mask_tracklet_window`,
`dot_seg_mask_min_tracklet_fraction`, `dot_seg_mask_cost_scale_at_zero_fraction`, `dot_seg_mask_hard_distance_px`, `active_joint_groups`, `kp_candidates_enabled`, `kp_candidate_peak_weight`,
`kp_candidate_tracklet_multiplier`, `kp_candidate_choice`, `kp_choice_support_window_s`, `kp_choice_delta`, `kp_choice_beta`, `kp_choice_gamma`,
`kp_choice_rounds`, `kp_choice_skip_camera_ids`, `kp_strict_filter`, `kp_strict_filter_window_frames`, `kp_strict_filter_min_fraction`, `kp_mask_term_weight`,
`kp_mask_term_window_s`, `kp_mask_term_classes`, `kp_strict_filter_classes`, `kp_choice_switch_penalty`, `kp_choice_jump_box`.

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
or synthesize missing rows. Consolidation is a separate persistence design choice.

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
| `app/ui/content_panels.py :: CapturePanel._build` | `Capture scrubber OpenCV decoder requires a validated native frame-index producer for policy timing` | Use a ledger-bound image reader and qualified inverse selection, with visible unsupported intervals. |
| `app/ui/content_panels.py :: CapturePanel._refresh_sync` | `Capture scrubber OpenCV decoder requires a validated native frame-index producer for policy timing` | Use a ledger-bound image reader and qualified inverse selection, with visible unsupported intervals. |
| `app/ui/content_panels.py :: PersonCropGridWidget._build` | `Sequence view OpenCV decoder requires a validated native frame-index producer for policy timing` | Bind the sequence producer and image reader; keep crop, mask and edited-keypoint identities consistent. |
| `posetrak/calibration/session_cameras.py :: load_sync_table` | `Calibration OpenCV producer requires a validated native frame-index producer for policy timing` | Supply verified producer frames and image transforms to the calibration consumer. |
| `posetrak/db/import_pose_json.py :: import_pose_json` | `Legacy OpenPose importer requires a validated native frame-index producer for policy timing` | Validate the external OpenPose frame space against the native ledger and persist its sequence registration. |
| `posetrak/db/load_session.py :: load_sync_from_session` | `Legacy visualization sync adapter requires a validated native frame-index producer for policy timing` | Load explicit policy estimates instead of constructing an anchor-only visualization clock. |
| `posetrak/db/load_session.py :: load_observations_from_session` | `Legacy stored-observation visualization requires a validated native frame-index producer for policy timing` | Use stored producer metadata and mapped frame times; report unusable frames rather than trusting stored timestamps. |
| `posetrak/db/video_export.py :: plan_clip` | `Legacy clip export requires a validated native frame-index producer for policy timing` | Resolve time boundaries to qualified real frames and declare how unsupported intervals are represented in the output. |
| `posetrak/detection/assign_run.py :: load_sync` | `Detection assignment frame producer requires a validated native frame-index producer for policy timing` | Use registered detector/frame provenance and quality-aware time selection when assigning tracks. |
| `posetrak/detection/marker_pipeline.py :: MarkerDetectionPipeline._load_cameras` | `OpenCV detection producer requires a validated native frame-index producer for policy timing` | Use a canonical native frame source, retain image transforms and persist a verified detection producer binding. |
| `posetrak/detection/pipeline.py :: DetectionPipeline._load_cameras` | `OpenCV detection producer requires a validated native frame-index producer for policy timing` | Use a canonical native frame source, retain image transforms and persist a verified detection producer binding. |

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

### Direct SQL consumers without policy admission

These paths read `sync_points` directly without their own format rejection.
They must not be described as policy-compatible merely because SQL returns no
rows. Where there is no policy error, the table states that rather than promising
an exception that the path does not raise.

| Consumer | Accepted timing interpretation | Policy error/behavior today | Dependency for policy support |
|---|---|---|---|
| `app/pose/main.py :: PoseExtractionWindow._load_cameras_for_shot` | Legacy anchors/FPS | **No policy-specific error.** Builds first-anchor camera data or default `(0, 0)` anchors from the direct query. | Bind image views to the selected clock and frame space; do not rely on the later detector guard to protect previews. |
| `app/ui/content_panels.py :: ObjectCropGridWidget._build` | Legacy `SyncTable` | **No policy-specific error.** Constructs a legacy table from the anchor query even for a policy configuration. | Policy-aware object crop/frame selection with verified producer and image transforms. |
| `tools/visualize_tracking.py :: _load_sync_from_db` | Legacy label/anchor table | **No policy-specific error.** Returns an anchor-only table from the direct query. | Read the selected policy and stored observation producer through the common repository. |
| `tools/spot_check_box_calibration.py :: main` | Legacy `SyncTable` | **No policy-specific error.** Builds a legacy table from the query. Also reads geometry via `BOX_YAML_PATH`. | Bind policy timing/native images and use imported `marker_body_definitions`/scene geometry for a DB-backed numerical path. Image checks still need media. |
| `tools/blender/make_blender_proxy_videos.py :: main` | Legacy `SyncTable` | **No policy-specific error.** Builds a legacy table from the query. | Qualified inverse selection, explicit handling of support gaps and verified output-to-source frame mapping; proxy creation needs media. |
| `tools/prototypes/prototype_dot_blob_detector.py :: main` | Legacy `SyncTable` | For a policy with no anchor rows, raises `ValueError: no sync_points for this camera`; this is an empty-query error, not format admission. | Use an explicitly policy-aware producer and repository, or restrict the experiment to legacy configurations before querying. |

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

The DB-only guarantee concerns supported numerical consumers. The compatibility
tables identify legacy-only and unguarded paths that still need admission or
migration. Legacy external-file workflows, including geometry-loading diagnostic
tools, do not satisfy that guarantee by virtue of having a session DB argument.

The generic boundary is designed so offline import and numerical consumption do
not require the optional optical decoder or a GUI import. Its ownership split is
specified here as architecture: the current result envelope embeds a Posetrak time
map compiled in sync-device, and shared marker analysis still imports application
types. Those transitional dependencies are visible in the
[current implementation reference](policy-time-maps.md), not assumptions of the
proposed consumer API.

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

Delivery choices and evaluation status are tracked in the
[integration plan](../../../sync-device/doc/plans/optical-sync-integration-revision.md),
which is maintained in the sibling sync-device checkout. This document describes
the alternatives without selecting their implementation order.
