// SPDX-FileCopyrightText: 2026 Harri Kaimio
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <posetrak/core/camera.hpp>
#include <posetrak/core/config.hpp>
#include <posetrak/core/observation.hpp>
#include <posetrak/core/skeleton.hpp>
#include <posetrak/core/sync_job.hpp>
#include <posetrak/db/blob_codec.hpp>
#include <posetrak/db/sync_repository.hpp>

#include <sqlite3.h>

#include <cstdint>
#include <limits>
#include <map>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

namespace posetrak {

/// @brief TrackerConfig loaded from DB plus the tracker sample rate
struct DbTrackerConfig {
    TrackerConfig tracker;
    double tracker_fps = 100.0;
};

/// @brief One tracker_config_stages row: per-stage tuning overrides for a
/// hierarchical solver child group. Every field is nullopt when its column
/// is NULL, meaning "inherit the parent tracker_configs row's value" -- see
/// docs/roadmap/features/hierarchical-solver/hierarchical-solver-design.md.
/// min_inliers_ratio/max_innovation_norm are accepted here (the schema has
/// them) but not yet consumed by TrackerConfig -- no corresponding field
/// exists there yet.
struct StageConfigOverrides {
    std::string group_name;
    std::optional<double> process_noise_std;
    std::optional<double> process_noise_vel_std;
    std::optional<double> velocity_half_life_s;
    std::optional<double> pose_noise_std;
    std::optional<double> calib_noise_std;
    std::optional<double> outlier_threshold;
    std::optional<double> min_inliers_ratio;
    std::optional<double> max_innovation_norm;
    std::optional<double> init_joint_std;
    std::optional<double> init_velocity_std;
};

/// @brief Time range for a pose observation sequence
struct SequenceInfo {
    double time_start_s = 0.0;
    double time_end_s = -1.0;
};

/// @brief Key IDs associated with a pose observation sequence
struct SequenceMetadata {
    std::string session_id;
    std::string extrinsic_calibration_id;
    std::string sync_config_id;
};

/// @brief One anonymous reflective-dot candidate detection, undistorted and
/// resolved to a Camera, but not yet resolved to a marker identity -- that
/// resolution is what the shared dot-assignment phase does at tracking time
/// (see docs/roadmap/features/marker-based-mocap/dot-assignment-architecture-design.md).
/// Deliberately not an Observation: there is no marker_id yet.
struct UnlabeledCandidate {
    /// Subjects (bit i = subject i) allowed to claim this candidate. All bits
    /// set, the default, means anyone; a multi-subject run narrows it to the
    /// subjects whose own sequences hold this candidate, so a prop tracked
    /// from hand-placed points is not led astray by another subject's
    /// automatic detections on the same camera.
    std::uint64_t subject_mask = ~std::uint64_t{0};
    int camera_id;
    int frame_idx;
    double timestamp;
    /// Timing support attached to this source frame by the run-pinned time map.
    /// Empty for legacy timing without a support classification.
    std::string timing_support_kind;
    Eigen::Vector2d position;            ///< Undistorted pixels, matches Observation::position
    Eigen::Vector2d position_distorted;  ///< Original distorted pixels, for diagnostics
    /// No per-candidate detector confidence exists in the underlying blob (unlike a
    /// pose keypoint) -- always 1.0. Kept as a field for shape-parity with Observation
    /// rather than dropped, in case a future detector version adds a real one.
    double confidence;
    double area;         ///< Blob area in pixels, from the detector (diagnostics/tuning only)
    double compactness;  ///< Blob compactness, from the detector (diagnostics/tuning only)
    /// Minimum-area-rect axes from the detector (db::DotCandidate::major_axis/minor_axis) --
    /// equal for a round dot; major_axis is a streak's real length and minor_axis its width
    /// (~the dot's true diameter) for a motion-blur streak accepted via dot_blob_detector.py's
    /// elongated-blob path. Unlike area/compactness above, these ARE used, not diagnostics-only:
    /// resolve_dot_assignment() inflates a streaked candidate's Observation::noise_std_override
    /// from them (dot_assignment.cpp).
    /// Defaulted (unlike area/compactness above) so an existing fixture or
    /// call site built before these fields existed still gets major==minor
    /// (a round dot -- no noise_std_override) rather than reading
    /// uninitialized memory.
    double major_axis = 0.0;
    double minor_axis = 0.0;
    /// Unit vector along a motion-blur streak's own axis (db::DotCandidate::dir_x/dir_y,
    /// dot_blob_detector.py's canonicalized, direction-ambiguous streak axis) -- (0, 0) for a
    /// round dot. Feeds the streak-velocity design
    /// (docs/roadmap/features/marker-based-mocap/streak-velocity-design.md); defaulted for the
    /// same reason major_axis/minor_axis are.
    double dir_x = 0.0;
    double dir_y = 0.0;
    /// Per-camera frame-to-frame identity from dot_tracklet.MotionGatedLinker
    /// (db::DotCandidate::tracklet_id) -- resolve_dot_assignment()
    /// relaxes its own gate for a candidate whose tracklet_id matches what
    /// resolved into the same (subject, camera, marker) slot last frame.
    /// Defaulted to -1 (never matches a real tracklet) for the same reason
    /// major_axis/minor_axis are -- an existing fixture/call site built
    /// before this field existed should not silently start matching.
    int tracklet_id = -1;

    /// Slot of the pose model's keypoint list this candidate is a maximum of, for a keypoint
    /// candidate (pose_observations source 'kp_candidates'); -1 for a dot, which can belong to any
    /// marker. KeypointClassModifier lets a keypoint candidate pair only with the marker bound to
    /// the same keypoint.
    int keypoint_idx = -1;
    /// Model input pixels to frame pixels of the crop the candidate came from (the observation's
    /// noise_scale); the measurement noise of a keypoint candidate scales with it. 0 for a dot.
    double crop_scale = 0.0;
    /// Radius in distorted pixels within which another subject's candidate of the same keypoint,
    /// camera and frame is the same image point seen through its own crop (see
    /// append_unique_candidates()). 0 for a dot, which merges only when byte-identical.
    double merge_radius_px = 0.0;
};

/// @brief The keypoint candidates of one sequence and how the skeleton's markers bind to them.
struct KeypointCandidates {
    /// Sorted by camera then frame, like load_unlabeled_candidates().
    std::vector<UnlabeledCandidate> candidates;
    /// Skeleton marker index -> keypoint_idx of the candidates it takes; the markers of the body
    /// pose model that have candidates in the sequence.
    std::unordered_map<int, int> marker_keypoint;
};

/// @brief Keypoint rows that take the place of the stored body row of a (camera, frame) when
/// load_observations() builds the frame's observations: the windowed choice of keypoint candidates
/// hands over the candidate it picked for each keypoint, so that everything built from the row
/// (the positions, the child-minus-parent pairs, the hand overlays' base) comes from the picks.
struct KeypointRowOverrides {
    /// camera_instance_id -> video_frame -> one entry per keypoint of the primary row: distorted
    /// pixels and confidence (0 = no pick, the keypoint gives no observation).
    std::unordered_map<std::string, std::unordered_map<int, std::vector<db::Keypoint>>> rows;
};

/// @brief One frame of a camera that holds keypoint candidates of the person.
struct KeypointChoiceFrame {
    int video_frame = 0;
    double timestamp = 0.0;   ///< Seconds on the capture timeline.
    double crop_scale = 1.0;  ///< Model input pixels to frame pixels of the person's crop.
};

/// @brief The candidates of one camera.
struct KeypointChoiceCamera {
    int camera_id = 0;                        ///< Camera::id().
    std::string camera_instance_id;           ///< camera_instances.id, for the stored picks.
    std::vector<KeypointChoiceFrame> frames;  ///< Ascending in video frame.
};

/// @brief One heatmap maximum of the person, as stored.
struct KeypointChoiceRow {
    std::int32_t camera = 0;  ///< Index into KeypointChoiceData::cameras.
    std::int32_t frame = 0;   ///< Index into that camera's frames.
    std::int32_t keypoint = 0;
    std::int32_t rank = 0;
    std::int32_t tracklet_id = -1;
    float x = 0.f, y = 0.f;    ///< Distorted pixels.
    float ux = 0.f, uy = 0.f;  ///< Undistorted pixels.
    float peak = 0.f;          ///< As stored in the sequence (scaled like the body confidence).
};

/// @brief All keypoint candidates of a person in a time window, for the windowed choice.
struct KeypointChoiceData {
    /// Skeleton marker index -> keypoint_idx, for the markers whose landmark the manifest names.
    std::unordered_map<int, int> marker_keypoint;
    /// Per keypoint_idx of the manifest (width = highest index + 1): the qualified landmark
    /// ("soma77:Hips"), empty for an index the manifest does not name.
    std::vector<std::string> keypoint_landmark;
    std::vector<KeypointChoiceCamera> cameras;
    std::vector<KeypointChoiceRow> candidates;
};

enum class ObservationSource { Labelled, Body, Dots, KeypointCandidates };

struct SharedTimeWindow {
    double start_s, end_s;
    bool contains(double time) const { return start_s <= time && time < end_s; }
};

struct ObservationQuery {
    std::string sequence_id;
    std::optional<int> person_id;
    std::optional<std::string> subject_id;
    ObservationSource source = ObservationSource::Labelled;
    std::optional<SharedTimeWindow> shared_window;
};

struct TimingCount {
    std::string camera_id, video_id;
    TimingReason reason;
    std::size_t input_frames;
};
struct TimingSupportCount {
    std::string camera_id, video_id, support_kind;
    std::size_t input_frames;
};
struct TimingSample {
    std::string video_id;
    int producer_ordinal;
    TimeEstimate estimate;
};
struct TimingReportData {
    std::string sequence_id, reader;
    std::size_t input_frames = 0, kept_frames = 0, outside_window_frames = 0;
    std::vector<TimingCount> counts;
    std::vector<TimingSupportCount> support_counts;
    std::vector<TimingSample> estimate_samples;
    bool samples_truncated = false;
};
using TimingReport = SyncValue<TimingReportData>;
template <class Payload>
struct TimedReadResult {
    Payload payload;
    TimingReport report;
};
class ObservationReadError : public std::runtime_error {
   public:
    ObservationReadError(std::string message, TimingReport report)
        : std::runtime_error(std::move(message)), report_(std::move(report)) {}
    TimingReport const& report() const { return report_; }

   private:
    TimingReport report_;
};

// Transitional diagnostics for CLI callers. Readers themselves do not write to stderr.
void emit_timing_report(TimingReport const& report) noexcept;

struct LabelledReadOptions {
    double min_confidence = .1;
    bool use_relative_obs = false;
    double relative_min_conf = .5, pose_noise_std = 0., cross_pair_max_px = 0.;
    int cross_pair_max_n = 10;
    double edited_kp_noise_std = 0.;
    std::vector<std::string> confidence_threshold_marker_names;
    double confidence_threshold_override = 0.;
    double hand_wrist_min_confidence = 0.;
    KeypointRowOverrides const* row_overrides = nullptr;
    /// Noise table of the keypoints (TrackerConfig::keypoint_noise_model); nullptr = the
    /// default formula for every keypoint.
    KeypointNoiseModel const* keypoint_noise = nullptr;
    /// TrackerConfig::calib_noise_std; with a noise table it sets the pose share of a pair
    /// difference's noise (pair_diff_sigma_px).
    double calib_noise_std = 0.;
};

/// @brief Reads tracking data from a per-session SQLite database.
/// Opens the DB read-only and provides typed accessors for tracker inputs.
class SessionReader {
   public:
    SyncLoadMetrics const& sync_load_metrics() const { return sync_metrics_; }
    /// @brief Open a session database file
    /// @param db_path Path to the SQLite session DB
    /// @throws std::runtime_error if the file cannot be opened
    explicit SessionReader(std::string const& db_path);
    ~SessionReader();

    // Non-copyable, movable
    SessionReader(SessionReader const&) = delete;
    SessionReader& operator=(SessionReader const&) = delete;
    SessionReader(SessionReader&&) noexcept;
    SessionReader& operator=(SessionReader&&) noexcept;

    /// @brief Resolve a UUID prefix to a full ID within a table
    ///
    /// @param table Table name (must have an `id` TEXT PRIMARY KEY column)
    /// @param prefix Full UUID or a unique prefix
    /// @return Full UUID matching the prefix
    /// @throws std::runtime_error if zero or more than one record matches
    std::string resolve_id(std::string const& table, std::string const& prefix);

    /// @brief Load skeleton YAML content from the skeletons table
    /// @param skeleton_id Primary key or unique prefix of the skeleton record
    /// @return Raw YAML content string
    std::string load_skeleton_yaml(std::string const& skeleton_id);

    /// @brief Load tracker configuration from the tracker_configs table
    /// @param config_id Primary key of the tracker_config record
    /// @return DbTrackerConfig with TrackerConfig defaults overridden by non-NULL columns
    DbTrackerConfig load_tracker_config(std::string const& config_id);

    /// @brief Load every tracker_config_stages row for config_id.
    ///
    /// An empty return means config_id runs monolithic -- this is the
    /// existence-based hierarchical-mode toggle the design doc specifies:
    /// "A tracker_config_id with any tracker_config_stages rows is what
    /// selects hierarchical mode; one without runs monolithic, unchanged."
    /// @param config_id tracker_configs primary key
    /// @return One entry per stage (group_name), in no particular order
    std::vector<StageConfigOverrides> load_tracker_config_stages(std::string const& config_id);

    /// @brief Load time range information for a pose observation sequence
    /// @param sequence_id Primary key of the pose_observation_sequences record
    /// @return SequenceInfo with start and end timestamps
    SequenceInfo load_sequence_info(std::string const& sequence_id);

    /// @brief True when the sequence's detection run was made for a capture object, false for a
    /// person's sequence (and for one without a detection run)
    bool sequence_tracks_object(std::string const& sequence_id);

    /// @brief Load key IDs (session, extrinsic calibration, sync config) for a sequence
    /// @param sequence_id Primary key of the pose_observation_sequences record
    /// @return SequenceMetadata containing associated IDs
    /// @throws std::runtime_error if the sequence is not found
    SequenceMetadata load_sequence_metadata(std::string const& sequence_id);

    /// @brief Load cameras by resolving all IDs from a pose observation sequence
    ///
    /// Derives session_id, extrinsic_calibration_id, and sync_config_id by following
    /// the link chain: pose_observation_sequences â†’ shots â†’ (session, extrinsics, sync).
    ///
    /// @param sequence_id pose_observation_sequences primary key
    /// @return Map from camera label to Camera (ordered by label for deterministic ID assignment)
    std::map<std::string, Camera>
    load_cameras_for_sequence(std::string const& sequence_id,
                              std::optional<std::string> sync_config_override = std::nullopt);

    /// @brief Load cameras for a session with calibration and sync data applied
    ///
    /// Camera integer IDs are assigned in ascending camera_key (label) order.
    ///
    /// @param session_id mocap_sessions primary key
    /// @param extrinsic_calibration_id extrinsic_calibrations primary key
    /// @param sync_config_id sync_configs primary key
    /// @return Map from camera label to Camera (ordered by label for deterministic ID assignment)
    std::map<std::string, Camera>
    load_cameras(std::string const& session_id, std::string const& extrinsic_calibration_id,
                 std::string const& sync_config_id,
                 std::optional<std::string> sequence_id = std::nullopt);

    /// @brief Camera integer ID -> capture_videos.id ("shot_video_id" in table
    /// comments) for every camera in *sync_config_id*'s capture, in the same
    /// `ORDER BY ci.label ASC` / sequential-assignment order load_cameras()
    /// itself uses -- so a camera_id from this map always names the same
    /// physical camera as the matching camera_id in a Camera map built from
    /// the same sync_config_id. Used to resolve which seg_masks row (keyed by
    /// shot_video_id, not camera_instance_id) covers a given camera
    /// (segmentation-mask-dot-assignment-design.md Â§5).
    /// @param sync_config_id sync_configs primary key
    std::unordered_map<int, std::string>
    load_camera_shot_video_ids(std::string const& sync_config_id,
                               std::optional<std::string> sequence_id = std::nullopt);

    /// @brief Highest closed revision of a segmentation run's masks, or
    /// std::nullopt if the run has none. A job resolves this once at its start
    /// and reads every mask at that revision, so a save made while it runs
    /// cannot change what it reads (segmentation-versioning-design.md Â§2.3).
    /// @param seg_run_id seg_quality_runs primary key
    std::optional<int> newest_closed_seg_revision(std::string const& seg_run_id);

    /// @brief Raw PNG bytes of one frame's mask at a revision: the row of the
    /// frame with the largest seg_masks.revision <= *revision*. std::nullopt if
    /// there is no such row or its blob is NULL (the frame has no mask) -- the
    /// same "don't know, caller decides what to do" contract
    /// app.pose.pose_worker._load_mask already uses for a missing mask.
    /// Decode with posetrak::decode_seg_mask() (seg_mask.hpp); this method
    /// does no image decoding of its own, matching every other raw-blob
    /// accessor in this class.
    /// @param seg_run_id seg_quality_runs primary key
    /// @param shot_video_id capture_videos primary key (see
    ///        load_camera_shot_video_ids())
    /// @param frame_idx Native video frame number (UnlabeledCandidate::frame_idx)
    /// @param revision Revision to read at; must be a closed one
    ///        (newest_closed_seg_revision()).
    std::optional<std::string> load_seg_mask_blob(std::string const& seg_run_id,
                                                  std::string const& shot_video_id, int frame_idx,
                                                  int revision);

    /// @brief Load pose observations for a sequence
    ///
    /// @param sequence_id pose_observation_sequences primary key
    /// @param cameras Camera map (label â†’ Camera) as returned by load_cameras()
    /// @param skeleton Skeleton whose markers have COCO IDs to map keypoints
    /// @param min_confidence Minimum keypoint confidence to include (default 0.1)
    /// @param person_id Person index within each frame blob (default 0)
    /// @param use_relative_obs Emit RELATIVE (child-minus-parent) observations alongside POSITION
    /// @param relative_min_conf Minimum confidence for both markers of a RELATIVE pair
    /// @param pose_noise_std Pose estimation error std (pixels); sets RELATIVE noise_std_override
    /// @param cross_pair_max_px Pixel radius for spatial cross-pair RELATIVE obs (0 = disabled)
    /// @param cross_pair_max_n  Max cross-pairs per frame per camera (sorted by proximity)
    /// @param edited_kp_noise_std When > 0, keypoints overridden by a pose_observation_edits row
    ///   get this as noise_std_override and Observation::force_inlier = true (see
    ///   TrackerConfig::edited_kp_noise_std). 0 = disabled (edits use the normal formula/gate).
    /// @param confidence_threshold_marker_names Marker names gated by
    ///   confidence_threshold_override instead of min_confidence (see
    ///   TrackerConfig::confidence_threshold_marker_names). Empty = disabled.
    /// @param confidence_threshold_override Per-marker confidence floor used for the markers
    ///   named above.
    /// @param window_start_s Load only observations with timestamp >= this (default: all).
    /// @param window_end_s Load only observations with timestamp < this (default: all). A caller
    ///   that tracks a time range passes the range plus a margin: the observations of a long
    ///   sequence are the largest part of the tracker's memory otherwise.
    /// @param row_overrides Rows that replace the stored primary row of a (camera, frame) before
    ///   the observations are built; null: the stored rows.
    /// @param hand_wrist_min_confidence When > 0, hand rows of a camera frame whose body wrist
    ///   is below this confidence are ignored (see TrackerConfig::hand_wrist_min_confidence).
    /// @return ObservationSet ready for the tracker
    ObservationSet
    load_observations(std::string const& sequence_id, std::map<std::string, Camera> const& cameras,
                      Skeleton const& skeleton, double min_confidence = 0.1, int person_id = 0,
                      bool use_relative_obs = false, double relative_min_conf = 0.5,
                      double pose_noise_std = 0.0, double cross_pair_max_px = 0.0,
                      int cross_pair_max_n = 10, double edited_kp_noise_std = 0.0,
                      std::vector<std::string> const& confidence_threshold_marker_names = {},
                      double confidence_threshold_override = 0.0,
                      double window_start_s = -std::numeric_limits<double>::infinity(),
                      double window_end_s = std::numeric_limits<double>::infinity(),
                      KeypointRowOverrides const* row_overrides = nullptr,
                      double hand_wrist_min_confidence = 0.0);

    /// @brief Load anonymous reflective-dot candidates for a sequence.
    ///
    /// Reads every `pose_observations` row with `source='dots'` (the
    /// finalized-data counterpart of a `detection_keypoints` row with
    /// `region_type='dots'`), decodes each row's variable-length
    /// count-prefixed `float32[N,8]` blob via `db::decode_dot_candidates()`,
    /// and undistorts positions the same way `load_observations()` does for labeled
    /// keypoints.
    ///
    /// Not filtered by `person_id`: dot candidates are scene-wide detections,
    /// not yet tied to any one tracked subject -- that is exactly the
    /// ambiguity the shared dot-assignment phase resolves at tracking time.
    ///
    /// @param sequence_id pose_observation_sequences primary key
    /// @param cameras Camera map (label â†’ Camera) as returned by load_cameras()
    /// @return Every candidate across every camera/frame with a `source='dots'`
    ///         row, ordered by camera then frame. Empty if the sequence has no
    ///         such rows (every sequence before the dot-detection write path
    ///         exists).
    std::vector<UnlabeledCandidate>
    load_unlabeled_candidates(std::string const& sequence_id,
                              std::map<std::string, Camera> const& cameras);

    /// @brief Load the keypoint candidates of a sequence (pose_observations rows with
    /// `source='kp_candidates'`), for the markers of *skeleton* bound to the same pose model.
    ///
    /// The sequence's manifest rows with obs_source 'kp_candidates' name each keypoint_idx; a
    /// candidate of a keypoint no marker's landmark matches is dropped. Candidates with a peak
    /// below @p min_confidence are dropped, as the body keypoints are. Positions are undistorted
    /// like the dot candidates'.
    ///
    /// @param person_id Person index within the sequence (0 for a one-person sequence).
    /// @param window_start_s, window_end_s Load only rows with timestamp in [start, end).
    /// @return The candidates and the marker-to-keypoint binding; empty when the sequence holds
    ///         no candidates or the skeleton binds none of their keypoints.
    KeypointCandidates
    load_keypoint_candidates(std::string const& sequence_id,
                             std::map<std::string, Camera> const& cameras, Skeleton const& skeleton,
                             double min_confidence = 0.1, int person_id = 0,
                             double window_start_s = -std::numeric_limits<double>::infinity(),
                             double window_end_s = std::numeric_limits<double>::infinity());

    /// @brief Load every keypoint candidate of a person in a time window, for the windowed choice
    /// (keypoint_window_choice.hpp). Unlike load_keypoint_candidates() it keeps the keypoints no
    /// marker is bound to, because they support the picks of their neighbours, and it keeps
    /// candidates of any peak.
    ///
    /// @param person_id Person index within the sequence.
    /// @param window_start_s, window_end_s Load only rows with timestamp in [start, end).
    /// @return Empty (no cameras) when the sequence holds no candidates.
    KeypointChoiceData
    load_keypoint_choice_data(std::string const& sequence_id,
                              std::map<std::string, Camera> const& cameras,
                              Skeleton const& skeleton, int person_id = 0,
                              double window_start_s = -std::numeric_limits<double>::infinity(),
                              double window_end_s = std::numeric_limits<double>::infinity());

    // Build once from the snapshot loaded during camera setup. Null denotes legacy timing.
    std::shared_ptr<SyncJobContext const>
    build_sync_job(std::string const& sequence_id, std::map<std::string, Camera> const& cameras,
                   ConsumerRequirements requirements = {},
                   std::optional<std::string> sync_config_override = std::nullopt);
    TimedReadResult<ObservationSet>
    read_observations(ObservationQuery const&, SyncJobContext const*,
                      std::map<std::string, Camera> const&, Skeleton const&,
                      LabelledReadOptions const& = {}, std::size_t sample_limit = 0);
    TimedReadResult<std::vector<UnlabeledCandidate>>
    read_unlabeled_candidates(ObservationQuery const&, SyncJobContext const*,
                              std::map<std::string, Camera> const&, std::size_t sample_limit = 0);
    TimedReadResult<KeypointCandidates>
    read_keypoint_candidates(ObservationQuery const&, SyncJobContext const*,
                             std::map<std::string, Camera> const&, Skeleton const&,
                             double min_confidence = .1, std::size_t sample_limit = 0);
    TimedReadResult<KeypointChoiceData>
    read_keypoint_choice_data(ObservationQuery const&, SyncJobContext const*,
                              std::map<std::string, Camera> const&, Skeleton const&,
                              std::size_t sample_limit = 0);

   private:
    /// @brief Read pose_observation_sequences.pixels_are_undistorted for sequence_id.
    /// @return true (safe default for pre-flag data) if NULL or the row is absent.
    bool load_pixels_are_undistorted(std::string const& sequence_id);

    /// @brief Build camera_instance_id -> Camera const* for every camera actually
    /// used by this sequence's captured videos, resolved against `cameras`.
    /// Shared by load_observations() and load_unlabeled_candidates() -- both need
    /// the identical instance-id-to-Camera resolution.
    /// @note The returned pointers alias `cameras`; callers must not outlive it.
    std::unordered_map<std::string, Camera const*>
    load_instance_camera_map(std::string const& sequence_id,
                             std::map<std::string, Camera> const& cameras,
                             SyncJobContext const* job);

    int resolve_observation_person(ObservationQuery const&);
    ObservationSet read_observations_impl(ObservationQuery const& query, SyncJobContext const* job,
                                          std::map<std::string, Camera> const& cameras,
                                          Skeleton const& skeleton,
                                          LabelledReadOptions const& options,
                                          TimingReportData& report, std::size_t sample_limit);
    std::vector<UnlabeledCandidate>
    read_unlabeled_candidates_impl(ObservationQuery const& query, SyncJobContext const* job,
                                   std::map<std::string, Camera> const& cameras,
                                   TimingReportData& report, std::size_t sample_limit);
    KeypointCandidates
    read_keypoint_candidates_impl(ObservationQuery const& query, SyncJobContext const* job,
                                  std::map<std::string, Camera> const& cameras,
                                  Skeleton const& skeleton, double min_confidence,
                                  TimingReportData& report, std::size_t sample_limit);
    KeypointChoiceData read_keypoint_choice_data_impl(ObservationQuery const& query,
                                                      SyncJobContext const* job,
                                                      std::map<std::string, Camera> const& cameras,
                                                      Skeleton const& skeleton,
                                                      TimingReportData& report,
                                                      std::size_t sample_limit);

    SyncLoadMetrics sync_metrics_;
    sqlite3* db_{};

    /// @brief RAII wrapper around a prepared SQLite statement
    struct Stmt {
        sqlite3_stmt* ptr = nullptr;

        Stmt() = default;
        explicit Stmt(sqlite3* db, char const* sql);
        ~Stmt();

        Stmt(Stmt const&) = delete;
        Stmt& operator=(Stmt const&) = delete;
        Stmt(Stmt&&) noexcept;
        Stmt& operator=(Stmt&&) noexcept;

        /// @brief Step the statement
        /// @return true if a row is available, false if done
        /// @throws std::runtime_error on SQLite error
        bool step();

        /// @brief Reset the statement and clear bindings for reuse
        void reset();
    };
};

}  // namespace posetrak
