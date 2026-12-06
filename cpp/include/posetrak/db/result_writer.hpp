// SPDX-FileCopyrightText: 2026 Harri Kaimio
//
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include <posetrak/core/camera.hpp>
#include <posetrak/core/skeleton.hpp>
#include <posetrak/db/busy_timeout.hpp>
#include <posetrak/filters/update_result.hpp>
#include <posetrak/tracking/dot_assignment.hpp>

#include <Eigen/Core>

#include <sqlite3.h>

#include <chrono>
#include <cstdint>
#include <map>
#include <string>
#include <tuple>
#include <vector>

namespace posetrak {

/// @brief Writes tracking results to a session SQLite database.
///
/// Creates a tracking_runs row (status 'running') on construction and batches tracking_results
/// inserts for efficiency. Call flush() (or let the destructor do it) when done.
/// @brief The picks of the windowed choice of keypoint candidates for one camera: the arrays
/// are those of the tracking_kp_picks columns of the same names.
struct KeypointPicks {
    std::string camera_instance_id;
    int n_frames = 0;
    int n_keypoints = 0;
    std::vector<std::int32_t> video_frames;  ///< [n_frames]
    std::vector<std::int32_t>
        tracklet_ids;                ///< [n_frames * n_keypoints]; -1 no pick, -2 unlinked pick
    std::vector<std::int8_t> ranks;  ///< [n_frames * n_keypoints]; -1 no pick
    long n_candidate_keypoint_frames = 0;
    long n_filter_emptied = 0;
    long n_picked = 0;
};

class ResultWriter {
   public:
    /// @brief Open db_path read-write and create a tracking_runs row.
    /// @param db_path Path to the session SQLite database
    /// @param sequence_id pose_observation_sequences primary key
    /// @param skeleton_id skeletons primary key
    /// @param config_id tracker_configs primary key
    /// @param extrinsic_calibration_id extrinsic_calibrations primary key
    /// @param sync_config_id sync_configs primary key
    /// @param person_id Person index stored in tracking_results rows
    /// @param cameras Label-keyed Camera map (from load_cameras_for_sequence)
    /// @param skeleton Skeleton whose markers provide the marker_names JSON
    ResultWriter(std::string const& db_path, std::string const& sequence_id,
                 std::string const& skeleton_id, std::string const& config_id,
                 std::string const& extrinsic_calibration_id, std::string const& sync_config_id,
                 int person_id, std::map<std::string, Camera> const& cameras,
                 Skeleton const& skeleton);

    /// @brief Attach to an existing tracking run for read-modify-write patching.
    ///
    /// Does not insert a tracking_runs row -- used by a hierarchical solver's
    /// child stage to patch into the rows a parent-stage ResultWriter already
    /// created for the same person. Loads camera_labels_/marker_names_ from
    /// the existing tracking_runs row's active_camera_ids/marker_names JSON
    /// columns, so patch_obs_results() works without the caller re-deriving
    /// them. Only patch_frame()/patch_obs_results() are valid to call on an
    /// instance constructed this way; write_frame()/write_smoothed_frame()/
    /// write_obs_results() would insert duplicate-key rows and are not meant
    /// to be used with it.
    /// @param db_path Path to the session SQLite database
    /// @param run_id Existing tracking_runs row to patch into
    /// @param person_id Person index (must match the parent's tracking_results rows)
    ResultWriter(std::string const& db_path, std::string const& run_id, int person_id);

    ~ResultWriter();

    ResultWriter(ResultWriter const&) = delete;
    ResultWriter& operator=(ResultWriter const&) = delete;

    /// @brief Return the tracking run UUID created in the constructor
    std::string const& run_id() const { return run_id_; }

    /// @brief Write one forward-pass frame. Batches internally; call flush() when done.
    void write_frame(int step, double timestamp, Eigen::VectorXd const& state,
                     Eigen::MatrixXd const& covariance, bool tracking_lost,
                     int n_inlier_observations, double cov_condition_number, double nis_value,
                     int nis_dof);

    /// @brief Write one smoothed frame (is_smoothed=1).
    /// Pass an empty MatrixXd when covariance is unavailable — encodes as zero-length blob.
    void write_smoothed_frame(int step, double timestamp, Eigen::VectorXd const& state,
                              Eigen::MatrixXd const& covariance);

    /// @brief As above, from the covariance diagonal alone (an empty vector writes a
    /// zero-length blob).
    void write_smoothed_frame(int step, double timestamp, Eigen::VectorXd const& state,
                              Eigen::VectorXd const& cov_diag);

    /// @brief Write per-observation results for one forward-pass frame.
    ///
    /// Encodes observations as a float32 blob shaped [n_cameras, n_markers, 8]:
    ///   [obs_x, obs_y, pred_x, pred_y, mahal_dist, used_in_update, is_outlier, pad]
    /// NaN is written for slots with no observation for that (camera, marker) pair.
    ///
    /// @param step Tracker step index (must match a previously written write_frame() step)
    /// @param observations Per-observation results from UpdateResult::observations
    void write_obs_results(int step, std::vector<ObservationResult> const& observations);

    /// @brief Read-modify-write patch of an existing tracking_results row's
    /// state/cov_diag blobs.
    ///
    /// Reads the current row for (run_id(), person_id(), step, is_smoothed),
    /// decodes state/cov_diag as float64 vectors, overwrites the given
    /// indices with the given values, and writes the row back. Index
    /// semantics are entirely up to the caller (e.g. an offset derived from
    /// SkeletonLayout::build_index_map_from() into the flat layout
    /// State::to_error_vector() produces) -- ResultWriter has no
    /// skeleton/layout knowledge, generically enough that no group/joint
    /// name is ever hardcoded here.
    ///
    /// @param step Tracker step index of an already-written row
    /// @param is_smoothed Which row family to patch (false=filtered, true=smoothed)
    /// @param state_indices Indices into the row's decoded state vector to overwrite
    /// @param state_values Replacement values, same length as state_indices
    /// @param cov_diag_indices Indices into the row's decoded cov_diag vector to overwrite
    /// @param cov_diag_values Replacement values, same length as cov_diag_indices
    /// @throws std::runtime_error if no matching row exists, or the row's state is NULL
    /// @throws std::invalid_argument if an indices/values pair has mismatched length,
    ///         an index is out of range, or cov_diag_indices is non-empty but the row's
    ///         cov_diag is NULL
    void patch_frame(int step, bool is_smoothed, std::vector<int> const& state_indices,
                     std::vector<double> const& state_values,
                     std::vector<int> const& cov_diag_indices = {},
                     std::vector<double> const& cov_diag_values = {});

    /// @brief Read-modify-write patch of an existing tracking_obs_results row's obs_blob.
    ///
    /// Reads the current row's obs_blob for (run_id(), person_id(), step),
    /// and for each entry in @p observations writes into its (camera, marker)
    /// slot -- UNLESS the entry's marker_name is in @p parent_owned_markers,
    /// in which case that slot is left untouched (parent-wins rule for
    /// markers a parent and child stage both solve, e.g. a wrist marker
    /// shared between a body and a hand group). The pad field (blob index 7,
    /// unused before this method existed) is set per entry from @p
    /// pair_diff_reconstructed: 1.0 marks an entry whose actual/predicted
    /// pixels were reconstructed from a PAIR_DIFF difference (see
    /// reconstruct_pair_diff_absolute() in relative_observations.hpp) rather
    /// than measured directly, 0.0 marks a native absolute-pixel entry.
    ///
    /// @param step Tracker step index of an already-written tracking_obs_results row
    /// @param observations Per-observation results to patch in (child stage's own results,
    ///        already in absolute pixels -- see reconstruct_pair_diff_absolute())
    /// @param pair_diff_reconstructed Same length as observations; the pad-field mode flag
    ///        per entry
    /// @param parent_owned_markers Marker names never overwritten (shared-marker slots)
    /// @throws std::runtime_error if no matching row exists, or its obs_blob size doesn't
    ///         match this run's camera/marker counts
    /// @throws std::invalid_argument if pair_diff_reconstructed's length doesn't match
    ///         observations'
    void patch_obs_results(int step, std::vector<ObservationResult> const& observations,
                           std::vector<uint8_t> const& pair_diff_reconstructed,
                           std::vector<std::string> const& parent_owned_markers = {});

    /// @brief Write a batch of assignment-decision trace entries (see
    /// AssignmentTrace, dot_assignment.hpp) -- the "why was detection N (not)
    /// assigned to slot X in frame F" instrumentation. Called only when
    /// tracing was requested for the run (an empty *entries* is a no-op, so a
    /// caller can pass an AssignmentTrace's own vector unconditionally
    /// without checking whether the current step was in its traced range).
    ///
    /// @param step Tracker step index the entries were captured on
    /// @param entries One row per (candidate, slot) pair costed this step
    void write_assignment_trace(int step, std::vector<AssignmentTraceEntry> const& entries);

    /// @brief Write the per-candidate outcomes of one step's dot assignment
    /// (tracking_dot_outcomes). An empty *entries* is a no-op.
    ///
    /// @param step Tracker step index the entries were captured on
    /// @param entries One row per dot candidate and camera
    void write_dot_outcomes(int step, std::vector<DotOutcomeEntry> const& entries);

    /// @brief Store the keypoint candidates a windowed choice picked for one camera
    /// (tracking_kp_picks, one row per run, person and camera; replaces an earlier row).
    void write_kp_picks(KeypointPicks const& picks);

    /// @brief Insert or update a tracking_run_stages row's status (upsert).
    ///
    /// One row per (run_id(), person_id(), group_name) -- see
    /// db/migrations/026_hierarchical_solver_stages.sql. Gives an atomic
    /// per-stage completion boundary: a crash mid-child leaves rows silently
    /// half-patched otherwise, indistinguishable from complete output.
    ///
    /// @param group_name Stage identifier (e.g. "main", "HandL")
    /// @param status One of "pending", "running", "complete", "stale"
    /// @param set_started True to stamp started_at = now on this call
    ///        (existing started_at is preserved when false)
    /// @param set_completed True to stamp completed_at = now on this call
    ///        (existing completed_at is preserved when false)
    void set_stage_status(std::string const& group_name, std::string const& status,
                          bool set_started = false, bool set_completed = false);

    /// @brief Record the segmentation masks this run's subject was gated with
    /// (tracking_run_persons.seg_quality_run_id / seg_mask_label / seg_revision),
    /// so the run can be reproduced after the masks were edited.
    /// @param seg_run_id seg_quality_runs.id
    /// @param mask_label The subject's label within that segmentation
    /// @param revision The mask revision every mask of the run was read at
    void record_segmentation(std::string const& seg_run_id, int mask_label, int revision);

    /// @brief Flush any pending batched rows to the database.
    void flush();

   private:
    void touch_progress();
    void touch_progress_if_due();
    std::chrono::steady_clock::time_point last_progress_{};

    sqlite3* db_{};
    std::string run_id_;
    int person_id_;

    static constexpr int kBatchSize = 500;

    // Pending rows: (step, timestamp, state_blob, cov_diag_blob,
    //                tracking_lost, n_inliers, cov_condition, nis_value, nis_dof, is_smoothed)
    using FrameRow = std::tuple<int, double, std::vector<uint8_t>, std::vector<uint8_t>, int, int,
                                double, double, int, int>;
    std::vector<FrameRow> pending_;

    void flush_pending();
    static std::vector<uint8_t> encode_vector(Eigen::VectorXd const& v);
    static std::vector<double> decode_doubles(void const* blob, int n_bytes);
    static std::vector<uint8_t> encode_doubles(std::vector<double> const& v);
    static void apply_patch(std::vector<double>& vec, std::vector<int> const& indices,
                            std::vector<double> const& values, char const* field_name);

    // Metadata for obs_blob encoding (set during construction)
    std::vector<std::string> camera_labels_;  ///< Sorted camera labels (obs_blob camera axis)
    std::vector<std::string>
        marker_names_;  ///< Marker names in skeleton order (obs_blob marker axis)
};

/// @brief End a tracking run: set tracking_runs.status ('complete' or 'failed'), completed_at
/// and, for a failed run, the error text. Opens its own connection, so it works after the
/// run's ResultWriter is gone.
/// @param status 'complete' or 'failed'
/// @param failure Error text recorded for a failed run; empty leaves tracking_runs.failure NULL
void finish_tracking_run(std::string const& db_path, std::string const& run_id,
                         std::string const& status, std::string const& failure = "");

}  // namespace posetrak
