// SPDX-FileCopyrightText: 2026 Harri Kaimio
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <Eigen/Core>

#include <nlohmann/json.hpp>

#include <map>
#include <optional>
#include <string>
#include <vector>

namespace posetrak {

/// @brief Whether an observation carries an absolute position, a frame-to-frame velocity, or a
/// relative offset from a parent marker.
///
/// VELOCITY mode: bias nearly cancels in the frame difference.
/// h(x_t) = project(x_t) - project(x_{t-1})
///
/// PAIR_DIFF mode: calibration error cancels between parent and child projections from the same
/// camera. h(x_t) = project(child, x_t) - project(parent, x_t). Observed measurement stored in
/// obs.position = child_pixel - parent_pixel. Noise set via noise_std_override = pose_noise_std *
/// sqrt(2) * crop_scale.
// NOTE: RELATIVE is #define'd to 2 in wingdi.h on Windows — PAIR_DIFF avoids the macro clash.
enum class MeasurementMode { POSITION, VELOCITY, PAIR_DIFF };

/// @brief Single 2D observation of a marker from a camera
struct Observation {
    int camera_id;     ///< Camera identifier
    int marker_id;     ///< Marker identifier
    int frame_idx;     ///< Camera-specific frame number
    double timestamp;  ///< Time in seconds
    /// Support classification from the run-pinned time map; empty for legacy timestamps.
    std::string timing_support_kind;

    Eigen::Vector2d position;            ///< Undistorted pixel coordinates (for UKF)
    Eigen::Vector2d position_distorted;  ///< Original distorted coordinates (for diagnostics)
    double confidence;                   ///< Detection confidence [0, 1] from pose detector

    MeasurementMode mode = MeasurementMode::POSITION;
    Eigen::Vector2d
        prev_position;       ///< Previous frame undistorted pixel; only used when mode == VELOCITY
    int ref_marker_id = -1;  ///< Parent marker index for RELATIVE mode; -1 otherwise
    /// Cross-person PAIR_DIFF anchor (error-improvements Phase 5): when set, the
    /// PAIR_DIFF prediction uses this fixed pixel value -- constant across sigma
    /// points -- as the reference instead of reprojecting ref_marker_id. Used for
    /// anchoring one person's marker to another person's projected marker
    /// position; ref_marker_id is meaningless across skeletons so this is a
    /// separate field rather than overloading that one.
    std::optional<Eigen::Vector2d> anchor_position;
    double crop_scale = 1.0;          ///< bbox_width / pose_input_width from detection pipeline.
                                      ///< 1.0 = unknown (calibration-only noise formula).
    double noise_std_override = 0.0;  ///< When > 0, replaces computed noise for this observation.
    /// When > 0, replaces the filter's outlier threshold for this observation.
    double outlier_threshold_override = 0.0;
    /// Set for keypoints overridden by a human-placed pose_observation_edits row (see
    /// TrackerConfig::edited_kp_noise_std). When true, UnscentedKalmanFilter::reject_outliers()
    /// exempts this observation from both outlier-rejection paths (standard Mahalanobis
    /// threshold and cross-camera consistency), regardless of its computed mahalanobis_distance
    /// -- mahalanobis_distance is still computed and recorded for diagnostics either way.
    bool force_inlier = false;
    /// Per-camera frame-to-frame identity from an anonymous dot candidate's own
    /// tracklet_id (dot_tracklet.MotionGatedLinker, resolve_dot_assignment() in
    /// dot_assignment.cpp) -- -1 (default) for any Observation not built from an
    /// anonymous dot candidate. Stashed here so Tracker::update_step() can record
    /// it into prev_dot_tracklet_ids_ the same way it already records
    /// obs.position into prev_observations_, for the *next* frame's gate
    /// relaxation to compare against.
    int tracklet_id = -1;

    /// @brief Compute measurement noise std from split pose + calibration error model.
    /// @param ep Pose estimation error (pixels in model input image)
    /// @param ec Calibration error (pixels in original video)
    /// @return Confidence-scaled noise std: (ep * crop_scale + ec) / max(confidence, 0.1)
    double measurement_noise_std(double ep, double ec) const {
        if (noise_std_override > 0.0)
            return noise_std_override / std::max(confidence, 0.1);
        return (ep * crop_scale + ec) / std::max(confidence, 0.1);
    }

    /// @brief Convenience overload for calibration-only noise (ep = 0).
    double measurement_noise_std(double base_noise = 5.0) const {
        return measurement_noise_std(0.0, base_noise);
    }

    /// @brief Serialize to JSON
    nlohmann::json to_json() const;

    /// @brief Deserialize from JSON
    static Observation from_json(nlohmann::json const& j);
};

/// @brief Sequence of observations from a single camera
struct ObservationSequence {
    int camera_id;            ///< Camera identifier
    std::string camera_name;  ///< Camera name
    /// All observations, sorted by timestamp (non-decreasing -- several
    /// observations from the same frame legitimately share a timestamp).
    /// get_in_range() binary-searches on this invariant; anything that
    /// builds an ObservationSequence directly (bypassing the loaders in
    /// session_reader.cpp / observation_loader.cpp, which already
    /// guarantee it) must preserve it.
    std::vector<Observation> observations;

    /// @brief Query observations in time range [t_start, t_end)
    /// @param t_start Start time (inclusive)
    /// @param t_end End time (exclusive)
    /// @return Observations within time range
    std::vector<Observation> get_in_range(double t_start, double t_end) const;

    /// @brief Get minimum timestamp in sequence
    /// @return Minimum time or infinity if empty
    double min_time() const;

    /// @brief Get maximum timestamp in sequence
    /// @return Maximum time or -infinity if empty
    double max_time() const;

    /// @brief Get number of observations
    /// @return Observation count
    size_t size() const { return observations.size(); }

    /// @brief Check if sequence is empty
    /// @return True if no observations
    bool empty() const { return observations.empty(); }

    /// @brief Serialize to JSON
    nlohmann::json to_json() const;

    /// @brief Deserialize from JSON
    static ObservationSequence from_json(nlohmann::json const& j);
};

/// @brief Multi-camera observation set for a person
class ObservationSet {
   public:
    /// @brief Construct empty observation set
    /// @param person_id Person identifier
    explicit ObservationSet(int person_id = 0);

    /// @brief Add observation sequence for a camera
    /// @param sequence Observation sequence
    void add_sequence(ObservationSequence const& sequence);
    void add_sequence(ObservationSequence&& sequence);

    /// @brief Get sequence by camera name
    /// @param camera_name Camera name
    /// @return Pointer to sequence or nullptr if not found
    ObservationSequence const* get_sequence(std::string const& camera_name) const;

    /// @brief Get all observations in time range across all cameras
    /// @param t_start Start time (inclusive)
    /// @param t_end End time (exclusive)
    /// @return All observations in range
    std::vector<Observation> get_all_in_range(double t_start, double t_end) const;

    /// @brief Get minimum timestamp across all cameras
    /// @return Minimum time or infinity if empty
    double min_time() const;

    /// @brief Get maximum timestamp across all cameras
    /// @return Maximum time or -infinity if empty
    double max_time() const;

    /// @brief Get person identifier
    /// @return Person ID
    int person_id() const { return person_id_; }

    /// @brief Get number of cameras
    /// @return Camera count
    size_t camera_count() const { return sequences_.size(); }

    /// @brief Get total number of observations across all cameras
    /// @return Total observation count
    size_t total_observations() const;

    /// @brief Check if observation set is empty
    /// @return True if no observations
    bool empty() const { return sequences_.empty(); }

    /// @brief Get all camera names
    /// @return Camera names
    std::vector<std::string> camera_names() const;

    /// @brief Get all sequences
    /// @return Map of camera_name -> sequence
    std::map<std::string, ObservationSequence> const& sequences() const { return sequences_; }

    /// @brief Mutable access, for a phase that rewrites observations (the windowed choice of
    /// keypoint candidates); each sequence must stay sorted by timestamp.
    std::map<std::string, ObservationSequence>& sequences() { return sequences_; }

    /// @brief Serialize to JSON
    nlohmann::json to_json() const;

    /// @brief Deserialize from JSON
    static ObservationSet from_json(nlohmann::json const& j);

   private:
    int person_id_;                                         ///< Person identifier
    std::map<std::string, ObservationSequence> sequences_;  ///< Camera sequences
};

}  // namespace posetrak
