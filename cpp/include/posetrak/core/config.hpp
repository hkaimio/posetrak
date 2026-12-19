// SPDX-FileCopyrightText: 2026 Harri Kaimio
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "posetrak/core/keypoint_noise.hpp"
#include <filesystem>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

namespace posetrak {

/**
 * @brief One named scope for the NIS-feedback regional fading safety net
 * (Mechanism B) -- see
 * docs/roadmap/features/adaptive-process-noise/adaptive-process-noise-design.md.
 */
struct NisFeedbackScope {
    std::string name;  ///< Identifier used in debug export / logging.
    std::vector<std::string>
        joint_names;  ///< Joints this scope covers (e.g. {"upper_arm.L", ...}).
};

/**
 * @brief One additional, independent adaptive process noise gain scope beyond
 * the primary one -- see UnscentedKalmanFilter::set_velocity_noise_gain_scopes().
 */
struct VelocityNoiseScope {
    std::string name;                      ///< Identifier used in debug/logging only.
    std::vector<std::string> joint_names;  ///< Joints this scope covers.
    double gain = 0.0;                     ///< 0.0 = this scope disabled.
    double vel_ref = 1.0;                  ///< Reference velocity (rad/s).
};

/// @brief Dot settings of one kind of subject (person or object). An unset member takes the
/// general setting.
struct SubjectDotSettings {
    /// Measurement noise of an assigned dot, pixels in the original video; unset =
    /// TrackerConfig::calib_noise_std. A streak's elongation is still added to it, and
    /// TrackerConfig::dot_camera_noise_scale still multiplies it.
    std::optional<double> noise_std;
    /// unset = TrackerConfig::dot_assignment_gate_mahalanobis
    std::optional<double> gate_mahalanobis;
    /// Outlier limit of an assigned dot; unset = TrackerConfig::outlier_threshold.
    std::optional<double> outlier_threshold;
};

/**
 * @brief Configuration parameters for Tracker
 */
/// @brief Settings of the windowed choice of keypoint candidates (keypoint_window_choice.hpp).
/// Stored in the tracker_configs columns kp_candidate_choice, kp_choice_*, kp_strict_filter* and
/// kp_mask_term_*; see docs/roadmap/features/keypoint-candidates/keypoint-candidates-design.md,
/// section 10.
struct KeypointChoiceConfig {
    /// True: choose the candidates over a time window before the first filter step and feed the
    /// picks to the filter as fixed observations. False: the per-step assignment of the shared
    /// dot-assignment phase. Only read when TrackerConfig::kp_candidates_enabled.
    bool window = false;
    /// Half width in seconds of the window the neighbour and cross-camera support are averaged
    /// over.
    double support_window_s = 1.0;
    double delta = 1.0;  ///< Weight of the cross-camera support.
    double beta = 0.3;   ///< Weight of the multi-camera consensus flag.
    double gamma =
        0.2;  ///< Weight of the heatmap peak (the stored peak over the model's confidence scale).
    int rounds = 3;
    /// Score lost by a change of candidate (another tracklet, or a jump) between consecutive frames
    /// in the chain the last round picks; 0 = every frame takes its best score on its own.
    double switch_penalty = 0.0;
    /// Box heights per frame above which a move of the pick is a change.
    double jump_box = 0.04;
    /// Camera ids (Camera::id()) that take no part: they keep their fixed observations.
    std::vector<int> skip_camera_ids;
    /// Remove candidates whose tracklet mostly lies off the person's own mask (needs masks).
    bool strict_filter = false;
    int strict_filter_window_frames = 10;     ///< Half width in video frames.
    double strict_filter_min_fraction = 0.5;  ///< Smallest in-mask share of the detections.
    /// Comma-separated keypoint classes the strict filter applies to; hand and foot masks are
    /// too thin and too often wrong in contact for it.
    std::string strict_filter_classes = "body";
    double mask_term_weight = 0.0;    ///< Soft mask term in the score; 0 = off (needs masks).
    double mask_term_window_s = 2.0;  ///< Half width in seconds of its window.
    std::string mask_term_classes = "body";  ///< Comma-separated keypoint classes it applies to.
};

struct TrackerConfig {
    // UKF parameters
    double process_noise_std = 0.1;  ///< Process noise std for angle/position DOFs
    std::optional<double>
        process_noise_vel_std;  ///< Process noise std for velocity DOFs (nullopt = same as pos)
    std::optional<double>
        velocity_half_life_s;          ///< Velocity decay half-life in seconds (nullopt = no decay)
    double pose_noise_std = 0.0;       ///< Pose estimation error (pixels in model input image)
    double calib_noise_std = 5.0;      ///< Calibration error (pixels in original video)
    double outlier_threshold = 5.991;  ///< Chi-squared threshold (95% for 2-DOF)

    /// @brief Max squared-Mahalanobis cost for a candidate-to-slot pairing to be
    /// accepted by the shared dot-assignment phase (marker-based-mocap design
    /// doc's dot-assignment-architecture-design.md §7/§8). Separate from
    /// outlier_threshold, which gates an already-labeled Observation after the
    /// fact -- this gates candidate-to-slot *assignment* before an Observation
    /// even exists, so it typically wants its own, looser value: an
    /// unresolved slot costs nothing downstream, but an artificially tight
    /// gate here would discard real candidates the outlier-rejection stage
    /// could otherwise have used. Same chi-squared-threshold units and
    /// 2-DOF convention as outlier_threshold's own default.
    double dot_assignment_gate_mahalanobis = 9.21;  ///< Chi-squared threshold (99% for 2-DOF)

    /// @brief Dot settings that replace the general ones when this config tracks a person, or an
    /// object (a rigid prop). Only reflective dots read them.
    SubjectDotSettings person_dot;
    SubjectDotSettings object_dot;
    /// @brief Measurement noise (pixels in the original video) and outlier limit of an object's
    /// labelled marker points, such as coded-marker corners; unset = calib_noise_std and
    /// outlier_threshold. A person's observations always take those.
    std::optional<double> object_corner_noise_std;
    std::optional<double> object_corner_outlier_threshold;
    /// The tracked subject is a capture object. Set from the subject's observation sequence,
    /// not stored with a config.
    bool subject_is_object = false;
    SubjectDotSettings const& subject_dot() const {
        return subject_is_object ? object_dot : person_dot;
    }

    /// @brief Divides a candidate-to-slot pairing's squared-Mahalanobis cost when the
    /// candidate's own tracklet_id (dot_tracklet.MotionGatedLinker) matches the
    /// tracklet that resolved into that exact (subject, camera, marker) slot *last*
    /// frame -- see dot_assignment.hpp's own doc comment on resolve_dot_assignment()'s
    /// matching parameter for the full mechanism. Real data from a fast-swing capture
    /// found only ~4-6% of raw candidates
    /// survive dot_assignment_gate_mahalanobis unmodified during fast motion, with
    /// zero rejected at the later outlier_threshold check -- the attrition is
    /// entirely here, which is what this exists to relax, but only for a pairing with
    /// independent tracklet-continuity evidence behind it, not universally the way
    /// raising dot_assignment_gate_mahalanobis itself would (a documented anti-pattern
    /// in this project: widening a gate before fixing correspondence made a known
    /// failure window worse once before). 1.0 (default) is a no-op divide -- every
    /// existing config is unaffected until this is deliberately raised.
    double dot_tracklet_gate_multiplier = 1.0;

    /// @brief Consecutive steps a (subject, camera, marker) slot may go
    /// unresolved before ReacquisitionGateModifier (dot_assignment.hpp)
    /// requires independent evidence -- tracklet continuity, or a
    /// near-prediction candidate in at least two cameras -- to resolve it
    /// again; short of that, the slot stays unresolved and the filter coasts
    /// on the process model instead. A plain Mahalanobis gate judges each
    /// candidate from one frame's geometry alone, so it cannot distinguish a
    /// genuine reacquisition from a candidate that is sharp and well inside
    /// the gate but is simply the wrong physical point; this targets that
    /// failure shape specifically, once a slot has gone quiet for a run of
    /// frames. 0 (default) disables the gate: every existing config is
    /// unaffected until this is deliberately raised.
    int dot_reacquire_gap_frames = 0;

    /// @brief Radius, in pixels, for ReacquisitionGateModifier's cross-camera
    /// evidence: a candidate counts as corroborating a slot's prediction in a
    /// camera when it falls within this distance of that camera's own
    /// prediction for the slot. A plain pixel radius, not
    /// dot_assignment_gate_mahalanobis's Mahalanobis metric -- this is
    /// corroboration evidence, not a substitute for the assignment gate.
    /// Unused while dot_reacquire_gap_frames is 0. This default is an
    /// unvalidated starting guess, not a tuned value: on one real capture
    /// with a genuine marker reacquisition after occlusion, a radius of
    /// 30-50 px made the reacquisition *more* discontinuous than no gate at
    /// all (corroboration too rarely found, so a genuine reacquisition
    /// coasts and drifts before it is finally admitted), and only 80 px
    /// improved on the no-gate baseline. Tune against a real reacquisition
    /// case before turning dot_reacquire_gap_frames on. Also the
    /// evidence-gathering radius for dot_cross_view_corroboration_px below,
    /// which reads the same candidates rather than gathering its own.
    double dot_reacquire_max_px = 30.0;

    /// @brief Epipolar tolerance, in pixels, for CrossViewCorroborationModifier
    /// (dot_assignment.hpp): a candidate is corroborated when another camera's
    /// near-prediction candidate for the same slot (within dot_reacquire_max_px)
    /// falls within this distance of the candidate's own epipolar line in that
    /// camera. Feeds both a cost discount (dot_corroboration_gate_multiplier)
    /// and, once true, the reacquisition gate's "or" list (dot_reacquire_gap_
    /// frames). 0.0 (default) disables corroboration entirely: every existing
    /// config is unaffected until this is deliberately raised. A candidate
    /// inside the assignment gate is already close to the true one, so this
    /// only separates a confidently wrong candidate when the tolerance is
    /// tighter than the wrong candidate's own offset and looser than the
    /// camera pair's own calibration/sync accuracy -- see
    /// CrossViewCorroborationModifier's own doc comment for the numbers that
    /// motivated this default being left unset rather than guessed.
    double dot_cross_view_corroboration_px = 0.0;

    /// @brief Divides a corroborated pairing's squared-Mahalanobis cost by this
    /// (CrossViewCorroborationModifier), same divide-the-cost convention as
    /// dot_tracklet_gate_multiplier. 1.0 (default) is a no-op divide.
    double dot_corroboration_gate_multiplier = 1.0;

    /// @brief Backface culling of an articulated subject's dot slots. A slot whose marker has an
    /// outward normal (Marker::normal) is not predicted in a camera when the angle between that
    /// normal and the direction from the marker to the camera exceeds this many degrees, so no dot
    /// can be assigned to a slot whose side of the body the camera cannot see. 90 is the geometric
    /// horizon; a larger value keeps slots that are nearly edge-on. 0 (default) = off. A rigid
    /// body's slots are always culled at 90 (predict_rigid_marker()).
    double dot_backface_cull_deg = 0.0;

    /// @brief Per-camera factor on the measurement noise of a resolved dot
    /// observation from that camera (applied to Observation::noise_std_override,
    /// not the assignment cost -- a camera's own trust is a reason to weigh its
    /// measurements differently once assigned, not usually a reason a candidate
    /// should lose the assignment to begin with). Keyed by the tracker's own
    /// integer camera_id (same convention as velocity_mode_camera_ids), not by
    /// camera label. Empty (default) leaves every camera's noise as computed.
    /// Values are not derived automatically: a reasonable starting point is a
    /// camera's own median reprojection error on a baseline run, divided by
    /// the mean of every camera's median (so a camera worse than the mean is
    /// trusted less, better trusted more).
    std::unordered_map<int, double> dot_camera_noise_scale;

    // === Segmentation-mask-based dot-assignment trust ===
    // See docs/roadmap/features/marker-based-mocap/segmentation-mask-dot-assignment-design.md.
    // Shared tunables only -- per-subject identity (which seg_run, which label) is
    // supplied separately per subject (DotAssignmentSubject::seg_mask), not here,
    // since it legitimately differs between subjects sharing one solve the way
    // these tunables must not (see SegMaskSubjectConfig's own doc comment).
    bool dot_seg_mask_enabled = false;
    double dot_seg_mask_dilate_px = 20.0;
    int dot_seg_mask_tracklet_window = 60;
    double dot_seg_mask_min_tracklet_fraction = 0.3;
    double dot_seg_mask_cost_scale_at_zero_fraction = 4.0;
    /// A candidate farther than this many native pixels from its subject's mask label in
    /// the current frame cannot be assigned to that subject's slots, whatever its
    /// tracklet's history (a young tracklet has none). 0 = off. Skipped for a camera
    /// whose mask does not contain the label at all.
    double dot_seg_mask_hard_distance_px = 0.0;
    /// Judge each tracklet once instead of frame by frame: it is on the mask when at least this
    /// share of its frames (within the tracked window) that have a mask hold a dot within
    /// dot_seg_mask_dilate_px of the subject's label. An on-mask tracklet is not held to the mask
    /// in any frame, an off-mask one is excluded from the subject's slots in all. For a thin prop
    /// whose mask is right in only part of the frames. A tracklet with no frame that has a mask
    /// keeps the frame-by-frame rule. In [0, 1]; 0 = off.
    double dot_seg_mask_tracklet_share = 0.0;

    /// Use the sequence's keypoint candidates (pose_observations source 'kp_candidates') through
    /// the shared assignment instead of the fixed body observations, for the markers bound to the
    /// pose model of those candidates. The dot_* settings above govern them like dots. False: the
    /// fixed observations are used even if the sequence holds candidates. The hand stages of a
    /// hierarchical run always keep their refined-hand observations.
    bool kp_candidates_enabled = false;

    /// Weight of the peak term in the assignment cost of a keypoint candidate: the cost is the
    /// squared Mahalanobis distance plus ln det S (S the slot covariance with the candidate's
    /// detection noise) minus this weight times ln(peak). 0 leaves the peak out of the cost. A dot
    /// has no peak and no extra term.
    double kp_candidate_peak_weight = 0.0;

    /// Divides the squared Mahalanobis distance of a keypoint candidate that continues the tracklet
    /// resolved into the same (camera, marker) slot on the previous step, like
    /// dot_tracklet_gate_multiplier does for a dot. 1.0 turns it off.
    double kp_candidate_tracklet_multiplier = 1.0;

    /// Choice of the keypoint candidates over a time window instead of per step; see
    /// KeypointChoiceConfig.
    KeypointChoiceConfig kp_choice;

    // === Streak-derived dot velocity ===
    // See docs/roadmap/features/marker-based-mocap/streak-velocity-design.md §3/§4.
    // A motion-blur streak's own length/axis is a real, otherwise-unused frame-internal
    // velocity signal for exactly the fast-motion moments the constant-velocity process
    // model struggles with most. Disabled by default (unvalidated in live tracking as
    // of introduction -- see the design doc's real, positive offline validation, which
    // this enables acting on).
    bool dot_streak_velocity_enabled = false;
    /// Rolling sample window (per camera) for the k=exposure_time/frame_time estimate.
    int dot_streak_k_window = 200;
    /// Minimum samples in the window before k is trusted enough to emit a
    /// streak-derived VELOCITY observation for that camera.
    int dot_streak_k_min_samples = 20;
    /// "Only dots with actual movement" gate: a resolved candidate's frame-to-frame
    /// displacement must be at least this many pixels to be admitted into the k
    /// estimate at all (a near-zero displacement makes k's denominator noise-dominated
    /// -- see the design doc's ratio-of-sums rationale for why this matters less than
    /// it would for a naive mean-of-ratios estimate, but it still isn't zero).
    double dot_streak_min_displacement_px = 3.0;
    /// Minimum major_axis-minor_axis elongation for a candidate to count as a real
    /// streak at all -- matches resolve_dot_assignment()'s own streak-noise-inflation
    /// gate, so a marginal blob isn't treated as a streak by one mechanism and a round
    /// dot by the other.
    double dot_streak_min_elongation_px = 1.0;
    /// noise_std_override for the emitted streak-derived VELOCITY observation. An open
    /// empirical question (design doc §5) -- no principled default yet, same honest
    /// caveat as edited_kp_noise_std below.
    double dot_streak_velocity_noise_std = 10.0;

    // === Adaptive process noise (Phase 1 — velocity-driven per-DOF scaling) ===
    // See docs/roadmap/features/adaptive-process-noise/adaptive-process-noise-design.md.
    // 0.0 gain = disabled (exact pre-Phase-1 static process noise).
    double process_noise_vel_gain_joint = 0.0;  ///< Velocity gain for joint DOFs
    double process_noise_vel_ref_joint = 1.0;   ///< Reference velocity for joint DOFs (rad/s)
    double process_noise_vel_gain_root = 0.0;   ///< Velocity gain for root DOFs
    double process_noise_vel_ref_root = 1.0;    ///< Reference velocity for root DOFs (m/s, rad/s)
    /// Cap on the per-DOF variance-domain multiplier `(1 + gain*|v|/ref)^2` applied by
    /// both the joint and root velocity gains above. A config field, not a fixed
    /// constant, because it can bind: on a sword-swing capture the root angular
    /// velocity exceeded the gain=4/ref_root=2 saturation point (~1.08 rad/s) for a
    /// third of the whole run, including 100% of a known bad-tracking window, so the
    /// mechanism meant to widen the dot-assignment gate during fast motion couldn't
    /// widen any further right when it mattered most. Being a field lets it be
    /// tuned/swept per capture without a rebuild. 10.0 (the original fixed value)
    /// keeps every existing config's behavior unchanged.
    double process_noise_vel_max_multiplier = 10.0;
    /// Literal joint names (e.g. "spine1", "thigh.L") the joint gain applies to.
    /// Empty (default) = all joints. Added after finding a body-wide gain
    /// over-loosens fast-but-normal limb motion (arms) while barely engaging for
    /// the slower torso/hip motion it targets. Name-based rather than
    /// skeleton-group-based since existing skeleton YAMLs don't define groups
    /// fine-grained enough (one "main" group spans the whole body) and adding a
    /// finer split would mean editing every person's skeleton file.
    std::vector<std::string> process_noise_vel_joint_names;
    /// Additional, independent velocity gain scopes beyond the primary one -- see
    /// UnscentedKalmanFilter::set_velocity_noise_gain_scopes(). Empty = none.
    std::vector<VelocityNoiseScope> process_noise_vel_scopes;

    // === Pose regularization (kinematic redundancy) — Phase 1 ===
    // See docs/roadmap/features/pose-regularization/pose-regularization-design.md.
    // Empty pose_reg_joint_names = disabled.
    std::vector<std::string> pose_reg_joint_names;  ///< Redundant chain, e.g. {"spine1","spine2"}
    double pose_reg_equal_split_noise_std = 0.0;    ///< 0.0 = disabled
    double pose_reg_rest_pose_noise_std = 0.0;      ///< 0.0 = disabled

    // === Soft joint-limit repulsion — Phase 1 ===
    // See docs/roadmap/features/soft-joint-limits/soft-joint-limits-design.md.
    // Empty soft_limit_joint_names = disabled.
    std::vector<std::string> soft_limit_joint_names;  ///< e.g. {"upper_arm.L","upper_arm.R"}
    double soft_limit_margin_rad = 0.0;               ///< Width of the soft zone (radians)
    double soft_limit_noise_std = 0.0;                ///< 0.0 = disabled

    // === Near-limit process-noise damping ===
    // See docs/roadmap/features/tracking-crisis-debugging-log.md, "Proposals".
    // Empty near_limit_damping_joint_names = disabled.
    std::vector<std::string> near_limit_damping_joint_names;
    double near_limit_margin_rad = 0.0;
    double near_limit_spread_sigma = 3.0;
    double near_limit_damping_factor = 1.0;  ///< 1.0 = disabled

    // === NIS-feedback regional fading safety net (Mechanism B) ===
    // See docs/roadmap/features/adaptive-process-noise/adaptive-process-noise-design.md.
    // Empty nis_feedback_scopes = disabled.
    std::vector<NisFeedbackScope> nis_feedback_scopes;
    int nis_feedback_window = 8;                ///< Moving window size, in tracker steps
    double nis_feedback_threshold = 1.5;        ///< Windowed NIS/DOF above this triggers fading
    double nis_feedback_max_multiplier = 10.0;  ///< Cap on the variance-domain multiplier

    // === Trusted keypoint edits (Phase 0) ===
    // See docs/roadmap/features/hand-detection-refinement/hand-detection-refinement-design.md.
    // 0.0 = disabled (edited keypoints use the normal computed noise and outlier gate,
    // same as any other observation). When > 0: every keypoint slot touched by a
    // pose_observation_edits row (human-placed, is_outlier=false) gets this value as
    // Observation::noise_std_override instead of the usual pose/calibration-error
    // formula, and is exempted from both outlier-rejection paths in
    // UnscentedKalmanFilter::reject_outliers() (Observation::force_inlier). The right
    // value is an open empirical question -- there is no principled default, a human
    // placing a keypoint is not zero-error. Interim convention: set to the run's own
    // calib_noise_std (puts edits on par with a normal detection, not privileged).
    double edited_kp_noise_std = 0.0;

    /// A hand pass crops around the body model's wrist, and finds a "hand" there also when the
    /// arm is hidden. When > 0, the 'hand_l' / 'hand_r' rows (refined ones included) of a camera
    /// frame are ignored if that frame's body wrist keypoint has a confidence below this value,
    /// or if there is none. Keypoints edited by hand are kept; a wrist placed by hand counts as
    /// present, a rejected one as none. The scale of the confidence depends on the pose model.
    /// 0 = every hand row is used.
    double hand_wrist_min_confidence = 0.0;

    /// How the RTS smoother keeps joint angles inside their limits: "off" (the backward sweep
    /// ignores them), "clamp" or "project" (see SmootherLimits). Checked when smoothing is enabled.
    std::string smoother_limits = "off";

    /// Explanation topics the run records, a comma list (see explain.hpp); empty = none.
    std::string explain;

    // UKF sigma point parameters
    double ukf_alpha = 0.5;  ///< Sigma point spread (0.001 for Python compatibility)
    double ukf_beta = 2.0;   ///< Gaussian distribution parameter
    double ukf_kappa = 0.0;  ///< Secondary scaling parameter

    // Initialization parameters
    // With n≈218 error DOFs and alpha=0.5, sigma point spread = sqrt(n+λ) ≈ 7.4 × init_std.
    // Values must be small enough that sigma points stay in the linear regime of camera
    // projection (sigma_spread_orient = 7.4 × 0.05 ≈ 0.37 rad ≈ 21°).
    // Larger init_std (e.g. 0.5 rad from old defaults) causes sigma points at ±211°,
    // corrupting the cross-covariance and producing a catastrophic first-frame update.
    // These defaults reflect post-IK accuracy (~3 cm / ~3° root, ~3° joints).
    double init_position_std = 0.05;     ///< Initial position uncertainty (meters)
    double init_orientation_std = 0.05;  ///< Initial orientation uncertainty (radians)
    double init_joint_std = 0.05;        ///< Initial joint angle uncertainty (radians)
    double init_velocity_std = 0.01;     ///< Initial velocity uncertainty (m/s or rad/s)

    int ik_max_iterations = 1000;  ///< Max IK iterations for initialization
    double ik_tolerance = 0.01;    ///< IK convergence tolerance (meters)
    int min_cameras_for_init = 2;  ///< Minimum cameras required for triangulation

    /// @brief Max Kabsch/Umeyama fit RMS residual (meters) for a root-only (rigid-body)
    /// skeleton's analytic initialization (marker-mocap algorithms doc §4) to be accepted.
    /// Above this, initialize() rejects the frame and the existing retry-on-a-later-frame
    /// loop tries again, same as the human-skeleton IK-residual check.
    double rigid_init_max_residual_m = 0.02;

    // Layout selection
    std::vector<std::string> active_joint_groups;  ///< Joint groups to track (empty = all)

    /// Explicit freeflyer/anchor joint for the subtree model built from
    /// active_joint_groups. Empty (default) = use the skeleton's own root
    /// joint, exactly today's behaviour -- a genuinely floating root,
    /// estimated by the UKF. Non-empty = build the subtree rooted at this
    /// named joint instead; if active_joint_groups excludes it and every
    /// joint between it and the skeleton's true root (the child-filter
    /// case -- e.g. "forearm.L" with active_joint_groups={"HandL"}),
    /// SkeletonLayout::from_groups() naturally reports has_floating_root()
    /// == false (it only sets that flag when it reaches the skeleton's
    /// actual root while filtering by group, per skeleton_layout.cpp), and
    /// the resulting Tracker expects the caller to drive its root pose
    /// externally every frame via set_external_root_transform() before
    /// track_frame() -- see
    /// docs/roadmap/features/hierarchical-solver/hierarchical-solver-design.md.
    std::string fixed_root_joint_name;

    // === Velocity-mode cameras ===
    /// Camera IDs that use frame-to-frame pixel velocity instead of absolute position.
    /// Useful for cameras with large systematic extrinsic or lens-distortion errors.
    std::vector<int> velocity_mode_camera_ids;
    /// Measurement noise std for velocity-mode cameras (pixels/frame).
    /// Typically smaller than calib_noise_std because the systematic bias cancels in the diff.
    /// nullopt = use calib_noise_std (conservative fallback).
    std::optional<double> velocity_measurement_noise_std;

    // === Relative observations (Phase 3 — hierarchical pairs) ===
    /// When true, a RELATIVE observation is emitted for each (child, parent) marker pair
    /// visible in the same frame/camera with sufficient confidence. Calibration error cancels
    /// in the pixel difference, leaving only pose estimation noise (pose_noise_std * sqrt(2)).
    bool use_relative_observations = false;
    /// Minimum keypoint confidence for both child and parent to form a RELATIVE pair.
    double relative_min_confidence = 0.5;

    // === Relative observations (Phase 4 — spatial cross-pairs) ===
    /// When > 0, emit RELATIVE observations for marker pairs visible in the same frame/camera
    /// whose image-space distance (px) is below this threshold AND whose skeleton-tree distance
    /// is > 2 joint hops. Targets interactions like hands touching. 0 = disabled.
    double cross_pair_max_px = 0.0;
    /// Maximum number of spatial cross-pairs to emit per frame per camera (sorted by proximity).
    int cross_pair_max_n = 10;

    // === Cross-person relative observations (Phase 5 — MultiPersonTracker) ===
    /// When > 0, marker pairs from two different people within this 3D world distance (mm)
    /// become candidates for cross-person PAIR_DIFF anchoring. 0 = feature disabled.
    double cross_person_max_world_mm = 0.0;
    /// Minimum keypoint confidence for both people's detections to form a cross-person anchor.
    double cross_person_min_confidence = 0.5;
    /// Maximum number of cross-person anchor observations per person pair per camera per frame
    /// (sorted by proximity), mirroring cross_pair_max_n.
    int cross_person_max_n = 10;

    // === Calibration ===
    bool calibration_mode = false;  ///< Enable bone-length calibration DOFs
    double prismatic_process_noise_std =
        0.0001;  ///< σ for prismatic DOFs in calibration mode (m/√s)

    // === Per-marker confidence-threshold override (experimental, not yet DB/TOML-committed) ===
    // ViTPose's raw confidence for
    // nose/ear.L/ear.R stays elevated enough to pass the normal
    // min_confidence gate even when the marker is on the occluded back side
    // of the head, because occlusion only *lowers* confidence, it doesn't
    // zero it out. Empty confidence_threshold_marker_names = disabled (every
    // marker uses the single global min_confidence passed into
    // load_observations(), unchanged from today). When non-empty, a keypoint
    // whose skeleton marker name appears in this list is gated by
    // confidence_threshold_override instead of the global value; every other
    // marker is unaffected.
    std::vector<std::string> confidence_threshold_marker_names;
    double confidence_threshold_override = 0.0;

    /// Measurement noise and minimum confidence of detected keypoints per keypoint class and
    /// confidence bin, with a per-keypoint factor (see KeypointNoiseModel). It replaces the
    /// (pose_noise_std * crop_scale + calib_noise_std) / confidence formula for the keypoints it
    /// names; nullopt = that formula for every keypoint. A skeleton marker's own
    /// confidence_threshold is not read by the tracker: the minimum confidence belongs to the
    /// detector's confidence scale and lives here.
    std::optional<KeypointNoiseModel> keypoint_noise_model;

    // === Debug ===
    /// Print per-marker 3D errors (prior and posterior vs triangulated) for the first N frames.
    int debug_init_frames = 0;
};

/**
 * @brief Application configuration for tracker command-line tool
 *
 * All parameters needed to run the tracker CLI, loaded from TOML file.
 * Contains both tracking parameters and file paths/output options.
 */
struct TrackerAppConfig {
    // === Data paths ===
    std::filesystem::path skeleton_path;
    std::filesystem::path cameras_path;
    std::optional<std::filesystem::path> sync_path;
    std::filesystem::path observations_dir;
    int person_id = 0;
    std::vector<std::string> active_joint_groups;  ///< Joint groups to track (empty = all)

    // === Tracking parameters ===
    double process_noise_std = 0.5;
    std::optional<double>
        process_noise_vel_std;  ///< Velocity DOF noise std (nullopt = same as pos)
    std::optional<double>
        velocity_half_life_s;      ///< Velocity decay half-life in seconds (nullopt = no decay)
    double pose_noise_std = 0.0;   ///< Pose estimation error (pixels in model input image)
    double calib_noise_std = 2.0;  ///< Calibration error (pixels in original video)
    double outlier_threshold = 4.0;
    double dot_assignment_gate_mahalanobis = 9.21;   ///< See TrackerConfig's own field doc comment.
    double dot_tracklet_gate_multiplier = 1.0;       ///< See TrackerConfig's own field doc comment.
    int dot_reacquire_gap_frames = 0;                ///< See TrackerConfig's own field doc comment.
    double dot_reacquire_max_px = 30.0;              ///< See TrackerConfig's own field doc comment.
    double dot_cross_view_corroboration_px = 0.0;    ///< See TrackerConfig's own field doc comment.
    double dot_corroboration_gate_multiplier = 1.0;  ///< See TrackerConfig's own field doc comment.
    double dot_backface_cull_deg = 0.0;              ///< See TrackerConfig's own field doc comment.
    std::unordered_map<int, double>
        dot_camera_noise_scale;  ///< See TrackerConfig's own field doc comment.

    // === Segmentation-mask-based dot-assignment trust === (see TrackerConfig's own field doc
    // comments)
    bool dot_seg_mask_enabled = false;
    double dot_seg_mask_dilate_px = 20.0;
    int dot_seg_mask_tracklet_window = 60;
    double dot_seg_mask_min_tracklet_fraction = 0.3;
    double dot_seg_mask_cost_scale_at_zero_fraction = 4.0;
    /// A candidate farther than this many native pixels from its subject's mask label in
    /// the current frame cannot be assigned to that subject's slots, whatever its
    /// tracklet's history (a young tracklet has none). 0 = off. Skipped for a camera
    /// whose mask does not contain the label at all.
    double dot_seg_mask_hard_distance_px = 0.0;
    double dot_seg_mask_tracklet_share = 0.0;       ///< See TrackerConfig's own field doc comment.
    bool kp_candidates_enabled = false;             ///< See TrackerConfig's own field doc comment.
    double kp_candidate_peak_weight = 0.0;          ///< See TrackerConfig's own field doc comment.
    double kp_candidate_tracklet_multiplier = 1.0;  ///< See TrackerConfig's own field doc comment.

    // === Streak-derived dot velocity === (see TrackerConfig's own field doc comments)
    bool dot_streak_velocity_enabled = false;
    int dot_streak_k_window = 200;
    int dot_streak_k_min_samples = 20;
    double dot_streak_min_displacement_px = 3.0;
    double dot_streak_min_elongation_px = 1.0;
    double dot_streak_velocity_noise_std = 10.0;

    // === Adaptive process noise (Phase 1 — velocity-driven per-DOF scaling) ===
    // 0.0 gain = disabled (exact pre-Phase-1 static process noise).
    double process_noise_vel_gain_joint = 0.0;
    double process_noise_vel_ref_joint = 1.0;
    double process_noise_vel_gain_root = 0.0;
    double process_noise_vel_ref_root = 1.0;
    double process_noise_vel_max_multiplier = 10.0;  ///< See TrackerConfig's own field doc comment.
    std::vector<std::string> process_noise_vel_joint_names;
    std::vector<VelocityNoiseScope> process_noise_vel_scopes;

    // === Pose regularization (kinematic redundancy) — Phase 1 ===
    std::vector<std::string> pose_reg_joint_names;
    double pose_reg_equal_split_noise_std = 0.0;
    double pose_reg_rest_pose_noise_std = 0.0;

    // === Soft joint-limit repulsion — Phase 1 ===
    std::vector<std::string> soft_limit_joint_names;
    double soft_limit_margin_rad = 0.0;
    double soft_limit_noise_std = 0.0;

    // === Near-limit process-noise damping ===
    std::vector<std::string> near_limit_damping_joint_names;
    double near_limit_margin_rad = 0.0;
    double near_limit_spread_sigma = 3.0;
    double near_limit_damping_factor = 1.0;

    // === NIS-feedback regional fading safety net (Mechanism B) ===
    std::vector<NisFeedbackScope> nis_feedback_scopes;
    int nis_feedback_window = 8;
    double nis_feedback_threshold = 1.5;
    double nis_feedback_max_multiplier = 10.0;

    // === Trusted keypoint edits (Phase 0) ===
    double edited_kp_noise_std = 0.0;
    double hand_wrist_min_confidence = 0.0;  ///< See TrackerConfig's own field doc comment.
    std::string smoother_limits = "off";     ///< See TrackerConfig's own field doc comment.
    std::string explain;                     ///< See TrackerConfig's own field doc comment.

    // === Per-marker confidence-threshold override (experimental) ===
    // See TrackerConfig's own field doc comment.
    std::vector<std::string> confidence_threshold_marker_names;
    double confidence_threshold_override = 0.0;
    std::optional<KeypointNoiseModel> keypoint_noise_model;  ///< See TrackerConfig's field.

    // === Initialization ===
    std::optional<std::filesystem::path> python_state_path;  // Optional: use Python state for init
    int ik_max_iterations = 1000;
    double ik_tolerance = 0.02;
    double init_position_std = 0.1;
    double init_orientation_std = 0.1;
    double init_joint_std = 0.1;
    double init_velocity_std = 0.1;
    int min_cameras_for_init = 2;
    double rigid_init_max_residual_m = 0.02;

    /// @brief How far past start_time to search for a window with enough
    /// observation coverage to initialize, when the window at start_time
    /// itself doesn't have it. Real multi-camera captures with sparse,
    /// independently-timed per-camera detections (marker-based-mocap
    /// objects especially) commonly
    /// have no valid init window at exactly start_time; without a search,
    /// initialize() fails there and the CLI either falls back to a rest
    /// pose (meaningless for a free-floating rigid prop -- see
    /// Skeleton::is_rigid_body()) or, for an articulated skeleton, still
    /// starts from a worse guess than a few frames later would have given.
    /// 0.0 disables the search (only start_time itself is tried, the
    /// original behaviour).
    double init_search_window_s = 2.0;

    // === UKF parameters ===
    double ukf_alpha = 0.5;
    double ukf_beta = 2.0;
    double ukf_kappa = 0.0;

    // === Output ===
    std::filesystem::path output_dir = "tracking_output";
    bool export_tracking_results = true;
    bool export_statistics = true;
    bool export_debug = false;

    // === Processing ===
    double start_time = 0.0;     // Start time in seconds
    double end_time = -1.0;      // End time in seconds (-1 = use all data)
    double tracker_fps = 100.0;  // Tracker sample rate (Hz)

    // === Velocity-mode cameras ===
    std::vector<int> velocity_mode_camera_ids;
    std::optional<double> velocity_measurement_noise_std;

    // === Relative observations (Phase 3 — hierarchical pairs) ===
    bool use_relative_observations = false;
    double relative_min_confidence = 0.5;

    // === Relative observations (Phase 4 — spatial cross-pairs) ===
    double cross_pair_max_px = 0.0;
    int cross_pair_max_n = 10;

    // === Calibration ===
    bool calibration_mode = false;  ///< Enable bone-length calibration DOFs
    double prismatic_process_noise_std =
        0.0001;  ///< σ for prismatic DOFs in calibration mode (m/√s)

    // === Debug ===
    int debug_init_frames = 0;  ///< Print per-marker 3D errors for the first N tracked frames.

    /**
     * @brief Load configuration from TOML file
     *
     * @param config_path Path to TOML configuration file
     * @return Loaded configuration
     * @throws std::runtime_error if file cannot be loaded or parsed
     */
    static TrackerAppConfig load(std::filesystem::path const& config_path);

    /**
     * @brief Validate configuration
     *
     * Checks that:
     * - Required files exist
     * - Parameters are in valid ranges
     * - Output directory can be created
     *
     * @throws std::runtime_error if validation fails
     */
    void validate() const;

    /**
     * @brief Convert to TrackerConfig for the Tracker class
     *
     * Extracts just the tracking parameters needed by Tracker constructor.
     */
    TrackerConfig to_tracker_config() const;
};

// Inline implementation
inline TrackerConfig TrackerAppConfig::to_tracker_config() const {
    TrackerConfig tc;
    tc.process_noise_std = process_noise_std;
    tc.process_noise_vel_std = process_noise_vel_std;
    tc.velocity_half_life_s = velocity_half_life_s;
    tc.pose_noise_std = pose_noise_std;
    tc.calib_noise_std = calib_noise_std;
    tc.outlier_threshold = outlier_threshold;
    tc.dot_assignment_gate_mahalanobis = dot_assignment_gate_mahalanobis;
    tc.dot_tracklet_gate_multiplier = dot_tracklet_gate_multiplier;
    tc.dot_reacquire_gap_frames = dot_reacquire_gap_frames;
    tc.dot_reacquire_max_px = dot_reacquire_max_px;
    tc.dot_cross_view_corroboration_px = dot_cross_view_corroboration_px;
    tc.dot_corroboration_gate_multiplier = dot_corroboration_gate_multiplier;
    tc.dot_backface_cull_deg = dot_backface_cull_deg;
    tc.dot_camera_noise_scale = dot_camera_noise_scale;
    tc.dot_seg_mask_enabled = dot_seg_mask_enabled;
    tc.dot_seg_mask_dilate_px = dot_seg_mask_dilate_px;
    tc.dot_seg_mask_tracklet_window = dot_seg_mask_tracklet_window;
    tc.dot_seg_mask_min_tracklet_fraction = dot_seg_mask_min_tracklet_fraction;
    tc.dot_seg_mask_cost_scale_at_zero_fraction = dot_seg_mask_cost_scale_at_zero_fraction;
    tc.dot_seg_mask_hard_distance_px = dot_seg_mask_hard_distance_px;
    tc.dot_seg_mask_tracklet_share = dot_seg_mask_tracklet_share;
    tc.kp_candidates_enabled = kp_candidates_enabled;
    tc.kp_candidate_peak_weight = kp_candidate_peak_weight;
    tc.kp_candidate_tracklet_multiplier = kp_candidate_tracklet_multiplier;
    tc.dot_streak_velocity_enabled = dot_streak_velocity_enabled;
    tc.dot_streak_k_window = dot_streak_k_window;
    tc.dot_streak_k_min_samples = dot_streak_k_min_samples;
    tc.dot_streak_min_displacement_px = dot_streak_min_displacement_px;
    tc.dot_streak_min_elongation_px = dot_streak_min_elongation_px;
    tc.dot_streak_velocity_noise_std = dot_streak_velocity_noise_std;
    tc.process_noise_vel_gain_joint = process_noise_vel_gain_joint;
    tc.process_noise_vel_ref_joint = process_noise_vel_ref_joint;
    tc.process_noise_vel_gain_root = process_noise_vel_gain_root;
    tc.process_noise_vel_ref_root = process_noise_vel_ref_root;
    tc.process_noise_vel_max_multiplier = process_noise_vel_max_multiplier;
    tc.process_noise_vel_joint_names = process_noise_vel_joint_names;
    tc.process_noise_vel_scopes = process_noise_vel_scopes;
    tc.pose_reg_joint_names = pose_reg_joint_names;
    tc.pose_reg_equal_split_noise_std = pose_reg_equal_split_noise_std;
    tc.pose_reg_rest_pose_noise_std = pose_reg_rest_pose_noise_std;
    tc.soft_limit_joint_names = soft_limit_joint_names;
    tc.soft_limit_margin_rad = soft_limit_margin_rad;
    tc.soft_limit_noise_std = soft_limit_noise_std;
    tc.near_limit_damping_joint_names = near_limit_damping_joint_names;
    tc.near_limit_margin_rad = near_limit_margin_rad;
    tc.near_limit_spread_sigma = near_limit_spread_sigma;
    tc.near_limit_damping_factor = near_limit_damping_factor;
    tc.nis_feedback_scopes = nis_feedback_scopes;
    tc.nis_feedback_window = nis_feedback_window;
    tc.nis_feedback_threshold = nis_feedback_threshold;
    tc.nis_feedback_max_multiplier = nis_feedback_max_multiplier;
    tc.edited_kp_noise_std = edited_kp_noise_std;
    tc.hand_wrist_min_confidence = hand_wrist_min_confidence;
    tc.smoother_limits = smoother_limits;
    tc.explain = explain;
    tc.confidence_threshold_marker_names = confidence_threshold_marker_names;
    tc.confidence_threshold_override = confidence_threshold_override;
    tc.keypoint_noise_model = keypoint_noise_model;
    tc.ukf_alpha = ukf_alpha;
    tc.ukf_beta = ukf_beta;
    tc.ukf_kappa = ukf_kappa;
    tc.init_position_std = init_position_std;
    tc.init_orientation_std = init_orientation_std;
    tc.init_joint_std = init_joint_std;
    tc.init_velocity_std = init_velocity_std;
    tc.ik_max_iterations = ik_max_iterations;
    tc.ik_tolerance = ik_tolerance;
    tc.min_cameras_for_init = min_cameras_for_init;
    tc.rigid_init_max_residual_m = rigid_init_max_residual_m;
    tc.active_joint_groups = active_joint_groups;
    tc.velocity_mode_camera_ids = velocity_mode_camera_ids;
    tc.velocity_measurement_noise_std = velocity_measurement_noise_std;
    tc.use_relative_observations = use_relative_observations;
    tc.relative_min_confidence = relative_min_confidence;
    tc.cross_pair_max_px = cross_pair_max_px;
    tc.cross_pair_max_n = cross_pair_max_n;
    tc.calibration_mode = calibration_mode;
    tc.prismatic_process_noise_std = prismatic_process_noise_std;
    tc.debug_init_frames = debug_init_frames;
    return tc;
}

}  // namespace posetrak
