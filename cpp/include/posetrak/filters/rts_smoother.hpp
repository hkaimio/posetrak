// SPDX-FileCopyrightText: 2026 Harri Kaimio
//
// SPDX-License-Identifier: Apache-2.0

/**
 * @file rts_smoother.hpp
 * @brief Rauch-Tung-Striebel fixed-interval smoother for UKF pose estimates.
 *
 * Given the full forward-pass cache (posterior + prior + cross-covariance per
 * frame), runs a single backward sweep to compute smoothed estimates
 * x_{k|N}, P_{k|N} for every frame k, where N is the last frame.
 *
 * The backward correction exploits the well-known RTS equations:
 *
 *   G_k  = D_k  *  P_{k+1|k}^{-1}
 *   x_{k|N} = x_{k|k}  ⊕  G_k * ( x_{k+1|N} ⊖ x_{k+1|k} )
 *   P_{k|N} = P_{k|k}  +  G_k * ( P_{k+1|N} - P_{k+1|k} ) * G_k^T
 *
 * Only the diagonal of each P_{k|N} is returned; the backward recursion itself
 * carries the full matrix of the following frame.
 *
 * where ⊕ and ⊖ are manifold-aware retraction/log-map operations on the
 * pose manifold SO(3)^m × R^n.
 *
 * The recursion itself is linear and knows nothing about joint limits, so it
 * can move a joint beyond them even though every filtered state respects them:
 * corrections from later frames are carried backwards, through correlated
 * neighbouring joints in particular. SmootherLimits selects whether each
 * smoothed state is brought back inside the limits before the sweep continues
 * to the previous frame.
 *
 * The cross-covariance D_k is computed from sigma points during the UKF
 * predict step (sigma-point formulation, no linearisation required).
 */

#pragma once

#include <Eigen/Core>

#include "posetrak/core/skeleton_layout.hpp"
#include "posetrak/core/state.hpp"
#include <cmath>
#include <memory>
#include <vector>

namespace posetrak {

/// @brief Per-frame data accumulated during the forward UKF pass.
///
/// Stored for every frame the filter predicted, so the RTS backward sweep can
/// compute smoothed estimates without re-running the forward filter. A frame
/// that was predicted but could not be updated (no usable observations) is kept
/// too, with its prediction as its posterior and tracked = false: the filter's
/// state continues through it, so dropping it would pair each later frame's
/// transition (cross-covariance and prior) with the wrong earlier frame.
struct FrameSmootherData {
    double timestamp;  ///< Frame timestamp (seconds)

    State posterior_state;          ///< Filtered posterior  x_{k|k}
    Eigen::MatrixXd posterior_cov;  ///< Filtered posterior  P_{k|k}

    State prior_state;          ///< Predicted prior     x_{k|k-1}  (before update)
    Eigen::MatrixXd prior_cov;  ///< Predicted prior     P_{k|k-1}  (before update)

    /// D_{k-1}: sigma-point cross-covariance of the posterior x_{k-1|k-1}
    /// with the prior x_{k|k-1}.  Shape: error_dim × error_dim.
    /// Computed by UKF::predict() when it spans step k-1 → k.
    Eigen::MatrixXd cross_cov;

    /// False for a predicted-only frame (see above); such frames are smoothed but
    /// are not written out as results.
    bool tracked = true;
};

/// @brief Smoothed state estimate for a single frame.
///
/// Only the diagonal of the smoothed covariance is kept: it is all the result
/// writer and the hierarchical child stages read, and the full matrix would
/// cost one more error_dim x error_dim block per frame on top of the forward
/// cache while the backward sweep runs.
struct SmoothedFrame {
    double timestamp;
    State state;
    Eigen::VectorXd covariance_diag;  ///< diag(P_{k|N}); empty when unavailable
    bool tracked = true;              ///< Copied from FrameSmootherData::tracked.
};

/// @brief Tracker step (>= 1) a smoothed frame belongs to, from its timestamp, or
/// -1 for the warm-up frame (stamped start_time + dt / 2). Step s is stamped
/// start_time + s * dt.
/// Derived from the timestamp, not from the frame's position in the smoothed
/// list, because steps without a frame (no observations at all) leave no entry.
inline int smoothed_step(double timestamp, double start_time, double dt) {
    double const position = (timestamp - start_time) / dt;
    long const step = std::lround(position);
    // The warm-up frame is stamped half a step after the start; it belongs to no step.
    if (std::abs(position - static_cast<double>(step)) > 0.25)
        return -1;
    return step >= 1 ? static_cast<int>(step) : -1;
}

/// @brief What the backward sweep does with a smoothed state beyond a joint limit.
enum class SmootherLimits {
    Off,    ///< Nothing; limits are not applied.
    Clamp,  ///< Each angle beyond a limit is set to the limit; other angles are not moved.
    /// The state closest to the smoothed estimate, in the metric of its covariance,
    /// that respects the limits: correlated joints take up part of the correction.
    Project,
};

/// @brief Rauch-Tung-Striebel fixed-interval smoother.
///
/// Stateless: all per-sequence state lives in the FrameSmootherData vector
/// passed to smooth().  Create once, call smooth() arbitrarily many times.
class RTSSmoother {
   public:
    explicit RTSSmoother(std::shared_ptr<const SkeletonLayout> layout);

    /// @brief Run the RTS backward pass.
    ///
    /// @param data  Forward-pass data in *chronological* order (frame 0 … N).
    ///              Requires at least one frame; single-frame input is returned
    ///              unchanged (smoother trivially equals the filter).
    /// @param limits Joint-limit handling. With Clamp or Project every returned angle
    ///              is inside its limits and earlier frames are smoothed from the
    ///              limited state. The velocity of a clamped angle is set to zero;
    ///              Project clamps only what its iteration leaves outside, and
    ///              otherwise moves velocities with their correlation to the angles.
    ///              The returned covariance does not account for the limits.
    /// @return      Smoothed frames in *chronological* order (frame 0 … N).
    std::vector<SmoothedFrame> smooth(std::vector<FrameSmootherData> const& data,
                                      SmootherLimits limits = SmootherLimits::Off) const;

   private:
    /// One joint angle (displacement for a prismatic joint) that has a limit.
    struct LimitedAngle {
        int angle;     ///< Index in State::joint_angles()
        int column;    ///< Error-state column; first of three for a rotation vector
        int axis;      ///< Component of the rotation vector; -1 for a plain angle
        double lower;  ///< rad, or m for a prismatic joint
        double upper;  ///< rad, or m for a prismatic joint
    };

    /// Apply the selected limit handling to a smoothed state with covariance cov.
    void apply_limits(State& state, Eigen::MatrixXd const& cov, SmootherLimits limits) const;

    /// SmootherLimits::Project, up to the final clamp that removes the residual.
    State project_to_limits(State const& state, Eigen::MatrixXd const& cov) const;

    /// Manifold-aware log-map: returns tangent-space error vector e such that
    ///   a = b ⊕ e   (in error-state coordinates used by the UKF).
    Eigen::VectorXd state_error(State const& a, State const& b) const;

    /// Manifold-aware retraction: returns new_state = nominal ⊕ error.
    State state_retract(State const& nominal, Eigen::VectorXd const& error) const;

    std::shared_ptr<const SkeletonLayout> layout_;
    int error_dim_;  ///< Cached from layout (error_state_dim())
    std::vector<LimitedAngle> limited_;
};

}  // namespace posetrak
