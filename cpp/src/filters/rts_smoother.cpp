// SPDX-FileCopyrightText: 2026 Harri Kaimio
//
// SPDX-License-Identifier: Apache-2.0

/**
 * @file rts_smoother.cpp
 * @brief Rauch-Tung-Striebel fixed-interval smoother implementation.
 */

#include "posetrak/filters/rts_smoother.hpp"

#include <Eigen/Dense>

#include "posetrak/core/skeleton_layout.hpp"
#include "posetrak/core/state.hpp"
#include <algorithm>
#include <stdexcept>
#include <utility>

namespace posetrak {

namespace {

/// Excess (rad) over a limit that the projection leaves to the final clamp.
constexpr double kLimitTolerance = 1e-3;
constexpr int kMaxProjectionIterations = 8;

/// d(rotation vector) / d(body-frame rotation error) at rotation vector v: the inverse
/// right Jacobian of SO(3).
Eigen::Matrix3d rotation_vector_jacobian(Eigen::Vector3d const& v) {
    double const angle = v.norm();
    double const c = angle < 1e-4
                         ? 1.0 / 12.0
                         : 1.0 / (angle * angle) - 1.0 / (2.0 * angle * std::tan(angle / 2.0));
    Eigen::Matrix3d k;
    k << 0.0, -v.z(), v.y(), v.z(), 0.0, -v.x(), -v.y(), v.x(), 0.0;
    return Eigen::Matrix3d::Identity() + 0.5 * k + c * k * k;
}

}  // namespace

// ─── Construction ────────────────────────────────────────────────────────────

RTSSmoother::RTSSmoother(std::shared_ptr<const SkeletonLayout> layout)
    : layout_(std::move(layout)), error_dim_(layout_->error_state_dim()) {
    int const root_n = layout_->root_error_dof_count();
    for (JointDesc const& j : layout_->joints()) {
        int const si = j.state_index;
        int const column = root_n + j.error_index;
        int const limit_count = static_cast<int>(j.limit_count);
        if (j.type == JointType::SPHERICAL) {
            bool const rotation = j.active_dof_count == 3;
            int partial = 0;
            for (int axis = 0; axis < 3; ++axis) {
                if (!j.active_dof_mask[axis])
                    continue;
                if (axis < limit_count) {
                    limited_.push_back({si + axis, rotation ? column : column + partial,
                                        rotation ? axis : -1, j.limits[axis].x(),
                                        j.limits[axis].y()});
                }
                ++partial;
            }
        } else if ((j.type == JointType::REVOLUTE ||
                    (j.type == JointType::PRISMATIC && !j.is_scale_follower)) &&
                   limit_count > 0) {
            limited_.push_back({si, column, -1, j.limits[0].x(), j.limits[0].y()});
        }
    }
}

// ─── Joint limits ─────────────────────────────────────────────────────────────

State RTSSmoother::project_to_limits(State const& state, Eigen::MatrixXd const& cov) const {
    // Angles held at a limit: index into limited_, and whether it is the upper limit.
    std::vector<std::pair<size_t, bool>> held;
    State projected = state;

    // A rotation vector is not linear in the error state, and correcting one joint can push
    // a correlated one beyond its limit, hence the iteration.
    for (int iteration = 0; iteration < kMaxProjectionIterations; ++iteration) {
        bool added = false;
        bool met = true;
        for (size_t i = 0; i < limited_.size(); ++i) {
            LimitedAngle const& l = limited_[i];
            double const a = projected.joint_angles()(l.angle);
            auto const it =
                std::find_if(held.begin(), held.end(), [i](auto const& h) { return h.first == i; });
            if (it != held.end()) {
                met = met && std::abs(a - (it->second ? l.upper : l.lower)) <= kLimitTolerance;
            } else if (a > l.upper + kLimitTolerance || a < l.lower - kLimitTolerance) {
                held.emplace_back(i, a > l.upper);
                added = true;
            }
        }
        if (held.empty() || (!added && met))
            break;

        while (!held.empty()) {
            int const m = static_cast<int>(held.size());
            Eigen::MatrixXd h = Eigen::MatrixXd::Zero(m, error_dim_);
            Eigen::VectorXd residual(m);
            for (int row = 0; row < m; ++row) {
                auto const [index, upper] = held[row];
                LimitedAngle const& l = limited_[index];
                if (l.axis < 0) {
                    h(row, l.column) = 1.0;
                } else {
                    Eigen::Vector3d const v = projected.joint_angles().segment<3>(l.angle - l.axis);
                    h.block<1, 3>(row, l.column) = rotation_vector_jacobian(v).row(l.axis);
                }
                residual(row) = projected.joint_angles()(l.angle) - (upper ? l.upper : l.lower);
            }
            // The correction starts from the unprojected state; h is taken at the current
            // iterate.
            residual += h * state_error(state, projected);

            Eigen::MatrixXd const ph = cov * h.transpose();
            Eigen::MatrixXd s = h * ph;
            s.diagonal().array() += 1e-9;  // held angles can be almost fully correlated
            Eigen::VectorXd const lambda = s.ldlt().solve(residual);

            // A negative multiplier on an upper limit (positive on a lower one) means the
            // limit would keep the angle from moving inside: release it.
            std::vector<std::pair<size_t, bool>> kept;
            for (int row = 0; row < m; ++row) {
                if ((lambda(row) < 0.0) != held[row].second)
                    kept.push_back(held[row]);
            }
            if (static_cast<int>(kept.size()) == m) {
                projected = state_retract(state, -ph * lambda);
                break;
            }
            held = std::move(kept);
        }
    }
    return projected;
}

void RTSSmoother::apply_limits(State& state, Eigen::MatrixXd const& cov,
                               SmootherLimits limits) const {
    if (limits == SmootherLimits::Off)
        return;
    if (limits == SmootherLimits::Project)
        state = project_to_limits(state, cov);

    Eigen::VectorXd angles = state.joint_angles();
    Eigen::VectorXd velocities = state.joint_velocities();
    for (LimitedAngle const& l : limited_) {
        double const clamped = std::clamp(angles(l.angle), l.lower, l.upper);
        if (clamped != angles(l.angle)) {
            angles(l.angle) = clamped;
            velocities(l.angle) = 0.0;
        }
    }
    state.set_joint_angles(angles);
    state.set_joint_velocities(velocities);
}

// ─── Manifold arithmetic ──────────────────────────────────────────────────────
//
// These mirror UnscentedKalmanFilter::compute_state_error and
// SigmaPointGenerator::apply_error_to_state, but are self-contained so that
// the RTS smoother has no dependency on those classes.

Eigen::VectorXd RTSSmoother::state_error(State const& a, State const& b) const {
    int const root_n = layout_->root_error_dof_count();  // 6 or 0
    int const jac = layout_->joint_active_dof_count();
    int const active_dof = root_n + jac;

    Eigen::VectorXd err = Eigen::VectorXd::Zero(error_dim_);

    if (root_n > 0) {
        // Position error (Euclidean)
        err.segment<3>(0) = a.root_position() - b.root_position();

        // Orientation error (tangent space / axis-angle)
        Eigen::Quaterniond const q_diff = b.root_orientation().conjugate() * a.root_orientation();
        double const angle = 2.0 * std::atan2(q_diff.vec().norm(), q_diff.w());
        if (angle > 1e-8) {
            err.segment<3>(3) = angle * q_diff.vec().normalized();
        }

        // Velocity errors (Euclidean)
        err.segment<3>(active_dof) = a.root_velocity() - b.root_velocity();
        err.segment<3>(active_dof + 3) = a.root_angular_velocity() - b.root_angular_velocity();
    }

    for (JointDesc const& j : layout_->joints()) {
        int const si = j.state_index;
        int const pos_base = root_n + j.error_index;
        int const vel_base = active_dof + root_n + j.error_index;

        if (j.type == JointType::REVOLUTE || j.type == JointType::PRISMATIC) {
            err(pos_base) = a.joint_angles()(si) - b.joint_angles()(si);
            err(vel_base) = a.joint_velocities()(si) - b.joint_velocities()(si);

        } else if (j.type == JointType::SPHERICAL) {
            if (j.active_dof_count == 3) {
                Eigen::Vector3d const aa_b = b.joint_angles().segment<3>(si);
                Eigen::Vector3d const aa_a = a.joint_angles().segment<3>(si);
                Eigen::Matrix3d const R_b =
                    State::axis_angle_to_quaternion(aa_b).toRotationMatrix();
                Eigen::Matrix3d const R_a =
                    State::axis_angle_to_quaternion(aa_a).toRotationMatrix();
                Eigen::Matrix3d const R_rel = R_b.transpose() * R_a;
                Eigen::Quaterniond const q_rel(R_rel);
                err.segment<3>(pos_base) = State::quaternion_to_axis_angle(q_rel);
                err.segment<3>(vel_base) =
                    a.joint_velocities().segment<3>(si) - b.joint_velocities().segment<3>(si);
            } else {
                int partial = 0;
                for (int axis = 0; axis < 3; ++axis) {
                    if (j.active_dof_mask[axis]) {
                        err(pos_base + partial) =
                            a.joint_angles()(si + axis) - b.joint_angles()(si + axis);
                        err(vel_base + partial) =
                            a.joint_velocities()(si + axis) - b.joint_velocities()(si + axis);
                        partial++;
                    }
                }
            }
        }
    }

    return err;
}

State RTSSmoother::state_retract(State const& nominal, Eigen::VectorXd const& error) const {
    int const root_n = layout_->root_error_dof_count();
    int const jac = layout_->joint_active_dof_count();
    int const active_dof = root_n + jac;

    State result = nominal;

    if (root_n > 0) {
        result.set_root_position(nominal.root_position() + error.segment<3>(0));

        Eigen::Quaterniond const q_err = State::axis_angle_to_quaternion(error.segment<3>(3));
        result.set_root_orientation((nominal.root_orientation() * q_err).normalized());

        result.set_root_velocity(nominal.root_velocity() + error.segment<3>(active_dof));
        result.set_root_angular_velocity(nominal.root_angular_velocity() +
                                         error.segment<3>(active_dof + 3));
    }

    Eigen::VectorXd new_angles = nominal.joint_angles();
    Eigen::VectorXd new_vels = nominal.joint_velocities();

    for (JointDesc const& j : layout_->joints()) {
        int const si = j.state_index;
        int const pos_base = root_n + j.error_index;
        int const vel_base = active_dof + root_n + j.error_index;

        if (j.type == JointType::REVOLUTE || j.type == JointType::PRISMATIC) {
            new_angles(si) += error(pos_base);
            new_vels(si) += error(vel_base);

        } else if (j.type == JointType::SPHERICAL) {
            if (j.active_dof_count == 3) {
                Eigen::Vector3d const aa_nom = nominal.joint_angles().segment<3>(si);
                Eigen::Matrix3d const R_nom =
                    State::axis_angle_to_quaternion(aa_nom).toRotationMatrix();
                Eigen::Matrix3d const R_err =
                    State::axis_angle_to_quaternion(error.segment<3>(pos_base)).toRotationMatrix();
                Eigen::Quaterniond const q_new(R_nom * R_err);
                new_angles.segment<3>(si) = State::quaternion_to_axis_angle(q_new);
                new_vels.segment<3>(si) += error.segment<3>(vel_base);
            } else {
                int partial = 0;
                for (int axis = 0; axis < 3; ++axis) {
                    if (j.active_dof_mask[axis]) {
                        new_angles(si + axis) += error(pos_base + partial);
                        new_vels(si + axis) += error(vel_base + partial);
                        partial++;
                    }
                }
            }
        }
    }

    result.set_joint_angles(new_angles);
    result.set_joint_velocities(new_vels);
    return result;
}

// ─── Backward sweep ───────────────────────────────────────────────────────────

std::vector<SmoothedFrame> RTSSmoother::smooth(std::vector<FrameSmootherData> const& data,
                                               SmootherLimits limits) const {
    if (data.empty()) {
        throw std::invalid_argument("RTSSmoother::smooth(): data vector is empty");
    }

    int const N = static_cast<int>(data.size());

    // Pre-fill result with the filtered posteriors: this gives every entry a
    // valid State (no default constructor) and is already correct for the last
    // frame (and for any single-frame sequence).
    std::vector<SmoothedFrame> result;
    result.reserve(N);
    for (int k = 0; k < N; ++k) {
        result.push_back({data[k].timestamp, data[k].posterior_state,
                          data[k].posterior_cov.diagonal(), data[k].tracked});
    }

    // Full smoothed covariance of frame k+1, carried through the sweep (the last frame's
    // smoothed covariance is its filtered posterior).
    Eigen::MatrixXd next_cov = data[N - 1].posterior_cov;
    apply_limits(result[N - 1].state, next_cov, limits);

    // Backward sweep: k = N-2 down to 0.
    // For step k, the RTS gain uses cross-cov and prior from frame k+1
    // (they describe the transition k → k+1).
    for (int k = N - 2; k >= 0; --k) {
        FrameSmootherData const& fwd_next = data[k + 1];  // transition k → k+1
        SmoothedFrame const& sm_next = result[k + 1];     // smoothed estimate at k+1

        // G_k = D_k * P_{k+1|k}^{-1}
        // Use LDLT (symmetric positive-definite) for stability.
        Eigen::MatrixXd const G =
            fwd_next.cross_cov *
            fwd_next.prior_cov.ldlt().solve(Eigen::MatrixXd::Identity(error_dim_, error_dim_));

        // Tangent-space difference: x_{k+1|N} ⊖ x_{k+1|k}
        Eigen::VectorXd const delta = state_error(sm_next.state, fwd_next.prior_state);

        // Smoothed state: x_{k|N} = x_{k|k} ⊕ G * delta
        result[k].timestamp = data[k].timestamp;
        result[k].state = state_retract(data[k].posterior_state, G * delta);

        // Smoothed covariance: P_{k|N} = P_{k|k} + G*(P_{k+1|N} - P_{k+1|k})*G^T
        Eigen::MatrixXd const cov_diff = next_cov - fwd_next.prior_cov;
        next_cov = data[k].posterior_cov + G * cov_diff * G.transpose();
        result[k].covariance_diag = next_cov.diagonal();
        apply_limits(result[k].state, next_cov, limits);
    }

    return result;
}

}  // namespace posetrak
