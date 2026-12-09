// SPDX-FileCopyrightText: 2026 Harri Kaimio
//
// SPDX-License-Identifier: Apache-2.0

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "posetrak/core/skeleton_layout.hpp"
#include "posetrak/filters/rts_smoother.hpp"
#include <memory>

using namespace posetrak;

namespace {

Skeleton make_arm_skeleton() {
    Skeleton skel;
    uint32_t root = skel.add_joint("root", std::nullopt, JointType::REVOLUTE,
                                   Eigen::Vector3d::Zero(), "", Eigen::Vector3d::Zero());
    skel.add_joint("forearm", root, JointType::REVOLUTE, Eigen::Vector3d(0.5, 0.0, 0.0), "",
                   Eigen::Vector3d::Zero());
    return skel;
}

}  // namespace

// With P_{k|k} = 0.1 I, P_{k+1|k} = 0.2 I and D = 0.05 I the gain is 0.25 I, and the smoothed
// covariance of frame k depends on that of frame k+1 through G (P_{k+1|N} - P_{k+1|k}) G^T:
// 0.1 for the last frame, then 0.1 + 0.0625 (0.1 - 0.2) = 0.09375, then
// 0.1 + 0.0625 (0.09375 - 0.2) = 0.0933594. The smoother returns the diagonals only.
TEST_CASE("RTSSmoother returns the diagonal of the recursively smoothed covariance",
          "[rts_smoother]") {
    auto layout =
        SkeletonLayout::from_full_skeleton(std::make_shared<const Skeleton>(make_arm_skeleton()));
    int const e = layout->error_state_dim();
    int const n = layout->total_storage_dof_count();
    State state(Eigen::Vector3d::Zero(), Eigen::Quaterniond::Identity(), Eigen::VectorXd::Zero(n),
                Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero(), Eigen::VectorXd::Zero(n));

    std::vector<FrameSmootherData> data;
    for (int k = 0; k < 3; ++k) {
        data.push_back({k / 120.0, state, Eigen::MatrixXd::Identity(e, e) * 0.1, state,
                        Eigen::MatrixXd::Identity(e, e) * 0.2,
                        Eigen::MatrixXd::Identity(e, e) * 0.05, true});
    }

    auto smoothed = RTSSmoother(layout).smooth(data);

    REQUIRE(smoothed.size() == 3);
    REQUIRE(smoothed[2].covariance_diag.size() == e);
    CHECK(smoothed[2].covariance_diag(0) == Catch::Approx(0.1));
    CHECK(smoothed[1].covariance_diag(0) == Catch::Approx(0.09375));
    CHECK(smoothed[0].covariance_diag(0) == Catch::Approx(0.0933594).epsilon(1e-6));
}

// Two ball joints whose x rotations are correlated: the later frame puts joint a beyond its
// limit. Without limit handling the smoothed state follows it. Clamping moves only the
// offending angle; projection also moves the correlated one, by cov_ba / cov_aa of the
// correction.
TEST_CASE("RTSSmoother joint-limit handling keeps smoothed angles inside the limits",
          "[rts_smoother]") {
    Skeleton skel;
    uint32_t const root = skel.add_joint("root", std::nullopt, JointType::FIXED,
                                         Eigen::Vector3d::Zero(), "", Eigen::Vector3d::Zero());
    uint32_t const a = skel.add_joint("a", root, JointType::SPHERICAL,
                                      Eigen::Vector3d(0.1, 0.0, 0.0), "", Eigen::Vector3d::Zero());
    uint32_t const b = skel.add_joint("b", a, JointType::SPHERICAL, Eigen::Vector3d(0.5, 0.0, 0.0),
                                      "", Eigen::Vector3d::Zero());
    std::array<Eigen::Vector2d, 3> limits;
    limits.fill(Eigen::Vector2d(-0.2, 0.2));
    skel.set_joint_limits(a, limits, 3);
    skel.set_joint_limits(b, limits, 3);
    auto layout = SkeletonLayout::from_full_skeleton(std::make_shared<const Skeleton>(skel));
    int const e = layout->error_state_dim();
    int const n = layout->total_storage_dof_count();
    int const root_n = layout->root_error_dof_count();
    REQUIRE(layout->get_joint("a") != nullptr);
    REQUIRE(layout->get_joint("b") != nullptr);
    JointDesc const& joint_a = *layout->get_joint("a");
    JointDesc const& joint_b = *layout->get_joint("b");
    int const a_col = root_n + static_cast<int>(joint_a.error_index);
    int const b_col = root_n + static_cast<int>(joint_b.error_index);

    State prior(Eigen::Vector3d::Zero(), Eigen::Quaterniond::Identity(), Eigen::VectorXd::Zero(n),
                Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero(), Eigen::VectorXd::Zero(n));
    Eigen::VectorXd angles = Eigen::VectorXd::Zero(n);
    angles(joint_a.state_index) = 0.5;
    State last = prior;
    last.set_joint_angles(angles);

    Eigen::MatrixXd cov = Eigen::MatrixXd::Identity(e, e) * 0.1;
    cov(a_col, b_col) = cov(b_col, a_col) = 0.05;
    // Identity gain: the first frame receives the whole difference of the second.
    std::vector<FrameSmootherData> const data = {
        {0.0, prior, cov, prior, cov, Eigen::MatrixXd::Zero(e, e), true},
        {1.0 / 120.0, last, cov, prior, cov, cov, true}};

    RTSSmoother const smoother(layout);
    auto const off = smoother.smooth(data);
    auto const clamp = smoother.smooth(data, SmootherLimits::Clamp);
    auto const project = smoother.smooth(data, SmootherLimits::Project);

    CHECK(off[0].state.joint_angles()(joint_a.state_index) == Catch::Approx(0.5));
    for (int k = 0; k < 2; ++k) {
        CHECK(clamp[k].state.joint_angles()(joint_a.state_index) == Catch::Approx(0.2));
        CHECK(project[k].state.joint_angles()(joint_a.state_index) == Catch::Approx(0.2));
    }
    CHECK(clamp[1].state.joint_angles()(joint_b.state_index) == Catch::Approx(0.0));
    CHECK(project[1].state.joint_angles()(joint_b.state_index) == Catch::Approx(-0.15));
}
