// SPDX-FileCopyrightText: 2026 Harri Kaimio
//
// SPDX-License-Identifier: Apache-2.0

/**
 * Tests for the shared dot-assignment phase (see
 * docs/roadmap/features/marker-based-mocap/dot-assignment-architecture-design.md
 * §5.2/§7.1) -- resolve_dot_assignment() (the pure core, tested here against
 * fabricated predictions/candidates, no Tracker involved) and
 * resolve_shared_dot_assignment() (the thin Tracker-calling wrapper, tested
 * against a real rigid-body Tracker fixture).
 *
 * The double-claim scenario is the whole reason this phase exists as a
 * shared, joint resolution rather than one independent solve per subject
 * (design doc §5.3) -- the two ambiguous-candidate test cases below are what
 * actually exercise that, not the straightforward single-subject cases.
 */
#include <posetrak/core/skeleton.hpp>
#include <posetrak/tracking/dot_assignment.hpp>
#include <posetrak/tracking/tracker.hpp>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <map>
#include <set>
#include <tuple>

using namespace posetrak;

namespace {

UnlabeledCandidate make_candidate(int camera_id, double px, double py) {
    UnlabeledCandidate c;
    c.camera_id = camera_id;
    c.frame_idx = 0;
    c.timestamp = 0.0;
    c.position = Eigen::Vector2d(px, py);
    c.position_distorted = c.position;
    c.confidence = 1.0;
    c.area = 10.0;
    c.compactness = 0.9;
    c.major_axis = 3.6;  // a round dot (major == minor) -- no noise-std-override kicks in
    c.minor_axis = 3.6;
    return c;
}

/// A streak candidate: major_axis - minor_axis = elongation, with a
/// (possibly not yet sign-resolved) axis direction.
UnlabeledCandidate make_streak_candidate(int camera_id, double px, double py, double elongation,
                                         double dir_x, double dir_y) {
    UnlabeledCandidate c = make_candidate(camera_id, px, py);
    c.minor_axis = 3.6;
    c.major_axis = c.minor_axis + elongation;
    c.dir_x = dir_x;
    c.dir_y = dir_y;
    return c;
}

/// Isotropic covariance MarkerPrediction -- diag(std^2, std^2) -- enough for
/// every test here, which only cares about which candidate a prediction is
/// closest to, not a real projected-uncertainty shape.
MarkerPrediction make_prediction(double px, double py, double std = 2.0) {
    MarkerPrediction p;
    p.position = Eigen::Vector2d(px, py);
    p.covariance = Eigen::Matrix2d::Identity() * (std * std);
    return p;
}

constexpr double kGate = 9.21;  // chi-squared 99% for 2-DOF, matches the real config default

DotAssignmentContext make_context(int frame_idx = 0, double timestamp = 0.0) {
    DotAssignmentContext context;
    context.gate_mahalanobis = kGate;
    context.frame_idx = frame_idx;
    context.timestamp = timestamp;
    return context;
}

}  // namespace

TEST_CASE("resolve_dot_assignment: single subject, single candidate, clean match",
          "[dot_assignment]") {
    SubjectDotPredictions subject;
    subject.subject_id = 0;
    subject.predictions_by_camera[0][7] = make_prediction(100.0, 200.0);

    std::unordered_map<int, std::vector<UnlabeledCandidate>> candidates;
    candidates[0] = {make_candidate(0, 100.5, 200.5)};

    auto result = resolve_dot_assignment({subject}, candidates, make_context(/*frame_idx=*/3, 1.5));

    REQUIRE(result.count(0) == 1);
    REQUIRE(result.at(0).resolved.size() == 1);
    Observation const& obs = result.at(0).resolved[0];
    REQUIRE(obs.camera_id == 0);
    REQUIRE(obs.marker_id == 7);
    REQUIRE(obs.frame_idx == 3);
    REQUIRE(obs.timestamp == Catch::Approx(1.5));
    REQUIRE(obs.position.isApprox(Eigen::Vector2d(100.5, 200.5)));
    REQUIRE(obs.crop_scale == Catch::Approx(0.0));
}

TEST_CASE("resolve_dot_assignment: candidate beyond the gate resolves to nothing",
          "[dot_assignment]") {
    SubjectDotPredictions subject;
    subject.subject_id = 0;
    subject.predictions_by_camera[0][7] = make_prediction(100.0, 200.0, /*std=*/1.0);

    std::unordered_map<int, std::vector<UnlabeledCandidate>> candidates;
    candidates[0] = {make_candidate(0, 500.0, 500.0)};  // far outside 1px std

    auto result = resolve_dot_assignment({subject}, candidates, make_context());

    REQUIRE(result.count(0) == 0);
}

TEST_CASE("resolve_dot_assignment uses the assignment frame timestamp", "[dot_assignment]") {
    SubjectDotPredictions subject;
    subject.subject_id = 0;
    subject.predictions_by_camera[0][7] = make_prediction(100.0, 200.0);
    auto candidate = make_candidate(0, 100.5, 200.5);
    candidate.timestamp = 1.4992;
    std::unordered_map<int, std::vector<UnlabeledCandidate>> candidates;
    candidates[0] = {candidate};
    auto result = resolve_dot_assignment({subject}, candidates, make_context(3, 1.5));
    REQUIRE(result.at(0).resolved[0].timestamp == Catch::Approx(1.5));
}

// ---------------------------------------------------------------------------
// Tracklet gate relaxation -- see dot_assignment.hpp's own doc comment on
// resolve_dot_assignment()'s dot_tracklet_gate_multiplier/prev_tracklet_ids
// parameters. Real data motivated it: only ~4-6% of raw candidates survive
// this gate during a fast swing, unmodified.
// ---------------------------------------------------------------------------

TEST_CASE(
    "resolve_dot_assignment: a same-tracklet candidate beyond the plain gate is still accepted",
    "[dot_assignment]") {
    SubjectDotPredictions subject;
    subject.subject_id = 0;
    subject.predictions_by_camera[0][7] = make_prediction(100.0, 200.0, /*std=*/1.0);

    // diff=(0,3.5), mahal_sq = 3.5^2 / 1.0^2 = 12.25 -- beyond kGate=9.21 unmodified.
    UnlabeledCandidate cand = make_candidate(0, 100.0, 203.5);
    cand.tracklet_id = 42;
    std::unordered_map<int, std::vector<UnlabeledCandidate>> candidates;
    candidates[0] = {cand};

    PrevDotTrackletIds prev_tracklet_ids;
    prev_tracklet_ids[0][0][7] = 42;  // same tracklet resolved into this slot last frame

    auto context = make_context();
    context.dot_tracklet_gate_multiplier = 2.0;
    context.prev_tracklet_ids = prev_tracklet_ids;
    auto result = resolve_dot_assignment({subject}, candidates, context);

    REQUIRE(result.count(0) == 1);
    REQUIRE(result.at(0).resolved.size() == 1);
    REQUIRE(result.at(0).resolved[0].tracklet_id == 42);
}

TEST_CASE(
    "resolve_dot_assignment: a different-tracklet candidate beyond the plain gate is still "
    "rejected",
    "[dot_assignment]") {
    SubjectDotPredictions subject;
    subject.subject_id = 0;
    subject.predictions_by_camera[0][7] = make_prediction(100.0, 200.0, /*std=*/1.0);

    UnlabeledCandidate cand = make_candidate(0, 100.0, 203.5);  // same mahal_sq=12.25 as above
    cand.tracklet_id = 99;  // does NOT match what resolved into this slot last frame
    std::unordered_map<int, std::vector<UnlabeledCandidate>> candidates;
    candidates[0] = {cand};

    PrevDotTrackletIds prev_tracklet_ids;
    prev_tracklet_ids[0][0][7] = 42;

    auto context = make_context();
    context.dot_tracklet_gate_multiplier = 2.0;
    context.prev_tracklet_ids = prev_tracklet_ids;
    auto result = resolve_dot_assignment({subject}, candidates, context);

    REQUIRE(result.count(0) == 0);
}

TEST_CASE(
    "resolve_dot_assignment: tracklet relaxation is a no-op when the multiplier is left at 1.0",
    "[dot_assignment]") {
    SubjectDotPredictions subject;
    subject.subject_id = 0;
    subject.predictions_by_camera[0][7] = make_prediction(100.0, 200.0, /*std=*/1.0);

    UnlabeledCandidate cand = make_candidate(0, 100.0, 203.5);
    cand.tracklet_id = 42;
    std::unordered_map<int, std::vector<UnlabeledCandidate>> candidates;
    candidates[0] = {cand};

    PrevDotTrackletIds prev_tracklet_ids;
    prev_tracklet_ids[0][0][7] = 42;  // a real match, but the multiplier default (1.0) should
                                      // still leave this pairing beyond the gate

    auto result = resolve_dot_assignment({subject}, candidates, make_context());

    REQUIRE(result.count(0) == 0);
}

TEST_CASE("resolve_dot_assignment: a resolved Observation carries its candidate's tracklet_id",
          "[dot_assignment]") {
    SubjectDotPredictions subject;
    subject.subject_id = 0;
    subject.predictions_by_camera[0][7] = make_prediction(100.0, 200.0);

    UnlabeledCandidate cand = make_candidate(0, 100.5, 200.5);
    cand.tracklet_id = 7;
    std::unordered_map<int, std::vector<UnlabeledCandidate>> candidates;
    candidates[0] = {cand};

    auto result = resolve_dot_assignment({subject}, candidates, make_context());

    REQUIRE(result.at(0).resolved[0].tracklet_id == 7);
}

TEST_CASE("resolve_dot_assignment: a clearly-closer subject wins, the other gets nothing",
          "[dot_assignment]") {
    // Two subjects' dot slots predict to distinct positions; one candidate
    // sits right on top of subject A's prediction and far from B's -- not
    // actually ambiguous, just two subjects in the same solve.
    SubjectDotPredictions a;
    a.subject_id = 0;
    a.predictions_by_camera[0][1] = make_prediction(100.0, 100.0);

    SubjectDotPredictions b;
    b.subject_id = 1;
    b.predictions_by_camera[0][1] = make_prediction(300.0, 300.0);

    std::unordered_map<int, std::vector<UnlabeledCandidate>> candidates;
    candidates[0] = {make_candidate(0, 100.2, 100.1)};

    auto result = resolve_dot_assignment({a, b}, candidates, make_context());

    REQUIRE(result.count(0) == 1);
    REQUIRE(result.at(0).resolved.size() == 1);
    REQUIRE(result.count(1) == 0);
}

TEST_CASE(
    "resolve_dot_assignment: the actual double-claim scenario -- an ambiguous "
    "candidate goes to exactly one subject, never both",
    "[dot_assignment]") {
    // Two subjects' predictions are both close to the one available
    // candidate (within gate of both) -- a naive per-subject solve would let
    // both claim it independently. The joint solve must produce exactly one
    // resolved Observation total, not two.
    SubjectDotPredictions a;
    a.subject_id = 0;
    a.predictions_by_camera[0][1] = make_prediction(100.0, 100.0, /*std=*/5.0);

    SubjectDotPredictions b;
    b.subject_id = 1;
    b.predictions_by_camera[0][1] = make_prediction(103.0, 100.0, /*std=*/5.0);

    std::unordered_map<int, std::vector<UnlabeledCandidate>> candidates;
    candidates[0] = {make_candidate(0, 101.5, 100.0)};  // roughly equidistant from both

    auto result = resolve_dot_assignment({a, b}, candidates, make_context());

    int total_resolved = 0;
    for (auto const& [subject_id, assignment] : result) {
        total_resolved += static_cast<int>(assignment.resolved.size());
    }
    REQUIRE(total_resolved == 1);  // never both -- the whole point of this phase existing
}

TEST_CASE(
    "resolve_dot_assignment: genuinely equidistant candidate -- the loser gets "
    "no Observation, not a forced pairing",
    "[dot_assignment]") {
    // Exactly equidistant (same std, mirrored positions): whichever subject
    // the solver picks, the other must end up with nothing for this camera --
    // never a second, worse-fit Observation manufactured to avoid "wasting"
    // the candidate.
    SubjectDotPredictions a;
    a.subject_id = 0;
    a.predictions_by_camera[0][1] = make_prediction(99.0, 100.0);

    SubjectDotPredictions b;
    b.subject_id = 1;
    b.predictions_by_camera[0][1] = make_prediction(101.0, 100.0);

    std::unordered_map<int, std::vector<UnlabeledCandidate>> candidates;
    candidates[0] = {make_candidate(0, 100.0, 100.0)};  // exactly midway

    auto result = resolve_dot_assignment({a, b}, candidates, make_context());

    bool a_won = result.count(0) == 1 && !result.at(0).resolved.empty();
    bool b_won = result.count(1) == 1 && !result.at(1).resolved.empty();
    REQUIRE(a_won != b_won);  // exactly one, via logical XOR
}

TEST_CASE("resolve_dot_assignment: two markers, one candidate each, no cross-assignment",
          "[dot_assignment]") {
    SubjectDotPredictions subject;
    subject.subject_id = 0;
    subject.predictions_by_camera[0][1] = make_prediction(50.0, 50.0);
    subject.predictions_by_camera[0][2] = make_prediction(400.0, 400.0);

    std::unordered_map<int, std::vector<UnlabeledCandidate>> candidates;
    candidates[0] = {make_candidate(0, 50.5, 49.5), make_candidate(0, 400.2, 399.8)};

    auto result = resolve_dot_assignment({subject}, candidates, make_context());

    REQUIRE(result.at(0).resolved.size() == 2);
    std::vector<int> marker_ids;
    for (auto const& obs : result.at(0).resolved)
        marker_ids.push_back(obs.marker_id);
    std::sort(marker_ids.begin(), marker_ids.end());
    REQUIRE(marker_ids == std::vector<int>{1, 2});
}

TEST_CASE("resolve_dot_assignment: cameras resolve independently", "[dot_assignment]") {
    // Subject's slot-1 prediction differs per camera (as it would in
    // reality -- different projection); each camera's own candidate must
    // only ever compete against that camera's own predictions.
    SubjectDotPredictions subject;
    subject.subject_id = 0;
    subject.predictions_by_camera[0][1] = make_prediction(10.0, 10.0);
    subject.predictions_by_camera[1][1] = make_prediction(900.0, 900.0);

    std::unordered_map<int, std::vector<UnlabeledCandidate>> candidates;
    candidates[0] = {make_candidate(0, 10.1, 9.9)};
    candidates[1] = {make_candidate(1, 900.2, 899.9)};

    auto result = resolve_dot_assignment({subject}, candidates, make_context());

    REQUIRE(result.at(0).resolved.size() == 2);
    for (auto const& obs : result.at(0).resolved) {
        if (obs.camera_id == 0)
            REQUIRE(obs.position.isApprox(Eigen::Vector2d(10.1, 9.9)));
        else
            REQUIRE(obs.position.isApprox(Eigen::Vector2d(900.2, 899.9)));
    }
}

TEST_CASE("resolve_dot_assignment: no candidates for a camera resolves to nothing, no crash",
          "[dot_assignment]") {
    SubjectDotPredictions subject;
    subject.subject_id = 0;
    subject.predictions_by_camera[0][1] = make_prediction(10.0, 10.0);

    std::unordered_map<int, std::vector<UnlabeledCandidate>> candidates;
    candidates[0] = {};  // present but empty -- e.g. a processed frame that saw nothing

    auto result = resolve_dot_assignment({subject}, candidates, make_context());
    REQUIRE(result.empty());
}

TEST_CASE("resolve_dot_assignment: no subjects resolves to an empty map", "[dot_assignment]") {
    std::unordered_map<int, std::vector<UnlabeledCandidate>> candidates;
    candidates[0] = {make_candidate(0, 10.0, 10.0)};

    auto result = resolve_dot_assignment({}, candidates, make_context());
    REQUIRE(result.empty());
}

// ---------------------------------------------------------------------------
// Streak-derived velocity extension (streak-velocity-design.md §3/§4) --
// resolve_dot_assignment()'s optional extra VELOCITY Observation for a
// streaked, already-continuous candidate.
// ---------------------------------------------------------------------------

TEST_CASE(
    "resolve_dot_assignment: streak velocity disabled by default -- one "
    "Observation, not two",
    "[dot_assignment][streak_velocity]") {
    SubjectDotPredictions subject;
    subject.subject_id = 0;
    subject.predictions_by_camera[0][7] = make_prediction(110.0, 100.0, /*std=*/20.0);

    std::unordered_map<int, std::vector<UnlabeledCandidate>> candidates;
    candidates[0] = {make_streak_candidate(0, 110.0, 100.0, /*elongation=*/6.0, 1.0, 0.0)};

    // Default StreakVelocityConfig{} (enabled=false) and empty prev_positions --
    // exactly what an existing caller/test not passing these arguments gets.
    auto result = resolve_dot_assignment({subject}, candidates, make_context());

    REQUIRE(result.at(0).resolved.size() == 1);
    REQUIRE(result.at(0).resolved[0].mode == MeasurementMode::POSITION);
}

TEST_CASE(
    "resolve_dot_assignment: streak velocity needs a real previous position -- "
    "none available, still just one Observation",
    "[dot_assignment][streak_velocity]") {
    SubjectDotPredictions subject;
    subject.subject_id = 0;
    subject.predictions_by_camera[0][7] = make_prediction(110.0, 100.0, /*std=*/20.0);

    std::unordered_map<int, std::vector<UnlabeledCandidate>> candidates;
    candidates[0] = {make_streak_candidate(0, 110.0, 100.0, 6.0, 1.0, 0.0)};

    StreakVelocityConfig streak_cfg;
    streak_cfg.enabled = true;
    streak_cfg.k_min_samples = 1;
    PrevDotPositions prev_positions;  // empty -- this exact slot was never resolved before

    auto context = make_context();
    context.streak_config = streak_cfg;
    context.prev_positions = prev_positions;
    auto result = resolve_dot_assignment({subject}, candidates, context);

    REQUIRE(result.at(0).resolved.size() == 1);
}

TEST_CASE(
    "resolve_dot_assignment: streak velocity needs real elongation -- a round "
    "dot never emits one even with real movement",
    "[dot_assignment][streak_velocity]") {
    SubjectDotPredictions subject;
    subject.subject_id = 0;
    subject.predictions_by_camera[0][7] = make_prediction(110.0, 100.0, /*std=*/20.0);

    std::unordered_map<int, std::vector<UnlabeledCandidate>> candidates;
    candidates[0] = {make_candidate(0, 110.0, 100.0)};  // major==minor, no streak axis

    StreakVelocityConfig streak_cfg;
    streak_cfg.enabled = true;
    streak_cfg.k_min_samples = 1;
    PrevDotPositions prev_positions;
    prev_positions[0][0][7] = Eigen::Vector2d(100.0, 100.0);  // real, well-above-gate movement

    auto context = make_context();
    context.streak_config = streak_cfg;
    context.prev_positions = prev_positions;
    auto result = resolve_dot_assignment({subject}, candidates, context);

    REQUIRE(result.at(0).resolved.size() == 1);
}

TEST_CASE("resolve_dot_assignment: streak velocity respects the movement gate",
          "[dot_assignment][streak_velocity]") {
    SubjectDotPredictions subject;
    subject.subject_id = 0;
    subject.predictions_by_camera[0][7] = make_prediction(100.2, 100.0, /*std=*/20.0);

    std::unordered_map<int, std::vector<UnlabeledCandidate>> candidates;
    candidates[0] = {make_streak_candidate(0, 100.2, 100.0, 6.0, 1.0, 0.0)};

    StreakVelocityConfig streak_cfg;
    streak_cfg.enabled = true;
    streak_cfg.k_min_samples = 1;
    streak_cfg.min_displacement_px = 3.0;
    PrevDotPositions prev_positions;
    prev_positions[0][0][7] = Eigen::Vector2d(100.0, 100.0);  // 0.2px -- below the 3.0px gate

    std::unordered_map<int, StreakKAccumulator> streak_k;
    auto context = make_context();
    context.streak_config = streak_cfg;
    context.prev_positions = prev_positions;
    context.streak_k_state = &streak_k;
    auto result = resolve_dot_assignment({subject}, candidates, context);

    REQUIRE(result.at(0).resolved.size() == 1);  // no VELOCITY observation
    REQUIRE(streak_k[0].sample_count() == 0);    // and the sample was never admitted either
}

TEST_CASE(
    "resolve_dot_assignment: streak velocity withholds the Observation until k "
    "has enough samples, but still accumulates them",
    "[dot_assignment][streak_velocity]") {
    SubjectDotPredictions subject;
    subject.subject_id = 0;
    subject.predictions_by_camera[0][7] = make_prediction(110.0, 100.0, /*std=*/20.0);

    std::unordered_map<int, std::vector<UnlabeledCandidate>> candidates;
    candidates[0] = {make_streak_candidate(0, 110.0, 100.0, 6.0, 1.0, 0.0)};

    StreakVelocityConfig streak_cfg;
    streak_cfg.enabled = true;
    streak_cfg.k_min_samples = 5;  // this call's own sample is only the 1st
    PrevDotPositions prev_positions;
    prev_positions[0][0][7] = Eigen::Vector2d(100.0, 100.0);

    std::unordered_map<int, StreakKAccumulator> streak_k;
    auto context = make_context();
    context.streak_config = streak_cfg;
    context.prev_positions = prev_positions;
    context.streak_k_state = &streak_k;
    auto result = resolve_dot_assignment({subject}, candidates, context);

    REQUIRE(result.at(0).resolved.size() == 1);  // not trusted yet -- no VELOCITY observation
    REQUIRE(streak_k[0].sample_count() == 1);    // but the sample was admitted
}

TEST_CASE(
    "resolve_dot_assignment: a trusted k emits a correctly-scaled VELOCITY "
    "observation alongside the POSITION one",
    "[dot_assignment][streak_velocity]") {
    SubjectDotPredictions subject;
    subject.subject_id = 0;
    subject.predictions_by_camera[0][7] = make_prediction(110.0, 100.0, /*std=*/20.0);

    std::unordered_map<int, std::vector<UnlabeledCandidate>> candidates;
    double const elongation = 6.0;
    candidates[0] = {make_streak_candidate(0, 110.0, 100.0, elongation, 1.0, 0.0)};

    StreakVelocityConfig streak_cfg;
    streak_cfg.enabled = true;
    streak_cfg.k_min_samples = 2;  // trusted once THIS frame's sample makes it the 2nd
    PrevDotPositions prev_positions;
    prev_positions[0][0][7] = Eigen::Vector2d(100.0, 100.0);  // disp = (10, 0), disp_px = 10

    std::unordered_map<int, StreakKAccumulator> streak_k;
    streak_k[0].add(/*streak_px=*/3.0, /*disp_px=*/10.0, /*window=*/200);  // pre-existing sample

    auto context = make_context();
    context.streak_config = streak_cfg;
    context.prev_positions = prev_positions;
    context.streak_k_state = &streak_k;
    auto result = resolve_dot_assignment({subject}, candidates, context);

    REQUIRE(result.at(0).resolved.size() == 2);
    Observation const* vel = nullptr;
    for (auto const& obs : result.at(0).resolved) {
        if (obs.mode == MeasurementMode::VELOCITY)
            vel = &obs;
    }
    REQUIRE(vel != nullptr);
    REQUIRE(vel->camera_id == 0);
    REQUIRE(vel->marker_id == 7);
    REQUIRE(vel->noise_std_override == Catch::Approx(streak_cfg.velocity_noise_std));

    // k = (3.0 + elongation) / (10.0 + 10.0) -- this frame's own sample is admitted
    // before k is read, same as resolve_dot_assignment()'s own doc comment says.
    double const expected_k = (3.0 + elongation) / (10.0 + 10.0);
    Eigen::Vector2d const expected_disp(elongation / expected_k,
                                        0.0);  // along +x, matching real disp
    Eigen::Vector2d const measured = vel->position - vel->prev_position;
    REQUIRE(measured.x() == Catch::Approx(expected_disp.x()));
    REQUIRE(measured.y() == Catch::Approx(0.0).margin(1e-9));
}

TEST_CASE(
    "resolve_dot_assignment: the streak axis's sign ambiguity is resolved "
    "against the real measured displacement, not left as detected",
    "[dot_assignment][streak_velocity]") {
    SubjectDotPredictions subject;
    subject.subject_id = 0;
    subject.predictions_by_camera[0][7] = make_prediction(110.0, 100.0, /*std=*/20.0);

    std::unordered_map<int, std::vector<UnlabeledCandidate>> candidates;
    // Streak axis stored pointing -x (dot_blob_detector.py's canonicalization has no
    // way to know the true forward direction), but the real displacement is +x.
    candidates[0] = {make_streak_candidate(0, 110.0, 100.0, 6.0, -1.0, 0.0)};

    StreakVelocityConfig streak_cfg;
    streak_cfg.enabled = true;
    streak_cfg.k_min_samples = 1;
    PrevDotPositions prev_positions;
    prev_positions[0][0][7] = Eigen::Vector2d(100.0, 100.0);  // disp = (+10, 0)

    std::unordered_map<int, StreakKAccumulator> streak_k;
    auto context = make_context();
    context.streak_config = streak_cfg;
    context.prev_positions = prev_positions;
    context.streak_k_state = &streak_k;
    auto result = resolve_dot_assignment({subject}, candidates, context);

    Observation const* vel = nullptr;
    for (auto const& obs : result.at(0).resolved) {
        if (obs.mode == MeasurementMode::VELOCITY)
            vel = &obs;
    }
    REQUIRE(vel != nullptr);
    Eigen::Vector2d const measured = vel->position - vel->prev_position;
    REQUIRE(measured.x() > 0.0);  // resolved to +x (real motion), not -x (raw streak encoding)
}

// ---------------------------------------------------------------------------
// resolve_shared_dot_assignment(): the Tracker-calling wrapper, against a
// real rigid-body Tracker fixture (same shape as
// test_tracker_predict_update_split.cpp's dot-slot-prediction tests).
// ---------------------------------------------------------------------------

namespace {

std::shared_ptr<Skeleton> make_rigid_dot_skeleton() {
    auto skeleton = std::make_shared<Skeleton>();
    skeleton->add_joint("root", std::nullopt, JointType::FIXED, Eigen::Vector3d::Zero());
    skeleton->add_input_track("dots", "unlabeled_points");
    skeleton->add_marker("dot0", 0, Eigen::Vector3d(0.05, 0.0, 0.0), std::nullopt, "dots", "dot0");
    return skeleton;
}

Camera make_test_camera(int id, double cx_offset) {
    Intrinsics intr;
    intr.fx = 1000.0;
    intr.fy = 1000.0;
    intr.cx = 640.0 + cx_offset;
    intr.cy = 360.0;
    intr.width = 1280;
    intr.height = 720;
    intr.model = Intrinsics::DistortionModel::BrownConrady;
    intr.distortion_coeffs = {0, 0, 0, 0, 0};
    Extrinsics extr;
    extr.position = Eigen::Vector3d(0.0, 0.0, -2.0);
    extr.orientation = Eigen::Quaterniond::Identity();
    return Camera(id, "cam" + std::to_string(id), intr, extr);
}

/// A camera at *position*, identity intrinsics (fx=fy=1, cx=cy=0) and identity
/// orientation, for hand-computable epipolar geometry: two of these, at
/// different positions, form a canonical (rectified) stereo rig, whose
/// fundamental matrix is `[t]_x` for a baseline along a single axis -- see the
/// build_camera_fundamentals() test below for the worked-out numbers.
Camera make_canonical_camera(int id, Eigen::Vector3d const& position) {
    Intrinsics intr;
    intr.fx = 1.0;
    intr.fy = 1.0;
    intr.cx = 0.0;
    intr.cy = 0.0;
    intr.width = 4000;
    intr.height = 4000;
    intr.model = Intrinsics::DistortionModel::BrownConrady;
    intr.distortion_coeffs = {0, 0, 0, 0, 0};
    Extrinsics extr;
    extr.position = position;
    extr.orientation = Eigen::Quaterniond::Identity();
    return Camera(id, "cam" + std::to_string(id), intr, extr);
}

}  // namespace

TEST_CASE("resolve_shared_dot_assignment: wires Tracker predictions into the pure core",
          "[dot_assignment]") {
    auto skeleton_a = make_rigid_dot_skeleton();
    auto skeleton_b = make_rigid_dot_skeleton();

    std::unordered_map<int, Camera> cameras;
    cameras.emplace(0, make_test_camera(0, 0.0));

    TrackerConfig config;
    config.dot_assignment_gate_mahalanobis = kGate;

    Tracker tracker_a(skeleton_a, cameras, config);
    Tracker tracker_b(skeleton_b, cameras, config);

    State state_a(Eigen::Vector3d::Zero(), Eigen::Quaterniond::Identity(), Eigen::VectorXd(0),
                  Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero(), Eigen::VectorXd(0));
    // Subject B's root is offset far enough that its dot slot projects well
    // away from subject A's -- not an ambiguous case, just confirming the
    // wrapper's own plumbing (predict_step() -> predict_dot_slot_predictions()
    // -> resolve_dot_assignment()) end to end.
    State state_b(Eigen::Vector3d(0.5, 0.0, 0.0), Eigen::Quaterniond::Identity(),
                  Eigen::VectorXd(0), Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero(),
                  Eigen::VectorXd(0));

    tracker_a.initialize_from_state(state_a, 0.0);
    tracker_b.initialize_from_state(state_b, 0.0);

    tracker_a.predict_step(1.0 / 30.0);
    tracker_b.predict_step(1.0 / 30.0);

    auto pred_a = tracker_a.predict_dot_slot_predictions(0);
    auto pred_b = tracker_b.predict_dot_slot_predictions(0);
    REQUIRE(pred_a.size() == 1);
    REQUIRE(pred_b.size() == 1);
    REQUIRE(!pred_a.begin()->second.position.isApprox(pred_b.begin()->second.position));

    std::vector<DotAssignmentSubject> subjects = {
        DotAssignmentSubject{0, &tracker_a},
        DotAssignmentSubject{1, &tracker_b},
    };
    std::unordered_map<int, std::vector<UnlabeledCandidate>> candidates;
    // One candidate at each subject's own predicted position -- both should
    // resolve, to their own subject, via the real predict_dot_slot_predictions()
    // path rather than fabricated data this time.
    candidates[0] = {
        make_candidate(0, pred_a.begin()->second.position.x(), pred_a.begin()->second.position.y()),
        make_candidate(0, pred_b.begin()->second.position.x(), pred_b.begin()->second.position.y()),
    };

    auto result = resolve_shared_dot_assignment(subjects, candidates, config, 0, 0.0);

    REQUIRE(result.count(0) == 1);
    REQUIRE(result.count(1) == 1);
    REQUIRE(result.at(0).resolved.size() == 1);
    REQUIRE(result.at(1).resolved.size() == 1);
}

TEST_CASE(
    "resolve_shared_dot_assignment: gathers a real Tracker's own "
    "prev_observations() into the streak-velocity extension",
    "[dot_assignment][streak_velocity]") {
    auto skeleton = make_rigid_dot_skeleton();
    std::unordered_map<int, Camera> cameras;
    cameras.emplace(0, make_test_camera(0, 0.0));

    TrackerConfig config;
    // Wide open -- this test is about the prev_observations()/streak_k_accumulators()
    // plumbing, not the assignment gate itself (already covered elsewhere).
    config.dot_assignment_gate_mahalanobis = 1e6;
    config.dot_streak_velocity_enabled = true;
    config.dot_streak_k_min_samples = 1;
    config.dot_streak_min_displacement_px = 1.0;

    Tracker tracker(skeleton, cameras, config);
    State state(Eigen::Vector3d::Zero(), Eigen::Quaterniond::Identity(), Eigen::VectorXd(0),
                Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero(), Eigen::VectorXd(0));
    tracker.initialize_from_state(state, 0.0);

    // Frame 0: a real, successful track_frame() call is what populates
    // prev_observations() -- resolve_dot_assignment()'s own POSITION-mode
    // Observations from the previous frame aren't special-cased for this, they go
    // through the exact same bookkeeping every other Observation does.
    tracker.predict_step(1.0 / 30.0);
    auto pred0 = tracker.predict_dot_slot_predictions(0);
    REQUIRE(pred0.size() == 1);
    int const marker_id = pred0.begin()->first;
    Eigen::Vector2d const pos0 = pred0.begin()->second.position;

    Observation obs0;
    obs0.camera_id = 0;
    obs0.marker_id = marker_id;
    obs0.frame_idx = 0;
    obs0.timestamp = 1.0 / 30.0;
    obs0.position = pos0;
    obs0.position_distorted = pos0;
    obs0.confidence = 1.0;
    obs0.crop_scale = 0.0;
    auto frame0_result = tracker.update_step({obs0}, 1.0 / 30.0);
    REQUIRE_FALSE(frame0_result.tracking_lost);
    REQUIRE(tracker.prev_observations().at(0).count(marker_id) == 1);

    // Frame 1: a streaked candidate offset from frame 0's own resolved position --
    // real "movement" for the streak-velocity extension to work with.
    tracker.predict_step(1.0 / 30.0);
    std::vector<DotAssignmentSubject> subjects = {DotAssignmentSubject{0, &tracker}};
    std::unordered_map<int, std::vector<UnlabeledCandidate>> candidates;
    candidates[0] = {make_streak_candidate(0, pos0.x() + 10.0, pos0.y(), 6.0, 1.0, 0.0)};

    auto result = resolve_shared_dot_assignment(subjects, candidates, config, 1, 2.0 / 30.0);

    REQUIRE(result.count(0) == 1);
    REQUIRE(result.at(0).resolved.size() == 2);  // POSITION + the new VELOCITY observation
    REQUIRE(tracker.streak_k_accumulators()[0].sample_count() == 1);
}

// ---------------------------------------------------------------------------
// A streaked dot's POSITION and VELOCITY Observations share one (camera,
// marker, frame) triple -- the exact case that broke UnscentedKalmanFilter::
// update()'s internal bookkeeping (see observation-results-semantics.md)
// because it matched observations by that triple
// alone, which no longer uniquely identifies one.
// ---------------------------------------------------------------------------

TEST_CASE(
    "Tracker::update_step: a marker's POSITION and VELOCITY Observations "
    "keep independent, uncorrupted diagnostics",
    "[dot_assignment][streak_velocity][observation_results]") {
    auto skeleton = make_rigid_dot_skeleton();
    std::unordered_map<int, Camera> cameras;
    cameras.emplace(0, make_test_camera(0, 0.0));

    TrackerConfig config;
    Tracker tracker(skeleton, cameras, config);
    State state(Eigen::Vector3d::Zero(), Eigen::Quaterniond::Identity(), Eigen::VectorXd(0),
                Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero(), Eigen::VectorXd(0));
    tracker.initialize_from_state(state, 0.0);

    tracker.predict_step(1.0 / 30.0);
    auto pred = tracker.predict_dot_slot_predictions(0);
    REQUIRE(pred.size() == 1);
    int const marker_id = pred.begin()->first;
    Eigen::Vector2d const predicted_pos = pred.begin()->second.position;

    // Deliberately large noise overrides on both -- this test is about whether the
    // two observations' own diagnostics stay correctly paired with their own
    // observation, not about outlier gating, so both are made trivially inliers
    // regardless of the tracker's exact internal prior/velocity-reference value.
    Observation obs_position;
    obs_position.camera_id = 0;
    obs_position.marker_id = marker_id;
    obs_position.frame_idx = 0;
    obs_position.timestamp = 1.0 / 30.0;
    obs_position.position = predicted_pos + Eigen::Vector2d(15.0, -8.0);
    obs_position.position_distorted = obs_position.position;
    obs_position.confidence = 1.0;
    obs_position.crop_scale = 0.0;
    obs_position.noise_std_override = 1000.0;

    Observation obs_velocity = obs_position;
    obs_velocity.mode = MeasurementMode::VELOCITY;
    obs_velocity.position = predicted_pos;
    obs_velocity.prev_position = predicted_pos - Eigen::Vector2d(40.0, 25.0);
    obs_velocity.noise_std_override = 1000.0;

    auto result = tracker.update_step({obs_position, obs_velocity}, 1.0 / 30.0);

    ObservationResult const* pos_result = nullptr;
    ObservationResult const* vel_result = nullptr;
    for (auto const& r : result.update_info.observations) {
        if (r.mode == MeasurementMode::POSITION)
            pos_result = &r;
        if (r.mode == MeasurementMode::VELOCITY)
            vel_result = &r;
    }
    REQUIRE(pos_result != nullptr);
    REQUIRE(vel_result != nullptr);
    REQUIRE_FALSE(pos_result->is_outlier);
    REQUIRE_FALSE(vel_result->is_outlier);

    // Before the fix, the post-outlier-rejection innovation-recompute pass matched
    // "this observation" by (marker_id, camera_id, frame_idx) alone -- identical for
    // both here -- so one's recomputed predicted/innovation could land on the
    // *other*'s ObservationResult. Each must reflect its own measured value.
    Eigen::Vector2d const expected_velocity_measurement =
        obs_velocity.position - obs_velocity.prev_position;
    REQUIRE(pos_result->actual.isApprox(obs_position.position, 1e-6));
    REQUIRE(vel_result->actual.isApprox(expected_velocity_measurement, 1e-6));
    REQUIRE((pos_result->actual - pos_result->predicted).isApprox(pos_result->innovation, 1e-6));
    REQUIRE((vel_result->actual - vel_result->predicted).isApprox(vel_result->innovation, 1e-6));
}

// ---------------------------------------------------------------------------
// Shared pool across subjects: duplicate candidates, per-subject camera
// eligibility and agreement of the shared dot-assignment settings.
// ---------------------------------------------------------------------------

constexpr std::uint64_t kSubject0 = 1U << 0;
constexpr std::uint64_t kSubject1 = 1U << 1;

TEST_CASE("append_unique_candidates: a copy of another subject's candidate is merged, not added",
          "[dot_assignment][shared_pool]") {
    UnlabeledCandidate a = make_candidate(0, 100.0, 200.0);
    a.tracklet_id = 7;
    UnlabeledCandidate b = make_candidate(0, 300.0, 400.0);
    UnlabeledCandidate c = make_candidate(0, 500.0, 600.0);

    std::vector<UnlabeledCandidate> pool;
    append_unique_candidates(pool, {a, b}, kSubject0);
    REQUIRE(pool.size() == 2);
    REQUIRE(pool[0].subject_mask == kSubject0);

    // A second subject holds a byte-identical copy of `a` and one new candidate.
    append_unique_candidates(pool, {a, c}, kSubject1);
    REQUIRE(pool.size() == 3);
    REQUIRE(pool[0].subject_mask == (kSubject0 | kSubject1));  // `a` is now owned by both
    REQUIRE(pool[1].subject_mask == kSubject0);                // `b` only by the first
    REQUIRE(pool[2].subject_mask == kSubject1);                // `c` only by the second
}

TEST_CASE("append_unique_candidates: candidates that differ in any identifying field are kept",
          "[dot_assignment][shared_pool]") {
    UnlabeledCandidate a = make_candidate(0, 100.0, 200.0);
    a.tracklet_id = 7;
    std::vector<UnlabeledCandidate> pool = {a};

    UnlabeledCandidate other_tracklet = a;
    other_tracklet.tracklet_id = 8;
    UnlabeledCandidate other_frame = a;
    other_frame.frame_idx = 1;
    UnlabeledCandidate other_position = a;
    other_position.position_distorted.x() += 0.5;
    append_unique_candidates(pool, {other_tracklet, other_frame, other_position}, kSubject1);
    REQUIRE(pool.size() == 4);
}

TEST_CASE("append_unique_candidates: one subject's own list is never merged with itself",
          "[dot_assignment][shared_pool]") {
    UnlabeledCandidate a = make_candidate(0, 100.0, 200.0);
    std::vector<UnlabeledCandidate> pool;
    append_unique_candidates(pool, {a, a}, kSubject0);
    REQUIRE(pool.size() == 2);
}

TEST_CASE("find_dot_config_disagreement: names the first setting that differs",
          "[dot_assignment][shared_pool]") {
    TrackerConfig a;
    TrackerConfig b;
    REQUIRE(find_dot_config_disagreement({&a, &b}).empty());
    REQUIRE(find_dot_config_disagreement({&a}).empty());

    b.dot_assignment_gate_mahalanobis = a.dot_assignment_gate_mahalanobis + 1.0;
    REQUIRE(find_dot_config_disagreement({&a, &b}) == "dot_assignment_gate_mahalanobis");

    b = a;
    b.dot_streak_velocity_enabled = !a.dot_streak_velocity_enabled;
    REQUIRE(find_dot_config_disagreement({&a, &b}) == "dot_streak_velocity_enabled");

    // A setting the shared solve does not read is not a disagreement.
    b = a;
    b.outlier_threshold = a.outlier_threshold + 1.0;
    REQUIRE(find_dot_config_disagreement({&a, &b}).empty());

    b = a;
    b.dot_seg_mask_enabled = !a.dot_seg_mask_enabled;
    REQUIRE(find_dot_config_disagreement({&a, &b}) == "dot_seg_mask_enabled");

    // Per-subject identity (which seg_run, which label) is NOT a TrackerConfig
    // field -- it legitimately differs between subjects sharing one solve
    // (segmentation-mask-dot-assignment-design.md §5.1), unlike every field
    // checked above.
}

TEST_CASE("resolve_shared_dot_assignment: a subject cannot claim a candidate it does not own",
          "[dot_assignment][shared_pool]") {
    auto skeleton = make_rigid_dot_skeleton();
    std::unordered_map<int, Camera> cameras;
    cameras.emplace(0, make_test_camera(0, 0.0));

    TrackerConfig config;
    config.dot_assignment_gate_mahalanobis = kGate;
    Tracker tracker(skeleton, cameras, config);
    State state(Eigen::Vector3d::Zero(), Eigen::Quaterniond::Identity(), Eigen::VectorXd(0),
                Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero(), Eigen::VectorXd(0));
    tracker.initialize_from_state(state, 0.0);
    tracker.predict_step(1.0 / 30.0);

    // A candidate exactly at the subject's prediction, so only ownership can
    // keep it from being claimed.
    auto pred = tracker.predict_dot_slot_predictions(0);
    UnlabeledCandidate candidate =
        make_candidate(0, pred.begin()->second.position.x(), pred.begin()->second.position.y());
    std::vector<DotAssignmentSubject> subjects = {DotAssignmentSubject{0, &tracker}};

    auto const claimed = [&](std::uint64_t owners) {
        candidate.subject_mask = owners;
        std::unordered_map<int, std::vector<UnlabeledCandidate>> candidates;
        candidates[0] = {candidate};
        auto result = resolve_shared_dot_assignment(subjects, candidates, config, 0, 0.0);
        auto it = result.find(0);  // a subject that claims nothing has no entry
        return it == result.end() ? size_t{0} : it->second.resolved.size();
    };

    REQUIRE(claimed(kSubject0) == 1);              // owned by subject 0
    REQUIRE(claimed(kSubject0 | kSubject1) == 1);  // shared: either may claim it
    REQUIRE(claimed(kSubject1) == 0);              // owned by another subject only
}

// ---------------------------------------------------------------------------
// The cost modifiers on their own, and the chain default_cost_modifiers() builds.
// ---------------------------------------------------------------------------

TEST_CASE("TrackletContinuityModifier: supports a candidate continuing the slot's tracklet",
          "[dot_assignment]") {
    MarkerPrediction const prediction = make_prediction(100.0, 200.0);
    DotSlotRef const slot{/*subject_id=*/0, /*camera_id=*/0, /*marker_id=*/7, &prediction};
    DotAssignmentContext context = make_context();
    context.dot_tracklet_gate_multiplier = 2.5;
    context.prev_tracklet_ids[0][0][7] = 42;

    UnlabeledCandidate candidate = make_candidate(0, 100.0, 200.0);
    candidate.tracklet_id = 42;
    TrackletContinuityModifier const modifier;

    CostSupport const same = modifier.apply(slot, candidate, context);
    REQUIRE(same.factor == 2.5);
    REQUIRE_FALSE(same.exclude);

    candidate.tracklet_id = 43;  // another tracklet
    REQUIRE(modifier.apply(slot, candidate, context).factor == 1.0);

    candidate.tracklet_id = -1;  // no tracklet at all
    REQUIRE(modifier.apply(slot, candidate, context).factor == 1.0);

    candidate.tracklet_id = 42;
    DotSlotRef const other_marker{0, 0, 8, &prediction};  // the slot has no previous tracklet
    REQUIRE(modifier.apply(other_marker, candidate, context).factor == 1.0);
    DotSlotRef const other_camera{0, 1, 7, &prediction};
    REQUIRE(modifier.apply(other_camera, candidate, context).factor == 1.0);
    DotSlotRef const other_subject{1, 0, 7, &prediction};
    REQUIRE(modifier.apply(other_subject, candidate, context).factor == 1.0);
}

TEST_CASE("CandidateOwnershipModifier: excludes a candidate the subject does not own",
          "[dot_assignment]") {
    MarkerPrediction const prediction = make_prediction(100.0, 200.0);
    DotAssignmentContext const context = make_context();
    UnlabeledCandidate candidate = make_candidate(0, 100.0, 200.0);
    candidate.subject_mask = 0b10;  // owned by subject 1 only
    CandidateOwnershipModifier const modifier;

    REQUIRE(modifier.apply({0, 0, 7, &prediction}, candidate, context).exclude);
    REQUIRE_FALSE(modifier.apply({1, 0, 7, &prediction}, candidate, context).exclude);
    // A subject id beyond the mask's 64 bits cannot be denied a candidate.
    REQUIRE_FALSE(modifier.apply({64, 0, 7, &prediction}, candidate, context).exclude);
}

TEST_CASE("default_cost_modifiers: ownership always, tracklet continuity only when configured",
          "[dot_assignment]") {
    DotAssignmentContext context = make_context();
    auto modifiers = default_cost_modifiers(context);
    REQUIRE(modifiers.size() == 1);
    REQUIRE(dynamic_cast<CandidateOwnershipModifier*>(modifiers[0].get()) != nullptr);

    context.dot_tracklet_gate_multiplier = 2.0;  // no previous tracklet ids yet
    REQUIRE(default_cost_modifiers(context).size() == 1);

    context.prev_tracklet_ids[0][0][7] = 1;
    modifiers = default_cost_modifiers(context);
    REQUIRE(modifiers.size() == 2);
    REQUIRE(dynamic_cast<TrackletContinuityModifier*>(modifiers[0].get()) != nullptr);
    REQUIRE(dynamic_cast<CandidateOwnershipModifier*>(modifiers[1].get()) != nullptr);

    context.dot_reacquire_gap_frames = 5;
    modifiers = default_cost_modifiers(context);
    REQUIRE(modifiers.size() == 3);
    REQUIRE(dynamic_cast<ReacquisitionGateModifier*>(modifiers[2].get()) != nullptr);
}

// ---------------------------------------------------------------------------
// ReacquisitionGateModifier and the shared evidence pre-pass it reads through
// resolve_dot_assignment() -- see the class's own doc comment.
// ---------------------------------------------------------------------------

TEST_CASE(
    "ReacquisitionGateModifier: no-op for a slot that has never resolved or is not yet gapped",
    "[dot_assignment]") {
    MarkerPrediction const prediction = make_prediction(100.0, 200.0);
    DotSlotRef const slot{0, 0, 7, &prediction};
    UnlabeledCandidate const candidate =
        make_candidate(0, 500.0, 500.0);  // far from the prediction
    ReacquisitionGateModifier const modifier;

    DotAssignmentContext context = make_context(/*frame_idx=*/10);
    context.dot_reacquire_gap_frames = 3;
    REQUIRE_FALSE(modifier.apply(slot, candidate, context).exclude);  // never resolved

    context.prev_resolved_frame[0][0][7] = 8;  // gap of 2, below the threshold of 3
    REQUIRE_FALSE(modifier.apply(slot, candidate, context).exclude);
}

TEST_CASE("ReacquisitionGateModifier: excludes a gapped slot with no independent evidence",
          "[dot_assignment]") {
    MarkerPrediction const prediction = make_prediction(100.0, 200.0);
    DotSlotRef const slot{0, 0, 7, &prediction};
    UnlabeledCandidate const candidate = make_candidate(0, 500.0, 500.0);
    ReacquisitionGateModifier const modifier;

    DotAssignmentContext context = make_context(/*frame_idx=*/10);
    context.dot_reacquire_gap_frames = 3;
    context.prev_resolved_frame[0][0][7] = 5;  // gap of 5, at/above the threshold

    REQUIRE(modifier.apply(slot, candidate, context).exclude);
}

TEST_CASE("ReacquisitionGateModifier: tracklet continuity admits a gapped slot",
          "[dot_assignment]") {
    MarkerPrediction const prediction = make_prediction(100.0, 200.0);
    DotSlotRef const slot{0, 0, 7, &prediction};
    UnlabeledCandidate candidate = make_candidate(0, 500.0, 500.0);
    candidate.tracklet_id = 42;
    ReacquisitionGateModifier const modifier;

    DotAssignmentContext context = make_context(/*frame_idx=*/10);
    context.dot_reacquire_gap_frames = 3;
    context.prev_resolved_frame[0][0][7] = 5;
    context.prev_tracklet_ids[0][0][7] = 42;

    REQUIRE_FALSE(modifier.apply(slot, candidate, context).exclude);
}

TEST_CASE("ReacquisitionGateModifier: two corroborating cameras admit a gapped slot, one does not",
          "[dot_assignment]") {
    MarkerPrediction const prediction = make_prediction(100.0, 200.0);
    DotSlotRef const slot{0, 0, 7, &prediction};
    UnlabeledCandidate const candidate = make_candidate(0, 500.0, 500.0);
    ReacquisitionGateModifier const modifier;

    DotAssignmentContext context = make_context(/*frame_idx=*/10);
    context.dot_reacquire_gap_frames = 3;
    context.prev_resolved_frame[0][0][7] = 5;

    context.slot_evidence[0][7][0] = {Eigen::Vector2d(100.0, 200.0)};  // only this camera
    REQUIRE(modifier.apply(slot, candidate, context).exclude);         // not enough on its own

    context.slot_evidence[0][7][1] = {Eigen::Vector2d(300.0, 400.0)};  // a second camera
    REQUIRE_FALSE(modifier.apply(slot, candidate, context).exclude);   // corroborated
}

TEST_CASE(
    "resolve_dot_assignment: a gapped slot skips an unsupported candidate and resolves a "
    "corroborated one",
    "[dot_assignment]") {
    // Two subjects share no data here -- one slot, three cameras, the middle one gapped.
    SubjectDotPredictions subject;
    subject.subject_id = 0;
    subject.predictions_by_camera[0][7] = make_prediction(100.0, 200.0);
    subject.predictions_by_camera[1][7] = make_prediction(300.0, 400.0);
    subject.predictions_by_camera[2][7] = make_prediction(500.0, 600.0);

    std::unordered_map<int, std::vector<UnlabeledCandidate>> candidates;
    // Camera 0: near its own prediction -- corroborating evidence for the gate.
    candidates[0] = {make_candidate(0, 100.5, 200.5)};
    // Camera 1: the gapped slot's own candidate, also near its prediction -- with camera 0's
    // corroboration this is 2 cameras, so the gate should admit it.
    candidates[1] = {make_candidate(1, 300.5, 400.5)};
    // Camera 2: not gapped, so the reacquisition gate never applies to it -- its
    // candidate is far from the prediction and is rejected by the ordinary
    // assignment gate instead, same as any ungated slot.
    candidates[2] = {make_candidate(2, 999.0, 999.0)};

    DotAssignmentContext context = make_context(/*frame_idx=*/10);
    context.dot_reacquire_gap_frames = 3;
    context.dot_reacquire_max_px = 5.0;
    context.prev_resolved_frame[0][1][7] = 5;  // camera 1's copy of the slot is gapped

    auto result = resolve_dot_assignment({subject}, candidates, context);

    REQUIRE(result.count(0) == 1);
    std::vector<int> resolved_cameras;
    for (auto const& obs : result.at(0).resolved)
        resolved_cameras.push_back(obs.camera_id);
    std::sort(resolved_cameras.begin(), resolved_cameras.end());
    REQUIRE(resolved_cameras == std::vector<int>{0, 1});  // camera 2's candidate is too far to gate
}

// ---------------------------------------------------------------------------
// build_camera_fundamentals() and CrossViewCorroborationModifier.
// make_canonical_camera() gives a rectified stereo rig whose epipolar
// constraint is exactly "same y" -- see that helper's own doc comment for the
// worked-out fundamental matrix.
// ---------------------------------------------------------------------------

TEST_CASE("build_camera_fundamentals: a rectified stereo pair's epipolar line is 'same y'",
          "[dot_assignment]") {
    std::unordered_map<int, Camera> cameras = {
        {0, make_canonical_camera(0, Eigen::Vector3d(0.0, 0.0, 0.0))},
        {1, make_canonical_camera(1, Eigen::Vector3d(1.0, 0.0, 0.0))},
    };
    auto fundamentals = build_camera_fundamentals(cameras);
    REQUIRE(fundamentals.size() == 2);  // both directions

    auto const key01 = (std::int64_t{0} << 32) | std::uint32_t{1};
    Eigen::Matrix3d const& F01 = fundamentals.at(key01);
    Eigen::Vector3d const line = F01 * Eigen::Vector3d(2.0, 3.0, 1.0);
    // l . (x, y, 1) = 0 with l = (0, 1, -3) means the line is exactly y = 3.
    REQUIRE(line.x() == Catch::Approx(0.0).margin(1e-9));
    REQUIRE(line.y() == Catch::Approx(1.0));
    REQUIRE(line.z() == Catch::Approx(-3.0));
}

TEST_CASE(
    "CrossViewCorroborationModifier: supports a candidate near another camera's "
    "epipolar-consistent one",
    "[dot_assignment]") {
    std::unordered_map<int, Camera> cameras = {
        {0, make_canonical_camera(0, Eigen::Vector3d(0.0, 0.0, 0.0))},
        {1, make_canonical_camera(1, Eigen::Vector3d(1.0, 0.0, 0.0))},
    };
    MarkerPrediction const prediction = make_prediction(2.0, 3.0);
    DotSlotRef const slot{/*subject_id=*/0, /*camera_id=*/0, /*marker_id=*/7, &prediction};
    CrossViewCorroborationModifier const modifier;

    DotAssignmentContext context = make_context();
    context.dot_cross_view_corroboration_px = 0.5;
    context.dot_corroboration_gate_multiplier = 3.0;
    context.camera_fundamentals = build_camera_fundamentals(cameras);
    // Camera 1's own near-prediction candidate at y=3.0 -- consistent with the
    // rig's "same y" epipolar constraint.
    context.slot_evidence[0][7][1] = {Eigen::Vector2d(50.0, 3.0)};

    UnlabeledCandidate const consistent = make_candidate(0, 2.0, 3.0);
    CostSupport const support = modifier.apply(slot, consistent, context);
    REQUIRE(support.factor == 3.0);
    REQUIRE_FALSE(support.exclude);

    UnlabeledCandidate const inconsistent = make_candidate(0, 2.0, 30.0);  // y is far off
    REQUIRE(modifier.apply(slot, inconsistent, context).factor == 1.0);

    // The only evidence is from camera 0 itself -- corroboration needs an *other* camera.
    DotSlotRef const self_slot{0, 1, 7, &prediction};
    UnlabeledCandidate const self_cand = make_candidate(1, 50.0, 3.0);
    DotAssignmentContext self_context = context;
    self_context.slot_evidence.clear();
    self_context.slot_evidence[0][7][1] = {Eigen::Vector2d(50.0, 3.0)};
    REQUIRE(modifier.apply(self_slot, self_cand, self_context).factor == 1.0);
}

TEST_CASE("CrossViewCorroborationModifier: a no-op with no fundamentals or the threshold off",
          "[dot_assignment]") {
    MarkerPrediction const prediction = make_prediction(2.0, 3.0);
    DotSlotRef const slot{0, 0, 7, &prediction};
    UnlabeledCandidate const candidate = make_candidate(0, 2.0, 3.0);
    CrossViewCorroborationModifier const modifier;

    DotAssignmentContext context = make_context();
    context.slot_evidence[0][7][1] = {Eigen::Vector2d(50.0, 3.0)};
    // No camera_fundamentals at all.
    context.dot_cross_view_corroboration_px = 0.5;
    REQUIRE(modifier.apply(slot, candidate, context).factor == 1.0);

    // Fundamentals present but the threshold left at 0 (off).
    std::unordered_map<int, Camera> cameras = {
        {0, make_canonical_camera(0, Eigen::Vector3d(0.0, 0.0, 0.0))},
        {1, make_canonical_camera(1, Eigen::Vector3d(1.0, 0.0, 0.0))},
    };
    context.camera_fundamentals = build_camera_fundamentals(cameras);
    context.dot_cross_view_corroboration_px = 0.0;
    REQUIRE(modifier.apply(slot, candidate, context).factor == 1.0);
}

TEST_CASE("ReacquisitionGateModifier: corroboration admits a gapped slot with no other evidence",
          "[dot_assignment]") {
    std::unordered_map<int, Camera> cameras = {
        {0, make_canonical_camera(0, Eigen::Vector3d(0.0, 0.0, 0.0))},
        {1, make_canonical_camera(1, Eigen::Vector3d(1.0, 0.0, 0.0))},
    };
    MarkerPrediction const prediction = make_prediction(2.0, 3.0);
    DotSlotRef const slot{0, 0, 7, &prediction};
    ReacquisitionGateModifier const modifier;

    DotAssignmentContext context = make_context(/*frame_idx=*/10);
    context.dot_reacquire_gap_frames = 3;
    context.prev_resolved_frame[0][0][7] = 5;  // gapped
    context.dot_cross_view_corroboration_px = 0.5;
    context.camera_fundamentals = build_camera_fundamentals(cameras);
    // Only one camera's evidence (itself insufficient for the positional "two
    // cameras" test), but epipolar-consistent with the candidate.
    context.slot_evidence[0][7][1] = {Eigen::Vector2d(50.0, 3.0)};

    UnlabeledCandidate const candidate = make_candidate(0, 2.0, 3.0);
    REQUIRE_FALSE(modifier.apply(slot, candidate, context).exclude);

    UnlabeledCandidate const uncorroborated = make_candidate(0, 2.0, 30.0);
    REQUIRE(modifier.apply(slot, uncorroborated, context).exclude);
}

TEST_CASE(
    "default_cost_modifiers: cross-view corroboration needs the threshold, the multiplier and "
    "real fundamentals",
    "[dot_assignment]") {
    std::unordered_map<int, Camera> cameras = {
        {0, make_canonical_camera(0, Eigen::Vector3d(0.0, 0.0, 0.0))},
        {1, make_canonical_camera(1, Eigen::Vector3d(1.0, 0.0, 0.0))},
    };
    DotAssignmentContext context = make_context();
    context.dot_cross_view_corroboration_px = 10.0;
    context.dot_corroboration_gate_multiplier = 2.0;
    REQUIRE(default_cost_modifiers(context).size() == 1);  // no fundamentals yet

    context.camera_fundamentals = build_camera_fundamentals(cameras);
    auto modifiers = default_cost_modifiers(context);
    REQUIRE(modifiers.size() == 2);
    REQUIRE(dynamic_cast<CrossViewCorroborationModifier*>(modifiers[1].get()) != nullptr);

    context.dot_corroboration_gate_multiplier = 1.0;  // no-op multiplier -- no reason to add it
    REQUIRE(default_cost_modifiers(context).size() == 1);
}

// ---------------------------------------------------------------------------
// Per-camera trust (dot_camera_noise_scale): applied to a resolved
// observation's noise, never to the assignment cost.
// ---------------------------------------------------------------------------

TEST_CASE("resolve_dot_assignment: per-camera noise scale multiplies the resolved noise",
          "[dot_assignment]") {
    SubjectDotPredictions subject;
    subject.subject_id = 0;
    subject.predictions_by_camera[0][7] = make_prediction(100.0, 200.0);
    subject.predictions_by_camera[1][7] = make_prediction(100.0, 200.0);

    std::unordered_map<int, std::vector<UnlabeledCandidate>> candidates;
    candidates[0] = {make_candidate(0, 100.5, 200.5)};
    candidates[1] = {make_candidate(1, 100.5, 200.5)};

    DotAssignmentContext context = make_context();
    context.calib_noise_std = 5.0;
    context.dot_camera_noise_scale[0] = 2.0;  // camera 1 has no entry -- stays a no-op

    auto result = resolve_dot_assignment({subject}, candidates, context);

    REQUIRE(result.at(0).resolved.size() == 2);
    for (auto const& obs : result.at(0).resolved) {
        if (obs.camera_id == 0) {
            REQUIRE(obs.noise_std_override == Catch::Approx(10.0));  // 5.0 * 2.0
        } else {
            REQUIRE(obs.noise_std_override == 0.0);  // untouched, default formula applies
        }
    }
}

TEST_CASE("resolve_dot_assignment: per-camera noise scale composes with the streak inflation",
          "[dot_assignment]") {
    SubjectDotPredictions subject;
    subject.subject_id = 0;
    subject.predictions_by_camera[0][7] = make_prediction(100.0, 200.0);

    std::unordered_map<int, std::vector<UnlabeledCandidate>> candidates;
    candidates[0] = {make_streak_candidate(0, 100.5, 200.5, /*elongation=*/2.0, 1.0, 0.0)};

    DotAssignmentContext context = make_context();
    context.calib_noise_std = 5.0;
    context.dot_camera_noise_scale[0] = 2.0;

    auto result = resolve_dot_assignment({subject}, candidates, context);

    REQUIRE(result.at(0).resolved.size() == 1);
    double const streak_noise = 5.0 + 2.0 / std::sqrt(12.0);
    REQUIRE(result.at(0).resolved[0].noise_std_override == Catch::Approx(streak_noise * 2.0));
}

// ---------------------------------------------------------------------------
// AssignmentTrace: the "why was detection N (not) assigned to slot X in
// frame F" instrumentation (sword-swing-tracking plan, 2026-09-27).
// ---------------------------------------------------------------------------

TEST_CASE(
    "resolve_dot_assignment: trace records the clear winner, the modifier-"
    "excluded candidate, and the gated-out-by-cost candidate",
    "[dot_assignment]") {
    SubjectDotPredictions subject;
    subject.subject_id = 0;
    subject.predictions_by_camera[0][7] = make_prediction(100.0, 200.0);

    // Row 0: a clean match -- should win.
    UnlabeledCandidate winner = make_candidate(0, 100.5, 200.5);
    // Row 1: otherwise just as good a match, but owned by nobody --
    // CandidateOwnershipModifier (always on by default) must exclude it.
    UnlabeledCandidate unowned = make_candidate(0, 100.4, 200.4);
    unowned.subject_mask = 0;
    // Row 2: nobody excludes it, but it is nowhere near the prediction, so its
    // own Mahalanobis cost exceeds the gate and solve_assignment() drops it.
    UnlabeledCandidate far_away = make_candidate(0, 500.0, 900.0);

    std::unordered_map<int, std::vector<UnlabeledCandidate>> candidates;
    candidates[0] = {winner, unowned, far_away};

    AssignmentTrace trace;
    trace.start_frame = 0;
    trace.end_frame = 0;

    auto result =
        resolve_dot_assignment({subject}, candidates, make_context(/*frame_idx=*/0), &trace);

    REQUIRE(result.at(0).resolved.size() == 1);
    REQUIRE(result.at(0).resolved[0].position == Eigen::Vector2d(100.5, 200.5));

    // One column (marker 7) x three rows == three entries, in row order.
    REQUIRE(trace.entries.size() == 3);

    auto const& winner_entry = trace.entries[0];
    CHECK(winner_entry.candidate_row == 0);
    CHECK(winner_entry.marker_id == 7);
    CHECK(winner_entry.subject_id == 0);
    CHECK(winner_entry.excluded_by.empty());
    CHECK(winner_entry.in_final_assignment);
    CHECK(winner_entry.mahal_cost <= kGate);
    CHECK(winner_entry.final_cost == winner_entry.mahal_cost);  // no modifier changed it

    auto const& unowned_entry = trace.entries[1];
    CHECK(unowned_entry.candidate_row == 1);
    CHECK(unowned_entry.excluded_by == "candidate_ownership");
    CHECK_FALSE(unowned_entry.in_final_assignment);

    auto const& far_entry = trace.entries[2];
    CHECK(far_entry.candidate_row == 2);
    CHECK(far_entry.excluded_by.empty());  // no modifier fired -- cost alone gated it out
    CHECK(far_entry.mahal_cost > kGate);
    CHECK_FALSE(far_entry.in_final_assignment);
}

TEST_CASE("resolve_dot_assignment: outcomes classify every dot candidate once",
          "[dot_assignment]") {
    SubjectDotPredictions subject;
    subject.subject_id = 0;
    subject.predictions_by_camera[0][7] = make_prediction(100.0, 200.0);

    UnlabeledCandidate winner = make_candidate(0, 100.2, 200.2);
    UnlabeledCandidate loser = make_candidate(0, 100.6, 200.6);  // same slot, further away
    loser.tracklet_id = 5;
    UnlabeledCandidate far_away = make_candidate(0, 500.0, 900.0);
    UnlabeledCandidate unowned = make_candidate(0, 100.4, 200.4);
    unowned.subject_mask = 0;
    UnlabeledCandidate keypoint = make_candidate(0, 100.1, 200.1);
    keypoint.keypoint_idx = 3;
    UnlabeledCandidate no_camera_slot = make_candidate(1, 10.0, 10.0);  // camera 1 has no slot

    std::unordered_map<int, std::vector<UnlabeledCandidate>> candidates;
    candidates[0] = {winner, loser, far_away, unowned, keypoint};
    candidates[1] = {no_camera_slot};

    AssignmentTrace trace;  // no traced range: outcomes do not depend on it
    trace.record_outcomes = true;
    auto result = resolve_dot_assignment({subject}, candidates, make_context(), &trace);

    REQUIRE(result.at(0).resolved.size() == 1);
    CHECK(trace.entries.empty());
    using Kind = DotOutcomeEntry::Kind;
    std::map<std::pair<int, int>, DotOutcomeEntry> by_row;
    for (auto const& e : trace.outcomes)
        by_row.emplace(std::pair{e.camera_id, e.candidate_row}, e);
    REQUIRE(trace.outcomes.size() == 5);  // the keypoint candidate has none

    CHECK(by_row.at({0, 0}).kind == Kind::Assigned);
    CHECK(by_row.at({0, 0}).marker_id == 7);
    CHECK(by_row.at({0, 0}).subject_id == 0);
    CHECK(by_row.at({0, 1}).kind == Kind::SlotTaken);
    CHECK(by_row.at({0, 1}).marker_id == 7);
    CHECK(by_row.at({0, 1}).tracklet_id == 5);
    CHECK(by_row.at({0, 1}).cost <= kGate);
    CHECK(by_row.at({0, 2}).kind == Kind::OutsideGate);
    CHECK(by_row.at({0, 2}).cost > kGate);
    CHECK(by_row.at({0, 3}).kind == Kind::NoSlot);
    CHECK(by_row.at({0, 3}).marker_id == -1);
    CHECK(by_row.count({0, 4}) == 0);
    CHECK(by_row.at({1, 0}).kind == Kind::NoSlot);
}

TEST_CASE("resolve_dot_assignment: no outcomes unless asked for", "[dot_assignment]") {
    SubjectDotPredictions subject;
    subject.subject_id = 0;
    subject.predictions_by_camera[0][7] = make_prediction(100.0, 200.0);
    std::unordered_map<int, std::vector<UnlabeledCandidate>> candidates;
    candidates[0] = {make_candidate(0, 100.2, 200.2)};
    AssignmentTrace trace;
    resolve_dot_assignment({subject}, candidates, make_context(), &trace);
    CHECK(trace.outcomes.empty());
}

TEST_CASE("resolve_dot_assignment: trace outside its requested frame range stays empty",
          "[dot_assignment]") {
    SubjectDotPredictions subject;
    subject.subject_id = 0;
    subject.predictions_by_camera[0][7] = make_prediction(100.0, 200.0);

    std::unordered_map<int, std::vector<UnlabeledCandidate>> candidates;
    candidates[0] = {make_candidate(0, 100.5, 200.5)};

    AssignmentTrace trace;
    trace.start_frame = 10;
    trace.end_frame = 20;

    resolve_dot_assignment({subject}, candidates, make_context(/*frame_idx=*/0), &trace);

    CHECK(trace.entries.empty());
}

TEST_CASE(
    "resolve_dot_assignment: a marker with no valid candidate does not disturb a "
    "different marker's already-good match",
    "[dot_assignment]") {
    // Reproduces a real failure found reviewing sword-swing footage: markerZ is
    // genuinely absent this frame (occluded), but its least-bad candidate happens
    // to be a row that is also markerY's own best match. Before the hopeless-cost
    // clamp, the solver would displace markerY onto its own worse (but still
    // gate-passing) second-choice candidate purely to shave a few points off
    // markerZ's already-doomed (over-gate, always-dropped) pairing -- confirmed
    // against scipy's linear_sum_assignment on the exact real cost matrix before
    // fixing it. markerY must keep its true best match regardless of markerZ's
    // hopelessness.
    SubjectDotPredictions subject;
    subject.subject_id = 0;
    subject.predictions_by_camera[0][10] = make_prediction(100.0, 100.0);  // markerY
    subject.predictions_by_camera[0][11] = make_prediction(100.0, 107.0);  // markerZ

    std::unordered_map<int, std::vector<UnlabeledCandidate>> candidates;
    candidates[0] = {
        make_candidate(0, 100.2, 100.0),    // markerY's true best (cost ~0.01); also
                                            // markerZ's least-bad option (cost ~12, over gate)
        make_candidate(0, 104.5, 100.0),    // markerY's own worse-but-valid fallback (~5)
        make_candidate(0, 1000.0, 1000.0),  // filler, hopeless for everyone
    };

    auto result = resolve_dot_assignment({subject}, candidates, make_context());

    REQUIRE(result.at(0).resolved.size() == 1);
    Observation const& obs = result.at(0).resolved[0];
    CHECK(obs.marker_id == 10);                            // markerY, not markerZ
    CHECK(obs.position == Eigen::Vector2d(100.2, 100.0));  // its true best, not the fallback
}

TEST_CASE("resolve_dot_assignment: a null trace pointer behaves exactly like no tracing",
          "[dot_assignment]") {
    SubjectDotPredictions subject;
    subject.subject_id = 0;
    subject.predictions_by_camera[0][7] = make_prediction(100.0, 200.0);

    std::unordered_map<int, std::vector<UnlabeledCandidate>> candidates;
    candidates[0] = {make_candidate(0, 100.5, 200.5)};

    auto result = resolve_dot_assignment({subject}, candidates, make_context());

    REQUIRE(result.at(0).resolved.size() == 1);
}

// ---------------------------------------------------------------------------
// SegmentationMaskModifier (segmentation-mask-dot-assignment-design.md)
// ---------------------------------------------------------------------------

namespace {

/// A tiny hand-built mask: every pixel *outside* [x0,x1]x[y0,y1] is
/// background (0), every pixel inside is *label*. native == mask resolution
/// (no downscale), which keeps dilate_px arithmetic trivial in these tests.
DecodedSegMask make_mask(int w, int h, int x0, int y0, int x1, int y1, int label) {
    DecodedSegMask mask;
    mask.mask_w = w;
    mask.mask_h = h;
    mask.native_w = w;
    mask.native_h = h;
    mask.labels.assign(static_cast<size_t>(w) * h, 0);
    for (int y = y0; y <= y1; ++y) {
        for (int x = x0; x <= x1; ++x) {
            mask.labels[static_cast<size_t>(y) * w + x] = static_cast<std::uint8_t>(label);
        }
    }
    mask.label_present[static_cast<size_t>(label)] = x1 >= x0 && y1 >= y0;
    return mask;
}

DotSlotRef make_slot(int subject_id, int camera_id, int marker_id, MarkerPrediction const& pred) {
    return DotSlotRef{subject_id, camera_id, marker_id, &pred};
}

}  // namespace

TEST_CASE("SegmentationMaskModifier: no-op when the subject has no segmentation configured",
          "[dot_assignment][seg_mask]") {
    DotAssignmentContext context = make_context();
    context.dot_seg_mask_min_tracklet_fraction = 0.3;
    // seg_mask_subject deliberately left empty.
    auto pred = make_prediction(0.0, 0.0);
    UnlabeledCandidate cand = make_candidate(0, 500.0, 500.0);  // wildly off any real mask
    cand.tracklet_id = 1;

    SegmentationMaskModifier modifier;
    CostSupport support = modifier.apply(make_slot(0, 0, 7, pred), cand, context);
    REQUIRE_FALSE(support.exclude);
    REQUIRE(support.factor == Catch::Approx(1.0));
}

TEST_CASE("SegmentationMaskModifier: mask_label<=0 for a configured subject is also a no-op",
          "[dot_assignment][seg_mask]") {
    DotAssignmentContext context = make_context();
    context.seg_mask_subject[0] = SegMaskSubjectConfig{"seg-run", 0};  // label 0 = disabled
    auto pred = make_prediction(0.0, 0.0);
    UnlabeledCandidate cand = make_candidate(0, 500.0, 500.0);

    SegmentationMaskModifier modifier;
    CostSupport support = modifier.apply(make_slot(0, 0, 7, pred), cand, context);
    REQUIRE_FALSE(support.exclude);
    REQUIRE(support.factor == Catch::Approx(1.0));
}

TEST_CASE(
    "SegmentationMaskModifier: a brand-new candidate (no tracklet history) is never "
    "excluded, even off-mask",
    "[dot_assignment][seg_mask]") {
    DotAssignmentContext context = make_context();
    context.seg_mask_subject[0] = SegMaskSubjectConfig{"seg-run", 1};
    context.dot_seg_mask_min_tracklet_fraction = 0.9;  // strict -- would exclude if it applied
    context.seg_masks_by_frame[{0, 0}] = make_mask(100, 100, 10, 10, 20, 20, /*label=*/1);
    TrackletMaskState state;  // empty: no history for any tracklet yet
    context.tracklet_mask_state = &state;

    // Well outside the label-1 region above.
    UnlabeledCandidate cand = make_candidate(0, 90.0, 90.0);
    cand.tracklet_id = 7;
    auto pred = make_prediction(0.0, 0.0);

    SegmentationMaskModifier modifier;
    CostSupport support = modifier.apply(make_slot(0, 0, 7, pred), cand, context);
    REQUIRE_FALSE(support.exclude);
    REQUIRE(support.factor == Catch::Approx(1.0));
}

TEST_CASE("SegmentationMaskModifier: excludes only when off-mask now AND tracklet fraction is low",
          "[dot_assignment][seg_mask]") {
    DotAssignmentContext context = make_context();
    context.seg_mask_subject[0] = SegMaskSubjectConfig{"seg-run", 1};
    context.dot_seg_mask_min_tracklet_fraction = 0.3;
    context.dot_seg_mask_dilate_px = 0.0;
    context.seg_masks_by_frame[{0, 0}] = make_mask(100, 100, 10, 10, 20, 20, /*label=*/1);

    TrackletMaskState state;
    // Tracklet 7's history: mostly out of mask (fraction well below 0.3).
    for (int i = 0; i < 10; ++i)
        state[0][0][7].add(false, 60);
    context.tracklet_mask_state = &state;

    auto pred = make_prediction(0.0, 0.0);
    SegmentationMaskModifier modifier;

    // Off-mask now AND bad history -> excluded.
    UnlabeledCandidate off_mask_cand = make_candidate(0, 90.0, 90.0);
    off_mask_cand.tracklet_id = 7;
    CostSupport off_support = modifier.apply(make_slot(0, 0, 7, pred), off_mask_cand, context);
    REQUIRE(off_support.exclude);

    // Same bad-history tracklet, but this particular candidate IS in-mask now --
    // signs disagree, so not excluded (still soft-penalised, see next test).
    UnlabeledCandidate in_mask_cand = make_candidate(0, 15.0, 15.0);
    in_mask_cand.tracklet_id = 7;
    CostSupport in_support = modifier.apply(make_slot(0, 0, 7, pred), in_mask_cand, context);
    REQUIRE_FALSE(in_support.exclude);
}

TEST_CASE("SegmentationMaskModifier: a whole-tracklet verdict replaces the frame-by-frame rule",
          "[dot_assignment][seg_mask]") {
    DotAssignmentContext context = make_context();
    context.seg_mask_subject[0] = SegMaskSubjectConfig{"seg-run", 1};
    context.dot_seg_mask_dilate_px = 0.0;
    context.seg_masks_by_frame[{0, 0}] = make_mask(100, 100, 10, 10, 20, 20, /*label=*/1);

    TrackletMaskState state;
    state[0][0][7].set_verdict(true);   // on the mask as a whole
    state[0][0][8].set_verdict(false);  // off it as a whole
    context.tracklet_mask_state = &state;

    auto pred = make_prediction(0.0, 0.0);
    SegmentationMaskModifier modifier;

    // Tracklet 7 is outside the mask in this frame, and still not held to it.
    UnlabeledCandidate far_on = make_candidate(0, 90.0, 90.0);
    far_on.tracklet_id = 7;
    CostSupport on = modifier.apply(make_slot(0, 0, 7, pred), far_on, context);
    REQUIRE_FALSE(on.exclude);
    REQUIRE(on.factor == Catch::Approx(1.0));

    // Tracklet 8 is inside the mask in this frame, and excluded all the same.
    UnlabeledCandidate inside_off = make_candidate(0, 15.0, 15.0);
    inside_off.tracklet_id = 8;
    REQUIRE(modifier.apply(make_slot(0, 0, 7, pred), inside_off, context).exclude);
}

TEST_CASE("SegmentationMaskModifier: hard distance excludes a far candidate with no history",
          "[dot_assignment][seg_mask]") {
    DotAssignmentContext context = make_context();
    context.seg_mask_subject[0] = SegMaskSubjectConfig{"seg-run", 1};
    context.dot_seg_mask_dilate_px = 0.0;
    context.dot_seg_mask_hard_distance_px = 30.0;
    context.seg_masks_by_frame[{0, 0}] = make_mask(200, 200, 10, 10, 20, 20, /*label=*/1);
    TrackletMaskState state;  // empty: every tracklet is new
    context.tracklet_mask_state = &state;

    auto pred = make_prediction(0.0, 0.0);
    SegmentationMaskModifier modifier;

    UnlabeledCandidate far_cand = make_candidate(0, 120.0, 120.0);
    far_cand.tracklet_id = 99;
    REQUIRE(modifier.apply(make_slot(0, 0, 7, pred), far_cand, context).exclude);

    // Beyond the dilation radius (0) but within the hard distance: not excluded.
    UnlabeledCandidate near_cand = make_candidate(0, 40.0, 40.0);
    near_cand.tracklet_id = 99;
    REQUIRE_FALSE(modifier.apply(make_slot(0, 0, 7, pred), near_cand, context).exclude);

    // Off (0) by default: the far candidate is judged only by history, which a
    // new tracklet does not have.
    context.dot_seg_mask_hard_distance_px = 0.0;
    REQUIRE_FALSE(modifier.apply(make_slot(0, 0, 7, pred), far_cand, context).exclude);
}

TEST_CASE("SegmentationMaskModifier: hard distance is skipped when the mask lacks the label",
          "[dot_assignment][seg_mask]") {
    DotAssignmentContext context = make_context();
    context.seg_mask_subject[0] = SegMaskSubjectConfig{"seg-run", 1};
    context.dot_seg_mask_hard_distance_px = 30.0;
    context.seg_masks_by_frame[{0, 0}] = make_mask(200, 200, 10, 10, 20, 20, /*label=*/2);
    TrackletMaskState state;
    context.tracklet_mask_state = &state;

    auto pred = make_prediction(0.0, 0.0);
    UnlabeledCandidate cand = make_candidate(0, 120.0, 120.0);
    cand.tracklet_id = 99;
    SegmentationMaskModifier modifier;
    REQUIRE_FALSE(modifier.apply(make_slot(0, 0, 7, pred), cand, context).exclude);
}

TEST_CASE(
    "SegmentationMaskModifier: soft-scales cost by the tracklet fraction, up to the "
    "configured ceiling",
    "[dot_assignment][seg_mask]") {
    DotAssignmentContext context = make_context();
    context.seg_mask_subject[0] = SegMaskSubjectConfig{"seg-run", 1};
    context.dot_seg_mask_cost_scale_at_zero_fraction = 4.0;
    // No mask decoded this frame -- only the soft signal is exercised.
    TrackletMaskState state;
    for (int i = 0; i < 10; ++i)
        state[0][0][7].add(false, 60);  // fraction 0.0
    context.tracklet_mask_state = &state;

    UnlabeledCandidate cand = make_candidate(0, 1.0, 1.0);
    cand.tracklet_id = 7;
    auto pred = make_prediction(0.0, 0.0);

    SegmentationMaskModifier modifier;
    CostSupport support = modifier.apply(make_slot(0, 0, 7, pred), cand, context);
    REQUIRE_FALSE(support.exclude);  // no mask this frame -> hard-exclude never triggers
    // factor = 1 / (1 + (scale-1)*(1-fraction)) = 1/(1 + 3*1) = 0.25 -> cost *= 4.
    REQUIRE(support.factor == Catch::Approx(0.25));
}

TEST_CASE("SegmentationMaskModifier: a fully-trusted tracklet (fraction 1.0) is never penalised",
          "[dot_assignment][seg_mask]") {
    DotAssignmentContext context = make_context();
    context.seg_mask_subject[0] = SegMaskSubjectConfig{"seg-run", 1};
    TrackletMaskState state;
    for (int i = 0; i < 10; ++i)
        state[0][0][7].add(true, 60);  // fraction 1.0
    context.tracklet_mask_state = &state;

    UnlabeledCandidate cand = make_candidate(0, 1.0, 1.0);
    cand.tracklet_id = 7;
    auto pred = make_prediction(0.0, 0.0);

    SegmentationMaskModifier modifier;
    CostSupport support = modifier.apply(make_slot(0, 0, 7, pred), cand, context);
    REQUIRE_FALSE(support.exclude);
    REQUIRE(support.factor == Catch::Approx(1.0));
}

TEST_CASE(
    "resolve_dot_assignment: an established bad tracklet loses to a fresh candidate "
    "outside its mask",
    "[dot_assignment][seg_mask]") {
    // End-to-end: a wrong-lock tracklet (7) with a degraded in-mask history competes
    // against a fresh candidate for the same slot; both are within the assignment
    // gate of the prediction, but only the wrong-lock one is off-mask with a bad
    // history, so the solver should still pick it *unless* SegmentationMaskModifier's
    // exclusion removes it from contention -- this is the actual sword-swing failure
    // mode (segmentation-mask-dot-assignment-design.md, intro) reproduced minimally.
    SubjectDotPredictions subject;
    subject.subject_id = 0;
    subject.predictions_by_camera[0][7] = make_prediction(100.0, 100.0, /*std=*/20.0);

    UnlabeledCandidate wrong_lock = make_candidate(0, 90.0, 90.0);  // closer to the prediction
    wrong_lock.tracklet_id = 7;
    UnlabeledCandidate fresh = make_candidate(0, 115.0, 100.0);  // farther, but well inside mask
    fresh.tracklet_id = 8;

    std::unordered_map<int, std::vector<UnlabeledCandidate>> candidates;
    candidates[0] = {wrong_lock, fresh};

    DotAssignmentContext context = make_context();
    context.dot_seg_mask_enabled = true;
    context.seg_mask_subject[0] = SegMaskSubjectConfig{"seg-run", 1};
    context.dot_seg_mask_min_tracklet_fraction = 0.3;
    context.dot_seg_mask_dilate_px = 0.0;
    // Mask covers the region around (115,100) but not (90,90).
    context.seg_masks_by_frame[{0, 0}] = make_mask(200, 200, 105, 90, 125, 110, /*label=*/1);

    TrackletMaskState state;
    for (int i = 0; i < 10; ++i)
        state[0][0][7].add(false, 60);  // tracklet 7's bad history
    context.tracklet_mask_state = &state;

    auto result = resolve_dot_assignment({subject}, candidates, context);

    REQUIRE(result.count(0) == 1);
    REQUIRE(result.at(0).resolved.size() == 1);
    REQUIRE(result.at(0).resolved[0].tracklet_id == 8);
}

TEST_CASE("resolve_dot_assignment: updates the winning candidate's tracklet mask history",
          "[dot_assignment][seg_mask]") {
    SubjectDotPredictions subject;
    subject.subject_id = 0;
    subject.predictions_by_camera[0][7] = make_prediction(15.0, 15.0);

    UnlabeledCandidate cand = make_candidate(0, 15.0, 15.0);  // inside the mask below
    cand.tracklet_id = 42;

    std::unordered_map<int, std::vector<UnlabeledCandidate>> candidates;
    candidates[0] = {cand};

    DotAssignmentContext context = make_context();
    context.dot_seg_mask_enabled = true;
    context.seg_mask_subject[0] = SegMaskSubjectConfig{"seg-run", 1};
    context.seg_masks_by_frame[{0, 0}] = make_mask(100, 100, 10, 10, 20, 20, /*label=*/1);
    TrackletMaskState state;
    context.tracklet_mask_state = &state;

    auto result = resolve_dot_assignment({subject}, candidates, context);
    REQUIRE(result.at(0).resolved.size() == 1);

    auto frac = state[0][0][42].fraction(1);
    REQUIRE(frac.has_value());
    REQUIRE(*frac == Catch::Approx(1.0));  // the winning candidate was inside the mask
}

// ---------------------------------------------------------------------------
// Keypoint candidates: KeypointClassModifier, the duplicate merge, and that each option of the
// assignment changes only its own modifier.
// ---------------------------------------------------------------------------

namespace {

UnlabeledCandidate make_keypoint_candidate(int camera_id, double px, double py, int keypoint_idx,
                                           double peak = 0.9) {
    UnlabeledCandidate c = make_candidate(camera_id, px, py);
    c.keypoint_idx = keypoint_idx;
    c.confidence = peak;
    c.crop_scale = 2.0;
    c.merge_radius_px = 3.0;
    return c;
}

}  // namespace

TEST_CASE(
    "KeypointClassModifier: a keypoint candidate pairs only with the marker bound to its keypoint",
    "[dot_assignment][kp_candidates]") {
    MarkerPrediction const prediction = make_prediction(100.0, 200.0);
    DotAssignmentContext context = make_context();
    context.subject_marker_keypoint[0] = {{7, 14}, {8, 19}};
    KeypointClassModifier const modifier;
    UnlabeledCandidate const left_hand = make_keypoint_candidate(0, 100.0, 200.0, 14);

    CHECK_FALSE(modifier.apply({0, 0, 7, &prediction}, left_hand, context).exclude);
    CHECK(modifier.apply({0, 0, 8, &prediction}, left_hand, context)
              .exclude);  // another keypoint's marker
    CHECK(modifier.apply({0, 0, 9, &prediction}, left_hand, context).exclude);  // a dot slot
    CHECK(modifier.apply({1, 0, 7, &prediction}, left_hand, context)
              .exclude);  // another subject's marker 7
    // A dot never takes a keypoint's marker, and takes a dot slot as before.
    UnlabeledCandidate const dot = make_candidate(0, 100.0, 200.0);
    CHECK(modifier.apply({0, 0, 7, &prediction}, dot, context).exclude);
    CHECK_FALSE(modifier.apply({0, 0, 9, &prediction}, dot, context).exclude);
    CHECK(modifier.apply({0, 0, 7, &prediction}, left_hand, context).factor == 1.0);
}

TEST_CASE(
    "default_cost_modifiers: the keypoint class is registered when a marker takes candidates, and "
    "each "
    "option adds only its own modifier",
    "[dot_assignment][kp_candidates]") {
    DotAssignmentContext context = make_context();
    REQUIRE(default_cost_modifiers(context).size() == 1);  // ownership alone, as for dots

    context.subject_marker_keypoint[0] = {{7, 14}};
    auto modifiers = default_cost_modifiers(context);
    REQUIRE(modifiers.size() == 2);
    CHECK(dynamic_cast<KeypointClassModifier*>(modifiers[0].get()) != nullptr);
    CHECK(dynamic_cast<CandidateOwnershipModifier*>(modifiers[1].get()) != nullptr);

    // Strict mask adherence: SegmentationMaskModifier and nothing else.
    DotAssignmentContext masked = context;
    masked.dot_seg_mask_enabled = true;
    masked.seg_mask_subject[0] = SegMaskSubjectConfig{"seg", 1};
    TrackletMaskState state;
    masked.tracklet_mask_state = &state;
    modifiers = default_cost_modifiers(masked);
    REQUIRE(modifiers.size() == 3);
    CHECK(dynamic_cast<SegmentationMaskModifier*>(modifiers[2].get()) != nullptr);

    // Multi-view agreement: CrossViewCorroborationModifier and nothing else.
    DotAssignmentContext agreeing = context;
    agreeing.dot_cross_view_corroboration_px = 12.0;
    agreeing.dot_corroboration_gate_multiplier = 4.0;
    agreeing.camera_fundamentals[(std::int64_t{0} << 32) | 1] = Eigen::Matrix3d::Identity();
    modifiers = default_cost_modifiers(agreeing);
    REQUIRE(modifiers.size() == 3);
    CHECK(dynamic_cast<CandidateOwnershipModifier*>(modifiers[1].get()) != nullptr);
    CHECK(dynamic_cast<CrossViewCorroborationModifier*>(modifiers[2].get()) != nullptr);
}

TEST_CASE(
    "resolve_dot_assignment: keypoint candidates take the nearest candidate of the marker's own "
    "keypoint",
    "[dot_assignment][kp_candidates]") {
    SubjectDotPredictions subject;
    subject.subject_id = 0;
    subject.predictions_by_camera[0][7] = make_prediction(100.0, 200.0, 4.0);  // keypoint 14
    subject.predictions_by_camera[0][8] =
        make_prediction(103.0, 200.0, 4.0);  // keypoint 19, 3 px away

    DotAssignmentContext context = make_context(5, 0.5);
    context.calib_noise_std = 5.0;
    context.subject_marker_keypoint[0] = {{7, 14}, {8, 19}};

    std::unordered_map<int, std::vector<UnlabeledCandidate>> candidates;
    candidates[0] = {
        make_keypoint_candidate(0, 101.0, 200.0, 19, 0.8),  // nearer to marker 7, but keypoint 19
        make_keypoint_candidate(0, 108.0, 200.0, 14, 0.6),  // the weaker maximum of keypoint 14
        make_keypoint_candidate(0, 103.5, 200.0, 19, 0.8),  // marker 8's best
    };

    auto result = resolve_dot_assignment({subject}, candidates, context);
    REQUIRE(result.count(0) == 1);
    auto const& resolved = result.at(0).resolved;
    REQUIRE(resolved.size() == 2);
    auto by_marker = [&](int marker_id) -> Observation const& {
        auto it = std::find_if(resolved.begin(), resolved.end(),
                               [&](Observation const& o) { return o.marker_id == marker_id; });
        REQUIRE(it != resolved.end());
        return *it;
    };
    // Marker 7 takes keypoint 14's only candidate, 8 px off, not the nearer keypoint 19 maximum.
    CHECK(by_marker(7).position.x() == Catch::Approx(108.0));
    CHECK(by_marker(8).position.x() == Catch::Approx(103.5));
    // The observation carries what the fixed observation of the keypoint would: its peak as
    // confidence and the crop scale for the noise model; no override.
    CHECK(by_marker(7).confidence == Catch::Approx(0.6));
    CHECK(by_marker(7).crop_scale == Catch::Approx(2.0));
    CHECK(by_marker(7).noise_std_override == 0.0);
}

TEST_CASE(
    "resolve_dot_assignment: the keypoint candidate's detection noise widens the gate like the "
    "filter's innovation",
    "[dot_assignment][kp_candidates]") {
    SubjectDotPredictions subject;
    subject.subject_id = 0;
    subject.predictions_by_camera[0][7] = make_prediction(100.0, 200.0, 2.0);
    DotAssignmentContext context = make_context();
    context.subject_marker_keypoint[0] = {{7, 14}};
    std::unordered_map<int, std::vector<UnlabeledCandidate>> candidates;
    candidates[0] = {
        make_keypoint_candidate(0, 112.0, 200.0, 14, 1.0)};  // 6 sigma of the state alone

    context.calib_noise_std = 0.0;
    CHECK(resolve_dot_assignment({subject}, candidates, context).empty());
    context.calib_noise_std = 8.0;  // sigma^2 = 4 + 64: 12^2 / 68 = 2.1, inside the gate
    CHECK(resolve_dot_assignment({subject}, candidates, context).size() == 1);
    // A dot keeps the state's covariance alone, whatever the noise setting.
    candidates[0] = {make_candidate(0, 112.0, 200.0)};
    DotAssignmentContext dots = make_context();
    dots.calib_noise_std = 8.0;
    CHECK(resolve_dot_assignment({subject}, candidates, dots).empty());
}

TEST_CASE("append_unique_candidates: keypoint candidates of one image point merge across subjects",
          "[dot_assignment][kp_candidates]") {
    std::vector<UnlabeledCandidate> pool;
    append_unique_candidates(pool,
                             {make_keypoint_candidate(0, 100.0, 200.0, 14),
                              make_keypoint_candidate(0, 300.0, 200.0, 14)},
                             0b01);
    // Subject 1 sees the first point 2.5 px away (within 3 px), another keypoint at the same place,
    // and a point of keypoint 14 well away.
    append_unique_candidates(pool,
                             {make_keypoint_candidate(0, 102.5, 200.0, 14),
                              make_keypoint_candidate(0, 100.0, 200.0, 19),
                              make_keypoint_candidate(0, 150.0, 200.0, 14)},
                             0b10);
    REQUIRE(pool.size() == 4);
    CHECK(pool[0].subject_mask == 0b11);                  // the union
    CHECK(pool[0].position.x() == Catch::Approx(100.0));  // the first keeps its position
    CHECK(pool[1].subject_mask == 0b01);
    CHECK(pool[2].keypoint_idx == 19);
    CHECK(pool[2].subject_mask == 0b10);
    CHECK(pool[3].subject_mask == 0b10);

    // Beyond the radius, in another frame, or another camera's: separate candidates.
    std::vector<UnlabeledCandidate> other;
    append_unique_candidates(other, {make_keypoint_candidate(0, 100.0, 200.0, 14)}, 0b01);
    UnlabeledCandidate later = make_keypoint_candidate(0, 100.0, 200.0, 14);
    later.frame_idx = 1;
    UnlabeledCandidate far = make_keypoint_candidate(0, 103.5, 200.0, 14);
    append_unique_candidates(other, {later, far}, 0b10);
    CHECK(other.size() == 3);
}

TEST_CASE("append_unique_candidates: the radius is the smaller of the two candidates'",
          "[dot_assignment][kp_candidates]") {
    std::vector<UnlabeledCandidate> pool;
    UnlabeledCandidate wide = make_keypoint_candidate(0, 100.0, 200.0, 14);
    wide.merge_radius_px = 8.0;
    append_unique_candidates(pool, {wide}, 0b01);
    UnlabeledCandidate near =
        make_keypoint_candidate(0, 106.0, 200.0, 14);  // 6 px: inside 8, outside 3
    near.merge_radius_px = 3.0;
    append_unique_candidates(pool, {near}, 0b10);
    CHECK(pool.size() == 2);
    UnlabeledCandidate wide2 = make_keypoint_candidate(0, 106.0, 200.0, 14);
    wide2.merge_radius_px = 8.0;
    append_unique_candidates(pool, {wide2}, 0b100);
    CHECK(pool.size() == 2);
    CHECK(pool[0].subject_mask == 0b101);
}

TEST_CASE(
    "resolve_dot_assignment: without mask or agreement a keypoint candidate wins by prediction "
    "alone",
    "[dot_assignment][kp_candidates]") {
    // Two candidates of one keypoint; the options off, the one nearer the prediction wins whatever
    // its tracklet or position in the mask. Turning on corroboration changes only a corroborated
    // pair's cost.
    SubjectDotPredictions subject;
    subject.subject_id = 0;
    subject.predictions_by_camera[0][7] = make_prediction(100.0, 200.0, 4.0);
    DotAssignmentContext context = make_context();
    context.subject_marker_keypoint[0] = {{7, 14}};
    context.calib_noise_std = 5.0;

    UnlabeledCandidate near = make_keypoint_candidate(0, 101.0, 200.0, 14);
    near.tracklet_id = 1;
    UnlabeledCandidate far = make_keypoint_candidate(0, 108.0, 200.0, 14);
    far.tracklet_id = 2;
    std::unordered_map<int, std::vector<UnlabeledCandidate>> candidates;
    candidates[0] = {far, near};

    auto plain = resolve_dot_assignment({subject}, candidates, context);
    REQUIRE(plain.at(0).resolved.size() == 1);
    CHECK(plain.at(0).resolved[0].tracklet_id == 1);

    // A mask enabled but no subject identity or history: the modifier is not even registered.
    DotAssignmentContext no_identity = context;
    no_identity.dot_seg_mask_enabled = true;
    auto same = resolve_dot_assignment({subject}, candidates, no_identity);
    REQUIRE(same.at(0).resolved.size() == 1);
    CHECK(same.at(0).resolved[0].position.x() == Catch::Approx(101.0));
}

TEST_CASE("resolve_dot_assignment: at equal distance the stronger keypoint candidate wins",
          "[dot_assignment][kp_candidates]") {
    // Symmetric about the prediction; the weak maximum's wider detection noise gives it a wider
    // covariance. A cost on the squared Mahalanobis distance alone prefers the weak one: its
    // distance is divided by more.
    SubjectDotPredictions subject;
    subject.subject_id = 0;
    subject.predictions_by_camera[0][7] = make_prediction(100.0, 200.0, 4.0);
    DotAssignmentContext context = make_context();
    context.subject_marker_keypoint[0] = {{7, 14}};
    context.calib_noise_std = 5.0;

    UnlabeledCandidate strong = make_keypoint_candidate(0, 103.0, 200.0, 14, 0.9);
    strong.tracklet_id = 1;
    UnlabeledCandidate weak = make_keypoint_candidate(0, 97.0, 200.0, 14, 0.3);
    weak.tracklet_id = 2;
    std::unordered_map<int, std::vector<UnlabeledCandidate>> candidates;
    candidates[0] = {weak, strong};

    for (double const peak_weight : {0.0, 1.0, 3.0}) {
        context.kp_candidate_peak_weight = peak_weight;
        auto result = resolve_dot_assignment({subject}, candidates, context);
        REQUIRE(result.at(0).resolved.size() == 1);
        CHECK(result.at(0).resolved[0].tracklet_id == 1);
    }
}

TEST_CASE("resolve_dot_assignment: the likelihood terms leave the gate on the distance alone",
          "[dot_assignment][kp_candidates]") {
    SubjectDotPredictions subject;
    subject.subject_id = 0;
    subject.predictions_by_camera[0][7] = make_prediction(100.0, 200.0, 4.0);
    DotAssignmentContext context = make_context();
    context.subject_marker_keypoint[0] = {{7, 14}};
    context.calib_noise_std = 5.0;
    context.kp_candidate_peak_weight = 5.0;  // a peak above 1 makes the term negative

    // Far outside the gate, however strong; and a near one that passes.
    std::unordered_map<int, std::vector<UnlabeledCandidate>> far_only;
    far_only[0] = {make_keypoint_candidate(0, 160.0, 200.0, 14, 4.0)};
    CHECK(resolve_dot_assignment({subject}, far_only, context).count(0) == 0);

    std::unordered_map<int, std::vector<UnlabeledCandidate>> both;
    both[0] = {make_keypoint_candidate(0, 160.0, 200.0, 14, 4.0),
               make_keypoint_candidate(0, 102.0, 200.0, 14, 0.2)};
    auto result = resolve_dot_assignment({subject}, both, context);
    REQUIRE(result.at(0).resolved.size() == 1);
    CHECK(result.at(0).resolved[0].position.x() == Catch::Approx(102.0));
}

TEST_CASE("resolve_dot_assignment: the keypoint cost settings do not change a dot-only assignment",
          "[dot_assignment][kp_candidates]") {
    SubjectDotPredictions a;
    a.subject_id = 0;
    a.predictions_by_camera[0][1] = make_prediction(100.0, 100.0, 5.0);
    a.predictions_by_camera[0][2] = make_prediction(120.0, 100.0, 5.0);
    SubjectDotPredictions b;
    b.subject_id = 1;
    b.predictions_by_camera[0][1] = make_prediction(103.0, 100.0, 5.0);

    UnlabeledCandidate c1 = make_candidate(0, 101.0, 100.0);
    c1.confidence = 3.0;
    UnlabeledCandidate c2 = make_candidate(0, 121.0, 101.0);
    c2.confidence = 0.1;
    UnlabeledCandidate c3 = make_candidate(0, 400.0, 400.0);
    std::unordered_map<int, std::vector<UnlabeledCandidate>> candidates;
    candidates[0] = {c1, c2, c3};

    auto const base = resolve_dot_assignment({a, b}, candidates, make_context());
    DotAssignmentContext context = make_context();
    context.kp_candidate_peak_weight = 2.0;
    context.kp_candidate_tracklet_multiplier = 4.0;
    auto const changed = resolve_dot_assignment({a, b}, candidates, context);

    REQUIRE(changed.size() == base.size());
    for (auto const& [subject_id, expected] : base) {
        REQUIRE(changed.at(subject_id).resolved.size() == expected.resolved.size());
        for (size_t i = 0; i < expected.resolved.size(); ++i) {
            CHECK(changed.at(subject_id).resolved[i].marker_id == expected.resolved[i].marker_id);
            CHECK(changed.at(subject_id).resolved[i].position == expected.resolved[i].position);
        }
    }
    CHECK_FALSE(base.empty());
}

TEST_CASE(
    "resolve_dot_assignment: tracklet continuity of a keypoint candidate is per slot and keypoint",
    "[dot_assignment][kp_candidates]") {
    SubjectDotPredictions subject;
    subject.subject_id = 0;
    subject.predictions_by_camera[0][7] = make_prediction(100.0, 200.0, 4.0);
    subject.predictions_by_camera[0][8] = make_prediction(100.0, 300.0, 4.0);
    DotAssignmentContext context = make_context();
    context.subject_marker_keypoint[0] = {{7, 14}, {8, 19}};
    context.calib_noise_std = 5.0;
    context.prev_tracklet_ids[0][0][7] = 5;
    context.prev_tracklet_ids[0][0][8] = 6;

    // 24 px from the prediction: 12.3 beyond the gate unmodified, 6.1 with a factor of 2.
    UnlabeledCandidate continues = make_keypoint_candidate(0, 124.0, 200.0, 14);
    continues.tracklet_id = 5;
    UnlabeledCandidate other_keypoint = make_keypoint_candidate(0, 124.0, 300.0, 19);
    other_keypoint.tracklet_id = 5;  // not the tracklet of marker 8's previous step
    std::unordered_map<int, std::vector<UnlabeledCandidate>> candidates;
    candidates[0] = {continues, other_keypoint};

    CHECK(resolve_dot_assignment({subject}, candidates, context).count(0) == 0);

    context.kp_candidate_tracklet_multiplier = 2.0;
    auto result = resolve_dot_assignment({subject}, candidates, context);
    REQUIRE(result.at(0).resolved.size() == 1);
    CHECK(result.at(0).resolved[0].marker_id == 7);

    // The dot multiplier does not apply to a keypoint candidate.
    context.kp_candidate_tracklet_multiplier = 1.0;
    context.dot_tracklet_gate_multiplier = 2.0;
    CHECK(resolve_dot_assignment({subject}, candidates, context).count(0) == 0);
}

TEST_CASE("SegmentationMaskModifier: each candidate is judged with the mask of its own frame",
          "[dot_assignment][seg_mask]") {
    DotAssignmentContext context = make_context();
    context.seg_mask_subject[0] = SegMaskSubjectConfig{"seg-run", 1};
    context.dot_seg_mask_dilate_px = 0.0;
    context.dot_seg_mask_hard_distance_px = 5.0;
    // The subject moves between two frames of one camera.
    context.seg_masks_by_frame[{0, 7}] = make_mask(200, 200, 10, 10, 20, 20, /*label=*/1);
    context.seg_masks_by_frame[{0, 8}] = make_mask(200, 200, 110, 110, 120, 120, /*label=*/1);
    TrackletMaskState state;
    context.tracklet_mask_state = &state;
    auto pred = make_prediction(0.0, 0.0);
    SegmentationMaskModifier modifier;

    for (auto const& [frame, position, excluded] :
         {std::tuple{7, 15.0, false}, std::tuple{7, 115.0, true}, std::tuple{8, 15.0, true},
          std::tuple{8, 115.0, false}, std::tuple{9, 15.0, false}}) {
        UnlabeledCandidate cand = make_candidate(0, position, position);
        cand.frame_idx = frame;
        CAPTURE(frame, position);
        REQUIRE(modifier.apply(make_slot(0, 0, 7, pred), cand, context).exclude == excluded);
    }
}

// ---------------------------------------------------------------------------
// Dot settings of one subject (DotAssignmentContext::subject_dot).
// ---------------------------------------------------------------------------

TEST_CASE("resolve_dot_assignment: each subject's dots pass its own gate", "[dot_assignment]") {
    // Each candidate lies 4 px from its slot (std 2 px): squared Mahalanobis distance 4.
    SubjectDotPredictions person{0, {}};
    person.predictions_by_camera[0][1] = make_prediction(100.0, 200.0);
    SubjectDotPredictions object{1, {}};
    object.predictions_by_camera[0][2] = make_prediction(500.0, 200.0);
    std::unordered_map<int, std::vector<UnlabeledCandidate>> candidates;
    candidates[0] = {make_candidate(0, 104.0, 200.0), make_candidate(0, 504.0, 200.0)};

    DotAssignmentContext context = make_context();  // general gate 9.21
    context.subject_dot[1].gate_mahalanobis = 1.0;
    auto result = resolve_dot_assignment({person, object}, candidates, context);
    REQUIRE(result[0].resolved.size() == 1);
    REQUIRE(result[1].resolved.empty());

    // A looser gate of its own, with the general one tight.
    context.gate_mahalanobis = 1.0;
    context.subject_dot[1].gate_mahalanobis = 9.21;
    result = resolve_dot_assignment({person, object}, candidates, context);
    REQUIRE(result[0].resolved.empty());
    REQUIRE(result[1].resolved.size() == 1);
}

TEST_CASE("resolve_dot_assignment: a tight-gated slot does not take a candidate past its gate",
          "[dot_assignment]") {
    // One candidate, squared distance 4 from the object's slot and 6.25 from the person's. The
    // object's is nearer but fails its gate, so the person's slot gets it.
    SubjectDotPredictions person{0, {}};
    person.predictions_by_camera[0][1] = make_prediction(109.0, 200.0);
    SubjectDotPredictions object{1, {}};
    object.predictions_by_camera[0][2] = make_prediction(100.0, 200.0);
    std::unordered_map<int, std::vector<UnlabeledCandidate>> candidates;
    candidates[0] = {make_candidate(0, 104.0, 200.0)};

    DotAssignmentContext context = make_context();
    context.subject_dot[1].gate_mahalanobis = 1.0;
    auto result = resolve_dot_assignment({person, object}, candidates, context);
    REQUIRE(result[0].resolved.size() == 1);
    REQUIRE(result[1].resolved.empty());
}

TEST_CASE("resolve_dot_assignment: a subject's dot noise and outlier limit mark its observations",
          "[dot_assignment]") {
    SubjectDotPredictions person{0, {}};
    person.predictions_by_camera[0][1] = make_prediction(100.0, 200.0);
    SubjectDotPredictions object{1, {}};
    object.predictions_by_camera[0][2] = make_prediction(500.0, 200.0);
    object.predictions_by_camera[0][3] = make_prediction(900.0, 200.0);
    std::unordered_map<int, std::vector<UnlabeledCandidate>> candidates;
    candidates[0] = {make_candidate(0, 100.0, 200.0), make_candidate(0, 500.0, 200.0),
                     make_streak_candidate(0, 900.0, 200.0, 6.0, 1.0, 0.0)};

    DotAssignmentContext context = make_context();
    context.calib_noise_std = 25.0;
    context.subject_dot[1].noise_std = 5.0;
    context.subject_dot[1].outlier_threshold = 20.0;
    context.dot_camera_noise_scale[0] = 2.0;
    auto result = resolve_dot_assignment({person, object}, candidates, context);

    REQUIRE(result[0].resolved.size() == 1);
    CHECK(result[0].resolved[0].noise_std_override == Catch::Approx(50.0));
    CHECK(result[0].resolved[0].outlier_threshold_override == 0.0);

    REQUIRE(result[1].resolved.size() == 2);
    for (Observation const& obs : result[1].resolved) {
        double const expected = obs.marker_id == 2 ? 10.0 : 2.0 * (5.0 + 6.0 / std::sqrt(12.0));
        CHECK(obs.noise_std_override == Catch::Approx(expected));
        CHECK(obs.outlier_threshold_override == 20.0);
    }
}

// ---------------------------------------------------------------------------
// Backface culling of an articulated subject's dot slots
// (TrackerConfig::dot_backface_cull_deg).
// ---------------------------------------------------------------------------

TEST_CASE("Tracker: a dot slot facing away from the camera is predicted only when culling is off",
          "[dot_assignment][backface]") {
    auto skeleton = std::make_shared<Skeleton>();
    uint32_t const root = skeleton->add_joint("root", std::nullopt, JointType::FIXED);
    skeleton->add_joint("arm", root, JointType::REVOLUTE, Eigen::Vector3d(0.3, 0.0, 0.0));
    skeleton->add_input_track("dots", "unlabeled_points");
    // The camera sits at z = -2 looking along +z: a normal along -z faces it.
    uint32_t const front = skeleton->add_marker("front", root, Eigen::Vector3d(0.05, 0.0, 0.0),
                                                std::nullopt, "dots", "front");
    uint32_t const back = skeleton->add_marker("back", root, Eigen::Vector3d(0.05, 0.1, 0.0),
                                               std::nullopt, "dots", "back");
    skeleton->markers()[front].normal = Eigen::Vector3d(0.0, 0.0, -1.0);
    skeleton->markers()[back].normal = Eigen::Vector3d(0.0, 0.0, 1.0);
    REQUIRE_FALSE(skeleton->is_rigid_body());

    std::unordered_map<int, Camera> cameras;
    cameras.emplace(0, make_test_camera(0, 0.0));

    auto const predicted = [&](double cull_deg, bool all_cameras) {
        TrackerConfig config;
        config.dot_backface_cull_deg = cull_deg;
        Tracker tracker(skeleton, cameras, config);
        State state(Eigen::Vector3d::Zero(), Eigen::Quaterniond::Identity(),
                    Eigen::VectorXd::Zero(1), Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero(),
                    Eigen::VectorXd::Zero(1));
        tracker.initialize_from_state(state, 0.0);
        tracker.predict_step(1.0 / 30.0);
        auto const per_camera = all_cameras
                                    ? tracker.predict_dot_slot_predictions_all_cameras({0}).at(0)
                                    : tracker.predict_dot_slot_predictions(0);
        std::set<int> ids;
        for (auto const& entry : per_camera) {
            ids.insert(entry.first);
        }
        return ids;
    };

    for (bool const all_cameras : {false, true}) {
        CHECK(predicted(0.0, all_cameras) ==
              std::set<int>{static_cast<int>(front), static_cast<int>(back)});
        CHECK(predicted(90.0, all_cameras) == std::set<int>{static_cast<int>(front)});
        // Wide enough to keep a slot facing straight away.
        CHECK(predicted(180.0, all_cameras) ==
              std::set<int>{static_cast<int>(front), static_cast<int>(back)});
    }
}
