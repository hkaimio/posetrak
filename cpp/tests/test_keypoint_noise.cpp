// SPDX-FileCopyrightText: 2026 Harri Kaimio
//
// SPDX-License-Identifier: Apache-2.0

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include "posetrak/core/keypoint_noise.hpp"
#include "posetrak/core/observation.hpp"
#include <algorithm>
#include <cmath>

using namespace posetrak;

namespace {

KeypointNoiseModel sample() {
    return KeypointNoiseModel::from_json(nlohmann::json::parse(R"({
        "classes": {
            "body": {"confidence_edges": [2, 3, 4], "sigma_scale_px": [null, 9.0, 6.0, 4.0],
                     "sigma_const_px": [0, 6.0, 4.0, 2.0], "min_confidence": 1.0},
            "hand21": {"confidence_edges": [], "sigma_scale_px": [5.0], "sigma_const_px": [0]}},
        "keypoints": {"soma77:Chest": {"class": "body", "factor": 1.5},
                      "soma77:LeftFoot": {"class": "body"},
                      "hand21:left_index_1": {"class": "hand21", "factor": 0.8}},
        "fitted_from": {"reference_run": "r"}})"));
}

}  // namespace

TEST_CASE("Keypoint noise table: bins, factor, crop scale and dropped keypoints",
          "[keypoint_noise]") {
    auto const model = sample();
    auto const& chest = *model.find("soma77:Chest");
    auto const& foot = *model.find("soma77:LeftFoot");
    CHECK(model.find("soma77:Head") == nullptr);
    CHECK(foot.factor == 1.0);

    CHECK_FALSE(model.sigma_px(chest, 0.5, 2.0).has_value());  // below min_confidence
    CHECK_FALSE(model.sigma_px(chest, 1.5, 2.0).has_value());  // a dropped bin
    CHECK(*model.sigma_px(chest, 2.0, 2.0) == Catch::Approx(1.5 * (9.0 * 2.0 + 6.0)));
    CHECK(*model.sigma_px(chest, 3.5, 1.0) == Catch::Approx(1.5 * (6.0 + 4.0)));
    CHECK(*model.sigma_px(foot, 4.0, 3.0) == Catch::Approx(4.0 * 3.0 + 2.0));
    CHECK(*model.sigma_px(foot, 99.0, 3.0) == Catch::Approx(4.0 * 3.0 + 2.0));
    auto const& index = *model.find("hand21:left_index_1");
    CHECK(*model.sigma_px(index, 0.05, 2.0) == Catch::Approx(0.8 * 10.0));  // one bin, no floor
}

TEST_CASE("Keypoint noise table: malformed tables are refused", "[keypoint_noise]") {
    auto refuse = [](char const* text, char const* why) {
        CHECK_THROWS_WITH(KeypointNoiseModel::parse(text), Catch::Matchers::ContainsSubstring(why));
    };
    CHECK_FALSE(KeypointNoiseModel::parse("").has_value());
    refuse("{", "keypoint noise model");
    refuse(R"({"keypoints": {}})", "classes");
    refuse(R"({"classes": {"b": {"confidence_edges": [3, 2], "sigma_scale_px": [1, 1, 1],
               "sigma_const_px": [0, 0, 0]}}})",
           "increasing");
    refuse(R"({"classes": {"b": {"confidence_edges": [3], "sigma_scale_px": [1],
               "sigma_const_px": [0]}}})",
           "one per bin");
    refuse(R"({"classes": {"b": {"sigma_scale_px": [0], "sigma_const_px": [0]}}})",
           "positive sigma");
    refuse(R"({"classes": {"b": {"sigma_scale_px": [1], "sigma_const_px": [0]}},
               "keypoints": {"x": {"class": "c"}}})",
           "unknown class");
    refuse(R"({"classes": {"b": {"sigma_scale_px": [1], "sigma_const_px": [0]}},
               "keypoints": {"x": {"class": "b", "factor": 0}}})",
           "factor");
}

TEST_CASE("Pair difference noise equals the default pair formula for default-formula points",
          "[keypoint_noise]") {
    double const ep = 13.0, ec = 25.0, scale = 2.5, conf_child = 4.0, conf_parent = 3.0;
    Observation child, parent;
    child.crop_scale = parent.crop_scale = scale;
    child.confidence = conf_child;
    parent.confidence = conf_parent;
    double const pair = pair_diff_sigma_px(child.measurement_noise_std(ep, ec),
                                           parent.measurement_noise_std(ep, ec), scale, ep, ec);
    CHECK(pair == Catch::Approx(ep * std::sqrt(2.0) * scale / std::min(conf_child, conf_parent)));
    // Without a calibration error the whole noise is the pose part.
    CHECK(pair_diff_sigma_px(10.0, 4.0, 1.0, 13.0, 0.0) == Catch::Approx(10.0 * std::sqrt(2.0)));
}
