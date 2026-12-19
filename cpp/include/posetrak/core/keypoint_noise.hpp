// SPDX-FileCopyrightText: 2026 Harri Kaimio
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <nlohmann/json.hpp>

#include <map>
#include <optional>
#include <string>
#include <vector>

namespace posetrak {

/// @brief Measurement noise of detected keypoints as a table learned from marker runs
/// (TrackerConfig::keypoint_noise_model).
///
/// The default keypoint noise is (pose_noise_std * crop_scale + calib_noise_std) / confidence:
/// the same for every keypoint and inversely proportional to confidence. Measured against poses
/// driven by reflective dots, the error of a detector's keypoints grows much faster than 1/conf
/// at low confidence (SOMA-77 body: 0.1 % outliers above confidence 4.5, 25-96 % below 3), differs
/// between keypoints by a factor of about 2, and on hand21 hardly depends on confidence. The table
/// gives, per keypoint class (a group of keypoints sharing one confidence scale, such as the
/// body or the hand crop's keypoints), a noise per confidence bin with a part that grows with the
/// crop scale and a constant part, a per-keypoint factor, and a minimum confidence:
///
///     sigma_px = factor * (sigma_scale_px[bin] * crop_scale + sigma_const_px[bin])
///
/// A keypoint below its class's min_confidence, or in a bin whose sigma_scale_px is null (a bin
/// that is mostly outliers), is not used. Keypoints are named by their model-qualified landmark
/// (Marker::landmark, e.g. "soma77:LeftHand"), so one table serves every skeleton of a detector;
/// a keypoint the table does not name keeps the default formula.
///
/// JSON form:
///
///     {"classes": {"body": {"confidence_edges": [2, 3, 4],          // bins <2, 2-3, 3-4, >=4
///                           "sigma_scale_px": [null, 9.0, 6.5, 4.0],
///                           "sigma_const_px": [0, 4.0, 3.0, 2.0],
///                           "min_confidence": 2.0}},
///      "keypoints": {"soma77:Chest": {"class": "body", "factor": 1.3}},
///      "fitted_from": {...}}                                         // provenance, not read here
class KeypointNoiseModel {
   public:
    struct Class {
        std::vector<double> confidence_edges;  ///< Increasing bin edges; n edges make n + 1 bins
        /// Per bin: px per unit crop scale; nullopt = the bin's keypoints are not used.
        std::vector<std::optional<double>> sigma_scale_px;
        std::vector<double> sigma_const_px;  ///< Per bin: constant px
        double min_confidence = 0.0;         ///< Keypoints below are not used
    };
    struct Keypoint {
        std::string class_name;
        double factor = 1.0;
    };

    /// @brief Parses and validates the JSON form; throws std::invalid_argument when malformed.
    static KeypointNoiseModel from_json(nlohmann::json const& j);
    /// @brief Parses a JSON string; an empty string gives nullopt.
    static std::optional<KeypointNoiseModel> parse(std::string const& text);

    /// @brief The table's entry for a landmark, or nullptr when the table does not name it.
    Keypoint const* find(std::string const& landmark) const;

    /// @brief Noise std (px) of a keypoint, or nullopt when it is not to be used.
    std::optional<double> sigma_px(Keypoint const& keypoint, double confidence,
                                   double crop_scale) const;

    std::map<std::string, Class> const& classes() const { return classes_; }
    std::map<std::string, Keypoint> const& keypoints() const { return keypoints_; }

   private:
    std::map<std::string, Class> classes_;
    std::map<std::string, Keypoint> keypoints_;
};

/// @brief Noise std (px) of a child-minus-parent pixel difference (PAIR_DIFF) whose child and
/// parent have position noise @p child_sigma_px and @p parent_sigma_px.
///
/// The calibration error is common to both points and cancels in the difference; what is left
/// is the pose part of the larger of the two, sqrt(2) times. With the default formula for both
/// this equals pose_noise_std * sqrt(2) * crop_scale / min(confidence).
double pair_diff_sigma_px(double child_sigma_px, double parent_sigma_px, double crop_scale,
                          double pose_noise_std, double calib_noise_std);

}  // namespace posetrak
