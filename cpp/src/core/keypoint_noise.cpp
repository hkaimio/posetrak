// SPDX-FileCopyrightText: 2026 Harri Kaimio
//
// SPDX-License-Identifier: Apache-2.0

#include "posetrak/core/keypoint_noise.hpp"

#include <fmt/core.h>

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace posetrak {

namespace {

double finite_number(nlohmann::json const& v, std::string const& what) {
    if (!v.is_number() || !std::isfinite(v.get<double>()))
        throw std::invalid_argument(fmt::format("keypoint noise model: {} must be a number", what));
    return v.get<double>();
}

}  // namespace

KeypointNoiseModel KeypointNoiseModel::from_json(nlohmann::json const& j) {
    if (!j.is_object() || !j.contains("classes") || !j["classes"].is_object())
        throw std::invalid_argument("keypoint noise model: needs a \"classes\" object");
    KeypointNoiseModel model;
    for (auto const& [name, c] : j["classes"].items()) {
        Class cls;
        for (auto const& e : c.value("confidence_edges", nlohmann::json::array()))
            cls.confidence_edges.push_back(finite_number(e, name + " confidence_edges"));
        if (!std::is_sorted(cls.confidence_edges.begin(), cls.confidence_edges.end()) ||
            std::adjacent_find(cls.confidence_edges.begin(), cls.confidence_edges.end()) !=
                cls.confidence_edges.end())
            throw std::invalid_argument(
                fmt::format("keypoint noise model: {} confidence_edges must be increasing", name));
        size_t const n_bins = cls.confidence_edges.size() + 1;
        auto const scale = c.value("sigma_scale_px", nlohmann::json::array());
        auto const constant = c.value("sigma_const_px", nlohmann::json::array());
        if (scale.size() != n_bins || constant.size() != n_bins)
            throw std::invalid_argument(fmt::format(
                "keypoint noise model: {} needs {} sigma_scale_px and sigma_const_px values "
                "(one per bin)",
                name, n_bins));
        for (size_t b = 0; b < n_bins; ++b) {
            double const k = finite_number(constant[b], name + " sigma_const_px");
            std::optional<double> s;
            if (!scale[b].is_null())
                s = finite_number(scale[b], name + " sigma_scale_px");
            if (k < 0.0 || (s && (*s < 0.0 || *s + k <= 0.0)))
                throw std::invalid_argument(
                    fmt::format("keypoint noise model: {} bin {} needs a positive sigma", name, b));
            cls.sigma_scale_px.push_back(s);
            cls.sigma_const_px.push_back(k);
        }
        if (c.contains("min_confidence"))
            cls.min_confidence = finite_number(c["min_confidence"], name + " min_confidence");
        model.classes_.emplace(name, std::move(cls));
    }
    auto const keypoints = j.value("keypoints", nlohmann::json::object());
    for (auto const& [landmark, k] : keypoints.items()) {
        Keypoint kp;
        kp.class_name = k.value("class", "");
        if (!model.classes_.count(kp.class_name))
            throw std::invalid_argument(fmt::format(
                "keypoint noise model: {} names unknown class '{}'", landmark, kp.class_name));
        if (k.contains("factor"))
            kp.factor = finite_number(k["factor"], landmark + " factor");
        if (!(kp.factor > 0.0))
            throw std::invalid_argument(
                fmt::format("keypoint noise model: {} factor must be > 0", landmark));
        model.keypoints_.emplace(landmark, std::move(kp));
    }
    return model;
}

std::optional<KeypointNoiseModel> KeypointNoiseModel::parse(std::string const& text) {
    if (text.empty())
        return std::nullopt;
    nlohmann::json j;
    try {
        j = nlohmann::json::parse(text);
    } catch (nlohmann::json::parse_error const& e) {
        throw std::invalid_argument(fmt::format("keypoint noise model: {}", e.what()));
    }
    return from_json(j);
}

KeypointNoiseModel::Keypoint const* KeypointNoiseModel::find(std::string const& landmark) const {
    auto const it = keypoints_.find(landmark);
    return it == keypoints_.end() ? nullptr : &it->second;
}

std::optional<double> KeypointNoiseModel::sigma_px(Keypoint const& keypoint, double confidence,
                                                   double crop_scale) const {
    Class const& cls = classes_.at(keypoint.class_name);
    if (confidence < cls.min_confidence)
        return std::nullopt;
    auto const bin = static_cast<size_t>(
        std::upper_bound(cls.confidence_edges.begin(), cls.confidence_edges.end(), confidence) -
        cls.confidence_edges.begin());
    if (!cls.sigma_scale_px[bin])
        return std::nullopt;
    return keypoint.factor * (*cls.sigma_scale_px[bin] * crop_scale + cls.sigma_const_px[bin]);
}

double pair_diff_sigma_px(double child_sigma_px, double parent_sigma_px, double crop_scale,
                          double pose_noise_std, double calib_noise_std) {
    double const pose = pose_noise_std * crop_scale;
    double const pose_share = pose + calib_noise_std > 0.0 ? pose / (pose + calib_noise_std) : 1.0;
    return std::sqrt(2.0) * std::max(child_sigma_px, parent_sigma_px) * pose_share;
}

}  // namespace posetrak
