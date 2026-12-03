// SPDX-FileCopyrightText: 2026 Harri Kaimio
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <posetrak/core/sync_types.hpp>

#include <nlohmann/json.hpp>

#include <map>
#include <thread>
#include <tuple>

namespace posetrak {
/// Canonical content digest at a wire/storage boundary; never a per-frame query.
std::string canonical_content_id(nlohmann::json const& value);
std::string frame_ledger_bytes(nlohmann::json const& ledger);
std::string frame_ledger_id(nlohmann::json const& ledger);
nlohmann::json to_wire(FrameAddress const& value);
nlohmann::json to_wire(TimeEstimate const& value);

/// @brief Wire boundary and worker-owned evaluator of an immutable timing snapshot.
class TimeMap {
   public:
    explicit TimeMap(nlohmann::json document, std::string config_id = {});
    explicit TimeMap(std::shared_ptr<ParsedTimeMap const> snapshot, std::string config_id = {});
    std::shared_ptr<ParsedTimeMap const> const& snapshot() const { return snapshot_; }
    std::string const& config_id() const { return config_id_; }
    std::vector<VideoTiming> const& videos() const { return snapshot_->videos; }
    TimingPolicy const& policy() const { return snapshot_->policy; }
    VideoTiming const* video(std::string const& id) const;
    FrameAddress canonical_address(std::string const& video, int ordinal) const;
    TimeEstimate estimate_frame(FrameAddress const&, TimingPolicy const* = nullptr) const;
    TimeEstimate estimate_observation(FrameAddress const&, ImageLocation const&,
                                      TimingPolicy const* = nullptr) const;
    TimeEstimate estimate_at_time(std::string const&, double,
                                  SelectionMode = SelectionMode::Nearest,
                                  std::optional<ImageLocation> const& = std::nullopt,
                                  TimingPolicy const* = nullptr) const;

    // Explicit compatibility serialization adapters. Typed measurement loops do not call them.
    nlohmann::json document() const;
    nlohmann::json address(std::string const&, int) const;
    nlohmann::json time_for_frame(nlohmann::json const&,
                                  nlohmann::json const& = nlohmann::json::object()) const;
    nlohmann::json time_for_observation(nlohmann::json const&, nlohmann::json const&,
                                        nlohmann::json const& = nlohmann::json::object()) const;
    nlohmann::json frame_at_time(std::string const&, double, std::string const& = "nearest",
                                 nlohmann::json const& = nullptr,
                                 nlohmann::json const& = nlohmann::json::object()) const;

   private:
    std::shared_ptr<ParsedTimeMap const> snapshot_;
    std::string config_id_;
    std::thread::id worker_id_;
    struct InverseTable {
        std::vector<double> times;
        std::vector<TimeEstimate> estimates;
    };
    using InverseKey = std::tuple<std::string, PolicyData, std::optional<ImageLocationData>>;
    // Bounded mutable scratch belongs to this worker evaluator, never the shared snapshot.
    mutable std::map<InverseKey, std::vector<InverseTable>> inverse_cache_;
};
}  // namespace posetrak
