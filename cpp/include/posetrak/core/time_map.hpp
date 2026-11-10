// SPDX-FileCopyrightText: 2026 Harri Kaimio
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <nlohmann/json.hpp>

#include <map>
#include <mutex>
#include <string>
#include <vector>

namespace posetrak {
std::string frame_ledger_bytes(nlohmann::json const& ledger);
std::string frame_ledger_id(nlohmann::json const& ledger);
/// Native-frame policy map. Results retain validity and reference metadata.
/// No query falls back to nominal FPS or assumes a foreign decoder's ordinal.
class TimeMap {
   public:
    explicit TimeMap(nlohmann::json document);
    nlohmann::json const& document() const { return document_; }
    nlohmann::json address(std::string const& video, int ordinal) const;
    nlohmann::json time_for_frame(nlohmann::json const& address,
                                  nlohmann::json const& policy = nlohmann::json::object()) const;
    nlohmann::json
    time_for_observation(nlohmann::json const& address, nlohmann::json const& location,
                         nlohmann::json const& policy = nlohmann::json::object()) const;
    nlohmann::json frame_at_time(std::string const& video, double time,
                                 std::string const& selection = "nearest",
                                 nlohmann::json const& location = nullptr,
                                 nlohmann::json const& policy = nlohmann::json::object()) const;

   private:
    nlohmann::json document_;
    struct InverseTable {
        std::vector<double> times;
        std::vector<nlohmann::json> estimates;
    };
    mutable std::map<std::string, std::vector<InverseTable>> inverse_cache_;
    mutable std::mutex inverse_mutex_;
};
}  // namespace posetrak
