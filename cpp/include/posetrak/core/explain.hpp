// SPDX-FileCopyrightText: 2026 Harri Kaimio
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <array>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>

namespace posetrak {

/// Explanation topics: tables that explain a run's decisions and are large enough to be written
/// only when asked for (tracker_configs.explain, TOML `tracking.explain`, `--explain`).
///
/// Adding a topic: append its name to kExplainTopics (and to posetrak.tracker.explain.TOPICS in
/// Python), write its table where the data arises under `explain.has("<name>")`, and give the
/// table a reader that says "not recorded; run with --explain <name>" for a run with no rows.
inline constexpr std::array<std::string_view, 1> kExplainTopics = {"dots"};

/// The topics of one run; empty = none.
class ExplainTopics {
   public:
    /// Parse a comma list of topic names; "all" stands for every topic, an empty text for none.
    /// @throws std::runtime_error naming the known topics if a name is unknown.
    static ExplainTopics parse(std::string const& text) {
        ExplainTopics result;
        size_t pos = 0;
        while (pos <= text.size()) {
            size_t end = text.find(',', pos);
            if (end == std::string::npos)
                end = text.size();
            std::string name = text.substr(pos, end - pos);
            name.erase(std::remove(name.begin(), name.end(), ' '), name.end());
            pos = end + 1;
            if (name.empty())
                continue;
            if (name == "all") {
                result.names_.insert(kExplainTopics.begin(), kExplainTopics.end());
            } else if (std::find(kExplainTopics.begin(), kExplainTopics.end(), name) !=
                       kExplainTopics.end()) {
                result.names_.insert(name);
            } else {
                std::string known = "all";
                for (auto topic : kExplainTopics)
                    known += ", " + std::string(topic);
                throw std::runtime_error("unknown explain topic '" + name +
                                         "'; known topics: " + known);
            }
        }
        return result;
    }

    bool has(std::string_view topic) const { return names_.count(std::string(topic)) != 0; }

   private:
    std::set<std::string, std::less<>> names_;
};

}  // namespace posetrak
