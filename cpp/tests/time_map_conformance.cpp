// SPDX-FileCopyrightText: 2026 Harri Kaimio
// SPDX-License-Identifier: Apache-2.0
// Standalone cross-language fixture runner; accepts JSON on stdin.
#include <posetrak/core/time_map.hpp>

#include <iostream>
int main() {
    try {
        nlohmann::json input;
        std::cin >> input;
        nlohmann::json output = nlohmann::json::array();
        if (input.is_object() && input.contains("ledger_digests")) {
            for (auto const& ledger : input.at("ledger_digests"))
                output.push_back({{"canonical_json", posetrak::frame_ledger_bytes(ledger)},
                                  {"sha256", posetrak::frame_ledger_id(ledger)}});
            std::cout << output.dump();
            return 0;
        }
        for (auto const& fixture : input) {
            if (fixture.value("expect_rejection", false)) {
                bool rejected = false;
                try {
                    posetrak::TimeMap invalid(fixture.at("document"));
                } catch (std::exception const&) {
                    rejected = true;
                }
                output.push_back({{"rejected", rejected}});
                continue;
            }
            posetrak::TimeMap map(fixture.at("document"));
            for (auto const& query : fixture.at("queries")) {
                auto policy = query.value("policy", nlohmann::json::object());
                auto kind = query.at("kind").get<std::string>();
                if (kind == "frame")
                    output.push_back(map.time_for_frame(query.at("address"), policy));
                else if (kind == "observation")
                    output.push_back(map.time_for_observation(query.at("address"),
                                                              query.at("location"), policy));
                else
                    output.push_back(map.frame_at_time(query.at("video_id"), query.at("time_s"),
                                                       query.value("selection", "nearest"),
                                                       query.value("location", nlohmann::json()),
                                                       policy));
            }
        }
        std::cout << output.dump();
    } catch (std::exception const& e) {
        std::cerr << e.what();
        return 1;
    }
}
