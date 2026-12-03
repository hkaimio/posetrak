// SPDX-FileCopyrightText: 2026 Harri Kaimio
// SPDX-License-Identifier: Apache-2.0
#include <posetrak/core/chapter_boundary_wire.hpp>

#include <fstream>
#include <iostream>
#include <numeric>

using J = nlohmann::json;
int main(int argc, char** argv) try {
    if (argc != 2)
        throw std::runtime_error("Expected boundary vectors");
    std::ifstream file(argv[1]);
    J v;
    file >> v;
    auto check = [](bool ok) {
        if (!ok)
            throw std::runtime_error("Boundary conformance mismatch");
    };
    std::vector<posetrak::RecordingChapter> chapters;
    std::map<std::string, std::string> hashes;
    for (auto const& c : v.at("chapters")) {
        auto const& ledger = c.at("ledger");
        check(posetrak::frame_ledger_id(ledger) == ledger.at("id").get<std::string>());
        posetrak::RecordingChapter chapter{
            c.at("source_video_id"), ledger.at("id"), ledger.at("transform_id"), {}};
        hashes[chapter.video_id] = ledger.at("source_sha256").get<std::string>();
        for (auto const& f : ledger.at("frames")) {
            auto text = f.at("time_base").get<std::string>();
            auto slash = text.find('/');
            auto num = std::stoll(text.substr(0, slash));
            auto den = slash == std::string::npos ? 1 : std::stoll(text.substr(slash + 1));
            auto divisor = std::gcd(num, den);
            chapter.frames.push_back(
                {f.at("pts"), num / divisor, den / divisor, f.at("pts_segment")});
        }
        chapters.push_back(std::move(chapter));
    }
    posetrak::RecordingIndex index(v.at("recording_id"), v.at("index_space_id"), chapters);
    for (auto const& item : v.at("cases")) {
        auto const& expected = item.at("expected");
        bool rejected = false;
        try {
            auto evidence =
                posetrak::boundary_from_wire(item.at("wire"), index, hashes, item.at("sha256"),
                                             "fixture-cadence-v1", "fixture-verifier-v1");
            auto d = posetrak::classify_boundary(evidence);
            auto optional = [](auto const& value) -> J { return value ? J(*value) : J(); };
            J actual =
                J::array({d.status, d.reason_code, optional(d.delta_lower), optional(d.delta_upper),
                          optional(d.missing_min), optional(d.missing_max)});
            check(!expected.is_null() && actual == expected);
        } catch (std::invalid_argument const&) {
            rejected = true;
        } catch (nlohmann::json::exception const&) {
            rejected = true;
        }
        check(rejected == expected.is_null());
    }
    std::cout << v.at("cases").size() << " chapter-boundary vectors agree\n";
    return 0;
} catch (std::exception const& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
