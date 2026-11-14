// SPDX-FileCopyrightText: 2026 Harri Kaimio
// SPDX-License-Identifier: Apache-2.0
#include <posetrak/core/recording_index.hpp>
#include <posetrak/core/time_map.hpp>

#include <nlohmann/json.hpp>

#include <fstream>
#include <iostream>
#include <numeric>

using J = nlohmann::json;
int main(int argc, char** argv) try {
    if (argc != 2)
        throw std::runtime_error("Expected recording vectors");
    std::ifstream input(argv[1]);
    J v;
    input >> v;
    auto check = [](bool ok) {
        if (!ok)
            throw std::runtime_error("Recording conformance mismatch");
    };
    std::vector<posetrak::RecordingChapter> chapters;
    J manifest_chapters = J::array(), counts = J::array();
    for (auto const& c : v.at("chapters")) {
        auto const& ledger = c.at("ledger");
        check(posetrak::frame_ledger_id(ledger) == ledger.at("id").get<std::string>());
        posetrak::RecordingChapter chapter{
            c.at("source_video_id"), ledger.at("id"), ledger.at("transform_id"), {}};
        for (auto const& f : ledger.at("frames")) {
            auto text = f.at("time_base").get<std::string>();
            auto slash = text.find('/');
            auto num = std::stoll(text.substr(0, slash));
            auto den = slash == std::string::npos ? 1 : std::stoll(text.substr(slash + 1));
            auto gcd = std::gcd(num, den);
            chapter.frames.push_back({f.at("pts"), num / gcd, den / gcd, f.at("pts_segment")});
        }
        chapters.push_back(chapter);
        manifest_chapters.push_back({{"source_video_id", c.at("source_video_id")},
                                     {"ledger_id", ledger.at("id")},
                                     {"width", c.at("width")},
                                     {"height", c.at("height")},
                                     {"coordinate_domain", "native-distorted-pixels"}});
        counts.push_back(chapter.frames.size());
    }
    auto rid = posetrak::canonical_content_id({{"schema", "posetrak.camera-recording.v1"},
                                               {"capture_id", v.at("capture_id")},
                                               {"camera_instance_id", v.at("camera_id")},
                                               {"chapters", manifest_chapters}});
    check(rid == v.at("recording_id").get<std::string>());
    auto space = posetrak::canonical_content_id(
        {{"schema", "posetrak.recording-index.v1"}, {"recording_id", rid}, {"counts", counts}});
    check(space == v.at("index_space_id").get<std::string>());
    posetrak::RecordingIndex index(rid, space, chapters);
    auto reject = [&](auto operation) {
        bool rejected = false;
        try {
            operation();
        } catch (std::invalid_argument const&) {
            rejected = true;
        }
        check(rejected);
    };
    check(index.frame_count() == static_cast<std::int64_t>(v.at("expected").size()));
    for (std::int64_t n = 0; n < index.frame_count(); ++n) {
        auto a = index.address(n);
        auto f = index.locate(a);
        check(J::array({f.video_id, f.local_ordinal, f.native.pts, f.native.time_base_num,
                        f.native.time_base_den, f.native.pts_segment}) == v.at("expected").at(n));
        check(index.camera_address(f) == a);
        auto wrong = f;
        wrong.ledger_id = "foreign";
        reject([&] { index.camera_address(wrong); });
        wrong = f;
        wrong.native.pts += 1;
        reject([&] { index.camera_address(wrong); });
        auto foreign = a;
        foreign.index_space_id = "foreign";
        reject([&] { index.locate(foreign); });
    }
    reject([&] { index.address(-1); });
    reject([&] { index.address(index.frame_count()); });
    reject([&] { index.split_range(3, 2); });
    auto slices = index.split_range(2, 5);
    check(slices.size() == 2 && slices[0].local_first == 2 && slices[0].local_end == 3 &&
          slices[1].local_first == 0 && slices[1].local_end == 2);
    check(index.split_range(index.frame_count(), index.frame_count()).empty());
    std::cout << "Recording identity and frame-address vectors agree\n";
    return 0;
} catch (std::exception const& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
