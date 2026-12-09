// SPDX-FileCopyrightText: 2026 Harri Kaimio
// SPDX-License-Identifier: Apache-2.0
#include <catch2/catch_test_macros.hpp>

#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <regex>
#include <string>
#include <vector>

namespace {
std::string read(std::filesystem::path const& p) {
    std::ifstream file(p);
    if (!file)
        throw std::runtime_error("Cannot read source " + p.string());
    std::string source{std::istreambuf_iterator<char>(file), {}};
    static std::regex const comments(R"(//[^\n]*|/\*[\s\S]*?\*/)");
    return std::regex_replace(source, comments, "");
}
bool uses_wire(std::string const& text) {
    static std::regex const symbols(
        R"(nlohmann|\b(?:Json|J|json)\b|to_wire\s*\(|\.document\s*\(|\.dump\s*\(|\.parse\s*\()");
    return std::regex_search(text, symbols);
}
std::string body(std::string const& source, std::string const& marker) {
    auto start = source.find(marker);
    if (start == std::string::npos)
        throw std::runtime_error("Missing checked function " + marker);
    start = source.find('{', start);
    int depth = 1;
    bool quoted = false, escaped = false;
    char quote = 0;
    auto end = start + 1;
    for (; end < source.size() && depth; ++end) {
        auto c = source[end];
        if (quoted) {
            if (escaped)
                escaped = false;
            else if (c == '\\')
                escaped = true;
            else if (c == quote)
                quoted = false;
        } else if (c == '"' || c == '\'') {
            quoted = true;
            quote = c;
        } else if (c == '{')
            ++depth;
        else if (c == '}')
            --depth;
    }
    if (depth)
        throw std::runtime_error("Unclosed checked function " + marker);
    return source.substr(start, end - start);
}
// These files own wire/storage/archive ingestion. Their typed timing functions
// are checked separately below; all newly discovered clock/reader files are denied.
std::map<std::string, std::string> const boundaries{
    {"core/time_map.cpp", "Wire validation, digests and compatibility serialization"},
    {"core/sync_job_wire.cpp", "Producer-verification wire constructor"},
    {"core/camera.cpp", "Camera archive and legacy compatibility serializers"},
    {"db/sync_repository.cpp", "Timing repository storage and format admission"},
    {"db/session_reader.cpp", "Normalized storage and tracker-config ingestion"},
    {"io/observation_loader.cpp", "OpenPose JSON ingestion"},
    {"io/sync_loader.cpp", "Legacy sync-file input boundary"},
    {"core/time_map.hpp", "Wire facade declarations"},
    {"core/camera.hpp", "Camera archive and compatibility declarations"},
    {"io/sync_loader.hpp", "Legacy sync-file API declarations"},
    {"io/observation_loader.hpp", "OpenPose input API declarations"},
};
std::vector<std::string> const typed_functions{"SessionReader::read_observations_impl(",
                                               "SessionReader::read_unlabeled_candidates_impl(",
                                               "SessionReader::read_keypoint_candidates_impl(",
                                               "SessionReader::read_keypoint_choice_data_impl("};
}  // namespace
TEST_CASE("Native clock and observation sources keep JSON at explicit boundaries", "[time_map]") {
    std::size_t scanned = 0;
    for (auto const& root :
         {std::filesystem::path("cpp/src"), std::filesystem::path("cpp/include/posetrak")}) {
        for (auto const& entry : std::filesystem::recursive_directory_iterator(root)) {
            if (entry.path().extension() != ".cpp" && entry.path().extension() != ".hpp")
                continue;
            auto relative = std::filesystem::relative(entry.path(), root).generic_string();
            auto name = entry.path().filename().string();
            bool scope = name.starts_with("time_map") || name.starts_with("sync_") ||
                         name.starts_with("session_reader") || name == "camera.cpp" ||
                         name == "camera.hpp" || name == "observation_loader.cpp" ||
                         name == "observation_loader.hpp";
            if (!scope)
                continue;
            ++scanned;
            auto source = read(entry.path());
            INFO(relative);
            if (!boundaries.contains(relative))
                CHECK_FALSE(uses_wire(source));
            if (relative == "core/time_map.cpp") {
                auto begin = source.find("VideoTiming const* TimeMap::video(");
                REQUIRE(begin != std::string::npos);
                CHECK_FALSE(uses_wire(source.substr(begin)));
                CHECK_FALSE(uses_wire(body(source, "ClockModelData const& typed_model(")));
                CHECK_FALSE(uses_wire(body(source, "TimeEstimate typed_reject(")));
            }
            if (relative == "db/session_reader.cpp") {
                CHECK_FALSE(uses_wire(body(source, "class ReaderTiming")));
                for (auto const& function : typed_functions)
                    CHECK_FALSE(uses_wire(body(source, function)));
            }
            if (relative == "core/camera.cpp")
                CHECK_FALSE(uses_wire(body(source, "TimeEstimate Camera::frame_time(")));
            if (relative == "io/observation_loader.cpp") {
                auto a = source.find("    double timestamp;");
                auto b = source.find("    for (size_t i", a);
                REQUIRE(a != std::string::npos);
                REQUIRE(b != std::string::npos);
                CHECK_FALSE(uses_wire(source.substr(a, b - a)));
            }
        }
    }
    CHECK(scanned >= 6);
    for (auto const& [path, reason] : boundaries) {
        auto root = path.ends_with(".hpp") ? "cpp/include/posetrak" : "cpp/src";
        CHECK(std::filesystem::exists(std::filesystem::path(root) / path));
        CHECK_FALSE(reason.empty());
    }
}
TEST_CASE("Native JSON boundary detector rejects injected wire operations", "[time_map]") {
    CHECK(uses_wire("nlohmann::json result;"));
    CHECK(uses_wire("auto r = Json::object();"));
    CHECK(uses_wire("J value;"));
    CHECK(uses_wire("return to_wire(value);"));
    CHECK(uses_wire("return clock.document();"));
    CHECK_FALSE(uses_wire("return clock.estimate_frame(address);"));
    CHECK(uses_wire(body("void f() { const char* x=\"}\"; nlohmann::json y; }", "void f(")));
}
