// SPDX-FileCopyrightText: 2026 Harri Kaimio
// SPDX-License-Identifier: Apache-2.0
#include <posetrak/db/session_reader.hpp>

#include <chrono>
#include <fstream>
#include <iostream>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
// clang-format off
#include <windows.h>
#include <psapi.h>
// clang-format on
#else
#include <sys/resource.h>
#endif

std::uint64_t peak_bytes() {
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS counters{};
    counters.cb = sizeof(counters);
    if (!GetProcessMemoryInfo(GetCurrentProcess(), &counters, sizeof(counters)))
        throw std::runtime_error("Cannot measure process memory");
    return counters.PeakWorkingSetSize;
#else
    rusage usage{};
    if (getrusage(RUSAGE_SELF, &usage))
        throw std::runtime_error("Cannot measure memory");
#ifdef __APPLE__
    return usage.ru_maxrss;
#else
    return usage.ru_maxrss * 1024;
#endif
#endif
}
int main(int argc, char** argv) {
    if (argc != 4)
        return 2;
    try {
        auto baseline = peak_bytes();
        auto start = std::chrono::steady_clock::now();
        std::shared_ptr<posetrak::ParsedTimeMap const> snapshot;
        posetrak::SyncLoadMetrics metrics;
        if (std::string(argv[1]) == "db") {
            posetrak::SessionReader reader(argv[2]);
            auto cameras = reader.load_cameras("session", "extrinsics", argv[3]);
            snapshot = cameras.begin()->second.policy_time_map()->snapshot();
            metrics = reader.sync_load_metrics();
        } else if (std::string(argv[1]) == "wire") {
            nlohmann::json input;
            std::ifstream(argv[2]) >> input;
            posetrak::TimeMap map(std::move(input), argv[3]);
            snapshot = map.snapshot();
        } else
            throw std::invalid_argument("Expected db or wire");
        auto elapsed =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        std::size_t frames = 0;
        for (auto const& video : snapshot->videos)
            frames += video.ledger.value().frames.size();
        std::cout << nlohmann::json{{"mode", argv[1]},
                                    {"frames", frames},
                                    {"videos", snapshot->videos.size()},
                                    {"observations_loaded", 0},
                                    {"baseline_peak_bytes", baseline},
                                    {"peak_bytes", peak_bytes()},
                                    {"elapsed_s", elapsed},
                                    {"map_loads", metrics.map_loads},
                                    {"ledger_parses", metrics.ledger_parses}}
                         .dump(2);
    } catch (std::exception const& error) {
        std::cerr << error.what();
        return 1;
    }
}
