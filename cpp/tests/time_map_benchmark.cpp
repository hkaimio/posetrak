// SPDX-FileCopyrightText: 2026 Harri Kaimio
// SPDX-License-Identifier: Apache-2.0
#include <posetrak/db/session_reader.hpp>

#include <chrono>
#include <iostream>
#ifdef _WIN32
#define NOMINMAX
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
    if (getrusage(RUSAGE_SELF, &usage) != 0)
        throw std::runtime_error("Cannot measure process memory");
#ifdef __APPLE__
    return usage.ru_maxrss;
#else
    return usage.ru_maxrss * 1024;
#endif
#endif
}

int main(int argc, char** argv) {
    if (argc != 3)
        return 2;
    try {
        using Clock = std::chrono::steady_clock;
        auto started = Clock::now();
        auto baseline = peak_bytes();
        posetrak::SessionReader reader(argv[1]);
        auto cameras = reader.load_cameras("session", "extrinsics", argv[2]);
        auto setup = Clock::now();
        posetrak::Skeleton skeleton;
        skeleton.add_joint("root", std::nullopt, posetrak::JointType::FIXED,
                           Eigen::Vector3d::Zero());
        skeleton.add_marker("parent", 0, Eigen::Vector3d::Zero(), 0, "", "test:parent");
        skeleton.add_marker("child", 0, Eigen::Vector3d::UnitY(), 1, "", "test:child");
        auto labelled = reader.load_observations("seq", cameras, skeleton, .1);
        auto labelled_end = Clock::now();
        auto dots = reader.load_unlabeled_candidates("seq", cameras);
        auto dots_end = Clock::now();
        auto keypoints = reader.load_keypoint_candidates("seq", cameras, skeleton);
        auto keypoints_end = Clock::now();
        auto choices = reader.load_keypoint_choice_data("seq", cameras, skeleton);
        auto end = Clock::now();
        auto seconds = [](auto a, auto b) { return std::chrono::duration<double>(b - a).count(); };
        std::size_t labelled_count = 0, choice_frames = 0;
        for (auto const& [name, camera] : cameras)
            if (auto seq = labelled.get_sequence(name))
                labelled_count += seq->size();
        for (auto const& camera : choices.cameras)
            choice_frames += camera.frames.size();
        auto const& metrics = reader.sync_load_metrics();
        std::cout << nlohmann::json{{"map_loads", metrics.map_loads},
                                    {"ledger_parses", metrics.ledger_parses},
                                    {"whole_document_comparisons",
                                     metrics.whole_document_comparisons},
                                    {"setup_s", seconds(started, setup)},
                                    {"labelled_s", seconds(setup, labelled_end)},
                                    {"dots_s", seconds(labelled_end, dots_end)},
                                    {"keypoints_s", seconds(dots_end, keypoints_end)},
                                    {"choice_s", seconds(keypoints_end, end)},
                                    {"total_s", seconds(started, end)},
                                    {"baseline_peak_bytes", baseline},
                                    {"peak_bytes", peak_bytes()},
                                    {"labelled_observations", labelled_count},
                                    {"dot_candidates", dots.size()},
                                    {"keypoint_candidates", keypoints.candidates.size()},
                                    {"choice_frames", choice_frames},
                                    {"choice_rows", choices.candidates.size()}}
                         .dump(2)
                  << '\n';
    } catch (std::exception const& e) {
        std::cerr << e.what();
        return 1;
    }
}
