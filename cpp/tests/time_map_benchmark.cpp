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
        auto job = reader.build_sync_job("seq", cameras);
        auto setup = Clock::now();
        using posetrak::ObservationSource;
        posetrak::ObservationQuery labelled_query{"seq", 0, {}, ObservationSource::Labelled, {}};
        posetrak::ObservationQuery dot_query{"seq", {}, {}, ObservationSource::Dots, {}};
        posetrak::ObservationQuery kp_query{
            "seq", 0, {}, ObservationSource::KeypointCandidates, {}};
        posetrak::Skeleton skeleton;
        skeleton.add_joint("root", std::nullopt, posetrak::JointType::FIXED,
                           Eigen::Vector3d::Zero());
        skeleton.add_marker("parent", 0, Eigen::Vector3d::Zero(), 0, "", "test:parent");
        skeleton.add_marker("child", 0, Eigen::Vector3d::UnitY(), 1, "", "test:child");
        auto labelled = reader.read_observations(labelled_query, job.get(), cameras, skeleton);
        auto labelled_end = Clock::now();
        auto dots = reader.read_unlabeled_candidates(dot_query, job.get(), cameras);
        auto dots_end = Clock::now();
        auto keypoints = reader.read_keypoint_candidates(kp_query, job.get(), cameras, skeleton);
        auto keypoints_end = Clock::now();
        auto choices = reader.read_keypoint_choice_data(kp_query, job.get(), cameras, skeleton);
        auto end = Clock::now();
        auto seconds = [](auto a, auto b) { return std::chrono::duration<double>(b - a).count(); };
        std::size_t labelled_count = 0, choice_frames = 0;
        for (auto const& [name, camera] : cameras)
            if (auto seq = labelled.payload.get_sequence(name))
                labelled_count += seq->size();
        for (auto const& camera : choices.payload.cameras)
            choice_frames += camera.frames.size();
        auto const& metrics = reader.sync_load_metrics();
        if (metrics.map_loads != 1 || metrics.ledger_parses != cameras.size() ||
            metrics.whole_document_comparisons != 0)
            throw std::runtime_error("Readers did not share the camera timing snapshot");
        for (auto const* report :
             {&labelled.report, &dots.report, &keypoints.report, &choices.report})
            if (report->value().input_frames != 360000 || report->value().kept_frames != 360000)
                throw std::runtime_error("Unexpected benchmark fixture timing cardinality");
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
                                    {"dot_candidates", dots.payload.size()},
                                    {"keypoint_candidates", keypoints.payload.candidates.size()},
                                    {"choice_frames", choice_frames},
                                    {"choice_rows", choices.payload.candidates.size()}}
                         .dump(2)
                  << '\n';
    } catch (std::exception const& e) {
        std::cerr << e.what();
        return 1;
    }
}
