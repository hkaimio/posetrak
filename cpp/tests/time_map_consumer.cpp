// SPDX-FileCopyrightText: 2026 Harri Kaimio
// SPDX-License-Identifier: Apache-2.0
#include <posetrak/db/session_reader.hpp>
#include <posetrak/io/observation_loader.hpp>

#include <fstream>
#include <iostream>

nlohmann::json report_wire(posetrak::TimingReport const& report) {
    auto const& r = report.value();
    auto counts = nlohmann::json::object();
    for (auto const& c : r.counts)
        counts[c.reason.wire_reason] = c.input_frames;
    auto support = nlohmann::json::object();
    for (auto const& c : r.support_counts)
        support[c.support_kind] = c.input_frames;
    return {{"input_frames", r.input_frames},
            {"kept_frames", r.kept_frames},
            {"outside_window_frames", r.outside_window_frames},
            {"counts", counts},
            {"support_counts", support},
            {"sample_count", r.estimate_samples.size()},
            {"samples_truncated", r.samples_truncated}};
}

int main(int argc, char** argv) {
    if (argc != 5)
        return 2;
    try {
        nlohmann::json document;
        std::ifstream(argv[2]) >> document;
        sqlite3* raw = nullptr;
        if (sqlite3_open_v2(argv[1], &raw, SQLITE_OPEN_READONLY, nullptr) != SQLITE_OK)
            throw std::runtime_error("Cannot open policy fixture");
        std::unique_ptr<sqlite3, decltype(&sqlite3_close)> db(raw, sqlite3_close);
        posetrak::SyncConfigRepository repository(db.get());
        auto policy = repository.load_policy(argv[3]);
        if (policy.value().clock->document() != document)
            throw std::runtime_error("Repository changed policy wire semantics");
        bool refused = false;
        try {
            (void)repository.load_legacy(argv[3], "Native policy fixture");
        } catch (posetrak::UnsupportedSyncFormat const& error) {
            refused = error.consumer() == "Native policy fixture";
        }
        if (!refused)
            throw std::runtime_error("Repository admitted policy as legacy");
        posetrak::ConsumerRequirements missing_capabilities;
        missing_capabilities.capabilities.clear();
        refused = false;
        try {
            (void)repository.load_policy(argv[3], missing_capabilities);
        } catch (posetrak::SyncLoadError const& error) {
            refused = error.code() == "unsupported_capability";
        }
        if (!refused)
            throw std::runtime_error("Repository admitted unsupported capabilities");
        posetrak::SessionReader reader(argv[1]);
        auto cameras = reader.load_cameras_for_sequence("seq", std::string(argv[3]));
        auto const& camera = cameras.begin()->second;
        auto job = reader.build_sync_job("seq", cameras, {}, std::string(argv[3]));
        using posetrak::ObservationSource;
        auto clock = job->bind_video("video");
        bool const retimed = reader.load_sequence_metadata("seq").sync_config_id != argv[3];
        auto support = nlohmann::json::array();
        for (auto const& interval : clock.support_intervals()) {
            auto const& r = interval.value();
            support.push_back({r.first_frame, r.end_frame, r.usable, r.reason.wire_reason});
        }
        auto selected = clock.frame_at_time(retimed ? -1.9675 : -1.9975);
        posetrak::ObservationQuery labelled_query{"seq", {}, "person", ObservationSource::Body, {}};
        posetrak::ObservationQuery dot_query{"seq", {}, {}, ObservationSource::Dots, {}};
        posetrak::ObservationQuery kp_query{
            "seq", 0, {}, ObservationSource::KeypointCandidates, {}};
        posetrak::SharedTimeWindow window{-1.94, -1.90};
        bool rejected = false;
        try {
            camera.get_timestamp(10);
        } catch (std::invalid_argument const&) {
            rejected = true;
        }
        if (!rejected)
            throw std::runtime_error("Unverified ordinal accepted");
        auto restored = posetrak::Camera::from_json(camera.to_json());
        if (!restored.has_policy_timing())
            throw std::runtime_error("Serialization lost policy");

        posetrak::Skeleton skeleton;
        skeleton.add_joint("root", std::nullopt, posetrak::JointType::FIXED,
                           Eigen::Vector3d::Zero());
        skeleton.add_joint("child", 0, posetrak::JointType::FIXED, Eigen::Vector3d::UnitY());
        skeleton.add_marker("parent", 0, Eigen::Vector3d::Zero(), 0, "", "test:parent");
        skeleton.add_marker("child", 1, Eigen::Vector3d::Zero(), 1, "", "test:child");
        auto rows = [](auto const& observations) {
            auto output = nlohmann::json::array();
            for (auto const& observation : observations)
                output.push_back({{"frame", observation.frame_idx},
                                  {"time_s", observation.timestamp},
                                  {"support_kind", observation.timing_support_kind}});
            return output;
        };
        auto labelled = reader.read_observations(labelled_query, job.get(), cameras, skeleton,
                                                 {.1, true, .5, 3.}, 1);
        auto sequence = labelled.payload.get_sequence(cameras.begin()->first);
        auto pairs = nlohmann::json::array();
        auto positions = nlohmann::json::array();
        for (auto const& observation : sequence->observations) {
            auto& target =
                observation.mode == posetrak::MeasurementMode::PAIR_DIFF ? pairs : positions;
            target.push_back({{"frame", observation.frame_idx},
                              {"time_s", observation.timestamp},
                              {"support_kind", observation.timing_support_kind}});
        }
        auto const index =
            document.at("videos").at("video").at("ledger").at("id").get<std::string>();
        auto point =
            camera.time_for_observation(10, index,
                                        {{"u", 10.},
                                         {"v", 20.},
                                         {"transform_id", "native-v1"},
                                         {"coordinate_domain", "native-distorted-pixels"}});
        nlohmann::json openpose_document;
        std::ifstream(argv[4]) >> openpose_document;
        auto imported = posetrak::load_openpose_frame(
            argv[4], camera, "test", skeleton,
            openpose_document.at("frame_ordinal").get<uint32_t>(), .1);
        auto unsupported = posetrak::load_openpose_frame(
            argv[4], camera, "test", skeleton,
            openpose_document.at("unsupported_frame_ordinal").get<uint32_t>(), .1);
        if (!unsupported.observations.empty())
            throw std::runtime_error("OpenPose accepted an unsupported frame");
        auto candidates = reader.read_keypoint_candidates(kp_query, job.get(), cameras, skeleton);
        auto choices = reader.read_keypoint_choice_data(kp_query, job.get(), cameras, skeleton);
        auto dots = reader.read_unlabeled_candidates(dot_query, job.get(), cameras);
        labelled_query.shared_window = dot_query.shared_window = kp_query.shared_window = window;
        auto windowed_labelled = nlohmann::json::array();
        auto const filter_step_before = rows(sequence->get_in_range(-1.94, -1.90));
        auto const filter_step_after = rows(sequence->get_in_range(-1.90, -1.85));
        auto retimed_boundary = nlohmann::json::array();
        if (retimed) {
            labelled_query.shared_window = posetrak::SharedTimeWindow{-1.90, -1.85};
            auto result = reader.read_observations(labelled_query, job.get(), cameras, skeleton);
            retimed_boundary =
                rows(result.payload.get_sequence(cameras.begin()->first)->observations);
        } else {
            auto result = reader.read_observations(labelled_query, job.get(), cameras, skeleton);
            windowed_labelled =
                rows(result.payload.get_sequence(cameras.begin()->first)->observations);
        }
        auto windowed_dots = reader.read_unlabeled_candidates(dot_query, job.get(), cameras);
        auto windowed_kp = reader.read_keypoint_candidates(kp_query, job.get(), cameras, skeleton);
        auto const& metrics = reader.sync_load_metrics();
        if (metrics.map_loads != 1 || metrics.ledger_parses != 1 ||
            metrics.whole_document_comparisons != 0)
            throw std::runtime_error("Timing job did not reuse the camera snapshot");
        auto choice_frames = nlohmann::json::array();
        for (auto const& choice_camera : choices.payload.cameras)
            for (auto const& frame : choice_camera.frames)
                choice_frames.push_back(
                    {{"frame", frame.video_frame}, {"time_s", frame.timestamp}});
        std::cout << nlohmann::json{
            {"dots", rows(dots.payload)},
            {"windowed_dots", rows(windowed_dots.payload)},
            {"reports",
             {{"labelled", report_wire(labelled.report)},
              {"dots", report_wire(dots.report)},
              {"keypoints", report_wire(candidates.report)},
              {"choice", report_wire(choices.report)},
              {"windowed_dots", report_wire(windowed_dots.report)}}},
            {"support", support},
            {"selected_canonical", selected.frame_address()->value().ordinal},
            {"selected_producer", selected.value().producer_ordinal
                                      ? nlohmann::json(*selected.value().producer_ordinal)
                                      : nlohmann::json(nullptr)},
            {"labelled", positions},
            {"pairs", pairs},
            {"choice_frames", choice_frames},
            {"keypoints", rows(candidates.payload.candidates)},
            {"windowed_keypoints", rows(windowed_kp.payload.candidates)},
            {"openpose", rows(imported.observations)},
            {"windowed_labelled", windowed_labelled},
            {"filter_step_before", filter_step_before},
            {"filter_step_after", filter_step_after},
            {"retimed_boundary", retimed_boundary},
            {"point_query",
             point}}.dump();
    } catch (posetrak::ObservationReadError const& error) {
        std::cout << report_wire(error.report()).dump();
        std::cerr << error.what();
        return 1;
    } catch (std::exception const& e) {
        std::cerr << e.what();
        return 1;
    }
}
