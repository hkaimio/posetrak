// SPDX-FileCopyrightText: 2026 Harri Kaimio
// SPDX-License-Identifier: Apache-2.0
#include <posetrak/db/session_reader.hpp>
#include <posetrak/io/skeleton_loader.hpp>

#include <iostream>

int main(int argc, char** argv) {
    if (argc != 4)
        return 2;
    try {
        posetrak::SessionReader reader(argv[1]);
        auto skeleton =
            posetrak::load_skeleton_from_yaml_string(reader.load_skeleton_yaml("skeleton"));
        auto cameras = reader.load_cameras("session", "extrinsics", argv[3]);
        auto job = reader.build_sync_job(argv[2], cameras);
        posetrak::ObservationQuery query{argv[2], 0, {}, posetrak::ObservationSource::Labelled, {}};
        auto result = reader.read_observations(query, job.get(), cameras, skeleton,
                                               {.edited_kp_noise_std = .5}, 10000);
        nlohmann::json rows = nlohmann::json::array(), estimates = nlohmann::json::array();
        for (auto const& [name, sequence] : result.payload.sequences())
            for (auto const& o : sequence.observations)
                rows.push_back({{"camera", name},
                                {"frame", o.frame_idx},
                                {"marker", o.marker_id},
                                {"time", o.timestamp},
                                {"xy", {o.position.x(), o.position.y()}}});
        std::map<std::string, decltype(job->bind_video(std::string{}))> clocks;
        for (auto const& [name, camera] : cameras)
            if (!camera.has_recording_timing())
                clocks.emplace(camera.policy_video_id(), job->bind_video(camera.policy_video_id()));
        for (auto const& parent : job->value().recording_producers) {
            posetrak::TimeMap map(job->value().configuration, job->value().config_id);
            for (auto const& child : parent->children) {
                auto child_job = posetrak::SyncJobContext::build(map, {child});
                clocks.emplace(child.value().video_id,
                               child_job.bind_video(child.value().video_id));
            }
        }
        sqlite3* raw = nullptr;
        if (sqlite3_open_v2(argv[1], &raw, SQLITE_OPEN_READONLY, nullptr) != SQLITE_OK)
            throw std::runtime_error("Cannot open marker fixture");
        std::unique_ptr<sqlite3, decltype(&sqlite3_close)> db(raw, sqlite3_close);
        sqlite3_stmt* statement = nullptr;
        auto sql =
            "SELECT shot_video_id,video_frame FROM detection_keypoints WHERE "
            "detection_run_id=(SELECT detection_run_id FROM pose_observation_sequences WHERE id=?) "
            "ORDER BY shot_video_id,video_frame";
        if (sqlite3_prepare_v2(db.get(), sql, -1, &statement, nullptr) != SQLITE_OK)
            throw std::runtime_error("Cannot read detection frame identities");
        std::unique_ptr<sqlite3_stmt, decltype(&sqlite3_finalize)> stmt(statement,
                                                                        sqlite3_finalize);
        sqlite3_bind_text(statement, 1, argv[2], -1, SQLITE_TRANSIENT);
        int status;
        while ((status = sqlite3_step(statement)) == SQLITE_ROW) {
            std::string video = reinterpret_cast<char const*>(sqlite3_column_text(statement, 0));
            auto const& clock = clocks.at(video);
            auto frame = sqlite3_column_int64(statement, 1);
            estimates.push_back({video, frame, posetrak::to_wire(clock.time_for_frame(frame))});
        }
        if (status != SQLITE_DONE)
            throw std::runtime_error("Cannot finish detection frame read");
        std::cout << nlohmann::json({{"observations", rows},
                                     {"estimates", estimates},
                                     {"input_frames", result.report.value().input_frames},
                                     {"kept_frames", result.report.value().kept_frames}})
                         .dump();
    } catch (std::exception const& e) {
        std::cerr << e.what();
        return 1;
    }
}
