// SPDX-FileCopyrightText: 2026 Harri Kaimio
// SPDX-License-Identifier: Apache-2.0
#include <posetrak/db/session_reader.hpp>
#include <posetrak/io/observation_loader.hpp>

#include <fstream>
#include <iostream>

int main(int argc, char** argv) {
    if (argc != 5)
        return 2;
    try {
        nlohmann::json document;
        std::ifstream(argv[2]) >> document;
        posetrak::SessionReader reader(argv[1]);
        auto cameras = reader.load_cameras("session", "extrinsics", argv[3]);
        auto const& camera = cameras.begin()->second;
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
                output.push_back(
                    {{"frame", observation.frame_idx}, {"time_s", observation.timestamp}});
            return output;
        };
        auto labelled = reader.load_observations("seq", cameras, skeleton, .1, 0, true, .5, 3.);
        auto sequence = labelled.get_sequence(cameras.begin()->first);
        auto pairs = nlohmann::json::array();
        auto positions = nlohmann::json::array();
        for (auto const& observation : sequence->observations) {
            auto& target =
                observation.mode == posetrak::MeasurementMode::PAIR_DIFF ? pairs : positions;
            target.push_back({{"frame", observation.frame_idx}, {"time_s", observation.timestamp}});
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
        auto windowed = reader.load_observations("seq", cameras, skeleton, .1, 0, false, .5, 0., 0.,
                                                 10, 0., {}, 0., -1.94, -1.90);
        auto candidates = reader.load_keypoint_candidates("seq", cameras, skeleton);
        auto choices = reader.load_keypoint_choice_data("seq", cameras, skeleton);
        auto choice_frames = nlohmann::json::array();
        for (auto const& choice_camera : choices.cameras)
            for (auto const& frame : choice_camera.frames)
                choice_frames.push_back(
                    {{"frame", frame.video_frame}, {"time_s", frame.timestamp}});
        auto window =
            reader.load_keypoint_candidates("seq", cameras, skeleton, .1, 0, -1.94, -1.90);
        std::cout << nlohmann::json{
            {"dots", rows(reader.load_unlabeled_candidates("seq", cameras))},
            {"labelled", positions},
            {"pairs", pairs},
            {"choice_frames", choice_frames},
            {"keypoints", rows(candidates.candidates)},
            {"windowed_keypoints", rows(window.candidates)},
            {"openpose", rows(imported.observations)},
            {"windowed_labelled",
             rows(windowed.get_sequence(cameras.begin()->first)->observations)},
            {"point_query",
             point}}.dump();
    } catch (std::exception const& e) {
        std::cerr << e.what();
        return 1;
    }
}
