// SPDX-FileCopyrightText: 2026 Harri Kaimio
// SPDX-License-Identifier: Apache-2.0
#include <posetrak/db/session_reader.hpp>
#include <posetrak/io/skeleton_loader.hpp>

#include <iostream>
#include <set>

using nlohmann::json;
using namespace posetrak;

json report(TimingReport const& value) {
    auto const& r = value.value();
    json counts = json::array(), samples = json::array();
    for (auto const& c : r.counts)
        counts.push_back({c.camera_id, c.video_id, c.reason.wire_reason, c.input_frames});
    for (auto const& s : r.estimate_samples)
        samples.push_back({{"video", s.video_id},
                           {"producer", s.producer_ordinal},
                           {"estimate", to_wire(s.estimate)}});
    return {
        {"input", r.input_frames}, {"kept", r.kept_frames}, {"outside", r.outside_window_frames},
        {"counts", counts},        {"samples", samples},    {"truncated", r.samples_truncated}};
}

json candidate(UnlabeledCandidate const& c) {
    return {{"camera", c.camera_id},
            {"frame", c.frame_idx},
            {"time", c.timestamp},
            {"xy", {c.position.x(), c.position.y()}},
            {"distorted", {c.position_distorted.x(), c.position_distorted.y()}},
            {"confidence", c.confidence},
            {"area", c.area},
            {"compactness", c.compactness},
            {"axes", {c.major_axis, c.minor_axis}},
            {"direction", {c.dir_x, c.dir_y}},
            {"tracklet", c.tracklet_id},
            {"keypoint", c.keypoint_idx},
            {"crop", c.crop_scale},
            {"merge_radius", c.merge_radius_px},
            {"subject_mask", c.subject_mask}};
}

int main(int argc, char** argv) {
    if (argc != 3)
        return 2;
    try {
        SessionReader reader(argv[1]);
        auto skeleton = load_skeleton_from_yaml_string(reader.load_skeleton_yaml("skeleton"));
        auto cameras = reader.load_cameras("session", "extrinsics", argv[2]);
        auto job = reader.build_sync_job("seq", cameras);
        ObservationQuery q{"seq", 0, {}, ObservationSource::Body, {}};
        auto body = reader.read_observations(q, job.get(), cameras, skeleton,
                                             {.edited_kp_noise_std = .5}, 10000);
        q.source = ObservationSource::Dots;
        q.person_id.reset();
        auto dots = reader.read_unlabeled_candidates(q, job.get(), cameras, 10000);
        q.source = ObservationSource::KeypointCandidates;
        q.person_id = 0;
        auto kp = reader.read_keypoint_candidates(q, job.get(), cameras, skeleton, .1, 10000);
        auto choices = reader.read_keypoint_choice_data(q, job.get(), cameras, skeleton, 10000);
        json observations = json::array(), dot_rows = json::array(), kp_rows = json::array();
        for (auto const& [name, sequence] : body.payload.sequences())
            for (auto const& o : sequence.observations) {
                auto row = o.to_json();
                row["mode"] = static_cast<int>(o.mode);
                row["reference"] = o.ref_marker_id;
                row["crop"] = o.crop_scale;
                row["force_inlier"] = o.force_inlier;
                row["noise_override"] = o.noise_std_override;
                row["tracklet"] = o.tracklet_id;
                observations.push_back(row);
            }
        for (auto const& c : dots.payload)
            dot_rows.push_back(candidate(c));
        for (auto const& c : kp.payload.candidates)
            kp_rows.push_back(candidate(c));
        json choice_cameras = json::array(), choice_rows = json::array();
        for (auto const& c : choices.payload.cameras) {
            json frames = json::array();
            for (auto const& f : c.frames)
                frames.push_back({f.video_frame, f.timestamp, f.crop_scale});
            choice_cameras.push_back({c.camera_id, c.camera_instance_id, frames});
        }
        for (auto const& c : choices.payload.candidates)
            choice_rows.push_back({c.camera, c.frame, c.keypoint, c.rank, c.tracklet_id, c.x, c.y,
                                   c.ux, c.uy, c.peak});
        json camera_wire = json::object(), estimates = json::array();
        for (auto const& [name, camera] : cameras) {
            camera_wire[name] = camera.to_json();
            std::set<int> frames;
            auto sequence = body.payload.get_sequence(name);
            if (sequence)
                for (auto const& o : sequence->observations)
                    frames.insert(o.frame_idx);
            auto clock = job->bind_video(camera.policy_video_id());
            for (auto frame : frames)
                estimates.push_back(
                    {camera.policy_video_id(), frame, to_wire(clock.time_for_frame(frame))});
        }
        json output = {
            {"cameras", camera_wire},
            {"frame_estimates", estimates},
            {"policy", cameras.begin()->second.policy_document()},
            {"labelled", observations},
            {"dots", dot_rows},
            {"keypoints", kp_rows},
            {"keypoint_binding", std::map<int, int>(kp.payload.marker_keypoint.begin(),
                                                    kp.payload.marker_keypoint.end())},
            {"choice_cameras", choice_cameras},
            {"choice_rows", choice_rows},
            {"choice_binding", std::map<int, int>(choices.payload.marker_keypoint.begin(),
                                                  choices.payload.marker_keypoint.end())},
            {"choice_landmarks", choices.payload.keypoint_landmark},
            {"reports",
             {{"labelled", report(body.report)},
              {"dots", report(dots.report)},
              {"keypoints", report(kp.report)},
              {"choice", report(choices.report)}}}};
        std::cout << output.dump();
    } catch (std::exception const& e) {
        std::cerr << e.what();
        return 1;
    }
}
