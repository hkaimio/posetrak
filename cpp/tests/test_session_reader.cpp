// SPDX-FileCopyrightText: 2026 Harri Kaimio
//
// SPDX-License-Identifier: Apache-2.0

#include <posetrak/core/skeleton.hpp>
#include <posetrak/db/session_reader.hpp>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>
#include <sqlite3.h>

#include <array>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <limits>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using namespace posetrak;
namespace fs = std::filesystem;

// ---------------------------------------------------------------------------
// Helpers for encoding blobs
// ---------------------------------------------------------------------------

static std::vector<uint8_t> encode_float64_blob(std::vector<double> const& vals) {
    std::vector<uint8_t> out(vals.size() * sizeof(double));
    std::memcpy(out.data(), vals.data(), out.size());
    return out;
}

static std::vector<uint8_t> encode_float32_blob(std::vector<float> const& vals) {
    std::vector<uint8_t> out(vals.size() * sizeof(float));
    std::memcpy(out.data(), vals.data(), out.size());
    return out;
}

// ---------------------------------------------------------------------------
// Fixture
// ---------------------------------------------------------------------------

static fs::path fixture_db_path() {
    return fs::temp_directory_path() / "posetrak_test_session_reader.db";
}

static void exec_sql(sqlite3* db, char const* sql) {
    char* errmsg = nullptr;
    int rc = sqlite3_exec(db, sql, nullptr, nullptr, &errmsg);
    if (rc != SQLITE_OK) {
        std::string msg = errmsg ? errmsg : "unknown";
        sqlite3_free(errmsg);
        throw std::runtime_error(std::string("SQL error: ") + msg + "\nSQL: " + sql);
    }
}

static void exec_sql(sqlite3* db, std::string const& sql) {
    exec_sql(db, sql.c_str());
}

/// Bind blob helper for fixture inserts
static void bind_and_step(sqlite3* db, std::string const& sql, std::vector<uint8_t> const& blob1,
                          std::vector<uint8_t> const& blob2 = {}) {
    sqlite3_stmt* stmt = nullptr;
    sqlite3_prepare_v2(db, sql.c_str(), -1, &stmt, nullptr);
    sqlite3_bind_blob(stmt, 1, blob1.data(), static_cast<int>(blob1.size()), SQLITE_STATIC);
    if (!blob2.empty())
        sqlite3_bind_blob(stmt, 2, blob2.data(), static_cast<int>(blob2.size()), SQLITE_STATIC);
    sqlite3_step(stmt);
    sqlite3_finalize(stmt);
}

static void create_fixture_db() {
    fs::path path = fixture_db_path();
    // Remove any leftover from a previous run
    if (fs::exists(path))
        fs::remove(path);

    sqlite3* db = nullptr;
    int rc = sqlite3_open_v2(path.string().c_str(), &db, SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE,
                             nullptr);
    if (rc != SQLITE_OK)
        throw std::runtime_error("Could not create fixture DB");

    // ---------- Schema ----------
    exec_sql(db, "PRAGMA foreign_keys=ON;");

    // Registry-style tables (embedded into the session DB for self-contained tests)
    exec_sql(db, R"(
        CREATE TABLE camera_models (
            id TEXT PRIMARY KEY,
            manufacturer TEXT,
            model_name TEXT,
            sensor_size TEXT
        );
    )");
    exec_sql(db, R"(
        CREATE TABLE camera_modes (
            id TEXT PRIMARY KEY,
            camera_model_id TEXT NOT NULL REFERENCES camera_models(id),
            width_px INTEGER NOT NULL DEFAULT 0,
            height_px INTEGER NOT NULL DEFAULT 0,
            nominal_fps REAL NOT NULL DEFAULT 0.0,
            codec TEXT,
            notes TEXT
        );
    )");
    exec_sql(db, R"(
        CREATE TABLE camera_instances (
            id TEXT PRIMARY KEY,
            camera_model_id TEXT NOT NULL REFERENCES camera_models(id),
            serial_number TEXT,
            label TEXT NOT NULL
        );
    )");
    exec_sql(db, R"(
        CREATE TABLE intrinsics_calibrations (
            id TEXT PRIMARY KEY,
            camera_mode_id TEXT NOT NULL REFERENCES camera_modes(id),
            calibrated_at TEXT NOT NULL,
            calibration_tool TEXT,
            distortion_model TEXT NOT NULL DEFAULT 'radtan',
            fx REAL NOT NULL,
            fy REAL NOT NULL,
            cx REAL NOT NULL,
            cy REAL NOT NULL,
            dist_coeffs BLOB,
            rms_error REAL,
            notes TEXT,
            matrix_original BLOB,
            image_width INTEGER,
            image_height INTEGER
        );
    )");
    exec_sql(db, R"(
        CREATE TABLE skeletons (
            id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            parent_id TEXT REFERENCES skeletons(id),
            person_label TEXT,
            source TEXT,
            yaml_content TEXT NOT NULL,
            created_at TEXT NOT NULL,
            notes TEXT
        );
    )");
    // Mirrors db/registry_schema.sql's tracker_configs (kept in sync manually --
    // SessionReader::load_tracker_config() selects every column by name).
    exec_sql(db, R"(
        CREATE TABLE tracker_configs (
            id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            parent_id TEXT REFERENCES tracker_configs(id),
            created_at TEXT NOT NULL,
            alpha REAL,
            beta REAL,
            kappa REAL,
            process_noise_std REAL,
            process_noise_vel_std REAL,
            velocity_half_life_s REAL,
            measurement_noise_std REAL,
            outlier_threshold REAL,
            tracker_fps REAL,
            ik_max_iterations INTEGER,
            ik_tolerance REAL,
            init_position_std REAL,
            init_orientation_std REAL,
            init_joint_std REAL,
            init_velocity_std REAL,
            min_cameras_for_init INTEGER,
            velocity_mode_camera_ids TEXT,
            velocity_measurement_noise_std REAL,
            notes TEXT,
            pose_noise_std REAL,
            use_relative_observations INTEGER,
            relative_min_confidence REAL,
            cross_pair_max_px REAL,
            cross_pair_max_n INTEGER,
            process_noise_vel_gain_joint REAL,
            process_noise_vel_ref_joint REAL,
            process_noise_vel_gain_root REAL,
            process_noise_vel_ref_root REAL,
            process_noise_vel_joint_names TEXT,
            pose_reg_joint_names TEXT,
            pose_reg_equal_split_noise_std REAL,
            pose_reg_rest_pose_noise_std REAL,
            nis_feedback_scopes TEXT,
            nis_feedback_window INTEGER,
            nis_feedback_threshold REAL,
            nis_feedback_max_multiplier REAL,
            process_noise_vel_scopes TEXT,
            soft_limit_joint_names TEXT,
            soft_limit_margin_rad REAL,
            soft_limit_noise_std REAL,
            near_limit_damping_joint_names TEXT,
            near_limit_margin_rad REAL,
            near_limit_spread_sigma REAL,
            near_limit_damping_factor REAL,
            edited_kp_noise_std REAL,
            cross_person_max_world_mm REAL,
            cross_person_min_confidence REAL,
            cross_person_max_n INTEGER,
            dot_streak_velocity_enabled INTEGER,
            dot_streak_k_window INTEGER,
            dot_streak_k_min_samples INTEGER,
            dot_streak_min_displacement_px REAL,
            dot_streak_min_elongation_px REAL,
            dot_streak_velocity_noise_std REAL,
            process_noise_vel_max_multiplier REAL,
            dot_assignment_gate_mahalanobis REAL,
            dot_tracklet_gate_multiplier REAL,
            confidence_threshold_marker_names TEXT,
            confidence_threshold_override REAL,
            dot_reacquire_gap_frames INTEGER,
            dot_reacquire_max_px REAL,
            dot_cross_view_corroboration_px REAL,
            dot_corroboration_gate_multiplier REAL,
            dot_camera_noise_scale TEXT,
            dot_seg_mask_enabled INTEGER,
            dot_seg_mask_dilate_px REAL,
            dot_seg_mask_tracklet_window INTEGER,
            dot_seg_mask_min_tracklet_fraction REAL,
            dot_seg_mask_cost_scale_at_zero_fraction REAL,
            dot_seg_mask_hard_distance_px REAL,
            active_joint_groups TEXT,
            kp_candidates_enabled INTEGER,
            kp_candidate_peak_weight REAL,
            kp_candidate_tracklet_multiplier REAL,
            kp_candidate_choice TEXT, kp_choice_support_window_s REAL, kp_choice_delta REAL,
            kp_choice_beta REAL, kp_choice_gamma REAL, kp_choice_rounds INTEGER,
            kp_choice_skip_camera_ids TEXT, kp_strict_filter INTEGER,
            kp_strict_filter_window_frames INTEGER, kp_strict_filter_min_fraction REAL,
            kp_mask_term_weight REAL, kp_mask_term_window_s REAL, kp_mask_term_classes TEXT, kp_strict_filter_classes TEXT,
            kp_choice_switch_penalty REAL, kp_choice_jump_box REAL,
            person_dot_noise_std REAL, person_dot_gate_mahalanobis REAL,
            person_dot_outlier_threshold REAL, object_dot_noise_std REAL,
            object_dot_gate_mahalanobis REAL, object_dot_outlier_threshold REAL,
            object_corner_noise_std REAL, object_corner_outlier_threshold REAL,
            hand_wrist_min_confidence REAL, dot_seg_mask_tracklet_share REAL, smoother_limits TEXT, explain TEXT,
            keypoint_noise_model TEXT
        );
    )");

    // Session tables
    exec_sql(db, R"(
        CREATE TABLE mocap_sessions (
            id TEXT PRIMARY KEY,
            recorded_at TEXT NOT NULL,
            location TEXT,
            notes TEXT
        );
    )");
    exec_sql(db, R"(
        CREATE TABLE session_cameras (
            session_id TEXT NOT NULL REFERENCES mocap_sessions(id),
            camera_instance_id TEXT NOT NULL,
            label TEXT,
            PRIMARY KEY (session_id, camera_instance_id)
        );
    )");
    exec_sql(db, R"(
        CREATE TABLE extrinsic_calibrations (
            id TEXT PRIMARY KEY,
            session_id TEXT NOT NULL REFERENCES mocap_sessions(id),
            calibrated_at TEXT NOT NULL,
            method TEXT,
            rms_error REAL
        );
    )");
    exec_sql(db, R"(
        CREATE TABLE extrinsic_entries (
            extrinsic_calibration_id TEXT NOT NULL REFERENCES extrinsic_calibrations(id),
            camera_instance_id TEXT NOT NULL,
            R BLOB NOT NULL,
            t BLOB NOT NULL,
            PRIMARY KEY (extrinsic_calibration_id, camera_instance_id)
        );
    )");
    exec_sql(db, R"(
        CREATE TABLE captures (
            id TEXT PRIMARY KEY,
            session_id TEXT NOT NULL REFERENCES mocap_sessions(id),
            extrinsic_calibration_id TEXT NOT NULL REFERENCES extrinsic_calibrations(id),
            capture_number INTEGER NOT NULL,
            label TEXT,
            notes TEXT
        );
    )");
    exec_sql(db, R"(
        CREATE TABLE capture_videos (
            id TEXT PRIMARY KEY,
            shot_id TEXT NOT NULL REFERENCES captures(id),
            camera_instance_id TEXT NOT NULL,
            file_path TEXT NOT NULL,
            first_video_frame INTEGER NOT NULL,
            last_video_frame INTEGER NOT NULL,
            actual_fps REAL NOT NULL,
            camera_mode_id TEXT,
            intrinsics_calibration_id TEXT
        );
    )");
    exec_sql(db, R"(
        CREATE TABLE sync_configs (
            id TEXT PRIMARY KEY,
            shot_id TEXT NOT NULL REFERENCES captures(id),
            created_by TEXT,
            notes TEXT
        );
    )");
    exec_sql(db, R"(
        CREATE TABLE sync_points (
            sync_config_id TEXT NOT NULL REFERENCES sync_configs(id),
            camera_instance_id TEXT NOT NULL,
            shot_video_id TEXT NOT NULL REFERENCES capture_videos(id),
            video_frame INTEGER NOT NULL,
            timestamp_s REAL NOT NULL,
            PRIMARY KEY (sync_config_id, camera_instance_id)
        );
    )");
    exec_sql(db, R"(
        CREATE TABLE pose_observation_sequences (
            id TEXT PRIMARY KEY,
            shot_id TEXT NOT NULL REFERENCES captures(id),
            sync_config_id TEXT NOT NULL REFERENCES sync_configs(id),
            time_start_s REAL NOT NULL,
            time_end_s REAL NOT NULL,
            pose_model TEXT,
            notes TEXT,
            pixels_are_undistorted INTEGER NOT NULL DEFAULT 1,
            detection_run_id TEXT
        );
    )");
    // source: 'body' | 'hand_l' | 'hand_r' -- Phase 2 of hand-detection refinement
    // lets a (camera, frame, person) share multiple source rows instead of one.
    exec_sql(db, R"(
        CREATE TABLE pose_observations (
            sequence_id TEXT NOT NULL REFERENCES pose_observation_sequences(id),
            camera_instance_id TEXT NOT NULL,
            video_frame INTEGER NOT NULL,
            timestamp_s REAL NOT NULL,
            person_id INTEGER NOT NULL,
            source TEXT NOT NULL DEFAULT 'body',
            detection_run_id TEXT,
            kp_blob BLOB NOT NULL,
            noise_scale REAL,
            PRIMARY KEY (sequence_id, camera_instance_id, video_frame, person_id, source)
        );
    )");
    exec_sql(db, R"(
        CREATE TABLE pose_observation_edits (
            id TEXT PRIMARY KEY,
            sequence_id TEXT NOT NULL REFERENCES pose_observation_sequences(id),
            camera_instance_id TEXT NOT NULL,
            video_frame INTEGER NOT NULL,
            kp_blob BLOB NOT NULL,
            kp_mask BLOB NOT NULL,
            created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ','now'))
        );
    )");
    // Keypoint-slot manifest (marker-mocap design doc §4.3) -- a sequence
    // with no rows here (every fixture row inserted before this table
    // existed) keeps the legacy COCO-id-implied layout.
    exec_sql(db, R"(
        CREATE TABLE pose_sequence_keypoints (
            sequence_id TEXT NOT NULL REFERENCES pose_observation_sequences(id),
            obs_source TEXT NOT NULL DEFAULT 'body',
            keypoint_idx INTEGER NOT NULL,
            name TEXT NOT NULL,
            source TEXT NOT NULL,
            PRIMARY KEY (sequence_id, obs_source, keypoint_idx)
        );
    )");

    // ---------- Test data ----------

    // Camera model + mode
    exec_sql(db, "INSERT INTO camera_models VALUES ('model1','Test','Cam','full-frame');");
    exec_sql(db, "INSERT INTO camera_modes VALUES ('mode1','model1',1920,1080,120.0,NULL,NULL);");
    exec_sql(db, "INSERT INTO camera_instances VALUES ('inst1','model1',NULL,'cam1');");

    // Intrinsics (no distortion)
    exec_sql(db,
             "INSERT INTO intrinsics_calibrations "
             "(id,camera_mode_id,calibrated_at,distortion_model,fx,fy,cx,cy) "
             "VALUES ('ic1','mode1','2024-01-01','radtan',1000.0,1000.0,960.0,540.0);");

    // Session
    exec_sql(db, "INSERT INTO mocap_sessions VALUES ('sess1','2024-01-01',NULL,NULL);");
    exec_sql(db,
             "INSERT INTO session_cameras (session_id,camera_instance_id) "
             "VALUES ('sess1','inst1');");

    // Extrinsics: identity R, zero t
    exec_sql(db,
             "INSERT INTO extrinsic_calibrations VALUES ('ec1','sess1','2024-01-01',NULL,NULL);");
    {
        // R = identity (row-major: 1,0,0,0,1,0,0,0,1), t = (0,0,0)
        auto R_blob = encode_float64_blob({1, 0, 0, 0, 1, 0, 0, 0, 1});
        auto t_blob = encode_float64_blob({0, 0, 0});

        sqlite3_stmt* stmt = nullptr;
        std::string sql =
            "INSERT INTO extrinsic_entries (extrinsic_calibration_id, camera_instance_id, R, t) "
            "VALUES ('ec1', 'inst1', ?, ?)";
        sqlite3_prepare_v2(db, sql.c_str(), -1, &stmt, nullptr);
        sqlite3_bind_blob(stmt, 1, R_blob.data(), static_cast<int>(R_blob.size()), SQLITE_STATIC);
        sqlite3_bind_blob(stmt, 2, t_blob.data(), static_cast<int>(t_blob.size()), SQLITE_STATIC);
        sqlite3_step(stmt);
        sqlite3_finalize(stmt);
    }

    // Shot + video + sync
    exec_sql(db, "INSERT INTO captures VALUES ('shot1','sess1','ec1',1,NULL,NULL);");
    exec_sql(
        db,
        "INSERT INTO capture_videos "
        "(id,shot_id,camera_instance_id,file_path,first_video_frame,last_video_frame,actual_fps,"
        "camera_mode_id,intrinsics_calibration_id)"
        " VALUES ('sv1','shot1','inst1','cam1.mp4',0,1000,120.0,'mode1','ic1');");
    exec_sql(db, "INSERT INTO sync_configs VALUES ('sc1','shot1',NULL,NULL);");
    exec_sql(db,
             "INSERT INTO sync_points "
             "(sync_config_id,camera_instance_id,shot_video_id,video_frame,timestamp_s) "
             "VALUES ('sc1','inst1','sv1',0,0.0);");

    // Skeleton
    exec_sql(db,
             "INSERT INTO skeletons "
             "(id,name,yaml_content,created_at) "
             "VALUES ('skel1','test','name: test\njoints: []','2024-01-01');");

    // TrackerConfig
    exec_sql(db,
             "INSERT INTO tracker_configs "
             "(id,name,created_at,alpha,beta,process_noise_std,measurement_noise_std,tracker_fps) "
             "VALUES ('tc1','test','2024-01-01',0.5,2.0,0.15,20.0,120.0);");
    exec_sql(db,
             "INSERT INTO tracker_configs (id,name,created_at) VALUES "
             "('factory-defaults','(factory defaults)','2024-01-01'),"
             "('factory-defaults-hierarchical','(factory defaults, hierarchical)','2024-01-01');");
    exec_sql(db,
             "INSERT INTO tracker_configs (id,name,created_at,tracker_fps,active_joint_groups) "
             "VALUES ('tc_main','parent main','2024-01-01',120.0,'[\"main\"]');");
    exec_sql(db,
             "INSERT INTO tracker_configs (id,name,created_at,tracker_fps,kp_candidates_enabled,"
             "kp_candidate_peak_weight,kp_candidate_tracklet_multiplier) "
             "VALUES ('tc_kp','candidates','2024-01-01',120.0,1,1.5,3.0);");
    exec_sql(db,
             "INSERT INTO tracker_configs (id,name,created_at,tracker_fps,kp_candidates_enabled,"
             "kp_candidate_choice,kp_choice_support_window_s,kp_choice_delta,kp_choice_beta,"
             "kp_choice_gamma,kp_choice_rounds,kp_choice_skip_camera_ids,kp_strict_filter,"
             "kp_strict_filter_window_frames,kp_strict_filter_min_fraction,kp_mask_term_weight,"
             "kp_mask_term_window_s,kp_mask_term_classes,kp_strict_filter_classes,"
             "kp_choice_switch_penalty,kp_choice_jump_box) "
             "VALUES ('tc_win','window','2024-01-01',120.0,1,'window',1.5,0.5,0.4,0.1,2,'[3,4]',"
             "1,8,0.6,0.3,2.5,'body,feet','body,hands',0.7,0.06);");

    exec_sql(db,
             "INSERT INTO tracker_configs (id,name,created_at,tracker_fps,person_dot_noise_std,"
             "object_dot_gate_mahalanobis,object_dot_outlier_threshold,object_corner_noise_std,"
             "object_corner_outlier_threshold,hand_wrist_min_confidence,smoother_limits,explain) "
             "VALUES ('tc_dots','per kind','2024-01-01',120.0,3.0,1.0,20.0,4.0,15.0,3.5,'project',"
             "'dots');");
    exec_sql(db,
             "INSERT INTO tracker_configs (id,name,created_at,tracker_fps,explain) "
             "VALUES ('tc_bad_explain','unknown topic','2024-01-01',120.0,'dots,hands');");
    exec_sql(db,
             "INSERT INTO tracker_configs (id,name,created_at,tracker_fps,keypoint_noise_model) "
             "VALUES ('tc_kp_noise','noise table','2024-01-01',120.0,'{\"classes\": {\"body\": "
             "{\"confidence_edges\": [3], \"sigma_scale_px\": [null, 4.0], "
             "\"sigma_const_px\": [0, 2.0], \"min_confidence\": 2.5}}, \"keypoints\": "
             "{\"soma77:LeftHand\": {\"class\": \"body\", \"factor\": 1.5}}, "
             "\"fitted_from\": {\"trial\": \"t\"}}');");
    exec_sql(db,
             "INSERT INTO tracker_configs (id,name,created_at,tracker_fps,keypoint_noise_model) "
             "VALUES ('tc_bad_kp_noise','bad table','2024-01-01',120.0,'{\"classes\": {}, "
             "\"keypoints\": {\"soma77:LeftHand\": {\"class\": \"body\"}}}');");
    exec_sql(db,
             "INSERT INTO tracker_configs (id,name,created_at,tracker_fps,object_dot_noise_std) "
             "VALUES ('tc_bad_dots','zero noise','2024-01-01',120.0,0.0);");

    // Pose observation sequence
    exec_sql(db,
             "INSERT INTO pose_observation_sequences "
             "(id,shot_id,sync_config_id,time_start_s,time_end_s) "
             "VALUES ('seq1','shot1','sc1',0.0,1.0);");

    // Pose observations: 2 frames, 4 keypoints each (x,y,conf as float32)
    // Keypoints: coco IDs 0,1,2,3 with confidence 0.9 each
    {
        // float32[4,3]: (100,200,0.9), (110,210,0.9), (120,220,0.9), (130,230,0.9)
        std::vector<float> kps = {100.f, 200.f, 0.9f, 110.f, 210.f, 0.9f,
                                  120.f, 220.f, 0.9f, 130.f, 230.f, 0.9f};
        auto kp_blob = encode_float32_blob(kps);

        for (int frame = 0; frame < 2; ++frame) {
            double ts = frame * (1.0 / 120.0);
            std::string sql =
                "INSERT INTO pose_observations "
                "(sequence_id, camera_instance_id, video_frame, timestamp_s, person_id, kp_blob) "
                "VALUES ('seq1', 'inst1', " +
                std::to_string(frame) + ", " + std::to_string(ts) + ", 0, ?)";
            sqlite3_stmt* stmt = nullptr;
            sqlite3_prepare_v2(db, sql.c_str(), -1, &stmt, nullptr);
            sqlite3_bind_blob(stmt, 1, kp_blob.data(), static_cast<int>(kp_blob.size()),
                              SQLITE_STATIC);
            sqlite3_step(stmt);
            sqlite3_finalize(stmt);
        }
    }

    // ---------- Multi-source (Phase 2 hand-detection refinement) fixture ----------
    // A second sequence, isolated from seq1's fixed observation-count assertions,
    // covering 'body' + 'hand_l' + 'hand_r' rows sharing one (camera, frame) group.
    exec_sql(db,
             "INSERT INTO pose_observation_sequences "
             "(id,shot_id,sync_config_id,time_start_s,time_end_s) "
             "VALUES ('seq_hands','shot1','sc1',0.0,1.0);");
    {
        auto make_kp_blob = [](int n,
                               std::vector<std::pair<int, std::array<float, 3>>> const& set) {
            std::vector<float> kps(static_cast<size_t>(n) * 3, 0.f);
            for (auto const& [idx, v] : set) {
                kps[static_cast<size_t>(idx) * 3 + 0] = v[0];
                kps[static_cast<size_t>(idx) * 3 + 1] = v[1];
                kps[static_cast<size_t>(idx) * 3 + 2] = v[2];
            }
            return encode_float32_blob(kps);
        };
        auto insert_row = [&](int frame, std::string const& source,
                              std::vector<uint8_t> const& blob, double noise_scale) {
            std::string sql =
                "INSERT INTO pose_observations "
                "(sequence_id, camera_instance_id, video_frame, timestamp_s, person_id, source,"
                " kp_blob, noise_scale) "
                "VALUES ('seq_hands', 'inst1', " +
                std::to_string(frame) + ", " + std::to_string(frame * (1.0 / 120.0)) + ", 0, '" +
                source + "', ?, " + std::to_string(noise_scale) + ")";
            sqlite3_stmt* stmt = nullptr;
            sqlite3_prepare_v2(db, sql.c_str(), -1, &stmt, nullptr);
            sqlite3_bind_blob(stmt, 1, blob.data(), static_cast<int>(blob.size()), SQLITE_STATIC);
            sqlite3_step(stmt);
            sqlite3_finalize(stmt);
        };

        // Frame 0: 'body' (coco 0, 5) + 'hand_l' (local 4 -> coco 95) + 'hand_r' (local 4 -> coco
        // 116). This frame also carries edits (below) -- used by the merge+edit test case.
        insert_row(0, "body", make_kp_blob(133, {{0, {10.f, 20.f, 0.9f}}, {5, {50.f, 60.f, 0.9f}}}),
                   2.0);
        insert_row(0, "hand_l", make_kp_blob(21, {{4, {150.f, 160.f, 0.5f}}}), 0.3);
        insert_row(0, "hand_r", make_kp_blob(21, {{4, {170.f, 180.f, 0.6f}}}), 0.4);

        // Frame 1: 'body' only -- confirms grouping doesn't leak frame 0's hand rows in.
        insert_row(1, "body", make_kp_blob(133, {{0, {11.f, 21.f, 0.9f}}, {5, {51.f, 61.f, 0.9f}}}),
                   2.5);

        // Frame 2: same shape as frame 0 but no edits -- used by the pure-merge test
        // to check raw per-source crop_scale/values survive the merge untouched.
        insert_row(2, "body", make_kp_blob(133, {{0, {12.f, 22.f, 0.9f}}, {5, {52.f, 62.f, 0.9f}}}),
                   2.2);
        insert_row(2, "hand_l", make_kp_blob(21, {{4, {152.f, 162.f, 0.5f}}}), 0.32);
        insert_row(2, "hand_r", make_kp_blob(21, {{4, {172.f, 182.f, 0.6f}}}), 0.42);

        // Frame 3: Idea 3 (automated post-edit redetection) -- 'hand_l.refined'
        // must override 'hand_l' for the same slot. Inserted deliberately out of
        // precedence order ('.refined' row written *before* its plain 'hand_l'
        // counterpart) since the SELECT has no ORDER BY on source -- this must
        // not matter to the merge result.
        insert_row(3, "hand_l.refined", make_kp_blob(21, {{4, {350.f, 360.f, 0.7f}}}), 0.15);
        insert_row(3, "body", make_kp_blob(133, {{0, {13.f, 23.f, 0.9f}}, {5, {53.f, 63.f, 0.9f}}}),
                   2.3);
        insert_row(3, "hand_l", make_kp_blob(21, {{4, {153.f, 163.f, 0.5f}}}), 0.33);
        insert_row(3, "hand_r", make_kp_blob(21, {{4, {173.f, 183.f, 0.6f}}}), 0.43);

        // Frame 4: NO 'body' row at all -- body detection can drop a frame a
        // refined pass still covers (e.g. a hand track surviving on its own
        // persisted crop past where body tracking lost the person). Also
        // carries an edit (below) touching a body-range index, to confirm the
        // merged array is still a full 133-wide placeholder rather than
        // truncated to hand_l's own 21-wide row.
        insert_row(4, "hand_l", make_kp_blob(21, {{4, {450.f, 460.f, 0.55f}}}), 0.34);
    }

    // Edits for seq_hands frame 0: one body-range index (5) and one hand-range
    // index (95, inside the hand_l 91-111 range) overridden in the same frame,
    // exercising db::apply_keypoint_edits against the *merged* 133-wide array.
    {
        std::vector<float> edit_kps(133 * 3, 0.f);
        edit_kps[5 * 3 + 0] = 555.f;  // body-range override
        edit_kps[5 * 3 + 1] = 556.f;
        edit_kps[5 * 3 + 2] = 0.f;     // is_outlier=0 -> apply x/y, confidence=1
        edit_kps[95 * 3 + 0] = 995.f;  // hand-range override
        edit_kps[95 * 3 + 1] = 996.f;
        edit_kps[95 * 3 + 2] = 0.f;
        auto edit_blob = encode_float32_blob(edit_kps);

        std::vector<uint8_t> mask(17, 0);  // ceil(133/8) = 17 bytes
        mask[5 / 8] |= static_cast<uint8_t>(1u << (5 % 8));
        mask[95 / 8] |= static_cast<uint8_t>(1u << (95 % 8));

        bind_and_step(db,
                      "INSERT INTO pose_observation_edits "
                      "(id, sequence_id, camera_instance_id, video_frame, kp_blob, kp_mask) "
                      "VALUES ('edit1', 'seq_hands', 'inst1', 0, ?, ?)",
                      edit_blob, mask);
    }

    // Edit for seq_hands frame 4 (no 'body' row present -- see fixture above):
    // a body-range index (5), sized for the full 133-wide layout. Must not
    // throw a size-mismatch against a 21-wide hand-only row.
    {
        std::vector<float> edit_kps(133 * 3, 0.f);
        edit_kps[5 * 3 + 0] = 445.f;
        edit_kps[5 * 3 + 1] = 446.f;
        edit_kps[5 * 3 + 2] = 0.f;  // is_outlier=0 -> apply x/y, confidence=1
        auto edit_blob = encode_float32_blob(edit_kps);

        std::vector<uint8_t> mask(17, 0);  // ceil(133/8) = 17 bytes
        mask[5 / 8] |= static_cast<uint8_t>(1u << (5 % 8));

        bind_and_step(db,
                      "INSERT INTO pose_observation_edits "
                      "(id, sequence_id, camera_instance_id, video_frame, kp_blob, kp_mask) "
                      "VALUES ('edit2', 'seq_hands', 'inst1', 4, ?, ?)",
                      edit_blob, mask);
    }

    // ---------- Marker-based-mocap object sequence (design doc §7.1) --
    // source='markers', no 'body' row ever, resolved via
    // pose_sequence_keypoints instead of a COCO id. Regression fixture for the
    // "primary-source row is whichever row isn't a recognized overlay, not
    // hardcoded to the literal name 'body'" fix. ----------
    exec_sql(db,
             "INSERT INTO pose_observation_sequences "
             "(id,shot_id,sync_config_id,time_start_s,time_end_s) "
             "VALUES ('seq_markers','shot1','sc1',0.0,1.0);");
    exec_sql(db,
             "INSERT INTO pose_sequence_keypoints (sequence_id, keypoint_idx, name, source) VALUES "
             "('seq_markers', 0, 'hilt:c0', 'aruco'),"
             "('seq_markers', 1, 'hilt:c1', 'aruco'),"
             "('seq_markers', 2, 'hilt:c2', 'aruco'),"
             "('seq_markers', 3, 'hilt:c3', 'aruco');");
    {
        auto make_marker_blob = [](std::vector<std::array<float, 3>> const& corners) {
            std::vector<float> kps;
            for (auto const& c : corners) {
                kps.push_back(c[0]);
                kps.push_back(c[1]);
                kps.push_back(c[2]);
            }
            return encode_float32_blob(kps);
        };
        auto insert_markers_row = [&](int frame, std::vector<std::array<float, 3>> const& corners) {
            std::string sql =
                "INSERT INTO pose_observations "
                "(sequence_id, camera_instance_id, video_frame, timestamp_s, person_id, source,"
                " kp_blob, noise_scale) "
                "VALUES ('seq_markers', 'inst1', " +
                std::to_string(frame) + ", " + std::to_string(frame * (1.0 / 120.0)) +
                ", 0, 'markers', ?, 1.0)";
            sqlite3_stmt* stmt = nullptr;
            sqlite3_prepare_v2(db, sql.c_str(), -1, &stmt, nullptr);
            auto blob = make_marker_blob(corners);
            sqlite3_bind_blob(stmt, 1, blob.data(), static_cast<int>(blob.size()), SQLITE_STATIC);
            sqlite3_step(stmt);
            sqlite3_finalize(stmt);
        };
        // Frame 0: all 4 corners seen.
        insert_markers_row(0, {{{100.f, 200.f, 1.f}},
                               {{110.f, 200.f, 1.f}},
                               {{110.f, 210.f, 1.f}},
                               {{100.f, 210.f, 1.f}}});
        // Frame 1: corner 2 not seen (NaN-equivalent: confidence 0) -- must be
        // filtered by min_confidence, not crash or misalign the other three.
        insert_markers_row(1, {{{101.f, 201.f, 1.f}},
                               {{111.f, 201.f, 1.f}},
                               {{0.f, 0.f, 0.f}},
                               {{101.f, 211.f, 1.f}}});

        // Frame 2: no 'markers' row at all -- the group's only row is a
        // synthetic 'hand_l'-sourced one, forcing the null-body_row ("no
        // base/primary row for this group") branch even though a real
        // object sequence never actually produces a hand_l overlay row.
        // Regression fixture for the fix generalizing that branch's
        // full-width placeholder from the literal kFullBodyNKp=133 (a
        // COCO-133 person assumption) to this sequence's own manifest
        // width (4, from the pose_sequence_keypoints rows above) --
        // without it, applying the frame-2 edit below (sized to the real
        // 4-keypoint manifest width) against a synthesized 133-wide
        // placeholder throws "edit blob has 4 keypoints, expected 133".
        insert_markers_row(2, {{{1.f, 2.f, 1.f}}});  // 1 corner only; source overridden below
        exec_sql(db,
                 "UPDATE pose_observations SET source='hand_l' "
                 "WHERE sequence_id='seq_markers' AND video_frame=2");

        std::vector<float> edit_kps(4 * 3, 0.f);
        edit_kps[0 * 3 + 0] = 300.f;
        edit_kps[0 * 3 + 1] = 301.f;
        edit_kps[0 * 3 + 2] = 0.f;  // is_outlier=0 -> apply x/y, confidence=1
        auto edit_blob = encode_float32_blob(edit_kps);

        std::vector<uint8_t> mask(1, 0);  // ceil(4/8) = 1 byte
        mask[0] |= 1u;                    // slot 0 only

        bind_and_step(db,
                      "INSERT INTO pose_observation_edits "
                      "(id, sequence_id, camera_instance_id, video_frame, kp_blob, kp_mask) "
                      "VALUES ('edit_markers_ghost', 'seq_markers', 'inst1', 2, ?, ?)",
                      edit_blob, mask);

        // ---------- Anonymous reflective-dot candidates on the same sequence
        // (source='dots'): person_id=0 as a placeholder -- dot candidates are
        // scene-wide, not tied to a tracked subject, but pose_observations'
        // primary key still requires one. A different candidate count per
        // frame (3, then 1) exercises the variable-N blob width. ----------
        // Count-prefixed format: int32 candidate count, then
        // float32[count, 9] (px, py, area, compactness, major_axis,
        // minor_axis, dir_x, dir_y, tracklet_id) -- see db_cache.py's
        // encode_dot_candidates().
        auto make_dots_blob = [](std::vector<std::array<float, 9>> const& candidates) {
            std::vector<uint8_t> out;
            auto const n = static_cast<int32_t>(candidates.size());
            out.resize(sizeof(int32_t));
            std::memcpy(out.data(), &n, sizeof(int32_t));
            std::vector<float> vals;
            for (auto const& c : candidates) {
                vals.insert(vals.end(), c.begin(), c.end());
            }
            auto payload = encode_float32_blob(vals);
            out.insert(out.end(), payload.begin(), payload.end());
            return out;
        };
        auto insert_dots_row = [&](int frame, std::vector<std::array<float, 9>> const& candidates) {
            std::string sql =
                "INSERT INTO pose_observations "
                "(sequence_id, camera_instance_id, video_frame, timestamp_s, person_id, source,"
                " kp_blob, noise_scale) "
                "VALUES ('seq_markers', 'inst1', " +
                std::to_string(frame) + ", " + std::to_string(frame * (1.0 / 120.0)) +
                ", 0, 'dots', ?, NULL)";
            sqlite3_stmt* stmt = nullptr;
            sqlite3_prepare_v2(db, sql.c_str(), -1, &stmt, nullptr);
            auto blob = make_dots_blob(candidates);
            sqlite3_bind_blob(stmt, 1, blob.data(), static_cast<int>(blob.size()), SQLITE_STATIC);
            sqlite3_step(stmt);
            sqlite3_finalize(stmt);
        };
        // px, py, area, compactness, major_axis, minor_axis, dir_x, dir_y, tracklet_id
        insert_dots_row(0, {{{400.f, 500.f, 12.5f, 0.90f, 4.0f, 4.0f, 0.0f, 0.0f, 7.0f}},
                            {{410.f, 505.f, 10.0f, 0.85f, 3.6f, 3.6f, 0.0f, 0.0f, -1.0f}},
                            {{420.f, 510.f, 15.0f, 0.92f, 4.4f, 4.4f, 0.0f, 0.0f, -1.0f}}});
        insert_dots_row(1, {{{450.f, 460.f, 8.0f, 0.80f, 3.2f, 3.2f, 0.6f, 0.8f, 7.0f}}});
    }

    // ---------- Pose model manifests per observation source ----------
    // Row (frame 0, camera inst1): slot i of a blob of width `n` is at (base + i, base_y + i)
    // with confidence 1.
    auto insert_blob_row = [&](std::string const& seq, std::string const& source, int n,
                               float base_x, float base_y) {
        std::vector<float> kps;
        for (int i = 0; i < n; ++i) {
            kps.push_back(base_x + static_cast<float>(i));
            kps.push_back(base_y + static_cast<float>(i));
            kps.push_back(1.f);
        }
        auto blob = encode_float32_blob(kps);
        std::string sql =
            "INSERT INTO pose_observations "
            "(sequence_id, camera_instance_id, video_frame, timestamp_s, person_id, source, "
            "kp_blob, noise_scale) VALUES ('" +
            seq + "', 'inst1', 0, 0.0, 0, '" + source + "', ?, 1.0)";
        sqlite3_stmt* stmt = nullptr;
        sqlite3_prepare_v2(db, sql.c_str(), -1, &stmt, nullptr);
        sqlite3_bind_blob(stmt, 1, blob.data(), static_cast<int>(blob.size()), SQLITE_STATIC);
        sqlite3_step(stmt);
        sqlite3_finalize(stmt);
    };
    auto insert_manifest = [&](std::string const& seq, std::string const& obs_source, int n,
                               std::string const& model,
                               std::vector<std::pair<int, std::string>> const& named) {
        for (int i = 0; i < n; ++i) {
            std::string name = model + ":slot" + std::to_string(i);
            for (auto const& [idx, nm] : named)
                if (idx == i)
                    name = nm;
            exec_sql(db,
                     "INSERT INTO pose_sequence_keypoints "
                     "(sequence_id, obs_source, keypoint_idx, name, source) VALUES ('" +
                         seq + "', '" + obs_source + "', " + std::to_string(i) + ", '" + name +
                         "', '" + model + "')");
        }
    };
    for (char const* id :
         {"seq_soma", "seq_soma_bare", "seq_soma_body_edit", "seq_soma_wide_edit",
          "seq_coco_manifest", "seq_unbound", "seq_kpc", "seq_soma_wrist_rejected",
          "seq_soma_wrist_placed", "seq_soma_no_body", "seq_roots_apart", "seq_roots_collapsed"})
        exec_sql(db, std::string("INSERT INTO pose_observation_sequences "
                                 "(id,shot_id,sync_config_id,time_start_s,time_end_s) "
                                 "VALUES ('") +
                         id + "','shot1','sc1',0.0,1.0)");
    // Both hand rows, their roots 100 px and 5 px apart.
    for (auto const& [seq, right_x] : {std::pair<std::string, float>{"seq_roots_apart", 2100.f},
                                       {"seq_roots_collapsed", 2005.f}}) {
        insert_blob_row(seq, "body", 77, 1000.f, 500.f);
        insert_blob_row(seq, "hand_l", 21, 2000.f, 600.f);
        insert_blob_row(seq, "hand_r", 21, right_x, 600.f);
        insert_manifest(seq, "body", 77, "soma77",
                        {{14, "soma77:LeftHand"},
                         {16, "soma77:LeftHandThumb2"},
                         {19, "soma77:LeftHandIndex1"}});
        insert_manifest(seq, "hand_l", 21, "hand21", {{0, "hand21:left_hand_root"}});
        insert_manifest(seq, "hand_r", 21, "hand21", {{5, "hand21:left_index_1"}});
    }
    // A SOMA-77 body blob (x = 1000 + slot) with refined left-hand rows (x = 2000 + slot).
    insert_blob_row("seq_soma", "body", 77, 1000.f, 500.f);
    insert_blob_row("seq_soma", "hand_l", 21, 2000.f, 600.f);
    insert_manifest(
        "seq_soma", "body", 77, "soma77",
        {{14, "soma77:LeftHand"}, {15, "soma77:LeftHandThumb1"}, {19, "soma77:LeftHandIndex1"}});
    insert_manifest("seq_soma", "hand_l", 21, "hand21",
                    {{0, "hand21:left_hand_root"}, {5, "hand21:left_index_1"}});
    // SOMA body and left-hand rows with an edit as wide as the body, and with one covering both
    // hands although the frame has no right-hand row.
    auto insert_soma_edit = [&](std::string const& seq, int n, std::vector<int> const& rejected,
                                std::vector<int> const& placed) {
        insert_blob_row(seq, "body", 77, 1000.f, 500.f);
        insert_blob_row(seq, "hand_l", 21, 2000.f, 600.f);
        insert_manifest(seq, "body", 77, "soma77",
                        {{14, "soma77:LeftHand"}, {19, "soma77:LeftHandIndex1"}});
        insert_manifest(seq, "hand_l", 21, "hand21", {{0, "hand21:left_hand_root"}});
        insert_manifest(seq, "hand_r", 21, "hand21", {{5, "hand21:left_index_1"}});
        std::vector<float> kps(static_cast<size_t>(n) * 3, 0.f);
        std::vector<uint8_t> mask(static_cast<size_t>((n + 7) / 8), 0);
        auto flag = [&](int i) { mask[i / 8] |= static_cast<uint8_t>(1u << (i % 8)); };
        for (int i : rejected) {
            flag(i);
            kps[static_cast<size_t>(i) * 3 + 2] = 1.f;
        }
        for (int i : placed) {
            flag(i);
            kps[static_cast<size_t>(i) * 3] = 3000.f + static_cast<float>(i);
        }
        bind_and_step(db,
                      ("INSERT INTO pose_observation_edits "
                       "(id, sequence_id, camera_instance_id, video_frame, kp_blob, kp_mask) "
                       "VALUES ('edit_" +
                       seq + "', '" + seq + "', 'inst1', 0, ?, ?)")
                          .c_str(),
                      encode_float32_blob(kps), mask);
    };
    insert_soma_edit("seq_soma_body_edit", 77, {14}, {19});
    insert_soma_edit("seq_soma_wide_edit", 119, {14}, {98 + 5});
    // Hand rows against the body wrist: a rejected left wrist beside an untouched right one; a
    // hand-placed left wrist; a frame without a body row. The last two and the first have a
    // left-hand keypoint (slot 77) or the wrist placed by hand.
    insert_soma_edit("seq_soma_wrist_rejected", 119, {14}, {77});
    insert_blob_row("seq_soma_wrist_rejected", "hand_l.refined", 21, 2500.f, 600.f);
    insert_blob_row("seq_soma_wrist_rejected", "hand_r", 21, 4000.f, 600.f);
    insert_soma_edit("seq_soma_wrist_placed", 119, {}, {14});
    insert_soma_edit("seq_soma_no_body", 119, {}, {77});
    exec_sql(db,
             "DELETE FROM pose_observations WHERE sequence_id = 'seq_soma_no_body' AND "
             "source = 'body'");
    // SOMA names written before landmarks were model-qualified.
    insert_blob_row("seq_soma_bare", "body", 20, 1000.f, 500.f);
    insert_manifest("seq_soma_bare", "body", 20, "soma77", {{14, "LeftHand"}});
    {
        // The bare names are exactly the model's names without the prefix.
        exec_sql(db,
                 "UPDATE pose_sequence_keypoints SET name = substr(name, 8) "
                 "WHERE sequence_id = 'seq_soma_bare' AND name LIKE 'soma77:%'");
    }
    // A SOMA body row plus keypoint candidates: keypoint 14 (LeftHand) has a strong and a weaker
    // maximum, keypoint 19 (LeftHandIndex1) one, keypoint 5 (no marker) one, keypoint 14 a last one
    // below the confidence floor. Blob layout: int32 n, int32 n_fields = 6, float32[n, 6]
    // keypoint_idx, x, y, peak, rank, tracklet_id.
    insert_blob_row("seq_kpc", "body", 77, 1000.f, 500.f);
    insert_manifest("seq_kpc", "body", 77, "soma77",
                    {{14, "soma77:LeftHand"}, {19, "soma77:LeftHandIndex1"}});
    insert_manifest("seq_kpc", "kp_candidates", 77, "soma77",
                    {{14, "soma77:LeftHand"}, {19, "soma77:LeftHandIndex1"}});
    {
        std::vector<std::array<float, 6>> const rows = {{14.f, 1100.f, 500.f, 0.9f, 0.f, 3.f},
                                                        {14.f, 1130.f, 520.f, 0.3f, 1.f, 4.f},
                                                        {19.f, 1200.f, 600.f, 0.8f, 0.f, -1.f},
                                                        {5.f, 900.f, 900.f, 0.7f, 0.f, 8.f},
                                                        {14.f, 1300.f, 700.f, 0.05f, 2.f, 9.f}};
        std::vector<uint8_t> blob(8 + rows.size() * 6 * 4);
        int32_t const header[2] = {static_cast<int32_t>(rows.size()), 6};
        std::memcpy(blob.data(), header, 8);
        std::memcpy(blob.data() + 8, rows.data(), rows.size() * 6 * 4);
        sqlite3_stmt* stmt = nullptr;
        sqlite3_prepare_v2(
            db,
            "INSERT INTO pose_observations (sequence_id, camera_instance_id, video_frame, "
            "timestamp_s, person_id, source, kp_blob, noise_scale) "
            "VALUES ('seq_kpc', 'inst1', 0, 0.0, 0, 'kp_candidates', ?, 2.0)",
            -1, &stmt, nullptr);
        sqlite3_bind_blob(stmt, 1, blob.data(), static_cast<int>(blob.size()), SQLITE_STATIC);
        sqlite3_step(stmt);
        sqlite3_finalize(stmt);
    }
    // A COCO-133 body blob with a manifest of coco133 landmarks.
    insert_blob_row("seq_coco_manifest", "body", 133, 1000.f, 500.f);
    insert_manifest("seq_coco_manifest", "body", 133, "coco133",
                    {{9, "coco133:left_wrist"}, {15, "coco133:left_ankle"}});
    // A SOMA body blob that no marker of the test skeletons claims.
    insert_blob_row("seq_unbound", "body", 77, 1000.f, 500.f);
    insert_manifest("seq_unbound", "body", 77, "soma77", {});

    sqlite3_close(db);
}

// One-time fixture setup: created lazily by the first test that calls this
static fs::path ensure_fixture() {
    static bool created = false;
    if (!created) {
        create_fixture_db();
        created = true;
    }
    return fixture_db_path();
}

// ---------------------------------------------------------------------------
// Helper: create a minimal Skeleton with 4 markers (coco IDs 0-3)
// ---------------------------------------------------------------------------
static Skeleton make_test_skeleton() {
    Skeleton s;
    s.add_joint("root", std::nullopt, JointType::FIXED, Eigen::Vector3d::Zero());
    s.add_marker("nose", 0, Eigen::Vector3d::Zero(), 0);
    s.add_marker("left_eye", 0, Eigen::Vector3d(0.05, 0, 0), 1);
    s.add_marker("right_eye", 0, Eigen::Vector3d(-0.05, 0, 0), 2);
    s.add_marker("left_ear", 0, Eigen::Vector3d(0.1, 0, 0), 3);
    return s;
}

// ---------------------------------------------------------------------------
// Helper: skeleton with markers spanning both a 'body' index (5) and the
// 'hand_l' (coco 95 = 91+4) / 'hand_r' (coco 116 = 112+4) index ranges, for
// exercising the multi-source merge in load_observations.
// ---------------------------------------------------------------------------
static Skeleton make_test_skeleton_with_hands() {
    Skeleton s;
    s.add_joint("root", std::nullopt, JointType::FIXED, Eigen::Vector3d::Zero());
    s.add_marker("nose", 0, Eigen::Vector3d::Zero(), 0);
    s.add_marker("body5", 0, Eigen::Vector3d(0.02, 0, 0), 5);
    s.add_marker("hand_l4", 0, Eigen::Vector3d(0.03, 0, 0), 95);
    s.add_marker("hand_r4", 0, Eigen::Vector3d(0.04, 0, 0), 116);
    return s;
}

// ---------------------------------------------------------------------------
// Helper: root-only "prop" skeleton with track/landmark-bound markers (no
// coco_id at all) -- design doc §5.1/§5.3, resolved via pose_sequence_keypoints
// rather than a COCO id.
// ---------------------------------------------------------------------------
static Skeleton make_test_object_skeleton() {
    Skeleton s;
    s.add_joint("prop_root", std::nullopt, JointType::FIXED, Eigen::Vector3d::Zero());
    s.add_input_track("prop_markers", "labeled_points");
    s.add_marker("hilt:c0", 0, Eigen::Vector3d(0.0, 0.0, 0.0), std::nullopt, "prop_markers",
                 "hilt:c0");
    s.add_marker("hilt:c1", 0, Eigen::Vector3d(0.05, 0.0, 0.0), std::nullopt, "prop_markers",
                 "hilt:c1");
    s.add_marker("hilt:c2", 0, Eigen::Vector3d(0.05, 0.05, 0.0), std::nullopt, "prop_markers",
                 "hilt:c2");
    s.add_marker("hilt:c3", 0, Eigen::Vector3d(0.0, 0.05, 0.0), std::nullopt, "prop_markers",
                 "hilt:c3");
    return s;
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

TEST_CASE("SessionReader load_skeleton_yaml", "[session_reader]") {
    auto db_path = ensure_fixture();
    SessionReader reader(db_path.string());

    auto yaml = reader.load_skeleton_yaml("skel1");
    REQUIRE(yaml == "name: test\njoints: []");
}

TEST_CASE("SessionReader resolve_id prefers an exact id or name to the prefix",
          "[session_reader]") {
    auto db_path = ensure_fixture();
    SessionReader reader(db_path.string());

    auto resolve = [&](char const* given) { return reader.resolve_id("tracker_configs", given); };
    CHECK(resolve("factory-defaults") == "factory-defaults");
    CHECK(resolve("factory-defaults-hierarchical") == "factory-defaults-hierarchical");
    CHECK(resolve("factory-defaults-h") == "factory-defaults-hierarchical");
    CHECK(resolve("(factory defaults)") == "factory-defaults");
    CHECK_THROWS_WITH(resolve("factory"), Catch::Matchers::ContainsSubstring("Ambiguous"));
    CHECK_THROWS_WITH(resolve("nothing"), Catch::Matchers::ContainsSubstring("No tracker_configs"));
    CHECK(reader.resolve_id("skeletons", "skel1") == "skel1");
}

TEST_CASE("SessionReader load_tracker_config", "[session_reader]") {
    auto db_path = ensure_fixture();
    SessionReader reader(db_path.string());

    auto cfg = reader.load_tracker_config("tc1");

    REQUIRE(cfg.tracker_fps == Catch::Approx(120.0));
    REQUIRE(cfg.tracker.ukf_alpha == Catch::Approx(0.5));
    REQUIRE(cfg.tracker.ukf_beta == Catch::Approx(2.0));
    REQUIRE(cfg.tracker.process_noise_std == Catch::Approx(0.15));
    REQUIRE(cfg.tracker.calib_noise_std == Catch::Approx(20.0));

    // Columns not set should keep TrackerConfig defaults
    REQUIRE(cfg.tracker.ukf_kappa == Catch::Approx(TrackerConfig{}.ukf_kappa));
    REQUIRE(cfg.tracker.cross_person_max_world_mm ==
            Catch::Approx(TrackerConfig{}.cross_person_max_world_mm));
    REQUIRE(cfg.tracker.cross_person_min_confidence ==
            Catch::Approx(TrackerConfig{}.cross_person_min_confidence));
    REQUIRE(cfg.tracker.cross_person_max_n == TrackerConfig{}.cross_person_max_n);
    REQUIRE(cfg.tracker.dot_streak_velocity_enabled == TrackerConfig{}.dot_streak_velocity_enabled);
    REQUIRE(cfg.tracker.dot_streak_k_window == TrackerConfig{}.dot_streak_k_window);
    REQUIRE(cfg.tracker.dot_streak_k_min_samples == TrackerConfig{}.dot_streak_k_min_samples);
    REQUIRE(cfg.tracker.dot_streak_min_displacement_px ==
            Catch::Approx(TrackerConfig{}.dot_streak_min_displacement_px));
    REQUIRE(cfg.tracker.dot_streak_min_elongation_px ==
            Catch::Approx(TrackerConfig{}.dot_streak_min_elongation_px));
    REQUIRE(cfg.tracker.dot_streak_velocity_noise_std ==
            Catch::Approx(TrackerConfig{}.dot_streak_velocity_noise_std));
    REQUIRE(cfg.tracker.process_noise_vel_max_multiplier ==
            Catch::Approx(TrackerConfig{}.process_noise_vel_max_multiplier));
    REQUIRE(cfg.tracker.dot_assignment_gate_mahalanobis ==
            Catch::Approx(TrackerConfig{}.dot_assignment_gate_mahalanobis));
    REQUIRE(cfg.tracker.dot_tracklet_gate_multiplier ==
            Catch::Approx(TrackerConfig{}.dot_tracklet_gate_multiplier));
}

TEST_CASE("SessionReader load_tracker_config reads the parent stage's joint groups",
          "[session_reader]") {
    auto db_path = ensure_fixture();
    SessionReader reader(db_path.string());

    REQUIRE(reader.load_tracker_config("tc1").tracker.active_joint_groups.empty());
    REQUIRE(reader.load_tracker_config("tc_main").tracker.active_joint_groups ==
            std::vector<std::string>{"main"});
}

TEST_CASE("SessionReader load_tracker_config reads the dot settings of each subject kind",
          "[session_reader]") {
    auto db_path = ensure_fixture();
    SessionReader reader(db_path.string());

    auto const plain = reader.load_tracker_config("tc1").tracker;
    for (auto const* dot : {&plain.person_dot, &plain.object_dot}) {
        REQUIRE_FALSE(dot->noise_std.has_value());
        REQUIRE_FALSE(dot->gate_mahalanobis.has_value());
        REQUIRE_FALSE(dot->outlier_threshold.has_value());
    }

    auto config = reader.load_tracker_config("tc_dots").tracker;
    REQUIRE(config.subject_dot().noise_std == 3.0);  // a person unless said otherwise
    REQUIRE_FALSE(config.subject_dot().gate_mahalanobis.has_value());
    config.subject_is_object = true;
    REQUIRE_FALSE(config.subject_dot().noise_std.has_value());
    REQUIRE(config.subject_dot().gate_mahalanobis == 1.0);
    REQUIRE(config.subject_dot().outlier_threshold == 20.0);
    REQUIRE(config.object_corner_noise_std == 4.0);
    REQUIRE(config.object_corner_outlier_threshold == 15.0);
    REQUIRE(config.hand_wrist_min_confidence == 3.5);
    REQUIRE(plain.hand_wrist_min_confidence == 0.0);
    REQUIRE(config.smoother_limits == "project");
    REQUIRE(plain.smoother_limits == "off");
    REQUIRE(config.explain == "dots");
    REQUIRE(plain.explain.empty());
    REQUIRE_FALSE(plain.object_corner_noise_std.has_value());
    REQUIRE_FALSE(plain.object_corner_outlier_threshold.has_value());

    REQUIRE_FALSE(plain.keypoint_noise_model.has_value());
    auto const table = reader.load_tracker_config("tc_kp_noise").tracker.keypoint_noise_model;
    REQUIRE(table.has_value());
    REQUIRE(table->find("soma77:LeftHand")->factor == 1.5);
    REQUIRE_THROWS_WITH(reader.load_tracker_config("tc_bad_kp_noise"),
                        Catch::Matchers::ContainsSubstring("unknown class 'body'"));

    REQUIRE_THROWS(reader.load_tracker_config("tc_bad_dots"));
    REQUIRE_THROWS_WITH(reader.load_tracker_config("tc_bad_explain"),
                        Catch::Matchers::ContainsSubstring("known topics: all, dots"));
}

TEST_CASE("SessionReader sequence_tracks_object follows the detection run's capture object",
          "[session_reader]") {
    auto const path = std::filesystem::temp_directory_path() / "posetrak_test_subject_kind.db";
    std::filesystem::remove(path);
    sqlite3* db = nullptr;
    REQUIRE(sqlite3_open(path.string().c_str(), &db) == SQLITE_OK);
    exec_sql(db, "CREATE TABLE detection_runs (id TEXT PRIMARY KEY, capture_object_id TEXT);");
    exec_sql(
        db,
        "CREATE TABLE pose_observation_sequences (id TEXT PRIMARY KEY, detection_run_id TEXT);");
    exec_sql(db, "INSERT INTO detection_runs VALUES ('dr_person', NULL), ('dr_object', 'sword');");
    exec_sql(db,
             "INSERT INTO pose_observation_sequences VALUES ('p','dr_person'), ('o','dr_object'),"
             " ('none', NULL);");
    sqlite3_close(db);
    {
        SessionReader reader(path.string());
        REQUIRE(reader.sequence_tracks_object("o"));
        REQUIRE_FALSE(reader.sequence_tracks_object("p"));
        REQUIRE_FALSE(reader.sequence_tracks_object("none"));
    }
    std::filesystem::remove(path);
}

TEST_CASE("SessionReader load_tracker_config reads kp_candidates_enabled", "[session_reader]") {
    auto db_path = ensure_fixture();
    SessionReader reader(db_path.string());

    REQUIRE_FALSE(reader.load_tracker_config("tc1").tracker.kp_candidates_enabled);
    REQUIRE(reader.load_tracker_config("tc_kp").tracker.kp_candidates_enabled);
    // Not set: the cost without a peak term and without continuity.
    REQUIRE(reader.load_tracker_config("tc1").tracker.kp_candidate_peak_weight == 0.0);
    REQUIRE(reader.load_tracker_config("tc1").tracker.kp_candidate_tracklet_multiplier == 1.0);
    REQUIRE(reader.load_tracker_config("tc_kp").tracker.kp_candidate_peak_weight ==
            Catch::Approx(1.5));
    REQUIRE(reader.load_tracker_config("tc_kp").tracker.kp_candidate_tracklet_multiplier ==
            Catch::Approx(3.0));
}

TEST_CASE("SessionReader load_tracker_config reads the windowed choice settings",
          "[session_reader]") {
    auto db_path = ensure_fixture();
    SessionReader reader(db_path.string());

    // Not set: the per-step assignment, the prototype's weights, filter and mask term off.
    auto const& off = reader.load_tracker_config("tc_kp").tracker.kp_choice;
    REQUIRE_FALSE(off.window);
    REQUIRE(off.support_window_s == Catch::Approx(1.0));
    REQUIRE(off.delta == Catch::Approx(1.0));
    REQUIRE(off.beta == Catch::Approx(0.3));
    REQUIRE(off.gamma == Catch::Approx(0.2));
    REQUIRE(off.rounds == 3);
    REQUIRE(off.skip_camera_ids.empty());
    REQUIRE_FALSE(off.strict_filter);
    REQUIRE(off.strict_filter_window_frames == 10);
    REQUIRE(off.strict_filter_min_fraction == Catch::Approx(0.5));
    REQUIRE(off.mask_term_weight == 0.0);
    REQUIRE(off.mask_term_window_s == Catch::Approx(2.0));
    REQUIRE(off.mask_term_classes == "body");
    REQUIRE(off.strict_filter_classes == "body");
    REQUIRE(off.switch_penalty == 0.0);
    REQUIRE(off.jump_box == Catch::Approx(0.04));

    auto const& on = reader.load_tracker_config("tc_win").tracker.kp_choice;
    REQUIRE(on.window);
    REQUIRE(on.support_window_s == Catch::Approx(1.5));
    REQUIRE(on.delta == Catch::Approx(0.5));
    REQUIRE(on.beta == Catch::Approx(0.4));
    REQUIRE(on.gamma == Catch::Approx(0.1));
    REQUIRE(on.rounds == 2);
    REQUIRE(on.skip_camera_ids == std::vector<int>{3, 4});
    REQUIRE(on.strict_filter);
    REQUIRE(on.strict_filter_window_frames == 8);
    REQUIRE(on.strict_filter_min_fraction == Catch::Approx(0.6));
    REQUIRE(on.mask_term_weight == Catch::Approx(0.3));
    REQUIRE(on.mask_term_window_s == Catch::Approx(2.5));
    REQUIRE(on.mask_term_classes == "body,feet");
    REQUIRE(on.strict_filter_classes == "body,hands");
    REQUIRE(on.switch_penalty == Catch::Approx(0.7));
    REQUIRE(on.jump_box == Catch::Approx(0.06));
}

TEST_CASE("SessionReader load_sequence_info", "[session_reader]") {
    auto db_path = ensure_fixture();
    SessionReader reader(db_path.string());

    auto info = reader.load_sequence_info("seq1");
    REQUIRE(info.time_start_s == Catch::Approx(0.0));
    REQUIRE(info.time_end_s == Catch::Approx(1.0));
}

TEST_CASE("SessionReader load_cameras: the calibration's image size wins over the camera mode's",
          "[session_reader]") {
    auto db_path = ensure_fixture();
    auto copy = db_path.parent_path() / "session_reader_mode_mismatch.db";
    fs::copy_file(db_path, copy, fs::copy_options::overwrite_existing);
    {
        sqlite3* db = nullptr;
        REQUIRE(sqlite3_open(copy.string().c_str(), &db) == SQLITE_OK);
        exec_sql(db, "UPDATE camera_modes SET width_px = 1950;");
        exec_sql(db, "UPDATE intrinsics_calibrations SET image_width = 1920, image_height = 1080;");
        sqlite3_close(db);
    }
    {
        SessionReader reader(copy.string());
        auto const cameras = reader.load_cameras("sess1", "ec1", "sc1");
        REQUIRE(cameras.at("cam1").intrinsics().width == 1920);
        REQUIRE(cameras.at("cam1").intrinsics().height == 1080);
    }
    std::error_code ignored;
    fs::remove(copy, ignored);
}

TEST_CASE("SessionReader load_cameras", "[session_reader]") {
    auto db_path = ensure_fixture();
    SessionReader reader(db_path.string());

    auto cameras = reader.load_cameras("sess1", "ec1", "sc1");

    REQUIRE(cameras.size() == 1);
    REQUIRE(cameras.count("cam1") == 1);

    auto const& cam = cameras.at("cam1");
    REQUIRE(cam.id() == 0);
    REQUIRE(cam.name() == "cam1");
    REQUIRE(cam.intrinsics().fx == Catch::Approx(1000.0));
    REQUIRE(cam.intrinsics().fy == Catch::Approx(1000.0));
    REQUIRE(cam.intrinsics().cx == Catch::Approx(960.0));
    REQUIRE(cam.intrinsics().cy == Catch::Approx(540.0));
    REQUIRE(cam.intrinsics().width == 1920);
    REQUIRE(cam.intrinsics().height == 1080);

    // Identity R, zero t → position = -R^T * t = [0,0,0]
    REQUIRE(cam.position().norm() == Catch::Approx(0.0));

    // FPS set from sync shot_videos.actual_fps
    REQUIRE(cam.fps() == Catch::Approx(120.0));
}

TEST_CASE("SessionReader load_observations", "[session_reader]") {
    auto db_path = ensure_fixture();
    SessionReader reader(db_path.string());

    auto cameras = reader.load_cameras("sess1", "ec1", "sc1");
    auto skeleton = make_test_skeleton();

    auto obs_set = reader.load_observations("seq1", cameras, skeleton, 0.1, 0);

    // Should have 1 camera sequence
    REQUIRE(obs_set.camera_count() == 1);

    // 2 frames x 4 keypoints = 8 observations
    REQUIRE(obs_set.total_observations() == 8);

    // All observations should reference camera id 0
    auto const& seq = obs_set.sequences().begin()->second;
    REQUIRE(seq.camera_id == 0);
    REQUIRE(seq.camera_name == "cam1");

    // Check first observation has valid marker_id and confidence
    REQUIRE(!seq.observations.empty());
    auto const& first = seq.observations[0];
    REQUIRE(first.confidence == Catch::Approx(0.9f));
    REQUIRE(first.marker_id >= 0);
    REQUIRE(first.marker_id < 4);
    REQUIRE(first.camera_id == 0);
}

TEST_CASE("SessionReader load_observations loads only the requested time window",
          "[session_reader]") {
    auto db_path = ensure_fixture();
    SessionReader reader(db_path.string());

    auto cameras = reader.load_cameras("sess1", "ec1", "sc1");
    auto skeleton = make_test_skeleton();

    // The fixture has frames at t = 0 and t = 1/120 s, four keypoints each.
    auto const half_step = 0.5 / 120.0;
    auto const first_only = reader.load_observations("seq1", cameras, skeleton, 0.1, 0, false, 0.5,
                                                     0.0, 0.0, 10, 0.0, {}, 0.0, 0.0, half_step);
    REQUIRE(first_only.total_observations() == 4);
    REQUIRE(first_only.max_time() == Catch::Approx(0.0));

    auto const second_only = reader.load_observations("seq1", cameras, skeleton, 0.1, 0, false, 0.5,
                                                      0.0, 0.0, 10, 0.0, {}, 0.0, half_step);
    REQUIRE(second_only.total_observations() == 4);
    REQUIRE(second_only.min_time() == Catch::Approx(1.0 / 120.0).margin(1e-5));

    REQUIRE_THROWS_AS(reader.load_observations("seq1", cameras, skeleton, 0.1, 0, false, 0.5, 0.0,
                                               0.0, 10, 0.0, {}, 0.0, 5.0, 6.0),
                      std::runtime_error);
}

TEST_CASE("SessionReader load_cameras_for_sequence", "[session_reader]") {
    auto db_path = ensure_fixture();
    SessionReader reader(db_path.string());

    // Should resolve session/extrinsics/sync automatically from the sequence ID
    auto cameras = reader.load_cameras_for_sequence("seq1");

    REQUIRE(cameras.size() == 1);
    REQUIRE(cameras.count("cam1") == 1);

    auto const& cam = cameras.at("cam1");
    REQUIRE(cam.id() == 0);
    REQUIRE(cam.intrinsics().fx == Catch::Approx(1000.0));
    REQUIRE(cam.position().norm() == Catch::Approx(0.0));
    REQUIRE(cam.fps() == Catch::Approx(120.0));

    REQUIRE_THROWS_AS(reader.load_cameras_for_sequence("nonexistent"), std::runtime_error);
}

TEST_CASE("Sequence camera selection requires only contributing calibrations", "[session_reader]") {
    auto path = ensure_fixture().parent_path() / "posetrak_test_sequence_camera_subset.db";
    fs::copy_file(ensure_fixture(), path, fs::copy_options::overwrite_existing);
    sqlite3* db = nullptr;
    REQUIRE(sqlite3_open(path.string().c_str(), &db) == SQLITE_OK);
    exec_sql(db, "INSERT INTO camera_instances VALUES ('extra','model1',NULL,'cam0');");
    exec_sql(
        db,
        "INSERT INTO capture_videos "
        "(id,shot_id,camera_instance_id,file_path,first_video_frame,last_video_frame,actual_fps,"
        "camera_mode_id,intrinsics_calibration_id)"
        " VALUES ('extra-video','shot1','extra','cam0.mp4',0,1000,120.0,'mode1','ic1');");
    {
        SessionReader reader(path.string());
        auto cameras = reader.load_cameras_for_sequence("seq1");
        REQUIRE(cameras.size() == 1);
        CHECK(cameras.at("cam1").id() == 0);
        CHECK(reader.load_camera_shot_video_ids("sc1", "seq1").at(0) == "sv1");
        exec_sql(db,
                 "INSERT INTO pose_observations "
                 "(sequence_id,camera_instance_id,video_frame,timestamp_s,person_id,kp_blob)"
                 " SELECT sequence_id,'extra',video_frame,timestamp_s,person_id,kp_blob"
                 " FROM pose_observations WHERE sequence_id='seq1' LIMIT 1");
        REQUIRE_THROWS_WITH(reader.load_cameras_for_sequence("seq1"),
                            "No extrinsic entry for camera 'cam0' in calibration 'ec1'");
    }
    sqlite3_close(db);
    fs::remove(path);
}

TEST_CASE("SessionReader error on missing record", "[session_reader]") {
    auto db_path = ensure_fixture();
    SessionReader reader(db_path.string());

    REQUIRE_THROWS_AS(reader.load_skeleton_yaml("nonexistent"), std::runtime_error);
    REQUIRE_THROWS_AS(reader.load_tracker_config("nonexistent"), std::runtime_error);
    REQUIRE_THROWS_AS(reader.load_sequence_info("nonexistent"), std::runtime_error);
}

// ---------------------------------------------------------------------------
// Phase 2 of hand-detection refinement: multi-source pose_observations rows
// ('body' plus 'hand_l'/'hand_r') sharing one (camera, frame) group must be
// merged into one dense array before edits apply and Observations are built.
// ---------------------------------------------------------------------------

TEST_CASE("SessionReader load_observations merges body and hand source rows", "[session_reader]") {
    auto db_path = ensure_fixture();
    SessionReader reader(db_path.string());

    auto cameras = reader.load_cameras_for_sequence("seq_hands");
    auto skeleton = make_test_skeleton_with_hands();

    auto obs_set = reader.load_observations("seq_hands", cameras, skeleton, 0.1, 0);
    auto const& seq = obs_set.sequences().begin()->second;

    // Frame 0 (edited) has 4 markers, frame 1 (body-only) has 2 (coco 95/116
    // are absent that frame), frame 2 (unedited merge) has 4, frame 3
    // (hand_l.refined precedence) has 4, frame 4 (no body row) has 2 -- 16 total.
    REQUIRE(obs_set.total_observations() == 16);

    // Frame 2: no edits applied -- raw per-source values and crop_scale survive
    // the merge. Observations come out in ascending coco-index order (0, 5, 95, 116).
    std::vector<Observation> frame2;
    for (auto const& o : seq.observations)
        if (o.frame_idx == 2)
            frame2.push_back(o);
    REQUIRE(frame2.size() == 4);

    // coco 0 ("nose") and coco 5 ("body5") -- both from the 'body' row, crop_scale 2.2.
    REQUIRE(frame2[0].position_distorted.x() == Catch::Approx(12.0));
    REQUIRE(frame2[0].position_distorted.y() == Catch::Approx(22.0));
    REQUIRE(frame2[0].crop_scale == Catch::Approx(2.2));
    REQUIRE(frame2[1].position_distorted.x() == Catch::Approx(52.0));
    REQUIRE(frame2[1].crop_scale == Catch::Approx(2.2));

    // coco 95 ("hand_l4", local hand21 index 4) -- from the 'hand_l' row, crop_scale 0.32.
    REQUIRE(frame2[2].position_distorted.x() == Catch::Approx(152.0));
    REQUIRE(frame2[2].position_distorted.y() == Catch::Approx(162.0));
    REQUIRE(frame2[2].crop_scale == Catch::Approx(0.32));

    // coco 116 ("hand_r4", local hand21 index 4) -- from the 'hand_r' row, crop_scale 0.42.
    REQUIRE(frame2[3].position_distorted.x() == Catch::Approx(172.0));
    REQUIRE(frame2[3].position_distorted.y() == Catch::Approx(182.0));
    REQUIRE(frame2[3].crop_scale == Catch::Approx(0.42));
}

TEST_CASE("SessionReader load_observations applies edits to the merged array", "[session_reader]") {
    auto db_path = ensure_fixture();
    SessionReader reader(db_path.string());

    auto cameras = reader.load_cameras_for_sequence("seq_hands");
    auto skeleton = make_test_skeleton_with_hands();

    // Must not throw: with the naive per-row-Observation approach this would hit
    // apply_keypoint_edits' size-mismatch check when applied to a 21-wide hand
    // row instead of the merged 133-wide array.
    ObservationSet obs_set;
    REQUIRE_NOTHROW(obs_set = reader.load_observations("seq_hands", cameras, skeleton, 0.1, 0));

    auto const& seq = obs_set.sequences().begin()->second;
    std::vector<Observation> frame0;
    for (auto const& o : seq.observations)
        if (o.frame_idx == 0)
            frame0.push_back(o);
    REQUIRE(frame0.size() == 4);

    // coco 5 (body-range): edited to (555, 556), confidence forced to 1.
    REQUIRE(frame0[1].position_distorted.x() == Catch::Approx(555.0));
    REQUIRE(frame0[1].position_distorted.y() == Catch::Approx(556.0));
    REQUIRE(frame0[1].confidence == Catch::Approx(1.0f));

    // coco 95 (hand-range, inside 'hand_l'): edited to (995, 996) -- the edit
    // blob's global index overrides the hand_l row's merged-in value correctly.
    REQUIRE(frame0[2].position_distorted.x() == Catch::Approx(995.0));
    REQUIRE(frame0[2].position_distorted.y() == Catch::Approx(996.0));
    REQUIRE(frame0[2].confidence == Catch::Approx(1.0f));

    // coco 116 (hand_r, not edited): still the raw hand_r-sourced value --
    // no cross-contamination from the body/hand_l edits on the same frame.
    REQUIRE(frame0[3].position_distorted.x() == Catch::Approx(170.0));
    REQUIRE(frame0[3].position_distorted.y() == Catch::Approx(180.0));
    REQUIRE(frame0[3].crop_scale == Catch::Approx(0.4));
}

// Regression test: a (camera, frame) group with no 'body' row at all (body
// detection dropped the frame; a 'hand_l' pass still covered it) must still
// merge into the full 133-wide layout -- not silently truncate to hand_l's
// own 21-wide row -- so that an edit sized for the full layout applies
// correctly instead of throwing apply_keypoint_edits' size-mismatch error.
TEST_CASE("SessionReader load_observations handles a group with no body row", "[session_reader]") {
    auto db_path = ensure_fixture();
    SessionReader reader(db_path.string());

    auto cameras = reader.load_cameras_for_sequence("seq_hands");
    auto skeleton = make_test_skeleton_with_hands();

    ObservationSet obs_set;
    REQUIRE_NOTHROW(obs_set = reader.load_observations("seq_hands", cameras, skeleton, 0.1, 0));

    auto const& seq = obs_set.sequences().begin()->second;
    std::vector<Observation> frame4;
    for (auto const& o : seq.observations)
        if (o.frame_idx == 4)
            frame4.push_back(o);

    // coco 0 ("nose") and coco 116 ("hand_r4"): no source row ever supplied
    // them this frame (no 'body', no 'hand_r') and neither was edited, so
    // they stay confidence 0 and get filtered out -- only 2 markers survive.
    REQUIRE(frame4.size() == 2);

    // coco 5 ("body5", body-range): absent from every source row this frame,
    // but the edit still applies correctly against the full-width array.
    REQUIRE(frame4[0].position_distorted.x() == Catch::Approx(445.0));
    REQUIRE(frame4[0].position_distorted.y() == Catch::Approx(446.0));
    REQUIRE(frame4[0].confidence == Catch::Approx(1.0f));

    // coco 95 ("hand_l4"): raw 'hand_l' row value, untouched by the edit.
    REQUIRE(frame4[1].position_distorted.x() == Catch::Approx(450.0));
    REQUIRE(frame4[1].position_distorted.y() == Catch::Approx(460.0));
    REQUIRE(frame4[1].crop_scale == Catch::Approx(0.34));
}

// ---------------------------------------------------------------------------
// Idea 3 (automated post-edit redetection): a '<base>.refined' source row
// must override its plain '<base>' counterpart for the same slots, and this
// must not depend on fetch order -- the SELECT has no ORDER BY on source.
// ---------------------------------------------------------------------------

TEST_CASE("SessionReader load_observations lets hand_l.refined override hand_l",
          "[session_reader]") {
    auto db_path = ensure_fixture();
    SessionReader reader(db_path.string());

    auto cameras = reader.load_cameras_for_sequence("seq_hands");
    auto skeleton = make_test_skeleton_with_hands();

    auto obs_set = reader.load_observations("seq_hands", cameras, skeleton, 0.1, 0);
    auto const& seq = obs_set.sequences().begin()->second;

    std::vector<Observation> frame3;
    for (auto const& o : seq.observations)
        if (o.frame_idx == 3)
            frame3.push_back(o);
    REQUIRE(frame3.size() == 4);

    // coco 0 ("nose") and coco 5 ("body5") -- from the 'body' row, unaffected.
    REQUIRE(frame3[0].position_distorted.x() == Catch::Approx(13.0));
    REQUIRE(frame3[1].position_distorted.x() == Catch::Approx(53.0));

    // coco 95 ("hand_l4"): 'hand_l.refined' (350, 360, crop_scale 0.15) wins
    // over the plain 'hand_l' row (153, 163, crop_scale 0.33) for the same
    // slot, even though the fixture inserted '.refined' *before* 'hand_l'.
    REQUIRE(frame3[2].position_distorted.x() == Catch::Approx(350.0));
    REQUIRE(frame3[2].position_distorted.y() == Catch::Approx(360.0));
    REQUIRE(frame3[2].crop_scale == Catch::Approx(0.15));

    // coco 116 ("hand_r4"): no '.refined' variant for this side -- the plain
    // 'hand_r' row still applies untouched.
    REQUIRE(frame3[3].position_distorted.x() == Catch::Approx(173.0));
    REQUIRE(frame3[3].crop_scale == Catch::Approx(0.43));
}

// ---------------------------------------------------------------------------
// Marker-based-mocap object sequences (design doc §7.1):
// source='markers' rows, resolved via pose_sequence_keypoints instead of a
// COCO id. Regression test for the exact bug this fix addresses: the
// primary/base-layer row used to be found by literal name =='body', so an
// object sequence's 'markers' row was never recognised as the base layer and
// every one of its keypoints was silently discarded (mirrors the Python-side
// observation_merge.py bug).
// ---------------------------------------------------------------------------

TEST_CASE("SessionReader load_observations resolves a manifest-bound (markers-source) sequence",
          "[session_reader]") {
    auto db_path = ensure_fixture();
    SessionReader reader(db_path.string());

    auto cameras = reader.load_cameras_for_sequence("seq_markers");
    auto skeleton = make_test_object_skeleton();

    auto obs_set = reader.load_observations("seq_markers", cameras, skeleton, 0.1, 0);
    auto const& seq = obs_set.sequences().begin()->second;

    // Frame 0: all 4 corners above the confidence threshold.
    std::vector<Observation> frame0;
    for (auto const& o : seq.observations)
        if (o.frame_idx == 0)
            frame0.push_back(o);
    REQUIRE(frame0.size() == 4);
    // Observations come out in ascending manifest-index order (0..3), i.e.
    // marker_id order hilt:c0, c1, c2, c3 -- confirming resolve_marker_idx
    // correctly mapped each manifest slot to its skeleton marker, not just
    // "found something".
    REQUIRE(frame0[0].position_distorted.x() == Catch::Approx(100.0));
    REQUIRE(frame0[0].position_distorted.y() == Catch::Approx(200.0));
    REQUIRE(frame0[1].position_distorted.x() == Catch::Approx(110.0));
    REQUIRE(frame0[2].position_distorted.x() == Catch::Approx(110.0));
    REQUIRE(frame0[2].position_distorted.y() == Catch::Approx(210.0));
    REQUIRE(frame0[3].position_distorted.x() == Catch::Approx(100.0));

    // Frame 1: corner index 2 has confidence 0 -- filtered by min_confidence,
    // the other three still come through unaffected.
    std::vector<Observation> frame1;
    for (auto const& o : seq.observations)
        if (o.frame_idx == 1)
            frame1.push_back(o);
    REQUIRE(frame1.size() == 3);
    REQUIRE(frame1[0].position_distorted.x() == Catch::Approx(101.0));
    REQUIRE(frame1[1].position_distorted.x() == Catch::Approx(111.0));
    REQUIRE(frame1[2].position_distorted.x() == Catch::Approx(101.0));
    REQUIRE(frame1[2].position_distorted.y() == Catch::Approx(211.0));
}

TEST_CASE(
    "SessionReader load_observations uses manifest width, not COCO-133, "
    "for an object sequence's null-body_row placeholder",
    "[session_reader]") {
    // Frame 2 of seq_markers has no real 'markers' row -- its only row is a
    // synthetic 'hand_l'-sourced one, forcing the "no base/primary row for
    // this group" branch. Before this fix, that branch always synthesized a
    // 133-wide (kFullBodyNKp) placeholder, so applying frame 2's 4-wide edit
    // (matching this sequence's real pose_sequence_keypoints manifest width)
    // threw "edit blob has 4 keypoints, expected 133" instead of applying.
    auto db_path = ensure_fixture();
    SessionReader reader(db_path.string());

    auto cameras = reader.load_cameras_for_sequence("seq_markers");
    auto skeleton = make_test_object_skeleton();

    auto obs_set = reader.load_observations("seq_markers", cameras, skeleton, 0.1, 0);
    auto const& seq = obs_set.sequences().begin()->second;

    std::vector<Observation> frame2;
    for (auto const& o : seq.observations)
        if (o.frame_idx == 2)
            frame2.push_back(o);
    // Only the edited slot (0) clears min_confidence -- the other 3 slots
    // of the synthesized placeholder stay confidence 0 and get filtered.
    REQUIRE(frame2.size() == 1);
    REQUIRE(frame2[0].position_distorted.x() == Catch::Approx(300.0));
    REQUIRE(frame2[0].position_distorted.y() == Catch::Approx(301.0));
}

TEST_CASE("SessionReader load_unlabeled_candidates decodes a variable-N dot blob per frame",
          "[session_reader]") {
    auto db_path = ensure_fixture();
    SessionReader reader(db_path.string());

    auto cameras = reader.load_cameras_for_sequence("seq_markers");
    auto candidates = reader.load_unlabeled_candidates("seq_markers", cameras);

    // pixels_are_undistorted defaults to 1 for this sequence, so position ==
    // position_distorted -- both checked to confirm the field is actually
    // populated, not left default-constructed.
    std::vector<UnlabeledCandidate> frame0;
    std::vector<UnlabeledCandidate> frame1;
    for (auto const& c : candidates) {
        REQUIRE(c.camera_id == cameras.at("cam1").id());
        REQUIRE(c.position.isApprox(c.position_distorted));
        if (c.frame_idx == 0)
            frame0.push_back(c);
        else if (c.frame_idx == 1)
            frame1.push_back(c);
    }

    REQUIRE(frame0.size() == 3);
    REQUIRE(frame0[0].position.x() == Catch::Approx(400.0));
    REQUIRE(frame0[0].position.y() == Catch::Approx(500.0));
    REQUIRE(frame0[0].area == Catch::Approx(12.5));
    REQUIRE(frame0[0].compactness == Catch::Approx(0.90));
    REQUIRE(frame0[0].major_axis == Catch::Approx(4.0));
    REQUIRE(frame0[0].minor_axis == Catch::Approx(4.0));
    REQUIRE(frame0[0].dir_x == Catch::Approx(0.0));
    REQUIRE(frame0[0].dir_y == Catch::Approx(0.0));
    REQUIRE(frame0[0].tracklet_id == 7);
    REQUIRE(frame0[1].position.x() == Catch::Approx(410.0));
    REQUIRE(frame0[1].tracklet_id == -1);
    REQUIRE(frame0[2].position.x() == Catch::Approx(420.0));
    // No per-candidate detector confidence exists in the blob -- always 1.0.
    REQUIRE(frame0[0].confidence == Catch::Approx(1.0));

    REQUIRE(frame1.size() == 1);
    REQUIRE(frame1[0].position.x() == Catch::Approx(450.0));
    REQUIRE(frame1[0].position.y() == Catch::Approx(460.0));
    REQUIRE(frame1[0].area == Catch::Approx(8.0));
    REQUIRE(frame1[0].compactness == Catch::Approx(0.80));
    REQUIRE(frame1[0].dir_x == Catch::Approx(0.6));
    REQUIRE(frame1[0].dir_y == Catch::Approx(0.8));
    REQUIRE(frame1[0].tracklet_id == 7);

    // seq_markers' own labeled 'markers'/'hand_l' rows must not leak in --
    // load_unlabeled_candidates() is source='dots' only.
    REQUIRE(candidates.size() == 4);
}

TEST_CASE("SessionReader load_unlabeled_candidates returns empty for a sequence with no dots rows",
          "[session_reader]") {
    auto db_path = ensure_fixture();
    SessionReader reader(db_path.string());

    // seq1 (the plain person sequence used by the basic load_observations
    // test below) has no source='dots' rows at all -- every sequence before
    // the dot-detection write path exists looks like this.
    auto cameras = reader.load_cameras_for_sequence("seq1");
    auto candidates = reader.load_unlabeled_candidates("seq1", cameras);
    REQUIRE(candidates.empty());
}

// ---------------------------------------------------------------------------
// Pose model binding: a manifest per observation source
// ---------------------------------------------------------------------------

namespace {

// A skeleton carrying both marker sets: the COCO left ankle (COCO index 15) and SOMA markers by
// landmark, one of them (LeftHandThumb1, SOMA slot 15) deliberately left out.
Skeleton make_dual_set_skeleton() {
    Skeleton s;
    s.add_joint("root", std::nullopt, JointType::FIXED, Eigen::Vector3d::Zero());
    s.add_marker("left_wrist", 0, Eigen::Vector3d::Zero(), 9, "", "coco133:left_wrist");
    s.add_marker("left_ankle", 0, Eigen::Vector3d::Zero(), 15, "", "coco133:left_ankle");
    s.add_marker("LeftHand", 0, Eigen::Vector3d::Zero(), std::nullopt, "", "soma77:LeftHand");
    s.add_marker("LeftHandIndex1", 0, Eigen::Vector3d::Zero(), std::nullopt, "",
                 "soma77:LeftHandIndex1");
    s.add_marker("hand_l_index", 0, Eigen::Vector3d::Zero(), 96, "", "hand21:left_index_1");
    s.add_marker("hand_l_root", 0, Eigen::Vector3d::Zero(), 91, "", "hand21:left_hand_root");
    return s;
}

std::map<std::string, double> x_by_marker(ObservationSet const& set, Skeleton const& skeleton) {
    std::map<std::string, double> out;
    for (auto const& [id, seq] : set.sequences())
        for (auto const& o : seq.observations)
            out[skeleton.markers()[static_cast<size_t>(o.marker_id)].name] =
                o.position_distorted.x();
    return out;
}

}  // namespace

TEST_CASE("SOMA slots that no marker claims do not fall through to the COCO markers",
          "[session_reader][pose_model]") {
    auto db_path = ensure_fixture();
    SessionReader reader(db_path.string());
    auto skeleton = make_dual_set_skeleton();
    auto cameras = reader.load_cameras_for_sequence("seq_soma");

    auto xs =
        x_by_marker(reader.load_observations("seq_soma", cameras, skeleton, 0.1, 0), skeleton);

    // Slot 15 (LeftHandThumb1) has no landmark marker and COCO index 15 is the left ankle.
    CHECK(xs.count("left_ankle") == 0);
    CHECK(xs.count("left_wrist") == 0);
    CHECK(xs.at("LeftHand") == Catch::Approx(1014.0));
    CHECK(xs.at("LeftHandIndex1") == Catch::Approx(1019.0));
}

TEST_CASE("Refined hand rows of a SOMA sequence bind through their own manifest",
          "[session_reader][pose_model]") {
    auto db_path = ensure_fixture();
    SessionReader reader(db_path.string());
    auto skeleton = make_dual_set_skeleton();
    auto cameras = reader.load_cameras_for_sequence("seq_soma");

    auto xs =
        x_by_marker(reader.load_observations("seq_soma", cameras, skeleton, 0.1, 0), skeleton);

    CHECK(xs.at("hand_l_root") == Catch::Approx(2000.0));
    CHECK(xs.at("hand_l_index") == Catch::Approx(2005.0));
}

TEST_CASE("Edits of a SOMA sequence apply whether or not they cover the hands",
          "[session_reader][pose_model]") {
    auto db_path = ensure_fixture();
    SessionReader reader(db_path.string());
    auto skeleton = make_dual_set_skeleton();
    auto load = [&](std::string const& seq) {
        auto cameras = reader.load_cameras_for_sequence(seq);
        return x_by_marker(reader.load_observations(seq, cameras, skeleton, 0.1, 0), skeleton);
    };

    auto body = load("seq_soma_body_edit");
    CHECK(body.count("LeftHand") == 0);
    CHECK(body.at("LeftHandIndex1") == Catch::Approx(3019.0));
    CHECK(body.at("hand_l_root") == Catch::Approx(2000.0));

    auto wide = load("seq_soma_wide_edit");
    CHECK(wide.count("LeftHand") == 0);
    CHECK(wide.at("LeftHandIndex1") == Catch::Approx(1019.0));
    CHECK(wide.at("hand_l_index") == Catch::Approx(3103.0));  // placed on the absent right hand row
}

TEST_CASE("Hand rows are ignored where the body wrist is below hand_wrist_min_confidence",
          "[session_reader][pose_model]") {
    auto db_path = ensure_fixture();
    SessionReader reader(db_path.string());
    auto skeleton = make_dual_set_skeleton();
    // Every detected keypoint of the SOMA fixtures has confidence 1.
    auto load = [&](std::string const& seq, double floor) {
        auto cameras = reader.load_cameras_for_sequence(seq);
        double const inf = std::numeric_limits<double>::infinity();
        return x_by_marker(reader.load_observations(seq, cameras, skeleton, 0.1, 0, false, 0.5, 0.0,
                                                    0.0, 10, 0.0, {}, 0.0, -inf, inf, nullptr,
                                                    floor),
                           skeleton);
    };

    CHECK(load("seq_soma", 0.0) == load("seq_soma", 1.0));
    auto low = load("seq_soma", 1.5);
    CHECK(low.count("hand_l_root") == 0);
    CHECK(low.count("hand_l_index") == 0);
    CHECK(low.at("LeftHand") == Catch::Approx(1014.0));  // body keypoints stay
    CHECK(low.at("LeftHandIndex1") == Catch::Approx(1019.0));

    // A rejected wrist counts as none, for its own side only; the hand keypoint placed by hand
    // stays. The right hand's row binds hand_l_index in this fixture.
    auto rejected = load("seq_soma_wrist_rejected", 0.5);
    CHECK(rejected.count("LeftHand") == 0);
    CHECK(rejected.at("hand_l_root") == Catch::Approx(3077.0));
    CHECK(rejected.at("hand_l_index") == Catch::Approx(4005.0));

    // A wrist placed by hand counts as present whatever the minimum.
    auto placed = load("seq_soma_wrist_placed", 3.0);
    CHECK(placed.at("hand_l_root") == Catch::Approx(2000.0));
    CHECK(placed.at("hand_l_index") == Catch::Approx(2005.0));

    // Without a body row there is no wrist: only the keypoint placed by hand is left.
    CHECK(load("seq_soma_no_body", 0.0).at("hand_l_index") == Catch::Approx(2005.0));
    auto no_body = load("seq_soma_no_body", 0.5);
    CHECK(no_body.count("hand_l_index") == 0);
    CHECK(no_body.at("hand_l_root") == Catch::Approx(3077.0));

    // COCO numbering: the wrists are slots 9 and 10, without confidence in these rows. Of the
    // 16 observations, the hand rows' unedited ones go; slot 95 edited in frame 0 stays.
    auto cameras = reader.load_cameras_for_sequence("seq_hands");
    double const inf = std::numeric_limits<double>::infinity();
    auto coco =
        reader.load_observations("seq_hands", cameras, make_test_skeleton_with_hands(), 0.1, 0,
                                 false, 0.5, 0.0, 0.0, 10, 0.0, {}, 0.0, -inf, inf, nullptr, 0.5);
    CHECK(coco.total_observations() == 10);
}

TEST_CASE("Both hand rows are ignored where the two hand roots coincide",
          "[session_reader][pose_model]") {
    auto db_path = ensure_fixture();
    SessionReader reader(db_path.string());
    auto skeleton = make_dual_set_skeleton();
    skeleton.add_marker("LeftHandThumb2", 0, Eigen::Vector3d::Zero(), std::nullopt, "",
                        "soma77:LeftHandThumb2");
    auto load = [&](std::string const& seq) {
        auto cameras = reader.load_cameras_for_sequence(seq);
        return x_by_marker(reader.load_observations(seq, cameras, skeleton, 0.1, 0), skeleton);
    };

    // An applied hand row replaces the body model's finger keypoints of its side, but not the
    // palm bases.
    auto apart = load("seq_roots_apart");
    CHECK(apart.at("hand_l_root") == Catch::Approx(2000.0));
    CHECK(apart.at("hand_l_index") == Catch::Approx(2105.0));
    CHECK(apart.count("LeftHandThumb2") == 0);
    CHECK(apart.at("LeftHandIndex1") == Catch::Approx(1019.0));

    // Ignored hand rows leave the body model's finger keypoints in their place.
    auto collapsed = load("seq_roots_collapsed");
    CHECK(collapsed.count("hand_l_root") == 0);
    CHECK(collapsed.count("hand_l_index") == 0);
    CHECK(collapsed.at("LeftHand") == Catch::Approx(1014.0));
    CHECK(collapsed.at("LeftHandThumb2") == Catch::Approx(1016.0));
    CHECK(collapsed.at("LeftHandIndex1") == Catch::Approx(1019.0));
}

TEST_CASE("A bare SOMA manifest name binds the model-qualified landmark",
          "[session_reader][pose_model]") {
    auto db_path = ensure_fixture();
    SessionReader reader(db_path.string());
    auto skeleton = make_dual_set_skeleton();
    auto cameras = reader.load_cameras_for_sequence("seq_soma_bare");

    auto xs =
        x_by_marker(reader.load_observations("seq_soma_bare", cameras, skeleton, 0.1, 0), skeleton);

    CHECK(xs.at("LeftHand") == Catch::Approx(1014.0));
    CHECK(xs.count("left_ankle") == 0);
}

TEST_CASE("A COCO-133 manifest binds markers by landmark and by COCO index",
          "[session_reader][pose_model]") {
    auto db_path = ensure_fixture();
    SessionReader reader(db_path.string());
    auto cameras = reader.load_cameras_for_sequence("seq_coco_manifest");

    // Dual-set skeleton: the COCO markers bind, the SOMA markers get nothing.
    auto dual = make_dual_set_skeleton();
    auto xs =
        x_by_marker(reader.load_observations("seq_coco_manifest", cameras, dual, 0.1, 0), dual);
    CHECK(xs.at("left_ankle") == Catch::Approx(1015.0));
    CHECK(xs.at("left_wrist") == Catch::Approx(1009.0));
    CHECK(xs.count("LeftHand") == 0);

    // A skeleton that only has openpose_keypoint markers (no landmarks) keeps working.
    Skeleton coco_only;
    coco_only.add_joint("root", std::nullopt, JointType::FIXED, Eigen::Vector3d::Zero());
    coco_only.add_marker("nose", 0, Eigen::Vector3d::Zero(), 0);
    coco_only.add_marker("left_ankle", 0, Eigen::Vector3d::Zero(), 15);
    auto xs2 = x_by_marker(
        reader.load_observations("seq_coco_manifest", cameras, coco_only, 0.1, 0), coco_only);
    CHECK(xs2.at("left_ankle") == Catch::Approx(1015.0));
    CHECK(xs2.at("nose") == Catch::Approx(1000.0));
}

TEST_CASE("Relative pairs take the nearest ancestor marker the sequence can feed",
          "[session_reader][pose_model]") {
    auto db_path = ensure_fixture();
    SessionReader reader(db_path.string());

    // Both pose models' wrists on the forearm joint, the COCO one first.
    Skeleton skeleton;
    skeleton.add_joint("forearm", std::nullopt, JointType::FIXED, Eigen::Vector3d::Zero());
    skeleton.add_joint("hand", 0, JointType::FIXED, Eigen::Vector3d::Zero());
    skeleton.add_marker("coco_wrist", 0, Eigen::Vector3d::Zero(), 9, "", "coco133:left_wrist");
    skeleton.add_marker("LeftHand", 0, Eigen::Vector3d::Zero(), std::nullopt, "",
                        "soma77:LeftHand");
    skeleton.add_marker("finger", 1, Eigen::Vector3d::Zero(), 96, "", "hand21:left_index_1");
    skeleton.add_marker("coco_ankle", 1, Eigen::Vector3d::Zero(), 15, "", "coco133:left_ankle");

    auto parents = [&](std::string const& seq) {
        auto cameras = reader.load_cameras_for_sequence(seq);
        auto set = reader.load_observations(seq, cameras, skeleton, 0.1, 0, true, 0.1, 5.0);
        std::set<std::string> out;
        for (auto const& [id, s] : set.sequences())
            for (auto const& o : s.observations)
                if (o.mode == MeasurementMode::PAIR_DIFF)
                    out.insert(skeleton.markers()[static_cast<size_t>(o.marker_id)].name + ">" +
                               skeleton.markers()[static_cast<size_t>(o.ref_marker_id)].name);
        return out;
    };

    CHECK(parents("seq_soma") == std::set<std::string>{"finger>LeftHand"});
    CHECK(parents("seq_coco_manifest") ==
          std::set<std::string>{"coco_ankle>coco_wrist", "finger>coco_wrist"});
}

TEST_CASE("A skeleton that binds no marker of the manifest names the pose model",
          "[session_reader][pose_model]") {
    auto db_path = ensure_fixture();
    SessionReader reader(db_path.string());
    auto cameras = reader.load_cameras_for_sequence("seq_unbound");
    auto skeleton = make_test_skeleton();  // COCO markers only

    CHECK_THROWS_WITH(reader.load_observations("seq_unbound", cameras, skeleton, 0.1, 0),
                      Catch::Matchers::ContainsSubstring("soma77"));
}

// ---------------------------------------------------------------------------
// Keypoint candidates
// ---------------------------------------------------------------------------

TEST_CASE("load_keypoint_candidates reads the candidates of the keypoints the skeleton binds",
          "[session_reader][kp_candidates]") {
    auto db_path = ensure_fixture();
    SessionReader reader(db_path.string());
    auto skeleton = make_dual_set_skeleton();
    auto cameras = reader.load_cameras_for_sequence("seq_kpc");

    auto kp = reader.load_keypoint_candidates("seq_kpc", cameras, skeleton, 0.1, 0);

    // Markers by index in make_dual_set_skeleton(): LeftHand 2, LeftHandIndex1 3.
    CHECK(kp.marker_keypoint == std::unordered_map<int, int>{{2, 14}, {3, 19}});
    // Keypoint 5 has no marker and the 0.05 maximum is under the confidence floor.
    REQUIRE(kp.candidates.size() == 3);
    auto const& strong = kp.candidates[0];
    CHECK(strong.keypoint_idx == 14);
    CHECK(strong.position_distorted.x() == Catch::Approx(1100.0));
    CHECK(strong.position.isApprox(
        strong.position_distorted));  // the fixture's pixels are undistorted
    CHECK(strong.confidence == Catch::Approx(0.9));
    CHECK(strong.tracklet_id == 3);
    CHECK(strong.crop_scale == Catch::Approx(2.0));
    CHECK(strong.merge_radius_px ==
          Catch::Approx(3.0));  // 0.5% of the 320 px box is 1.6 px, under the floor
    CHECK(strong.subject_mask == ~std::uint64_t{0});
    CHECK(kp.candidates[1].keypoint_idx == 14);
    CHECK(kp.candidates[1].tracklet_id == 4);
    CHECK(kp.candidates[2].keypoint_idx == 19);
    CHECK(kp.candidates[2].tracklet_id == -1);

    // A higher floor drops the weaker maximum too.
    CHECK(reader.load_keypoint_candidates("seq_kpc", cameras, skeleton, 0.5, 0).candidates.size() ==
          2);
}

TEST_CASE("load_keypoint_choice_data keeps every keypoint of the manifest and every peak",
          "[session_reader][kp_candidates]") {
    auto db_path = ensure_fixture();
    SessionReader reader(db_path.string());
    auto skeleton = make_dual_set_skeleton();
    auto cameras = reader.load_cameras_for_sequence("seq_kpc");

    auto data = reader.load_keypoint_choice_data("seq_kpc", cameras, skeleton, 0);

    CHECK(data.marker_keypoint == std::unordered_map<int, int>{{2, 14}, {3, 19}});
    REQUIRE(data.keypoint_landmark.size() == 77);
    CHECK(data.keypoint_landmark[14] == "soma77:LeftHand");
    CHECK(data.keypoint_landmark[19] == "soma77:LeftHandIndex1");
    CHECK(data.keypoint_landmark[5] == "soma77:slot5");  // named, but no marker is bound to it
    REQUIRE(data.cameras.size() == 1);
    REQUIRE(data.cameras[0].frames.size() == 1);
    CHECK(data.cameras[0].frames[0].video_frame == 0);
    CHECK(data.cameras[0].frames[0].crop_scale == Catch::Approx(2.0));
    // All five maxima, including keypoint 5 (no marker) and the 0.05 one (under any floor).
    REQUIRE(data.candidates.size() == 5);
    CHECK(data.candidates[0].keypoint == 14);
    CHECK(data.candidates[0].rank == 0);
    CHECK(data.candidates[0].tracklet_id == 3);
    CHECK(data.candidates[0].x == Catch::Approx(1100.0));
    CHECK(data.candidates[0].ux == Catch::Approx(1100.0));  // the fixture's pixels are undistorted
    CHECK(data.candidates[0].peak == Catch::Approx(0.9));
    CHECK(data.candidates[4].peak == Catch::Approx(0.05));
    CHECK(data.candidates[4].rank == 2);

    // A window that excludes the row's timestamp (0.0 s) leaves nothing to choose from.
    CHECK(reader.load_keypoint_choice_data("seq_kpc", cameras, skeleton, 0, 1.0, 2.0)
              .candidates.empty());
}

TEST_CASE("load_keypoint_candidates is empty without candidates or without a bound marker",
          "[session_reader][kp_candidates]") {
    auto db_path = ensure_fixture();
    SessionReader reader(db_path.string());
    auto cameras = reader.load_cameras_for_sequence("seq_soma");
    auto skeleton = make_dual_set_skeleton();
    auto none = reader.load_keypoint_candidates("seq_soma", cameras, skeleton);
    CHECK(none.candidates.empty());
    CHECK(none.marker_keypoint.empty());

    auto coco_only = make_test_skeleton();
    CHECK(reader
              .load_keypoint_candidates("seq_kpc", reader.load_cameras_for_sequence("seq_kpc"),
                                        coco_only)
              .candidates.empty());
}

TEST_CASE("load_observations leaves the candidate rows and their manifest out",
          "[session_reader][kp_candidates]") {
    auto db_path = ensure_fixture();
    SessionReader reader(db_path.string());
    auto skeleton = make_dual_set_skeleton();
    auto cameras = reader.load_cameras_for_sequence("seq_kpc");

    auto xs = x_by_marker(reader.load_observations("seq_kpc", cameras, skeleton, 0.1, 0), skeleton);
    CHECK(xs.at("LeftHand") == Catch::Approx(1014.0));  // the body row, not a candidate
    CHECK(xs.at("LeftHandIndex1") == Catch::Approx(1019.0));
}

TEST_CASE("load_observations builds the observations of a frame from overriding rows",
          "[session_reader][kp_candidates]") {
    auto db_path = ensure_fixture();
    SessionReader reader(db_path.string());
    auto skeleton = make_dual_set_skeleton();
    auto cameras = reader.load_cameras_for_sequence("seq_kpc");

    // The picks of a windowed choice: keypoint 14 moved to another candidate, keypoint 19 without a
    // pick, every other keypoint without one as well.
    KeypointRowOverrides overrides;
    std::vector<db::Keypoint> row(77);
    row[14] = {2000.f, 700.f, 0.9f};
    overrides.rows["inst1"][0] = row;
    auto xs = x_by_marker(
        reader.load_observations("seq_kpc", cameras, skeleton, 0.1, 0, false, 0.5, 0.0, 0.0, 10,
                                 0.0, {}, 0.0, -std::numeric_limits<double>::infinity(),
                                 std::numeric_limits<double>::infinity(), &overrides),
        skeleton);
    CHECK(xs.at("LeftHand") == Catch::Approx(2000.0));
    CHECK(xs.count("LeftHandIndex1") == 0);  // confidence 0: no observation

    // A frame the overrides do not name keeps its stored row.
    KeypointRowOverrides elsewhere;
    elsewhere.rows["inst1"][7] = row;
    auto kept = x_by_marker(
        reader.load_observations("seq_kpc", cameras, skeleton, 0.1, 0, false, 0.5, 0.0, 0.0, 10,
                                 0.0, {}, 0.0, -std::numeric_limits<double>::infinity(),
                                 std::numeric_limits<double>::infinity(), &elsewhere),
        skeleton);
    CHECK(kept.at("LeftHand") == Catch::Approx(1014.0));
}

// ---------------------------------------------------------------------------
// Segmentation mask revisions: a job reads every mask at one closed revision.
// ---------------------------------------------------------------------------

TEST_CASE("SessionReader reads segmentation masks at a pinned revision", "[session_reader][seg]") {
    fs::path path = fs::temp_directory_path() / "posetrak_test_seg_revisions.db";
    if (fs::exists(path))
        fs::remove(path);
    {
        sqlite3* db = nullptr;
        REQUIRE(sqlite3_open_v2(path.string().c_str(), &db,
                                SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE, nullptr) == SQLITE_OK);
        exec_sql(db, R"(
            CREATE TABLE seg_mask_revisions (
                seg_quality_run_id TEXT NOT NULL, revision INTEGER NOT NULL,
                created_at TEXT NOT NULL, closed_at TEXT, note TEXT,
                PRIMARY KEY (seg_quality_run_id, revision));
            CREATE TABLE seg_masks (
                seg_quality_run_id TEXT NOT NULL, shot_video_id TEXT NOT NULL,
                frame_idx INTEGER NOT NULL, revision INTEGER NOT NULL DEFAULT 0, mask_blob BLOB,
                PRIMARY KEY (seg_quality_run_id, shot_video_id, frame_idx, revision));
            INSERT INTO seg_mask_revisions VALUES ('s', 0, 't0', 't0', NULL);
            INSERT INTO seg_mask_revisions VALUES ('s', 1, 't1', 't1', NULL);
            INSERT INTO seg_mask_revisions VALUES ('s', 2, 't2', NULL, NULL);
            INSERT INTO seg_masks VALUES ('s', 'v', 1, 0, x'AA');
            INSERT INTO seg_masks VALUES ('s', 'v', 2, 0, x'BB');
            INSERT INTO seg_masks VALUES ('s', 'v', 1, 1, x'CC');
            INSERT INTO seg_masks VALUES ('s', 'v', 2, 1, NULL);
            INSERT INTO seg_masks VALUES ('s', 'v', 1, 2, x'DD');
        )");
        sqlite3_close(db);
    }
    {
        SessionReader reader(path.string());
        // The open revision 2 is not the newest closed one.
        REQUIRE(reader.newest_closed_seg_revision("s") == 1);
        REQUIRE_FALSE(reader.newest_closed_seg_revision("other").has_value());

        auto blob = [&](int frame, int revision) {
            return reader.load_seg_mask_blob("s", "v", frame, revision);
        };
        CHECK(blob(1, 0) == std::string("\xAA"));
        CHECK(blob(1, 1) == std::string("\xCC"));
        CHECK(blob(2, 0) == std::string("\xBB"));
        CHECK_FALSE(blob(2, 1).has_value());  // NULL blob: no mask from revision 1 on
        CHECK_FALSE(blob(3, 1).has_value());  // never had a mask
    }
    fs::remove(path);
}

TEST_CASE("Timing repository admits legacy data without a format column", "[session_reader]") {
    auto path = ensure_fixture();
    sqlite3* raw = nullptr;
    REQUIRE(sqlite3_open_v2(path.string().c_str(), &raw, SQLITE_OPEN_READONLY, nullptr) ==
            SQLITE_OK);
    std::unique_ptr<sqlite3, decltype(&sqlite3_close)> db(raw, sqlite3_close);
    SyncConfigRepository repository(db.get());
    auto summary = repository.inspect("sc1");
    CHECK(summary.format == SyncFormat::LegacyAnchors);
    auto value = repository.load_legacy("sc1", "Native legacy fixture");
    CHECK(value.value().config_id == "sc1");
    REQUIRE_FALSE(value.value().anchors.empty());
    CHECK(value.value().anchors.front().fps == Catch::Approx(120.));
    CHECK(std::holds_alternative<LegacyConfig>(repository.load("sc1")));
    CHECK_THROWS_AS(repository.load_policy("sc1"), UnsupportedSyncFormat);
    CHECK_THROWS_AS(repository.load("missing"), SyncLoadError);
}

TEST_CASE("Recording policies refuse chapter-specific segmentation mapping", "[session_reader]") {
    auto path = fs::temp_directory_path() / "posetrak_test_recording_seg_refusal.db";
    fs::remove(path);
    sqlite3* db = nullptr;
    REQUIRE(sqlite3_open(path.string().c_str(), &db) == SQLITE_OK);
    exec_sql(db,
             "CREATE TABLE sync_configs(id TEXT,shot_id TEXT,format TEXT);"
             "INSERT INTO sync_configs VALUES ('recording','capture','policy-recording-map-v1');");
    sqlite3_close(db);
    {
        SessionReader reader(path.string());
        CHECK_THROWS_AS(reader.load_camera_shot_video_ids("recording"), UnsupportedSyncFormat);
    }
    fs::remove(path);
}

TEST_CASE("A keypoint noise table sets the noise and minimum confidence of the keypoints it names",
          "[session_reader][pose_model][keypoint_noise]") {
    auto db_path = ensure_fixture();
    SessionReader reader(db_path.string());
    auto skeleton = make_dual_set_skeleton();
    auto cameras = reader.load_cameras_for_sequence("seq_soma");
    auto job = reader.build_sync_job("seq_soma", cameras);
    double const ep = 13.0, ec = 25.0;
    // Every detected keypoint of the SOMA fixtures has confidence 1 and crop scale 1.
    auto read = [&](KeypointNoiseModel const* table) {
        LabelledReadOptions options{0.1, false, 0.5, ep};
        options.keypoint_noise = table;
        options.calib_noise_std = ec;
        std::map<std::string, Observation> out;
        auto set = reader
                       .read_observations({"seq_soma", 0, {}, ObservationSource::Labelled},
                                          job.get(), cameras, skeleton, options)
                       .payload;
        for (auto const& [id, seq] : set.sequences())
            for (auto const& o : seq.observations)
                out[skeleton.markers()[static_cast<size_t>(o.marker_id)].name] = o;
        return out;
    };
    auto table = [](double min_confidence) {
        return KeypointNoiseModel::from_json(nlohmann::json::parse(
            R"({"classes": {"body": {"confidence_edges": [0.5], "sigma_scale_px": [null, 4.0],
                                     "sigma_const_px": [0, 2.0], "min_confidence": )" +
            std::to_string(min_confidence) +
            R"(}}, "keypoints": {"soma77:LeftHand": {"class": "body", "factor": 2.0}}})"));
    };

    auto const plain = read(nullptr);
    // A table that names none of the markers reads exactly what no table reads.
    auto const unnamed = KeypointNoiseModel::from_json(nlohmann::json::parse(R"({"classes": {}})"));
    auto const same = read(&unnamed);
    REQUIRE(same.size() == plain.size());
    for (auto const& [name, o] : plain) {
        CHECK(same.at(name).position == o.position);
        CHECK(same.at(name).noise_std_override == o.noise_std_override);
        CHECK(same.at(name).measurement_noise_std(ep, ec) == o.measurement_noise_std(ep, ec));
    }
    CHECK(plain.at("LeftHand").measurement_noise_std(ep, ec) == Catch::Approx(ep + ec));

    auto const loose = table(0.5);
    auto const with_table = read(&loose);
    CHECK(with_table.at("LeftHand").measurement_noise_std(ep, ec) ==
          Catch::Approx(2.0 * (4.0 * 1.0 + 2.0)));
    CHECK(with_table.at("LeftHandIndex1").measurement_noise_std(ep, ec) ==
          Catch::Approx(ep + ec));  // not in the table: the default formula

    auto const strict = table(1.5);
    auto const floored = read(&strict);
    CHECK(floored.count("LeftHand") == 0);
    CHECK(floored.count("LeftHandIndex1") == 1);
}
