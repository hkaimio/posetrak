// SPDX-FileCopyrightText: 2026 Harri Kaimio
//
// SPDX-License-Identifier: Apache-2.0

#include <posetrak/db/blob_codec.hpp>
#include <posetrak/db/busy_timeout.hpp>
#include <posetrak/db/session_reader.hpp>

#include <Eigen/Geometry>

#include <fmt/format.h>
#include <nlohmann/json.hpp>

#include <sqlite3.h>

#include "posetrak/core/explain.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <limits>
#include <memory>
#include <queue>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace posetrak {

namespace {
using Json = nlohmann::json;
std::vector<std::vector<Json>> policy_rows(sqlite3* db, char const* sql,
                                           std::vector<std::string> const& args) {
    sqlite3_stmt* raw = nullptr;
    if (sqlite3_prepare_v2(db, sql, -1, &raw, nullptr) != SQLITE_OK)
        throw std::runtime_error(std::string("Policy SQL: ") + sqlite3_errmsg(db));
    std::unique_ptr<sqlite3_stmt, decltype(&sqlite3_finalize)> statement(raw, sqlite3_finalize);
    for (size_t i = 0; i < args.size(); ++i)
        sqlite3_bind_text(raw, static_cast<int>(i + 1), args[i].c_str(), -1, SQLITE_TRANSIENT);
    std::vector<std::vector<Json>> rows;
    int status;
    while ((status = sqlite3_step(raw)) == SQLITE_ROW) {
        std::vector<Json> row;
        for (int i = 0; i < sqlite3_column_count(raw); ++i) {
            if (sqlite3_column_type(raw, i) == SQLITE_NULL)
                row.push_back(nullptr);
            else if (sqlite3_column_type(raw, i) == SQLITE_INTEGER)
                row.push_back(sqlite3_column_int64(raw, i));
            else if (sqlite3_column_type(raw, i) == SQLITE_FLOAT)
                row.push_back(sqlite3_column_double(raw, i));
            else
                row.push_back(
                    std::string(reinterpret_cast<char const*>(sqlite3_column_text(raw, i))));
        }
        rows.push_back(std::move(row));
    }
    if (status != SQLITE_DONE)
        throw std::runtime_error("Failed reading policy rows");
    return rows;
}

std::shared_ptr<SyncJobContext const> recording_job(sqlite3* db, std::string const& sequence,
                                                    std::string const& config,
                                                    std::map<std::string, Camera> const& cameras,
                                                    ConsumerRequirements requirements) {
    auto owner = policy_rows(db,
                             "SELECT "
                             "s.detection_run_id,s.shot_id,s.time_start_s,s.time_end_s,d.shot_id,d."
                             "sync_config_id,d.status,d.detector_type "
                             "FROM pose_observation_sequences s JOIN detection_runs d ON "
                             "d.id=s.detection_run_id WHERE s.id=?",
                             {sequence});
    if (owner.size() != 1 || owner[0][1] != owner[0][4] || owner[0][5] != config ||
        owner[0][6] != "complete" || owner[0][7] != "aruco")
        throw ProducerBindingError(
            "Recording sequence requires its completed native marker producer",
            "producer_identity");
    auto run = owner[0][0].get<std::string>();
    auto parents = policy_rows(
        db, "SELECT recording_id,index_space_id FROM sync_recording_spaces WHERE sequence_id=?",
        {sequence});
    auto detected = policy_rows(db,
                                "SELECT recording_id,index_space_id FROM "
                                "detection_recording_spaces WHERE detection_run_id=?",
                                {run});
    auto sorted = [](auto values) {
        std::sort(values.begin(), values.end());
        return values;
    };
    if (sorted(parents) != sorted(detected))
        throw ProducerBindingError("Sequence and detection recording parents differ",
                                   "producer_identity");
    auto rows = policy_rows(
        db,
        "SELECT "
        "p.shot_video_id,v.camera_instance_id,p.ledger_id,p.index_space_id,p.verification_json,"
        "d.ledger_id,d.index_space_id,d.image_transform_id,d.coordinate_domain,d.width,d.height,"
        "d.decoder_version,d.producer_version,d.source_index_digest "
        "FROM sync_observation_spaces p JOIN capture_videos v ON v.id=p.shot_video_id "
        "LEFT JOIN detection_video_spaces d ON d.detection_run_id=? AND "
        "d.shot_video_id=p.shot_video_id "
        "WHERE p.sequence_id=?",
        {run, sequence});
    std::map<std::string, ProducerBinding> children;
    std::shared_ptr<TimeMap const> map;
    for (auto const& [label, camera] : cameras) {
        if (!camera.has_policy_timing() || camera.policy_time_map()->config_id() != config ||
            (map && map->snapshot() != camera.policy_time_map()->snapshot()))
            throw ProducerBindingError("Recording camera snapshot mismatch", "producer_config");
        map = camera.policy_time_map();
    }
    if (!map)
        throw ProducerBindingError("Missing recording camera snapshot", "producer_config");
    for (auto const& row : rows) {
        auto id = row[0].get<std::string>();
        auto video = map->video(id);
        if (!video || row[1] != video->camera_id || row[2] != row[5] || row[3] != row[6] ||
            row[2] != video->ledger.value().id || row[3] != row[2] ||
            row[7] != video->ledger.value().transform_id || row[8] != "native-distorted-pixels")
            throw ProducerBindingError("Missing or conflicting recording child producer",
                                       "producer_ledger");
        auto const& ledger = video->ledger.value();
        Json native_rows = Json::array();
        for (auto const& frame : ledger.frames)
            native_rows.push_back({{"ordinal", frame.ordinal},
                                   {"pts", frame.pts},
                                   {"time_base", frame.time_base},
                                   {"pts_segment", frame.pts_segment}});
        Json native_ledger{{"id", ledger.id},
                           {"source_sha256", ledger.source_sha256},
                           {"decoder", "posetrak.pyav-presentation-order.v1"},
                           {"stream_index", ledger.stream_index},
                           {"transform_id", ledger.transform_id},
                           {"frames", std::move(native_rows)},
                           {"translations", Json::array()}};
        if (!ledger.translations.empty() || row[11] != "posetrak.pyav-presentation-order.v1" ||
            !row[12].is_string() || row[12].get<std::string>().empty() ||
            row[13] != frame_ledger_id(native_ledger))
            throw ProducerBindingError("Recording native source index proof mismatch",
                                       "producer_ledger");
        ProducerBinding binding({id, row[1].get<std::string>(), row[3].get<std::string>(),
                                 row[2].get<std::string>(), "sequence", sequence,
                                 row[7].get<std::string>(), row[4].get<std::string>()});
        auto proof = Json::parse(row[4].get<std::string>());
        for (auto const& [key, column] :
             std::vector<std::pair<std::string, int>>{{"image_transform_id", 7},
                                                      {"coordinate_domain", 8},
                                                      {"width", 9},
                                                      {"height", 10},
                                                      {"decoder_version", 11},
                                                      {"producer_version", 12},
                                                      {"source_index_digest", 13}})
            if (!proof.contains(key) || proof[key] != row[column])
                throw ProducerBindingError("Sequence child proof differs from detection producer",
                                           "producer_ledger");
        if (proof.value("detection_run_id", std::string{}) != run ||
            proof.value("validation_method", std::string{}) != "full-native-frame-sequence-match" ||
            !children.emplace(id, std::move(binding)).second)
            throw ProducerBindingError("Invalid recording child verification", "producer_identity");
    }
    if (children.size() != map->videos().size())
        throw ProducerBindingError("Complete recording child producer set required",
                                   "producer_identity");
    std::vector<ProducerBinding> files;
    std::vector<std::shared_ptr<RecordingBindingData const>> recordings;
    std::vector<std::vector<Json>> expected;
    for (auto const& [label, camera] : cameras) {
        if (!camera.has_recording_timing()) {
            files.push_back(children.at(camera.policy_video_id()));
            continue;
        }
        auto binding = std::make_shared<RecordingBindingData>();
        binding->selection = camera.recording_selection();
        auto const& index = *binding->selection->index;
        auto first = index.address(0);
        expected.push_back({first.recording_id, first.index_space_id});
        for (auto const& part : index.split_range(0, index.frame_count()))
            binding->children.push_back(children.at(part.video_id));
        recordings.push_back(std::move(binding));
    }
    if (sorted(expected) != sorted(parents))
        throw ProducerBindingError("Recording parent selection differs from sequence",
                                   "producer_identity");
    for (auto const& capability : recording_requirements().capabilities)
        if (std::find(requirements.capabilities.begin(), requirements.capabilities.end(),
                      capability) == requirements.capabilities.end())
            requirements.capabilities.push_back(capability);
    auto job = std::make_shared<SyncJobContext const>(SyncJobContext::build_recordings(
        *map, std::move(files), std::move(recordings), std::move(requirements)));
    for (auto const& parent : job->value().recording_producers)
        job->bind_recording(parent->selection->index->address(0).recording_id)
            .require_window(owner[0][2].get<double>(), owner[0][3].get<double>());
    return job;
}

class ReaderTiming {
   public:
    ReaderTiming(ObservationQuery const& query, SyncJobContext const* job, TimingReportData& report,
                 std::size_t sample_limit)
        : window_(query.shared_window), report_(report), sample_limit_(sample_limit) {
        if (window_ && !(window_->start_s < window_->end_s))
            throw std::invalid_argument("Invalid shared-time window");
        if (job) {
            for (auto const& binding : job->value().recording_producers) {
                auto const& id = binding->selection->index->address(0).recording_id;
                auto clock = job->bind_recording(id);
                if (window_)
                    clock.require_window(window_->start_s, window_->end_s);
                recording_clocks_.emplace(id, std::move(clock));
            }
            for (auto const& producer : job->value().producers) {
                auto const& p = producer.value();
                clocks_.emplace(p.video_id, job->bind_video(p.video_id));
            }
        }
    }

    std::optional<double> operator()(Camera const& camera, int frame, double legacy) {
        // Rows arrive in camera/frame order. Several dot rows can name the same frame.
        if (camera.has_policy_timing() && previous_camera_ == &camera && previous_frame_ == frame)
            return previous_time_;
        previous_support_kind_.clear();
        auto resolved = resolve(camera, frame, legacy);
        previous_camera_ = &camera;
        previous_frame_ = frame;
        previous_time_ = resolved;
        return resolved;
    }
    std::string const& last_support_kind() const { return previous_support_kind_; }

   private:
    std::optional<double> resolve(Camera const& camera, int frame, double legacy) {
        ++report_.input_frames;
        double time = legacy;
        if (camera.has_policy_timing()) {
            auto estimate = invalid_index();
            std::string camera_id, video_id;
            std::int64_t native_ordinal = frame;
            if (camera.has_recording_timing()) {
                auto const& selected = *camera.recording_selection();
                camera_id = selected.camera_id;
                if (frame >= 0 && frame < selected.index->frame_count()) {
                    auto address = selected.index->address(frame);
                    auto local = selected.index->locate(address);
                    video_id = local.video_id;
                    native_ordinal = local.local_ordinal;
                    estimate =
                        recording_clocks_.at(address.recording_id).time_for_frame(address).native;
                }
            } else {
                auto const& clock = clocks_.at(camera.policy_video_id());
                camera_id = clock.producer_binding().value().camera_id;
                video_id = clock.producer_binding().value().video_id;
                if (frame >= 0)
                    estimate = clock.time_for_frame(frame);
            }
            if (!estimate.usable()) {
                auto& counts = report_.counts;
                auto it = std::find_if(counts.begin(), counts.end(), [&](auto const& count) {
                    return count.video_id == video_id && count.reason == estimate.reason();
                });
                if (it == counts.end())
                    counts.push_back({camera_id, video_id, estimate.reason(), 1});
                else
                    ++it->input_frames;
                if (report_.estimate_samples.size() < sample_limit_)
                    report_.estimate_samples.push_back(
                        {video_id, static_cast<int>(native_ordinal), estimate});
                else
                    report_.samples_truncated = true;
                return std::nullopt;
            }
            auto const& support = estimate.value().support_kind;
            if (support) {
                previous_support_kind_ = support_name(*support);
                auto& counts = report_.support_counts;
                auto it = std::find_if(counts.begin(), counts.end(), [&](auto const& count) {
                    return count.video_id == video_id &&
                           count.support_kind == support_name(*support);
                });
                if (it == counts.end())
                    counts.push_back({camera_id, video_id, support_name(*support), 1});
                else
                    ++it->input_frames;
            }
            time = *estimate.time_s();
        }
        if (window_ && !window_->contains(time)) {
            ++report_.outside_window_frames;
            return std::nullopt;
        }
        ++report_.kept_frames;
        return time;
    }

    static TimeEstimate invalid_index() {
        TimeEstimateData data;
        data.reason = TimingReason("invalid_frame_index");
        return TimeEstimate(std::move(data));
    }
    std::optional<SharedTimeWindow> window_;
    TimingReportData& report_;
    std::size_t sample_limit_;
    std::unordered_map<std::string, BoundFrameClock> clocks_;
    std::unordered_map<std::string, RecordingClock> recording_clocks_;
    Camera const* previous_camera_ = nullptr;
    int previous_frame_ = 0;
    std::optional<double> previous_time_;
    std::string previous_support_kind_;
};

template <class Payload, class Read>
TimedReadResult<Payload> with_timing_report(ObservationQuery const& query, char const* reader,
                                            Read read) {
    TimingReportData report;
    report.sequence_id = query.sequence_id;
    report.reader = reader;
    try {
        auto payload = read(report);
        return {std::move(payload), TimingReport(std::move(report))};
    } catch (SyncLoadError const&) {
        throw;
    } catch (std::invalid_argument const&) {
        throw;
    } catch (std::runtime_error const& error) {
        throw ObservationReadError(error.what(), TimingReport(std::move(report)));
    }
}

std::optional<SharedTimeWindow> window(double start, double end) {
    if (std::isfinite(start) || std::isfinite(end))
        return SharedTimeWindow{start, end};
    return std::nullopt;
}

template <class Read>
auto legacy_reader_result(Read read) {
    try {
        auto result = read();
        emit_timing_report(result.report);
        return std::move(result.payload);
    } catch (ObservationReadError const& error) {
        emit_timing_report(error.report());
        throw;
    }
}

bool has_policy_cameras(std::map<std::string, Camera> const& cameras) {
    return std::any_of(cameras.begin(), cameras.end(),
                       [](auto const& item) { return item.second.has_policy_timing(); });
}

}  // namespace

// ---------------------------------------------------------------------------
// Stmt implementation
// ---------------------------------------------------------------------------

SessionReader::Stmt::Stmt(sqlite3* db, char const* sql) {
    int rc = sqlite3_prepare_v2(db, sql, -1, &ptr, nullptr);
    if (rc != SQLITE_OK) {
        throw std::runtime_error(std::string("sqlite3_prepare_v2 failed: ") + sqlite3_errmsg(db) +
                                 " SQL: " + sql);
    }
}

SessionReader::Stmt::~Stmt() {
    if (ptr) {
        sqlite3_finalize(ptr);
        ptr = nullptr;
    }
}

SessionReader::Stmt::Stmt(Stmt&& other) noexcept : ptr(other.ptr) {
    other.ptr = nullptr;
}

SessionReader::Stmt& SessionReader::Stmt::operator=(Stmt&& other) noexcept {
    if (this != &other) {
        if (ptr)
            sqlite3_finalize(ptr);
        ptr = other.ptr;
        other.ptr = nullptr;
    }
    return *this;
}

bool SessionReader::Stmt::step() {
    int rc = sqlite3_step(ptr);
    if (rc == SQLITE_ROW)
        return true;
    if (rc == SQLITE_DONE)
        return false;
    throw std::runtime_error(std::string("sqlite3_step failed: ") +
                             sqlite3_errmsg(sqlite3_db_handle(ptr)));
}

void SessionReader::Stmt::reset() {
    sqlite3_reset(ptr);
    sqlite3_clear_bindings(ptr);
}

// ---------------------------------------------------------------------------
// SessionReader implementation
// ---------------------------------------------------------------------------

SessionReader::SessionReader(std::string const& db_path) {
    int rc = sqlite3_open_v2(db_path.c_str(), &db_, SQLITE_OPEN_READONLY | SQLITE_OPEN_FULLMUTEX,
                             nullptr);
    if (rc != SQLITE_OK) {
        std::string err = db_ ? sqlite3_errmsg(db_) : "unknown error";
        if (db_)
            sqlite3_close(db_);
        db_ = nullptr;
        throw std::runtime_error("Failed to open session DB '" + db_path + "': " + err);
    }

    sqlite3_busy_timeout(db_, kSessionDbBusyTimeoutMs);

    // Enable foreign key enforcement (best-effort; read-only so mostly informational)
    sqlite3_exec(db_, "PRAGMA foreign_keys=ON;", nullptr, nullptr, nullptr);
}

SessionReader::~SessionReader() {
    if (db_) {
        sqlite3_close(db_);
        db_ = nullptr;
    }
}

SessionReader::SessionReader(SessionReader&& other) noexcept
    : sync_metrics_(other.sync_metrics_), db_(other.db_) {
    other.db_ = nullptr;
}

SessionReader& SessionReader::operator=(SessionReader&& other) noexcept {
    if (this != &other) {
        if (db_)
            sqlite3_close(db_);
        db_ = other.db_;
        sync_metrics_ = other.sync_metrics_;
        other.db_ = nullptr;
    }
    return *this;
}

// ---------------------------------------------------------------------------

std::string SessionReader::resolve_id(std::string const& table, std::string const& prefix) {
    // Use a dynamic query â€” table name cannot be parameterised in SQLite
    // An exact id wins, then the only row of that exact name, then the id prefix: an id
    // that begins another one would otherwise be unselectable.
    std::string first;
    int count = 0;
    auto find = [&](std::string const& where) {
        std::string const sql = "SELECT id FROM " + table + " WHERE " + where;
        Stmt stmt(db_, sql.c_str());
        sqlite3_bind_text(stmt.ptr, 1, prefix.c_str(), -1, SQLITE_STATIC);
        count = 0;
        while (stmt.step()) {
            if (count == 0)
                first = reinterpret_cast<char const*>(sqlite3_column_text(stmt.ptr, 0));
            ++count;
        }
        return count;
    };

    if (find("id = ?") == 1)
        return first;
    Stmt column(db_, "SELECT 1 FROM pragma_table_info(?) WHERE name = 'name'");
    sqlite3_bind_text(column.ptr, 1, table.c_str(), -1, SQLITE_STATIC);
    int const named = column.step() ? find("name = ?") : 0;
    if (named == 1)
        return first;
    if (find("id LIKE ? || '%'") == 0)
        count = named;

    if (count == 0)
        throw std::runtime_error("No " + table + " record found with id prefix '" + prefix + "'");
    if (count > 1)
        throw std::runtime_error("Ambiguous prefix '" + prefix + "' matches " +
                                 std::to_string(count) + " " + table + " records");
    return first;
}

// ---------------------------------------------------------------------------

std::string SessionReader::load_skeleton_yaml(std::string const& skeleton_id) {
    Stmt stmt(db_, "SELECT yaml_content FROM skeletons WHERE id = ?");
    sqlite3_bind_text(stmt.ptr, 1, skeleton_id.c_str(), -1, SQLITE_STATIC);

    if (!stmt.step()) {
        throw std::runtime_error("Skeleton not found: " + skeleton_id);
    }

    auto const* text = reinterpret_cast<char const*>(sqlite3_column_text(stmt.ptr, 0));
    if (!text) {
        throw std::runtime_error("Skeleton yaml_content is NULL for id: " + skeleton_id);
    }
    return std::string(text);
}

// ---------------------------------------------------------------------------

DbTrackerConfig SessionReader::load_tracker_config(std::string const& config_id) {
    Stmt stmt(
        db_,
        "SELECT alpha, beta, kappa, process_noise_std, measurement_noise_std,"
        "       outlier_threshold, tracker_fps, ik_max_iterations, ik_tolerance,"
        "       init_position_std, init_orientation_std, init_joint_std, init_velocity_std,"
        "       min_cameras_for_init, process_noise_vel_std, velocity_half_life_s,"
        "       velocity_mode_camera_ids, velocity_measurement_noise_std,"
        "       COALESCE(pose_noise_std, 0.0) AS pose_noise_std,"
        "       COALESCE(use_relative_observations, 0) AS use_relative_observations,"
        "       COALESCE(relative_min_confidence, 0.5) AS relative_min_confidence,"
        "       COALESCE(cross_pair_max_px, 0.0) AS cross_pair_max_px,"
        "       COALESCE(cross_pair_max_n, 10) AS cross_pair_max_n,"
        "       COALESCE(process_noise_vel_gain_joint, 0.0) AS process_noise_vel_gain_joint,"
        "       COALESCE(process_noise_vel_ref_joint, 1.0) AS process_noise_vel_ref_joint,"
        "       COALESCE(process_noise_vel_gain_root, 0.0) AS process_noise_vel_gain_root,"
        "       COALESCE(process_noise_vel_ref_root, 1.0) AS process_noise_vel_ref_root,"
        "       process_noise_vel_joint_names,"
        "       pose_reg_joint_names,"
        "       COALESCE(pose_reg_equal_split_noise_std, 0.0) AS pose_reg_equal_split_noise_std,"
        "       COALESCE(pose_reg_rest_pose_noise_std, 0.0) AS pose_reg_rest_pose_noise_std,"
        "       nis_feedback_scopes,"
        "       COALESCE(nis_feedback_window, 8) AS nis_feedback_window,"
        "       COALESCE(nis_feedback_threshold, 1.5) AS nis_feedback_threshold,"
        "       COALESCE(nis_feedback_max_multiplier, 10.0) AS nis_feedback_max_multiplier,"
        "       process_noise_vel_scopes,"
        "       soft_limit_joint_names,"
        "       COALESCE(soft_limit_margin_rad, 0.0) AS soft_limit_margin_rad,"
        "       COALESCE(soft_limit_noise_std, 0.0) AS soft_limit_noise_std,"
        "       near_limit_damping_joint_names,"
        "       COALESCE(near_limit_margin_rad, 0.0) AS near_limit_margin_rad,"
        "       COALESCE(near_limit_spread_sigma, 3.0) AS near_limit_spread_sigma,"
        "       COALESCE(near_limit_damping_factor, 1.0) AS near_limit_damping_factor,"
        "       COALESCE(edited_kp_noise_std, 0.0) AS edited_kp_noise_std,"
        "       COALESCE(cross_person_max_world_mm, 0.0) AS cross_person_max_world_mm,"
        "       COALESCE(cross_person_min_confidence, 0.5) AS cross_person_min_confidence,"
        "       COALESCE(cross_person_max_n, 10) AS cross_person_max_n,"
        "       COALESCE(dot_streak_velocity_enabled, 0) AS dot_streak_velocity_enabled,"
        "       COALESCE(dot_streak_k_window, 200) AS dot_streak_k_window,"
        "       COALESCE(dot_streak_k_min_samples, 20) AS dot_streak_k_min_samples,"
        "       COALESCE(dot_streak_min_displacement_px, 3.0) AS dot_streak_min_displacement_px,"
        "       COALESCE(dot_streak_min_elongation_px, 1.0) AS dot_streak_min_elongation_px,"
        "       COALESCE(dot_streak_velocity_noise_std, 10.0) AS dot_streak_velocity_noise_std,"
        "       COALESCE(process_noise_vel_max_multiplier, 10.0) AS "
        "process_noise_vel_max_multiplier,"
        "       COALESCE(dot_assignment_gate_mahalanobis, 9.21) AS dot_assignment_gate_mahalanobis,"
        "       COALESCE(dot_tracklet_gate_multiplier, 1.0) AS dot_tracklet_gate_multiplier,"
        "       confidence_threshold_marker_names,"
        "       COALESCE(confidence_threshold_override, 0.0) AS confidence_threshold_override,"
        "       COALESCE(dot_reacquire_gap_frames, 0) AS dot_reacquire_gap_frames,"
        "       COALESCE(dot_reacquire_max_px, 30.0) AS dot_reacquire_max_px,"
        "       COALESCE(dot_cross_view_corroboration_px, 0.0) AS dot_cross_view_corroboration_px,"
        "       COALESCE(dot_corroboration_gate_multiplier, 1.0) AS "
        "dot_corroboration_gate_multiplier,"
        "       dot_camera_noise_scale,"
        "       COALESCE(dot_seg_mask_enabled, 0) AS dot_seg_mask_enabled,"
        "       COALESCE(dot_seg_mask_dilate_px, 20.0) AS dot_seg_mask_dilate_px,"
        "       COALESCE(dot_seg_mask_tracklet_window, 60) AS dot_seg_mask_tracklet_window,"
        "       COALESCE(dot_seg_mask_min_tracklet_fraction, 0.3) AS "
        "dot_seg_mask_min_tracklet_fraction,"
        "       COALESCE(dot_seg_mask_cost_scale_at_zero_fraction, 4.0) AS "
        "dot_seg_mask_cost_scale_at_zero_fraction,"
        "       COALESCE(dot_seg_mask_hard_distance_px, 0.0) AS dot_seg_mask_hard_distance_px,"
        "       active_joint_groups,"
        "       COALESCE(kp_candidates_enabled, 0) AS kp_candidates_enabled,"
        "       COALESCE(kp_candidate_peak_weight, 0.0) AS kp_candidate_peak_weight,"
        "       COALESCE(kp_candidate_tracklet_multiplier, 1.0) AS "
        "kp_candidate_tracklet_multiplier,"
        "       kp_candidate_choice, kp_choice_support_window_s, kp_choice_delta, kp_choice_beta,"
        "       kp_choice_gamma, kp_choice_rounds, kp_choice_skip_camera_ids, kp_strict_filter,"
        "       kp_strict_filter_window_frames, kp_strict_filter_min_fraction, kp_mask_term_weight,"
        "       kp_mask_term_window_s, kp_mask_term_classes, kp_strict_filter_classes,"
        "       kp_choice_switch_penalty, kp_choice_jump_box,"
        "       person_dot_noise_std, person_dot_gate_mahalanobis, person_dot_outlier_threshold,"
        "       object_dot_noise_std, object_dot_gate_mahalanobis, object_dot_outlier_threshold,"
        "       object_corner_noise_std, object_corner_outlier_threshold,"
        "       hand_wrist_min_confidence, dot_seg_mask_tracklet_share, smoother_limits, explain,"
        "       keypoint_noise_model"
        " FROM tracker_configs WHERE id = ?");
    sqlite3_bind_text(stmt.ptr, 1, config_id.c_str(), -1, SQLITE_STATIC);

    if (!stmt.step()) {
        throw std::runtime_error("TrackerConfig not found: " + config_id);
    }

    DbTrackerConfig out;
    // Columns: 0=alpha, 1=beta, 2=kappa, 3=process_noise_std,
    //          4=measurement_noise_std (legacy â†’ calib_noise_std),
    //          5=outlier_threshold, 6=tracker_fps, 7=ik_max_iterations, 8=ik_tolerance,
    //          9=init_position_std, 10=init_orientation_std, 11=init_joint_std,
    //         12=init_velocity_std, 13=min_cameras_for_init, 14=process_noise_vel_std,
    //         15=velocity_half_life_s, 16=velocity_mode_camera_ids,
    //         17=velocity_measurement_noise_std, 18=pose_noise_std,
    //         19=use_relative_observations, 20=relative_min_confidence,
    //         21=cross_pair_max_px, 22=cross_pair_max_n,
    //         23=process_noise_vel_gain_joint, 24=process_noise_vel_ref_joint,
    //         25=process_noise_vel_gain_root, 26=process_noise_vel_ref_root,
    //         27=process_noise_vel_joint_names, 28=pose_reg_joint_names,
    //         29=pose_reg_equal_split_noise_std, 30=pose_reg_rest_pose_noise_std,
    //         31=nis_feedback_scopes, 32=nis_feedback_window, 33=nis_feedback_threshold,
    //         34=nis_feedback_max_multiplier, 35=process_noise_vel_scopes,
    //         36=soft_limit_joint_names, 37=soft_limit_margin_rad, 38=soft_limit_noise_std,
    //         39=near_limit_damping_joint_names, 40=near_limit_margin_rad,
    //         41=near_limit_spread_sigma, 42=near_limit_damping_factor,
    //         43=edited_kp_noise_std, 44=cross_person_max_world_mm,
    //         45=cross_person_min_confidence, 46=cross_person_max_n,
    //         47=dot_streak_velocity_enabled, 48=dot_streak_k_window,
    //         49=dot_streak_k_min_samples, 50=dot_streak_min_displacement_px,
    //         51=dot_streak_min_elongation_px, 52=dot_streak_velocity_noise_std,
    //         53=process_noise_vel_max_multiplier, 54=dot_assignment_gate_mahalanobis,
    //         55=dot_tracklet_gate_multiplier, 56=confidence_threshold_marker_names,
    //         57=confidence_threshold_override, 58=dot_reacquire_gap_frames,
    //         59=dot_reacquire_max_px, 60=dot_cross_view_corroboration_px,
    //         61=dot_corroboration_gate_multiplier, 62=dot_camera_noise_scale,
    //         63=dot_seg_mask_enabled, 64=dot_seg_mask_dilate_px,
    //         65=dot_seg_mask_tracklet_window, 66=dot_seg_mask_min_tracklet_fraction,
    //         67=dot_seg_mask_cost_scale_at_zero_fraction,
    //         68=dot_seg_mask_hard_distance_px, 69=active_joint_groups,
    //         70=kp_candidates_enabled, 71=kp_candidate_peak_weight,
    //         72=kp_candidate_tracklet_multiplier,
    //         73=kp_candidate_choice, 74=kp_choice_support_window_s, 75=kp_choice_delta,
    //         76=kp_choice_beta, 77=kp_choice_gamma, 78=kp_choice_rounds,
    //         79=kp_choice_skip_camera_ids, 80=kp_strict_filter,
    //         81=kp_strict_filter_window_frames, 82=kp_strict_filter_min_fraction,
    //         83=kp_mask_term_weight, 84=kp_mask_term_window_s, 85=kp_mask_term_classes,
    //         86=kp_strict_filter_classes, 87=kp_choice_switch_penalty, 88=kp_choice_jump_box

    auto apply_real = [&](int col, double& field) {
        if (sqlite3_column_type(stmt.ptr, col) != SQLITE_NULL)
            field = sqlite3_column_double(stmt.ptr, col);
    };
    auto apply_int = [&](int col, int& field) {
        if (sqlite3_column_type(stmt.ptr, col) != SQLITE_NULL)
            field = sqlite3_column_int(stmt.ptr, col);
    };
    auto apply_opt_real = [&](int col, std::optional<double>& field) {
        if (sqlite3_column_type(stmt.ptr, col) != SQLITE_NULL)
            field = sqlite3_column_double(stmt.ptr, col);
    };

    apply_real(0, out.tracker.ukf_alpha);
    apply_real(1, out.tracker.ukf_beta);
    apply_real(2, out.tracker.ukf_kappa);
    apply_real(3, out.tracker.process_noise_std);
    apply_real(4, out.tracker.calib_noise_std);  // legacy measurement_noise_std â†’ calib_noise_std
    apply_real(5, out.tracker.outlier_threshold);
    apply_real(6, out.tracker_fps);
    apply_int(7, out.tracker.ik_max_iterations);
    apply_real(8, out.tracker.ik_tolerance);
    apply_real(9, out.tracker.init_position_std);
    apply_real(10, out.tracker.init_orientation_std);
    apply_real(11, out.tracker.init_joint_std);
    apply_real(12, out.tracker.init_velocity_std);
    apply_int(13, out.tracker.min_cameras_for_init);
    apply_opt_real(14, out.tracker.process_noise_vel_std);
    apply_opt_real(15, out.tracker.velocity_half_life_s);

    // velocity_mode_camera_ids: stored as JSON integer array, e.g. "[2]"
    if (sqlite3_column_type(stmt.ptr, 16) != SQLITE_NULL) {
        char const* json_str = reinterpret_cast<char const*>(sqlite3_column_text(stmt.ptr, 16));
        if (json_str) {
            auto arr = nlohmann::json::parse(json_str, nullptr, /*allow_exceptions=*/false);
            if (arr.is_array()) {
                for (auto const& elem : arr) {
                    if (elem.is_number_integer())
                        out.tracker.velocity_mode_camera_ids.push_back(elem.get<int>());
                }
            }
        }
    }
    apply_opt_real(17, out.tracker.velocity_measurement_noise_std);
    apply_real(18, out.tracker.pose_noise_std);
    // col 19: use_relative_observations (INTEGER 0/1)
    if (sqlite3_column_type(stmt.ptr, 19) != SQLITE_NULL)
        out.tracker.use_relative_observations = (sqlite3_column_int(stmt.ptr, 19) != 0);
    apply_real(20, out.tracker.relative_min_confidence);
    apply_real(21, out.tracker.cross_pair_max_px);
    apply_int(22, out.tracker.cross_pair_max_n);
    apply_real(23, out.tracker.process_noise_vel_gain_joint);
    apply_real(24, out.tracker.process_noise_vel_ref_joint);
    apply_real(25, out.tracker.process_noise_vel_gain_root);
    apply_real(26, out.tracker.process_noise_vel_ref_root);

    // process_noise_vel_joint_names: stored as JSON string array, e.g. ["spine1","thigh.L"]
    if (sqlite3_column_type(stmt.ptr, 27) != SQLITE_NULL) {
        char const* json_str = reinterpret_cast<char const*>(sqlite3_column_text(stmt.ptr, 27));
        if (json_str) {
            auto arr = nlohmann::json::parse(json_str, nullptr, /*allow_exceptions=*/false);
            if (arr.is_array()) {
                for (auto const& elem : arr) {
                    if (elem.is_string())
                        out.tracker.process_noise_vel_joint_names.push_back(
                            elem.get<std::string>());
                }
            }
        }
    }

    // pose_reg_joint_names: stored as JSON string array, e.g. ["spine1","spine2"]
    if (sqlite3_column_type(stmt.ptr, 28) != SQLITE_NULL) {
        char const* json_str = reinterpret_cast<char const*>(sqlite3_column_text(stmt.ptr, 28));
        if (json_str) {
            auto arr = nlohmann::json::parse(json_str, nullptr, /*allow_exceptions=*/false);
            if (arr.is_array()) {
                for (auto const& elem : arr) {
                    if (elem.is_string())
                        out.tracker.pose_reg_joint_names.push_back(elem.get<std::string>());
                }
            }
        }
    }
    apply_real(29, out.tracker.pose_reg_equal_split_noise_std);
    apply_real(30, out.tracker.pose_reg_rest_pose_noise_std);

    // nis_feedback_scopes: stored as JSON array of {"name": ..., "joint_names": [...]}
    if (sqlite3_column_type(stmt.ptr, 31) != SQLITE_NULL) {
        char const* json_str = reinterpret_cast<char const*>(sqlite3_column_text(stmt.ptr, 31));
        if (json_str) {
            auto arr = nlohmann::json::parse(json_str, nullptr, /*allow_exceptions=*/false);
            if (arr.is_array()) {
                for (auto const& elem : arr) {
                    if (!elem.is_object())
                        continue;
                    NisFeedbackScope scope;
                    if (elem.contains("name") && elem["name"].is_string())
                        scope.name = elem["name"].get<std::string>();
                    if (elem.contains("joint_names") && elem["joint_names"].is_array()) {
                        for (auto const& name_elem : elem["joint_names"]) {
                            if (name_elem.is_string())
                                scope.joint_names.push_back(name_elem.get<std::string>());
                        }
                    }
                    out.tracker.nis_feedback_scopes.push_back(std::move(scope));
                }
            }
        }
    }
    apply_int(32, out.tracker.nis_feedback_window);
    apply_real(33, out.tracker.nis_feedback_threshold);
    apply_real(34, out.tracker.nis_feedback_max_multiplier);

    // process_noise_vel_scopes: stored as JSON array of
    // {"name": ..., "joint_names": [...], "gain": ..., "vel_ref": ...}
    if (sqlite3_column_type(stmt.ptr, 35) != SQLITE_NULL) {
        char const* json_str = reinterpret_cast<char const*>(sqlite3_column_text(stmt.ptr, 35));
        if (json_str) {
            auto arr = nlohmann::json::parse(json_str, nullptr, /*allow_exceptions=*/false);
            if (arr.is_array()) {
                for (auto const& elem : arr) {
                    if (!elem.is_object())
                        continue;
                    VelocityNoiseScope scope;
                    if (elem.contains("name") && elem["name"].is_string())
                        scope.name = elem["name"].get<std::string>();
                    if (elem.contains("joint_names") && elem["joint_names"].is_array()) {
                        for (auto const& name_elem : elem["joint_names"]) {
                            if (name_elem.is_string())
                                scope.joint_names.push_back(name_elem.get<std::string>());
                        }
                    }
                    if (elem.contains("gain") && elem["gain"].is_number())
                        scope.gain = elem["gain"].get<double>();
                    if (elem.contains("vel_ref") && elem["vel_ref"].is_number())
                        scope.vel_ref = elem["vel_ref"].get<double>();
                    out.tracker.process_noise_vel_scopes.push_back(std::move(scope));
                }
            }
        }
    }

    // soft_limit_joint_names: stored as JSON string array
    if (sqlite3_column_type(stmt.ptr, 36) != SQLITE_NULL) {
        char const* json_str = reinterpret_cast<char const*>(sqlite3_column_text(stmt.ptr, 36));
        if (json_str) {
            auto arr = nlohmann::json::parse(json_str, nullptr, /*allow_exceptions=*/false);
            if (arr.is_array()) {
                for (auto const& elem : arr) {
                    if (elem.is_string())
                        out.tracker.soft_limit_joint_names.push_back(elem.get<std::string>());
                }
            }
        }
    }
    apply_real(37, out.tracker.soft_limit_margin_rad);
    apply_real(38, out.tracker.soft_limit_noise_std);

    // near_limit_damping_joint_names: stored as JSON string array
    if (sqlite3_column_type(stmt.ptr, 39) != SQLITE_NULL) {
        char const* json_str = reinterpret_cast<char const*>(sqlite3_column_text(stmt.ptr, 39));
        if (json_str) {
            auto arr = nlohmann::json::parse(json_str, nullptr, /*allow_exceptions=*/false);
            if (arr.is_array()) {
                for (auto const& elem : arr) {
                    if (elem.is_string())
                        out.tracker.near_limit_damping_joint_names.push_back(
                            elem.get<std::string>());
                }
            }
        }
    }
    apply_real(40, out.tracker.near_limit_margin_rad);
    apply_real(41, out.tracker.near_limit_spread_sigma);
    apply_real(42, out.tracker.near_limit_damping_factor);
    apply_real(43, out.tracker.edited_kp_noise_std);
    apply_real(44, out.tracker.cross_person_max_world_mm);
    apply_real(45, out.tracker.cross_person_min_confidence);
    apply_int(46, out.tracker.cross_person_max_n);
    // col 47: dot_streak_velocity_enabled (INTEGER 0/1)
    if (sqlite3_column_type(stmt.ptr, 47) != SQLITE_NULL)
        out.tracker.dot_streak_velocity_enabled = (sqlite3_column_int(stmt.ptr, 47) != 0);
    apply_int(48, out.tracker.dot_streak_k_window);
    apply_int(49, out.tracker.dot_streak_k_min_samples);
    apply_real(50, out.tracker.dot_streak_min_displacement_px);
    apply_real(51, out.tracker.dot_streak_min_elongation_px);
    apply_real(52, out.tracker.dot_streak_velocity_noise_std);
    apply_real(53, out.tracker.process_noise_vel_max_multiplier);
    apply_real(54, out.tracker.dot_assignment_gate_mahalanobis);
    apply_real(55, out.tracker.dot_tracklet_gate_multiplier);

    // confidence_threshold_marker_names: stored as JSON string array, e.g. ["MRK-nose"]
    if (sqlite3_column_type(stmt.ptr, 56) != SQLITE_NULL) {
        char const* json_str = reinterpret_cast<char const*>(sqlite3_column_text(stmt.ptr, 56));
        if (json_str) {
            auto arr = nlohmann::json::parse(json_str, nullptr, /*allow_exceptions=*/false);
            if (arr.is_array()) {
                for (auto const& elem : arr) {
                    if (elem.is_string())
                        out.tracker.confidence_threshold_marker_names.push_back(
                            elem.get<std::string>());
                }
            }
        }
    }
    apply_real(57, out.tracker.confidence_threshold_override);
    apply_int(58, out.tracker.dot_reacquire_gap_frames);
    apply_real(59, out.tracker.dot_reacquire_max_px);
    apply_real(60, out.tracker.dot_cross_view_corroboration_px);
    apply_real(61, out.tracker.dot_corroboration_gate_multiplier);
    if (sqlite3_column_type(stmt.ptr, 63) != SQLITE_NULL)
        out.tracker.dot_seg_mask_enabled = (sqlite3_column_int(stmt.ptr, 63) != 0);
    apply_real(64, out.tracker.dot_seg_mask_dilate_px);
    apply_int(65, out.tracker.dot_seg_mask_tracklet_window);
    apply_real(66, out.tracker.dot_seg_mask_min_tracklet_fraction);
    apply_real(67, out.tracker.dot_seg_mask_cost_scale_at_zero_fraction);
    apply_real(68, out.tracker.dot_seg_mask_hard_distance_px);

    out.tracker.kp_candidates_enabled = sqlite3_column_int(stmt.ptr, 70) != 0;
    apply_real(71, out.tracker.kp_candidate_peak_weight);
    apply_real(72, out.tracker.kp_candidate_tracklet_multiplier);

    {
        auto& choice = out.tracker.kp_choice;
        auto text = [&](int col) {
            auto const* t = sqlite3_column_text(stmt.ptr, col);
            return t != nullptr ? std::string(reinterpret_cast<char const*>(t)) : std::string();
        };
        if (sqlite3_column_type(stmt.ptr, 73) != SQLITE_NULL) {
            std::string const mode = text(73);
            if (mode != "window" && mode != "step")
                throw std::runtime_error("tracker_configs.kp_candidate_choice is '" + mode +
                                         "'; expected 'window' or 'step'");
            choice.window = mode == "window";
        }
        apply_real(74, choice.support_window_s);
        apply_real(75, choice.delta);
        apply_real(76, choice.beta);
        apply_real(77, choice.gamma);
        apply_int(78, choice.rounds);
        if (sqlite3_column_type(stmt.ptr, 79) != SQLITE_NULL) {
            auto arr = nlohmann::json::parse(text(79), nullptr, /*allow_exceptions=*/false);
            if (arr.is_array())
                for (auto const& elem : arr)
                    if (elem.is_number_integer())
                        choice.skip_camera_ids.push_back(elem.get<int>());
        }
        if (sqlite3_column_type(stmt.ptr, 80) != SQLITE_NULL)
            choice.strict_filter = sqlite3_column_int(stmt.ptr, 80) != 0;
        apply_int(81, choice.strict_filter_window_frames);
        apply_real(82, choice.strict_filter_min_fraction);
        apply_real(83, choice.mask_term_weight);
        apply_real(84, choice.mask_term_window_s);
        if (sqlite3_column_type(stmt.ptr, 85) != SQLITE_NULL)
            choice.mask_term_classes = text(85);
        if (sqlite3_column_type(stmt.ptr, 86) != SQLITE_NULL)
            choice.strict_filter_classes = text(86);
        apply_real(87, choice.switch_penalty);
        apply_real(88, choice.jump_box);
    }

    {
        auto positive = [&](int col, std::optional<double>& field) {
            if (sqlite3_column_type(stmt.ptr, col) == SQLITE_NULL)
                return;
            double const value = sqlite3_column_double(stmt.ptr, col);
            if (!(value > 0.0))
                throw std::runtime_error(std::string("tracker_configs.") +
                                         sqlite3_column_name(stmt.ptr, col) +
                                         " must be above 0 or NULL");
            field = value;
        };
        int col = 89;
        for (SubjectDotSettings* dot : {&out.tracker.person_dot, &out.tracker.object_dot}) {
            positive(col++, dot->noise_std);
            positive(col++, dot->gate_mahalanobis);
            positive(col++, dot->outlier_threshold);
        }
        positive(col++, out.tracker.object_corner_noise_std);
        positive(col++, out.tracker.object_corner_outlier_threshold);
        apply_real(col++, out.tracker.hand_wrist_min_confidence);
        apply_real(col++, out.tracker.dot_seg_mask_tracklet_share);
        if (sqlite3_column_type(stmt.ptr, col) != SQLITE_NULL)
            out.tracker.smoother_limits =
                reinterpret_cast<char const*>(sqlite3_column_text(stmt.ptr, col));
        ++col;
        if (sqlite3_column_type(stmt.ptr, col) != SQLITE_NULL)
            out.tracker.explain = reinterpret_cast<char const*>(sqlite3_column_text(stmt.ptr, col));
        ++col;
        (void)ExplainTopics::parse(out.tracker.explain);  // refuse an unknown topic before tracking
        if (sqlite3_column_type(stmt.ptr, col) != SQLITE_NULL) {
            try {
                out.tracker.keypoint_noise_model = KeypointNoiseModel::parse(
                    reinterpret_cast<char const*>(sqlite3_column_text(stmt.ptr, col)));
            } catch (std::invalid_argument const& e) {
                throw std::runtime_error(std::string("tracker_configs.keypoint_noise_model: ") +
                                         e.what());
            }
        }
        ++col;
    }

    // active_joint_groups: stored as a JSON string array, e.g. ["main"]; NULL or [] tracks the
    // whole skeleton.
    if (sqlite3_column_type(stmt.ptr, 69) != SQLITE_NULL) {
        char const* json_str = reinterpret_cast<char const*>(sqlite3_column_text(stmt.ptr, 69));
        if (json_str) {
            auto arr = nlohmann::json::parse(json_str, nullptr, /*allow_exceptions=*/false);
            if (arr.is_array()) {
                for (auto const& elem : arr) {
                    if (elem.is_string())
                        out.tracker.active_joint_groups.push_back(elem.get<std::string>());
                }
            }
        }
    }

    // dot_camera_noise_scale: stored as a JSON object of camera_id (as a string
    // key, e.g. "2") -> scale, e.g. {"2": 1.3, "3": 0.7}.
    if (sqlite3_column_type(stmt.ptr, 62) != SQLITE_NULL) {
        char const* json_str = reinterpret_cast<char const*>(sqlite3_column_text(stmt.ptr, 62));
        if (json_str) {
            auto obj = nlohmann::json::parse(json_str, nullptr, /*allow_exceptions=*/false);
            if (obj.is_object()) {
                for (auto const& [key, value] : obj.items()) {
                    if (value.is_number())
                        out.tracker.dot_camera_noise_scale[std::stoi(key)] = value.get<double>();
                }
            }
        }
    }

    return out;
}

// ---------------------------------------------------------------------------

namespace {
bool table_exists(sqlite3* db, char const* name) {
    sqlite3_stmt* stmt = nullptr;
    int rc = sqlite3_prepare_v2(db, "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", -1,
                                &stmt, nullptr);
    if (rc != SQLITE_OK)
        return false;
    sqlite3_bind_text(stmt, 1, name, -1, SQLITE_STATIC);
    bool exists = sqlite3_step(stmt) == SQLITE_ROW;
    sqlite3_finalize(stmt);
    return exists;
}
}  // namespace

std::vector<StageConfigOverrides>
SessionReader::load_tracker_config_stages(std::string const& config_id) {
    // A session DB created before db/migrations/026_hierarchical_solver_stages.sql
    // has no tracker_config_stages table at all -- that's equivalent to "no stages
    // for this config" (the existence-based hierarchical-mode toggle), not an error.
    if (!table_exists(db_, "tracker_config_stages"))
        return {};

    Stmt stmt(db_,
              "SELECT group_name, process_noise_std, process_noise_vel_std,"
              "       velocity_half_life_s, pose_noise_std, calib_noise_std,"
              "       outlier_threshold, min_inliers_ratio, max_innovation_norm,"
              "       init_joint_std, init_velocity_std"
              " FROM tracker_config_stages WHERE tracker_config_id = ?");
    sqlite3_bind_text(stmt.ptr, 1, config_id.c_str(), -1, SQLITE_STATIC);

    auto apply_opt_real = [](sqlite3_stmt* s, int col, std::optional<double>& field) {
        if (sqlite3_column_type(s, col) != SQLITE_NULL)
            field = sqlite3_column_double(s, col);
    };

    std::vector<StageConfigOverrides> out;
    while (stmt.step()) {
        StageConfigOverrides row;
        row.group_name = reinterpret_cast<char const*>(sqlite3_column_text(stmt.ptr, 0));
        apply_opt_real(stmt.ptr, 1, row.process_noise_std);
        apply_opt_real(stmt.ptr, 2, row.process_noise_vel_std);
        apply_opt_real(stmt.ptr, 3, row.velocity_half_life_s);
        apply_opt_real(stmt.ptr, 4, row.pose_noise_std);
        apply_opt_real(stmt.ptr, 5, row.calib_noise_std);
        apply_opt_real(stmt.ptr, 6, row.outlier_threshold);
        apply_opt_real(stmt.ptr, 7, row.min_inliers_ratio);
        apply_opt_real(stmt.ptr, 8, row.max_innovation_norm);
        apply_opt_real(stmt.ptr, 9, row.init_joint_std);
        apply_opt_real(stmt.ptr, 10, row.init_velocity_std);
        out.push_back(std::move(row));
    }
    return out;
}

// ---------------------------------------------------------------------------

SequenceInfo SessionReader::load_sequence_info(std::string const& sequence_id) {
    Stmt stmt(db_,
              "SELECT time_start_s, time_end_s"
              " FROM pose_observation_sequences WHERE id = ?");
    sqlite3_bind_text(stmt.ptr, 1, sequence_id.c_str(), -1, SQLITE_STATIC);

    if (!stmt.step()) {
        throw std::runtime_error("Sequence not found: " + sequence_id);
    }

    SequenceInfo info;
    info.time_start_s = sqlite3_column_double(stmt.ptr, 0);
    info.time_end_s = sqlite3_column_double(stmt.ptr, 1);
    return info;
}

// ---------------------------------------------------------------------------

bool SessionReader::sequence_tracks_object(std::string const& sequence_id) {
    // A database without detection runs or capture objects has no object sequences.
    sqlite3_stmt* stmt = nullptr;
    char const* sql =
        "SELECT dr.capture_object_id IS NOT NULL"
        " FROM pose_observation_sequences pos"
        " JOIN detection_runs dr ON dr.id = pos.detection_run_id"
        " WHERE pos.id = ?";
    bool object = false;
    if (sqlite3_prepare_v2(db_, sql, -1, &stmt, nullptr) == SQLITE_OK) {
        sqlite3_bind_text(stmt, 1, sequence_id.c_str(), -1, SQLITE_STATIC);
        object = sqlite3_step(stmt) == SQLITE_ROW && sqlite3_column_int(stmt, 0) != 0;
    }
    sqlite3_finalize(stmt);
    return object;
}

SequenceMetadata SessionReader::load_sequence_metadata(std::string const& sequence_id) {
    Stmt stmt(db_,
              "SELECT s.session_id, s.extrinsic_calibration_id, pos.sync_config_id"
              " FROM pose_observation_sequences pos"
              " JOIN captures s ON s.id = pos.shot_id"
              " WHERE pos.id = ?");
    sqlite3_bind_text(stmt.ptr, 1, sequence_id.c_str(), -1, SQLITE_STATIC);

    if (!stmt.step()) {
        throw std::runtime_error("pose_observation_sequence not found: " + sequence_id);
    }

    auto col_str_or_empty = [&](int col) -> std::string {
        auto const* p = reinterpret_cast<char const*>(sqlite3_column_text(stmt.ptr, col));
        return p ? p : std::string{};
    };

    SequenceMetadata meta;
    meta.session_id = col_str_or_empty(0);
    meta.extrinsic_calibration_id = col_str_or_empty(1);
    meta.sync_config_id = col_str_or_empty(2);
    return meta;
}

// ---------------------------------------------------------------------------

std::map<std::string, Camera>
SessionReader::load_cameras_for_sequence(std::string const& sequence_id,
                                         std::optional<std::string> sync_config_override) {
    Stmt stmt(db_,
              "SELECT s.session_id, s.extrinsic_calibration_id, pos.sync_config_id"
              " FROM pose_observation_sequences pos"
              " JOIN captures s ON s.id = pos.shot_id"
              " WHERE pos.id = ?");
    sqlite3_bind_text(stmt.ptr, 1, sequence_id.c_str(), -1, SQLITE_STATIC);

    if (!stmt.step()) {
        throw std::runtime_error("pose_observation_sequence not found: " + sequence_id);
    }

    auto col_str = [&](int col, char const* name) -> std::string {
        auto const* p = reinterpret_cast<char const*>(sqlite3_column_text(stmt.ptr, col));
        if (!p)
            throw std::runtime_error(std::string(name) +
                                     " is not set for sequence: " + sequence_id);
        return p;
    };

    std::string session_id = col_str(0, "session_id");
    std::string extrinsics_id = col_str(1, "extrinsic_calibration_id");
    std::string const sequence_sync_id = col_str(2, "sync_config_id");
    std::string sync_id = sync_config_override.value_or(sequence_sync_id);
    if (sync_id != sequence_sync_id) {
        auto selected = policy_rows(db_, "SELECT shot_id FROM sync_configs WHERE id=?", {sync_id});
        auto sequence_capture = policy_rows(
            db_, "SELECT shot_id FROM pose_observation_sequences WHERE id=?", {sequence_id});
        if (selected.size() != 1 || sequence_capture.size() != 1 ||
            selected[0][0] != sequence_capture[0][0])
            throw ProducerBindingError(
                "Selected timing configuration does not belong to this sequence capture",
                "producer_capture");
        if (SyncConfigRepository(db_).inspect(sync_id).format == SyncFormat::LegacyAnchors)
            throw ProducerBindingError("Legacy timing cannot retime this sequence",
                                       "unsupported_retiming");
    }

    return load_cameras(session_id, extrinsics_id, sync_id, sequence_id);
}

// ---------------------------------------------------------------------------

std::map<std::string, Camera> SessionReader::load_cameras(
    std::string const& session_id, std::string const& extrinsic_calibration_id,
    std::string const& sync_config_id, std::optional<std::string> sequence_id) {
    SyncConfigRepository repository(db_, &sync_metrics_);
    auto summary = repository.inspect(sync_config_id);
    bool recording_format = summary.format == SyncFormat::PolicyRecordingMap;
    SyncConfig timing = recording_format ? SyncConfig(repository.load_recording(sync_config_id))
                                         : repository.load(sync_config_id);
    auto policy = std::get_if<PolicyConfig>(&timing);
    auto recording = std::get_if<RecordingPolicyConfig>(&timing);
    auto legacy = std::get_if<LegacyConfig>(&timing);
    auto policy_map = policy      ? policy->value().clock
                      : recording ? recording->value().child_clock
                                  : std::shared_ptr<TimeMap const>{};
    // Step 1: Fetch camera rows from capture_videos for the capture referenced by sync_config.
    // Intrinsics are now per capture_video (v11+); mode/dimensions come from camera_modes.
    // Uses sync_config_id to identify the capture so the right mode/intrinsics are loaded.
    std::string camera_sql =
        "SELECT ci.id, ci.label,"
        "       ic.fx, ic.fy, ic.cx, ic.cy, ic.dist_coeffs, ic.distortion_model,"
        // The calibration's own image size, which fx/cx apply to, wins over the
        // camera mode's declared size (a mode entered with a wrong width would
        // otherwise mis-scale everything that maps native pixels, such as masks).
        "       COALESCE(ic.image_width, cm.width_px, 0),"
        "       COALESCE(ic.image_height, cm.height_px, 0), ic.matrix_original"
        " FROM capture_videos sv"
        " JOIN captures sh ON sh.id = sv.shot_id"
        " JOIN sync_configs scfg ON scfg.shot_id = sh.id"
        " JOIN camera_instances ci ON ci.id = sv.camera_instance_id"
        " LEFT JOIN intrinsics_calibrations ic ON ic.id = sv.intrinsics_calibration_id"
        " LEFT JOIN camera_modes cm ON cm.id = sv.camera_mode_id"
        " WHERE scfg.id = ?"
        " ORDER BY ci.label ASC";
    if (recording_format) {
        auto where = camera_sql.find(" WHERE scfg.id = ?");
        camera_sql.insert(where,
                          " JOIN sync_map_videos selected ON selected.sync_config_id=scfg.id AND "
                          "selected.shot_video_id=sv.id");
    }
    if (sequence_id) {
        camera_sql.insert(camera_sql.find(" ORDER BY"),
                          " AND EXISTS (SELECT 1 FROM pose_observations po"
                          " WHERE po.sequence_id = ? AND po.camera_instance_id = ci.id)");
    }
    Stmt cam_stmt(db_, camera_sql.c_str());
    sqlite3_bind_text(cam_stmt.ptr, 1, sync_config_id.c_str(), -1, SQLITE_STATIC);
    if (sequence_id)
        sqlite3_bind_text(cam_stmt.ptr, 2, sequence_id->c_str(), -1, SQLITE_STATIC);

    // Collect camera rows first so we can iterate with sequential IDs
    struct CamRow {
        std::string instance_id;
        std::string label;
        double fx, fy, cx, cy;
        std::vector<double> dist_coeffs;
        Intrinsics::DistortionModel dist_model;
        int width, height;
        std::optional<Eigen::Matrix3d> K_original;  // from matrix_original blob; nullopt if absent
    };
    std::vector<CamRow> rows;

    auto require_text = [&](sqlite3_stmt* s, int col, char const* name) -> std::string {
        auto const* p = reinterpret_cast<char const*>(sqlite3_column_text(s, col));
        if (!p)
            throw std::runtime_error(std::string("NULL value for required column: ") + name);
        return p;
    };

    while (cam_stmt.step()) {
        CamRow row;
        row.instance_id = require_text(cam_stmt.ptr, 0, "camera_instances.id");
        row.label = require_text(cam_stmt.ptr, 1, "camera_instances.label");
        row.fx = sqlite3_column_double(cam_stmt.ptr, 2);
        row.fy = sqlite3_column_double(cam_stmt.ptr, 3);
        row.cx = sqlite3_column_double(cam_stmt.ptr, 4);
        row.cy = sqlite3_column_double(cam_stmt.ptr, 5);

        // dist_coeffs blob (nullable)
        if (sqlite3_column_type(cam_stmt.ptr, 6) != SQLITE_NULL) {
            void const* blob = sqlite3_column_blob(cam_stmt.ptr, 6);
            int nbytes = sqlite3_column_bytes(cam_stmt.ptr, 6);
            row.dist_coeffs = db::decode_float64_blob(blob, nbytes);
        }

        std::string dist_model_str;
        if (sqlite3_column_type(cam_stmt.ptr, 7) != SQLITE_NULL) {
            dist_model_str = reinterpret_cast<char const*>(sqlite3_column_text(cam_stmt.ptr, 7));
        }
        row.dist_model = (dist_model_str == "fisheye") ? Intrinsics::DistortionModel::Fisheye
                                                       : Intrinsics::DistortionModel::BrownConrady;

        row.width = sqlite3_column_int(cam_stmt.ptr, 8);
        row.height = sqlite3_column_int(cam_stmt.ptr, 9);

        // matrix_original blob (nullable) â€” 9 float64 values, row-major
        if (sqlite3_column_type(cam_stmt.ptr, 10) != SQLITE_NULL) {
            void const* blob = sqlite3_column_blob(cam_stmt.ptr, 10);
            int nbytes = sqlite3_column_bytes(cam_stmt.ptr, 10);
            auto vals = db::decode_float64_blob(blob, nbytes);
            if (vals.size() == 9) {
                Eigen::Matrix3d K;
                for (int r = 0; r < 3; ++r)
                    for (int c = 0; c < 3; ++c)
                        K(r, c) = vals[static_cast<size_t>(r * 3 + c)];
                row.K_original = K;
            }
        }

        if (!recording_format || std::none_of(rows.begin(), rows.end(), [&](auto const& r) {
                return r.instance_id == row.instance_id;
            }))
            rows.push_back(std::move(row));
    }

    if (rows.empty()) {
        if (sequence_id)
            throw std::runtime_error("No contributing cameras found for sequence: " + *sequence_id);
        throw std::runtime_error("No cameras found for session: " + session_id);
    }

    // Prepare extrinsics and sync queries for per-camera lookup
    Stmt ext_stmt(db_,
                  "SELECT R, t FROM extrinsic_entries"
                  " WHERE extrinsic_calibration_id = ? AND camera_instance_id = ?");

    std::map<std::string, Camera> result;
    int camera_id = 0;

    for (auto const& row : rows) {
        // Step 2: Fetch extrinsics for this camera
        ext_stmt.reset();
        sqlite3_bind_text(ext_stmt.ptr, 1, extrinsic_calibration_id.c_str(), -1, SQLITE_STATIC);
        sqlite3_bind_text(ext_stmt.ptr, 2, row.instance_id.c_str(), -1, SQLITE_STATIC);

        if (!ext_stmt.step()) {
            throw std::runtime_error("No extrinsic entry for camera '" + row.label +
                                     "' in calibration '" + extrinsic_calibration_id + "'");
        }

        void const* R_blob = sqlite3_column_blob(ext_stmt.ptr, 0);
        int R_bytes = sqlite3_column_bytes(ext_stmt.ptr, 0);
        void const* t_blob = sqlite3_column_blob(ext_stmt.ptr, 1);
        int t_bytes = sqlite3_column_bytes(ext_stmt.ptr, 1);

        Eigen::Matrix3d R_matrix = db::decode_rotation_matrix(R_blob, R_bytes);
        Eigen::Vector3d tvec = db::decode_translation(t_blob, t_bytes);

        // Same convention as camera_loader.cpp:
        //   point_cam = R * point_world + t  â†’  camera_position = -R^T * t
        Eigen::Vector3d camera_position = -R_matrix.transpose() * tvec;
        Eigen::Quaterniond orientation(R_matrix);

        Intrinsics intrinsics{row.fx,    row.fy,     row.cx,         row.cy,
                              row.width, row.height, row.dist_model, row.dist_coeffs};
        Extrinsics extrinsics{camera_position, orientation};

        Camera cam(camera_id++, row.label, intrinsics, extrinsics);
        if (row.K_original.has_value()) {
            cam.set_K_original(row.K_original.value());
        }

        std::vector<SyncPoint> sync_pts;
        double actual_fps = 0.;
        if (legacy)
            for (auto const& anchor : legacy->value().anchors)
                if (anchor.camera_id == row.instance_id) {
                    sync_pts.push_back(anchor.point);
                    actual_fps = anchor.fps;
                }
        if (!sync_pts.empty()) {
            cam.set_fps(actual_fps);
            cam.set_sync_points(sync_pts);
        }

        if (recording) {
            for (auto const& selected : recording->value().selections)
                if (selected->camera_id == row.instance_id)
                    cam.set_recording_time_map(policy_map, selected);
        }
        if (policy_map && !cam.has_recording_timing()) {
            std::vector<std::string> videos;
            for (auto const& item : policy_map->videos())
                if (item.camera_id == std::optional<std::string>(row.instance_id))
                    videos.push_back(item.video_id);
            if (videos.size() != 1)
                throw std::runtime_error(
                    "Policy camera requires exactly one chapter-specific video outcome");
            cam.set_time_map(policy_map, videos.front());
        }
        result.emplace(row.label, std::move(cam));
    }

    return result;
}

// ---------------------------------------------------------------------------

std::unordered_map<int, std::string>
SessionReader::load_camera_shot_video_ids(std::string const& sync_config_id,
                                          std::optional<std::string> sequence_id) {
    if (SyncConfigRepository(db_).inspect(sync_config_id).format == SyncFormat::PolicyRecordingMap)
        throw UnsupportedSyncFormat(sync_config_id, "policy-recording-map-v1",
                                    "chapter-specific file mapping", "Segmentation mask lookup");
    // Same camera set and ORDER BY ci.label ASC / sequential-assignment
    // convention as load_cameras() -- see that function's own query -- so a
    // camera_id here matches the same physical camera as the identical
    // camera_id in a Camera map built from this sync_config_id.
    std::string sql =
        "SELECT sv.id"
        " FROM capture_videos sv"
        " JOIN captures sh ON sh.id = sv.shot_id"
        " JOIN sync_configs scfg ON scfg.shot_id = sh.id"
        " JOIN camera_instances ci ON ci.id = sv.camera_instance_id"
        " WHERE scfg.id = ?";
    if (sequence_id)
        sql +=
            " AND EXISTS (SELECT 1 FROM pose_observations po"
            " WHERE po.sequence_id = ? AND po.camera_instance_id = ci.id)";
    sql += " ORDER BY ci.label ASC";
    Stmt stmt(db_, sql.c_str());
    sqlite3_bind_text(stmt.ptr, 1, sync_config_id.c_str(), -1, SQLITE_STATIC);
    if (sequence_id)
        sqlite3_bind_text(stmt.ptr, 2, sequence_id->c_str(), -1, SQLITE_STATIC);

    std::unordered_map<int, std::string> result;
    int camera_id = 0;
    while (stmt.step()) {
        auto const* p = reinterpret_cast<char const*>(sqlite3_column_text(stmt.ptr, 0));
        result[camera_id++] = p ? std::string(p) : std::string();
    }
    return result;
}

std::optional<int> SessionReader::newest_closed_seg_revision(std::string const& seg_run_id) {
    Stmt stmt(db_,
              "SELECT MAX(revision) FROM seg_mask_revisions"
              " WHERE seg_quality_run_id = ? AND closed_at IS NOT NULL");
    sqlite3_bind_text(stmt.ptr, 1, seg_run_id.c_str(), -1, SQLITE_STATIC);
    if (!stmt.step() || sqlite3_column_type(stmt.ptr, 0) == SQLITE_NULL)
        return std::nullopt;
    return sqlite3_column_int(stmt.ptr, 0);
}

std::optional<std::string> SessionReader::load_seg_mask_blob(std::string const& seg_run_id,
                                                             std::string const& shot_video_id,
                                                             int frame_idx, int revision) {
    Stmt stmt(db_,
              "SELECT mask_blob FROM seg_masks"
              " WHERE seg_quality_run_id = ? AND shot_video_id = ? AND frame_idx = ?"
              "   AND revision <= ? ORDER BY revision DESC LIMIT 1");
    sqlite3_bind_text(stmt.ptr, 1, seg_run_id.c_str(), -1, SQLITE_STATIC);
    sqlite3_bind_text(stmt.ptr, 2, shot_video_id.c_str(), -1, SQLITE_STATIC);
    sqlite3_bind_int(stmt.ptr, 3, frame_idx);
    sqlite3_bind_int(stmt.ptr, 4, revision);
    if (!stmt.step())
        return std::nullopt;
    void const* blob = sqlite3_column_blob(stmt.ptr, 0);
    int const nbytes = sqlite3_column_bytes(stmt.ptr, 0);
    if (blob == nullptr || nbytes <= 0)
        return std::nullopt;
    return std::string(reinterpret_cast<char const*>(blob), static_cast<size_t>(nbytes));
}

// ---------------------------------------------------------------------------

ObservationSet
SessionReader::read_observations_impl(ObservationQuery const& query, SyncJobContext const* job,
                                      std::map<std::string, Camera> const& cameras,
                                      Skeleton const& skeleton, LabelledReadOptions const& options,
                                      TimingReportData& report, std::size_t sample_limit) {
    auto const& sequence_id = query.sequence_id;
    ReaderTiming resolve_time(query, job, report, sample_limit);
    auto inst_to_cam = load_instance_camera_map(sequence_id, cameras, job);
    auto const& [min_confidence, use_relative_obs, relative_min_conf, pose_noise_std,
                 cross_pair_max_px, cross_pair_max_n, edited_kp_noise_std,
                 confidence_threshold_marker_names, confidence_threshold_override,
                 hand_wrist_min_confidence, row_overrides, keypoint_noise, calib_noise_std] =
        options;
    if (query.source != ObservationSource::Labelled && query.source != ObservationSource::Body)
        throw std::invalid_argument("Invalid source or person selection for this reader");
    int const person_id = resolve_observation_person(query);
    double const window_start_s = query.shared_window ? query.shared_window->start_s
                                                      : -std::numeric_limits<double>::infinity();
    double const window_end_s =
        query.shared_window ? query.shared_window->end_s : std::numeric_limits<double>::infinity();
    bool const windowed = std::isfinite(window_start_s) || std::isfinite(window_end_s);
    std::unordered_set<std::string> confidence_override_set(
        confidence_threshold_marker_names.begin(), confidence_threshold_marker_names.end());
    // Step 0: Read pixels_are_undistorted flag for this sequence
    bool pixels_are_undistorted = load_pixels_are_undistorted(sequence_id);

    // Step 1: Build instance_id â†’ Camera const* map.
    bool const policy_timing = job != nullptr;

    // Step 2: Build COCO keypoint ID â†’ skeleton marker index map (the implied COCO-133 layout).
    std::unordered_map<int, int> coco_to_marker_idx;
    auto const& markers = skeleton.markers();
    for (size_t i = 0; i < markers.size(); ++i) {
        if (markers[i].coco_id.has_value()) {
            coco_to_marker_idx[markers[i].coco_id.value()] = static_cast<int>(i);
        }
    }

    // Step 2.0: Each marker's entry in the keypoint noise table, by its landmark.
    std::vector<KeypointNoiseModel::Keypoint const*> marker_noise(markers.size(), nullptr);
    if (keypoint_noise != nullptr)
        for (size_t i = 0; i < markers.size(); ++i)
            marker_noise[i] = keypoint_noise->find(markers[i].landmark);
    // Position noise of an observation built below, as Observation::measurement_noise_std()
    // will give it; for the pair differences of table keypoints.
    auto const position_sigma = [&](Observation const& o) {
        return o.measurement_noise_std(pose_noise_std, calib_noise_std);
    };
    auto const uses_table = [&](Observation const& o) {
        return marker_noise[static_cast<size_t>(o.marker_id)] != nullptr && !o.force_inlier;
    };
    // Noise of a pair difference: the default formula unless a table keypoint takes part.
    auto const pair_noise_override = [&](Observation const& a, Observation const& b) {
        double const conf = std::min(a.confidence, b.confidence);
        if (!uses_table(a) && !uses_table(b))
            return pose_noise_std * std::sqrt(2.0) * a.crop_scale;
        return pair_diff_sigma_px(position_sigma(a), position_sigma(b), a.crop_scale,
                                  pose_noise_std, calib_noise_std) *
               std::max(conf, 0.1);
    };

    // Step 2.1: Bind the slots of each keypoint blob to skeleton markers.
    //
    // A sequence's blobs come from up to three observation sources, the "layers" of the merged
    // array: the primary row ('body' for a person, 'markers' for an object) and the refined hand
    // rows ('hand_l', 'hand_r'). Each layer that has pose_sequence_keypoints rows binds a slot to
    // the marker whose Marker::landmark equals the row's name. A layer without rows has the implied
    // COCO-133 layout (every sequence finalised before manifests were written for all sequences):
    // slot k of the primary row is COCO index k, slot k of a hand row is 91 + k / 112 + k. The two
    // never mix within a layer, so a slot that no marker claims stays unbound instead of falling
    // through to whatever COCO marker has the same index.
    enum Layer : int {
        kPrimaryLayer = 0,
        kHandLeftLayer = 1,
        kHandRightLayer = 2,
        kLayerCount = 3
    };
    struct LayerBinding {
        bool has_manifest = false;
        int width = 0;  // max(keypoint_idx) + 1 of the manifest rows
        std::unordered_map<int, int> slot_to_marker;
        std::set<std::string> models;  // the manifest rows' source column
    };
    std::array<LayerBinding, kLayerCount> bindings;
    // hand21 -> COCO-133 index offsets. Canonical source of truth is posetrak.detection.pose_models
    // (COCO133_HAND_BASE, HAND21_NAMES); Python and C++ don't share a header, so this is duplicated
    // (see also posetrak/db/observation_merge.py).
    constexpr int kHandBaseIdxLeft = 91;
    constexpr int kHandBaseIdxRight = 112;
    constexpr int kHandNKp = 21;
    // Full COCO-133 layout width: the size of a primary row that is absent from a (camera, frame)
    // group of a sequence without a primary manifest.
    constexpr int kFullBodyNKp = 133;
    // Width of a SOMA-77 primary row, which the hand rows are appended to.
    constexpr int kSomaNKp = 77;
    // Slots of the body wrists in a SOMA-77 primary row (LeftHand, RightHand) and in a
    // COCO-numbered one.
    constexpr int kSomaLeftWrist = 14, kSomaRightWrist = 42;
    constexpr int kCocoLeftWrist = 9, kCocoRightWrist = 10;
    // Two hand roots of one camera frame closer than this mean a hand crop locked onto the other
    // hand (overlapping hands give roots a few pixels apart). Neither row can be told to be the
    // right one, so both are ignored.
    constexpr double kHandRootCollapsePx = 8.0;
    // Finger slots of a SOMA-77 primary row (LeftHandThumb1..LeftHandPinkyEnd and the right
    // hand's), which the body model reports from the body crop. Those at a hand21 point (all but
    // the palm bases Index1, Middle1, Ring1, Pinky1) give way to a hand row of the same side where
    // one is applied; elsewhere (no hand row, or one ignored by a gate) they stand in for it. Hand
    // crops of overlapping hands collapse onto one hand, while the body model keeps the two hands
    // apart (wrist 3-4 cm from its dot against 8-11 cm).
    constexpr int kSomaLeftFingersBegin = 15, kSomaRightFingersBegin = 43, kSomaFingersN = 24;
    auto coco_base = [&](int layer) {
        return layer == kHandLeftLayer    ? kHandBaseIdxLeft
               : layer == kHandRightLayer ? kHandBaseIdxRight
                                          : 0;
    };
    {
        std::unordered_map<std::string, int> landmark_to_marker_idx;
        for (size_t i = 0; i < markers.size(); ++i) {
            if (!markers[i].landmark.empty()) {
                landmark_to_marker_idx[markers[i].landmark] = static_cast<int>(i);
            }
        }
        // A database from before obs_source existed has the manifest of the primary row only.
        sqlite3_stmt* manifest_raw = nullptr;
        if (sqlite3_prepare_v2(db_,
                               "SELECT obs_source, keypoint_idx, name, source FROM"
                               " pose_sequence_keypoints WHERE sequence_id = ?",
                               -1, &manifest_raw, nullptr) != SQLITE_OK) {
            manifest_raw = nullptr;
            if (sqlite3_prepare_v2(db_,
                                   "SELECT 'body', keypoint_idx, name, source FROM"
                                   " pose_sequence_keypoints WHERE sequence_id = ?",
                                   -1, &manifest_raw, nullptr) != SQLITE_OK) {
                manifest_raw = nullptr;  // no manifest table at all
            }
        }
        if (manifest_raw != nullptr) {
            sqlite3_bind_text(manifest_raw, 1, sequence_id.c_str(), -1, SQLITE_STATIC);
            auto text = [&](int col) {
                auto const* t = sqlite3_column_text(manifest_raw, col);
                return t != nullptr ? std::string(reinterpret_cast<char const*>(t)) : std::string();
            };
            while (sqlite3_step(manifest_raw) == SQLITE_ROW) {
                std::string const obs_source = text(0);
                if (obs_source == "kp_candidates")
                    continue;  // names the candidate blobs, which load_keypoint_candidates() reads
                int const layer = obs_source == "hand_l"   ? kHandLeftLayer
                                  : obs_source == "hand_r" ? kHandRightLayer
                                                           : kPrimaryLayer;
                int const keypoint_idx = sqlite3_column_int(manifest_raw, 1);
                std::string const name = text(2);
                std::string const model = text(3);
                auto& binding = bindings[layer];
                binding.has_manifest = true;
                binding.width = std::max(binding.width, keypoint_idx + 1);
                binding.models.insert(model);
                // The landmark is "<model>:<keypoint>"; a name without a model prefix (sequences
                // extracted before landmarks were model-qualified) also matches the qualified one.
                auto it = landmark_to_marker_idx.find(name);
                if (it == landmark_to_marker_idx.end() && name.find(':') == std::string::npos &&
                    !model.empty()) {
                    it = landmark_to_marker_idx.find(model + ":" + name);
                }
                if (it != landmark_to_marker_idx.end()) {
                    binding.slot_to_marker[keypoint_idx] = it->second;
                    continue;
                }
                // A COCO-133 or hand21 slot is also the COCO marker of that index, which keeps a
                // skeleton that only carries openpose_keypoint markers bound.
                bool const coco_model = (layer == kPrimaryLayer && model == "coco133") ||
                                        (layer != kPrimaryLayer && model == "hand21");
                if (coco_model) {
                    auto coco_it = coco_to_marker_idx.find(coco_base(layer) + keypoint_idx);
                    if (coco_it != coco_to_marker_idx.end())
                        binding.slot_to_marker[keypoint_idx] = coco_it->second;
                }
            }
            sqlite3_finalize(manifest_raw);
        }
    }
    // Per-frame kp_blob width of a manifest-bound primary row -- the count of manifest rows, i.e.
    // max(keypoint_idx)+1, not slot_to_marker.size() (which only counts slots a marker claims; a
    // partial-subset skeleton would otherwise understate the real blob width). 0 for a sequence
    // whose primary row has no manifest.
    int const manifest_width = bindings[kPrimaryLayer].width;
    int bound_manifest_slots = 0;
    bool any_manifest = false;
    std::set<std::string> manifest_models;
    for (auto const& b : bindings) {
        any_manifest = any_manifest || b.has_manifest;
        bound_manifest_slots += static_cast<int>(b.slot_to_marker.size());
        manifest_models.insert(b.models.begin(), b.models.end());
    }
    if (any_manifest && bound_manifest_slots == 0) {
        std::string models;
        for (auto const& m : manifest_models)
            models += (models.empty() ? "" : ", ") + m;
        throw std::runtime_error(
            "The skeleton has no marker bound to the keypoints of sequence '" + sequence_id +
            "' (pose model: " + models +
            "). Add that pose model's markers to the skeleton ('posetrak skeleton compose --base "
            "SKELETON --marker-set MODEL') or track the sequence with a skeleton that has them.");
    }

    // Resolves slot k of a layer's blob to a skeleton marker index.
    auto resolve_marker_idx = [&](int layer, int k) -> std::optional<int> {
        auto const& binding = bindings[layer];
        if (binding.has_manifest) {
            if (auto it = binding.slot_to_marker.find(k); it != binding.slot_to_marker.end())
                return it->second;
            return std::nullopt;
        }
        if (auto it = coco_to_marker_idx.find(coco_base(layer) + k); it != coco_to_marker_idx.end())
            return it->second;
        return std::nullopt;
    };

    // Step 2.6: Build marker parent map (hierarchical RELATIVE pairs, Phase 3) and
    // all-pairs distance matrix (spatial cross-pairs, Phase 4).
    // For each marker, find the nearest ancestor joint with a marker this sequence can feed: a
    // skeleton can carry the marker sets of several pose models on the same joints, and a pair
    // against a marker without a keypoint is never observed.
    std::unordered_set<int> fed_markers;
    for (auto const& b : bindings)
        for (auto const& [slot, marker_idx] : b.slot_to_marker)
            fed_markers.insert(marker_idx);
    if (!bindings[kPrimaryLayer].has_manifest)
        for (auto const& [coco_id, marker_idx] : coco_to_marker_idx)
            fed_markers.insert(marker_idx);
    std::unordered_map<int, int> marker_parent_map;  // marker_id â†’ parent_marker_id (-1 = none)
    // marker_dist_matrix[a][b] = joint-hop distance between marker a and marker b.
    std::vector<std::vector<int>> marker_dist_matrix;
    if (use_relative_obs || cross_pair_max_px > 0.0) {
        auto const& joints = skeleton.joints();
        // joint_index â†’ first marker_idx attached to it
        std::unordered_map<uint32_t, int> joint_to_first_marker;
        for (int i = 0; i < static_cast<int>(markers.size()); ++i) {
            if (fed_markers.count(i) == 0)
                continue;
            auto key = markers[static_cast<size_t>(i)].joint_index;
            if (joint_to_first_marker.find(key) == joint_to_first_marker.end())
                joint_to_first_marker[key] = i;
        }
        for (int i = 0; i < static_cast<int>(markers.size()); ++i) {
            int parent_marker = -1;
            auto opt_parent = joints[markers[static_cast<size_t>(i)].joint_index].parent_index;
            while (opt_parent.has_value()) {
                auto it = joint_to_first_marker.find(*opt_parent);
                if (it != joint_to_first_marker.end()) {
                    parent_marker = it->second;
                    break;
                }
                opt_parent = joints[*opt_parent].parent_index;
            }
            marker_parent_map[i] = parent_marker;
        }

        // Build all-pairs joint-hop distance matrix for spatial cross-pair selection.
        if (cross_pair_max_px > 0.0) {
            int const n_joints = static_cast<int>(joints.size());
            int const n_markers_i = static_cast<int>(markers.size());
            constexpr int INF = std::numeric_limits<int>::max();

            std::vector<std::vector<int>> adj(n_joints);
            for (int j = 0; j < n_joints; ++j) {
                if (joints[j].parent_index.has_value()) {
                    int p = static_cast<int>(*joints[j].parent_index);
                    adj[j].push_back(p);
                    adj[p].push_back(j);
                }
            }

            std::vector<std::vector<int>> joint_dist(n_joints, std::vector<int>(n_joints, INF));
            for (int src = 0; src < n_joints; ++src) {
                joint_dist[src][src] = 0;
                std::queue<int> q;
                q.push(src);
                while (!q.empty()) {
                    int cur = q.front();
                    q.pop();
                    for (int nb : adj[cur]) {
                        if (joint_dist[src][nb] == INF) {
                            joint_dist[src][nb] = joint_dist[src][cur] + 1;
                            q.push(nb);
                        }
                    }
                }
            }

            marker_dist_matrix.assign(n_markers_i, std::vector<int>(n_markers_i, INF));
            for (int a = 0; a < n_markers_i; ++a) {
                int ja = static_cast<int>(markers[a].joint_index);
                for (int b = 0; b < n_markers_i; ++b) {
                    int jb = static_cast<int>(markers[b].joint_index);
                    marker_dist_matrix[a][b] = joint_dist[ja][jb];
                }
            }
        }
    }

    // Step 2.5: Load all edits for this sequence upfront.
    // If pose_observation_edits does not exist (older DB schema), gracefully skip.
    struct FrameEdit {
        std::vector<uint8_t> kp_blob;
        std::vector<uint8_t> mask;
    };
    std::unordered_map<std::string, std::unordered_map<int, FrameEdit>> edits;
    {
        sqlite3_stmt* edit_raw = nullptr;
        int rc = sqlite3_prepare_v2(db_,
                                    "SELECT camera_instance_id, video_frame, kp_blob, kp_mask"
                                    " FROM pose_observation_edits WHERE sequence_id = ?",
                                    -1, &edit_raw, nullptr);
        if (rc == SQLITE_OK) {
            sqlite3_bind_text(edit_raw, 1, sequence_id.c_str(), -1, SQLITE_STATIC);
            while (sqlite3_step(edit_raw) == SQLITE_ROW) {
                std::string inst = reinterpret_cast<char const*>(sqlite3_column_text(edit_raw, 0));
                int frame = sqlite3_column_int(edit_raw, 1);
                auto const* kb = static_cast<uint8_t const*>(sqlite3_column_blob(edit_raw, 2));
                int kb_n = sqlite3_column_bytes(edit_raw, 2);
                auto const* mb = static_cast<uint8_t const*>(sqlite3_column_blob(edit_raw, 3));
                int mb_n = sqlite3_column_bytes(edit_raw, 3);
                FrameEdit fe;
                fe.kp_blob.assign(kb, kb + kb_n);
                fe.mask.assign(mb, mb + mb_n);
                edits[inst][frame] = std::move(fe);
            }
            sqlite3_finalize(edit_raw);
        }
        // rc != SQLITE_OK means table absent â€” edits stays empty, silently skipped
    }

    // Step 3: Fetch all observations for this sequence and person, one row per
    // (camera, frame, source) -- Phase 2 of hand-detection refinement lets a
    // (camera, frame) pair have multiple source rows ('body' plus refined
    // 'hand_l'/'hand_r' passes) instead of one shared row.
    //
    // Excludes source='dots' explicitly rather than relying on those rows
    // using a person_id that never matches: dots rows are anonymous,
    // scene-wide detections (load_unlabeled_candidates() is the reader for
    // them), not a labeled marker/keypoint layout decode_keypoints() can
    // parse -- a dots row sharing this query's person_id would otherwise get
    // pulled into a group here and fail to decode as float32[N,3].
    // A bounded window keeps only the rows inside it; an unbounded side is not compared.
    Stmt obs_stmt(db_,
                  "SELECT po.camera_instance_id, po.video_frame, po.source, po.timestamp_s,"
                  " po.kp_blob, COALESCE(po.noise_scale, 1.0) AS crop_scale"
                  " FROM pose_observations po"
                  " WHERE po.sequence_id = ? AND po.person_id = ? AND po.source NOT IN ('dots', "
                  "'kp_candidates') AND (? OR po.source = 'body')"
                  " AND (? OR po.timestamp_s >= ?) AND (? OR po.timestamp_s < ?)"
                  " ORDER BY po.camera_instance_id, po.video_frame");
    sqlite3_bind_text(obs_stmt.ptr, 1, sequence_id.c_str(), -1, SQLITE_STATIC);
    sqlite3_bind_int(obs_stmt.ptr, 2, person_id);
    sqlite3_bind_int(obs_stmt.ptr, 3, query.source == ObservationSource::Labelled);
    sqlite3_bind_int(obs_stmt.ptr, 4, (policy_timing || !std::isfinite(window_start_s)) ? 1 : 0);
    sqlite3_bind_double(obs_stmt.ptr, 5, std::isfinite(window_start_s) ? window_start_s : 0.0);
    sqlite3_bind_int(obs_stmt.ptr, 6, (policy_timing || !std::isfinite(window_end_s)) ? 1 : 0);
    sqlite3_bind_double(obs_stmt.ptr, 7, std::isfinite(window_end_s) ? window_end_s : 0.0);

    // Takes a *base* source name (any ".refined" suffix already stripped by
    // split_source below) -- 'hand_l' and 'hand_l.refined' both resolve here
    // via the same base name.
    auto hand_layer = [&](std::string const& base_source) -> int {
        if (base_source == "hand_l")
            return kHandLeftLayer;
        if (base_source == "hand_r")
            return kHandRightLayer;
        return -1;
    };

    // Idea 3 (automated post-edit redetection): a source '<base>.refined'
    // overrides its plain '<base>' counterpart for the same slots. This
    // rule is generic (no hand-specific knowledge) -- see
    // posetrak/db/observation_merge.py's Python mirror and the design doc's
    // "Source tiering" section.
    constexpr char const kRefinedSuffix[] = ".refined";
    constexpr size_t kRefinedSuffixLen = sizeof(kRefinedSuffix) - 1;
    auto split_source = [](std::string const& source) -> std::pair<std::string, bool> {
        if (source.size() > kRefinedSuffixLen &&
            source.compare(source.size() - kRefinedSuffixLen, kRefinedSuffixLen, kRefinedSuffix) ==
                0) {
            return {source.substr(0, source.size() - kRefinedSuffixLen), true};
        }
        return {source, false};
    };

    struct SourceRow {
        std::string source;
        double timestamp_s;
        std::vector<db::Keypoint> kps;
        double crop_scale;
    };

    // Accumulate observations per instance_id
    std::unordered_map<std::string, std::vector<Observation>> seq_observations;
    int rows_total = 0;
    int rows_skipped_camera = 0;
    int rows_skipped_confidence = 0;
    int rows_skipped_coco = 0;
    // (camera name, hand layer) -> hand rows read, and of those ignored by the wrist gate.
    std::map<std::pair<std::string, int>, std::pair<int, int>> hand_row_counts;
    // camera name -> frames whose hand rows were ignored because the two roots coincide.
    std::map<std::string, int> collapsed_counts;

    // Processes one buffered (camera, frame) group: merges its source rows
    // into one dense array ('body' as the base layer, hand_l/hand_r
    // overlaying their own index range), applies edits to the merged array
    // (so the edit blob's width always matches, regardless of which sources
    // are present), then builds Observations with per-index crop_scale.
    std::string group_inst_id;
    int group_frame = std::numeric_limits<int>::min();
    std::vector<SourceRow> group_rows;

    auto flush_group = [&]() {
        if (group_rows.empty())
            return;
        ++rows_total;

        auto cam_it = inst_to_cam.find(group_inst_id);
        if (cam_it == inst_to_cam.end()) {
            ++rows_skipped_camera;
            group_rows.clear();
            return;
        }
        Camera const* camera = cam_it->second;

        // The group's base/primary row is whichever row's source is *not* a
        // recognized overlay (hand_l/hand_r or their .refined variants) --
        // rather than hardcoding the literal name 'body'. A person group's
        // base row is always named 'body'; a marker-based-mocap object
        // sequence's is always 'markers' and
        // never carries hand overlays at all -- in both cases there is at
        // most one non-overlay row per group, so this is unambiguous and,
        // for today's person-only data, behaves identically to the literal
        // 'body' check it replaces. observation_merge.py has the Python-side
        // equivalent.
        SourceRow const* body_row = nullptr;
        for (auto const& r : group_rows) {
            auto [row_base_source, row_is_refined] = split_source(r.source);
            (void)row_is_refined;
            if (hand_layer(row_base_source) < 0) {
                body_row = &r;
                break;
            }
        }
        // No base/primary row for this group: happens whenever body/marker
        // detection drops a frame that either a refined pass still covers
        // (a person's hand track surviving on its own persisted crop) or a
        // manual edit still covers (an object's ObjectCropGridWidget can
        // place/correct a corner on a frame_step-skipped frame the marker
        // detector never wrote a row for at all -- update_single_keypoint_edit
        // explicitly supports this "ghost frame" case). Build a full-width,
        // all-absent (confidence 0) placeholder rather than copying whichever
        // row happens to be present -- that row would otherwise silently
        // truncate 'merged' to its own (narrower) width, corrupting both the
        // hand-overlay indices below (which assume the full COCO-133 layout)
        // and the edit-blob width check in apply_keypoint_edits (whose blob
        // width always matches the *sequence's* full layout, COCO-133 for a
        // person or the manifest width for an object -- never a single row's
        // width). manifest_width (0 for every existing person sequence) is
        // exactly that per-sequence full layout width when this is an object
        // sequence; kFullBodyNKp remains the fallback for a person sequence.
        std::vector<db::Keypoint> merged;
        double base_crop_scale;
        double base_timestamp_s;
        if (body_row != nullptr) {
            merged = body_row->kps;
            base_crop_scale = body_row->crop_scale;
            base_timestamp_s = body_row->timestamp_s;
        } else {
            merged.assign(manifest_width > 0 ? manifest_width : kFullBodyNKp, db::Keypoint{});
            base_crop_scale = group_rows.front().crop_scale;
            base_timestamp_s = group_rows.front().timestamp_s;
        }
        auto mapped_time = resolve_time(*camera, group_frame, base_timestamp_s);
        if (!mapped_time) {
            group_rows.clear();
            return;
        }
        base_timestamp_s = *mapped_time;
        auto const timing_support_kind = resolve_time.last_support_kind();
        // The windowed choice of keypoint candidates replaces the stored keypoints by its picks.
        if (row_overrides != nullptr) {
            if (auto cam_rows = row_overrides->rows.find(group_inst_id);
                cam_rows != row_overrides->rows.end()) {
                if (auto frame_row = cam_rows->second.find(group_frame);
                    frame_row != cam_rows->second.end()) {
                    for (size_t k = 0; k < merged.size() && k < frame_row->second.size(); ++k)
                        merged[k] = frame_row->second[k];
                }
            }
        }
        std::vector<double> merged_crop_scale(merged.size(), base_crop_scale);
        // Marker bound to each slot of the merged array; the primary row's slots first, the slots
        // a hand row overwrites rebound through that row's own layer.
        std::vector<std::optional<int>> slot_marker(merged.size());
        for (size_t k = 0; k < merged.size(); ++k)
            slot_marker[k] = resolve_marker_idx(kPrimaryLayer, static_cast<int>(k));
        // A COCO-133-wide primary row contains the hand slots, which the hand rows overwrite
        // (91 and 112). A narrower one (SOMA-77) has none: the hand rows are appended after it,
        // the left hand and then the right hand, and the array grows only when a hand row is
        // present.
        int const primary_width = static_cast<int>(merged.size());
        FrameEdit const* active_edit = nullptr;
        if (auto inst_it = edits.find(group_inst_id); inst_it != edits.end()) {
            if (auto frame_it = inst_it->second.find(group_frame);
                frame_it != inst_it->second.end())
                active_edit = &frame_it->second;
        }
        auto const is_edited = [&](int slot) {
            return active_edit != nullptr &&
                   db::is_kp_edited(active_edit->mask.data(),
                                    static_cast<int>(active_edit->mask.size()), slot);
        };
        // Whether the hand rows of a side are ignored (hand_wrist_min_confidence). A wrist
        // edited by hand decides alone: placed counts as present, rejected as none. Otherwise
        // the detected body wrist of this camera frame has to reach the minimum; without a body
        // row there is nothing that says the hand crop was taken around a visible wrist.
        auto const ignores_hand = [&](int layer) {
            if (!(hand_wrist_min_confidence > 0.0))
                return false;
            bool const left = layer == kHandLeftLayer;
            int const wrist = primary_width == kSomaNKp ? (left ? kSomaLeftWrist : kSomaRightWrist)
                                                        : (left ? kCocoLeftWrist : kCocoRightWrist);
            size_t const outlier_at = (static_cast<size_t>(wrist) * 3 + 2) * sizeof(float);
            if (is_edited(wrist) && outlier_at + sizeof(float) <= active_edit->kp_blob.size()) {
                float is_outlier = 0.f;
                std::memcpy(&is_outlier, active_edit->kp_blob.data() + outlier_at, sizeof(float));
                return is_outlier != 0.f;
            }
            return wrist >= primary_width || merged[static_cast<size_t>(wrist)].confidence <
                                                 static_cast<float>(hand_wrist_min_confidence);
        };
        // The root (slot 0) of each hand as merged below: the '.refined' row over the plain one.
        std::array<db::Keypoint, 2> roots{};
        for (bool want_refined : {false, true}) {
            for (auto const& r : group_rows) {
                auto [base_source, is_refined] = split_source(r.source);
                int const layer = hand_layer(base_source);
                if (is_refined == want_refined && layer >= 0 && !r.kps.empty())
                    roots[layer == kHandRightLayer] = r.kps.front();
            }
        }
        bool const collapsed =
            roots[0].confidence >= static_cast<float>(min_confidence) &&
            roots[1].confidence >= static_cast<float>(min_confidence) &&
            std::hypot(roots[0].x - roots[1].x, roots[0].y - roots[1].y) < kHandRootCollapsePx;
        collapsed_counts[camera->name()] += collapsed;
        // Two explicit passes -- plain sources, then '.refined' sources on
        // top -- rather than a single loop over group_rows in fetch order:
        // the SQL query has no ORDER BY on source, so nothing guarantees a
        // '.refined' row is seen after its plain counterpart otherwise.
        std::array<bool, 2> hand_applied{};
        for (bool want_refined : {false, true}) {
            for (auto const& r : group_rows) {
                auto [base_source, is_refined] = split_source(r.source);
                if (is_refined != want_refined)
                    continue;
                int const layer = hand_layer(base_source);
                if (layer < 0)
                    continue;
                // A narrow primary row takes hand rows only through their own manifest.
                if (primary_width < kFullBodyNKp && !bindings[layer].has_manifest)
                    continue;
                int const base = primary_width >= kFullBodyNKp
                                     ? coco_base(layer)
                                     : primary_width + (layer == kHandRightLayer ? kHandNKp : 0);
                int const n = std::min(kHandNKp, static_cast<int>(r.kps.size()));
                bool const low_wrist = ignores_hand(layer);
                bool const ignored = low_wrist || collapsed;
                if (hand_wrist_min_confidence > 0.0) {
                    auto& count = hand_row_counts[{camera->name(), layer}];
                    ++count.first;
                    count.second += low_wrist;
                }
                if (base + n > static_cast<int>(merged.size())) {
                    merged.resize(static_cast<size_t>(base + n));
                    merged_crop_scale.resize(merged.size(), base_crop_scale);
                    slot_marker.resize(merged.size());
                }
                hand_applied[layer == kHandRightLayer] |= !ignored;
                for (int k = 0; k < n; ++k) {
                    // An ignored row still carries the keypoints edited by hand.
                    if (ignored && !is_edited(base + k))
                        continue;
                    merged[static_cast<size_t>(base + k)] = r.kps[static_cast<size_t>(k)];
                    merged_crop_scale[static_cast<size_t>(base + k)] = r.crop_scale;
                    slot_marker[static_cast<size_t>(base + k)] = resolve_marker_idx(layer, k);
                }
            }
        }

        if (primary_width == kSomaNKp) {
            for (int side = 0; side < 2; ++side) {
                if (!hand_applied[side])
                    continue;
                int const begin = side == 0 ? kSomaLeftFingersBegin : kSomaRightFingersBegin;
                for (int k = begin; k < begin + kSomaFingersN; ++k) {
                    int const r = k - begin;  // 0-3 thumb, then five slots per finger
                    bool const palm_base = r >= 4 && (r - 4) % 5 == 0;
                    if (!palm_base && !is_edited(k))
                        slot_marker[static_cast<size_t>(k)].reset();
                }
            }
        }

        // Step 4: apply any edits to the merged array, then create Observation objects.
        // active_edit stays set for the per-keypoint loop below, which tests which slots came
        // from this human edit (db::is_kp_edited) -- see edited_kp_noise_std.
        if (active_edit != nullptr) {
            // A SOMA-77 sequence holds edits as wide as the body, the body and one hand,
            // or the body and both hands, and a frame's merged array is only as wide as
            // its rows. All are prefixes of one layout: the narrower of the two grows.
            auto const is_soma_width = [&](int n) {
                return n == kSomaNKp || n == kSomaNKp + kHandNKp || n == kSomaNKp + 2 * kHandNKp;
            };
            int const edit_n = static_cast<int>(active_edit->kp_blob.size() / (3 * sizeof(float)));
            std::vector<uint8_t> kp_blob = active_edit->kp_blob;
            std::vector<uint8_t> mask = active_edit->mask;
            if (primary_width == kSomaNKp && is_soma_width(edit_n)) {
                size_t const width = std::max(merged.size(), static_cast<size_t>(edit_n));
                merged.resize(width);
                merged_crop_scale.resize(width, base_crop_scale);
                slot_marker.resize(width);
                // An edit can place a hand keypoint on a frame without that hand's row.
                for (int k = kSomaNKp; k < edit_n; ++k) {
                    int const layer = k < kSomaNKp + kHandNKp ? kHandLeftLayer : kHandRightLayer;
                    if (!slot_marker[static_cast<size_t>(k)] && bindings[layer].has_manifest &&
                        db::is_kp_edited(mask.data(), static_cast<int>(mask.size()), k))
                        slot_marker[static_cast<size_t>(k)] =
                            resolve_marker_idx(layer, (k - kSomaNKp) % kHandNKp);
                }
                kp_blob.resize(width * 3 * sizeof(float), 0);
                mask.resize((width + 7) / 8, 0);
            }
            db::apply_keypoint_edits(merged, kp_blob.data(), static_cast<int>(kp_blob.size()),
                                     mask.data(), static_cast<int>(mask.size()));
        }

        // Collect POSITION observations for this frame/camera first, then generate RELATIVE pairs.
        std::vector<Observation> frame_obs;
        for (int i = 0; i < static_cast<int>(merged.size()); ++i) {
            // Marker identity must be resolved before the confidence gate now that the
            // gate itself can be marker-dependent (confidence_override_set) -- this
            // reorders which of rows_skipped_confidence/rows_skipped_coco a keypoint
            // that fails both checks is counted under (cosmetic, diagnostics only; a
            // keypoint that matches no marker was never going to be used either way).
            auto marker_idx_opt = slot_marker[static_cast<size_t>(i)];
            if (!marker_idx_opt.has_value()) {
                ++rows_skipped_coco;
                continue;
            }
            double effective_min_confidence = min_confidence;
            if (!confidence_override_set.empty()) {
                auto const& marker_name = markers[static_cast<size_t>(*marker_idx_opt)].name;
                if (confidence_override_set.count(marker_name) > 0) {
                    effective_min_confidence = confidence_threshold_override;
                }
            }
            if (merged[static_cast<size_t>(i)].confidence <
                static_cast<float>(effective_min_confidence)) {
                ++rows_skipped_confidence;
                continue;
            }

            Observation obs;
            obs.camera_id = camera->id();
            obs.marker_id = *marker_idx_opt;
            obs.frame_idx = group_frame;
            obs.timestamp = base_timestamp_s;
            obs.timing_support_kind = timing_support_kind;
            obs.position_distorted =
                Eigen::Vector2d(merged[static_cast<size_t>(i)].x, merged[static_cast<size_t>(i)].y);
            // When pixels_are_undistorted, coordinates are already in K_new space;
            // skip undistortion to avoid applying the distortion model a second time.
            obs.position = pixels_are_undistorted ? obs.position_distorted
                                                  : camera->undistort(obs.position_distorted);
            obs.confidence = merged[static_cast<size_t>(i)].confidence;
            obs.crop_scale = merged_crop_scale[static_cast<size_t>(i)];
            if (edited_kp_noise_std > 0.0 && active_edit != nullptr &&
                db::is_kp_edited(active_edit->mask.data(),
                                 static_cast<int>(active_edit->mask.size()), i)) {
                obs.force_inlier = true;
                obs.noise_std_override = edited_kp_noise_std;
            } else if (auto const* noise = marker_noise[static_cast<size_t>(obs.marker_id)]) {
                // The table's noise, stored the way measurement_noise_std() reads an override
                // (divided by the confidence).
                auto const sigma = keypoint_noise->sigma_px(*noise, obs.confidence, obs.crop_scale);
                if (!sigma) {
                    ++rows_skipped_confidence;
                    continue;
                }
                obs.noise_std_override = *sigma * std::max(obs.confidence, 0.1);
            }
            frame_obs.push_back(obs);
        }

        auto& dest = seq_observations[group_inst_id];
        dest.insert(dest.end(), frame_obs.begin(), frame_obs.end());

        // Generate RELATIVE observations: one per (child, parent) pair visible in this frame.
        if (use_relative_obs && pose_noise_std > 0.0 && !frame_obs.empty()) {
            // Build marker_id â†’ observation index for this frame
            std::unordered_map<int, int> marker_to_frame_idx;
            for (int i = 0; i < static_cast<int>(frame_obs.size()); ++i)
                marker_to_frame_idx[frame_obs[i].marker_id] = i;

            for (auto const& child_obs : frame_obs) {
                if (child_obs.confidence < static_cast<float>(relative_min_conf))
                    continue;
                auto parent_it = marker_parent_map.find(child_obs.marker_id);
                if (parent_it == marker_parent_map.end() || parent_it->second < 0)
                    continue;
                int parent_marker_id = parent_it->second;
                auto parent_idx_it = marker_to_frame_idx.find(parent_marker_id);
                if (parent_idx_it == marker_to_frame_idx.end())
                    continue;
                auto const& parent_obs = frame_obs[parent_idx_it->second];
                if (parent_obs.confidence < static_cast<float>(relative_min_conf))
                    continue;

                Observation rel;
                rel.camera_id = child_obs.camera_id;
                rel.marker_id = child_obs.marker_id;
                rel.ref_marker_id = parent_marker_id;
                rel.frame_idx = child_obs.frame_idx;
                rel.timestamp = child_obs.timestamp;
                // Observed measurement = child_pixel - parent_pixel
                rel.position = child_obs.position - parent_obs.position;
                rel.position_distorted =
                    child_obs.position_distorted - parent_obs.position_distorted;
                rel.confidence = std::min(child_obs.confidence, parent_obs.confidence);
                rel.mode = MeasurementMode::PAIR_DIFF;
                rel.crop_scale = child_obs.crop_scale;
                // Noise = pose_noise_std * sqrt(2) * crop_scale (calib error cancels in diff).
                // Baked into noise_std_override so the confidence scaling still applies.
                rel.noise_std_override = pair_noise_override(child_obs, parent_obs);
                dest.push_back(rel);
            }
        }

        // Generate SPATIAL cross-pair RELATIVE observations (Phase 4):
        // pairs of visible markers close in image space but far in the skeleton tree.
        // Calibration error cancels (same camera, same frame) â†’ noise = ep * sqrt(2) * scale.
        if (cross_pair_max_px > 0.0 && pose_noise_std > 0.0 && frame_obs.size() >= 2) {
            struct Candidate {
                int ai, bi;
                double dist_px;
            };
            std::vector<Candidate> candidates;
            int const n_fo = static_cast<int>(frame_obs.size());
            for (int ai = 0; ai < n_fo; ++ai) {
                for (int bi = ai + 1; bi < n_fo; ++bi) {
                    double d = (frame_obs[ai].position - frame_obs[bi].position).norm();
                    if (d >= cross_pair_max_px)
                        continue;
                    int ma = frame_obs[ai].marker_id;
                    int mb = frame_obs[bi].marker_id;
                    int hdist = (!marker_dist_matrix.empty() &&
                                 ma < static_cast<int>(marker_dist_matrix.size()) &&
                                 mb < static_cast<int>(marker_dist_matrix.size()))
                                    ? marker_dist_matrix[ma][mb]
                                    : std::numeric_limits<int>::max();
                    if (hdist <= 2)
                        continue;
                    candidates.push_back({ai, bi, d});
                }
            }
            std::sort(candidates.begin(), candidates.end(),
                      [](Candidate const& a, Candidate const& b) { return a.dist_px < b.dist_px; });
            if (cross_pair_max_n > 0 && static_cast<int>(candidates.size()) > cross_pair_max_n)
                candidates.resize(static_cast<size_t>(cross_pair_max_n));

            for (auto const& c : candidates) {
                auto const& oa = frame_obs[c.ai];
                auto const& ob = frame_obs[c.bi];
                Observation rel;
                rel.camera_id = oa.camera_id;
                rel.marker_id = oa.marker_id;
                rel.ref_marker_id = ob.marker_id;
                rel.frame_idx = oa.frame_idx;
                rel.timestamp = oa.timestamp;
                rel.position = oa.position - ob.position;
                rel.position_distorted = oa.position_distorted - ob.position_distorted;
                rel.confidence = std::min(oa.confidence, ob.confidence);
                rel.mode = MeasurementMode::PAIR_DIFF;
                rel.crop_scale = oa.crop_scale;
                rel.noise_std_override = pair_noise_override(oa, ob);
                dest.push_back(rel);
            }
        }

        group_rows.clear();
    };

    while (obs_stmt.step()) {
        std::string inst_id = reinterpret_cast<char const*>(sqlite3_column_text(obs_stmt.ptr, 0));
        int video_frame = sqlite3_column_int(obs_stmt.ptr, 1);
        std::string source = reinterpret_cast<char const*>(sqlite3_column_text(obs_stmt.ptr, 2));
        double timestamp_s = sqlite3_column_double(obs_stmt.ptr, 3);
        void const* kp_data = sqlite3_column_blob(obs_stmt.ptr, 4);
        int kp_bytes = sqlite3_column_bytes(obs_stmt.ptr, 4);
        double crop_scale = sqlite3_column_double(obs_stmt.ptr, 5);

        if (inst_id != group_inst_id || video_frame != group_frame) {
            flush_group();
            group_inst_id = inst_id;
            group_frame = video_frame;
        }
        // Decode immediately -- Stmt column pointers are only valid until the next step().
        group_rows.push_back(SourceRow{std::move(source), timestamp_s,
                                       db::decode_keypoints(kp_data, kp_bytes), crop_scale});
    }
    flush_group();

    // Step 5: Build ObservationSet â€” throw a diagnostic error if nothing came through.
    // Exception: a skeleton with no labeled (coco_id / non-unlabeled_points-track)
    // marker at all -- e.g. a ball: a single unlabeled_points marker,
    // nothing else -- can *never* produce a labeled Observation here by construction
    // (this function's own query excludes source='dots' outright; anonymous dot
    // candidates are load_unlabeled_candidates()'s job, called separately by the
    // caller). rows_total==0 there is the expected, only-ever-possible outcome, not
    // a wrong-person_id mistake to fail loudly over.
    bool const has_any_labeled_marker = [&] {
        for (auto const& m : markers) {
            if (m.coco_id.has_value() || (m.track.empty() && !m.landmark.empty()))
                return true;
            if (!m.track.empty()) {
                InputTrack const* t = skeleton.get_input_track(m.track);
                if (t == nullptr || t->type != "unlabeled_points")
                    return true;
            }
        }
        return false;
    }();
    if (rows_total == 0 && has_any_labeled_marker && windowed) {
        throw std::runtime_error("No pose_observations rows found for sequence '" + sequence_id +
                                 "' with person_id=" + std::to_string(person_id) +
                                 " in the time window [" + std::to_string(window_start_s) + ", " +
                                 std::to_string(window_end_s) + ") s");
    }
    if (rows_total == 0 && has_any_labeled_marker) {
        // Query returned no rows â€” most likely wrong person_id. Show available IDs.
        Stmt pid_stmt(db_,
                      "SELECT DISTINCT person_id FROM pose_observations"
                      " WHERE sequence_id = ? ORDER BY person_id");
        sqlite3_bind_text(pid_stmt.ptr, 1, sequence_id.c_str(), -1, SQLITE_STATIC);
        std::string available;
        while (pid_stmt.step()) {
            if (!available.empty())
                available += ", ";
            available += std::to_string(sqlite3_column_int(pid_stmt.ptr, 0));
        }
        throw std::runtime_error("No pose_observations rows found for sequence '" + sequence_id +
                                 "' with person_id=" + std::to_string(person_id) +
                                 ". Available person_ids: [" +
                                 (available.empty() ? "none" : available) + "]");
    }
    for (auto const& [key, count] : hand_row_counts) {
        fmt::print(stderr,
                   "Hand rows ignored for a body wrist confidence below {}: sequence={} camera={} "
                   "hand={} ignored={} of {}\n",
                   hand_wrist_min_confidence, sequence_id, key.first,
                   key.second == kHandLeftLayer ? "left" : "right", count.second, count.first);
    }

    for (auto const& [camera_name, frames] : collapsed_counts) {
        if (frames > 0)
            fmt::print(stderr,
                       "Hand rows ignored for coinciding hand roots: sequence={} camera={} "
                       "frames={}\n",
                       sequence_id, camera_name, frames);
    }

    if (seq_observations.empty() && rows_total > 0) {
        throw std::runtime_error(
            "load_observations: " + std::to_string(rows_total) + " DB rows found for sequence '" +
            sequence_id + "' person_id=" + std::to_string(person_id) +
            ", but all were filtered out.\n"
            "  cameras in map: " +
            std::to_string(inst_to_cam.size()) + " (skipped " +
            std::to_string(rows_skipped_camera) +
            " rows with unknown camera)\n"
            "  COCO markers in skeleton: " +
            std::to_string(coco_to_marker_idx.size()) +
            ", manifest-bound markers: " + std::to_string(bound_manifest_slots) + " (skipped " +
            std::to_string(rows_skipped_coco) +
            " keypoints matching neither)\n"
            "  skipped " +
            std::to_string(rows_skipped_confidence) + " keypoints below confidence threshold " +
            std::to_string(min_confidence));
    }

    ObservationSet obs_set(person_id);
    for (auto& [inst_id, obs_list] : seq_observations) {
        auto* cam = inst_to_cam.at(inst_id);
        ObservationSequence seq;
        seq.camera_id = cam->id();
        seq.camera_name = cam->name();
        seq.observations = std::move(obs_list);
        if (cam->has_policy_timing())
            std::sort(seq.observations.begin(), seq.observations.end(),
                      [](auto const& a, auto const& b) { return a.timestamp < b.timestamp; });
        obs_set.add_sequence(std::move(seq));
    }
    return obs_set;
}

bool SessionReader::load_pixels_are_undistorted(std::string const& sequence_id) {
    bool pixels_are_undistorted = true;  // default: assume undistorted (safe for existing data)
    Stmt flag_stmt(db_,
                   "SELECT pixels_are_undistorted"
                   " FROM pose_observation_sequences WHERE id = ?");
    sqlite3_bind_text(flag_stmt.ptr, 1, sequence_id.c_str(), -1, SQLITE_STATIC);
    if (flag_stmt.step()) {
        if (sqlite3_column_type(flag_stmt.ptr, 0) != SQLITE_NULL) {
            pixels_are_undistorted = (sqlite3_column_int(flag_stmt.ptr, 0) != 0);
        }
    }
    return pixels_are_undistorted;
}

std::shared_ptr<SyncJobContext const> SessionReader::build_sync_job(
    std::string const& sequence_id, std::map<std::string, Camera> const& cameras,
    ConsumerRequirements requirements, std::optional<std::string> sync_config_override) {
    auto configs = policy_rows(
        db_,
        "SELECT seq.sync_config_id,seq.shot_id,cfg.shot_id FROM pose_observation_sequences seq "
        "JOIN sync_configs cfg ON cfg.id=seq.sync_config_id WHERE seq.id=?",
        {sequence_id});
    if (configs.empty()) {
        if (has_policy_cameras(cameras))
            throw ProducerBindingError("Missing sequence timing configuration", "producer_config");
        return {};
    }
    auto const sequence_config = configs[0][0].get<std::string>();
    auto const config = sync_config_override.value_or(sequence_config);
    auto selected = policy_rows(db_, "SELECT shot_id FROM sync_configs WHERE id=?", {config});
    if (selected.size() != 1 || selected[0][0] != configs[0][1])
        throw ProducerBindingError(
            "Selected timing configuration does not belong to this sequence capture",
            "producer_capture");
    auto const selected_format = SyncConfigRepository(db_).inspect(config).format;
    if (selected_format == SyncFormat::LegacyAnchors) {
        if (config != sequence_config)
            throw ProducerBindingError("Legacy timing cannot retime this sequence",
                                       "unsupported_retiming");
        if (has_policy_cameras(cameras))
            throw ProducerBindingError(
                "Consumer camera map does not match the sequence timing policy", "producer_config");
        return {};
    }
    if (configs[0][1] != configs[0][2])
        throw ProducerBindingError("Sequence/capture timing association mismatch",
                                   "producer_capture");
    if (selected_format == SyncFormat::PolicyRecordingMap) {
        if (config != sequence_config)
            throw ProducerBindingError("Recording-map retiming is not supported",
                                       "unsupported_retiming");
        return recording_job(db_, sequence_id, config, cameras, std::move(requirements));
    }
    auto rows = policy_rows(
        db_,
        "SELECT ci.label,cv.id,ci.id,p.ledger_id,p.index_space_id,p.verification_json "
        "FROM capture_videos cv JOIN camera_instances ci ON ci.id=cv.camera_instance_id "
        "LEFT JOIN sync_observation_spaces p ON p.sequence_id=? AND p.shot_video_id=cv.id "
        "WHERE cv.shot_id=?",
        {sequence_id, configs[0][1].get<std::string>()});
    std::shared_ptr<TimeMap const> map;
    std::vector<ProducerBinding> bindings;
    for (auto const& row : rows) {
        auto camera = cameras.find(row[0].get<std::string>());
        if (camera == cameras.end())
            continue;
        auto const& video_id = row[1].get_ref<std::string const&>();
        // Other chapters may exist in the capture. Only the explicitly selected policy
        // video can supply the producer registration for this camera.
        if (!camera->second.has_policy_timing())
            throw ProducerBindingError(
                "Consumer camera map does not match the sequence timing policy", "producer_config");
        if (camera->second.policy_video_id() != video_id)
            continue;
        auto const& clock = camera->second.policy_time_map();
        if (clock->config_id() != config || (map && clock->snapshot() != map->snapshot()))
            throw ProducerBindingError(
                "Consumer camera map does not match the sequence timing policy", "producer_config");
        map = clock;
        if (row[3].is_null())
            throw ProducerBindingError(
                "unverified_frame_index_space: sequence producer metadata required",
                "unverified_frame_index_space");
        auto const* video = map->video(video_id);
        bindings.emplace_back(
            ProducerBindingData{video_id, row[2].get<std::string>(), row[4].get<std::string>(),
                                row[3].get<std::string>(), "sequence", sequence_id,
                                video->ledger.value().transform_id, row[5].get<std::string>()});
    }
    if (!map || bindings.size() != cameras.size())
        throw ProducerBindingError("Missing or ambiguous sequence camera binding",
                                   "producer_identity");
    return std::make_shared<SyncJobContext const>(
        SyncJobContext::build(*map, std::move(bindings), std::move(requirements)));
}

int SessionReader::resolve_observation_person(ObservationQuery const& query) {
    if (query.person_id && query.subject_id)
        throw std::invalid_argument("Select a person or a subject, not both");
    if (!query.subject_id)
        return query.person_id.value_or(0);
    Stmt stmt(db_, "SELECT person_id FROM sequence_persons WHERE sequence_id=? AND subject_id=?");
    sqlite3_bind_text(stmt.ptr, 1, query.sequence_id.c_str(), -1, SQLITE_STATIC);
    sqlite3_bind_text(stmt.ptr, 2, query.subject_id->c_str(), -1, SQLITE_STATIC);
    if (!stmt.step())
        throw std::invalid_argument("Unknown observation subject");
    int person = sqlite3_column_int(stmt.ptr, 0);
    if (stmt.step())
        throw std::invalid_argument("Ambiguous observation subject");
    return person;
}

std::unordered_map<std::string, Camera const*>
SessionReader::load_instance_camera_map(std::string const& sequence_id,
                                        std::map<std::string, Camera> const& cameras,
                                        SyncJobContext const* job) {
    auto configs = policy_rows(db_,
                               "SELECT seq.sync_config_id,seq.shot_id "
                               "FROM pose_observation_sequences seq "
                               "WHERE seq.id=?",
                               {sequence_id});
    if (job) {
        auto const& data = job->value();
        auto const& owner = data.producers.empty() ? data.recording_producers.at(0)->children.at(0)
                                                   : data.producers.front();
        if (owner.value().owner_id != sequence_id)
            throw ProducerBindingError("Timing job belongs to a different sequence",
                                       "owner_mismatch");
        auto timing_capture =
            policy_rows(db_, "SELECT shot_id FROM sync_configs WHERE id=?", {data.config_id});
        if (configs.size() != 1 || timing_capture.size() != 1 ||
            configs[0][1] != timing_capture[0][0])
            throw ProducerBindingError("Timing job no longer matches the sequence configuration",
                                       "producer_config");
        std::unordered_map<std::string, Camera const*> result;
        for (auto const& [label, camera] : cameras) {
            auto const& map = camera.policy_time_map();
            if (camera.has_recording_timing()) {
                auto const& selection = camera.recording_selection();
                auto found =
                    std::find_if(data.recording_producers.begin(), data.recording_producers.end(),
                                 [&](auto const& p) { return p->selection == selection; });
                if (!map || map->config_id() != data.config_id ||
                    map->snapshot() != data.configuration ||
                    found == data.recording_producers.end() ||
                    !result.emplace(selection->camera_id, &camera).second)
                    throw ProducerBindingError("Recording camera does not match timing job",
                                               "producer_config");
                continue;
            }
            auto p = std::find_if(data.producers.begin(), data.producers.end(), [&](auto const& b) {
                return b.value().video_id == camera.policy_video_id();
            });
            if (!map || map->config_id() != data.config_id ||
                map->snapshot() != data.configuration || p == data.producers.end() ||
                !result.emplace(p->value().camera_id, &camera).second)
                throw ProducerBindingError("Consumer cameras do not match the job binding",
                                           "producer_config");
        }
        return result;
    }
    if (has_policy_cameras(cameras))
        throw ProducerBindingError("Policy observation reads require a timing job",
                                   "missing_job_binding");
    if (!configs.empty())
        (void)SyncConfigRepository(db_).load_legacy(configs[0][0].get<std::string>(),
                                                    "Native observation reader");

    Stmt inst_stmt(db_,
                   "SELECT ci.id, ci.label"
                   " FROM pose_observation_sequences pos"
                   " JOIN captures s ON s.id = pos.shot_id"
                   " JOIN capture_videos sv ON sv.shot_id = s.id"
                   " JOIN camera_instances ci ON ci.id = sv.camera_instance_id"
                   " WHERE pos.id = ?");
    sqlite3_bind_text(inst_stmt.ptr, 1, sequence_id.c_str(), -1, SQLITE_STATIC);

    std::unordered_map<std::string, Camera const*> inst_to_cam;
    while (inst_stmt.step()) {
        std::string inst_id = reinterpret_cast<char const*>(sqlite3_column_text(inst_stmt.ptr, 0));
        std::string label = reinterpret_cast<char const*>(sqlite3_column_text(inst_stmt.ptr, 1));
        auto it = cameras.find(label);
        if (it != cameras.end())
            inst_to_cam[inst_id] = &it->second;
    }
    return inst_to_cam;
}

std::vector<UnlabeledCandidate>
SessionReader::read_unlabeled_candidates_impl(ObservationQuery const& query,
                                              SyncJobContext const* job,
                                              std::map<std::string, Camera> const& cameras,
                                              TimingReportData& report, std::size_t sample_limit) {
    auto const& sequence_id = query.sequence_id;
    ReaderTiming resolve_time(query, job, report, sample_limit);
    auto inst_to_cam = load_instance_camera_map(sequence_id, cameras, job);
    if (query.source != ObservationSource::Dots || query.person_id || query.subject_id)
        throw std::invalid_argument("Invalid source or person selection for this reader");
    bool const pixels_are_undistorted = load_pixels_are_undistorted(sequence_id);

    Stmt stmt(db_,
              "SELECT po.camera_instance_id, po.video_frame, po.timestamp_s, po.kp_blob"
              " FROM pose_observations po"
              " WHERE po.sequence_id = ? AND po.source = 'dots'"
              " ORDER BY po.camera_instance_id, po.video_frame");
    sqlite3_bind_text(stmt.ptr, 1, sequence_id.c_str(), -1, SQLITE_STATIC);

    std::vector<UnlabeledCandidate> result;
    while (stmt.step()) {
        std::string inst_id = reinterpret_cast<char const*>(sqlite3_column_text(stmt.ptr, 0));
        int video_frame = sqlite3_column_int(stmt.ptr, 1);
        double timestamp_s = sqlite3_column_double(stmt.ptr, 2);
        void const* blob_data = sqlite3_column_blob(stmt.ptr, 3);
        int blob_bytes = sqlite3_column_bytes(stmt.ptr, 3);

        auto cam_it = inst_to_cam.find(inst_id);
        if (cam_it == inst_to_cam.end())
            continue;  // camera not in the requested map -- same skip as load_observations()
        Camera const* camera = cam_it->second;

        auto mapped_time = resolve_time(*camera, video_frame, timestamp_s);
        if (!mapped_time)
            continue;
        auto const timing_support_kind = resolve_time.last_support_kind();
        timestamp_s = *mapped_time;
        for (auto const& c : db::decode_dot_candidates(blob_data, blob_bytes)) {
            UnlabeledCandidate cand;
            cand.camera_id = camera->id();
            cand.frame_idx = video_frame;
            cand.timestamp = timestamp_s;
            cand.timing_support_kind = timing_support_kind;
            cand.position_distorted = Eigen::Vector2d(c.px, c.py);
            cand.position = pixels_are_undistorted ? cand.position_distorted
                                                   : camera->undistort(cand.position_distorted);
            cand.confidence = 1.0;
            cand.area = c.area;
            cand.compactness = c.compactness;
            cand.major_axis = c.major_axis;
            cand.minor_axis = c.minor_axis;
            // Left in distorted-pixel space, unlike position above: undistort() is nonlinear, so
            // correctly transforming a direction at a point needs its local Jacobian, not just
            // re-running undistort() on a second point -- not done here (a first cut; lens
            // distortion should be mild across a dot's own small streak extent regardless).
            cand.dir_x = c.dir_x;
            cand.dir_y = c.dir_y;
            cand.tracklet_id = static_cast<int>(std::lround(c.tracklet_id));
            result.push_back(cand);
        }
    }
    return result;
}

KeypointCandidates SessionReader::read_keypoint_candidates_impl(
    ObservationQuery const& query, SyncJobContext const* job,
    std::map<std::string, Camera> const& cameras, Skeleton const& skeleton, double min_confidence,
    TimingReportData& report, std::size_t sample_limit) {
    auto const& sequence_id = query.sequence_id;
    ReaderTiming resolve_time(query, job, report, sample_limit);
    auto inst_to_cam = load_instance_camera_map(sequence_id, cameras, job);
    if (query.source != ObservationSource::KeypointCandidates)
        throw std::invalid_argument("Invalid source or person selection for this reader");
    int const person_id = resolve_observation_person(query);
    double const window_start_s = query.shared_window ? query.shared_window->start_s
                                                      : -std::numeric_limits<double>::infinity();
    double const window_end_s =
        query.shared_window ? query.shared_window->end_s : std::numeric_limits<double>::infinity();
    KeypointCandidates result;

    // keypoint_idx -> marker, through the manifest names against Marker::landmark. A name without
    // a model prefix also matches the qualified landmark, as for the body row.
    std::unordered_map<std::string, int> landmark_to_marker;
    auto const& markers = skeleton.markers();
    for (size_t i = 0; i < markers.size(); ++i) {
        if (!markers[i].landmark.empty())
            landmark_to_marker[markers[i].landmark] = static_cast<int>(i);
    }
    std::unordered_map<int, int> keypoint_to_marker;
    {
        sqlite3_stmt* manifest_raw = nullptr;
        // A database from before obs_source existed has no candidates either.
        if (sqlite3_prepare_v2(db_,
                               "SELECT keypoint_idx, name, source FROM pose_sequence_keypoints"
                               " WHERE sequence_id = ? AND obs_source = 'kp_candidates'",
                               -1, &manifest_raw, nullptr) != SQLITE_OK)
            return result;
        sqlite3_bind_text(manifest_raw, 1, sequence_id.c_str(), -1, SQLITE_STATIC);
        auto text = [&](int col) {
            auto const* t = sqlite3_column_text(manifest_raw, col);
            return t != nullptr ? std::string(reinterpret_cast<char const*>(t)) : std::string();
        };
        while (sqlite3_step(manifest_raw) == SQLITE_ROW) {
            int const keypoint_idx = sqlite3_column_int(manifest_raw, 0);
            std::string const name = text(1);
            std::string const model = text(2);
            auto it = landmark_to_marker.find(name);
            if (it == landmark_to_marker.end() && name.find(':') == std::string::npos &&
                !model.empty())
                it = landmark_to_marker.find(model + ":" + name);
            if (it != landmark_to_marker.end()) {
                keypoint_to_marker[keypoint_idx] = it->second;
                result.marker_keypoint[it->second] = keypoint_idx;
            }
        }
        sqlite3_finalize(manifest_raw);
    }
    if (keypoint_to_marker.empty())
        return result;

    bool const pixels_are_undistorted = load_pixels_are_undistorted(sequence_id);
    bool const policy_timing = job != nullptr;

    Stmt stmt(db_,
              "SELECT po.camera_instance_id, po.video_frame, po.timestamp_s, po.kp_blob,"
              " COALESCE(po.noise_scale, 1.0)"
              " FROM pose_observations po"
              " WHERE po.sequence_id = ? AND po.person_id = ? AND po.source = 'kp_candidates'"
              " AND (? OR po.timestamp_s >= ?) AND (? OR po.timestamp_s < ?)"
              " ORDER BY po.camera_instance_id, po.video_frame");
    sqlite3_bind_text(stmt.ptr, 1, sequence_id.c_str(), -1, SQLITE_STATIC);
    sqlite3_bind_int(stmt.ptr, 2, person_id);
    sqlite3_bind_int(stmt.ptr, 3, (policy_timing || !std::isfinite(window_start_s)) ? 1 : 0);
    sqlite3_bind_double(stmt.ptr, 4, std::isfinite(window_start_s) ? window_start_s : 0.0);
    sqlite3_bind_int(stmt.ptr, 5, (policy_timing || !std::isfinite(window_end_s)) ? 1 : 0);
    sqlite3_bind_double(stmt.ptr, 6, std::isfinite(window_end_s) ? window_end_s : 0.0);

    // Radius of "the same image point" for candidates of overlapping crops: 3 px, or 0.5% of the
    // person's box height when that is more. The box height follows from the crop scale (model
    // input pixels to frame pixels): the 192 px wide model input covers 0.75 of the crop side,
    // which is 1.6 times the box, so a unit of crop scale is 192 / (0.75 * 1.6) = 160 px of box.
    constexpr double kMergeMinPx = 3.0;
    constexpr double kMergeBoxFraction = 0.005;
    constexpr double kBoxHeightPerCropScale = 160.0;

    while (stmt.step()) {
        std::string inst_id = reinterpret_cast<char const*>(sqlite3_column_text(stmt.ptr, 0));
        auto cam_it = inst_to_cam.find(inst_id);
        if (cam_it == inst_to_cam.end())
            continue;
        Camera const* camera = cam_it->second;
        int const video_frame = sqlite3_column_int(stmt.ptr, 1);
        auto mapped_time = resolve_time(*camera, video_frame, sqlite3_column_double(stmt.ptr, 2));
        if (!mapped_time)
            continue;
        auto const timing_support_kind = resolve_time.last_support_kind();
        double const timestamp_s = *mapped_time;
        double const crop_scale = sqlite3_column_double(stmt.ptr, 4);
        for (auto const& c : db::decode_kp_candidates(sqlite3_column_blob(stmt.ptr, 3),
                                                      sqlite3_column_bytes(stmt.ptr, 3))) {
            if (keypoint_to_marker.find(c.keypoint_idx) == keypoint_to_marker.end() ||
                c.peak < min_confidence)
                continue;
            UnlabeledCandidate cand;
            cand.camera_id = camera->id();
            cand.frame_idx = video_frame;
            cand.timestamp = timestamp_s;
            cand.timing_support_kind = timing_support_kind;
            cand.position_distorted = Eigen::Vector2d(c.x, c.y);
            cand.position = pixels_are_undistorted ? cand.position_distorted
                                                   : camera->undistort(cand.position_distorted);
            cand.confidence = c.peak;
            cand.area = 0.0;
            cand.compactness = 0.0;
            cand.tracklet_id = c.tracklet_id;
            cand.keypoint_idx = c.keypoint_idx;
            cand.crop_scale = crop_scale;
            cand.merge_radius_px =
                std::max(kMergeMinPx, kMergeBoxFraction * kBoxHeightPerCropScale * crop_scale);
            result.candidates.push_back(cand);
        }
    }
    return result;
}

KeypointChoiceData SessionReader::read_keypoint_choice_data_impl(
    ObservationQuery const& query, SyncJobContext const* job,
    std::map<std::string, Camera> const& cameras, Skeleton const& skeleton,
    TimingReportData& report, std::size_t sample_limit) {
    auto const& sequence_id = query.sequence_id;
    ReaderTiming resolve_time(query, job, report, sample_limit);
    auto inst_to_cam = load_instance_camera_map(sequence_id, cameras, job);
    if (query.source != ObservationSource::KeypointCandidates)
        throw std::invalid_argument("Invalid source or person selection for this reader");
    int const person_id = resolve_observation_person(query);
    double const window_start_s = query.shared_window ? query.shared_window->start_s
                                                      : -std::numeric_limits<double>::infinity();
    double const window_end_s =
        query.shared_window ? query.shared_window->end_s : std::numeric_limits<double>::infinity();
    KeypointChoiceData result;

    std::unordered_map<std::string, int> landmark_to_marker;
    auto const& markers = skeleton.markers();
    for (size_t i = 0; i < markers.size(); ++i) {
        if (!markers[i].landmark.empty())
            landmark_to_marker[markers[i].landmark] = static_cast<int>(i);
    }
    {
        sqlite3_stmt* manifest_raw = nullptr;
        if (sqlite3_prepare_v2(db_,
                               "SELECT keypoint_idx, name, source FROM pose_sequence_keypoints"
                               " WHERE sequence_id = ? AND obs_source = 'kp_candidates'",
                               -1, &manifest_raw, nullptr) != SQLITE_OK)
            return result;
        sqlite3_bind_text(manifest_raw, 1, sequence_id.c_str(), -1, SQLITE_STATIC);
        auto text = [&](int col) {
            auto const* t = sqlite3_column_text(manifest_raw, col);
            return t != nullptr ? std::string(reinterpret_cast<char const*>(t)) : std::string();
        };
        while (sqlite3_step(manifest_raw) == SQLITE_ROW) {
            int const keypoint_idx = sqlite3_column_int(manifest_raw, 0);
            std::string name = text(1);
            std::string const model = text(2);
            if (name.find(':') == std::string::npos && !model.empty())
                name = model + ":" + name;
            if (keypoint_idx < 0)
                continue;
            if (static_cast<size_t>(keypoint_idx) >= result.keypoint_landmark.size())
                result.keypoint_landmark.resize(static_cast<size_t>(keypoint_idx) + 1);
            result.keypoint_landmark[static_cast<size_t>(keypoint_idx)] = name;
            auto it = landmark_to_marker.find(name);
            if (it != landmark_to_marker.end())
                result.marker_keypoint[it->second] = keypoint_idx;
        }
        sqlite3_finalize(manifest_raw);
    }
    if (result.keypoint_landmark.empty())
        return result;

    bool const pixels_are_undistorted = load_pixels_are_undistorted(sequence_id);
    bool const policy_timing = job != nullptr;

    Stmt stmt(db_,
              "SELECT po.camera_instance_id, po.video_frame, po.timestamp_s, po.kp_blob,"
              " COALESCE(po.noise_scale, 1.0)"
              " FROM pose_observations po"
              " WHERE po.sequence_id = ? AND po.person_id = ? AND po.source = 'kp_candidates'"
              " AND (? OR po.timestamp_s >= ?) AND (? OR po.timestamp_s < ?)"
              " ORDER BY po.camera_instance_id, po.video_frame");
    sqlite3_bind_text(stmt.ptr, 1, sequence_id.c_str(), -1, SQLITE_STATIC);
    sqlite3_bind_int(stmt.ptr, 2, person_id);
    sqlite3_bind_int(stmt.ptr, 3, (policy_timing || !std::isfinite(window_start_s)) ? 1 : 0);
    sqlite3_bind_double(stmt.ptr, 4, std::isfinite(window_start_s) ? window_start_s : 0.0);
    sqlite3_bind_int(stmt.ptr, 5, (policy_timing || !std::isfinite(window_end_s)) ? 1 : 0);
    sqlite3_bind_double(stmt.ptr, 6, std::isfinite(window_end_s) ? window_end_s : 0.0);

    std::unordered_map<std::string, int> camera_index;
    while (stmt.step()) {
        std::string inst_id = reinterpret_cast<char const*>(sqlite3_column_text(stmt.ptr, 0));
        auto cam_it = inst_to_cam.find(inst_id);
        if (cam_it == inst_to_cam.end())
            continue;
        Camera const* camera = cam_it->second;
        auto [ci_it, inserted] =
            camera_index.try_emplace(inst_id, static_cast<int>(result.cameras.size()));
        if (inserted) {
            KeypointChoiceCamera entry;
            entry.camera_id = camera->id();
            entry.camera_instance_id = inst_id;
            result.cameras.push_back(std::move(entry));
        }
        int const ci = ci_it->second;
        auto& frames = result.cameras[static_cast<size_t>(ci)].frames;
        KeypointChoiceFrame frame;
        frame.video_frame = sqlite3_column_int(stmt.ptr, 1);
        auto mapped_time =
            resolve_time(*camera, frame.video_frame, sqlite3_column_double(stmt.ptr, 2));
        if (!mapped_time)
            continue;
        frame.timestamp = *mapped_time;
        frame.crop_scale = sqlite3_column_double(stmt.ptr, 4);
        frames.push_back(frame);
        int const fi = static_cast<int>(frames.size()) - 1;
        for (auto const& c : db::decode_kp_candidates(sqlite3_column_blob(stmt.ptr, 3),
                                                      sqlite3_column_bytes(stmt.ptr, 3))) {
            if (c.keypoint_idx < 0 ||
                static_cast<size_t>(c.keypoint_idx) >= result.keypoint_landmark.size())
                continue;
            KeypointChoiceRow row;
            row.camera = ci;
            row.frame = fi;
            row.keypoint = c.keypoint_idx;
            row.rank = c.rank;
            row.tracklet_id = c.tracklet_id;
            row.x = c.x;
            row.y = c.y;
            Eigen::Vector2d const distorted(c.x, c.y);
            Eigen::Vector2d const undistorted =
                pixels_are_undistorted ? distorted : camera->undistort(distorted);
            row.ux = static_cast<float>(undistorted.x());
            row.uy = static_cast<float>(undistorted.y());
            row.peak = c.peak;
            result.candidates.push_back(row);
        }
    }
    return result;
}

TimedReadResult<ObservationSet>
SessionReader::read_observations(ObservationQuery const& query, SyncJobContext const* job,
                                 std::map<std::string, Camera> const& cameras,
                                 Skeleton const& skeleton, LabelledReadOptions const& options,
                                 std::size_t sample_limit) {
    return with_timing_report<ObservationSet>(query, "labelled", [&](TimingReportData& report) {
        return read_observations_impl(query, job, cameras, skeleton, options, report, sample_limit);
    });
}

TimedReadResult<std::vector<UnlabeledCandidate>>
SessionReader::read_unlabeled_candidates(ObservationQuery const& query, SyncJobContext const* job,
                                         std::map<std::string, Camera> const& cameras,
                                         std::size_t sample_limit) {
    return with_timing_report<std::vector<UnlabeledCandidate>>(
        query, "dots", [&](TimingReportData& report) {
            return read_unlabeled_candidates_impl(query, job, cameras, report, sample_limit);
        });
}

TimedReadResult<KeypointCandidates>
SessionReader::read_keypoint_candidates(ObservationQuery const& query, SyncJobContext const* job,
                                        std::map<std::string, Camera> const& cameras,
                                        Skeleton const& skeleton, double min_confidence,
                                        std::size_t sample_limit) {
    return with_timing_report<KeypointCandidates>(
        query, "keypoint_candidates", [&](TimingReportData& report) {
            return read_keypoint_candidates_impl(query, job, cameras, skeleton, min_confidence,
                                                 report, sample_limit);
        });
}

TimedReadResult<KeypointChoiceData>
SessionReader::read_keypoint_choice_data(ObservationQuery const& query, SyncJobContext const* job,
                                         std::map<std::string, Camera> const& cameras,
                                         Skeleton const& skeleton, std::size_t sample_limit) {
    return with_timing_report<KeypointChoiceData>(
        query, "keypoint_choice", [&](TimingReportData& report) {
            return read_keypoint_choice_data_impl(query, job, cameras, skeleton, report,
                                                  sample_limit);
        });
}

void emit_timing_report(TimingReport const& report) noexcept {
    try {
        auto const& r = report.value();
        for (auto const& count : r.support_counts)
            fmt::print(stderr,
                       "Timing support: sequence={} consumer={} camera={} video={} "
                       "support={} frames={}\n",
                       r.sequence_id, r.reader, count.camera_id, count.video_id, count.support_kind,
                       count.input_frames);
        for (auto const& count : r.counts)
            fmt::print(stderr,
                       "Timing rejection: sequence={} consumer={} camera={} video={} "
                       "reason={} input_frames={}\n",
                       r.sequence_id, r.reader, count.camera_id, count.video_id,
                       count.reason.wire_reason, count.input_frames);
    } catch (...) {
        // Diagnostics must not mask the original read result or error.
    }
}

ObservationSet SessionReader::load_observations(
    std::string const& sequence_id, std::map<std::string, Camera> const& cameras,
    Skeleton const& skeleton, double min_confidence, int person_id, bool use_relative_obs,
    double relative_min_conf, double pose_noise_std, double cross_pair_max_px, int cross_pair_max_n,
    double edited_kp_noise_std, std::vector<std::string> const& confidence_threshold_marker_names,
    double confidence_threshold_override, double window_start_s, double window_end_s,
    KeypointRowOverrides const* row_overrides, double hand_wrist_min_confidence) {
    auto job = build_sync_job(sequence_id, cameras);
    return legacy_reader_result([&] {
        return read_observations(
            {sequence_id,
             person_id,
             {},
             ObservationSource::Labelled,
             window(window_start_s, window_end_s)},
            job.get(), cameras, skeleton,
            {min_confidence, use_relative_obs, relative_min_conf, pose_noise_std, cross_pair_max_px,
             cross_pair_max_n, edited_kp_noise_std, confidence_threshold_marker_names,
             confidence_threshold_override, hand_wrist_min_confidence, row_overrides});
    });
}

std::vector<UnlabeledCandidate>
SessionReader::load_unlabeled_candidates(std::string const& sequence_id,
                                         std::map<std::string, Camera> const& cameras) {
    auto job = build_sync_job(sequence_id, cameras);
    return legacy_reader_result([&] {
        return read_unlabeled_candidates({sequence_id, {}, {}, ObservationSource::Dots, {}},
                                         job.get(), cameras);
    });
}

KeypointCandidates
SessionReader::load_keypoint_candidates(std::string const& sequence_id,
                                        std::map<std::string, Camera> const& cameras,
                                        Skeleton const& skeleton, double min_confidence,
                                        int person_id, double window_start_s, double window_end_s) {
    auto job = build_sync_job(sequence_id, cameras);
    return legacy_reader_result([&] {
        return read_keypoint_candidates({sequence_id,
                                         person_id,
                                         {},
                                         ObservationSource::KeypointCandidates,
                                         window(window_start_s, window_end_s)},
                                        job.get(), cameras, skeleton, min_confidence);
    });
}

KeypointChoiceData SessionReader::load_keypoint_choice_data(
    std::string const& sequence_id, std::map<std::string, Camera> const& cameras,
    Skeleton const& skeleton, int person_id, double window_start_s, double window_end_s) {
    auto job = build_sync_job(sequence_id, cameras);
    return legacy_reader_result([&] {
        return read_keypoint_choice_data({sequence_id,
                                          person_id,
                                          {},
                                          ObservationSource::KeypointCandidates,
                                          window(window_start_s, window_end_s)},
                                         job.get(), cameras, skeleton);
    });
}

}  // namespace posetrak
