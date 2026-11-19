// SPDX-FileCopyrightText: 2026 Harri Kaimio
// SPDX-License-Identifier: Apache-2.0
#include <posetrak/db/sync_repository.hpp>

#include <nlohmann/json.hpp>

#include <algorithm>
#include <set>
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

Json parse_timing_body(std::string const& text) {
    std::vector<std::set<std::string>> objects;
    return Json::parse(text, [&](int, Json::parse_event_t event, Json& value) {
        if (event == Json::parse_event_t::object_start)
            objects.emplace_back();
        else if (event == Json::parse_event_t::object_end)
            objects.pop_back();
        else if (event == Json::parse_event_t::key &&
                 !objects.back().insert(value.get<std::string>()).second)
            throw SyncLoadError("Duplicate stored timing key", "invalid_storage_encoding",
                                "$.storage");
        return true;
    });
}

Json timing_body(Json const& envelope, char const* schema,
                 std::initializer_list<char const*> sql_fields, bool interval = false) {
    if (!envelope.is_object() || envelope.size() != (interval ? 3u : 2u) ||
        envelope.value("schema", Json()) != schema || !envelope.contains("body") ||
        !envelope.at("body").is_object() ||
        (interval && (!envelope.contains("model_reference_present") ||
                      !envelope.at("model_reference_present").is_boolean())))
        throw SyncLoadError("Unsupported timing body envelope; explicit conversion required",
                            "invalid_storage_encoding", "$.storage");
    auto body = envelope.at("body");
    for (auto field : sql_fields)
        if (body.contains(field))
            throw SyncLoadError("Timing body repeats authoritative SQL fields",
                                "invalid_storage_encoding", "$.storage");
    return body;
}

std::shared_ptr<TimeMap const> load_policy_map(sqlite3* db, std::string const& config,
                                               SyncLoadMetrics& metrics, bool base_only = false) {
    auto header = policy_rows(
        db,
        "SELECT schema_id,policy_json,metadata_json FROM sync_map_policies WHERE sync_config_id=?",
        {config});
    if (header.size() != 1)
        throw std::runtime_error("Missing required time-map policy");
    ++metrics.map_loads;
    Json doc = Json::parse(header[0][2].get<std::string>());
    doc.update(Json::parse(header[0][1].get<std::string>()));
    doc["schema"] = header[0][0];
    doc["videos"] = Json::object();
    for (auto const& row : policy_rows(db,
                                       "SELECT shot_video_id,ledger_id,metadata_json FROM "
                                       "sync_map_videos WHERE sync_config_id=?",
                                       {config})) {
        auto id = row[0].get<std::string>();
        auto video = Json::parse(row[2].get<std::string>());
        auto ledgers =
            policy_rows(db, "SELECT payload_json,source_sha256 FROM sync_frame_ledgers WHERE id=?",
                        {row[1].get<std::string>()});
        if (ledgers.size() != 1)
            throw std::runtime_error("Missing canonical frame ledger");
        ++metrics.ledger_parses;
        video["ledger"] = Json::parse(ledgers[0][0].get<std::string>());
        if (video["ledger"]["id"] != row[1] || video["ledger"]["source_sha256"] != ledgers[0][1])
            throw SyncLoadError("Canonical frame ledger identity mismatch", "invalid_binding");
        video["ledger"]["translations"] = Json::array();
        for (auto const& translation_id : video.value("_ledger_translation_ids", Json::array())) {
            auto translations =
                policy_rows(db, "SELECT payload_json FROM sync_index_translations WHERE id=?",
                            {translation_id.get<std::string>()});
            if (translations.size() != 1)
                throw std::runtime_error("Missing qualified frame translation");
            video["ledger"]["translations"].push_back(
                Json::parse(translations[0][0].get<std::string>()));
        }
        video.erase("_ledger_translation_ids");
        video["models"] = Json::array();
        video["intervals"] = Json::array();
        for (auto const& m :
             policy_rows(db,
                         "SELECT model_id,pts_segment,payload_json FROM sync_clock_models WHERE "
                         "sync_config_id=? AND shot_video_id=? ORDER BY rowid",
                         {config, id})) {
            auto envelope = parse_timing_body(m[2].get<std::string>());
            auto model =
                timing_body(envelope, "posetrak.sync-model-body.v1", {"id", "pts_segment"});
            model["id"] = m[0];
            model["pts_segment"] = m[1];
            video["models"].push_back(model);
        }
        for (auto const& i : policy_rows(
                 db,
                 "SELECT first_frame,end_frame,model_id,support,payload_json FROM "
                 "sync_time_intervals WHERE sync_config_id=? AND shot_video_id=? ORDER BY ordinal",
                 {config, id})) {
            auto envelope = parse_timing_body(i[4].get<std::string>());
            auto interval =
                timing_body(envelope, "posetrak.sync-interval-body.v2",
                            {"first_frame", "end_frame", "model_id", "support_kind"}, true);
            interval["first_frame"] = i[0];
            interval["end_frame"] = i[1];
            interval["support_kind"] = i[3];
            if (envelope.at("model_reference_present").get<bool>())
                interval["model_id"] = i[2];
            else if (!i[2].is_null())
                throw SyncLoadError("Invalid model-reference presence", "invalid_storage_encoding",
                                    "$.storage");
            video["intervals"].push_back(interval);
        }
        doc["videos"][id] = video;
    }
    auto provenance = doc.value("provenance", Json::object());
    if (provenance.value("refinement_overlay", false)) {
        if (base_only)
            throw std::runtime_error("A refinement parent must be a base time map");
        auto parent_id = provenance.at("parent_sync_config_id").get<std::string>();
        auto owners = policy_rows(db, "SELECT shot_id,format FROM sync_configs WHERE id IN (?,?)",
                                  {config, parent_id});
        if (owners.size() != 2 || owners[0] != owners[1] || owners[0][1] != "policy-time-map-v2")
            throw std::runtime_error("Refinement parent must belong to the same capture");
        auto base = load_policy_map(db, parent_id, metrics, true)->document();
        for (auto const& [id, overlay] : doc["videos"].items()) {
            auto& video = base.at("videos").at(id);
            if (overlay["ledger"] != video["ledger"] || overlay["models"] != video["models"])
                throw std::runtime_error("Refinement changes the native ledger or parent clock");
            auto& intervals = video["intervals"];
            for (auto const& replacement : overlay["intervals"]) {
                auto first = replacement["first_frame"].get<int>();
                auto end = replacement["end_frame"].get<int>();
                auto container =
                    std::find_if(intervals.begin(), intervals.end(), [&](auto const& row) {
                        return row["first_frame"] <= first && first < end &&
                               row["end_frame"] >= end;
                    });
                if (container == intervals.end() || replacement["support_kind"] != "observed" ||
                    (*container)["support_kind"] == "observed" ||
                    (*container)["model_id"] != replacement["model_id"])
                    throw std::runtime_error(
                        "Refinement must replace only unsupported parent evidence");
                auto old = *container;
                auto offset = std::distance(intervals.begin(), container);
                intervals.erase(container);
                if (old["first_frame"] < first) {
                    auto left = old;
                    left["end_frame"] = first;
                    intervals.insert(intervals.begin() + offset++, left);
                }
                intervals.insert(intervals.begin() + offset++, replacement);
                if (old["end_frame"] > end) {
                    old["first_frame"] = end;
                    intervals.insert(intervals.begin() + offset, old);
                }
            }
        }
        base["provenance"] = std::move(provenance);
        doc = std::move(base);
    }
    return std::make_shared<TimeMap>(std::move(doc), config);
}

}  // namespace

namespace {
std::string format_name(SyncFormat format) {
    if (format == SyncFormat::PolicyRecordingMap)
        return "policy-recording-map-v1";
    return format == SyncFormat::LegacyAnchors ? "legacy-anchors" : "policy-time-map-v2";
}
}  // namespace
UnsupportedSyncFormat::UnsupportedSyncFormat(std::string const& config, std::string const& actual,
                                             std::string const& requested,
                                             std::string const& consumer)
    : SyncLoadError(consumer.empty()
                        ? "Unsupported sync configuration format: " + actual + " for " + config
                        : consumer +
                              " requires a validated native frame-index producer for policy timing",
                    "unsupported_format", "$.format"),
      config_(config),
      actual_(actual),
      requested_(requested),
      consumer_(consumer) {}

SyncConfigSummary SyncConfigRepository::inspect(std::string const& config) const try {
    auto columns = policy_rows(db_, "PRAGMA table_info(sync_configs)", {});
    bool has_format =
        std::any_of(columns.begin(), columns.end(), [](auto const& r) { return r[1] == "format"; });
    auto sql = std::string("SELECT shot_id,") + (has_format ? "format" : "'legacy-anchors'") +
               " FROM sync_configs WHERE id=?";
    auto rows = policy_rows(db_, sql.c_str(), {config});
    if (rows.size() != 1)
        throw SyncLoadError("Unknown sync configuration", "unknown_config");
    SyncFormat format;
    if (rows[0][1] == "legacy-anchors")
        format = SyncFormat::LegacyAnchors;
    else if (rows[0][1] == "policy-time-map-v2")
        format = SyncFormat::PolicyTimeMap;
    else if (rows[0][1] == "policy-recording-map-v1")
        format = SyncFormat::PolicyRecordingMap;
    else
        throw UnsupportedSyncFormat(config, rows[0][1].is_string() ? rows[0][1].get<std::string>()
                                                                   : rows[0][1].dump());
    return {config, rows[0][0].get<std::string>(), format};
} catch (SyncLoadError const&) {
    throw;
} catch (std::exception const& e) {
    throw SyncLoadError(e.what(), "invalid_storage");
}
LegacyConfig SyncConfigRepository::legacy(SyncConfigSummary const& header) try {
    LegacyConfigData data{header.config_id, header.capture_id, {}};
    auto rows = policy_rows(
        db_,
        "SELECT sp.camera_instance_id,sp.shot_video_id,sp.video_frame,sp.timestamp_s,sv.actual_fps "
        "FROM sync_points sp JOIN capture_videos sv ON sv.id=sp.shot_video_id "
        "WHERE sp.sync_config_id=? ORDER BY sp.video_frame ASC",
        {header.config_id});
    for (auto const& row : rows)
        data.anchors.push_back(
            {row[0].get<std::string>(),
             row[1].get<std::string>(),
             {static_cast<std::uint32_t>(row[2].get<int>()), row[3].get<double>()},
             (row[4].is_null() ? 0. : row[4].get<double>())});
    return LegacyConfig(std::move(data));
} catch (SyncLoadError const&) {
    throw;
} catch (std::exception const& e) {
    throw SyncLoadError(e.what(), "invalid_storage");
}
PolicyConfig SyncConfigRepository::policy(SyncConfigSummary const& header,
                                          ConsumerRequirements const& requirements) try {
    auto clock = load_policy_map(db_, header.config_id, *metrics_);
    for (auto const& cap : clock->snapshot()->required_capabilities)
        if (std::find(requirements.capabilities.begin(), requirements.capabilities.end(), cap) ==
            requirements.capabilities.end())
            throw SyncLoadError("Consumer lacks required timing capabilities",
                                "unsupported_capability");
    for (auto const& video : clock->videos()) {
        auto rows = policy_rows(
            db_,
            "SELECT shot_id,camera_instance_id,camera_mode_id,first_video_frame,last_video_frame "
            "FROM capture_videos WHERE id=?",
            {video.video_id});
        if (rows.size() != 1 || rows[0][0] != header.capture_id ||
            rows[0][1] != video.camera_id.value_or("") ||
            (video.mode_id && rows[0][2] != *video.mode_id) || rows[0][3].get<int>() > 0 ||
            rows[0][4].get<std::int64_t>() <
                static_cast<std::int64_t>(video.ledger.value().frames.size()) - 1)
            throw SyncLoadError("Policy capture/video/camera association mismatch",
                                "invalid_binding");
        if (!requirements.reference_id && !requirements.reference_kind && !requirements.epoch_id)
            continue;
        for (auto const& interval : video.intervals) {
            auto const& range = interval.value();
            if (!range.model_id)
                continue;
            bool usable = false;
            for (int n = range.first_frame; n < range.end_frame && !usable; ++n)
                usable =
                    clock->estimate_frame(clock->canonical_address(video.video_id, n)).usable();
            if (!usable)
                continue;
            auto model = std::find_if(video.models.begin(), video.models.end(), [&](auto const& m) {
                return m.value().id == *range.model_id;
            });
            auto const& ref = model->value().reference.value();
            if ((requirements.reference_id && ref.id != *requirements.reference_id) ||
                (requirements.reference_kind && ref.kind != *requirements.reference_kind))
                throw SyncReferenceError("Required physical reference mismatch",
                                         "reference_mismatch");
            if (requirements.epoch_id &&
                ref.epoch.epoch_id != EpochIdentity(*requirements.epoch_id))
                throw SyncReferenceError("Required emission epoch mismatch", "epoch_mismatch");
        }
    }
    return PolicyConfig({header.config_id, header.capture_id, std::move(clock)});
} catch (SyncLoadError const&) {
    throw;
} catch (std::exception const& error) {
    throw SyncLoadError(error.what(), "invalid_storage");
}
SyncConfig SyncConfigRepository::load(std::string const& id,
                                      ConsumerRequirements const& requirements) {
    auto header = inspect(id);
    if (header.format == SyncFormat::LegacyAnchors)
        return legacy(header);
    if (header.format == SyncFormat::PolicyRecordingMap)
        return load_recording_policy(db_, policy(header, requirements), requirements);
    return policy(header, requirements);
}
RecordingPolicyConfig
SyncConfigRepository::load_recording(std::string const& id,
                                     ConsumerRequirements const& requirements) try {
    auto header = inspect(id);
    if (header.format != SyncFormat::PolicyRecordingMap)
        throw UnsupportedSyncFormat(id, format_name(header.format), "policy-recording-map-v1");
    return load_recording_policy(db_, policy(header, requirements), requirements);
} catch (SyncLoadError const&) {
    throw;
} catch (std::exception const& error) {
    throw SyncLoadError(error.what(), "invalid_storage");
}
LegacyConfig SyncConfigRepository::load_legacy(std::string const& id, std::string const& consumer) {
    if (consumer.empty())
        throw std::invalid_argument("A legacy consumer name is required");
    auto header = inspect(id);
    if (header.format != SyncFormat::LegacyAnchors)
        throw UnsupportedSyncFormat(id, format_name(header.format), "legacy-anchors", consumer);
    return legacy(header);
}
PolicyConfig SyncConfigRepository::load_policy(std::string const& id,
                                               ConsumerRequirements const& requirements) {
    auto header = inspect(id);
    if (header.format != SyncFormat::PolicyTimeMap)
        throw UnsupportedSyncFormat(id, format_name(header.format), "policy-time-map-v2");
    return policy(header, requirements);
}
}  // namespace posetrak
