// SPDX-FileCopyrightText: 2026 Harri Kaimio
// SPDX-License-Identifier: Apache-2.0
#include <posetrak/core/chapter_boundary_wire.hpp>
#include <posetrak/db/sync_repository.hpp>

#include <nlohmann/json.hpp>

#include <set>

namespace posetrak {
namespace {
using J = nlohmann::json;
using Rows = std::vector<std::vector<J>>;
Rows rows(sqlite3* db, std::string const& sql, std::vector<std::string> const& args) {
    sqlite3_stmt* raw = nullptr;
    if (sqlite3_prepare_v2(db, sql.c_str(), -1, &raw, nullptr) != SQLITE_OK)
        throw SyncLoadError(sqlite3_errmsg(db), "invalid_storage");
    std::unique_ptr<sqlite3_stmt, decltype(&sqlite3_finalize)> statement(raw, sqlite3_finalize);
    for (std::size_t i = 0; i < args.size(); ++i)
        sqlite3_bind_text(raw, static_cast<int>(i + 1), args[i].c_str(), -1, SQLITE_TRANSIENT);
    Rows result;
    int rc;
    while ((rc = sqlite3_step(raw)) == SQLITE_ROW) {
        std::vector<J> r;
        for (int i = 0; i < sqlite3_column_count(raw); ++i) {
            switch (sqlite3_column_type(raw, i)) {
                case SQLITE_NULL:
                    r.push_back(nullptr);
                    break;
                case SQLITE_INTEGER:
                    r.push_back(sqlite3_column_int64(raw, i));
                    break;
                case SQLITE_FLOAT:
                    r.push_back(sqlite3_column_double(raw, i));
                    break;
                default:
                    r.push_back(
                        std::string(reinterpret_cast<char const*>(sqlite3_column_text(raw, i))));
            }
        }
        result.push_back(std::move(r));
    }
    if (rc != SQLITE_DONE)
        throw SyncLoadError(sqlite3_errmsg(db), "invalid_storage");
    return result;
}
void require(bool value, std::string const& message, std::string code = "invalid_binding") {
    if (!value)
        throw SyncLoadError(message, std::move(code));
}
J parse_body(std::string const& text) {
    std::vector<std::set<std::string>> objects;
    return J::parse(text, [&](int, J::parse_event_t event, J& value) {
        if (event == J::parse_event_t::object_start)
            objects.emplace_back();
        else if (event == J::parse_event_t::object_end)
            objects.pop_back();
        else if (event == J::parse_event_t::key &&
                 !objects.back().insert(value.get<std::string>()).second)
            throw SyncLoadError("Duplicate boundary evidence key", "invalid_storage_encoding");
        return true;
    });
}
J optional(auto const& value) {
    return value ? J(*value) : J();
}
constexpr char proof_columns[] =
    "recording_id,left_position,right_position,evidence_kind,status,reason_code,verifier_version,"
    "profile_version,reference_key,emission_epoch_key,delta_lower,delta_upper,missing_min,missing_"
    "max,uncertainty_kind,evidence_sha256";
std::vector<std::string> const columns = {
    "recording_id",  "left_position",      "right_position",   "evidence_kind",
    "status",        "reason_code",        "verifier_version", "profile_version",
    "reference_key", "emission_epoch_key", "delta_lower",      "delta_upper",
    "missing_min",   "missing_max",        "uncertainty_kind", "evidence_sha256"};
std::set<std::string> const input_columns = {
    "recording_id",     "left_position",   "right_position",  "evidence_kind",
    "verifier_version", "profile_version", "uncertainty_kind"};

BoundaryDecision load_proof(sqlite3* db, std::string const& id, RecordingIndex const& index,
                            std::map<std::string, std::string> const& hashes,
                            TimeMap const& timeline, std::int64_t left, std::int64_t right) {
    auto stored = rows(db,
                       std::string("SELECT ") + proof_columns +
                           " FROM recording_boundary_verifications WHERE id=?",
                       {id});
    require(stored.size() == 1, "Missing selected recording proof", "missing_boundary");
    J normalized = J::object();
    for (std::size_t i = 0; i < columns.size(); ++i)
        normalized[columns[i]] = stored[0][i];
    require(normalized["recording_id"] == index.address(0).recording_id &&
                normalized["left_position"] == left && normalized["right_position"] == right,
            "Recording proof selection scope mismatch");
    auto payload = rows(
        db, "SELECT payload_json FROM recording_boundary_evidence WHERE verification_id=?", {id});
    require(payload.size() == 1, "Missing boundary evidence body", "missing_boundary");
    J wire = parse_body(payload[0][0].get<std::string>());
    for (auto const& name : input_columns)
        require(!wire.contains(name), "Boundary body repeats normalized input");
    for (auto const& name :
         {"index_space_id", "status", "reason_code", "delta_lower", "delta_upper", "missing_min",
          "missing_max", "evidence_sha256", "reference_key", "emission_epoch_key"})
        require(!wire.contains(name), "Boundary body repeats normalized proof state");
    for (auto const& name : input_columns)
        wire[name] = normalized[name];
    wire["index_space_id"] = index.address(0).index_space_id;
    auto evidence =
        boundary_from_wire(wire, index, hashes, normalized["evidence_sha256"],
                           normalized["profile_version"], normalized["verifier_version"]);
    auto decision = classify_boundary(evidence);
    require(normalized["status"] == decision.status &&
                normalized["reason_code"] == decision.reason_code &&
                normalized["reference_key"] == optional(evidence.reference_key) &&
                normalized["emission_epoch_key"] == optional(evidence.emission_epoch_key) &&
                normalized["delta_lower"] == optional(decision.delta_lower) &&
                normalized["delta_upper"] == optional(decision.delta_upper) &&
                normalized["missing_min"] == optional(decision.missing_min) &&
                normalized["missing_max"] == optional(decision.missing_max),
            "Compiled boundary columns contradict input evidence");
    require(canonical_content_id(J{{"schema", "posetrak.chapter-boundary-compiler.v1"},
                                   {"columns", normalized}}) == id,
            "Recording proof digest mismatch");
    if (decision.status == "supported") {
        auto parts = index.split_range(0, index.frame_count());
        for (auto const& endpoint :
             std::vector<std::pair<std::int64_t, std::optional<BoundaryInterval>>>{
                 {parts[left].global_end - 1, evidence.left_interval},
                 {parts[right].global_first, evidence.right_interval}}) {
            auto address = index.locate(index.address(endpoint.first));
            auto estimate = timeline.estimate_frame(timeline.canonical_address(
                address.video_id, static_cast<int>(address.local_ordinal)));
            require(estimate.usable() && endpoint.second &&
                        endpoint.second->lower <= *estimate.time_s() &&
                        *estimate.time_s() <= endpoint.second->upper,
                    "Child clock contradicts boundary endpoint evidence", "contradictory_evidence");
            auto const& models = timeline.video(address.video_id)->models;
            auto model = std::find_if(models.begin(), models.end(), [&](auto const& m) {
                return m.value().id == *estimate.value().model_id;
            });
            require(model != models.end() &&
                        model->value().reference.value().id == *evidence.reference_key &&
                        model->value().reference.value().epoch.epoch_id ==
                            EpochIdentity(*evidence.emission_epoch_key),
                    "Clock reference/epoch differs from boundary proof", "reference_mismatch");
        }
    }
    return decision;
}
}  // namespace

ConsumerRequirements recording_requirements() {
    ConsumerRequirements result;
    result.capabilities.push_back("camera-recordings-v1");
    result.capabilities.push_back("boundary-support-v1");
    return result;
}

RecordingPolicyConfig load_recording_policy(sqlite3* db, PolicyConfig const& base,
                                            ConsumerRequirements const& requirements) {
    for (auto const& cap : recording_requirements().capabilities)
        require(std::find(requirements.capabilities.begin(), requirements.capabilities.end(),
                          cap) != requirements.capabilities.end(),
                "Consumer lacks recording timing capabilities", "unsupported_capability");
    auto const& b = base.value();
    RecordingPolicyConfigData result{b.config_id, b.capture_id, b.clock, {}, {}};
    auto groups = rows(db,
                       "SELECT DISTINCT recording_id FROM sync_recording_policies WHERE "
                       "sync_config_id=? ORDER BY recording_id",
                       {b.config_id});
    require(!groups.empty(), "Recording configuration has no selections", "missing_recording");
    std::set<std::string> covered, cameras;
    for (auto const& group : groups) {
        auto id = group[0].get<std::string>();
        auto header =
            rows(db,
                 "SELECT capture_id,camera_instance_id,identity_version,index_space_id,frame_count "
                 "FROM camera_recordings WHERE id=?",
                 {id});
        require(header.size() == 1 && header[0][0] == b.capture_id &&
                    header[0][2] == "posetrak.camera-recording.v1",
                "Recording owner/version mismatch");
        auto camera = header[0][1].get<std::string>(), space = header[0][3].get<std::string>();
        require(cameras.insert(camera).second, "Multiple recordings for one camera",
                "ambiguous_producer");
        auto records =
            rows(db,
                 "SELECT position,source_video_id,ledger_id,width,height,global_first,global_end "
                 "FROM recording_chapters WHERE recording_id=? ORDER BY position",
                 {id});
        require(records.size() > 1, "Recording edge selection requires multiple chapters");
        std::vector<RecordingChapter> chapters;
        std::map<std::string, std::string> hashes;
        J identities = J::array(), counts = J::array();
        std::int64_t first = 0;
        std::optional<std::pair<J, J>> mode;
        for (std::size_t n = 0; n < records.size(); ++n) {
            auto const& r = records[n];
            auto vid = r[1].get<std::string>();
            auto video = b.clock->video(vid);
            require(video && video->camera_id == camera && r[0] == n &&
                        r[2] == video->ledger.value().id && r[5] == first,
                    "Recording membership/segment mismatch");
            auto const& ledger = video->ledger.value();
            require(covered.insert(vid).second, "Source selected more than once",
                    "ambiguous_producer");
            auto length = static_cast<std::int64_t>(ledger.frames.size());
            require(length > 0 && first <= std::numeric_limits<int>::max() - length,
                    "Recording exceeds consumer ordinal limit", "unsupported_range");
            require(r[6] == first + length, "Incomplete recording segment map");
            auto view =
                rows(db,
                     "SELECT "
                     "v.camera_mode_id,v.intrinsics_calibration_id,m.width_px,m.height_px,v.first_"
                     "video_frame,v.last_video_frame,v.sha256,v.shot_id FROM capture_videos v JOIN "
                     "camera_modes m ON m.id=v.camera_mode_id WHERE v.id=?",
                     {vid});
            require(view.size() == 1 && view[0][2] == r[3] && view[0][3] == r[4],
                    "Recording native view mismatch", "producer_transform");
            require(view[0][4] == 0 && view[0][5] == length - 1 && view[0][7] == b.capture_id &&
                        (view[0][6].is_null() || view[0][6] == ledger.source_sha256),
                    "Recording child source bounds/hash mismatch", "source_mismatch");
            auto current = std::pair{view[0][0], view[0][1]};
            require(!mode || *mode == current,
                    "Recording chapters change camera mode or intrinsics", "producer_transform");
            mode = current;
            RecordingChapter chapter{vid, ledger.id, ledger.transform_id, {}};
            for (auto const& f : ledger.frames) {
                auto separator = f.time_base.find('/');
                auto numerator = std::stoll(f.time_base.substr(0, separator));
                auto denominator = separator == std::string::npos
                                       ? 1
                                       : std::stoll(f.time_base.substr(separator + 1));
                chapter.frames.push_back({f.pts, numerator, denominator, f.pts_segment});
            }
            hashes[vid] = ledger.source_sha256;
            chapters.push_back(std::move(chapter));
            identities.push_back(J{{"source_video_id", vid},
                                   {"ledger_id", ledger.id},
                                   {"width", r[3]},
                                   {"height", r[4]},
                                   {"coordinate_domain", "native-distorted-pixels"}});
            counts.push_back(length);
            first += length;
        }
        require(header[0][4] == first, "Recording frame count mismatch");
        require(canonical_content_id(J{{"schema", "posetrak.camera-recording.v1"},
                                       {"capture_id", b.capture_id},
                                       {"camera_instance_id", camera},
                                       {"chapters", identities}}) == id,
                "Recording manifest digest mismatch");
        require(canonical_content_id(J{{"schema", "posetrak.recording-index.v1"},
                                       {"recording_id", id},
                                       {"counts", counts}}) == space,
                "Recording index-space digest mismatch");
        auto index = std::make_shared<RecordingIndex const>(id, space, std::move(chapters));
        auto edges =
            rows(db,
                 "SELECT left_position,right_position,verification_id FROM sync_recording_policies "
                 "WHERE sync_config_id=? AND recording_id=? ORDER BY left_position",
                 {b.config_id, id});
        require(edges.size() + 1 == records.size(), "Incomplete boundary selection",
                "missing_boundary");
        auto selection = std::make_shared<RecordingSelectionData>();
        selection->camera_id = camera;
        selection->index = index;
        for (std::size_t n = 0; n < edges.size(); ++n) {
            require(edges[n][0] == n && edges[n][1] == n + 1, "Nonadjacent boundary selection");
            selection->boundaries.push_back(
                load_proof(db, edges[n][2], *index, hashes, *b.clock, n, n + 1));
        }
        result.selections.push_back(std::move(selection));
    }
    for (auto const& video : b.clock->videos()) {
        if (covered.contains(video.video_id))
            continue;
        auto count = std::count_if(b.clock->videos().begin(), b.clock->videos().end(),
                                   [&](auto const& v) { return v.camera_id == video.camera_id; });
        require(video.camera_id && count == 1 && !cameras.contains(*video.camera_id),
                "Chaptered camera lacks recording selection", "missing_recording");
        result.file_video_ids.push_back(video.video_id);
    }
    return RecordingPolicyConfig(std::move(result));
}
}  // namespace posetrak
