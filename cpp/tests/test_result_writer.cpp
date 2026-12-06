// SPDX-FileCopyrightText: 2026 Harri Kaimio
//
// SPDX-License-Identifier: Apache-2.0

#include <posetrak/db/result_writer.hpp>

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <sqlite3.h>

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <limits>
#include <stdexcept>
#include <thread>
#include <vector>

using namespace posetrak;
using Catch::Matchers::WithinAbs;

namespace {

namespace fs = std::filesystem;

void exec_sql(sqlite3* db, std::string const& sql) {
    char* errmsg = nullptr;
    if (sqlite3_exec(db, sql.c_str(), nullptr, nullptr, &errmsg) != SQLITE_OK) {
        std::string err = errmsg ? errmsg : "unknown";
        sqlite3_free(errmsg);
        throw std::runtime_error("exec_sql failed: " + err + " (" + sql + ")");
    }
}

std::vector<uint8_t> encode_doubles(std::vector<double> const& v) {
    std::vector<uint8_t> buf(v.size() * sizeof(double));
    std::memcpy(buf.data(), v.data(), buf.size());
    return buf;
}

std::vector<double> decode_doubles(void const* blob, int n_bytes) {
    std::vector<double> out(static_cast<size_t>(n_bytes) / sizeof(double));
    std::memcpy(out.data(), blob, out.size() * sizeof(double));
    return out;
}

/// Minimal DB with just the two tables patch_frame() touches, plus one
/// pre-existing tracking_results row to patch. is_smoothed=0 row has both
/// state and cov_diag; is_smoothed=1 row has state but a NULL cov_diag,
/// mirroring write_smoothed_frame()'s "empty MatrixXd -> NULL" convention.
fs::path make_fixture_db(fs::path const& path, std::string const& run_id, int person_id, int step,
                         std::vector<double> const& state, std::vector<double> const& cov_diag) {
    if (fs::exists(path))
        fs::remove(path);

    sqlite3* db = nullptr;
    REQUIRE(sqlite3_open_v2(path.string().c_str(), &db, SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE,
                            nullptr) == SQLITE_OK);
    exec_sql(db, "PRAGMA foreign_keys=ON;");

    exec_sql(db, R"(
        CREATE TABLE tracking_runs (
            id TEXT PRIMARY KEY, observation_sequence_id TEXT NOT NULL,
            tracker_config_id TEXT NOT NULL, skeleton_id TEXT NOT NULL,
            extrinsic_calibration_id TEXT, sync_config_id TEXT,
            ran_at TEXT NOT NULL, posetrak_version TEXT,
            active_camera_ids TEXT, marker_names TEXT,
            status TEXT NOT NULL DEFAULT 'complete', completed_at TEXT, failure TEXT
        );
    )");
    exec_sql(db, R"(
        CREATE TABLE run_progress (run_id TEXT PRIMARY KEY, updated_at TEXT NOT NULL);
    )");
    exec_sql(db, R"(
        CREATE TABLE tracking_results (
            run_id TEXT NOT NULL REFERENCES tracking_runs(id),
            person_id INTEGER NOT NULL, tracker_step INTEGER NOT NULL,
            is_smoothed INTEGER NOT NULL DEFAULT 0, timestamp_s REAL NOT NULL,
            tracking_lost INTEGER NOT NULL, n_inlier_observations INTEGER,
            cov_condition_number REAL, nis_value REAL, nis_dof INTEGER,
            state BLOB, cov_diag BLOB,
            PRIMARY KEY (run_id, person_id, tracker_step, is_smoothed)
        );
    )");
    exec_sql(db, R"(
        CREATE TABLE tracking_run_stages (
            run_id TEXT NOT NULL REFERENCES tracking_runs(id),
            person_id INTEGER NOT NULL, group_name TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'pending'
                CHECK (status IN ('pending', 'running', 'complete', 'stale')),
            started_at TEXT, completed_at TEXT,
            PRIMARY KEY (run_id, person_id, group_name)
        );
    )");

    exec_sql(db,
             "INSERT INTO tracking_runs (id,observation_sequence_id,tracker_config_id,"
             "skeleton_id,ran_at) VALUES ('" +
                 run_id + "','seq1','tc1','skel1','2026-01-01');");

    auto state_blob = encode_doubles(state);
    sqlite3_stmt* stmt = nullptr;
    std::string sql =
        "INSERT INTO tracking_results (run_id,person_id,tracker_step,is_smoothed,timestamp_s,"
        "tracking_lost,state,cov_diag) VALUES (?,?,?,0,0.0,0,?,?)";
    sqlite3_prepare_v2(db, sql.c_str(), -1, &stmt, nullptr);
    sqlite3_bind_text(stmt, 1, run_id.c_str(), -1, SQLITE_STATIC);
    sqlite3_bind_int(stmt, 2, person_id);
    sqlite3_bind_int(stmt, 3, step);
    sqlite3_bind_blob(stmt, 4, state_blob.data(), static_cast<int>(state_blob.size()),
                      SQLITE_TRANSIENT);
    auto cov_blob = encode_doubles(cov_diag);
    if (!cov_diag.empty()) {
        sqlite3_bind_blob(stmt, 5, cov_blob.data(), static_cast<int>(cov_blob.size()),
                          SQLITE_TRANSIENT);
    } else {
        sqlite3_bind_null(stmt, 5);
    }
    REQUIRE(sqlite3_step(stmt) == SQLITE_DONE);
    sqlite3_finalize(stmt);

    // Smoothed-family row: state present, cov_diag NULL (as write_smoothed_frame() would
    // produce when covariance is unavailable).
    sql =
        "INSERT INTO tracking_results (run_id,person_id,tracker_step,is_smoothed,timestamp_s,"
        "tracking_lost,state,cov_diag) VALUES (?,?,?,1,0.0,0,?,NULL)";
    sqlite3_prepare_v2(db, sql.c_str(), -1, &stmt, nullptr);
    sqlite3_bind_text(stmt, 1, run_id.c_str(), -1, SQLITE_STATIC);
    sqlite3_bind_int(stmt, 2, person_id);
    sqlite3_bind_int(stmt, 3, step);
    sqlite3_bind_blob(stmt, 4, state_blob.data(), static_cast<int>(state_blob.size()),
                      SQLITE_TRANSIENT);
    REQUIRE(sqlite3_step(stmt) == SQLITE_DONE);
    sqlite3_finalize(stmt);

    sqlite3_close(db);
    return path;
}

std::vector<double> read_row(fs::path const& path, std::string const& run_id, int person_id,
                             int step, int is_smoothed, std::vector<double>* cov_out = nullptr,
                             bool* cov_is_null_out = nullptr) {
    sqlite3* db = nullptr;
    REQUIRE(sqlite3_open_v2(path.string().c_str(), &db, SQLITE_OPEN_READONLY, nullptr) ==
            SQLITE_OK);
    sqlite3_stmt* stmt = nullptr;
    std::string sql =
        "SELECT state, cov_diag FROM tracking_results WHERE run_id=? AND person_id=? AND "
        "tracker_step=? AND is_smoothed=?";
    sqlite3_prepare_v2(db, sql.c_str(), -1, &stmt, nullptr);
    sqlite3_bind_text(stmt, 1, run_id.c_str(), -1, SQLITE_STATIC);
    sqlite3_bind_int(stmt, 2, person_id);
    sqlite3_bind_int(stmt, 3, step);
    sqlite3_bind_int(stmt, 4, is_smoothed);
    REQUIRE(sqlite3_step(stmt) == SQLITE_ROW);
    auto state = decode_doubles(sqlite3_column_blob(stmt, 0), sqlite3_column_bytes(stmt, 0));
    if (cov_is_null_out)
        *cov_is_null_out = sqlite3_column_type(stmt, 1) == SQLITE_NULL;
    if (cov_out)
        *cov_out = decode_doubles(sqlite3_column_blob(stmt, 1), sqlite3_column_bytes(stmt, 1));
    sqlite3_finalize(stmt);
    sqlite3_close(db);
    return state;
}

// ---------------------------------------------------------------------------
// tracking_obs_results / patch_obs_results fixtures
// ---------------------------------------------------------------------------

constexpr int kObsFields = 8;

/// Builds a NaN-filled obs_blob (pad field defaulted to 0.0), matching
/// write_obs_results()'s initial fill before any per-observation slots are set.
std::vector<float> make_nan_obs_blob(int n_cams, int n_markers) {
    std::vector<float> blob(static_cast<size_t>(n_cams) * static_cast<size_t>(n_markers) *
                                kObsFields,
                            std::numeric_limits<float>::quiet_NaN());
    for (int c = 0; c < n_cams; ++c)
        for (int m = 0; m < n_markers; ++m)
            blob[static_cast<size_t>((c * n_markers + m) * kObsFields + 7)] = 0.0f;
    return blob;
}

void set_obs_slot(std::vector<float>& blob, int n_markers, int c, int m, float ax, float ay,
                  float px, float py, float mahal = 0.0f, float used = 1.0f, float outlier = 0.0f,
                  float pad = 0.0f) {
    float* slot = blob.data() + (c * n_markers + m) * kObsFields;
    slot[0] = ax;
    slot[1] = ay;
    slot[2] = px;
    slot[3] = py;
    slot[4] = mahal;
    slot[5] = used;
    slot[6] = outlier;
    slot[7] = pad;
}

/// Minimal DB with tracking_runs (active_camera_ids/marker_names populated,
/// unless left null via active_camera_ids_json/marker_names_json == "") and a
/// pre-existing tracking_obs_results row holding @p initial_blob.
fs::path make_obs_fixture_db(fs::path const& path, std::string const& run_id, int person_id,
                             int step, std::string const& active_camera_ids_json,
                             std::string const& marker_names_json,
                             std::vector<float> const& initial_blob) {
    if (fs::exists(path))
        fs::remove(path);

    sqlite3* db = nullptr;
    REQUIRE(sqlite3_open_v2(path.string().c_str(), &db, SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE,
                            nullptr) == SQLITE_OK);
    exec_sql(db, "PRAGMA foreign_keys=ON;");

    exec_sql(db, R"(
        CREATE TABLE tracking_runs (
            id TEXT PRIMARY KEY, observation_sequence_id TEXT NOT NULL,
            tracker_config_id TEXT NOT NULL, skeleton_id TEXT NOT NULL,
            extrinsic_calibration_id TEXT, sync_config_id TEXT,
            ran_at TEXT NOT NULL, posetrak_version TEXT,
            active_camera_ids TEXT, marker_names TEXT,
            status TEXT NOT NULL DEFAULT 'complete', completed_at TEXT, failure TEXT
        );
    )");
    exec_sql(db, R"(
        CREATE TABLE run_progress (run_id TEXT PRIMARY KEY, updated_at TEXT NOT NULL);
    )");
    exec_sql(db, R"(
        CREATE TABLE tracking_obs_results (
            run_id TEXT NOT NULL REFERENCES tracking_runs(id),
            person_id INTEGER NOT NULL,
            tracker_step INTEGER NOT NULL, obs_blob BLOB NOT NULL,
            PRIMARY KEY (run_id, person_id, tracker_step)
        );
    )");

    sqlite3_stmt* stmt = nullptr;
    std::string sql =
        "INSERT INTO tracking_runs (id,observation_sequence_id,tracker_config_id,skeleton_id,"
        "ran_at,active_camera_ids,marker_names) VALUES (?,'seq1','tc1','skel1','2026-01-01',?,?)";
    sqlite3_prepare_v2(db, sql.c_str(), -1, &stmt, nullptr);
    sqlite3_bind_text(stmt, 1, run_id.c_str(), -1, SQLITE_STATIC);
    if (!active_camera_ids_json.empty())
        sqlite3_bind_text(stmt, 2, active_camera_ids_json.c_str(), -1, SQLITE_TRANSIENT);
    else
        sqlite3_bind_null(stmt, 2);
    if (!marker_names_json.empty())
        sqlite3_bind_text(stmt, 3, marker_names_json.c_str(), -1, SQLITE_TRANSIENT);
    else
        sqlite3_bind_null(stmt, 3);
    REQUIRE(sqlite3_step(stmt) == SQLITE_DONE);
    sqlite3_finalize(stmt);

    sql =
        "INSERT INTO tracking_obs_results (run_id,person_id,tracker_step,obs_blob) "
        "VALUES (?,?,?,?)";
    sqlite3_prepare_v2(db, sql.c_str(), -1, &stmt, nullptr);
    sqlite3_bind_text(stmt, 1, run_id.c_str(), -1, SQLITE_STATIC);
    sqlite3_bind_int(stmt, 2, person_id);
    sqlite3_bind_int(stmt, 3, step);
    sqlite3_bind_blob(stmt, 4, initial_blob.data(),
                      static_cast<int>(initial_blob.size() * sizeof(float)), SQLITE_TRANSIENT);
    REQUIRE(sqlite3_step(stmt) == SQLITE_DONE);
    sqlite3_finalize(stmt);

    sqlite3_close(db);
    return path;
}

std::vector<float> read_obs_blob(fs::path const& path, std::string const& run_id, int person_id,
                                 int step) {
    sqlite3* db = nullptr;
    REQUIRE(sqlite3_open_v2(path.string().c_str(), &db, SQLITE_OPEN_READONLY, nullptr) ==
            SQLITE_OK);
    sqlite3_stmt* stmt = nullptr;
    std::string sql =
        "SELECT obs_blob FROM tracking_obs_results WHERE run_id=? AND person_id=? AND "
        "tracker_step=?";
    sqlite3_prepare_v2(db, sql.c_str(), -1, &stmt, nullptr);
    sqlite3_bind_text(stmt, 1, run_id.c_str(), -1, SQLITE_STATIC);
    sqlite3_bind_int(stmt, 2, person_id);
    sqlite3_bind_int(stmt, 3, step);
    REQUIRE(sqlite3_step(stmt) == SQLITE_ROW);
    int n_bytes = sqlite3_column_bytes(stmt, 0);
    std::vector<float> blob(static_cast<size_t>(n_bytes) / sizeof(float));
    std::memcpy(blob.data(), sqlite3_column_blob(stmt, 0), blob.size() * sizeof(float));
    sqlite3_finalize(stmt);
    sqlite3_close(db);
    return blob;
}

ObservationResult make_result(std::string const& marker_name, int camera_id,
                              Eigen::Vector2d const& actual, Eigen::Vector2d const& predicted,
                              double mahal = 1.0, bool is_outlier = false,
                              MeasurementMode mode = MeasurementMode::POSITION) {
    ObservationResult r;
    r.marker_name = marker_name;
    r.camera_id = camera_id;
    r.camera_frame_idx = 0;
    r.is_outlier = is_outlier;
    r.mahalanobis_distance = mahal;
    r.innovation = actual - predicted;
    r.predicted = predicted;
    r.actual = actual;
    r.mode = mode;
    return r;
}

}  // namespace

TEST_CASE("ResultWriter pins a new run to its selected sync config without changing prior runs",
          "[result_writer][sync_config]") {
    auto const path = fs::temp_directory_path() / "result_writer_sync_config.sqlite";
    make_fixture_db(path, "old-run", 0, 0, {}, {});
    sqlite3* db = nullptr;
    REQUIRE(sqlite3_open(path.string().c_str(), &db) == SQLITE_OK);
    exec_sql(db, "UPDATE tracking_runs SET sync_config_id='old-config' WHERE id='old-run'");
    sqlite3_close(db);
    auto read_config = [&](std::string const& run_id) {
        sqlite3* query_db = nullptr;
        REQUIRE(sqlite3_open_v2(path.string().c_str(), &query_db, SQLITE_OPEN_READONLY, nullptr) ==
                SQLITE_OK);
        sqlite3_stmt* stmt = nullptr;
        auto const sql = "SELECT sync_config_id FROM tracking_runs WHERE id='" + run_id + "'";
        REQUIRE(sqlite3_prepare_v2(query_db, sql.c_str(), -1, &stmt, nullptr) == SQLITE_OK);
        REQUIRE(sqlite3_step(stmt) == SQLITE_ROW);
        auto const* value = sqlite3_column_text(stmt, 0);
        std::string result = value ? reinterpret_cast<char const*>(value) : "<null>";
        sqlite3_finalize(stmt);
        sqlite3_close(query_db);
        return result;
    };

    std::string new_run_id;
    {
        std::map<std::string, Camera> cameras;
        Skeleton skeleton;
        ResultWriter writer(path.string(), "seq1", "skel1", "tracker", "extrinsics", "new-config",
                            0, cameras, skeleton);
        new_run_id = writer.run_id();
        CHECK(read_config("old-run") == "old-config");
        CHECK(read_config(new_run_id) == "new-config");
    }
    fs::remove(path);
}

// ---------------------------------------------------------------------------
// write_obs_results() -- streak-velocity-design.md §4's dual-Observation-
// per-slot fix (see observation-results-semantics.md).
// ---------------------------------------------------------------------------

TEST_CASE(
    "ResultWriter::write_obs_results: a single POSITION observation writes "
    "mode=0 into the pad field",
    "[result_writer][write_obs_results]") {
    fs::path path = fs::temp_directory_path() / "test_result_writer_write_obs_position.db";
    std::string run_id = "run1";
    make_obs_fixture_db(path, run_id, 0, 4, R"(["cam0"])", R"(["dot4"])", make_nan_obs_blob(1, 1));

    {
        ResultWriter writer(path.string(), run_id, 0);
        writer.write_obs_results(4, {make_result("dot4", 0, {110.0, 215.0}, {109.0, 213.0}, 2.2,
                                                 false, MeasurementMode::POSITION)});
    }

    auto blob = read_obs_blob(path, run_id, 0, 4);
    CHECK_THAT(blob[0], WithinAbs(110.0, 1e-4));
    CHECK_THAT(blob[1], WithinAbs(215.0, 1e-4));
    CHECK(blob[7] == 0.0f);  // MeasurementMode::POSITION
}

TEST_CASE(
    "ResultWriter::write_obs_results: a VELOCITY-only slot writes mode=1, "
    "not mistaken for a position",
    "[result_writer][write_obs_results]") {
    fs::path path = fs::temp_directory_path() / "test_result_writer_write_obs_velocity_only.db";
    std::string run_id = "run1";
    make_obs_fixture_db(path, run_id, 0, 4, R"(["cam0"])", R"(["dot4"])", make_nan_obs_blob(1, 1));

    {
        ResultWriter writer(path.string(), run_id, 0);
        writer.write_obs_results(4, {make_result("dot4", 0, {12.0, -3.0}, {0.0, 0.0}, 0.5, false,
                                                 MeasurementMode::VELOCITY)});
    }

    auto blob = read_obs_blob(path, run_id, 0, 4);
    CHECK_THAT(blob[0], WithinAbs(12.0, 1e-4));  // a real pixel delta, not a position --
    CHECK_THAT(blob[1], WithinAbs(-3.0, 1e-4));  // callers must check mode before trusting this
    CHECK(blob[7] == 1.0f);                      // MeasurementMode::VELOCITY
}

TEST_CASE(
    "ResultWriter::write_obs_results: POSITION wins the slot over a VELOCITY "
    "sibling for the same (camera, marker), regardless of vector order",
    "[result_writer][write_obs_results]") {
    // This is the exact bug streak velocity introduced (see observation-results-
    // semantics.md): a streaked dot's POSITION and VELOCITY
    // Observations share one (camera, marker) diagnostic slot; before this fix,
    // whichever was last in the vector silently won, so a VELOCITY observation's
    // own pixel *delta* (a small number, e.g. dx=12) could overwrite a real
    // absolute pixel position (e.g. (1325, 956)) -- a real detection's own
    // position rendered as if the delta were a position lands nowhere near any
    // actual image feature, exactly what was visually reported.
    fs::path path = fs::temp_directory_path() / "test_result_writer_write_obs_precedence.db";
    std::string run_id = "run1";
    make_obs_fixture_db(path, run_id, 0, 1, R"(["cam0"])", R"(["dot4"])", make_nan_obs_blob(1, 1));

    ObservationResult position = make_result("dot4", 0, {1325.3, 955.7}, {1324.3, 969.6}, 3.1,
                                             false, MeasurementMode::POSITION);
    ObservationResult velocity =
        make_result("dot4", 0, {12.0, -3.0}, {0.0, 0.0}, 0.5, false, MeasurementMode::VELOCITY);

    SECTION("POSITION before VELOCITY in the vector") {
        ResultWriter writer(path.string(), run_id, 0);
        writer.write_obs_results(0, {position, velocity});
    }
    SECTION("VELOCITY before POSITION in the vector") {
        ResultWriter writer(path.string(), run_id, 0);
        writer.write_obs_results(0, {velocity, position});
    }

    auto blob = read_obs_blob(path, run_id, 0, 0);
    CHECK_THAT(blob[0], WithinAbs(1325.3, 1e-3));  // the real pixel position, either order
    CHECK_THAT(blob[1], WithinAbs(955.7, 1e-3));
    CHECK_THAT(blob[4], WithinAbs(3.1, 1e-6));  // POSITION's own mahalanobis distance
    CHECK(blob[7] == 0.0f);                     // tagged POSITION, not VELOCITY
}

TEST_CASE("ResultWriter::patch_obs_results writes into a marker's own slots",
          "[result_writer][patch_obs_results]") {
    // 2 cameras x 3 markers (wrist, index_1, pinky_1), all NaN initially.
    fs::path path = fs::temp_directory_path() / "test_result_writer_patch_obs_basic.db";
    std::string run_id = "run1";
    auto initial = make_nan_obs_blob(2, 3);
    make_obs_fixture_db(path, run_id, 0, 4, R"(["cam0","cam1"])",
                        R"(["MRK-wrist","MRK-index_1","MRK-pinky_1"])", initial);

    std::vector<ObservationResult> child_results = {
        make_result("MRK-index_1", 0, {110.0, 215.0}, {109.0, 213.0}, 2.2, true),
        make_result("MRK-index_1", 1, {50.0, 60.0}, {51.0, 59.0}),
    };
    std::vector<uint8_t> reconstructed = {1, 0};

    {
        ResultWriter writer(path.string(), run_id, 0);
        writer.patch_obs_results(4, child_results, reconstructed, /*parent_owned_markers=*/{});
    }

    auto blob = read_obs_blob(path, run_id, 0, 4);
    int const n_markers = 3;
    float const* cam0_index = blob.data() + (0 * n_markers + 1) * kObsFields;
    CHECK_THAT(cam0_index[0], WithinAbs(110.0, 1e-4));
    CHECK_THAT(cam0_index[1], WithinAbs(215.0, 1e-4));
    CHECK_THAT(cam0_index[2], WithinAbs(109.0, 1e-4));
    CHECK_THAT(cam0_index[3], WithinAbs(213.0, 1e-4));
    CHECK_THAT(cam0_index[4], WithinAbs(2.2, 1e-4));
    CHECK(cam0_index[5] == 0.0f);  // is_outlier -> used_in_update = 0
    CHECK(cam0_index[6] == 1.0f);  // is_outlier
    CHECK(cam0_index[7] == 1.0f);  // pair_diff_reconstructed[0] = 1

    float const* cam1_index = blob.data() + (1 * n_markers + 1) * kObsFields;
    CHECK_THAT(cam1_index[0], WithinAbs(50.0, 1e-4));
    CHECK(cam1_index[6] == 0.0f);  // not an outlier
    CHECK(cam1_index[7] == 0.0f);  // pair_diff_reconstructed[1] = 0

    // pinky_1 was never patched -- still all-NaN, including the pad field
    // that make_nan_obs_blob() defaults to 0.0 elsewhere (untouched slots
    // keep whatever the parent originally wrote there).
    float const* cam0_pinky = blob.data() + (0 * n_markers + 2) * kObsFields;
    CHECK(std::isnan(cam0_pinky[0]));

    fs::remove(path);
}

TEST_CASE("ResultWriter::patch_obs_results never overwrites a parent-owned marker's slots",
          "[result_writer][patch_obs_results]") {
    fs::path path = fs::temp_directory_path() / "test_result_writer_patch_obs_parent_wins.db";
    std::string run_id = "run1";
    auto initial = make_nan_obs_blob(1, 2);  // 1 camera, markers: [wrist, index_1]
    set_obs_slot(initial, 2, 0, 0, /*ax=*/10.0f, /*ay=*/20.0f, /*px=*/11.0f, /*py=*/19.0f);
    make_obs_fixture_db(path, run_id, 0, 2, R"(["cam0"])", R"(["MRK-wrist","MRK-index_1"])",
                        initial);

    std::vector<ObservationResult> child_results = {
        make_result("MRK-wrist", 0, {999.0, 999.0}, {999.0, 999.0}),
        make_result("MRK-index_1", 0, {110.0, 215.0}, {109.0, 213.0}),
    };
    std::vector<uint8_t> reconstructed = {0, 1};

    {
        ResultWriter writer(path.string(), run_id, 0);
        writer.patch_obs_results(2, child_results, reconstructed,
                                 /*parent_owned_markers=*/{"MRK-wrist"});
    }

    auto blob = read_obs_blob(path, run_id, 0, 2);
    float const* wrist_slot = blob.data();             // camera 0, marker 0
    CHECK_THAT(wrist_slot[0], WithinAbs(10.0, 1e-4));  // parent's original value, untouched
    CHECK_THAT(wrist_slot[1], WithinAbs(20.0, 1e-4));

    float const* index_slot = blob.data() + kObsFields;  // camera 0, marker 1
    CHECK_THAT(index_slot[0], WithinAbs(110.0, 1e-4));   // child's value did land

    fs::remove(path);
}

TEST_CASE("ResultWriter::patch_obs_results throws on mismatched flags/observations length",
          "[result_writer][patch_obs_results]") {
    fs::path path = fs::temp_directory_path() / "test_result_writer_patch_obs_mismatch.db";
    std::string run_id = "run1";
    auto initial = make_nan_obs_blob(1, 1);
    make_obs_fixture_db(path, run_id, 0, 1, R"(["cam0"])", R"(["MRK-wrist"])", initial);

    std::vector<ObservationResult> child_results = {
        make_result("MRK-wrist", 0, {1.0, 1.0}, {1.0, 1.0}),
    };

    {
        ResultWriter writer(path.string(), run_id, 0);
        CHECK_THROWS_AS(writer.patch_obs_results(1, child_results, /*reconstructed=*/{}, {}),
                        std::invalid_argument);
    }

    fs::remove(path);
}

TEST_CASE("ResultWriter::patch_obs_results throws when no matching row exists",
          "[result_writer][patch_obs_results]") {
    fs::path path = fs::temp_directory_path() / "test_result_writer_patch_obs_missing.db";
    std::string run_id = "run1";
    auto initial = make_nan_obs_blob(1, 1);
    make_obs_fixture_db(path, run_id, 0, 1, R"(["cam0"])", R"(["MRK-wrist"])", initial);

    std::vector<ObservationResult> child_results = {
        make_result("MRK-wrist", 0, {1.0, 1.0}, {1.0, 1.0}),
    };
    std::vector<uint8_t> reconstructed = {0};

    {
        ResultWriter writer(path.string(), run_id, 0);
        CHECK_THROWS_AS(writer.patch_obs_results(/*step=*/999, child_results, reconstructed, {}),
                        std::runtime_error);
    }

    fs::remove(path);
}

TEST_CASE("ResultWriter::patch_obs_results throws when the run has no camera/marker metadata",
          "[result_writer][patch_obs_results]") {
    fs::path path = fs::temp_directory_path() / "test_result_writer_patch_obs_no_metadata.db";
    std::string run_id = "run1";
    auto initial = make_nan_obs_blob(1, 1);
    // active_camera_ids/marker_names left NULL.
    make_obs_fixture_db(path, run_id, 0, 1, "", "", initial);

    std::vector<ObservationResult> child_results = {
        make_result("MRK-wrist", 0, {1.0, 1.0}, {1.0, 1.0}),
    };
    std::vector<uint8_t> reconstructed = {0};

    {
        ResultWriter writer(path.string(), run_id, 0);
        CHECK_THROWS_AS(writer.patch_obs_results(1, child_results, reconstructed, {}),
                        std::runtime_error);
    }

    fs::remove(path);
}

TEST_CASE("ResultWriter::patch_frame overwrites only the given state indices",
          "[result_writer][patch_frame]") {
    fs::path path = fs::temp_directory_path() / "test_result_writer_patch_state.db";
    std::string run_id = "run1";
    std::vector<double> initial_state = {1.0, 2.0, 3.0, 4.0, 5.0};
    make_fixture_db(path, run_id, /*person_id=*/0, /*step=*/7, initial_state, {0.1, 0.2, 0.3});

    {
        ResultWriter writer(path.string(), run_id, /*person_id=*/0);
        writer.patch_frame(/*step=*/7, /*is_smoothed=*/false, /*state_indices=*/{1, 3},
                           /*state_values=*/{20.0, 40.0});
    }  // ~ResultWriter() closes the DB handle before the fs::remove() below.

    auto patched = read_row(path, run_id, 0, 7, 0);
    REQUIRE(patched.size() == 5);
    CHECK_THAT(patched[0], WithinAbs(1.0, 1e-12));
    CHECK_THAT(patched[1], WithinAbs(20.0, 1e-12));
    CHECK_THAT(patched[2], WithinAbs(3.0, 1e-12));
    CHECK_THAT(patched[3], WithinAbs(40.0, 1e-12));
    CHECK_THAT(patched[4], WithinAbs(5.0, 1e-12));

    fs::remove(path);
}

TEST_CASE("ResultWriter::patch_frame patches state and cov_diag together",
          "[result_writer][patch_frame]") {
    fs::path path = fs::temp_directory_path() / "test_result_writer_patch_both.db";
    std::string run_id = "run1";
    make_fixture_db(path, run_id, 0, 3, {1.0, 2.0, 3.0}, {0.1, 0.2, 0.3});

    {
        ResultWriter writer(path.string(), run_id, 0);
        writer.patch_frame(3, false, {0, 2}, {100.0, 300.0}, {1}, {0.99});
    }

    std::vector<double> cov;
    auto state = read_row(path, run_id, 0, 3, 0, &cov);
    CHECK_THAT(state[0], WithinAbs(100.0, 1e-12));
    CHECK_THAT(state[1], WithinAbs(2.0, 1e-12));
    CHECK_THAT(state[2], WithinAbs(300.0, 1e-12));
    REQUIRE(cov.size() == 3);
    CHECK_THAT(cov[0], WithinAbs(0.1, 1e-12));
    CHECK_THAT(cov[1], WithinAbs(0.99, 1e-12));
    CHECK_THAT(cov[2], WithinAbs(0.3, 1e-12));

    fs::remove(path);
}

TEST_CASE("ResultWriter::patch_frame patches the smoothed-family row independently",
          "[result_writer][patch_frame]") {
    fs::path path = fs::temp_directory_path() / "test_result_writer_patch_smoothed.db";
    std::string run_id = "run1";
    make_fixture_db(path, run_id, 0, 5, {1.0, 2.0, 3.0}, {0.1, 0.2, 0.3});

    {
        ResultWriter writer(path.string(), run_id, 0);
        writer.patch_frame(5, /*is_smoothed=*/true, {0}, {999.0});
    }

    // Smoothed row patched...
    auto smoothed = read_row(path, run_id, 0, 5, 1);
    CHECK_THAT(smoothed[0], WithinAbs(999.0, 1e-12));
    // ...filtered row (is_smoothed=0) untouched.
    auto filtered = read_row(path, run_id, 0, 5, 0);
    CHECK_THAT(filtered[0], WithinAbs(1.0, 1e-12));

    fs::remove(path);
}

TEST_CASE("ResultWriter::patch_frame throws on out-of-range index",
          "[result_writer][patch_frame]") {
    fs::path path = fs::temp_directory_path() / "test_result_writer_patch_oob.db";
    std::string run_id = "run1";
    make_fixture_db(path, run_id, 0, 1, {1.0, 2.0}, {0.1, 0.2});

    {
        ResultWriter writer(path.string(), run_id, 0);
        CHECK_THROWS_AS(writer.patch_frame(1, false, {5}, {1.0}), std::invalid_argument);
    }

    fs::remove(path);
}

TEST_CASE("ResultWriter::patch_frame throws on mismatched indices/values length",
          "[result_writer][patch_frame]") {
    fs::path path = fs::temp_directory_path() / "test_result_writer_patch_mismatch.db";
    std::string run_id = "run1";
    make_fixture_db(path, run_id, 0, 1, {1.0, 2.0}, {0.1, 0.2});

    {
        ResultWriter writer(path.string(), run_id, 0);
        CHECK_THROWS_AS(writer.patch_frame(1, false, {0, 1}, {1.0}), std::invalid_argument);
    }

    fs::remove(path);
}

TEST_CASE("ResultWriter::patch_frame throws when patching cov_diag on a NULL cov_diag row",
          "[result_writer][patch_frame]") {
    fs::path path = fs::temp_directory_path() / "test_result_writer_patch_null_cov.db";
    std::string run_id = "run1";
    make_fixture_db(path, run_id, 0, 9, {1.0, 2.0}, {0.1, 0.2});

    {
        ResultWriter writer(path.string(), run_id, 0);
        // is_smoothed=1 row was seeded with a NULL cov_diag.
        CHECK_THROWS_AS(writer.patch_frame(9, true, {}, {}, {0}, {1.0}), std::invalid_argument);
    }

    fs::remove(path);
}

TEST_CASE("ResultWriter::patch_frame throws when no matching row exists",
          "[result_writer][patch_frame]") {
    fs::path path = fs::temp_directory_path() / "test_result_writer_patch_missing.db";
    std::string run_id = "run1";
    make_fixture_db(path, run_id, 0, 1, {1.0, 2.0}, {0.1, 0.2});

    {
        ResultWriter writer(path.string(), run_id, 0);
        CHECK_THROWS_AS(writer.patch_frame(/*step=*/999, false, {0}, {1.0}), std::runtime_error);
    }

    fs::remove(path);
}

// ---------------------------------------------------------------------------
// set_stage_status
// ---------------------------------------------------------------------------

namespace {

struct StageRow {
    std::string status;
    bool started_is_null;
    bool completed_is_null;
};

StageRow read_stage_row(fs::path const& path, std::string const& run_id, int person_id,
                        std::string const& group_name) {
    sqlite3* db = nullptr;
    REQUIRE(sqlite3_open_v2(path.string().c_str(), &db, SQLITE_OPEN_READONLY, nullptr) ==
            SQLITE_OK);
    sqlite3_stmt* stmt = nullptr;
    std::string sql =
        "SELECT status, started_at, completed_at FROM tracking_run_stages"
        " WHERE run_id=? AND person_id=? AND group_name=?";
    sqlite3_prepare_v2(db, sql.c_str(), -1, &stmt, nullptr);
    sqlite3_bind_text(stmt, 1, run_id.c_str(), -1, SQLITE_STATIC);
    sqlite3_bind_int(stmt, 2, person_id);
    sqlite3_bind_text(stmt, 3, group_name.c_str(), -1, SQLITE_STATIC);
    REQUIRE(sqlite3_step(stmt) == SQLITE_ROW);
    StageRow row;
    row.status = reinterpret_cast<char const*>(sqlite3_column_text(stmt, 0));
    row.started_is_null = sqlite3_column_type(stmt, 1) == SQLITE_NULL;
    row.completed_is_null = sqlite3_column_type(stmt, 2) == SQLITE_NULL;
    sqlite3_finalize(stmt);
    sqlite3_close(db);
    return row;
}

}  // namespace

TEST_CASE("ResultWriter::set_stage_status creates a row on first call",
          "[result_writer][set_stage_status]") {
    fs::path path = fs::temp_directory_path() / "test_result_writer_stage_create.db";
    std::string run_id = "run1";
    make_fixture_db(path, run_id, 0, 1, {1.0}, {0.1});

    {
        ResultWriter writer(path.string(), run_id, 0);
        writer.set_stage_status("HandL", "pending");
    }

    auto row = read_stage_row(path, run_id, 0, "HandL");
    CHECK(row.status == "pending");
    CHECK(row.started_is_null);
    CHECK(row.completed_is_null);

    fs::remove(path);
}

TEST_CASE("ResultWriter::set_stage_status stamps started_at/completed_at only when requested",
          "[result_writer][set_stage_status]") {
    fs::path path = fs::temp_directory_path() / "test_result_writer_stage_timestamps.db";
    std::string run_id = "run1";
    make_fixture_db(path, run_id, 0, 1, {1.0}, {0.1});

    {
        ResultWriter writer(path.string(), run_id, 0);
        writer.set_stage_status("HandL", "running", /*set_started=*/true);
    }
    auto running = read_stage_row(path, run_id, 0, "HandL");
    CHECK(running.status == "running");
    CHECK_FALSE(running.started_is_null);
    CHECK(running.completed_is_null);

    {
        ResultWriter writer(path.string(), run_id, 0);
        writer.set_stage_status("HandL", "complete", /*set_started=*/false,
                                /*set_completed=*/true);
    }
    auto complete = read_stage_row(path, run_id, 0, "HandL");
    CHECK(complete.status == "complete");
    CHECK_FALSE(complete.started_is_null);  // preserved from the earlier call
    CHECK_FALSE(complete.completed_is_null);

    fs::remove(path);
}

TEST_CASE("ResultWriter::set_stage_status tracks stages independently per group_name",
          "[result_writer][set_stage_status]") {
    fs::path path = fs::temp_directory_path() / "test_result_writer_stage_independent.db";
    std::string run_id = "run1";
    make_fixture_db(path, run_id, 0, 1, {1.0}, {0.1});

    {
        ResultWriter writer(path.string(), run_id, 0);
        writer.set_stage_status("HandL", "complete", true, true);
        writer.set_stage_status("HandR", "pending");
    }

    CHECK(read_stage_row(path, run_id, 0, "HandL").status == "complete");
    CHECK(read_stage_row(path, run_id, 0, "HandR").status == "pending");

    fs::remove(path);
}

// ---------------------------------------------------------------------------
// Run status, progress and lock tolerance
// ---------------------------------------------------------------------------

namespace {

std::string query_text(fs::path const& path, std::string const& sql) {
    sqlite3* db = nullptr;
    REQUIRE(sqlite3_open_v2(path.string().c_str(), &db, SQLITE_OPEN_READONLY, nullptr) ==
            SQLITE_OK);
    sqlite3_stmt* stmt = nullptr;
    REQUIRE(sqlite3_prepare_v2(db, sql.c_str(), -1, &stmt, nullptr) == SQLITE_OK);
    std::string out = "<none>";
    if (sqlite3_step(stmt) == SQLITE_ROW) {
        auto const* text = sqlite3_column_text(stmt, 0);
        out = text ? reinterpret_cast<char const*>(text) : "<null>";
    }
    sqlite3_finalize(stmt);
    sqlite3_close(db);
    return out;
}

}  // namespace

TEST_CASE("finish_tracking_run records the end of a run and drops its progress row",
          "[result_writer][run_status]") {
    fs::path path = fs::temp_directory_path() / "test_result_writer_finish.db";
    make_fixture_db(path, "run1", 0, 1, {1.0}, {0.1});
    sqlite3* db = nullptr;
    REQUIRE(sqlite3_open(path.string().c_str(), &db) == SQLITE_OK);
    exec_sql(db, "UPDATE tracking_runs SET status='running'");
    exec_sql(db, "INSERT INTO run_progress VALUES ('run1', '2026-01-01T00:00:00Z')");
    sqlite3_close(db);

    finish_tracking_run(path.string(), "run1", "failed", "boom");

    CHECK(query_text(path, "SELECT status FROM tracking_runs") == "failed");
    CHECK(query_text(path, "SELECT failure FROM tracking_runs") == "boom");
    CHECK(query_text(path, "SELECT completed_at IS NOT NULL FROM tracking_runs") == "1");
    CHECK(query_text(path, "SELECT COUNT(*) FROM run_progress") == "0");

    finish_tracking_run(path.string(), "run1", "complete");
    CHECK(query_text(path, "SELECT status FROM tracking_runs") == "complete");
    CHECK(query_text(path, "SELECT failure FROM tracking_runs") == "<null>");

    fs::remove(path);
}

TEST_CASE("A batch commit holds the write lock briefly and dates the run's progress",
          "[result_writer][run_status]") {
    fs::path path = fs::temp_directory_path() / "test_result_writer_batch_lock.db";
    make_fixture_db(path, "run1", 0, 1000000, {1.0}, {0.1});
    Eigen::VectorXd const state = Eigen::VectorXd::Constant(60, 0.5);

    double flush_s = 0.0;
    {
        ResultWriter writer(path.string(), "run1", 0);
        for (int step = 0; step < 499; ++step)
            writer.write_frame(step, step / 30.0, state, Eigen::MatrixXd(), false, 10, 1.0, 1.0,
                               10);
        auto const t0 = std::chrono::steady_clock::now();
        writer.write_frame(499, 499 / 30.0, state, Eigen::MatrixXd(), false, 10, 1.0, 1.0, 10);
        flush_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    }

    CHECK(flush_s < 0.5);
    CHECK(query_text(path, "SELECT COUNT(*) FROM tracking_results WHERE tracker_step < 1000") ==
          "500");
    CHECK(query_text(path, "SELECT COUNT(*) FROM run_progress WHERE run_id='run1'") == "1");

    fs::remove(path);
}

TEST_CASE("ResultWriter waits for another connection's write lock instead of failing",
          "[result_writer][run_status]") {
    fs::path path = fs::temp_directory_path() / "test_result_writer_lock_wait.db";
    make_fixture_db(path, "run1", 0, 1000000, {1.0}, {0.1});

    std::atomic<bool> locked{false};
    std::thread holder([&] {
        sqlite3* db = nullptr;
        sqlite3_open(path.string().c_str(), &db);  // Catch2 assertions are not thread-safe
        sqlite3_exec(db, "BEGIN IMMEDIATE", nullptr, nullptr, nullptr);
        locked = true;
        std::this_thread::sleep_for(std::chrono::seconds(2));
        sqlite3_exec(db, "COMMIT", nullptr, nullptr, nullptr);
        sqlite3_close(db);
    });
    while (!locked)
        std::this_thread::sleep_for(std::chrono::milliseconds(10));

    auto const t0 = std::chrono::steady_clock::now();
    {
        ResultWriter writer(path.string(), "run1", 0);
        writer.write_frame(0, 0.0, Eigen::VectorXd::Constant(3, 1.0), Eigen::MatrixXd(), false, 1,
                           1.0, 1.0, 1);
        CHECK_NOTHROW(writer.flush());
    }
    double const waited_s =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    holder.join();

    CHECK(waited_s > 1.0);
    CHECK(query_text(path, "SELECT COUNT(*) FROM tracking_results WHERE tracker_step = 0") == "1");

    fs::remove(path);
}

TEST_CASE("ResultWriter::record_segmentation stores the masks the subject was gated with",
          "[result_writer][segmentation]") {
    fs::path path = fs::temp_directory_path() / "test_result_writer_record_segmentation.db";
    make_fixture_db(path, "run1", /*person_id=*/0, /*step=*/0, {1.0}, {0.1});
    {
        sqlite3* db = nullptr;
        REQUIRE(sqlite3_open_v2(path.string().c_str(), &db, SQLITE_OPEN_READWRITE, nullptr) ==
                SQLITE_OK);
        exec_sql(db, R"(
            CREATE TABLE tracking_run_persons (
                run_id TEXT NOT NULL, person_id INTEGER NOT NULL, skeleton_id TEXT,
                seg_quality_run_id TEXT, seg_mask_label INTEGER, seg_revision INTEGER,
                PRIMARY KEY (run_id, person_id));
            INSERT INTO tracking_run_persons (run_id, person_id) VALUES ('run1', 0);
        )");
        sqlite3_close(db);
    }
    {
        ResultWriter writer(path.string(), "run1", /*person_id=*/0);
        writer.record_segmentation("seg-1", /*mask_label=*/3, /*revision=*/5);
    }
    sqlite3* db = nullptr;
    REQUIRE(sqlite3_open_v2(path.string().c_str(), &db, SQLITE_OPEN_READONLY, nullptr) ==
            SQLITE_OK);
    sqlite3_stmt* stmt = nullptr;
    REQUIRE(sqlite3_prepare_v2(db,
                               "SELECT seg_quality_run_id, seg_mask_label, seg_revision FROM "
                               "tracking_run_persons WHERE run_id = 'run1'",
                               -1, &stmt, nullptr) == SQLITE_OK);
    REQUIRE(sqlite3_step(stmt) == SQLITE_ROW);
    CHECK(std::string(reinterpret_cast<char const*>(sqlite3_column_text(stmt, 0))) == "seg-1");
    CHECK(sqlite3_column_int(stmt, 1) == 3);
    CHECK(sqlite3_column_int(stmt, 2) == 5);
    sqlite3_finalize(stmt);
    sqlite3_close(db);
    fs::remove(path);
}

TEST_CASE("ResultWriter::write_kp_picks stores the picks of a camera and replaces them on a rerun",
          "[result_writer]") {
    fs::path path = fs::temp_directory_path() / "test_result_writer_kp_picks.db";
    make_fixture_db(path, "run1", /*person_id=*/0, /*step=*/0, {1.0}, {0.1});
    {
        sqlite3* db = nullptr;
        REQUIRE(sqlite3_open_v2(path.string().c_str(), &db, SQLITE_OPEN_READWRITE, nullptr) ==
                SQLITE_OK);
        exec_sql(db, R"(
            CREATE TABLE tracking_kp_picks (
                run_id TEXT NOT NULL, person_id INTEGER NOT NULL, camera_instance_id TEXT NOT NULL,
                n_frames INTEGER NOT NULL, n_keypoints INTEGER NOT NULL, video_frames BLOB NOT NULL,
                tracklet_ids BLOB NOT NULL, ranks BLOB NOT NULL,
                n_candidate_keypoint_frames INTEGER NOT NULL, n_filter_emptied INTEGER NOT NULL,
                n_picked INTEGER NOT NULL, PRIMARY KEY (run_id, person_id, camera_instance_id));
        )");
        sqlite3_close(db);
    }
    {
        ResultWriter writer(path.string(), "run1", /*person_id=*/0);
        KeypointPicks picks;
        picks.camera_instance_id = "inst1";
        picks.n_frames = 2;
        picks.n_keypoints = 3;
        picks.video_frames = {10, 11};
        picks.tracklet_ids = {5, -1, -2, 6, 7, -1};
        picks.ranks = {0, -1, 2, 1, 0, -1};
        picks.n_candidate_keypoint_frames = 5;
        picks.n_filter_emptied = 1;
        picks.n_picked = 4;
        writer.write_kp_picks(picks);
        picks.n_picked = 3;
        writer.write_kp_picks(picks);  // same key: replaced, not duplicated
    }
    CHECK(query_text(path, "SELECT COUNT(*) FROM tracking_kp_picks") == "1");
    CHECK(query_text(path, "SELECT n_picked FROM tracking_kp_picks") == "3");
    CHECK(query_text(path,
                     "SELECT length(video_frames) || ',' || length(tracklet_ids) || ',' || "
                     "length(ranks) FROM tracking_kp_picks") == "8,24,6");
    fs::remove(path);
}

TEST_CASE("ResultWriter::write_dot_outcomes stores one row per candidate", "[result_writer]") {
    fs::path path = fs::temp_directory_path() / "test_result_writer_dot_outcomes.db";
    std::string run_id = "run1";
    make_obs_fixture_db(path, run_id, 0, 4, R"(["cam0"])", R"(["MRK-a"])", make_nan_obs_blob(1, 1));
    {
        sqlite3* db = nullptr;
        REQUIRE(sqlite3_open(path.string().c_str(), &db) == SQLITE_OK);
        exec_sql(db, R"(
            CREATE TABLE tracking_dot_outcomes (
                run_id TEXT NOT NULL REFERENCES tracking_runs(id), tracker_step INTEGER NOT NULL,
                camera_idx INTEGER NOT NULL, candidate_row INTEGER NOT NULL,
                tracklet_id INTEGER NOT NULL, video_frame INTEGER NOT NULL,
                x REAL NOT NULL, y REAL NOT NULL, outcome TEXT NOT NULL, person_id INTEGER NOT NULL,
                marker_idx INTEGER, mahal_cost REAL, excluded_by TEXT NOT NULL DEFAULT '',
                PRIMARY KEY (run_id, tracker_step, camera_idx, candidate_row)
            ) WITHOUT ROWID;)");
        sqlite3_close(db);
    }
    using Kind = DotOutcomeEntry::Kind;
    {
        ResultWriter writer(path.string(), run_id, 2);
        writer.write_dot_outcomes(4, {});
        writer.write_dot_outcomes(
            4, {DotOutcomeEntry{0, 0, 9, 120, 1.5, 2.5, Kind::Assigned, 2, 0, 3.0, ""},
                DotOutcomeEntry{0, 1, -1, 120, 5.0, 6.0, Kind::Excluded, 2, 0, 4.0,
                                "segmentation_mask"},
                DotOutcomeEntry{0, 2, -1, 120, 7.0, 8.0, Kind::NoSlot, 2, -1,
                                std::numeric_limits<double>::quiet_NaN(), ""}});
    }
    sqlite3* db = nullptr;
    REQUIRE(sqlite3_open_v2(path.string().c_str(), &db, SQLITE_OPEN_READONLY, nullptr) ==
            SQLITE_OK);
    sqlite3_stmt* stmt = nullptr;
    REQUIRE(sqlite3_prepare_v2(db,
                               "SELECT candidate_row, tracklet_id, video_frame, outcome, person_id,"
                               " marker_idx, mahal_cost, excluded_by FROM tracking_dot_outcomes"
                               " ORDER BY candidate_row",
                               -1, &stmt, nullptr) == SQLITE_OK);
    REQUIRE(sqlite3_step(stmt) == SQLITE_ROW);
    CHECK(sqlite3_column_int(stmt, 1) == 9);
    CHECK(sqlite3_column_int(stmt, 2) == 120);
    CHECK(std::string(reinterpret_cast<char const*>(sqlite3_column_text(stmt, 3))) == "assigned");
    CHECK(sqlite3_column_int(stmt, 4) == 2);  // the writer's own person
    CHECK(sqlite3_column_int(stmt, 5) == 0);
    CHECK(sqlite3_column_double(stmt, 6) == 3.0);
    REQUIRE(sqlite3_step(stmt) == SQLITE_ROW);
    CHECK(std::string(reinterpret_cast<char const*>(sqlite3_column_text(stmt, 7))) ==
          "segmentation_mask");
    REQUIRE(sqlite3_step(stmt) == SQLITE_ROW);
    CHECK(std::string(reinterpret_cast<char const*>(sqlite3_column_text(stmt, 3))) == "no_slot");
    CHECK(sqlite3_column_type(stmt, 5) == SQLITE_NULL);
    CHECK(sqlite3_column_type(stmt, 6) == SQLITE_NULL);
    CHECK(sqlite3_step(stmt) == SQLITE_DONE);
    sqlite3_finalize(stmt);
    sqlite3_close(db);
}
