# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Timeline policy, native frame addressing and disposable storage checks."""
from copy import deepcopy
import sqlite3

import pytest

from posetrak.sync.time_map import FrameAddress, ImageLocation, TimeMap, make_ledger, validate_translation
from posetrak.db.time_maps import import_time_map, load_time_map, register_observation_space


def document():
    ledger = make_ledger("source", [{"ordinal": i, "pts": i*10, "time_base": "1/1000", "pts_segment": 0}
                                    for i in range(100)], decoder="native-test")
    return {"schema": "posetrak.time-map.v1", "required_capabilities": ["frame-ledger-v1", "support-intervals-v1", "spatial-reference-v1"],
            "policy": {"id": "qualified", "allow_interpolation": True, "allow_extrapolation": False},
            "videos": {"video": {"camera_id": "camera", "source_sha256": "source", "mode_id": "mode", "ledger": ledger,
                "models": [{"id": "clock", "pts_segment": 0, "rate": .25, "offset_s": -2., "source_kind": "manual",
                            "reference": {"id": "beacon", "kind": "beacon_effective", "location": [100., 100.]},
                            "uncertainty": {"covariance": None, "systematic_status": "unknown"}}],
                "intervals": [
                    {"first_frame": 0, "end_frame": 20, "model_id": "clock", "support": "observed-supported", "evidence": "manual_anchor"},
                    {"first_frame": 20, "end_frame": 40, "model_id": "clock", "support": "interpolated", "evidence": "none",
                     "qualification": {"id": "gap-profile", "status": "qualified", "max_gap_s": .1}},
                    {"first_frame": 40, "end_frame": 60, "support": "invalid", "reason": "clock_reset"},
                    {"first_frame": 60, "end_frame": 80, "model_id": "clock", "support": "extrapolated", "evidence": "none",
                     "qualification": {"id": "prediction", "status": "qualified", "max_prediction_age_s": .05, "anchor_pts_s": .6}},
                    {"first_frame": 80, "end_frame": 100, "model_id": "clock", "support": "observed-supported", "evidence": "conflicting"}]}}}


def test_native_scale_policy_and_unknown_uncertainty():
    timeline = TimeMap(document())
    estimate = timeline.time_for_frame(timeline.address("video", 10))
    assert estimate.time_s == pytest.approx(-1.975)
    assert estimate.uncertainty["evaluated_clock_variance_s2"] is None
    assert timeline.time_for_frame(timeline.address("video", 30)).support == "interpolated"
    assert not timeline.time_for_frame(timeline.address("video", 30), policy={"allow_interpolation": False}).usable
    assert timeline.time_for_frame(timeline.address("video", 50)).reason == "clock_reset"
    assert not timeline.time_for_frame(timeline.address("video", 70)).usable
    assert timeline.time_for_frame(timeline.address("video", 70), policy={"allow_extrapolation": True}).usable
    assert timeline.time_for_frame(timeline.address("video", 90)).reason == "contradictory_evidence"
    assert timeline.time_for_frame(FrameAddress("video", 10, "opencv-guessed")).reason == "frame_address_mismatch"
    snapshot = timeline.document
    snapshot["videos"]["video"]["models"][0]["rate"] = 100.
    assert timeline.time_for_frame(timeline.address("video", 10)).time_s == pytest.approx(-1.975)


def test_inverse_selection_boundaries_and_holes():
    timeline = TimeMap(document())
    assert timeline.frame_at_time("video", -1.99875).frame_address["ordinal"] == 0
    assert timeline.frame_at_time("video", -1.996, selection="at_or_before").frame_address["ordinal"] == 1
    assert timeline.frame_at_time("video", -1.996).frame_address["ordinal"] == 2
    assert timeline.frame_at_time("video", -1.95125).frame_address["ordinal"] == 19
    assert not timeline.frame_at_time("video", -2.001).usable
    assert not timeline.frame_at_time("video", -1.875).usable
    assert not timeline.frame_at_time("video", -1.95, policy={"allow_interpolation": False}).usable


def test_translation_is_per_row_and_source_bound():
    data = document()
    ledger = data["videos"]["video"]["ledger"]
    rows = [dict(ledger["frames"][i], ordinal=j) for j, i in enumerate([3, 4, 7, 10])]
    translation = validate_translation(ledger, rows, source_sha256="source", decoder="other")
    ledger["translations"] = [translation]
    timeline = TimeMap(data)
    assert timeline.time_for_frame(FrameAddress("video", 2, translation["id"])).frame_address["ordinal"] == 7
    with pytest.raises(ValueError):
        validate_translation(ledger, rows, source_sha256="another-source", decoder="other")
    rows[1]["pts"] = rows[0]["pts"]
    with pytest.raises(ValueError):
        validate_translation(ledger, rows, source_sha256="source", decoder="other")
    ledger["frames"][0]["pts"] = -10
    with pytest.raises(ValueError, match="identity"):
        TimeMap(data)


def test_spatial_timing_requires_calibration_and_coordinates():
    data = document()
    timeline = TimeMap(data)
    address = timeline.address("video", 10)
    assert timeline.time_for_observation(address, ImageLocation(100, 200)).reason == "temporal_calibration_required"
    assert timeline.time_for_observation(address, ImageLocation(100, 200), policy={"allow_reference_approximation": True}).reference_approximation
    data["videos"]["video"]["models"][0]["temporal_calibration"] = {
        "id": "readout", "status": "calibrated", "mode_id": "mode", "transform_id": "native-v1",
        "row_s_per_pixel": -1e-5, "column_s_per_pixel": 0., "integration_center_verified": True,
        "reference_to_integration_center_s": .001, "exposure_verified": True, "exposure_duration_s": .004}
    timeline = TimeMap(data)
    estimate = timeline.time_for_observation(address, ImageLocation(100, 200, footprint=(90, 190, 110, 210)))
    assert estimate.time_s == pytest.approx(-1.975)
    assert estimate.integration_interval_s == pytest.approx([-1.9771, -1.9729])
    assert estimate.uncertainty["readout_spread_s"] == pytest.approx(.0002)
    assert timeline.time_for_observation(address, ImageLocation(100, 200, transform_id="undistorted")).reason == "coordinate_transform_required"
    data["videos"]["video"]["mode_id"] = "different-mode"
    assert TimeMap(data).time_for_observation(address, ImageLocation(100, 200)).reason == "temporal_calibration_mismatch"


def test_covariance_convention_and_capability_rejection():
    data = document()
    data["videos"]["video"]["models"][0]["uncertainty"] = {
        "covariance": [[4e-8, 0], [0, 1e-6]], "parameter_order": ["rate", "time_at_reference_s"],
        "parameter_units": ["s/s", "s"], "reference_pts_s": 0.}
    timeline = TimeMap(data)
    assert timeline.time_for_frame(timeline.address("video", 10)).uncertainty["evaluated_clock_variance_s2"] == pytest.approx(1.0004e-6)
    data["required_capabilities"].append("future-reader")
    with pytest.raises(ValueError, match="capability"):
        TimeMap(data)


def test_native_reset_domains_are_not_joined():
    data = document()
    video = data["videos"]["video"]
    rows = video["ledger"]["frames"]
    for row in rows[50:]:
        row["pts"] -= 500
        row["pts_segment"] = 1
    video["ledger"] = make_ledger("source", rows, decoder="native-test")
    with pytest.raises(ValueError, match="domains"):
        TimeMap(data)
    video["intervals"] = video["intervals"][:2]
    assert not TimeMap(data).time_for_frame(FrameAddress("video", 51, video["ledger"]["id"])).usable


def test_storage_roundtrip_and_immutable_registration(session_db):
    session_db.execute("INSERT INTO mocap_sessions(id,recorded_at) VALUES ('session','test')")
    session_db.execute("INSERT INTO captures(id,session_id,capture_number) VALUES ('capture','session',1)")
    session_db.execute("INSERT INTO capture_videos(id,shot_id,camera_instance_id,file_path,first_video_frame,last_video_frame,actual_fps,camera_mode_id) "
                       "VALUES ('video','capture','camera','missing.mp4',0,99,999,'mode')")
    session_db.execute("INSERT INTO sync_configs(id,shot_id) VALUES ('old','capture')")
    config = import_time_map(session_db, "capture", document(), verify_sources=False)
    assert load_time_map(session_db, config).document == document()
    assert load_time_map(session_db, "old") is None
    from posetrak.db.sync_lookup import load_sync_table
    from posetrak.db.sync_repository import SyncConfigRepository
    table = load_sync_table(session_db, config)
    with pytest.raises(ValueError, match="unverified_frame_index_space"):
        table.lookup(-1.975, "video")
    assert table.lookup(-1.975, "video", index_space_id=document()["videos"]["video"]["ledger"]["id"]) == 10
    with pytest.raises(ValueError, match="validated native"):
        SyncConfigRepository(session_db).load_legacy(config, consumer="OpenCV producer")
    session_db.execute("INSERT INTO pose_observation_sequences(id,shot_id,sync_config_id,time_start_s,time_end_s) VALUES ('seq','capture',?,-2,0)", (config,))
    ledger = document()["videos"]["video"]["ledger"]
    verification = {"source_sha256": "source", "validation_method": "decoded-native-pts"}
    register_observation_space(session_db, "seq", "video", ledger["id"], verification)
    register_observation_space(session_db, "seq", "video", ledger["id"], verification)
    with pytest.raises(ValueError):
        register_observation_space(session_db, "seq", "video", "guessed-index", verification)
    session_db.execute("DELETE FROM sync_map_policies WHERE sync_config_id=?", (config,))
    with pytest.raises(ValueError, match="policy data"):
        load_time_map(session_db, config)


def test_migration_preserves_legacy_config(session_db):
    from posetrak.db.db import _migrate_session_v74_to_v75
    tables = ("sync_observation_spaces", "sync_time_intervals", "sync_clock_models", "sync_map_videos", "sync_map_policies", "sync_frame_ledgers", "sync_index_translations")
    for table in tables:
        session_db.execute(f"DROP TABLE {table}")
    session_db.execute("ALTER TABLE sync_configs DROP COLUMN format")
    session_db.execute("PRAGMA user_version=74")
    session_db.commit()
    _migrate_session_v74_to_v75(session_db)
    assert session_db.execute("PRAGMA user_version").fetchone()[0] == 75
    assert "format" in {r[1] for r in session_db.execute("PRAGMA table_info(sync_configs)")}
    _migrate_session_v74_to_v75(session_db)
    assert session_db.execute("PRAGMA user_version").fetchone()[0] == 75


def test_legacy_adapter_keeps_anchor_slope_but_unknown_quality():
    from app.setup.db_context import SyncPoint, SyncTable
    from posetrak.sync.table import LegacyTimeMapAdapter
    table = SyncTable([SyncPoint("camera", "video", 0, -1.), SyncPoint("camera", "video", 10, 0.)], {"video": 999.})
    adapter = LegacyTimeMapAdapter(table)
    estimate = adapter.time_for_frame(FrameAddress("video", 20, "legacy-unverified"))
    assert estimate.time_s == pytest.approx(1.)
    assert estimate.support == "legacy" and estimate.reason == "legacy_unqualified"
    assert estimate.uncertainty["evaluated_clock_variance_s2"] is None
    assert not adapter.time_for_observation(FrameAddress("video", 20, "legacy-unverified"), ImageLocation(10,20)).usable


def test_failed_migration_rolls_back_every_schema_change(session_db, tmp_path, monkeypatch):
    import posetrak.db.db as database
    session_db.execute("ALTER TABLE sync_configs DROP COLUMN format")
    session_db.execute("PRAGMA user_version=74")
    session_db.commit()
    directory = tmp_path/"migrations"
    directory.mkdir()
    (directory/"035_sync_time_maps.sql").write_text("ALTER TABLE sync_configs ADD COLUMN format TEXT;\nINVALID SQL;", encoding="utf-8")
    monkeypatch.setattr(database, "_DB_DIR", tmp_path)
    with pytest.raises(sqlite3.OperationalError):
        database._migrate_session_v74_to_v75(session_db)
    assert "format" not in {r[1] for r in session_db.execute("PRAGMA table_info(sync_configs)")}
    assert session_db.execute("PRAGMA user_version").fetchone()[0] == 74


@pytest.mark.parametrize("dry_run", [False, True])
def test_trial_export_refuses_missing_dependencies_before_destination_changes(session_db, tmp_path, dry_run):
    from posetrak.db.db import create_session
    from posetrak.db.trial_export import AnchorSpec, ExportScope, export_trials
    from posetrak.db.transfer_plan import TransferError

    session_db.execute("INSERT INTO mocap_sessions(id,recorded_at) VALUES ('session','test')")
    session_db.execute("INSERT INTO captures(id,session_id,capture_number) VALUES ('capture','session',1)")
    session_db.execute("INSERT INTO capture_videos(id,shot_id,camera_instance_id,file_path,first_video_frame,last_video_frame,actual_fps,camera_mode_id) "
                       "VALUES ('video','capture','camera','missing.mp4',0,99,120,'mode')")
    config = import_time_map(session_db, "capture", document(), verify_sources=False)
    session_db.execute("INSERT INTO trials(id,capture_id,name,time_start_s,time_end_s) "
                       "VALUES ('trial','capture','test',-2,0)")
    session_db.commit()
    destination = create_session(tmp_path / "export.db")
    before = list(destination.iterdump())
    foreign_keys = destination.execute("PRAGMA foreign_keys").fetchone()[0]
    try:
        with pytest.raises(TransferError, match="Missing dependency row in camera_modes") as caught:
            export_trials(session_db, destination, AnchorSpec(trial_ids=["trial"]),
                          scope=ExportScope.FULL, dry_run=dry_run)
        assert caught.value.code == "invalid_dependency"
        assert caught.value.table == "camera_modes"
        assert list(destination.iterdump()) == before
        assert destination.execute("PRAGMA foreign_keys").fetchone()[0] == foreign_keys
        assert load_time_map(session_db, config).document == document()
    finally:
        destination.close()
