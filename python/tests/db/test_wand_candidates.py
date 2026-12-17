# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0

import sqlite3
from types import SimpleNamespace

import numpy as np
import pytest

from posetrak.db.wand_candidates import (
    apply_wand_candidate,
    list_wand_candidates,
    store_wand_candidate,
    unknown_up_warning,
)


def _database():
    conn = sqlite3.connect(":memory:")
    conn.execute("PRAGMA foreign_keys=ON")
    conn.executescript("""
        CREATE TABLE mocap_sessions(id TEXT PRIMARY KEY);
        CREATE TABLE captures(id TEXT PRIMARY KEY, session_id TEXT NOT NULL,
            extrinsic_calibration_id TEXT, label TEXT);
        CREATE TABLE sync_configs(id TEXT PRIMARY KEY, shot_id TEXT NOT NULL);
        CREATE TABLE marker_body_definitions(id TEXT PRIMARY KEY);
        CREATE TABLE extrinsic_calibrations(id TEXT PRIMARY KEY, session_id TEXT,
            calibrated_at TEXT, method TEXT);
        CREATE TABLE extrinsic_entries(extrinsic_calibration_id TEXT, camera_instance_id TEXT,
            R BLOB, t BLOB, PRIMARY KEY(extrinsic_calibration_id,camera_instance_id));
        CREATE TABLE camera_instances(id TEXT PRIMARY KEY, label TEXT);
    """)
    from pathlib import Path
    from posetrak.db.db import _DB_DIR

    conn.executescript((_DB_DIR / "migrations" / "040_wand_extrinsic_candidates.sql").read_text())
    conn.executescript((_DB_DIR / "migrations" / "041_wand_extrinsic_range.sql").read_text())
    conn.executescript((_DB_DIR / "migrations" / "044_calibration_origin.sql").read_text())
    conn.execute("INSERT INTO mocap_sessions VALUES ('session')")
    conn.execute("INSERT INTO captures VALUES ('capture','session',NULL,'Capture')")
    conn.execute("INSERT INTO sync_configs VALUES ('clock','capture')")
    conn.execute("INSERT INTO marker_body_definitions VALUES ('body')")
    conn.executemany("INSERT INTO camera_instances(id) VALUES (?)", [("cam-a",), ("cam-b",)])
    conn.commit()
    return conn


def _calibration():
    return SimpleNamespace(cameras={
        label: SimpleNamespace(R=np.eye(3), t=np.array([index, 0.0, 0.0]))
        for index, label in enumerate(("A", "B"))
    })


def _store(conn, *, provisional=True, **kwargs):
    return store_wand_candidate(
        conn, session_id="session", capture_id="capture", sync_config_id="clock",
        marker_body_definition_id="body", calibration=_calibration(),
        camera_instance_ids={"A": "cam-a", "B": "cam-b"},
        diagnostics={"stops": [{"id": 1}], "support_mix": {"observed": 1}},
        provisional=provisional, **kwargs,
    )


def test_candidate_storage_writes_pose_entries_and_metadata_atomically():
    conn = _database()
    candidate = store_wand_candidate(
        conn, session_id="session", capture_id="capture", sync_config_id="clock",
        marker_body_definition_id="body", calibration=_calibration(),
        camera_instance_ids={"A": "cam-a", "B": "cam-b"},
        diagnostics={"stops": [{"id": 1}], "support_mix": {"observed": 1},
                     "coordinate_frame": "wand-ground", "ground_frame": {
                         "status": "ready", "reference_stop": {"index": 2},
                         "join_to_floor_m": 0.42, "offset_uncertainty_m": 0.002,
                         "measurement_method": "synthetic caliper test",
                         "T_ground_from_gauge": {"R": np.eye(3).tolist(), "t": [1, 2, 3]},
                     }},
        provisional=True,
    )
    assert conn.execute("SELECT method FROM extrinsic_calibrations WHERE id=?", (candidate,)).fetchone() == ("wand-video-candidate",)
    assert conn.execute("SELECT count(*) FROM extrinsic_entries WHERE extrinsic_calibration_id=?", (candidate,)).fetchone()[0] == 2
    row = conn.execute("SELECT capture_id,provisional,applied_at FROM wand_extrinsic_candidates WHERE extrinsic_calibration_id=?", (candidate,)).fetchone()
    assert row == ("capture", 1, None)
    diagnostics = conn.execute(
        "SELECT diagnostics_json FROM wand_extrinsic_candidates WHERE extrinsic_calibration_id=?",
        (candidate,),
    ).fetchone()[0]
    assert '"coordinate_frame":"wand-ground"' in diagnostics
    assert '"join_to_floor_m":0.42' in diagnostics
    assert conn.execute("SELECT extrinsic_calibration_id FROM captures WHERE id='capture'").fetchone()[0] is None


def test_failed_metadata_insert_rolls_back_pose_set_and_entries():
    conn = _database()
    conn.execute("CREATE TRIGGER reject_candidate BEFORE INSERT ON wand_extrinsic_candidates "
                 "BEGIN SELECT RAISE(ABORT,'injected candidate failure'); END")
    with pytest.raises(sqlite3.IntegrityError, match="injected candidate failure"):
        _store(conn)
    assert conn.execute("SELECT count(*) FROM extrinsic_calibrations").fetchone()[0] == 0
    assert conn.execute("SELECT count(*) FROM extrinsic_entries").fetchone()[0] == 0
    assert conn.execute("SELECT count(*) FROM wand_extrinsic_candidates").fetchone()[0] == 0


def test_provisional_apply_requires_flag_and_records_confirmation():
    conn = _database()
    candidate = _store(conn)
    with pytest.raises(ValueError, match="--allow-provisional"):
        apply_wand_candidate(conn, candidate)
    assert conn.execute("SELECT extrinsic_calibration_id FROM captures WHERE id='capture'").fetchone()[0] is None
    assert apply_wand_candidate(conn, candidate, allow_provisional=True) == "capture"
    row = conn.execute(
        "SELECT applied_at,provisional_confirmation FROM wand_extrinsic_candidates "
        "WHERE extrinsic_calibration_id=?", (candidate,),
    ).fetchone()
    assert row[0] and row[1] == 1
    assert conn.execute("SELECT extrinsic_calibration_id FROM captures WHERE id='capture'").fetchone()[0] == candidate


def test_candidate_apply_refuses_to_overwrite_existing_capture_calibration():
    conn = _database()
    candidate = _store(conn, provisional=False)
    conn.execute("UPDATE captures SET extrinsic_calibration_id='other' WHERE id='capture'")
    with pytest.raises(ValueError, match="different extrinsics calibration"):
        apply_wand_candidate(conn, candidate)



def test_candidate_solving_range_round_trips():
    conn = _database()
    full = _store(conn)
    part = _store(conn, start_s=2.0, end_s=3.25)
    for candidate_id, expected in ((full, (None, None)), (part, (2.0, 3.25))):
        assert conn.execute(
            "SELECT start_s,end_s FROM wand_extrinsic_candidates WHERE extrinsic_calibration_id=?",
            (candidate_id,),
        ).fetchone() == expected
    with pytest.raises(ValueError, match="start before end"):
        _store(conn, start_s=2.0, end_s=2.0)



@pytest.mark.parametrize("existing_columns", [0, 1, 2])
def test_v80_session_migration_adds_nullable_range(tmp_path, existing_columns):
    from posetrak.db.db import SESSION_SCHEMA_VERSION, create_session, open_session

    path = tmp_path / "candidate.db"
    db = create_session(path)
    if existing_columns < 2:
        db.execute("ALTER TABLE wand_extrinsic_candidates DROP COLUMN end_s")
    if existing_columns == 0:
        db.execute("ALTER TABLE wand_extrinsic_candidates DROP COLUMN start_s")
    db.execute("PRAGMA user_version=80")
    db.close()
    with open_session(path) as db:
        assert db.execute("PRAGMA user_version").fetchone()[0] == SESSION_SCHEMA_VERSION
        columns = {row[1]: row[2] for row in db.execute("PRAGMA table_info(wand_extrinsic_candidates)")}
        assert columns["start_s"] == columns["end_s"] == "REAL"
        # Isolate the range CHECK from the unrelated fixture foreign keys.
        db.execute("PRAGMA foreign_keys=OFF")
        insert = (
            "INSERT INTO wand_extrinsic_candidates "
            "(extrinsic_calibration_id,capture_id,sync_config_id,marker_body_definition_id,"
            "diagnostics_json,provisional,start_s,end_s) "
            "VALUES ('calibration','capture','sync','body','{}',0,?,?)"
        )
        db.execute(insert, (None, None))
        with pytest.raises(sqlite3.IntegrityError, match="CHECK constraint failed"):
            db.execute("UPDATE wand_extrinsic_candidates SET start_s=2")
        with pytest.raises(sqlite3.IntegrityError, match="CHECK constraint failed"):
            db.execute("UPDATE wand_extrinsic_candidates SET start_s=3, end_s=2")
        db.execute("UPDATE wand_extrinsic_candidates SET start_s=2, end_s=3")



def store_listable_candidate(conn, session_id, capture_id, sync_config_id, *, diagnostics=None):
    """Store a provisional two-camera candidate of cameras camera0 and camera1."""
    conn.execute("PRAGMA foreign_keys=OFF")
    if diagnostics is None:
        diagnostics = {
            "stops": [1], "coordinate_frame": "camera-origin",
            "guard_source": "provisional engineering value",
            "solver": {
                "gauge": {"camera": "camera0", "kind": "camera-origin"},
                "splits": [{"held_out": {
                    "reprojection_px": {"camera1": {"p95": None}, "camera0": {"p95": 1.25}},
                    "rigid_shape_rms_m": {"p95": 0.005},
                }}],
            },
        }
    candidate = store_wand_candidate(
        conn, session_id=session_id, capture_id=capture_id, sync_config_id=sync_config_id,
        marker_body_definition_id="body", calibration=_calibration(),
        camera_instance_ids={"A": "camera0", "B": "camera1"},
        diagnostics=diagnostics, provisional=True, start_s=1.0, end_s=2.5,
    )
    conn.execute("PRAGMA foreign_keys=ON")
    return candidate


def test_candidates_are_listed_with_unknowns_left_unknown():
    conn = _database()
    conn.executemany("INSERT INTO camera_instances VALUES (?,?)",
                     [("camera0", "front"), ("camera1", None)])
    full = store_listable_candidate(conn, "session", "capture", "clock")
    sparse = store_listable_candidate(
        conn, "session", "capture", "clock", diagnostics={"stops": [1]})
    apply_wand_candidate(conn, full, allow_provisional=True)

    first, second = list_wand_candidates(conn, "capture")

    assert (first.candidate_id, first.in_use, bool(first.applied_at)) == (full, True, True)
    assert first.cameras == ("camera1", "front")
    assert (first.coordinate_frame, first.gauge_camera) == ("camera-origin", "camera0")
    assert (first.start_s, first.end_s) == (1.0, 2.5)
    assert first.reprojection_p95_px == (("camera0", 1.25), ("camera1", None))
    assert first.rigid_p95_m == 0.005 and first.provisional and first.provisional_timing
    assert second.candidate_id == sparse and not second.in_use and second.applied_at is None
    assert (second.coordinate_frame, second.gauge_camera, second.rigid_p95_m,
            second.reprojection_p95_px, second.provisional_timing) == (
        None, None, None, (), None)
    assert list_wand_candidates(conn, "other") == []


def test_export_warns_only_for_runs_without_a_ground_frame():
    conn = _database()
    conn.execute("CREATE TABLE tracking_runs(id TEXT PRIMARY KEY, extrinsic_calibration_id TEXT)")
    for run_id, diagnostics in (
        ("camera", {"stops": [1], "coordinate_frame": "camera-origin"}),
        ("gauge-only", {"stops": [1], "solver": {"gauge": {"kind": "camera-origin"}}}),
        ("ground", {"stops": [1], "coordinate_frame": "wand-ground",
                    "solver": {"gauge": {"kind": "camera-origin"}}}),
    ):
        candidate = store_listable_candidate(
            conn, "session", "capture", "clock", diagnostics=diagnostics)
        conn.execute("INSERT INTO tracking_runs VALUES (?,?)", (run_id, candidate))
    conn.execute("INSERT INTO tracking_runs VALUES ('other-method','box-calibration')")

    assert "Up and ground are unknown" in unknown_up_warning(conn, "camera")
    assert unknown_up_warning(conn, "gauge-only")
    assert unknown_up_warning(conn, "ground") is None
    assert unknown_up_warning(conn, "other-method") is None
