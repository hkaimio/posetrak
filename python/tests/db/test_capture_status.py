# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""The state of a capture: timing, camera positions and trials."""
import json

import pytest

from posetrak.db.capture_status import (
    SupportShares,
    TimingKind,
    capture_status,
    tree_label,
)
from posetrak.db.db import create_session

_MAP = "policy-time-map-v2"


@pytest.fixture
def conn(tmp_path):
    """One capture with videos of cameras A and B, without timing or calibration."""
    conn = create_session(tmp_path / "session.db")
    conn.execute("PRAGMA foreign_keys = OFF")
    conn.execute("INSERT INTO mocap_sessions(id,recorded_at) VALUES ('s','test')")
    conn.execute("INSERT INTO captures(id,session_id,capture_number) VALUES ('c','s',1)")
    for camera in "AB":
        conn.execute("INSERT INTO camera_instances(id,camera_model_id,label) VALUES (?,'m',?)",
                     (camera, f"cam {camera}"))
        conn.execute("INSERT INTO capture_videos(id,shot_id,camera_instance_id,file_path,"
                     "first_video_frame,last_video_frame,actual_fps) "
                     "VALUES (?,'c',?,'v.mp4',0,99,30.0)", (f"video-{camera}", camera))
    yield conn
    conn.close()


def _wand_timing(conn, config="wand", selected=True):
    conn.execute("INSERT INTO sync_configs(id,shot_id,format) VALUES (?,'c',?)", (config, _MAP))
    for camera in "AB":
        conn.execute("INSERT INTO sync_map_videos(sync_config_id,shot_video_id,ledger_id,"
                     "metadata_json) VALUES (?,?,'l','{}')", (config, f"video-{camera}"))
    for ordinal, (first, end, support) in enumerate(
            [(0, 10, "observed"), (10, 15, "predicted"), (15, 100, "unqualified")]):
        conn.execute(
            "INSERT INTO sync_time_intervals(sync_config_id,shot_video_id,ordinal,first_frame,"
            "end_frame,support,payload_json) VALUES (?,'video-A',?,?,?,?,'{}')",
            (config, ordinal, first, end, support))
    if selected:
        conn.execute("INSERT INTO capture_sync_selections (capture_id, sync_config_id) VALUES ('c',?)", (config,))


def _calibration(conn, calibration, cameras, *, at="2026-01-02", use=False):
    conn.execute("INSERT INTO extrinsic_calibrations(id,session_id,calibrated_at,method) "
                 "VALUES (?,'s',?,'rig-anchor')", (calibration, at))
    for camera in cameras:
        conn.execute("INSERT INTO extrinsic_entries(extrinsic_calibration_id,camera_instance_id,"
                     "R,t) VALUES (?,?,x'00',x'00')", (calibration, camera))
    if use:
        conn.execute("UPDATE captures SET extrinsic_calibration_id=? WHERE id='c'", (calibration,))


def _candidate(conn, calibration, *, frame="floor", fits=(1.5, 3.1), applied=None):
    diagnostics = {"coordinate_frame": frame, "solver": {"splits": [{"held_out": {
        "reprojection_px": {name: {"p95": fit} for name, fit in zip("AB", fits)}}}]}}
    conn.execute(
        "INSERT INTO wand_extrinsic_candidates(extrinsic_calibration_id,capture_id,"
        "sync_config_id,marker_body_definition_id,diagnostics_json,provisional,applied_at) "
        "VALUES (?,'c','wand','body',?,1,?)", (calibration, json.dumps(diagnostics), applied))


def test_new_capture(conn):
    status = capture_status(conn, "c")
    assert status.timing.kind is TimingKind.NONE and status.timing.cameras == 2
    assert status.positions.calibration_id is None and status.positions.missing == ()
    assert (status.positions.cameras_covered, status.positions.waiting_id) == (0, None)
    assert status.trials == ()
    assert tree_label(conn, "c") == "no timing"


def test_manual_timing_needs_sync_points(conn):
    conn.execute("INSERT INTO sync_configs(id,shot_id) VALUES ('manual','c')")
    assert tree_label(conn, "c") == "no timing"
    conn.execute("INSERT INTO sync_points VALUES ('manual','A','video-A',0,0.0)")
    timing = capture_status(conn, "c").timing
    assert (timing.kind, timing.cameras_timed, timing.cameras) == (TimingKind.MANUAL, 1, 2)
    assert timing.support is None and timing.selected and timing.untimed == (("cam B", ""),)
    assert tree_label(conn, "c") == "timing 1/2"


@pytest.mark.parametrize("fmt", ["policy-time-map-v1", "policy-recording-map-v1"])
def test_unreadable_timing(conn, fmt):
    conn.execute("INSERT INTO sync_configs(id,shot_id,format) VALUES ('x','c',?)", (fmt,))
    status = capture_status(conn, "c")
    assert status.timing.kind is TimingKind.UNREADABLE and status.timing.format == fmt
    assert tree_label(conn, "c") == "timing cannot be read"


def test_wand_timing_counts_frames_by_support(conn):
    _wand_timing(conn)
    timing = capture_status(conn, "c").timing
    assert timing.kind is TimingKind.WAND and timing.selected and timing.cameras_timed == 2
    assert timing.support == SupportShares(0.10, 0.05, 0.85)
    assert tree_label(conn, "c") == "no calibration"


def test_a_camera_that_is_not_in_a_wand_timing_is_named(conn):
    _wand_timing(conn)
    _calibration(conn, "cal", "AB", use=True)
    assert capture_status(conn, "c").timing.untimed == ()
    conn.execute("DELETE FROM sync_map_videos WHERE shot_video_id = 'video-B'")
    assert [label for label, _ in capture_status(conn, "c").timing.untimed] == ["cam B"]
    assert tree_label(conn, "c") == "timing 1/2"


def test_wand_timing_without_a_selection_is_not_in_use(conn):
    _wand_timing(conn, selected=False)
    status = capture_status(conn, "c")
    assert status.timing.config_id == "wand" and not status.timing.selected
    assert tree_label(conn, "c") == "no timing selected"


def test_positions_covering_some_and_all_cameras(conn):
    _wand_timing(conn)
    _calibration(conn, "one", "A", use=True)
    positions = capture_status(conn, "c").positions
    assert (positions.cameras_covered, positions.missing) == (1, ("cam B",))
    assert (positions.fit_px, positions.floor) == (None, None)  # not a wand calculation
    assert tree_label(conn, "c") == "positions 1/2"
    _calibration(conn, "two", "AB", use=True)
    assert tree_label(conn, "c") == "✓"


@pytest.mark.parametrize("frame, floor", [("floor", True), ("camera-origin", False)])
def test_wand_calibration_in_use_gives_fit_and_floor(conn, frame, floor):
    _wand_timing(conn)
    _calibration(conn, "wand-cal", "AB", use=True)
    _candidate(conn, "wand-cal", frame=frame, applied="2026-01-02")
    positions = capture_status(conn, "c").positions
    assert (positions.fit_px, positions.floor, positions.waiting_id) == (3.1, floor, None)


def test_a_newer_unapplied_calculation_waits(conn):
    _wand_timing(conn)
    _calibration(conn, "result", "AB", at="2026-01-03")
    _candidate(conn, "result")
    assert capture_status(conn, "c").positions.waiting_id == "result"
    _calibration(conn, "imported", "AB", at="2026-01-04", use=True)  # chosen afterwards
    assert capture_status(conn, "c").positions.waiting_id is None


def test_only_the_captures_own_calibration_and_cameras_count(conn):
    _wand_timing(conn)
    _calibration(conn, "other", "ABC")  # places these cameras, but is not this capture's
    assert tree_label(conn, "c") == "no calibration"
    conn.execute("UPDATE captures SET extrinsic_calibration_id='other'")
    positions = capture_status(conn, "c").positions
    assert (positions.cameras_covered, positions.cameras) == (2, 2)  # camera C is elsewhere


def test_a_linked_calibration_without_cameras_is_not_usable(conn):
    _wand_timing(conn)
    _calibration(conn, "empty", "", use=True)
    assert not capture_status(conn, "c").positions.usable
    assert tree_label(conn, "c") == "no calibration"


def test_trials_in_time_order(conn):
    for key, name, start in (("t2", "Second", 20.0), ("t1", None, 1.0)):
        conn.execute("INSERT INTO trials(id,capture_id,name,time_start_s,time_end_s) "
                     "VALUES (?,'c',?,?,?)", (key, name, start, start + 5))
    assert [(t.trial_id, t.name) for t in capture_status(conn, "c").trials] == [
        ("t1", "Unnamed trial"), ("t2", "Second")]
