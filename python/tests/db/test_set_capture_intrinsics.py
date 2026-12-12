# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""Setting the lens calibration of a capture's videos."""

from __future__ import annotations

import pytest
from click.testing import CliRunner

from posetrak.cli.main import main
from posetrak.db.db import (
    add_capture_video,
    create_camera_mode,
    create_capture,
    set_capture_video_intrinsics,
)


@pytest.fixture()
def capture(session_db_full, registry_db, camera_mode_id):
    """A capture with two chapters of one camera, and a new calibration only in the registry."""
    conn, _, instance, _ = session_db_full
    cap = create_capture(conn, conn.execute("SELECT id FROM mocap_sessions").fetchone()[0])
    add_capture_video(conn, cap, instance, "a.mp4", 0, 99, 60.0)
    add_capture_video(conn, cap, instance, "b.mp4", 0, 99, 60.0)
    conn.commit()
    registry_db.execute(
        "INSERT INTO intrinsics_calibrations (id, camera_mode_id, calibrated_at, calibration_tool, "
        "distortion_model, fx, fy, cx, cy, dist_coeffs) "
        "SELECT 'newcalib', camera_mode_id, '2030-01-01', calibration_tool, distortion_model, "
        "fx + 1, fy, cx, cy, dist_coeffs FROM intrinsics_calibrations WHERE camera_mode_id=? LIMIT 1",
        (camera_mode_id,),
    )
    registry_db.commit()
    return conn, cap, instance


def _videos(conn):
    return [tuple(r) for r in conn.execute(
        "SELECT camera_mode_id, intrinsics_calibration_id FROM capture_videos ORDER BY file_path")]


def test_sets_every_video_of_the_camera_and_copies_the_row(capture, registry_db, camera_mode_id):
    conn, cap, instance = capture
    assert set_capture_video_intrinsics(conn, registry_db, cap, instance, "newcalib") == []
    assert _videos(conn) == [(camera_mode_id, "newcalib")] * 2
    assert conn.execute("SELECT COUNT(*) FROM intrinsics_calibrations WHERE id='newcalib'").fetchone()[0] == 1


def test_warns_about_extrinsics_and_tracking_made_with_the_old_calibration(capture, registry_db):
    conn, cap, instance = capture
    session_id = conn.execute("SELECT session_id FROM captures").fetchone()[0]
    conn.execute("INSERT INTO extrinsic_calibrations (id, session_id, calibrated_at) VALUES ('ext', ?, 'x')",
                 (session_id,))
    conn.execute("UPDATE captures SET extrinsic_calibration_id='ext'")
    conn.commit()
    warnings = set_capture_video_intrinsics(conn, registry_db, cap, instance, "newcalib")
    assert any("extrinsic" in w for w in warnings)
    # Nothing changes the second time, so there is nothing to warn about.
    assert set_capture_video_intrinsics(conn, registry_db, cap, instance, "newcalib") == []


def test_refuses_another_picture_size_and_changes_nothing(capture, registry_db, camera_mode_id):
    conn, cap, instance = capture
    set_capture_video_intrinsics(conn, registry_db, cap, instance, "newcalib")
    model = registry_db.execute("SELECT camera_model_id FROM camera_instances WHERE id=?", (instance,)).fetchone()[0]
    small = create_camera_mode(registry_db, model, width_px=320, height_px=240, nominal_fps=60.0)
    registry_db.execute("UPDATE intrinsics_calibrations SET camera_mode_id=? WHERE id='newcalib'", (small,))
    registry_db.commit()
    before = _videos(conn)
    with pytest.raises(ValueError, match="320x240"):
        set_capture_video_intrinsics(conn, registry_db, cap, instance, "newcalib")
    assert _videos(conn) == before


def test_command_takes_the_camera_label(capture, registry_db, tmp_path):
    conn, cap, instance = capture
    label = conn.execute("SELECT label FROM camera_instances WHERE id=?", (instance,)).fetchone()[0]
    session_path = conn.execute("PRAGMA database_list").fetchone()[2]
    registry_path = registry_db.execute("PRAGMA database_list").fetchone()[2]
    result = CliRunner().invoke(main, [
        "--registry", registry_path, "--session", session_path,
        "capture", "set-intrinsics", cap, label, "newcal"])
    assert result.exit_code == 0, result.output
    assert _videos(conn)[0][1] == "newcalib"
