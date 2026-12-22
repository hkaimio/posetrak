# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""Re-anchoring a camera that was turned: the rotation from two frames, and the calibration stored."""
import sqlite3

import cv2
import numpy as np
import pytest
from click.testing import CliRunner
from scipy.spatial.transform import Rotation

from app.setup.extrinsics_solver import CamCalibState
from posetrak.calibration.turned_camera import Turn, estimate_turn, store_turned
from posetrak.cli.main import main
from posetrak.db.calibrations import CameraPosition, insert_calibration
from posetrak.db.db import create_session
from tests.db.deletion_session import row

K = np.array([[600.0, 0.0, 320.0], [0.0, 600.0, 240.0], [0.0, 0.0, 1.0]])
CAMERA = CamCalibState(video_id="v", label="v", K=K, K_orig=K, dist=np.zeros((1, 5)), fisheye=False)


def _scene() -> np.ndarray:
    noise = np.random.default_rng(1).integers(0, 255, (60, 80), np.uint8)
    return cv2.cvtColor(cv2.resize(noise, (640, 480), interpolation=cv2.INTER_CUBIC), cv2.COLOR_GRAY2BGR)


def test_the_turn_of_a_camera_is_read_from_two_frames():
    turned = Rotation.from_rotvec([0.01, -0.02, 0.015]).as_matrix()
    before = _scene()
    after = cv2.warpPerspective(before, K @ turned @ np.linalg.inv(K), (640, 480))
    turn = estimate_turn(before, after, CAMERA)
    assert Rotation.from_matrix(turn.R @ turned.T).magnitude() < np.radians(0.05)


def test_frames_that_do_not_match_are_refused():
    with pytest.raises(ValueError, match="features"):
        estimate_turn(_scene(), np.zeros((480, 640, 3), np.uint8), CAMERA)


def test_only_the_turned_camera_changes_and_stays_in_place(tmp_path):
    conn = create_session(tmp_path / "s.db")
    conn.execute("INSERT INTO mocap_sessions (id, recorded_at) VALUES ('s', '2026-01-01')")
    conn.execute("PRAGMA foreign_keys = OFF")
    R0 = Rotation.from_rotvec([0.1, 0.2, 0.3]).as_matrix()
    t0 = np.array([1.0, 2.0, 3.0])
    old = insert_calibration(conn, session_id="s", method="x",
                             positions=[CameraPosition(c, R0.tobytes(), t0.tobytes(), 1.0) for c in "ab"])
    dR = Rotation.from_rotvec([0.0, 0.01, 0.0]).as_matrix()
    new = store_turned(conn, old, "a", Turn(dR, 0.6, 0.5, 200), capture_id=None)
    rows = {r[0]: (np.frombuffer(r[1]).reshape(3, 3), np.frombuffer(r[2])) for r in conn.execute(
        "SELECT camera_instance_id, R, t FROM extrinsic_entries WHERE extrinsic_calibration_id = ?", (new,))}
    R, t = rows["a"]
    assert np.allclose(R, dR @ R0) and np.allclose(-R.T @ t, -R0.T @ t0)
    assert np.allclose(rows["b"][0], R0) and np.allclose(rows["b"][1], t0)


def test_the_command_stores_the_turn_and_links_the_calibration(tmp_path):
    turned = Rotation.from_rotvec([0.01, -0.02, 0.015]).as_matrix()
    before = _scene()
    video = cv2.VideoWriter(str(tmp_path / "v.avi"), cv2.VideoWriter_fourcc(*"FFV1"), 30, (640, 480))
    for image in (before, cv2.warpPerspective(before, K @ turned @ np.linalg.inv(K), (640, 480))):
        video.write(image)
    video.release()
    conn = create_session(tmp_path / "s.db")
    conn.execute("PRAGMA foreign_keys = OFF")
    row(conn, "mocap_sessions", id="s", recorded_at="2026-01-01")
    row(conn, "camera_models", id="model")
    row(conn, "intrinsics_calibrations", id="lens", camera_mode_id="mode", fx=600.0, fy=600.0, cx=320.0, cy=240.0,
        dist_coeffs=np.zeros(5).tobytes(), matrix_original=K.tobytes())
    row(conn, "camera_instances", id="a", camera_model_id="model", label="left")
    old = insert_calibration(conn, session_id="s", method="x",
                             positions=[CameraPosition("a", np.eye(3).tobytes(), np.zeros(3).tobytes(), 1.0)])
    row(conn, "captures", id="capture", session_id="s", capture_number=1, extrinsic_calibration_id=old)
    row(conn, "capture_videos", id="v", shot_id="capture", camera_instance_id="a", file_path=str(tmp_path / "v.avi"),
        last_video_frame=1, actual_fps=30.0, intrinsics_calibration_id="lens")
    conn.commit()
    args = ["--session", str(tmp_path / "s.db"), "extrinsics", "turned-camera", "--capture", "1", "--camera", "left",
            "--reference-frame", "0", "--frame", "1"]
    used = "SELECT extrinsic_calibration_id FROM captures"

    dry = CliRunner().invoke(main, args)
    assert dry.exit_code == 0 and "pass --store" in dry.output, dry.output
    assert conn.execute(used).fetchone()[0] == old

    stored = CliRunner().invoke(main, [*args, "--store", "--replace"])
    assert stored.exit_code == 0, stored.output
    new = conn.execute(used).fetchone()[0]
    assert new != old
    R = np.frombuffer(conn.execute("SELECT R FROM extrinsic_entries WHERE extrinsic_calibration_id = ?",
                                   (new,)).fetchone()[0]).reshape(3, 3)
    assert Rotation.from_matrix(R @ turned.T).magnitude() < np.radians(0.05)
    conn.close()
