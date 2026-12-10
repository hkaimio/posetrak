# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""Re-anchoring a camera that was turned: the rotation from two frames, and the calibration stored."""
import sqlite3

import cv2
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from app.setup.extrinsics_solver import CamCalibState
from posetrak.calibration.turned_camera import Turn, estimate_turn, store_turned
from posetrak.db.calibrations import CameraPosition, insert_calibration
from posetrak.db.db import create_session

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
