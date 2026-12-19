# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""Re-anchor one camera that was turned on its mount after the calibration.

The room does not move, so the image of its static things before and after the turn gives the
rotation of the camera: features are matched between the two frames and one rotation is fitted to
their rays. The camera's position is kept, and so is every other camera. People moving in the
frames are rejected as outliers. A camera that was *moved* does not fit one rotation (near and far
things shift differently); the fit's residual then is large and the result is refused.
"""
from __future__ import annotations

import sqlite3
from dataclasses import dataclass

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from app.setup.extrinsics_solver import CamCalibState, _undistort_pts
from posetrak.db.calibrations import CalibrationOrigin, CameraPosition, insert_calibration

MIN_MATCHES = 100        # matched features that must agree with the rotation
MAX_RESIDUAL_PX = 2.0    # median; a camera that also changed position does not fit better


@dataclass(frozen=True)
class Turn:
    R: np.ndarray        # (3, 3), a ray of the reference frame's camera coordinates -> of the later one
    degrees: float
    residual_px: float   # median over the matches used
    matches: int


def estimate_turn(before: np.ndarray, after: np.ndarray, camera: CamCalibState) -> Turn:
    """The rotation of *camera* between two BGR frames of it; ValueError when no rotation explains them."""
    sift = cv2.SIFT_create(6000)
    (ka, da), (kb, db) = (sift.detectAndCompute(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), None)
                          for f in (before, after))
    good = [] if da is None or db is None else [
        m[0] for m in cv2.BFMatcher().knnMatch(da, db, 2) if len(m) == 2 and m[0].distance < 0.75 * m[1].distance]
    if len(good) < MIN_MATCHES:
        raise ValueError(f"only {len(good)} features match between the two frames")
    a = _undistort_pts(np.array([ka[m.queryIdx].pt for m in good]), camera)
    b = _undistort_pts(np.array([kb[m.trainIdx].pt for m in good]), camera)

    def rays(u):
        r = np.c_[u, np.ones(len(u))] @ np.linalg.inv(camera.K).T
        return r / np.linalg.norm(r, axis=1, keepdims=True)

    ra, rb = rays(a), rays(b)
    inliers = cv2.findHomography(a, b, cv2.RANSAC, 3.0)[1]
    keep = np.zeros(len(good), bool) if inliers is None else inliers.ravel().astype(bool)
    for _ in range(5):
        if keep.sum() < MIN_MATCHES:
            raise ValueError(f"only {keep.sum()} matched features agree between the two frames")
        rotation = Rotation.align_vectors(rb[keep], ra[keep])[0]
        h = rotation.apply(ra) @ camera.K.T
        error = np.linalg.norm(h[:, :2] / h[:, 2:] - b, axis=1)
        residual = float(np.median(error[keep]))
        keep = error < max(MAX_RESIDUAL_PX, 2.5 * residual)
    if residual > MAX_RESIDUAL_PX:
        raise ValueError(f"no rotation explains the two frames (median {residual:.1f} px); "
                         "the camera may have been moved, not only turned")
    return Turn(rotation.as_matrix(), float(np.degrees(rotation.magnitude())), residual, int(keep.sum()))


def store_turned(conn: sqlite3.Connection, calibration_id: str, camera_instance_id: str, turn: Turn,
                 capture_id: str) -> str:
    """Store a copy of *calibration_id* with one camera turned, as method 'reanchor'; the caller commits."""
    session_id, floor, provisional = conn.execute(
        "SELECT session_id, floor, provisional FROM extrinsic_calibrations WHERE id = ?",
        (calibration_id,)).fetchone()
    positions, found = [], False
    for camera, R, t, fit_px in conn.execute(
            "SELECT camera_instance_id, R, t, fit_px FROM extrinsic_entries WHERE extrinsic_calibration_id = ?",
            (calibration_id,)).fetchall():
        if camera == camera_instance_id:
            found = True
            # x_camera = R x_world + t; the camera centre -R^T t stays where it was.
            R = (turn.R @ np.frombuffer(R).reshape(3, 3)).tobytes()
            t = (turn.R @ np.frombuffer(t)).tobytes()
            fit_px = None
        positions.append(CameraPosition(camera, R, t, fit_px))
    if not found:
        raise ValueError("the calibration does not place this camera")
    return insert_calibration(
        conn, session_id=session_id, method="reanchor", positions=positions,
        origin=CalibrationOrigin(capture_id, floor=None if floor is None else bool(floor),
                                 provisional=None if provisional is None else bool(provisional)))
