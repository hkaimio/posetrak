# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""A camera's intrinsics from an ``intrinsics_calibrations`` row, and undistortion with them.

The camera model is the tracker's (``Camera::undistort``): a raw pixel is normalised with the
matrix of the raw image (``matrix_original``), the distortion is removed with every stored
coefficient, and the result is projected with the matrix of the undistorted image (``fx, fy,
cx, cy``). The two matrices differ by tens of pixels on a wide lens, so neither can stand in
for the other.
"""
from __future__ import annotations

import cv2
import numpy as np

# cv2 stops after 5 iterations by default, which is short of convergence near the image corners of
# a strongly distorted lens.
_CRITERIA = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 50, 1e-10)


def resolve_intrinsics(row) -> dict:
    """K (undistorted image), K_orig (raw image), dist (1, n) and fisheye of a calibration row.

    A row without ``matrix_original`` has one matrix for both images.
    """
    K = np.array([[row["fx"], 0.0, row["cx"]], [0.0, row["fy"], row["cy"]], [0.0, 0.0, 1.0]], float)
    blob = row["matrix_original"]
    K_orig = np.frombuffer(bytes(blob), "<f8").reshape(3, 3).copy() if blob else K.copy()
    blob = row["dist_coeffs"]
    dist = np.frombuffer(bytes(blob), "<f8").copy() if blob else np.zeros(4)
    if len(dist) < 4:
        dist = np.pad(dist, (0, 4 - len(dist)))
    return {"K": K, "K_orig": K_orig, "dist": dist.reshape(1, -1),
            "fisheye": row["distortion_model"] == "fisheye"}


def undistort_pixels(pts: np.ndarray, K_orig: np.ndarray, dist: np.ndarray, K: np.ndarray,
                     fisheye: bool = False) -> np.ndarray:
    """Raw pixels (..., 2) to undistorted pixels, same shape."""
    pts = np.asarray(pts, dtype=np.float64)
    if pts.size == 0:
        return pts
    flat = pts.reshape(-1, 1, 2)
    if fisheye:
        out = cv2.fisheye.undistortPoints(flat, K_orig, dist, P=K)
    else:
        out = cv2.undistortPointsIter(flat, K_orig, dist, np.eye(3), K, _CRITERIA)
    return out.reshape(pts.shape)
