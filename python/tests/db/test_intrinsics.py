# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""Python undistortion against the tracker's, and the stored form of manual intrinsics."""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from posetrak.db.intrinsics import resolve_intrinsics, undistort_pixels

# Six cameras of one capture, each with raw detected pixels and the undistorted pixels the tracker
# observed for them (tracking_obs_results). Every camera's two matrices differ; one has 14
# coefficients.
_FIXTURE = json.loads((Path(__file__).parent / "intrinsics_capture_fixture.json").read_text())


@pytest.mark.parametrize("label", sorted(_FIXTURE))
def test_undistortion_equals_the_trackers(label: str) -> None:
    cam = _FIXTURE[label]
    out = undistort_pixels(np.array(cam["raw"]), np.array(cam["K_orig"]), np.array(cam["dist"]),
                           np.array(cam["K"]), cam["fisheye"])
    assert np.linalg.norm(out - np.array(cam["actual"]), axis=1).max() < 0.1


def test_no_distortion_and_one_matrix_leaves_pixels_unchanged() -> None:
    K = np.array([[1000.0, 0, 640], [0, 1000, 480], [0, 0, 1]])
    np.testing.assert_allclose(undistort_pixels(np.array([700.0, 500.0]), K, np.zeros(4), K), [700.0, 500.0])


def test_fisheye_inverts_the_fisheye_model() -> None:
    K_orig = np.array([[600.0, 0, 650], [0, 605, 350], [0, 0, 1]])
    K = np.array([[500.0, 0, 640], [0, 500, 360], [0, 0, 1]])
    dist = np.array([0.05, -0.01, 0.002, 0.0])
    rays = np.array([[[0.3, -0.2]], [[-0.8, 0.5]]])
    raw = cv2.fisheye.distortPoints(rays, K_orig, dist).reshape(-1, 2)
    expected = rays.reshape(-1, 2) * 500.0 + [640, 360]
    np.testing.assert_allclose(undistort_pixels(raw, K_orig, dist, K, fisheye=True), expected, atol=1e-3)


def test_the_fixture_covers_more_than_four_coefficients() -> None:
    assert max(len(c["dist"]) for c in _FIXTURE.values()) == 14


def test_row_keeps_both_matrices_and_every_coefficient() -> None:
    K_orig = np.array([[900.0, 0, 650], [0, 905, 350], [0, 0, 1]])
    row = {"fx": 800.0, "fy": 801.0, "cx": 640.0, "cy": 360.0, "matrix_original": K_orig.tobytes(),
           "dist_coeffs": np.arange(14, dtype=float).tobytes(), "distortion_model": "radtan"}
    intr = resolve_intrinsics(row)
    np.testing.assert_array_equal(intr["K_orig"], K_orig)
    assert intr["K"][0, 0] == 800.0
    np.testing.assert_array_equal(intr["dist"], np.arange(14.0)[None])


def test_manual_entry_stores_the_matrix_its_maps_undistort_into() -> None:
    from app.setup.camera_registry import CalibrationImportDialog

    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.execute("CREATE TABLE intrinsics_calibrations (id, camera_mode_id, calibrated_at, calibration_tool, "
                 "distortion_model, fx, fy, cx, cy, dist_coeffs, image_width, image_height, undistort_mapx, "
                 "undistort_mapy, matrix_original, notes)")
    text = lambda value: SimpleNamespace(text=lambda: value)  # noqa: E731
    errors = []
    dialog = SimpleNamespace(
        _fx=text("900"), _fy=text("900"), _cx=text("640"), _cy=text("360"), _dist=text("-0.3 0.1 0 0"),
        _img_w=text("1280"), _img_h=text("720"), _manual_notes=text(""), _conn=conn, _mode_id="m",
        _error=SimpleNamespace(setText=errors.append, setVisible=lambda _: None),
        _maybe_set_default=lambda _: None, accept=lambda: None)

    CalibrationImportDialog._import_manual(dialog)

    assert not errors
    intr = resolve_intrinsics(conn.execute("SELECT * FROM intrinsics_calibrations").fetchone())
    np.testing.assert_array_equal(intr["K_orig"], [[900, 0, 640], [0, 900, 360], [0, 0, 1]])
    assert abs(intr["K"][0, 0] - 900.0) > 1.0
