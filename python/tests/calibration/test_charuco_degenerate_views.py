# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""ChArUco views that fix no homography are left out of the intrinsics solve."""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[2] / "pipeline" / "calibration"))
from calibrate_intrinsics import calibrate_camera_charuco, create_charuco_board  # noqa: E402

K = np.array([[1400.0, 0, 960], [0, 1400.0, 540], [0, 0, 1]])


def _views(board, id_sets):
    """The given corners of the board seen from a different pose per view."""
    points = board.getChessboardCorners()
    rng = np.random.default_rng(1)
    corners, ids = [], []
    for id_set in id_sets:
        rvec = rng.uniform(-0.4, 0.4, 3)
        tvec = np.array([-0.2, -0.15, rng.uniform(0.6, 1.0)])
        projected, _ = cv2.projectPoints(points[id_set], rvec, tvec, K, None)
        corners.append(projected.astype(np.float32))
        ids.append(np.array(id_set, dtype=np.int32).reshape(-1, 1))
    return corners, ids


@pytest.mark.parametrize("fisheye", [False, True])
def test_one_row_one_column_and_nearly_one_row_views_are_dropped(fisheye):
    board = create_charuco_board(8, 11, 0.045, 0.033, "DICT_4X4_50")  # 7 x 10 inner corners
    good = list(range(70))
    one_row = list(range(10, 17))
    one_column = list(range(3, 70, 10))
    all_but_one_in_a_row = list(range(10, 17)) + [55]
    corners, ids = _views(board, [good] * 12 + [one_row, one_column, all_but_one_in_a_row])
    log = []

    result, _ = calibrate_camera_charuco(corners, ids, board, (1920, 1080), use_fisheye=fisheye,
                                         log_fn=log.append)

    assert result.rejected_views == 3
    assert any("3 views" in line for line in log)
    if not fisheye:
        assert result.matrix[0, 0] == pytest.approx(1400.0, rel=1e-3)
