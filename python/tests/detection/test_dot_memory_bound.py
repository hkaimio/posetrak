# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""The cameras of a dot detection run at a time fit the memory available, and the banded background
median equals the whole-frame one."""
import numpy as np

from posetrak.detection.dot_blob_detector import compute_background
from posetrak.detection.marker_pipeline import MEMORY_SHARE, camera_bytes, cameras_in_memory

GIB = 2 ** 30


def test_banded_median_equals_whole_frame_median():
    rng = np.random.default_rng(0)
    for count in (3, 4, 40):          # odd and even sample counts
        frames = [rng.integers(0, 256, (300, 50), dtype=np.uint8) for _ in range(count)]
        expected = np.median(np.stack(frames), axis=0).astype(np.uint8)
        assert np.array_equal(compute_background(frames), expected)


def test_cameras_in_memory_limits_the_cameras_in_flight():
    per_camera = camera_bytes(40, masked=False)
    assert per_camera < camera_bytes(40, masked=True)
    assert cameras_in_memory(6, per_camera, available=64 * GIB) == 6      # plenty: all of them
    fits = int(3 * GIB * MEMORY_SHARE // per_camera)
    assert 1 <= fits < 6
    assert cameras_in_memory(6, per_camera, available=3 * GIB) == fits    # a small machine: fewer
    assert cameras_in_memory(6, per_camera, available=GIB // 4) == 1      # never fewer than one
