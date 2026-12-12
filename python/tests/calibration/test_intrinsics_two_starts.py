# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""The pinhole solve from two starting values."""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[2] / "pipeline" / "calibration"))
import calibrate_intrinsics  # noqa: E402


@pytest.mark.parametrize("own_fx, warns", [(2139.0, True), (1879.0, False)])
def test_keeps_the_lower_rms_and_warns_when_the_focal_lengths_differ(monkeypatch, own_fx, warns):
    def fake(obj, img, size, k0, dist0, flags):
        fx, rms = (own_fx, 1.094) if k0 is None else (1878.0, 0.968)
        assert bool(flags & cv2.CALIB_USE_INTRINSIC_GUESS) == (k0 is not None)
        return rms, np.diag([fx, fx, 1.0]), np.zeros(5), (), ()

    monkeypatch.setattr(calibrate_intrinsics.cv2, "calibrateCamera", fake)

    rms, k, _, warning = calibrate_intrinsics._calibrate_pinhole([], [], (3840, 2160))

    assert (rms, k[0, 0]) == (0.968, 1878.0)
    assert bool(warning) == warns
