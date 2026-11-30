# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""Tests for the display matrix parsing and picture rotation the frame sources share.

The matrix of a portrait phone recording states 90 degrees clockwise. FFmpeg's
``av_display_rotation_get()`` returns the same turn counter-clockwise, so taking its sign over
yields an upside-down picture.
"""
import struct

import cv2
import numpy as np
import pytest

from posetrak.analysis.native_video import _matrix_rotation, rotate


def _matrix(a, b, c, d, w=1 << 30):
    return struct.pack("<9i", a, b, 0, c, d, 0, 0, 0, w)


def test_portrait_phone_matrix_is_ninety_degrees_clockwise():
    assert _matrix_rotation(_matrix(0, 65536, -65536, 0)) == 90


@pytest.mark.parametrize("abcd, degrees", [
    ((65536, 0, 0, 65536), 0), ((-65536, 0, 0, -65536), 180), ((0, -65536, 65536, 0), 270),
])
def test_other_quarter_turns(abcd, degrees):
    assert _matrix_rotation(_matrix(*abcd)) == degrees


def test_short_matrix_is_refused():
    with pytest.raises(ValueError, match="unreadable"):
        _matrix_rotation(b"\x00" * 10)


def test_rotate_turns_clockwise():
    img = np.arange(24, dtype=np.uint8).reshape(2, 4, 3)
    np.testing.assert_array_equal(rotate(img, 90), cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE))
    assert rotate(img, 0) is img
