# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""What a tracking view shows outside the time a run covers, and how it separates markerless
keypoints from markers."""
import numpy as np
import pytest
from PySide6.QtGui import QColor, QPixmap

from app.ui.content_panels import _ImageCanvas, _nearest_tracker_step, _tracked_spans
from tests.app.test_policy_assignment import editor, messages  # noqa: F401  (fixtures)
from tests.app.test_policy_detection import policy_run  # noqa: F401  (fixture)
from tests.app.test_policy_tracking import sequence  # noqa: F401  (fixture)
from tests.app.test_run_switch_overlay import _STEPS, _drawn, panel  # noqa: F401  (fixture)

_STAMPS = [(10 + i / 100, i) for i in range(5)] + [(11 + i / 100, 5 + i) for i in range(5)]


def test_a_step_is_found_only_within_one_interval_of_it():
    assert _nearest_tracker_step(10.021, _STAMPS) == 2
    assert _nearest_tracker_step(9.991, _STAMPS) == 0
    assert _nearest_tracker_step(11.049, _STAMPS) == 9
    for outside in (0.0, 9.98, 10.5, 11.06, 99.0):
        assert _nearest_tracker_step(outside, _STAMPS) is None
    assert _nearest_tracker_step(1.0, []) is None


def test_a_hole_in_the_steps_splits_the_tracked_span():
    assert _tracked_spans(_STAMPS) == [(10.0, 10.04), (11.0, 11.04)]
    assert _tracked_spans([(3.0, 0)]) == [(3.0, 3.0)]
    assert _tracked_spans([]) == []


def test_outside_the_run_nothing_tracked_is_drawn_and_the_view_says_so(panel, qapp):  # noqa: F811
    canvas = _drawn(panel, qapp)
    grid = panel._crop_grid
    assert canvas._note is None
    assert len(grid._tracking_timestamps) == _STEPS
    # The run of this fixture covers the whole trial: keep only its first ten steps.
    del grid._tracking_timestamps[10:]
    del panel._info_pane._tracking_timestamps[10:]
    grid._show_run_spans()
    first, last = grid._tracking_timestamps[0][0], grid._tracking_timestamps[-1][0]
    assert grid._timeline._ruler._tracked_spans == [
        (round((first - grid._t_start) * 1000), round((last - grid._t_start) * 1000))]

    def scrub(t):
        grid._slider.setValue(round((t - grid._t_start) * 1000))

    scrub(last + 0.15)
    assert canvas._joint_xy is None and canvas._marker_xy is None
    assert canvas._note.startswith("Not tracked at this time")
    assert panel._info_pane._fi_step.text() == "not tracked"

    scrub(last)
    assert canvas._joint_xy is not None and canvas._note is None
    assert panel._info_pane._fi_step.text() == "9"

    grid.set_tracking_run(None)
    assert grid._timeline._ruler._tracked_spans is None and canvas._note is None


def test_filters_reach_the_canvas(panel, qapp):  # noqa: F811
    canvas = _drawn(panel, qapp)
    panel._crop_grid._show_markers.click()
    assert not canvas._show_markers and canvas._show_keypoints
    panel._crop_grid._show_keypoints.click()
    assert not canvas._show_keypoints


def _painted(**flags):
    """The canvas with a predicted keypoint at (50, 50) and a predicted marker at (150, 50)."""
    canvas = _ImageCanvas(min_h=100)
    canvas.resize(200, 100)
    blank = QPixmap(200, 100)
    blank.fill(QColor(0, 0, 0))
    canvas.show_image(blank, 0.0, 0.0, 1.0)
    canvas.set_overlay(None, None, [], np.array([[50.0, 50.0], [150.0, 50.0]]), True, True,
                       predicted_markers=frozenset({1}), **flags)
    image = canvas.grab().toImage()
    ratio = image.devicePixelRatio()
    yellow = lambda x, y: image.pixelColor(int(x * ratio), int(y * ratio)).red() > 150  # noqa: E731
    return yellow(53, 50), yellow(153, 50), yellow(153, 53)


@pytest.mark.parametrize("flags,expected", [
    ({}, (True, False, True)),                          # disc; cross: not beside, on the diagonal
    ({"show_markers": False}, (True, False, False)),
    ({"show_keypoints": False}, (False, False, True)),
])
def test_predicted_keypoints_and_markers_differ_and_filter(qapp, flags, expected):
    assert _painted(**flags) == expected
