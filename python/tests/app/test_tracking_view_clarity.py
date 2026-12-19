# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""What a tracking view shows outside the time a run covers, and how it separates markerless
keypoints from markers."""
import numpy as np
import pytest
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QPixmap

from app.ui.content_panels import _ImageCanvas, _MarkerRows, _nearest_tracker_step, _tracked_spans
from tests.app.conftest import wait_until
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
    # The frame loads on a worker: the previous overlay stays until the new image arrives.
    wait_until(qapp, lambda: canvas._joint_xy is None and canvas._marker_xy is None)
    assert canvas._note.startswith("Not tracked at this time")
    assert panel._info_pane._fi_step.text() == "not tracked"

    scrub(last)
    wait_until(qapp, lambda: canvas._joint_xy is not None)
    assert canvas._note is None
    assert panel._info_pane._fi_step.text() == "9"

    grid.set_tracking_run(None)
    assert grid._timeline._ruler._tracked_spans is None and canvas._note is None


def test_filters_reach_the_canvas(panel, qapp):  # noqa: F811
    canvas = _drawn(panel, qapp)
    panel._crop_grid._show_markers.trigger()
    assert not canvas._show_markers and canvas._show_keypoints and canvas._show_hands
    panel._crop_grid._show_keypoints.trigger()
    assert not canvas._show_keypoints and canvas._show_hands
    panel._crop_grid._show_hands.trigger()
    assert not canvas._show_hands
    assert panel._crop_grid._view3d.shown - {"mesh"} == {"skeleton", "predicted"}  # mesh: with a body model


def _painted(**flags):
    """Which of a predicted body keypoint (50, 50), hand keypoint (150, 50) and marker (250, 50)
    show as a ring of their kind's colour: yellow, pink and cyan."""
    canvas = _ImageCanvas(min_h=100)
    canvas.resize(300, 100)
    blank = QPixmap(300, 100)
    blank.fill(QColor(0, 0, 0))
    canvas.show_image(blank, 0.0, 0.0, 1.0)
    canvas.set_overlay(None, None, None, np.array([[50.0, 50.0], [150.0, 50.0], [250.0, 50.0]]),
                       True, True, marker_rows=_MarkerRows(("body", "hand", "marker")), **flags)
    image = canvas.grab().toImage()
    ratio = image.devicePixelRatio()

    def rgb(x, y):
        c = image.pixelColor(int(x * ratio), int(y * ratio))
        return c.red() > 150, c.green() > 150, c.blue() > 150

    assert rgb(50, 50) == rgb(150, 50) == rgb(250, 50) == (False, False, False)  # rings, not discs
    return rgb(56, 50) == (True, True, False), rgb(156, 50) == (True, False, True), \
        rgb(256, 50) == (False, True, True)


@pytest.mark.parametrize("flags,expected", [
    ({}, (True, True, True)),
    ({"show_markers": False}, (True, True, False)),
    ({"show_keypoints": False}, (False, True, True)),
    ({"show_hands": False}, (True, False, True)),
])
def test_predicted_keypoints_and_markers_differ_and_filter(qapp, flags, expected):
    assert _painted(**flags) == expected


def test_a_camera_without_observations_or_outside_the_run_says_so(panel, qapp):  # noqa: F811
    canvas = _drawn(panel, qapp)
    grid = panel._crop_grid
    cam_id = grid._cameras[grid.camera_labels().index("gopro_a")]["camera_instance_id"]
    assert canvas._note is None
    del grid._joint_proj[cam_id]
    grid._load_frame(grid._current_t)
    assert canvas._note == "Camera not in this tracking run"
    grid._obs_kp[cam_id], grid._obs_dots[cam_id] = {}, {}
    grid._load_frame(grid._current_t)
    assert canvas._note == "No observations from this camera"


def test_a_calibration_pose_says_it_has_no_filter_statistics(panel, qapp):  # noqa: F811
    from app.ui.content_panels import CALIBRATION_POSE_VERSION

    _drawn(panel, qapp)
    pane = panel._info_pane
    run_id = panel._run_list.currentItem().data(Qt.ItemDataRole.UserRole)
    panel._conn.execute("UPDATE tracking_results SET nis_value = 3.0, nis_dof = 4 WHERE run_id = ?", (run_id,))
    pane.load_run(run_id)
    assert pane._fi_no_stats.isHidden() and not pane._nis_chart.isHidden()
    panel._conn.execute("UPDATE tracking_results SET n_inlier_observations = NULL, nis_value = NULL, "
                        "nis_dof = NULL, cov_condition_number = NULL WHERE run_id = ?", (run_id,))
    pane.load_run(run_id)
    assert pane._fi_no_stats.text() == "This run stored no filter statistics."
    panel._conn.execute("UPDATE tracking_runs SET posetrak_version = ? WHERE id = ?",
                        (CALIBRATION_POSE_VERSION, run_id))
    pane.load_run(run_id)
    for label in (pane._fi_no_stats, pane._charts_no_stats):
        assert not label.isHidden() and label.text().startswith("No filter statistics for a calibration pose")
    assert pane._nis_chart.isHidden() and pane._cov_chart.isHidden()
