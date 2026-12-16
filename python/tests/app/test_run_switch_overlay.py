# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Switching the tracking run shown by a person panel: every overlay that depends on the run
follows the selection, without being posed for steps that are not on screen."""
import struct

import numpy as np
import pytest
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest

from app.ui.content_panels import _ACTIVE_LOADERS, PersonPanel
from tests.app.conftest import wait_until
from tests.app.test_policy_assignment import editor, messages  # noqa: F401  (fixtures)
from tests.app.test_policy_detection import policy_run  # noqa: F401  (fixture)
from tests.app.test_policy_tracking import sequence  # noqa: F401  (fixture)

_STEPS = 50
_DOT_A, _DOT_B = (100.0, 100.0), (200.0, 150.0)


def _skeleton(markers):
    return ("joints:\n- {name: root}\n- {name: head, parent: root, type: fixed, offset: [0.0, 0.2, 0.0]}\nmarkers:\n"
            + "".join(f"- {{name: {name}, parent: head, openpose_keypoint: {kp}}}\n"
                      for name, kp in markers))


def _add_run(conn, sequence_id, run_id, ran_at, markers, root_x, dot, outlier):
    """A run whose root stands at x = *root_x* and whose first marker took the dot at *dot*."""
    config, t0 = conn.execute(
        "SELECT sync_config_id, time_start_s FROM pose_observation_sequences WHERE id = ?",
        (sequence_id,)).fetchone()
    names = "[" + ",".join(f'"{n}"' for n, _ in markers) + "]"
    conn.execute("INSERT INTO skeletons(id,name,yaml_content,created_at) VALUES (?,?,?,'2026-01-01')",
                 (f"skel-{run_id}", run_id, _skeleton(markers)))
    conn.execute(
        "INSERT INTO tracking_runs(id,observation_sequence_id,tracker_config_id,skeleton_id,"
        "extrinsic_calibration_id,sync_config_id,ran_at,posetrak_version,active_camera_ids,marker_names,"
        "status) VALUES (?,?,'c',?,'ext',?,?,'t','[\"gopro_a\"]',?,'complete')",
        (run_id, sequence_id, f"skel-{run_id}", config, ran_at, names))
    state = np.zeros(12, "<f8")  # no state slots: root pose and root velocities
    state[:3] = (root_x, 0.0, 3.0)
    obs = np.full((1, len(markers), 8), np.nan, np.float32)
    obs[0, 0] = [*dot, *dot, 0, not outlier, outlier, 0]
    for step in range(_STEPS):
        conn.execute(
            "INSERT INTO tracking_results(run_id,person_id,tracker_step,is_smoothed,timestamp_s,"
            "tracking_lost,state,cov_diag) VALUES (?,0,?,0,?,0,?,x'00')",
            (run_id, step, t0 + step / 120, state.tobytes()))
        conn.execute("INSERT INTO tracking_obs_results(run_id,person_id,tracker_step,obs_blob) "
                     "VALUES (?,0,?,?)", (run_id, step, obs.tobytes()))


@pytest.fixture
def panel(sequence, tmp_path, qapp):  # noqa: F811
    conn, _, sequence_id = sequence
    conn.execute("UPDATE extrinsic_entries SET R = ?, t = ? WHERE camera_instance_id = 'cam-a'",
                 (np.eye(3).tobytes(), np.zeros(3).tobytes()))
    conn.execute("INSERT INTO intrinsics_calibrations(id,camera_mode_id,fx,fy,cx,cy,dist_coeffs,"
                 "image_width,image_height,calibrated_at) "
                 "SELECT 'intr-test',camera_mode_id,100,100,32,24,NULL,64,48,'now' "
                 "FROM capture_videos WHERE camera_instance_id = 'cam-a'")
    conn.execute("UPDATE capture_videos SET intrinsics_calibration_id = 'intr-test' "
                 "WHERE camera_instance_id = 'cam-a'")
    dots = struct.pack("<i", 2) + np.array(
        [[*_DOT_A, 1, 1, 1, 1, 1, 0, -1], [*_DOT_B, 1, 1, 1, 1, 1, 0, -1]], "<f4").tobytes()
    conn.executemany(
        "INSERT INTO pose_observations(sequence_id,camera_instance_id,video_frame,timestamp_s,"
        "person_id,source,kp_blob) VALUES (?,'cam-a',?,0,0,'dots',?)",
        [(sequence_id, frame, dots) for frame in range(600)])
    # Newest first in the list: A is selected when the panel opens.
    _add_run(conn, sequence_id, "run-a", "2026-01-02", [("nose", 0)], 0.0, _DOT_A, outlier=0)
    _add_run(conn, sequence_id, "run-b", "2026-01-01", [("nose", 0), ("extra", 1)], 0.5, _DOT_B,
             outlier=1)
    conn.commit()
    panel = PersonPanel(conn, sequence_id, tmp_path / "session.db")
    panel.resize(900, 600)
    panel.show()
    yield panel
    wait_until(qapp, lambda: not _ACTIVE_LOADERS)
    panel.shutdown()
    panel.close()


def _select(panel, run_id):
    runs = panel._run_list
    item = next(runs.item(i) for i in range(runs.count())
                if runs.item(i).data(Qt.ItemDataRole.UserRole) == run_id)
    runs.scrollToItem(item)
    QTest.mouseClick(runs.viewport(), Qt.MouseButton.LeftButton, pos=runs.visualItemRect(item).center())
    assert runs.currentItem() is item


def _drawn(panel, qapp):
    """What camera a's canvas draws once the selected run's overlay has loaded."""
    grid = panel._crop_grid
    canvas = grid._cells[grid.camera_labels().index("gopro_a")]._canvas
    wait_until(qapp, lambda: not _ACTIVE_LOADERS and canvas._joint_xy is not None)
    return canvas


def _assert_run(canvas, root_u, n_markers, statuses, outlier):
    assert canvas._show_tracked
    assert canvas._joint_xy["root"][0] == pytest.approx(root_u)
    assert canvas._armature is not None
    assert canvas._marker_xy.shape == (n_markers, 2)
    assert canvas._marker_xy[0, 0] == pytest.approx(root_u)
    assert canvas._dot_status == statuses
    assert bool(canvas._outlier_kp_mask[0]) is outlier


_A = (32.0, 1, [("inlier", "nose"), ("unassigned", None)], False)
_B = (32.0 + 100 * 0.5 / 3.0, 2, [("unassigned", None), ("outlier", "nose")], True)


def test_overlays_follow_the_selected_run(panel, qapp):
    _assert_run(_drawn(panel, qapp), *_A)
    _select(panel, "run-b")
    _assert_run(_drawn(panel, qapp), *_B)
    _select(panel, "run-a")
    _assert_run(_drawn(panel, qapp), *_A)


def test_switching_before_the_previous_run_loaded_shows_the_last_selection(panel, qapp):
    _select(panel, "run-b")
    _assert_run(_drawn(panel, qapp), *_B)


def test_only_steps_on_screen_are_posed(panel, qapp):
    """Posing and projecting every step of a long run takes minutes, during which nothing of it shows."""
    _select(panel, "run-b")
    _drawn(panel, qapp)
    grid = panel._crop_grid
    assert len(grid._tracking_timestamps) == _STEPS
    for by_camera in (grid._joint_proj, grid._marker_proj, grid._resolved_markers, grid._outlier_masks):
        assert len(by_camera["cam-a"]) == 1


def test_hiding_the_skeleton_and_predictions_follows_the_menu_across_runs(panel, qapp):
    _drawn(panel, qapp)
    panel._crop_grid._show_tracked.trigger()
    panel._crop_grid._show_skeleton.trigger()
    _select(panel, "run-b")
    canvas = _drawn(panel, qapp)
    assert not canvas._show_tracked and canvas._armature is None
    assert not panel._crop_grid._view3d.shown & {"skeleton", "predicted"}
    panel._crop_grid._show_tracked.trigger()
    panel._crop_grid._show_skeleton.trigger()
    _assert_run(_drawn(panel, qapp), *_B)


def test_camera_cells_draw_no_body_whatever_the_body_layer(panel, qapp):
    """The body mesh is drawn by the 3-D view only: no camera cell poses or draws one."""
    canvas = _drawn(panel, qapp)
    grid = panel._crop_grid
    grid._view3d.hide()
    posed = []
    grid._scene.bodies = lambda step: posed.append(step) or []
    for on in (True, False, True):
        grid._show_body.setChecked(on)
        grid._load_frame(grid._current_t)
        wait_until(qapp, lambda: not _ACTIVE_LOADERS)
        canvas.grab()
    assert posed == []


def test_a_keypoint_the_manifest_has_no_slot_for_is_not_predicted(panel, qapp):
    _drawn(panel, qapp)
    conn = panel._crop_grid._conn
    (sequence_id,) = conn.execute("SELECT observation_sequence_id FROM tracking_runs WHERE id='run-b'").fetchone()
    conn.execute("DELETE FROM pose_sequence_keypoints WHERE sequence_id = ?", (sequence_id,))
    conn.execute("INSERT INTO pose_sequence_keypoints(sequence_id,obs_source,keypoint_idx,name,source) "
                 "VALUES (?,'body',0,'coco133:nose','coco133')", (sequence_id,))
    conn.commit()
    _select(panel, "run-b")
    marker_xy = _drawn(panel, qapp)._marker_xy
    assert np.isfinite(marker_xy[0]).all() and np.isnan(marker_xy[1]).all()
