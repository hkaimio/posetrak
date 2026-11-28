# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Keypoint editing on a person sequence on a policy time map.

The sequence is the synthetic one of test_policy_tracking: camera a is observed throughout,
camera b has an unqualified stretch, and the two cameras' frame ordinals coincide in time.
"""
from PySide6.QtCore import QEvent, Qt
from PySide6.QtGui import QKeyEvent

from app.ui.content_panels import PersonPanel
from app.ui.hand_redetect_worker import HandRedetectWorker
from tests.app.conftest import REVIEW_VIDEO_RATE as _RATE
from tests.app.test_policy_assignment import editor, messages  # noqa: F401  (fixtures)
from tests.app.test_policy_detection import _GAP, policy_run  # noqa: F401  (fixture)
from tests.app.test_policy_person_review import _seek
from tests.app.test_policy_tracking import sequence  # noqa: F401  (fixture)

_UNQUALIFIED = _GAP.start + 4


def _open(conn, sequence_id, tmp_path):
    panel = PersonPanel(conn, sequence_id, tmp_path / "session.db")
    grid = panel._crop_grid
    grid._edit_btn.setChecked(True)
    return panel, grid


def _rows(conn):
    return [tuple(row) for row in conn.execute(
        "SELECT camera_instance_id, video_frame FROM pose_observation_edits "
        "ORDER BY camera_instance_id, video_frame")]


def _select(grid, camera, keypoint):
    grid._cells[camera]._canvas.keypoint_selected.emit(keypoint)


def _drawn(grid, camera, keypoint):
    return tuple(grid._cells[camera]._canvas._obs_kp[keypoint])


def _press(grid, key, modifiers=Qt.KeyboardModifier.NoModifier):
    assert grid._handle_key(QKeyEvent(QEvent.Type.KeyPress, key, modifiers))


def test_editing_is_on_and_what_seeks_by_opencv_index_is_off(sequence, tmp_path, qapp, monkeypatch):  # noqa: F811
    conn, _, sequence_id = sequence

    def never(*args, **kwargs):
        raise AssertionError("hand redetection started on a time map")

    monkeypatch.setattr(HandRedetectWorker, "__init__", never)
    panel, grid = _open(conn, sequence_id, tmp_path)
    assert grid._edit_mode and grid._edit_btn.isEnabled() and grid._chain_btn.isEnabled()
    assert grid._hand_redetect is None
    redetect = grid._auto_redetect_chk
    assert not redetect.isEnabled() and not redetect.isChecked()
    assert "Hand redetection is off" in redetect.toolTip()
    assert "segmentation overlay is off" in grid._show_seg.toolTip() and not grid._show_seg.isEnabled()
    assert "Playback is off" in grid._play_btn.toolTip() and not grid._play_btn.isEnabled()
    panel.shutdown()


def test_edits_are_stored_at_the_shown_ordinal_and_shown_after_reopening(sequence, tmp_path, qapp):  # noqa: F811
    conn, _, sequence_id = sequence
    panel, grid = _open(conn, sequence_id, tmp_path)
    _seek(qapp, grid, _UNQUALIFIED / _RATE)
    assert "unqualified" in grid._cells[1]._status_lbl.text()
    original = _drawn(grid, 1, 11)
    detected = _drawn(grid, 1, 10)
    _seek(qapp, grid, (_UNQUALIFIED + 1) / _RATE)
    neighbour = _drawn(grid, 1, 10)
    _seek(qapp, grid, _UNQUALIFIED / _RATE)

    _select(grid, 1, 10)
    grid._cells[1]._canvas.keypoint_moved.emit(10, 20.0, 30.0)
    _select(grid, 1, 11)
    _press(grid, Qt.Key.Key_Space)  # exclude
    assert _rows(conn) == [("cam-b", _UNQUALIFIED)]
    panel.shutdown()

    panel, grid = _open(conn, sequence_id, tmp_path)
    _seek(qapp, grid, _UNQUALIFIED / _RATE)
    assert _drawn(grid, 1, 10) == (20.0, 30.0, 1.0)
    assert _drawn(grid, 1, 11) == (original[0], original[1], 0.0)
    _seek(qapp, grid, (_UNQUALIFIED + 1) / _RATE)
    assert _drawn(grid, 1, 10) == neighbour

    _seek(qapp, grid, _UNQUALIFIED / _RATE)
    _select(grid, 1, 11)
    _press(grid, Qt.Key.Key_Space)  # restore
    assert _drawn(grid, 1, 11)[2] == 1.0
    # Ctrl+click on the timeline removes an edit: the detection is back.
    grid._timeline.set_active_camera(1)
    grid._on_timeline_keyframe_toggle(10, round((_UNQUALIFIED / _RATE - grid._t_start) * 1000))
    assert _drawn(grid, 1, 10) == detected
    assert _rows(conn) == [("cam-b", _UNQUALIFIED)]
    panel.shutdown()


def test_no_edit_while_the_frame_is_not_on_screen(sequence, tmp_path, qapp):  # noqa: F811
    conn, _, sequence_id = sequence
    panel, grid = _open(conn, sequence_id, tmp_path)
    _seek(qapp, grid, 62 / _RATE)
    shown = grid._cells[0]._canvas._obs_kp[0, 0]
    _select(grid, 0, 3)
    grid._copy_keypoints()
    grid._on_kp_picked(4)
    # The previous frame stays on screen until the new one is decoded.
    grid._slider.setValue(round((75 / _RATE - grid._t_start) * 1000))
    canvas = grid._cells[0]._canvas
    assert canvas._obs_kp[0, 0] == shown

    canvas.keypoint_moved.emit(3, 1.0, 1.0)
    canvas.placement_clicked.emit(5.0, 5.0)
    grid._nudge_keypoint(1.0, 0.0)
    grid._toggle_outlier()
    grid._set_outlier_selected(True)
    grid._paste_keypoints()
    assert _rows(conn) == []
    assert grid._pending_place_kp_idx == 4  # still armed
    assert "frame 75 is not on screen" in grid._edit_refusal.text()
    assert not grid._edit_refusal.isHidden()

    _seek(qapp, grid, 75 / _RATE)
    grid._paste_keypoints()
    assert grid._edit_refusal.isHidden()
    assert _rows(conn) == [("cam-a", 75)]
    panel.shutdown()


def test_stepping_and_ranges_use_consecutive_native_frames(sequence, tmp_path, qapp):  # noqa: F811
    conn, _, sequence_id = sequence
    panel, grid = _open(conn, sequence_id, tmp_path)
    _seek(qapp, grid, 45 / _RATE)

    def ordinal():
        return grid._sync_table.lookup(grid._current_t, "video-a")

    visited = []
    for _ in range(30):
        _press(grid, Qt.Key.Key_D)
        visited.append(ordinal())
    assert visited == list(range(46, 76))
    _press(grid, Qt.Key.Key_A)
    assert ordinal() == 74

    _seek(qapp, grid, 60 / _RATE)
    _select(grid, 0, 3)
    for _ in range(5):
        _press(grid, Qt.Key.Key_D, Qt.KeyboardModifier.ShiftModifier)
    grid._set_outlier_selected(True)
    assert _rows(conn) == [("cam-a", frame) for frame in range(60, 66)]

    # A range dragged on the timeline ends between slider steps; no frame is left out.
    grid._range_start_v = round((50 / _RATE - grid._t_start) * 1000)
    grid._range_end_v = round((57 / _RATE - grid._t_start) * 1000)
    assert grid._range_frame_set("video-a") == set(range(50, 58))
    panel.shutdown()


def test_a_frame_without_a_stored_detection_says_so(sequence, tmp_path, qapp):  # noqa: F811
    conn, _, sequence_id = sequence
    conn.execute("DELETE FROM pose_observations WHERE camera_instance_id='cam-a' AND video_frame=60")
    conn.commit()
    panel, grid = _open(conn, sequence_id, tmp_path)
    _seek(qapp, grid, 60 / _RATE)
    assert "no stored detection" in grid._cells[0]._status_lbl.text()
    assert "no stored detection" not in grid._cells[1]._status_lbl.text()
    panel.shutdown()
