# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Video review of a person sequence and its tracking runs on a policy time map.

The sequence is made by the real detection and finalisation steps over synthetic videos (see
test_policy_assignment): a keypoint's x coordinate is the median blue channel of the frame it
was detected on, which identifies the native frame ordinal.
"""
import os
import shutil
import subprocess
import sys

import cv2
import numpy as np
import pytest

from app.ui.content_panels import PersonPanel, TrackingRunPanel
from posetrak.db.sync_repository import SyncConfigRepository
from posetrak.db.time_maps import import_time_map
from tests.app.conftest import REVIEW_VIDEO_RATE as _RATE
from tests.app.conftest import wait_until
from tests.app.test_policy_assignment import editor, messages  # noqa: F401  (fixtures)
from tests.app.test_policy_detection import _FRAMES, _GAP, _interval, policy_run  # noqa: F401
from tests.app.test_policy_tracking import _stored_run, sequence  # noqa: F401  (fixture)


def _grid(conn, sequence_id, tmp_path, qapp):
    panel = PersonPanel(conn, sequence_id, tmp_path / "session.db")
    return panel, panel._crop_grid


def _seek(qapp, grid, time_s):
    """Move the scrubber and wait until every camera shows its frame or a refusal."""
    grid._slider.setValue(round((time_s - grid._t_start) * 1000))

    wait_until(qapp, lambda: not any(
        cell._status_lbl.text().endswith("loading") for cell in grid._cells))


def _shown(grid, videos, index):
    """The ordinal the time map gives, after checking that the image and the keypoints
    drawn are those of that native frame."""
    cam, canvas = grid._cameras[index], grid._cells[index]._canvas
    video = cam["shot_video_id"]
    ordinal = grid._sync_table.lookup(grid._current_t, video)
    jpeg = np.frombuffer(grid._frame_service.get(video, ordinal)[0], np.uint8)
    shown = cv2.imdecode(jpeg, cv2.IMREAD_COLOR).astype(float)
    frames = videos[video][2]
    assert np.argmin([np.abs(shown - frame).mean() for frame in frames]) == ordinal
    assert canvas._obs_kp[0, 0] == pytest.approx(np.median(frames[ordinal][:, :, 0]))
    return ordinal


def test_frames_images_and_keypoints_share_the_native_ordinal(
        sequence, review_videos, tmp_path, qapp):  # noqa: F811
    conn, _, sequence_id = sequence
    panel, grid = _grid(conn, sequence_id, tmp_path, qapp)
    inside_gap = _GAP.start + 4
    _seek(qapp, grid, inside_gap / _RATE)
    for index, support in ((0, "wand seen"), (1, "estimated, long gap")):
        assert _shown(grid, review_videos, index) == inside_gap
        status = grid._cells[index]._status_lbl.text()
        assert status.startswith(f"{inside_gap} / {_FRAMES - 1} · {support}")
    # Stepping visits every native frame, unqualified ones included.
    visited = []
    for _ in range(_GAP.stop - inside_gap + 2):
        grid._step_frames(1)
        visited.append(grid._sync_table.lookup(grid._current_t, "video-a"))
    assert visited == list(range(inside_gap + 1, _GAP.stop + 3))
    assert 0 < grid._slider.singleStep() <= 1000 / _RATE
    # While a frame is decoded, the previous image and its keypoints stay together.
    canvas = grid._cells[0]._canvas
    before = canvas._pixmap.cacheKey(), float(canvas._obs_kp[0, 0])
    grid._slider.setValue(round((75 / _RATE - grid._t_start) * 1000))
    assert grid._cells[0]._status_lbl.text().endswith("loading")
    assert (canvas._pixmap.cacheKey(), float(canvas._obs_kp[0, 0])) == before
    _seek(qapp, grid, 75 / _RATE)
    assert _shown(grid, review_videos, 0) == 75
    # What would address frames by frame rate stays off.
    assert not grid._show_seg.isEnabled()
    assert grid._proxy_cache is None and grid._hand_redetect is None
    panel.shutdown()


def test_a_video_that_differs_from_the_ledger_is_refused_with_its_reason(sequence, tmp_path, qapp):  # noqa: F811
    conn, _, sequence_id = sequence
    path = conn.execute("SELECT file_path FROM capture_videos WHERE id='video-a'").fetchone()[0]
    changed = tmp_path / "changed.mp4"
    shutil.copy(path, changed)
    with changed.open("ab") as stream:
        stream.write(b"x")
    conn.execute("UPDATE capture_videos SET file_path=? WHERE id='video-a'", (str(changed),))
    conn.commit()
    panel, grid = _grid(conn, sequence_id, tmp_path, qapp)
    _seek(qapp, grid, 70 / _RATE)
    wait_until(qapp, lambda: "differs from the file" in grid._cells[0]._status_lbl.text())
    assert grid._cells[0]._canvas._pixmap is None
    assert grid._cells[1]._canvas._pixmap is not None
    panel.shutdown()


def _shifted_config(conn, offset_s):
    """Another time map over the same ledgers, *offset_s* later than the sequence's."""
    own = conn.execute("SELECT sync_config_id FROM pose_observation_sequences").fetchone()[0]
    policy = SyncConfigRepository(conn).load_policy(own)
    ledgers = {v.video_id: v.ledger for v in policy.configuration.videos}
    clock = {"id": "clock", "pts_segment": 0, "rate": 1.0, "offset_s": offset_s, "source_kind": "manual",
             "reference": {"id": "beacon", "kind": "beacon_effective", "location": [0.0, 0.0]},
             "uncertainty": {"covariance": None, "systematic_status": "unknown"}}
    return import_time_map(conn, "capture", {
        "schema": "posetrak.time-map.v2",
        "required_capabilities": ["frame-ledger-v1", "support-intervals-v2", "spatial-reference-v1"],
        "policy": {"id": "qualified"},
        "videos": {video_id: {
            "camera_id": f"cam-{video_id[-1]}", "source_sha256": ledger.source_sha256,
            "ledger": ledger.to_dict(), "models": [clock],
            "intervals": [_interval(0, _FRAMES, "observed")]} for video_id, ledger in ledgers.items()},
    }, verify_sources=False)


def test_tracking_run_is_shown_on_the_timing_it_used(
        sequence, review_videos, tmp_path, qapp):  # noqa: F811
    conn, _, sequence_id = sequence
    _stored_run(conn, sequence_id, "own")
    shifted = _shifted_config(conn, 4 / _RATE)
    _stored_run(conn, sequence_id, "other")
    conn.execute("UPDATE tracking_runs SET sync_config_id=?, ran_at='2025-01-01' WHERE id='other'", (shifted,))
    conn.commit()
    panel, grid = _grid(conn, sequence_id, tmp_path, qapp)  # selects the newest run, 'own'
    _seek(qapp, grid, 70 / _RATE)
    assert _shown(grid, review_videos, 0) == 70
    assert panel._scale_btn.isEnabled() and panel._scale_refusal.text() == ""

    panel._run_list.setCurrentRow(1)
    wait_until(qapp, lambda: grid._loader is None)
    _seek(qapp, grid, 71 / _RATE)
    assert _shown(grid, review_videos, 0) == 67  # 4 frames earlier on the shifted map
    assert not panel._scale_btn.isEnabled()
    assert "another timing configuration" in panel._scale_refusal.text()

    panel._run_list.setCurrentRow(0)
    wait_until(qapp, lambda: grid._loader is None)
    _seek(qapp, grid, 72 / _RATE)
    assert _shown(grid, review_videos, 0) == 72
    panel.shutdown()

    run_panel = TrackingRunPanel(conn, "other", tmp_path / "session.db")
    assert run_panel._crop_grid._timing_config_id == shifted
    wait_until(qapp, lambda: run_panel._crop_grid._loader is None)
    run_panel.shutdown()


def test_timing_that_cannot_address_the_observations_shows_why(sequence, tmp_path, qapp, monkeypatch):  # noqa: F811
    conn, _, sequence_id = sequence

    def refuse(*args):
        raise ValueError("Missing verified sequence/video binding")

    monkeypatch.setattr("posetrak.db.timed_observations.load_sequence_frames", refuse)
    panel, grid = _grid(conn, sequence_id, tmp_path, qapp)
    from PySide6.QtWidgets import QLabel

    assert any("Missing verified sequence/video binding" in label.text()
               for label in grid.findChildren(QLabel))
    assert not grid._cells
    grid.set_tracking_run(None)
    panel.shutdown()


_NEVER_SHUT_DOWN = """
from types import SimpleNamespace
from PySide6.QtWidgets import QApplication
app = QApplication([])
from app.setup.policy_scrub import PolicyFrameService
ledger = SimpleNamespace(frames=[SimpleNamespace(pts=0, time_base='1/1', pts_segment=0)])
service = PolicyFrameService([{'shot_video_id': 'v', 'file_path': 'x'}], {'v': ledger})
"""


def test_frame_readers_never_shut_down_do_not_abort_interpreter_exit():
    result = subprocess.run(
        [sys.executable, "-c", _NEVER_SHUT_DOWN], capture_output=True, text=True, timeout=60,
        env=dict(os.environ, QT_QPA_PLATFORM="offscreen", PYTHONPATH=os.pathsep.join(sys.path)))
    assert result.returncode == 0, result.stderr


def test_camera_grid_holds_one_cell_per_camera_and_nothing_else(sequence, tmp_path, qapp):  # noqa: F811
    conn, _, sequence_id = sequence
    panel, grid = _grid(conn, sequence_id, tmp_path, qapp)
    try:
        grid._repopulate_grid()
        assert grid._grid.count() == len(grid._cameras) == len(grid._cells)
    finally:
        panel.shutdown()


def test_timeline_inlier_counts_are_computed_once_and_match_a_per_camera_refresh(
        sequence, tmp_path, qapp, monkeypatch):  # noqa: F811
    import app.ui.content_panels as content_panels

    real = content_panels.compute_inlier_camera_counts
    calls = []
    monkeypatch.setattr(content_panels, "compute_inlier_camera_counts",
                        lambda obs: calls.append(1) or real(obs))
    conn, _, sequence_id = sequence
    panel, grid = _grid(conn, sequence_id, tmp_path, qapp)
    try:
        assert len(grid._cameras) > 1
        assert len(calls) == 1
        built = {frame: counts.copy() for frame, counts in grid._timeline_inlier_counts.items()}
        statuses = dict(grid._timeline_status_by_cam)
        assert built
        for cam in grid._cameras:  # an edit refresh recounts every camera
            grid._refresh_timeline_status(cam["camera_instance_id"])
        def same(a, b):
            return a.keys() == b.keys() and all(np.array_equal(a[k], b[k]) for k in a)

        assert same(grid._timeline_inlier_counts, built)
        assert statuses.keys() == grid._timeline_status_by_cam.keys()
        assert all(same(grid._timeline_status_by_cam[c], statuses[c]) for c in statuses)
    finally:
        panel.shutdown()
