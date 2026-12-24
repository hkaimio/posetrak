# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Cutie initialisation panel and worker on policy-timed captures, with a stand-in Cutie model.

The videos and the time map are those of test_policy_scrub. The stand-in records every image it
is given, so a test can tell which frame each mask was computed from.
"""
import shutil

import cv2
import numpy as np
import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QWidget

from app.pose import cutie_worker
from app.pose.cutie_init_panel import CutieInitPanel
from app.pose.cutie_worker import CutieWorker
from posetrak.db import seg_revisions as sr
from posetrak.db.trial_sync import set_trial_effective_config
from tests.app.conftest import REVIEW_VIDEO_RATE as _RATE
from tests.app.conftest import wait_until
from tests.app.test_policy_scrub import _OFFSET_B, _import_policy, _session

pytestmark = pytest.mark.usefixtures("no_sam2_model")

torch = pytest.importorskip("torch")


class _Processor:
    """Stands in for Cutie's InferenceCore; the mask it returns is the seed mask."""

    def __init__(self, images):
        self.images, self.mask = images, None

    def step(self, image, mask=None, objects=None):
        rgb = (image.cpu().numpy().transpose(1, 2, 0) * 255).round().astype(np.uint8)
        self.images.append(rgb[:, :, ::-1].copy())
        if mask is not None:
            self.mask = mask
        return self.mask

    def output_prob_to_mask(self, out):
        return out


@pytest.fixture
def fed(monkeypatch):
    """Every BGR image given to the stand-in model, in order."""
    images = []
    monkeypatch.setattr(CutieWorker, "_load_cutie", lambda self: object())
    monkeypatch.setattr(CutieWorker, "_new_processor", lambda self, model: _Processor(images))
    return images


def _jpeg(image):
    data = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 85])[1]
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def _run(path, ledger, direction, first, init, last):
    """Run a worker in this thread; return (frame numbers of its masks, error messages)."""
    worker = CutieWorker(str(path), init, np.ones((48, 64), np.uint8), ["Alice"], first, last,
                         direction, device="cpu", ledger=ledger)
    frames, errors = [], []
    worker.mask_ready.connect(lambda batch: frames.extend(f for f, _ in batch))
    worker.error.connect(errors.append)
    worker.run()
    return frames, errors


def test_forward_feeds_each_native_ordinal_of_the_range_once(qapp, review_videos, fed):
    path, index, images = review_videos["video-b"]  # has B-frames
    frames, errors = _run(path, index.ledger, "forward", 40, 40, 100)
    assert errors == []
    assert frames == list(range(40, 101))
    assert len(fed) == len(frames)
    assert all(np.array_equal(image, images[n]) for n, image in zip(frames, fed))


def test_backward_decodes_once_and_tracks_from_the_seed_down(qapp, review_videos, fed, monkeypatch):
    path, index, images = review_videos["video-b"]
    read = []
    original = cutie_worker.ReviewDecoder.read
    monkeypatch.setattr(cutie_worker.ReviewDecoder, "read",
                        lambda self, n, *a: read.append(n) or original(self, n, *a))
    frames, errors = _run(path, index.ledger, "backward", 30, 90, 90)
    assert errors == []
    assert read == list(range(30, 91))
    assert frames == list(range(89, 29, -1))
    assert np.array_equal(fed[0], images[90])  # the seed, as decoded
    assert all(np.array_equal(image, _jpeg(images[n])) for n, image in zip(frames, fed[1:]))


@pytest.mark.parametrize("limit, value, message", [
    ("MAX_BACKWARD_FRAMES", 10, "over the limit of 10 frames"),
    ("MAX_BACKWARD_BYTES", 2000, "buffered frames"),
])
def test_backward_range_over_the_memory_bound_is_refused(
        qapp, review_videos, fed, monkeypatch, limit, value, message):
    monkeypatch.setattr(cutie_worker, limit, value)
    path, index, _ = review_videos["video-a"]
    frames, errors = _run(path, index.ledger, "backward", 30, 90, 90)
    assert frames == [] and fed == []
    assert len(errors) == 1 and message in errors[0]


@pytest.mark.parametrize("direction", ["forward", "backward"])
def test_a_changed_file_stops_the_job_with_the_reason(
        qapp, tmp_path, review_videos, fed, direction):
    path, index, _ = review_videos["video-a"]
    changed = shutil.copy(path, tmp_path / "changed.mp4")
    with open(changed, "ab") as stream:
        stream.write(b"x")
    frames, errors = _run(changed, index.ledger, direction, 30, 40, 50)
    assert frames == [] and fed == []
    assert len(errors) == 1
    assert "differs from the file" in errors[0] and "changed.mp4" in errors[0]


def test_a_missing_file_is_not_reported_as_a_cutie_setup_problem(qapp, tmp_path, review_videos, fed):
    _, index, _ = review_videos["video-a"]
    frames, errors = _run(tmp_path / "gone.mp4", index.ledger, "forward", 0, 0, 5)
    assert frames == [] and len(errors) == 1
    assert "gone.mp4" in errors[0] and not errors[0].startswith("CUTIE_SETUP_ERROR")


@pytest.mark.parametrize("direction, expected", [
    ("forward", [("open",), ("set", 5)] + [("read",)] * 3 + [("release",)]),
    ("backward", [("open",), ("set", 3)] + [("read",)] * 2 + [("release",)]
     + [("open",), ("set", 5), ("read",), ("release",)]),
])
def test_without_a_ledger_frames_are_read_by_opencv_index(qapp, fed, monkeypatch, direction, expected):
    calls = []

    class Capture:
        def __init__(self, path):
            calls.append(("open",))

        def set(self, prop, value):
            assert prop == cv2.CAP_PROP_POS_FRAMES
            calls.append(("set", value))

        def read(self):
            calls.append(("read",))
            return True, np.zeros((48, 64, 3), np.uint8)

        def release(self):
            calls.append(("release",))

    monkeypatch.setattr(cutie_worker.cv2, "VideoCapture", Capture)
    frames, errors = _run("video", None, direction, 3, 5, 7)
    assert errors == []
    assert frames == ([5, 6, 7] if direction == "forward" else [4, 3])
    assert calls == expected


# -- panel --------------------------------------------------------------


@pytest.fixture
def conn(tmp_path, review_videos):
    conn = _session(tmp_path, review_videos)
    _import_policy(conn, review_videos)
    conn.execute("INSERT INTO capture_persons (id, capture_id, name, created_at) "
                 "VALUES ('p1', 'capture', 'Alice', 'test')")
    conn.commit()
    yield conn
    conn.close()


def _seek(panel, video, ordinal):
    time_s = panel._native.timing.frame_to_global_time(ordinal, video)
    panel._scrubber.setValue(round(time_s * 1000))


def _wait_shown(qapp, panel, ordinal):
    cam = panel._cam_combo.currentData()
    wait_until(qapp, lambda: (cam["id"], ordinal) in panel._native_images)
    assert panel._local_frame_for(cam) == ordinal


def _paint(panel):
    panel._person_btn_group.button(1).click()
    panel._tool_paint_btn.click()
    panel._on_left_click(20, 20)


def test_panel_shows_each_camera_native_frame_at_the_shared_time(qapp, conn, review_videos):
    panel = CutieInitPanel(conn, "capture")
    try:
        _seek(panel, "video-a", 70)
        _wait_shown(qapp, panel, 70)
        assert np.array_equal(panel._native_images["video-a", 70], review_videos["video-a"][2][70])
        assert "70 / " in panel._frame_label.text() and "wand seen" in panel._frame_label.text()
        panel._cam_combo.setCurrentIndex(1)  # camera b starts _OFFSET_B later
        ordinal = 70 - round(_OFFSET_B * _RATE)
        _wait_shown(qapp, panel, ordinal)
        assert np.array_equal(panel._native_images["video-b", ordinal],
                              review_videos["video-b"][2][ordinal])
        assert not panel._queue_pose_btn.isEnabled()
        assert not panel._queue_pose_all_btn.isEnabled()
    finally:
        panel.shutdown()


def test_panel_propagates_a_painted_seed_and_stores_masks_by_native_ordinal(
        qapp, conn, review_videos, fed):
    panel = CutieInitPanel(conn, "capture")
    try:
        panel._cam_combo.setCurrentIndex(1)
        for ordinal, mark in ((20, panel._mark_start_btn), (45, panel._mark_end_btn)):
            _seek(panel, "video-b", ordinal)
            mark.click()
        _seek(panel, "video-b", 30)
        _wait_shown(qapp, panel, 30)
        _paint(panel)
        panel._on_track_range()
        assert [(j.direction, j.first_frame, j.last_frame) for j in panel._runner.jobs] == [
            ("backward", 20, 30), ("forward", 30, 45)]
        panel._on_run_queue()
        wait_until(qapp, lambda: panel._runner._worker is None
                   and all(j.status != "pending" for j in panel._runner.jobs))
        assert [j.status for j in panel._runner.jobs] == ["done", "done"]
        run = panel._seg_init_run_id
        revision = sr.newest_closed_revision(conn, run)
        assert sr.masked_frames(conn, run, "video-b", revision) == list(range(20, 46))
        images = review_videos["video-b"][2]
        assert np.array_equal(fed[0], images[30])
        assert np.array_equal(fed[-1], images[45])
    finally:
        panel.shutdown()


def test_panel_queues_nothing_for_a_backward_range_over_the_bound(qapp, conn, monkeypatch):
    monkeypatch.setattr(cutie_worker, "MAX_BACKWARD_FRAMES", 10)
    panel = CutieInitPanel(conn, "capture")
    try:
        _seek(panel, "video-a", 20)
        panel._mark_start_btn.click()
        _seek(panel, "video-a", 60)
        panel._mark_end_btn.click()
        _seek(panel, "video-a", 40)
        _wait_shown(qapp, panel, 40)
        _paint(panel)
        panel._on_track_range()
        assert panel._runner.jobs == [] and panel._seg_init_run_id is None
        assert "over the limit of 10 frames" in panel._status_label.text()
    finally:
        panel.shutdown()


def test_panel_does_not_edit_a_frame_it_cannot_read(qapp, conn, tmp_path):
    conn.execute("UPDATE capture_videos SET file_path = ? WHERE id = 'video-a'",
                 (str(tmp_path / "gone.mp4"),))
    panel = CutieInitPanel(conn, "capture")
    try:
        wait_until(qapp, lambda: panel._native_failures)
        _paint(panel)
        assert not np.any(panel._controller.get_mask())
        assert "gone.mp4" in panel._status_label.text()
    finally:
        panel.shutdown()


def test_closing_the_window_stops_the_reader_threads(qapp, conn):
    window = QWidget()
    window.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
    panel = CutieInitPanel(conn, "capture", parent=window)
    threads = list(panel._readers._readers.values())
    window.destroyed.connect(panel.shutdown)
    finished = []
    for thread in threads:
        thread.finished.connect(lambda: finished.append(True), Qt.ConnectionType.DirectConnection)
    window.show()
    window.close()
    wait_until(qapp, lambda: len(finished) == len(threads))


def test_mask_writes_refuse_a_frame_the_ledger_does_not_have(conn):
    config = conn.execute("SELECT id FROM sync_configs").fetchone()[0]
    native = sr.native_mask_frames(conn, config)
    count = len(native.ledgers["video-a"].frames)
    for video, ordinal in (("video-a", count), ("video-a", -1), ("other", 0)):
        with pytest.raises(ValueError, match="no native frame"):
            native.write(conn, "run", video, ordinal, 0, b"mask")
    assert conn.execute("SELECT COUNT(*) FROM seg_masks").fetchone()[0] == 0


def test_panel_opened_from_a_trial_uses_its_pinned_timing(qapp, conn):
    config = conn.execute("SELECT id FROM sync_configs").fetchone()[0]
    conn.execute("INSERT INTO trials (id, capture_id, name, time_start_s, time_end_s) "
                 "VALUES ('trial', 'capture', 'Trial 1', 0.5, 0.75)")
    conn.execute("INSERT INTO capture_sync_selections (capture_id, sync_config_id) VALUES (?, ?)",
                 ("capture", config))
    set_trial_effective_config(conn, "trial", config)
    panel = CutieInitPanel(conn, "capture", trial_id="trial")
    try:
        assert panel._sync_config_id == config and panel._native is not None
        assert (panel._mark_start, panel._mark_end, panel._scrubber.value()) == (500, 750, 500)
        _wait_shown(qapp, panel, 60)  # 0.5 s at 120 frames/s
    finally:
        panel.shutdown()
