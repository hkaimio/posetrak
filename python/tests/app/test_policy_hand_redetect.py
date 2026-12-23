# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Hand redetection after keypoint edits: how frames are read and where the result is stored.

The videos, ledgers and person sequence are those of test_policy_tracking. The stand-in hand
model records every image it is given and puts the image's median blue value, which identifies
the frame of a review video, into the keypoints it returns.
"""
import shutil
from dataclasses import replace
from unittest.mock import MagicMock

import numpy as np
import pytest

from app.setup.review_frame_reader import ReviewDecoder
from app.ui import hand_redetect_worker
from app.ui.content_panels import PersonCropGridWidget, PersonPanel
from app.ui.hand_redetect_worker import HandRedetectWorker, HandRequest
from posetrak.db.sync_repository import SyncConfigRepository
from tests.app.conftest import REVIEW_VIDEO_RATE as _RATE
from tests.app.conftest import wait_until
from tests.app.test_policy_assignment import editor, messages  # noqa: F401  (fixtures)
from tests.app.test_policy_detection import _GAP, policy_run  # noqa: F401  (fixture)
from tests.app.test_policy_person_review import _seek
from tests.app.test_policy_tracking import sequence  # noqa: F401  (fixture)

_WRIST = (20.0, 20.0)
_UNQUALIFIED = _GAP.start + 4


class _HandModel:
    def __init__(self):
        self.images = []

    def __call__(self, crop):
        # The crop floor is larger than a review video, so the crop is the whole frame.
        self.images.append(crop.copy())
        keypoints = np.full((1, 21, 2), float(np.median(crop[:, :, 0])), np.float32)
        keypoints[0, 0] = _WRIST
        return keypoints, np.ones((1, 21), np.float32)


@pytest.fixture
def model(monkeypatch):
    stand_in = _HandModel()
    monkeypatch.setattr(hand_redetect_worker, "_RTMLIB_AVAILABLE", True)
    monkeypatch.setattr(HandRedetectWorker, "_get_hand_model", lambda self: stand_in)
    return stand_in


@pytest.fixture
def reads(monkeypatch):
    """Every ordinal read through ``ReviewDecoder`` by a hand worker, and its seeks."""
    log = {"ordinals": [], "seeks": 0}
    original_open = ReviewDecoder.open
    original_read = ReviewDecoder.read

    class _Container:
        def __init__(self, container):
            self._container = container

        def __getattr__(self, name):
            return getattr(self._container, name)

        def seek(self, *args, **kwargs):
            log["seeks"] += 1
            return self._container.seek(*args, **kwargs)

    def opened(self, *args):
        original_open(self, *args)
        self._container = _Container(self._container)

    def read(self, ordinal, *args):
        log["ordinals"].append(ordinal)
        return original_read(self, ordinal, *args)

    monkeypatch.setattr(ReviewDecoder, "open", opened)
    monkeypatch.setattr(ReviewDecoder, "read", read)
    return log


def _no_opencv(monkeypatch):
    def never(*args, **kwargs):
        raise AssertionError("OpenCV video access on a time map")

    monkeypatch.setattr("cv2.VideoCapture", never)


def _cameras(conn):
    return [{"shot_video_id": r[0], "camera_instance_id": r[1], "file_path": r[2], "label": r[1]}
            for r in conn.execute(
                "SELECT id, camera_instance_id, file_path FROM capture_videos ORDER BY id")]


def _ledgers(conn):
    config = conn.execute("SELECT sync_config_id FROM pose_observation_sequences").fetchone()[0]
    policy = SyncConfigRepository(conn).load_policy(config)
    return {v.video_id: v.ledger for v in policy.configuration.videos}


def _refined(conn):
    """{(camera, frame, source): (timestamp_s, the keypoints' frame mark)}"""
    return {
        (r[0], r[1], r[2]): (r[3], float(np.frombuffer(r[4], np.float32)[3]))
        for r in conn.execute(
            "SELECT camera_instance_id, video_frame, source, timestamp_s, kp_blob "
            "FROM pose_observations WHERE source LIKE '%.refined'")
    }


def _run(qapp, worker, submit):
    """Hand *worker* requests on a time map and stop it once it has worked through them."""
    written, skipped = [], []
    worker.result_ready.connect(lambda camera, frame: written.append((camera, frame)))
    worker.skipped.connect(skipped.append)
    worker.start()
    try:
        submit(worker)
        # A request for a video outside the timing is reported after all earlier ones.
        worker.request_frame("last", HandRequest(0, "left", 0.0, _WRIST, None))
        wait_until(qapp, lambda: any(" last " in message for message in skipped))
    finally:
        worker.stop()
    return written, [message for message in skipped if " last " not in message]


def _worker(conn, session_path, sequence_id, **kwargs):
    return HandRedetectWorker(session_path, sequence_id, 0, _cameras(conn), **kwargs)


@pytest.mark.parametrize("video_id,camera", [("video-a", "cam-a"), ("video-b", "cam-b")])
def test_a_range_reads_each_frame_once_in_one_forward_pass(
        sequence, review_videos, model, reads, qapp, monkeypatch, video_id, camera):  # noqa: F811
    conn, session_path, sequence_id = sequence
    _no_opencv(monkeypatch)
    frames = [f for f in range(30, 101) if f not in (50, 51)]  # anchors in between are not asked
    requests = [HandRequest(f, side, f / _RATE, _WRIST, None)
                for side in ("left", "right") for f in frames]
    worker = _worker(conn, session_path, sequence_id, ledgers=_ledgers(conn))
    written, skipped = _run(qapp, worker, lambda w: w.request_range(video_id, requests))
    assert skipped == []
    assert reads == {"ordinals": frames, "seeks": 1}
    images = review_videos[video_id][2]
    assert len(model.images) == 2 * len(frames)
    for frame, left, right in zip(frames, model.images[::2], model.images[1::2]):
        assert np.array_equal(left, images[frame]) and np.array_equal(right, images[frame]), frame
    rows = _refined(conn)
    assert set(rows) == {(camera, f, source) for f in frames
                         for source in ("hand_l.refined", "hand_r.refined")}
    for (_, frame, _source), (timestamp_s, mark) in rows.items():
        assert timestamp_s == frame / _RATE
        assert mark == np.median(images[frame][:, :, 0])
    assert sorted(set(written)) == [(camera, f) for f in frames]


def test_a_frame_that_cannot_be_read_is_skipped_and_reported(
        sequence, review_videos, model, qapp, monkeypatch):  # noqa: F811
    conn, session_path, sequence_id = sequence
    _no_opencv(monkeypatch)
    ledgers = _ledgers(conn)
    rows = list(ledgers["video-a"].frames)
    rows[40] = replace(rows[40], pts=rows[40].pts + 1)  # no frame has this timestamp
    ledgers["video-a"] = replace(ledgers["video-a"], frames=tuple(rows))
    requests = [HandRequest(f, "left", f / _RATE, _WRIST, None) for f in (39, 40, 41, 999)]
    worker = _worker(conn, session_path, sequence_id, ledgers=ledgers)
    _, skipped = _run(qapp, worker, lambda w: w.request_range("video-a", requests))
    assert sorted(frame for _, frame, _ in _refined(conn)) == [39, 41]
    images = review_videos["video-a"][2]
    assert [np.array_equal(i, images[f]) for i, f in zip(model.images, (39, 41))] == [True, True]
    assert len(model.images) == 2
    assert skipped == ["Hands not redetected on cam-a frame 40 and 1 more: "
                       "No decoded frame has the timestamp of ordinal 40"]


def test_a_changed_video_file_is_refused(sequence, model, tmp_path, qapp, monkeypatch):  # noqa: F811
    conn, session_path, sequence_id = sequence
    _no_opencv(monkeypatch)
    changed = tmp_path / "changed.mp4"
    shutil.copy(conn.execute("SELECT file_path FROM capture_videos WHERE id='video-a'").fetchone()[0],
                changed)
    with changed.open("ab") as stream:
        stream.write(b"x")
    conn.execute("UPDATE capture_videos SET file_path=? WHERE id='video-a'", (str(changed),))
    conn.commit()
    worker = _worker(conn, session_path, sequence_id, ledgers=_ledgers(conn))
    request = HandRequest(40, "left", 40 / _RATE, _WRIST, None)
    _, skipped = _run(qapp, worker, lambda w: w.request_frame("video-a", request))
    assert not model.images and not _refined(conn)
    assert len(skipped) == 1 and "differs from the file" in skipped[0]


def test_legacy_timing_reads_by_opencv_frame_index(sequence, model, qapp, monkeypatch):  # noqa: F811
    conn, session_path, sequence_id = sequence
    calls = []

    class _Capture:
        def __init__(self, path):
            self.position = 0

        def isOpened(self):
            return True

        def set(self, prop, value):
            calls.append(("seek", value))
            self.position = value

        def read(self):
            calls.append(("read", self.position))
            self.position += 1
            return True, np.full((48, 64, 3), self.position - 1, np.uint8)

        def get(self, prop):
            return self.position

        def release(self):
            pass

    monkeypatch.setattr("cv2.VideoCapture", _Capture)
    monkeypatch.setattr(ReviewDecoder, "read", None)
    worker = _worker(conn, session_path, sequence_id)
    done = []
    worker.result_ready.connect(lambda camera, frame: done.append(frame))
    worker.start()
    worker.request_frame("video-a", HandRequest(7, "left", 0.5, _WRIST, None))
    worker.request_range("video-a", [HandRequest(f, "left", 0.5, _WRIST, None) for f in (3, 5)])
    wait_until(qapp, lambda: len(done) == 3)
    worker.stop()
    assert done == [7, 3, 5]
    assert calls == [("seek", 7), ("read", 7), ("seek", 3), ("read", 3), ("read", 4), ("read", 5)]
    assert sorted(frame for _, frame, _ in _refined(conn)) == [3, 5, 7]


@pytest.mark.parametrize("on_time_map,batches", [(False, [["left"], ["right"]]),
                                                 (True, [["left", "right"]])])
def test_range_requests_are_one_per_hand_except_on_a_time_map(qapp, on_time_map, batches):
    grid = PersonCropGridWidget.__new__(PersonCropGridWidget)
    grid._on_time_map = on_time_map
    grid._hand_redetect = MagicMock()
    grid._sync_table = MagicMock(frame_to_global_time=lambda frame, video: frame / _RATE)
    kp = np.ones((133, 3), np.float32)
    grid._obs_kp = {"cam": {1: kp}}
    grid._queue_hand_redetect_range("cam", "video", {"left": {1}, "right": {1}})
    sent = [call.args[1] for call in grid._hand_redetect.request_range.call_args_list]
    assert [[r.side for r in requests] for requests in sent] == batches


def test_an_edited_wrist_shows_the_redetected_hand_on_the_same_native_frame(
        sequence, review_videos, model, tmp_path, qapp, monkeypatch):  # noqa: F811
    conn, _, sequence_id = sequence
    _no_opencv(monkeypatch)
    panel = PersonPanel(conn, sequence_id, tmp_path / "session.db")
    grid = panel._crop_grid
    grid._edit_btn.setChecked(True)
    assert grid._auto_redetect_chk.isEnabled() and grid._auto_redetect_chk.isChecked()
    _seek(qapp, grid, _UNQUALIFIED / _RATE)
    assert "estimated, long gap" in grid._cells[1]._status_lbl.text()

    grid._cells[1]._canvas.keypoint_moved.emit(10, *_WRIST)  # right wrist
    wait_until(qapp, lambda: _refined(conn))
    mark = float(np.median(review_videos["video-b"][2][_UNQUALIFIED][:, :, 0]))
    body_time = conn.execute(
        "SELECT timestamp_s FROM pose_observations WHERE camera_instance_id='cam-b' "
        "AND video_frame=? AND source='body'", (_UNQUALIFIED,)).fetchone()[0]
    assert _refined(conn) == {("cam-b", _UNQUALIFIED, "hand_r.refined"): (body_time, mark)}
    right_hand_tip = 112 + 20
    wait_until(qapp, lambda: grid._cells[1]._canvas._obs_kp[right_hand_tip, 0] == mark)
    _seek(qapp, grid, (_UNQUALIFIED + 1) / _RATE)
    assert grid._cells[1]._canvas._obs_kp[right_hand_tip, 0] != mark

    # A request that cannot be read says so under the grid.
    video = grid._cameras[1]["shot_video_id"]
    grid._hand_redetect.request_frame(video, HandRequest(9999, "left", 0.0, _WRIST, None))
    wait_until(qapp, lambda: not grid._redetect_notice.isHidden())
    assert "gopro_b frame 9999: No frame ledger row" in grid._redetect_notice.text()

    # "Keep existing state": no trigger is armed.
    grid._auto_redetect_chk.setChecked(False)
    grid._cells[1]._canvas.keypoint_moved.emit(10, 21.0, 20.0)
    assert not grid._hand_redetect_timers
    panel.shutdown()
    assert grid._hand_redetect is None
