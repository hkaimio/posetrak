# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Playback of the capture scrubber and the person grid on a policy time map."""
import shutil
import time

import cv2
import numpy as np
import pytest

from app.setup import policy_scrub
from app.setup.policy_scrub import PLAY_TEXT, PolicyPlayback
from app.setup.review_frame_reader import ReviewDecoder
from app.ui.content_panels import CapturePanel
from tests.app.conftest import REVIEW_VIDEO_RATE as _RATE
from tests.app.conftest import wait_until
from tests.app.test_policy_assignment import editor, messages  # noqa: F401  (fixtures)
from tests.app.test_policy_detection import policy_run  # noqa: F401  (fixture)
from tests.app.test_policy_person_review import _grid, _seek, _shown
from tests.app.test_policy_scrub import _OFFSET_B, _import_policy, _session, _wait_frames
from tests.app.test_policy_tracking import sequence  # noqa: F401  (fixture)


_REDUCED_WIDTH = 32  # the review videos are 64 wide


@pytest.fixture
def reduced(review_videos, monkeypatch):
    """Play at half size; {video id: the half-size image of every ordinal}."""
    monkeypatch.setattr(policy_scrub, "PLAY_WIDTH", _REDUCED_WIDTH)
    images = {}
    for video, (path, index, _) in review_videos.items():
        decoder = ReviewDecoder(path, index.ledger)
        decoder.max_width = _REDUCED_WIDTH
        images[video] = [decoder.read(n) for n in range(len(index.ledger.frames))]
        decoder.close()
        assert len({image.tobytes() for image in images[video]}) == len(images[video])
    return images


@pytest.fixture
def slow_decoder(monkeypatch):
    """Every read takes longer than the frames it passes last in the recording."""
    read = ReviewDecoder.read

    def slow(self, ordinal, cancelled=lambda: False):
        time.sleep(0.15)
        return read(self, ordinal, cancelled)

    monkeypatch.setattr(ReviewDecoder, "read", slow)
    monkeypatch.setattr(policy_scrub, "_PLAY_MAX_STEP_S", 0.05)


@pytest.fixture
def scrubber(qapp, tmp_path, review_videos):
    conn = _session(tmp_path, review_videos)
    _import_policy(conn, review_videos)
    panel = CapturePanel(conn, "capture", tmp_path / "session.db")
    scrubber = panel._scrubber
    scrubber.load_timing()
    scrubber.seek_synced(_OFFSET_B + 10 / _RATE)
    _wait_frames(qapp, scrubber)
    yield scrubber
    panel.shutdown()
    conn.close()


def _record(scrubber, images):
    """Every step shown: (shared time, ordinals), after checking that each camera
    shows the image in *images* of the ordinal that scrubbing to that time gives."""
    steps = []
    present = scrubber._playback._present

    def recording(time_s):
        present(time_s)
        ordinals = scrubber.current_frames
        assert ordinals == [scrubber._ordinal_at(i, time_s) for i in range(2)]
        for cell, video, ordinal in zip(scrubber._cells, ("video-a", "video-b"), ordinals):
            assert np.array_equal(cell._frame, images[video][ordinal])
        steps.append((time_s, ordinals))

    scrubber._playback._present = recording
    return steps


def test_scrubber_plays_the_frames_of_each_shared_time_in_order(
        qapp, scrubber, review_videos, reduced):
    steps = _record(scrubber, reduced)
    start = scrubber.current_timestamp
    scrubber._play_btn.click()
    assert scrubber._play_btn.text() != PLAY_TEXT
    wait_until(qapp, lambda: len(steps) >= 5)
    scrubber._play_btn.click()  # pause
    wait_until(qapp, lambda: not scrubber._playback.is_playing)
    times = [t for t, _ in steps]
    assert times[0] == start and times == sorted(set(times))
    paused = scrubber.current_frames
    assert paused == steps[-1][1] and scrubber._play_btn.text() == PLAY_TEXT
    # The paused frames come back at full resolution and stepping starts from them.
    full = review_videos["video-a"][2]
    wait_until(qapp, lambda: all(c._frame.shape == full[0].shape for c in scrubber._cells))
    for cell, video, ordinal in zip(scrubber._cells, ("video-a", "video-b"), paused):
        assert (cell._frame == review_videos[video][2][ordinal]).all()
    scrubber._step(1)
    assert scrubber.current_frames == [paused[0] + 1, paused[1] + 1]
    scrubber._step(-2)
    assert scrubber.current_frames == [paused[0] - 1, paused[1] - 1]


def test_a_slow_decoder_leaves_frames_out_but_never_goes_back(
        qapp, scrubber, reduced, slow_decoder):
    steps = _record(scrubber, reduced)
    texts = []
    scrubber._playback.status.connect(texts.append)
    scrubber._toggle_play()
    wait_until(qapp, lambda: any("does not keep up" in text for text in texts))
    scrubber._playback.stop()
    ordinals = [shown[0] for _, shown in steps]
    advances = [b - a for a, b in zip(ordinals, ordinals[1:])]
    # Frames are left out, and never more than the longest step at once.
    assert all(1 < advance <= 0.05 * _RATE + 1 for advance in advances)


def test_playback_ends_at_the_end_of_the_range(qapp, scrubber):
    end = scrubber.time_range_s[1]
    scrubber.seek_synced(end - 0.2)
    scrubber._toggle_play()
    wait_until(qapp, lambda: not scrubber._playback.is_playing)
    assert scrubber.current_timestamp == end


@pytest.mark.parametrize("action", ["slider", "step", "home", "cell", "hide", "shutdown"])
def test_scrubber_stops_playing_on_a_seek_and_on_leaving(qapp, scrubber, action):
    scrubber.show()
    scrubber._toggle_play()
    {"slider": lambda: scrubber._on_global_slider_moved(600),
     "step": lambda: scrubber._step(1),
     "home": lambda: scrubber._go_to_frame(0),
     "cell": lambda: scrubber._on_cell_slider_moved(1, 50),
     "hide": scrubber.hide,
     "shutdown": scrubber.shutdown}[action]()
    assert not scrubber._playback.is_playing
    assert scrubber._play_btn.text() == PLAY_TEXT
    if action == "cell":
        assert scrubber.current_frames[1] == 50


def test_scrubber_stops_with_the_refusal_of_a_changed_video(qapp, tmp_path, review_videos):
    copy = tmp_path / "video-a.mp4"
    copy.write_bytes(review_videos["video-a"][0].read_bytes() + b"\0")
    changed = dict(review_videos, **{"video-a": (copy, *review_videos["video-a"][1:])})
    conn = _session(tmp_path, changed)
    _import_policy(conn, changed)
    panel = CapturePanel(conn, "capture", tmp_path / "session.db")
    try:
        panel._scrubber.load_timing()
        panel._scrubber._toggle_play()
        wait_until(qapp, lambda: not panel._scrubber._playback.is_playing)
        assert "differs from the file" in panel._scrubber._play_status.text()
        panel._scrubber._toggle_play()  # still refused
        wait_until(qapp, lambda: not panel._scrubber._playback.is_playing)
        assert "differs from the file" in panel._scrubber._play_status.text()
    finally:
        panel.shutdown()
        conn.close()


def test_clock_waits_for_every_frame_and_pause_shows_the_one_in_flight(qapp):
    asked, shown = [], []

    def request(time_s):
        asked.append(time_s)
        return {("a", len(asked)), ("b", len(asked))}

    clock = PolicyPlayback(request, shown.append)
    clock.start(1.0, 100.0)
    clock.arrived(("a", 1))
    qapp.processEvents()
    assert shown == [] and len(asked) == 1
    clock.arrived(("b", 1))
    wait_until(qapp, lambda: shown == [1.0])
    assert len(asked) == 2  # the following frames are asked for before drawing
    clock.pause()
    clock.arrived(("a", 2))
    clock.arrived(("b", 2))
    wait_until(qapp, lambda: not clock.is_playing)
    assert shown == asked and len(asked) == 2


def _record_grid(grid, videos, reduced):
    """Start playing; every step shown, after checking that each camera draws the
    image and the keypoints of the ordinal that scrubbing to that time gives."""
    steps = []
    grid._toggle_play()

    def recording(time_s):
        grid._present_play(time_s)
        ordinals = []
        for cell, cam in zip(grid._cells, grid._cameras):
            video = cam["shot_video_id"]
            ordinal = grid._sync_table.lookup(grid._current_t, video)
            jpeg = cv2.imencode(".jpg", reduced[video][ordinal],
                                [cv2.IMWRITE_JPEG_QUALITY, policy_scrub._JPEG_QUALITY])[1]
            assert grid._frame_service.get(video, ordinal)[0] == jpeg.tobytes()
            assert cell.drawn_frame == ordinal
            assert cell._canvas._obs_kp[0, 0] == pytest.approx(
                np.median(videos[video][2][ordinal][:, :, 0]))
            ordinals.append(ordinal)
        steps.append((grid._current_t, ordinals))

    grid._playback._present = recording  # before the first step is due
    return steps


def test_grid_plays_pauses_and_steps_on_native_ordinals(
        sequence, review_videos, reduced, tmp_path, qapp, monkeypatch):  # noqa: F811
    # Short steps, so that playing stays inside the frames that have detections.
    monkeypatch.setattr(policy_scrub, "_PLAY_MAX_STEP_S", 0.034)
    conn, _, sequence_id = sequence
    panel, grid = _grid(conn, sequence_id, tmp_path, qapp)
    _seek(qapp, grid, 42 / _RATE)
    assert grid._play_btn.isEnabled()
    steps = _record_grid(grid, review_videos, reduced)
    wait_until(qapp, lambda: len(steps) >= 5)
    assert grid._edit_frame(0) is None and "pause playback" in grid._edit_refusal.text()
    grid._play_btn.click()  # pause
    wait_until(qapp, lambda: not grid._playback.is_playing)
    times = [t for t, _ in steps]
    assert times == sorted(set(times))
    paused_t, paused = steps[-1]
    full_width = review_videos["video-a"][2][0].shape[1]
    wait_until(qapp, lambda: all(
        grid._frame_service.get(video, ordinal)[1] == full_width
        for video, ordinal in zip(("video-a", "video-b"), paused)))
    assert grid._current_t == paused_t
    assert [_shown(grid, review_videos, i) for i in range(2)] == paused
    grid._step_frames(1)
    _seek(qapp, grid, grid._current_t)
    assert _shown(grid, review_videos, 0) == paused[0] + 1
    panel.shutdown()


@pytest.mark.parametrize("action", ["step", "seek", "edit", "run", "hide", "shutdown"])
def test_grid_stops_playing(sequence, tmp_path, qapp, action):  # noqa: F811
    conn, _, sequence_id = sequence
    panel, grid = _grid(conn, sequence_id, tmp_path, qapp)
    panel.show()
    _seek(qapp, grid, 62 / _RATE)
    grid._toggle_play()
    {"step": lambda: grid._step_frames(3),
     "seek": lambda: grid.seek(grid._t_start),
     "edit": lambda: grid._edit_btn.setChecked(True),
     "run": lambda: grid.set_tracking_run(None),
     "hide": panel.hide,
     "shutdown": grid.shutdown}[action]()
    assert not grid._playback.is_playing and grid._play_btn.text() == PLAY_TEXT
    panel.shutdown()


def test_grid_stops_with_the_refusal_of_a_changed_video(sequence, tmp_path, qapp):  # noqa: F811
    conn, _, sequence_id = sequence
    path = conn.execute("SELECT file_path FROM capture_videos WHERE id='video-a'").fetchone()[0]
    changed = tmp_path / "changed.mp4"
    shutil.copy(path, changed)
    with changed.open("ab") as stream:
        stream.write(b"x")
    conn.execute("UPDATE capture_videos SET file_path=? WHERE id='video-a'", (str(changed),))
    conn.commit()
    panel, grid = _grid(conn, sequence_id, tmp_path, qapp)
    _seek(qapp, grid, 62 / _RATE)
    wait_until(qapp, lambda: "differs from the file" in grid._cells[0]._status_lbl.text())
    grid._toggle_play()
    wait_until(qapp, lambda: not grid._playback.is_playing)
    assert "differs from the file" in grid._play_status.text()
    panel.shutdown()
