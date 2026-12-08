# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Review-only exact frame reader."""
import os
from dataclasses import replace

import av
import numpy as np
import pytest

from app.setup import review_frame_reader
from app.setup.review_frame_reader import (
    MAX_FORWARD_FRAMES,
    ReviewDecoder,
    ReviewReaderThread,
    ReviewReadError,
)
from tests.app.conftest import wait_until


@pytest.mark.parametrize("video_id", ["video-a", "video-b"])
def test_reader_matches_sequential_decoding_in_any_order(review_videos, video_id):
    path, index, images = review_videos[video_id]
    decoder = ReviewDecoder(path, index.ledger)
    jumps = [0, 1, 2, 60, 59, 24, 25, 26, 26 + MAX_FORWARD_FRAMES, 149, 148, 149, 3, 130, 0]
    for ordinal in jumps + list(range(40, 80)):
        assert np.array_equal(decoder.read(ordinal), images[ordinal]), ordinal
    decoder.close()


def test_reader_continues_after_a_cancelled_decode(review_videos):
    path, index, images = review_videos["video-a"]
    decoder = ReviewDecoder(path, index.ledger)
    decoder.read(0)
    with pytest.raises(InterruptedError):
        decoder.read(40, cancelled=lambda: True)
    assert np.array_equal(decoder.read(40), images[40])
    decoder.close()


@pytest.mark.parametrize("change", ["duplicate", "reset", "time_base"])
def test_reader_refuses_ambiguous_timestamps(review_videos, change):
    path, index, _ = review_videos["video-a"]
    rows = list(index.ledger.frames)
    if change == "duplicate":
        rows[5] = replace(rows[5], pts=rows[4].pts)
    elif change == "reset":
        rows[5:] = [replace(row, pts_segment=1) for row in rows[5:]]
    else:
        rows[5] = replace(rows[5], time_base="1/7")
    decoder = ReviewDecoder(path, replace(index.ledger, frames=tuple(rows)))
    with pytest.raises(ReviewReadError, match="do not identify one frame"):
        decoder.read(0)


def test_reader_refuses_missing_rows_and_timestamps(review_videos):
    path, index, _ = review_videos["video-a"]
    rows = list(index.ledger.frames)
    rows[30] = replace(rows[30], pts=rows[30].pts + 1)  # no frame has this timestamp
    decoder = ReviewDecoder(path, replace(index.ledger, frames=tuple(rows)))
    for ordinal in (-1, len(rows)):
        with pytest.raises(ReviewReadError, match="No frame ledger row"):
            decoder.read(ordinal)
    with pytest.raises(ReviewReadError, match="No decoded frame"):
        decoder.read(30)
    decoder.close()


def test_reader_refuses_a_file_changed_after_verification(tmp_path, review_videos):
    path, index, _ = review_videos["video-a"]
    copy = tmp_path / "copy.mp4"
    copy.write_bytes(path.read_bytes())
    decoder = ReviewDecoder(copy, index.ledger)
    decoder.read(0)
    stat = copy.stat()
    os.utime(copy, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))
    for _ in range(2):  # the refusal is permanent
        with pytest.raises(ReviewReadError, match="changed after"):
            decoder.read(1)
    assert not decoder.is_open


def test_reader_thread_delivers_the_latest_request(qapp, review_videos):
    path, index, images = review_videos["video-a"]
    thread = ReviewReaderThread(ReviewDecoder(path, index.ledger))
    got = []
    thread.frame_ready.connect(lambda ordinal, image: got.append((ordinal, image)))
    thread.start()
    try:
        for ordinal in (10, 90, 120):
            thread.request(ordinal)
        wait_until(qapp, lambda: got and got[-1][0] == 120)
        assert np.array_equal(got[-1][1], images[120])
    finally:
        thread.stop()
        assert thread.wait(5000)


def _cache_of(monkeypatch, path, index, frames):
    """A decoder whose cache is limited to *frames* of the test video's frames."""
    with av.open(str(path)) as container:
        size = sum(plane.buffer_size for plane in next(container.decode(video=0)).planes)
    monkeypatch.setattr(review_frame_reader, "FRAME_CACHE_BYTES", frames * size)
    return ReviewDecoder(path, index.ledger)


@pytest.mark.parametrize("video_id", ["video-a", "video-b"])
def test_held_frames_are_read_without_decoding_and_match(monkeypatch, review_videos, video_id):
    path, index, images = review_videos[video_id]
    decoder = _cache_of(monkeypatch, path, index, 8)
    for target in (90, 40, 41, 120, 26):
        assert np.array_equal(decoder.read(target), images[target])
        position = decoder._position
        # Every held frame is the one a sequential decode gives for its ordinal.
        for ordinal, frame in [*decoder._shown.items(), *decoder._passed.items()]:
            assert np.array_equal(frame.to_ndarray(format="bgr24"), images[ordinal]), ordinal
        # Twice: the frame before a target jumped to, and the target again.
        for ordinal in (target - 1, target):
            assert ordinal in decoder.held_ordinals
            assert np.array_equal(decoder.read(ordinal), images[ordinal]), ordinal
        assert decoder._position == position  # nothing was decoded
    decoder.close()


def test_cache_is_bounded_and_emptied_on_close(monkeypatch, review_videos):
    path, index, _ = review_videos["video-a"]
    decoder = _cache_of(monkeypatch, path, index, 8)
    for ordinal in list(range(60, 40, -1)) + list(range(41, 70)) + [140, 10]:
        decoder.read(ordinal)
        assert len(decoder.held_ordinals) <= 8 and ordinal in decoder.held_ordinals
    decoder.close()
    assert not decoder.held_ordinals and decoder._stream is None


def test_the_last_frame_is_held_whatever_its_size(monkeypatch, review_videos):
    path, index, _ = review_videos["video-a"]
    decoder = _cache_of(monkeypatch, path, index, 0)
    decoder.read(40)
    decoder.read(41)
    assert decoder.held_ordinals == {41}
    decoder.close()


def test_a_changed_file_drops_the_held_frames(tmp_path, review_videos):
    path, index, _ = review_videos["video-a"]
    copy = tmp_path / "copy.mp4"
    copy.write_bytes(path.read_bytes())
    decoder = ReviewDecoder(copy, index.ledger)
    decoder.read(40)
    stat = copy.stat()
    os.utime(copy, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))
    with pytest.raises(ReviewReadError, match="changed after"):
        decoder.read(40)  # held, but of the file as it was
    assert not decoder.held_ordinals


def test_prefetched_frames_are_held(monkeypatch, review_videos):
    path, index, images = review_videos["video-a"]
    decoder = _cache_of(monkeypatch, path, index, 8)
    decoder.read(80)
    decoder.prefetch(70)
    position = decoder._position
    assert {80, 70, 69, 68, 67} <= decoder.held_ordinals
    assert np.array_equal(decoder.read(69), images[69]) and decoder._position == position
    decoder.close()


def test_reader_thread_shutdown_frees_the_frames(qapp, review_videos):
    path, index, _ = review_videos["video-a"]
    decoder = ReviewDecoder(path, index.ledger)
    thread = ReviewReaderThread(decoder)
    got = []
    thread.frame_ready.connect(lambda ordinal, image: got.append(ordinal))
    thread.start()
    thread.request(40)
    wait_until(qapp, lambda: got)
    thread.stop()
    assert thread.wait(5000)
    assert not decoder.held_ordinals and not decoder.is_open


class _RecordingDecoder:
    is_open = True

    def __init__(self):
        self.prefetched = []

    def read(self, ordinal, cancelled):
        return ordinal

    def prefetch(self, ordinal, cancelled):
        self.prefetched.append((ordinal, cancelled))

    def close(self):
        pass


def test_reader_thread_prefetches_only_after_a_short_step_back(qapp):
    decoder = _RecordingDecoder()
    thread = ReviewReaderThread(decoder)
    got = []
    thread.frame_ready.connect(lambda ordinal, image: got.append(ordinal))
    thread.start()
    try:
        # forward, back one, back two, jump back, forward
        for count, ordinal in enumerate((80, 79, 77, 60, 61), 1):
            thread.request(ordinal)
            wait_until(qapp, lambda: len(got) == count)
    finally:
        thread.stop()
        assert thread.wait(5000)
    assert [ordinal for ordinal, _ in decoder.prefetched] == [78, 76]
    thread._stopping = False
    cancelled = decoder.prefetched[-1][1]
    for pending, expected in ((None, False), (76, False), (90, True)):
        thread._pending = pending
        assert cancelled() is expected, pending


def test_reading_removes_a_python_ffmpeg_log_callback(review_videos):
    path, index, _ = review_videos["video-a"]
    decoder = ReviewDecoder(path, index.ledger)
    for call in (lambda: decoder.read(3), decoder.close):
        av.logging.set_level(av.logging.ERROR)  # what importing torchvision does
        call()
        assert av.logging.get_level() is None


def test_file_is_checked_once_with_progress_and_not_again_on_open(review_videos, monkeypatch):
    path, index, _ = review_videos["video-a"]
    checks = []
    real = review_frame_reader.source_hash
    monkeypatch.setattr(review_frame_reader, "source_hash",
                        lambda *a, **k: checks.append(k.get("progress")) or real(*a, **k))
    seen = []
    decoder = ReviewDecoder(path, index.ledger)
    decoder.on_check = lambda done, total: seen.append((done, total))
    decoder.verify()
    decoder.verify()
    decoder.read(3)
    decoder.close()
    decoder.read(4)
    assert len(checks) == 1 and seen and seen[-1][0] == seen[-1][1]
    decoder.close()
