# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Review-only exact frame reader."""
import os
from dataclasses import replace

import numpy as np
import pytest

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
