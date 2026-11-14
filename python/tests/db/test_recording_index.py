# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Exact forward/reverse mapping and foreign-address refusal."""

from dataclasses import replace
from fractions import Fraction
import json
from pathlib import Path

import pytest

from posetrak.sync.recording import (
    RecordingChapter,
    RecordingError,
    RecordingIndex,
    make_recording,
    native_ledger,
)
from .test_recordings import chapter


def test_every_native_frame_roundtrips_across_reset_and_duplicate_pts():
    chapters = (
        chapter(0, 3, pts=[9007199254740993, 9007199254740993, 9007199254740995]),
        chapter(1, 2, pts=[0, 60]),
        chapter(2, 1, pts=[-100]),
    )
    recording = make_recording("capture", "camera", chapters)
    index = RecordingIndex(recording)
    expected = [(c, f) for c in chapters for f in c.ledger.frames]
    for n, (c, f) in enumerate(expected):
        a = index.address(n)
        local = index.locate(a)
        assert (local.source_video_id, local.ledger_id, local.local_ordinal) == (
            c.source_video_id,
            c.ledger.id,
            f.ordinal,
        )
        assert (local.pts, local.time_base, local.pts_segment) == (
            f.pts,
            Fraction(f.time_base),
            f.pts_segment,
        )
        assert index.camera_address(local) == a
    assert [
        (s.global_first, s.global_end, s.local_first, s.local_end)
        for s in index.split_range(2, 6)
    ] == [(2, 3, 2, 3), (3, 5, 0, 2), (5, 6, 0, 1)]
    assert index.split_range(6, 6) == ()
    assert index.split_range(0, 0) == ()


@pytest.mark.parametrize("n", [-1, True, 1.5, 8, 1 << 63])
def test_bad_camera_ordinal(n):
    index = RecordingIndex(make_recording("c", "camera", (chapter(0), chapter(1))))
    with pytest.raises(RecordingError):
        index.address(n)


def test_owner_ledger_pts_view_and_range_mismatches():
    index = RecordingIndex(make_recording("c", "camera", (chapter(0), chapter(1))))
    local = index.locate(index.address(4))
    for field, value in [
        ("source_video_id", "other"),
        ("ledger_id", "other"),
        ("local_ordinal", 4),
        ("pts", 1234),
        ("time_base", Fraction(1, 2)),
        ("pts_segment", 9),
        ("transform_id", "other"),
    ]:
        with pytest.raises(RecordingError):
            index.camera_address(replace(local, **{field: value}))
    for a in (
        replace(index.address(0), recording_id="other"),
        replace(index.address(0), index_space_id="other"),
    ):
        with pytest.raises(RecordingError):
            index.locate(a)
    for first, end in [(-1, 2), (3, 2), (0, 9), (0, True)]:
        with pytest.raises(RecordingError):
            index.split_range(first, end)


def test_committed_recording_conformance_vectors():
    path = Path(__file__).resolve().parents[3] / "testdata/recording-index-v1.json"
    vector = json.loads(path.read_text(encoding="utf-8"))
    chapters = tuple(
        RecordingChapter(
            c["source_video_id"], native_ledger(c["ledger"]), c["width"], c["height"]
        )
        for c in vector["chapters"]
    )
    value = make_recording(vector["capture_id"], vector["camera_id"], chapters)
    assert value.id == vector["recording_id"]
    assert value.index_space_id == vector["index_space_id"]
    index = RecordingIndex(value)
    for n, expected in enumerate(vector["expected"]):
        actual = index.locate(index.address(n))
        assert [
            actual.source_video_id,
            actual.local_ordinal,
            actual.pts,
            actual.time_base.numerator,
            actual.time_base.denominator,
            actual.pts_segment,
        ] == expected
    assert [
        (s.position, s.local_first, s.local_end) for s in index.split_range(2, 5)
    ] == [(0, 2, 3), (1, 0, 2)]
