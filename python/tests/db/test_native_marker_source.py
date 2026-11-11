# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Generated images, native identities and exact selected decoding."""

from contextlib import closing
from dataclasses import FrozenInstanceError
import hashlib
import random

import cv2
import numpy as np
import pytest

from posetrak.analysis.native_source import NativeSource, NativeSourceError
from posetrak.analysis.native_video import VideoFrames
from .native_marker_fixture import render_video, image


@pytest.fixture(scope="module")
def videos(tmp_path_factory):
    root = tmp_path_factory.mktemp("native-videos")
    return tuple(render_video(root / f"camera-{n}.mkv", n) for n in range(3))


@pytest.mark.parametrize("camera", range(3))
def test_lossless_images_pts_and_aruco_geometry(videos, camera):
    video = videos[camera]
    source = NativeSource(video.path, f"video{camera}")
    index = source.scan()
    assert [r.pts for r in index.identities] == list(video.ticks)
    assert all(str(r.time_base) == "1/1000" for r in index.identities)
    assert [r.ordinal for r in index.identities] == list(range(len(video.samples)))
    assert (
        index.ledger.source_sha256
        == hashlib.sha256(video.path.read_bytes()).hexdigest()
    )
    assert index.view.coordinates == "native-distorted-pixels"
    detector = cv2.aruco.ArucoDetector(
        cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_1000)
    )
    for frame in source.selected(index, range(0, len(video.samples), 7)):
        n = frame.reference.ordinal
        pixels = frame.image.bgr()
        assert hashlib.sha256(pixels.tobytes()).hexdigest() == video.hashes[n]
        corners, ids, _ = detector.detectMarkers(pixels)
        assert ids is not None and set(ids.ravel()) == {10, 11, 12}
        _, expected = image(
            camera, video.samples[n], (video.ticks[n] - video.origin) / 1000
        )
        for mid, quad in zip(ids.ravel(), corners):
            assert (
                np.max(np.linalg.norm(quad.reshape(4, 2) - expected[str(mid)], axis=1))
                < 2.1
            )
    with pytest.raises(FrozenInstanceError):
        index.video_id = "changed"


def test_selected_random_access_uses_exact_images_and_preserves_skips(videos):
    video = videos[2]
    source = NativeSource(video.path, "video")
    index = source.scan()
    requests = list(range(len(video.samples)))
    random.Random(4).shuffle(requests)
    requests = requests[:12] + [0, 0, len(video.samples) - 1]
    actual = []
    for frame in source.selected(index, requests):
        n = frame.reference.ordinal
        actual.append(n)
        assert (
            hashlib.sha256(frame.image.bgr().tobytes()).hexdigest() == video.hashes[n]
        )
        assert frame.reference == index.identities[n]
    assert actual == sorted(set(requests))
    assert (
        video.samples[9] == 10
    )  # Removed render samples do not leave holes in native ordinals.
    for bad in (-1, len(video.samples), 1.5):
        with pytest.raises(NativeSourceError) as caught:
            list(source.selected(index, [bad]))
        assert caught.value.code == "invalid_ordinal"


def test_replaced_source_refuses_even_with_same_frame_count(videos, tmp_path):
    original = videos[0]
    source = NativeSource(original.path, "video")
    index = source.scan()
    replacement = render_video(tmp_path / "other.mkv", 1, origin=2700, vfr=False)
    with pytest.raises(NativeSourceError) as caught:
        list(NativeSource(replacement.path, "video").selected(index, [0]))
    assert caught.value.code == "source_mismatch"


def test_actual_duplicate_pts_requires_domain_and_sequential_ordinal(tmp_path):
    video = render_video(tmp_path / "duplicate.mkv", ambiguous=True)
    source = NativeSource(video.path, "video")
    index = source.scan()
    assert index.identities[5].pts == index.identities[4].pts
    assert index.identities[5].pts_segment != index.identities[4].pts_segment
    with pytest.raises(NativeSourceError) as caught:
        index.ordinal_for_pts(index.identities[4].pts, "1/1000")
    assert caught.value.code == "ambiguous_pts"
    assert (
        index.ordinal_for_pts(
            index.identities[5].pts, "1/1000", index.identities[5].pts_segment
        )
        == 5
    )
    for frame in source.selected(index, [4, 5, 6]):
        assert (
            hashlib.sha256(frame.image.bgr().tobytes()).hexdigest()
            == video.hashes[frame.reference.ordinal]
        )


def test_cancelled_index_and_early_close_are_not_completed(videos):
    source = NativeSource(videos[0].path, "video", cancelled=lambda: True)
    with pytest.raises(InterruptedError):
        source.scan()
    frames = VideoFrames(videos[0].path, "video")
    with closing(iter(frames)) as iterator:
        next(iterator)
    assert not frames.complete
    source = NativeSource(videos[0].path, "video")
    index = source.scan()
    with closing(source.selected(index, [0, 4, 8])) as iterator:
        next(iterator)
    assert len(list(source.selected(index, [8]))) == 1


def test_generated_source_bytes_are_reproducible(tmp_path):
    a = render_video(tmp_path / "a.mkv")
    b = render_video(tmp_path / "b.mkv")
    assert a.path.read_bytes() == b.path.read_bytes()
    assert a.hashes == b.hashes and a.ticks == b.ticks
