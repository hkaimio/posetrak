# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""The quick timing's reader: its frame list and what a jump gives, against a read from the start."""

from fractions import Fraction
import hashlib
import multiprocessing
from types import SimpleNamespace

import av
import numpy as np
import pytest

from posetrak.analysis import quick_wand
from posetrak.analysis.decoder_configuration import DecoderConfiguration
from posetrak.analysis.native_source import NativeSource

from tests.analysis.test_video_index import FRAMES, repeat_times, write_video

pytest.importorskip("sync_device.analysis_contract")
VIDEO = SimpleNamespace(video_id="v", image_rotation_deg=0)


@pytest.fixture(scope="module")
def video(tmp_path_factory):
    return write_video(tmp_path_factory.mktemp("quick") / "take.mp4", options={"use_editlist": "0"})


def reader(path):
    return quick_wand.QuickFrames(path, "v", hashlib.sha256(path.read_bytes()).hexdigest(),
                                  decoder_config=DecoderConfiguration("SLICE", 1, 1))


def pixels(frames):
    return {f.reference.ordinal: f.image.bgr().copy() for f in frames}


def test_the_frame_list_from_packets_equals_the_decoded_one(video):
    frames, keys = quick_wand.list_frames(video, "v")
    decoded = NativeSource(video, "v", decoder_config=DecoderConfiguration("SLICE", 1, 1)).scan().identities
    assert frames == decoded and len(frames) == FRAMES and keys[0] == 0 and len(keys) > 2


@pytest.mark.parametrize("jumps", [True, False])
def test_stretches_and_pictures_equal_a_read_from_the_start(video, monkeypatch, jumps):
    monkeypatch.setattr(quick_wand, "jumped_mode", lambda path: jumps or None)
    source = reader(video)
    references = source.references()
    assert source.jumps is jumps
    everything = pixels(source.frames(VIDEO, references, range(FRAMES)))
    wanted = [*range(12, 17), *range(31, FRAMES)]
    part = pixels(source.frames(VIDEO, references, wanted))
    assert list(part) == wanted and all(np.array_equal(part[n], everything[n]) for n in wanted)
    pictures = pixels(source.pictures(VIDEO, references, [0.0, 0.7, 0.71, 99.0]))
    assert set(pictures) <= set(source.keys) and len(pictures) == 3
    assert all(np.array_equal(p, everything[n]) for n, p in pictures.items())


def test_only_a_compared_camera_mode_is_jumped_in(video, tmp_path, monkeypatch):
    assert quick_wand.jumped_mode(video) is None
    here = dict(size=(64, 48), rate=Fraction(30), codec="h264")
    monkeypatch.setattr(quick_wand, "JUMPED_MODES", (quick_wand.JumpedMode("Some camera", None, b"Some camera", **here),
                                                     quick_wand.JumpedMode("Other", "X1.", None, **here)))
    assert quick_wand.jumped_mode(video) is None
    tagged = tmp_path / "tagged.mp4"
    tagged.write_bytes(video.read_bytes() + b"..Some camera..")
    assert quick_wand.jumped_mode(tagged).camera == "Some camera"


def test_a_file_without_a_sure_frame_list_is_read_whole(video, tmp_path):
    repeated = tmp_path / "repeated.mkv"
    write_video(repeated, codec_options={"bf": "0", "g": "10"})
    twice = tmp_path / "twice.mkv"
    repeat_times(repeated, twice, [0, 1, 1, *range(3, FRAMES)])
    with pytest.raises((quick_wand.NotQuick, ValueError)):
        quick_wand.list_frames(twice, "v")


def test_a_short_or_damaged_video_is_read_whole(video, tmp_path):
    pytest.importorskip("sync_device.wand_quick")
    cut = tmp_path / "cut.mp4"
    cut.write_bytes(video.read_bytes()[:200])
    assert quick_wand.quick_problem(cut, {})
    assert "1 s long" in quick_wand.quick_problem(video, {})


def test_the_first_camera_sets_the_moment_for_all(monkeypatch):
    quick = pytest.importorskip("sync_device.wand_quick")
    moment = multiprocessing.Value("d", float("nan"))
    monkeypatch.setattr(quick, "analyze_quick", lambda *a, check_at, **k: check_at)
    models = pytest.importorskip("sync_device.wand_models")
    monkeypatch.setattr(models.WandTarget, "from_dict", lambda value: None)
    entry = dict(video_id="v", camera_id="c", source_sha256="a" * 64, camera_model=dict(
        id="c", coordinates="native-distorted-pixels", K=[[50, 0, 32], [0, 50, 24], [0, 0, 1]], distortion=[0.0] * 5, width=64, height=48))
    markers = SimpleNamespace(fingerprint={})
    source = SimpleNamespace(references=lambda: [])
    asks = [quick_wand.analyze_quick_wand_video(entry, {}, source, markers, options={}, moment=moment) for _ in range(2)]
    assert [asks[0](20.0), asks[1](31.0), asks[0](5.0)] == [20.0] * 3
