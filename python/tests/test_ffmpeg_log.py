# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Multi-threaded PyAV decoding runs without a Python FFmpeg log callback.

``av.logging.set_level(av.logging.ERROR)`` is what importing torchvision does.
"""
import subprocess
import sys

import av
import numpy as np
import pytest

from app.pose.frame_service import FrameDecoder
from posetrak.analysis.native_video import VideoFrames
from posetrak.detection.proxy_cache import ProxyCache, open_video
from posetrak.ffmpeg_log import silence_ffmpeg_log, silent_ffmpeg_log


def install_callback():
    av.logging.set_level(av.logging.ERROR)


@pytest.fixture(autouse=True)
def restore_level():
    yield
    silence_ffmpeg_log()


def write_video(path, codec="mpeg4", size=(64, 48), frames=12, options=None):
    noise = np.random.default_rng(0).integers(0, 255, (size[1], size[0], 3), dtype=np.uint8)
    with av.open(str(path), "w") as out:
        stream = out.add_stream(codec, rate=30)
        stream.width, stream.height = size
        stream.pix_fmt = "yuv420p"
        stream.options = options or {}
        for i in range(frames):
            out.mux(stream.encode(av.VideoFrame.from_ndarray(np.roll(noise, 7 * i, 1), format="bgr24")))
        out.mux(stream.encode())
    return str(path)


@pytest.fixture
def video(tmp_path):
    return write_video(tmp_path / "video.mp4")


def test_context_silences_on_entry_and_exit():
    install_callback()
    with pytest.raises(RuntimeError), silent_ffmpeg_log():
        assert av.logging.get_level() is None
        install_callback()
        raise RuntimeError
    assert av.logging.get_level() is None


def test_native_frames_silence_before_decoding_and_on_early_close(video):
    install_callback()
    frames = iter(VideoFrames(video, "v"))
    next(frames)
    assert av.logging.get_level() is None
    install_callback()  # imported by a consumer while the decoder is open
    frames.close()
    assert av.logging.get_level() is None


def test_open_video_silences_before_opening(video):
    install_callback()
    container, _, _ = open_video(video)
    try:
        assert av.logging.get_level() is None
    finally:
        container.close()


def test_frame_decoder_silences_before_seek_and_close():
    levels = []

    class Container:
        def seek(self, *args, **kwargs):
            levels.append(av.logging.get_level())

        def decode(self, stream):
            return iter(())

        def close(self):
            levels.append(av.logging.get_level())

    decoder = FrameDecoder.__new__(FrameDecoder)  # the two methods alone, without its thread
    decoder._container, decoder._stream = Container(), None
    decoder._fps, decoder._tb, decoder._index_offset = 30.0, 1 / 30, 0
    for call in (lambda: decoder._seek(3), decoder._close_container):
        install_callback()
        call()
    assert levels == [None, None]


def test_proxy_build_silences_before_close(video, tmp_path):
    def cancelled():
        install_callback()  # while the decoder is open
        return False

    cache = ProxyCache(tmp_path / "cache.db")
    try:
        assert cache.build("v", video, step=1, cancelled=cancelled)
    finally:
        cache.close()
    assert av.logging.get_level() is None


_EARLY_CLOSES = """
import sys
import av
from posetrak.analysis.decoder_configuration import DecoderConfiguration
from posetrak.analysis.native_video import VideoFrames

config = DecoderConfiguration("AUTO", 8, 1, 16)
for _ in range(10):
    frames = iter(VideoFrames(sys.argv[1], "v", decoder_config=config))
    for n, frame in enumerate(frames):
        if n == 0:
            av.logging.set_level(av.logging.ERROR)  # while the decoder is open
        if n == 20:
            break
    frames.close()
    del frames, frame
print("closed")
"""


@pytest.mark.slow
def test_threaded_decoder_closes_after_a_log_callback_appears(tmp_path):
    """Without silencing, closing this HEVC decoder early hangs the process."""
    if "libx265" not in av.codecs_available:
        pytest.skip("no HEVC encoder to make the clip")
    clip = write_video(tmp_path / "hevc.mp4", "libx265", (640, 360), 90,
                       {"preset": "ultrafast", "x265-params": "log-level=error:keyint=30"})
    done = subprocess.run(
        [sys.executable, "-c", _EARLY_CLOSES, clip],
        capture_output=True, text=True, timeout=30)  # run() kills a hung child
    assert done.stdout.strip() == "closed", done.stderr
