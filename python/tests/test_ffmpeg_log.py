# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""No Python FFmpeg log callback, whatever asks for one.

``av.logging.set_level(av.logging.ERROR)`` is what importing torchvision does.
"""
import subprocess
import sys

import av
import numpy as np
import pytest

import posetrak  # noqa: F401  installs the guard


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


_GUARD = """
import logging
import av
import av.logging
import posetrak

logging.basicConfig(level=1)
av.logging.set_level(av.logging.ERROR)
av.logging.log(av.logging.ERROR, "probe", "kept on stderr")
av.logging.log(av.logging.WARNING, "probe", "dropped")
"""


def test_a_later_log_level_does_not_bring_the_python_callback_back():
    done = subprocess.run([sys.executable, "-c", _GUARD], capture_output=True, text=True,
                          timeout=60)
    assert done.returncode == 0, done.stderr
    assert "kept on stderr" in done.stderr
    assert "dropped" not in done.stderr
    assert "libav" not in done.stderr  # the Python handler names its logger


_EARLY_CLOSES = """
import sys
import av
import posetrak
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
    """With a Python log callback, closing this HEVC decoder early hangs the process now and then."""
    if "libx265" not in av.codecs_available:
        pytest.skip("no HEVC encoder to make the clip")
    clip = write_video(tmp_path / "hevc.mp4", "libx265", (640, 360), 90,
                       {"preset": "ultrafast", "x265-params": "log-level=error:keyint=30"})
    done = subprocess.run(
        [sys.executable, "-c", _EARLY_CLOSES, clip],
        capture_output=True, text=True, timeout=30)  # run() kills a hung child
    assert done.stdout.strip() == "closed", done.stderr
