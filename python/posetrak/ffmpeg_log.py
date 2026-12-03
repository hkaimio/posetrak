# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Keep FFmpeg's log messages out of Python while PyAV decoders run.

PyAV discards FFmpeg's messages by default. Importing torchvision (also done by
SAM2 and timm) sets a PyAV log level, which installs a callback that takes the
interpreter lock for every message, on FFmpeg's decoder threads too. Seeking and
freeing a decoder wait for those threads while holding the lock, so a process with
a multi-threaded decoder can then hang there for good.

The import can happen at any time, also while a decoder is open, so silencing once
at process start does not help. Call this before a multi-threaded decoder is
opened, and again before each seek and close. Single-threaded decoding
(``thread_type = "NONE"``) has no such threads and needs no call.
"""

from contextlib import contextmanager


def silence_ffmpeg_log():
    """Restore PyAV's default of discarding FFmpeg's log messages."""
    import av  # here, so that importing a user of this module does not load FFmpeg

    av.logging.set_level(None)


@contextmanager
def silent_ffmpeg_log():
    """Silence on entry and on exit.

    Name it after the container in the same ``with`` statement, so that it exits,
    and silences, before the container closes.
    """
    silence_ffmpeg_log()
    try:
        yield
    finally:
        silence_ffmpeg_log()
