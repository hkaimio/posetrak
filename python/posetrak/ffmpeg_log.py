# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Keep PyAV from handling FFmpeg's log messages in Python.

``av.logging.set_level(<level>)``, which importing torchvision does (and so do SAM2
and timm), installs a log callback that takes the interpreter lock for every message,
on FFmpeg's decoder threads too. Freeing or seeking a multi-threaded decoder waits for
those threads while holding the lock, so the process then hangs for good. Silencing
around those operations is not enough: a thread that is already waiting for the lock
inside the callback stays there, and the garbage collector can free a decoder at any
time.

Importing this module, which ``import posetrak`` does, therefore turns
``av.logging.set_level`` into a no-op and hands the messages to FFmpeg's own callback,
which writes errors to stderr without Python. The messages do not reach the ``logging``
module, ``av.logging.Capture`` gets nothing, and PyAV's exceptions carry no FFmpeg log
line.
"""

import av.logging


def _keep_python_out(level):
    """Stand in for ``av.logging.set_level``; *level* is ignored."""


av.logging.set_level = _keep_python_out
av.logging.restore_default_callback()
av.logging.set_libav_level(av.logging.ERROR)
