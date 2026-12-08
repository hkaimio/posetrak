# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""Timing log of the steps of the Detect dots window's worker.

When ``POSETRAK_DOT_WINDOW_LOG`` names a file, every step (file check, decoder open, frame read, background
samples, median, detection, picture) appends one tab-separated line there: wall clock, thread, camera, step,
seconds, detail. Without the variable nothing is written.
"""

from __future__ import annotations

import os
import threading
import time
from contextlib import contextmanager

ENV = "POSETRAK_DOT_WINDOW_LOG"
_lock = threading.Lock()


def write(camera: str, step: str, seconds: float, detail: str = "") -> None:
    path = os.environ.get(ENV)
    if not path:
        return
    line = f"{time.strftime('%H:%M:%S')}.{int(time.time() * 1000) % 1000:03d}\t{threading.current_thread().name}\t" \
           f"{camera}\t{step}\t{seconds:.3f}\t{detail}\n"
    with _lock, open(path, "a", encoding="utf-8") as out:
        out.write(line)


@contextmanager
def step(camera: str, name: str, detail: str = ""):
    """Time the block as one step of *camera*."""
    start = time.perf_counter()
    try:
        yield
    finally:
        write(camera, name, time.perf_counter() - start, detail)
