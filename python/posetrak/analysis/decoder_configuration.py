# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Immutable software decoder limits and scoped OpenCV thread-pool ownership."""

import os
from contextlib import contextmanager
from dataclasses import dataclass
from threading import RLock, current_thread, main_thread
from typing import Literal

import cv2


class DecoderConfigurationError(ValueError):
    """An invalid native resource configuration, before source/run creation."""

    code = "invalid_decoder_configuration"


def _machine_budget(resource_cap):
    if resource_cap is not None and (type(resource_cap) is not int or resource_cap < 1):
        raise DecoderConfigurationError("Resource cap must be a positive integer")
    available = os.process_cpu_count() or 1
    return min(24, available, resource_cap if resource_cap is not None else 24)


@dataclass(frozen=True, slots=True)
class DecoderConfiguration:
    threading_mode: Literal["AUTO", "FRAME", "SLICE"]
    thread_count: int
    opencv_threads: int
    resource_cap: int | None = None

    def __post_init__(self):
        if type(self.threading_mode) is not str or self.threading_mode not in (
            "AUTO",
            "FRAME",
            "SLICE",
        ):
            raise DecoderConfigurationError("Unknown software decoder threading mode")
        for value in (self.thread_count, self.opencv_threads):
            if type(value) is not int or value < 1:
                raise DecoderConfigurationError(
                    "Thread counts must be positive integers"
                )
        budget = _machine_budget(self.resource_cap)
        # One codec thread decodes synchronously on the consumer's thread.
        peak = (
            max(self.thread_count, self.opencv_threads)
            if self.thread_count == 1
            else self.thread_count + self.opencv_threads
        )
        if peak > budget:
            raise DecoderConfigurationError(
                "Decoder and OpenCV threads exceed the resource budget"
            )
        object.__setattr__(self, "resource_cap", budget)

    @classmethod
    def for_machine(cls, *, resource_cap: int | None = None):
        budget = _machine_budget(resource_cap)
        decoder = min(12, max(1, budget // 2))
        return cls("AUTO", decoder, max(1, budget - decoder), budget)

    def audit(self):
        return {
            "threading_mode": self.threading_mode,
            "thread_count": self.thread_count,
            "opencv_threads": self.opencv_threads,
            "resource_cap": self.resource_cap,
        }


def require_decoder_configuration(value):
    if not isinstance(value, DecoderConfiguration):
        raise DecoderConfigurationError("A typed DecoderConfiguration is required")
    return value


# OpenCV exposes a process-wide pool setting, so participating native iterators
# serialize ownership. This lock is not a configuration source or job override.
_opencv_pool_lock = RLock()


@contextmanager
def opencv_thread_budget(configuration: DecoderConfiguration):
    """Run one iterator at a time, with the OpenCV pool of *configuration* on the main thread.

    ``cv2.setNumThreads`` while another thread is inside an OpenCV call makes a
    call raise ``cv2.error`` or crashes the process. A worker thread runs beside
    others that may use OpenCV, such as a user interface, so it leaves the pool
    as it is.
    """
    configuration = require_decoder_configuration(configuration)
    with _opencv_pool_lock:
        if current_thread() is not main_thread():
            yield
            return
        previous = cv2.getNumThreads()
        try:
            cv2.setNumThreads(configuration.opencv_threads)
            yield
        finally:
            cv2.setNumThreads(previous)
