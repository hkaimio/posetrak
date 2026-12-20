# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""A serial port with a board and an Insta360 camera behind it."""

from __future__ import annotations

import queue
import threading


def frame(text: str) -> str:
    """The line the board prints for a display text of the camera."""
    payload = bytes((0x01, 0x16, 0x46, 0x01)) + text.encode()
    data = bytes((0xFE, 0xEF, 0xFE, 0x10, 0x80, len(payload))) + payload
    return f'1000 RX 0xce81 hex={data.hex()} text="..."'


class FakeRemote:
    """The camera shows its remaining time while idle and a timer while recording."""

    def __init__(self, *, connected: bool = True, obeys: bool = True, mode: str = "4K|120|L") -> None:
        self.recording = False
        self.connected = connected
        self.obeys = obeys
        self.mode = mode
        self.presses = 0
        self.broken = False
        self._lines: queue.Queue[str] = queue.Queue()
        self._lock = threading.Lock()
        if connected:
            self.say(mode)

    def say(self, text: str) -> None:
        self._lines.put(frame(text))

    def line(self, line: str) -> None:
        self._lines.put(line)

    def write(self, data: bytes) -> None:
        if data != b"s\n":
            return
        with self._lock:
            self.presses += 1
            if self.obeys and self.connected:
                self.recording = not self.recording
                if not self.recording:
                    self.say(self.mode)

    def readline(self) -> bytes:
        if self.broken:
            raise OSError("port gone")
        try:
            return (self._lines.get(timeout=0.02) + "\r\n").encode()
        except queue.Empty:
            if self.connected:
                return (frame(".00:00:01" if self.recording else "3h45m") + "\r\n").encode()
            return b""

    def close(self) -> None:
        pass
