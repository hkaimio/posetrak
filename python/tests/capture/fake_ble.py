# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""A stand-in for the Open GoPro library's camera object, for the Bluetooth driver's tests.

One :class:`FakeCameraState` is the camera; every connection to it is a new object, as
with the library.
"""

from __future__ import annotations

import enum
from types import SimpleNamespace
from typing import Any


class Resolution(enum.IntEnum):
    R4K = 1
    R2K7 = 4
    R1080 = 9


class Fps(enum.IntEnum):
    F120 = 1
    F60 = 5


class Lens(enum.IntEnum):
    WIDE = 0
    LINEAR = 4


class Hypersmooth(enum.IntEnum):
    OFF = 0
    LOW = 1


class FakeCameraState:
    def __init__(self) -> None:
        self.settings: dict[str, enum.IntEnum] = {
            "video_resolution": Resolution.R2K7,
            "frames_per_second": Fps.F60,
            "video_lens": Lens.WIDE,
            "hypersmooth": Hypersmooth.LOW,
        }
        self.status: dict[str, Any] = {
            "encoding": False,
            "internal_battery_percentage": 90,
            "remaining_video_time": 20000,
            "overheating": False,
            "flatmode": 12,
        }
        self.reachable = True
        self.connections = 0
        self.keep_alives = 0
        #: settings the camera will not change
        self.refused: set[str] = set()
        #: commands are answered but the camera does not start recording
        self.ignores_shutter = False
        self.current: FakeBleCamera | None = None
        #: a connection is made but the link fails afterwards, as when pairing or discovery fails
        self.fails_after_connecting = False
        #: connections that were made and not closed
        self.open_connections = 0
        self.attempts = 0

    def open(self, serial: str) -> FakeBleCamera:
        return FakeBleCamera(self)

    def drop(self) -> None:
        """Lose the link and keep the camera out of reach."""
        self.reachable = False
        if self.current is not None:
            self.current.is_ble_connected = False


class FakeBleClient:
    """The library's Bluetooth client: connected from the moment the connection is made."""

    def __init__(self, state: FakeCameraState) -> None:
        self.state = state
        self.is_connected = False

    def connect(self) -> None:
        self.is_connected = True
        self.state.open_connections += 1

    async def close(self) -> None:
        if self.is_connected:
            self.is_connected = False
            self.state.open_connections -= 1


def _ok(data: Any = None) -> SimpleNamespace:
    return SimpleNamespace(ok=True, data=data, status="SUCCESS")


class FakeBleCamera:
    def __init__(self, state: FakeCameraState) -> None:
        self.state = state
        self.is_ble_connected = False
        self.ble_status = SimpleNamespace(**{name: self._status(name) for name in state.status})
        self.ble_setting = SimpleNamespace(**{name: self._setting(name) for name in state.settings})
        self._ble = FakeBleClient(state)
        self.ble_command = SimpleNamespace(set_shutter=self._set_shutter, load_preset_group=self._load_preset_group)

    async def open(self, **kwargs: Any) -> None:
        self.state.attempts += 1
        if not self.state.reachable:
            raise ConnectionError("camera not found")
        self._ble.connect()
        if self.state.fails_after_connecting:
            raise ConnectionError("characteristic not found")
        self.is_ble_connected = True
        self.state.connections += 1
        self.state.current = self

    async def close(self) -> None:
        # Like the library, close only a link that was opened completely.
        if self.is_ble_connected:
            await self._ble.close()
        self.is_ble_connected = False

    async def keep_alive(self) -> bool:
        self._require_link()
        self.state.keep_alives += 1
        return True

    def _require_link(self) -> None:
        if not (self.is_ble_connected and self.state.reachable):
            raise ConnectionError("not connected")

    def _status(self, name: str) -> SimpleNamespace:
        async def get_value() -> SimpleNamespace:
            self._require_link()
            return _ok(self.state.status[name])

        return SimpleNamespace(get_value=get_value)

    def _setting(self, name: str) -> SimpleNamespace:
        async def get_value() -> SimpleNamespace:
            self._require_link()
            return _ok(self.state.settings[name])

        async def set_value(value: enum.IntEnum) -> SimpleNamespace:
            self._require_link()
            if name in self.state.refused:
                return SimpleNamespace(ok=False, data=None, status="ERROR")
            self.state.settings[name] = value
            return _ok()

        return SimpleNamespace(get_value=get_value, set=set_value)

    async def _set_shutter(self, *, shutter: Any) -> SimpleNamespace:
        self._require_link()
        if not self.state.ignores_shutter:
            self.state.status["encoding"] = bool(shutter.value)
        return _ok()

    async def _load_preset_group(self, *, group: Any) -> SimpleNamespace:
        self._require_link()
        self.state.status["flatmode"] = 12
        return _ok()
