# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""Driver for an Insta360 camera controlled through a board that acts as its remote.

The board presents itself to the camera as the Insta360 GPS remote and is connected
to this computer over USB serial. It runs the remote-emulation firmware, whose
serial interface is one line per message: the command ``s`` presses the shutter and
``?`` asks for the connection state, and every frame the camera writes to the remote
is printed as ``<ms> RX 0xce81 hex=<bytes> text="..."``.

The camera tells its remote what to show on the remote's display, and that text is
all that is known about the camera:

* idle: the capture mode (``4K|120|L``), when it connects and after a recording,
  and the remaining recording time (``3h45m``) about once a second;
* recording: a running timer (``.00:00:05``) about once a second.

The shutter is a toggle, so it is pressed only when the display says which way the
press will go. Settings cannot be changed, and videos are not copied.
"""

from __future__ import annotations

import asyncio
import dataclasses
import logging
import re
import threading
from collections.abc import Callable
from typing import Any

from pipeline.capture.devices import (
    ArmResult,
    CameraDriver,
    CommandResult,
    DeviceState,
    DeviceStatus,
    LinkState,
)
from posetrak.db.capture_control import utc_now_iso

logger = logging.getLogger(__name__)

BAUD_RATE = 115200
NETWORK_NAME = "USB remote"

_FRAME = re.compile(r" RX \S*ce81 hex=([0-9a-f]+) ")
_HEADER = bytes((0xFE, 0xEF, 0xFE))
_DISPLAY_TEXT = 0x10
#: the display text follows these bytes of the frame's payload
_TEXT_OFFSET = 4
_TIMER = re.compile(r"^\.?(\d\d):(\d\d):(\d\d)$")
_REMAINING = re.compile(r"^(?:(\d+)h)?(\d+)m$")

#: ``opener(port)`` returns an open serial port with ``readline``, ``write`` and ``close``;
#: ``readline`` gives up after a short timeout
Opener = Callable[[str], Any]


def open_serial_port(port: str) -> Any:
    """Open the board's serial port without resetting the board."""
    import serial

    link = serial.Serial()
    link.port, link.baudrate = port, BAUD_RATE
    link.timeout, link.write_timeout = 0.1, 1.0
    link.dtr = link.rts = False
    link.open()
    return link


def display_text(line: str) -> str | None:
    """The text a line from the board puts on the remote's display, or None."""
    match = _FRAME.search(line)
    if match is None or len(match[1]) % 2:
        return None
    frame = bytes.fromhex(match[1])
    if len(frame) < 6 or frame[:3] != _HEADER or frame[3] != _DISPLAY_TEXT:
        return None
    payload = frame[6 : 6 + frame[5]]
    return payload[_TEXT_OFFSET:].decode("ascii", "replace").strip() or None


def mode_mismatches(mode_text: str, settings: dict[str, Any]) -> dict[str, tuple[Any, Any]]:
    """Wanted settings that the camera's mode text (``4K|120|L``) contradicts."""
    parts = [p.strip() for p in mode_text.split("|")]
    if len(parts) < 3:
        return {}
    resolution, fps, lens = parts[:3]
    diffs: dict[str, tuple[Any, Any]] = {}
    wanted = settings.get("resolution")
    if wanted is not None and str(wanted).upper().rstrip("P") != resolution.upper().rstrip("P"):
        diffs["resolution"] = (wanted, resolution)
    wanted = settings.get("fps")
    if wanted is not None and str(wanted) != fps:
        diffs["fps"] = (wanted, fps)
    # Only the letter for the linear lens is known.
    if settings.get("lens") == "linear" and lens != "L":
        diffs["lens"] = ("linear", lens)
    return diffs


class Insta360RemoteDriver(CameraDriver):
    """One Insta360 camera controlled through a board acting as its remote.

    Parameters
    ----------
    label:
        Camera label, as in the registry.
    port:
        Serial port of the board, for example ``COM5`` or ``/dev/ttyUSB0``.
    opener:
        Opens the port; tests pass their own.
    silence_s:
        How long the camera may be silent before it counts as not connected.
    connect_wait_s:
        How long :meth:`connect` waits to hear from the camera.
    start_timeout_s, stop_timeout_s:
        How long start and stop wait for the display to confirm.
    """

    confidence = "confirmed"
    settings_control = "manual"

    def __init__(
        self,
        label: str,
        port: str,
        *,
        opener: Opener = open_serial_port,
        silence_s: float = 8.0,
        connect_wait_s: float = 3.0,
        start_timeout_s: float = 3.0,
        stop_timeout_s: float = 8.0,
        retry_s: float = 2.0,
    ) -> None:
        super().__init__(label)
        self.port = port
        self._opener = opener
        self._silence = silence_s
        self._connect_wait = connect_wait_s
        self._start_timeout = start_timeout_s
        self._stop_timeout = stop_timeout_s
        self._retry = retry_s
        self._link: Any = None
        self._thread: threading.Thread | None = None
        self._closing = threading.Event()
        self._watchdog: asyncio.Task[None] | None = None
        self._heard = asyncio.Event()
        self._heard_at: float | None = None
        self._recording: bool | None = None
        self._mode_text: str | None = None
        self._remaining_s: int | None = None

    # -- link ----------------------------------------------------------------

    async def connect(self) -> None:
        loop = asyncio.get_running_loop()
        self._closing.clear()
        self._heard.clear()
        self._thread = threading.Thread(target=self._read, args=(loop,), name=f"{self.label}-serial", daemon=True)
        self._thread.start()
        self._watchdog = asyncio.create_task(self._watch(), name=f"{self.label}-watchdog")
        try:
            await asyncio.wait_for(self._heard.wait(), self._connect_wait)
        except asyncio.TimeoutError:
            logger.info("%s: nothing heard from the camera on %s yet", self.label, self.port)

    async def close(self) -> None:
        self._closing.set()
        if self._watchdog is not None:
            self._watchdog.cancel()
            await asyncio.gather(self._watchdog, return_exceptions=True)
            self._watchdog = None
        if self._thread is not None:
            await asyncio.to_thread(self._thread.join, 5.0)
            self._thread = None
        self._forget()
        self._set_status(DeviceStatus())

    def _read(self, loop: asyncio.AbstractEventLoop) -> None:
        """Reader thread: keep the port open and hand every line to the event loop."""
        failed = False
        while not self._closing.is_set():
            try:
                if self._link is None:
                    self._link = self._opener(self.port)
                    self._link.write(b"?\n")
                    failed = False
                line = self._link.readline()
                if line:
                    loop.call_soon_threadsafe(self._on_line, line.decode("utf-8", "replace").rstrip())
            except Exception as exc:  # noqa: BLE001  (the port can vanish and come back)
                if not failed:
                    logger.warning("%s: serial port %s: %s", self.label, self.port, exc)
                    failed = True
                self._close_link()
                loop.call_soon_threadsafe(self._lose_camera)
                self._closing.wait(self._retry)
        self._close_link()

    def _close_link(self) -> None:
        link, self._link = self._link, None
        if link is not None:
            try:
                link.close()
            except Exception as exc:  # noqa: BLE001
                logger.debug("%s: closing the port failed: %r", self.label, exc)

    async def _watch(self) -> None:
        loop = asyncio.get_running_loop()
        while True:
            await asyncio.sleep(min(0.5, self._silence / 4))
            if self._heard_at is not None and loop.time() - self._heard_at > self._silence:
                logger.warning("%s: the camera has gone silent", self.label)
                self._lose_camera()

    # -- what the camera says -----------------------------------------------

    def _on_line(self, line: str) -> None:
        if self._closing.is_set():
            return
        if " DISCONNECTED " in line:
            logger.warning("%s: the camera disconnected from the remote", self.label)
            self._lose_camera()
            return
        text = display_text(line)
        if text is None:
            return
        if _TIMER.match(text):
            self._recording = True
        elif remaining := _REMAINING.match(text):
            self._recording = False
            self._remaining_s = int(remaining[1] or 0) * 3600 + int(remaining[2]) * 60
        elif "|" in text:
            self._recording = False
            self._mode_text = text
        else:
            logger.info("%s: unrecognised display text %r", self.label, text)
            return
        self._heard_at = asyncio.get_running_loop().time()
        self._heard.set()
        self._publish()

    def _publish(self) -> None:
        self._set_status(
            DeviceStatus(
                state=DeviceState.READY,
                link=LinkState.UP,
                storage_remaining_s=self._remaining_s,
                recording=self._recording,
                detail={"network": NETWORK_NAME, "mode": self._mode_text},
            )
        )

    def _forget(self) -> None:
        self._heard_at = None
        self._recording = self._mode_text = self._remaining_s = None

    def _lose_camera(self) -> None:
        self._forget()
        self._set_status(
            dataclasses.replace(DeviceStatus(), state=DeviceState.OFFLINE, detail={"network": NETWORK_NAME})
        )

    # -- commands ------------------------------------------------------------

    def _not_connected(self) -> str:
        return (
            f"nothing heard from the camera; check the board on {self.port} and that the camera "
            "shows the remote as connected"
        )

    async def arm(self, settings: dict[str, Any]) -> ArmResult:
        if self._recording is None:
            return ArmResult(False, (self._not_connected(),))
        if self._recording:
            return ArmResult(False, ("camera is recording",))
        # The mode is sent only when it is shown, so it may not be known.
        mismatches = mode_mismatches(self._mode_text, settings) if self._mode_text else {}
        problems = ("set the camera to the wanted mode manually",) if mismatches else ()
        return ArmResult(not mismatches, problems, mismatches)

    async def start(self) -> CommandResult:
        cmd_ts = utc_now_iso()
        if self._recording is None:
            return CommandResult(False, cmd_ts, error=self._not_connected())
        if self._recording:
            return CommandResult(False, cmd_ts, error="camera is already recording")
        return await self._press(True, cmd_ts, self._start_timeout)

    async def stop(self) -> CommandResult:
        cmd_ts = utc_now_iso()
        if self._recording is None:
            # Pressing blindly could start a recording instead.
            return CommandResult(False, cmd_ts, error=f"stop not sent: {self._not_connected()}")
        if not self._recording:
            return CommandResult(True, cmd_ts, cmd_ts, cmd_ts)
        return await self._press(False, cmd_ts, self._stop_timeout)

    async def _press(self, on: bool, cmd_ts: str, timeout: float) -> CommandResult:
        op = "start" if on else "stop"
        link = self._link
        try:
            if link is None:
                raise ConnectionError("serial port is not open")
            link.write(b"s\n")
        except Exception as exc:  # noqa: BLE001
            return CommandResult(False, cmd_ts, error=f"{op} not sent: {exc}")
        ack_ts = utc_now_iso()
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout
        while loop.time() < deadline:
            if self._recording is on:
                return CommandResult(True, cmd_ts, ack_ts, utc_now_iso())
            await asyncio.sleep(0.05)
        return CommandResult(False, cmd_ts, ack_ts, error=f"{op} not confirmed within {timeout:g} s")
