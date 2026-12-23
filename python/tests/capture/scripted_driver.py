# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""An in-memory camera driver with programmable behaviour for controller tests."""

from __future__ import annotations

import asyncio
from dataclasses import replace
from typing import Any

from pathlib import Path

from pipeline.capture.devices import (
    ArmResult,
    CameraDriver,
    CommandResult,
    DeviceState,
    DeviceStatus,
    Downloaded,
    LinkState,
    MediaFile,
    OffloadError,
)
from posetrak.db.capture_control import utc_now_iso


class ScriptedDriver(CameraDriver):
    """Behaves like a camera, as scripted by the test.

    Attributes set by tests: ``arm_result``, ``start_delay_s`` / ``stop_delay_s``,
    ``start_error`` / ``stop_error`` (command reports failure), ``start_raises``
    (command raises), ``confirm`` (whether commands return a confirmation
    timestamp), and ``recording`` (what the "camera" is doing).
    """

    def __init__(self, label: str, confidence: str = "confirmed") -> None:
        super().__init__(label)
        self.confidence = confidence
        self.arm_result = ArmResult(ok=True)
        self.start_delay_s = 0.0
        self.stop_delay_s = 0.0
        self.start_error: str | None = None
        self.stop_error: str | None = None
        self.start_raises: Exception | None = None
        self.confirm = confidence == "confirmed"
        self.recording = False
        self.calls: list[str] = []
        self.armed_with: dict[str, Any] | None = None
        self.closed = False
        # recordings: ``media`` is what is on the card, ``recorded`` is written to it on stop
        self.supports_offload = False
        self.media: dict[str, bytes] = {}
        self.recorded: dict[str, bytes] = {}
        self.fail_download: str | None = None
        self.fail_delete: str | None = None
        self.deleted: list[str] = []
        self.download_delay_s = 0.0

    # -- test controls -----------------------------------------------------

    def switch(self, on: bool) -> None:
        """Turn the camera off or on: while it is off, listing and copying wait as a real driver's retries do."""
        self.push_status(link=LinkState.UP if on else LinkState.DOWN)

    async def _reach(self) -> None:
        while self.status.link != LinkState.UP:
            await asyncio.sleep(0.01)

    def push_status(self, **changes: Any) -> None:
        """Change the reported status as a real driver's poller would."""
        self._set_status(replace(self._status, **changes))

    # -- CameraDriver ------------------------------------------------------

    async def connect(self) -> None:
        self.calls.append("connect")
        self._set_status(
            DeviceStatus(
                state=DeviceState.READY,
                link=LinkState.UP,
                battery_pct=90,
                storage_remaining_s=7200,
                recording=False,
            )
        )

    async def arm(self, settings: dict[str, Any]) -> ArmResult:
        self.calls.append("arm")
        self.armed_with = dict(settings)
        return self.arm_result

    async def start(self) -> CommandResult:
        self.calls.append("start")
        cmd = utc_now_iso()
        if self.start_raises is not None:
            raise self.start_raises
        await asyncio.sleep(self.start_delay_s)
        if self.start_error:
            return CommandResult(False, cmd, error=self.start_error)
        self.recording = True
        self.push_status(recording=True)
        ts = utc_now_iso()
        return CommandResult(True, cmd, ack_ts=ts, confirm_ts=ts if self.confirm else None)

    async def stop(self) -> CommandResult:
        self.calls.append("stop")
        cmd = utc_now_iso()
        await asyncio.sleep(self.stop_delay_s)
        if self.stop_error:
            return CommandResult(False, cmd, error=self.stop_error)
        self.recording = False
        self.media.update(self.recorded)
        self.push_status(recording=False)
        ts = utc_now_iso()
        return CommandResult(True, cmd, ack_ts=ts, confirm_ts=ts if self.confirm else None)

    async def list_media(self) -> list[MediaFile]:
        if not self.supports_offload:
            return await super().list_media()
        await self._reach()
        return [MediaFile(p, len(c), 1_700_000_000 + i) for i, (p, c) in enumerate(self.media.items())]

    supports_delete = True

    async def delete(self, file: MediaFile) -> None:
        if self.fail_delete:
            raise OffloadError(f"{self.label}: {self.fail_delete}")
        self.media.pop(file.path, None)
        self.deleted.append(file.path)

    async def download(self, file: MediaFile, dest: Path, progress=None) -> Downloaded:
        await asyncio.sleep(self.download_delay_s)
        await self._reach()
        if self.fail_download:
            raise OffloadError(f"{self.label}: {self.fail_download}")
        import hashlib

        content = self.media[file.path]
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(content)
        if progress is not None:
            progress(len(content), file.size)
        return Downloaded(dest, len(content), hashlib.sha256(content).hexdigest())

    async def close(self) -> None:
        self.closed = True
