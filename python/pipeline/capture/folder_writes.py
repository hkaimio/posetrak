# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""When the capture daemon writes ``capture.db`` into its capture folders.

The writing itself is ``posetrak.db.folder_writer`` in a process of its own. Here changes of a capture are
collected, held back while a take is recording, and the states are published for the clients. All methods
run on the event loop thread.
"""

from __future__ import annotations

import asyncio
import functools
import json
import logging
import subprocess
from pathlib import Path
from typing import Any

from posetrak.db.folder_writer import PACKAGE_ROOT, FolderState, command, recording_lock

logger = logging.getLogger(__name__)

SETTLE_S = 2.0  # several changes in a row, such as the videos of a take, are one write
RETRY_S = 300.0  # after a failed write


class FolderWrites:
    """Keeps the capture folders of one session up to date while the daemon runs."""

    def __init__(self, database: Path, registry: Path | None, publish) -> None:
        """
        Args:
            database: The session database.
            registry: The camera registry, or None.
            publish: Called with ``capture_id`` and the state's values whenever a state changes.
        """
        self._database, self._registry, self._publish = Path(database), registry, publish
        self.states: dict[str, dict[str, Any]] = {}  # captures.id -> FolderState.view()
        self._waiting: dict[str | None, bool] = {}  # captures.id, None for all -> also a large one
        self._wake = asyncio.Event()
        self._recording = self._closing = False
        self._lock = recording_lock(self._database)
        self._task: asyncio.Task | None = None

    def start(self) -> None:
        """Begin; also makes up for what an earlier program did not write."""
        if self._task is None:
            self._waiting[None] = False
            self._wake.set()
            self._task = asyncio.create_task(self._run())

    def set_recording(self, recording: bool) -> None:
        """Hold all writing, also that of other programs, while a take is recording."""
        self._recording = recording
        self._hold()

    def _hold(self) -> None:
        if not self._recording:
            self._lock.release()
            return
        try:
            if not self._lock.acquire():  # another program is looking whether a take is recording
                asyncio.get_running_loop().call_later(0.05, self._hold)
        except OSError:  # never a reason not to record
            logger.exception("could not keep other programs from writing during the take")

    def changed(self, capture_id: str) -> None:
        """Have a capture's folder written soon."""
        self._ask(capture_id, large=False)

    def write_now(self, capture_id: str) -> None:
        """Have a capture's folder written, also if that takes long."""
        self._ask(capture_id, large=True)

    def _ask(self, capture_id: str, large: bool) -> None:
        self._waiting[capture_id] = large or self._waiting.get(capture_id, False)
        self._wake.set()
        if large or self.states.get(capture_id, {}).get("state") != "unkept":
            self._show(capture_id, FolderState("pending").view())

    def _show(self, capture_id: str, view: dict[str, Any]) -> None:
        old = self.states.get(capture_id, {})
        view = {"number": old.get("number")} | view
        if old != view:
            self.states[capture_id] = view
            self._publish(capture_id=capture_id, **view)

    async def _run(self) -> None:
        while not self._closing:
            await self._wake.wait()
            self._wake.clear()
            for _ in range(round(SETTLE_S / 0.1)):
                if not self._closing:
                    await asyncio.sleep(0.1)
            while self._recording and not self._closing:
                await asyncio.sleep(0.1)
            while self._waiting and not self._recording and not self._closing:
                await self._write(*self._waiting.popitem())

    async def _write(self, capture_id: str | None, large: bool) -> None:
        # A thread that waits for the program: not every event loop can start one itself.
        program = functools.partial(
            subprocess.run, command(
                self._database, self._registry, capture_id=capture_id, large=large,
                take=large and capture_id is not None),  # only a person asks for one large capture
            cwd=PACKAGE_ROOT, stdin=subprocess.DEVNULL, capture_output=True, text=True, encoding="utf-8",
            errors="replace")
        problems = ""
        try:
            result = await asyncio.to_thread(program)
            problems = result.stderr
            states = json.loads(result.stdout)
        except (OSError, ValueError) as exc:
            logger.error("could not write the capture folders: %s\n%s", exc, problems)
            failed = FolderState("failed", reason="the writing program failed; see the daemon's log")
            states = {capture_id: failed.view()} if capture_id else {}
        for key, view in states.items():
            if key not in self._waiting:  # changed again meanwhile
                self._show(key, view)
            if view["state"] == "failed" and not self._closing:
                asyncio.get_running_loop().call_later(RETRY_S, self._retry, key)
            elif view["state"] == "pending" and self._recording:  # stopped by the take
                self._waiting.setdefault(key, large)
                self._wake.set()

    def _retry(self, capture_id: str) -> None:
        if not self._closing and self.states[capture_id]["state"] == "failed":
            self._waiting.setdefault(capture_id, False)
            self._wake.set()

    async def close(self) -> None:
        """Write what is left, also large captures, and stop."""
        if self._task is None:
            return
        self._closing = True
        self._wake.set()
        await self._task
        self._task = None
        # Without a change since the start, a folder that is behind is left to the next program.
        if not self._recording and (any(self._waiting.keys()) or any(v["state"] == "pending" for v in self.states.values())):
            await self._write(None, large=True)
        self._recording = False
        self._lock.release()
