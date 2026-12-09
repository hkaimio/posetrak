# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0
"""tool_frames.py — the camera pictures of the tool windows, from the dot view's frame service.

:class:`ToolFrames` shows the cameras of a capture at a shared time. The pictures come from the service the dot view
uses (:func:`app.ui.dot_view.make_frame_service`: one reader thread per camera, whole frames kept, narrower while the
time moves). The window's timing is loaded, and each camera's frame number worked out, off the GUI thread. A time map's
inverse evaluator belongs to the thread that made it and its first lookup per video is a long pure-Python loop that
the interpreter lock serialises anyway, so one thread does the lookups, the large camera first.
"""
from __future__ import annotations

import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PySide6.QtCore import QObject, QTimer, Signal
from PySide6.QtGui import QImage

from app.setup.policy_scrub import PLAY_WIDTH
from posetrak.calibration.session_cameras import load_timing

MOVING_S = 0.3        # a new time within this of the last one is the playhead moving: pictures are narrower
SETTLE_MS = 250       # after the last move the pictures are made whole


def capture_cameras(conn: sqlite3.Connection, capture_id: str) -> dict[str, tuple[str, str]]:
    """label -> (camera instance id, video file) of the capture's cameras; the label is the one the windows show."""
    return {r[0]: (r[1], r[2]) for r in conn.execute(
        "SELECT COALESCE(ci.label, cv.id), cv.camera_instance_id, cv.file_path FROM capture_videos cv"
        " LEFT JOIN camera_instances ci ON ci.id=cv.camera_instance_id WHERE cv.shot_id=? ORDER BY 1", (capture_id,))}


def ordinal_at(timing, svid: str, t: float) -> int | None:
    """The frame of a video at shared time *t*; outside a time map the nearer end of the video (the dot view's rule),
    None where the timing gives none."""
    frame = timing.lookup(t, svid)
    if frame is None and hasattr(timing, "policy"):
        first = timing.frame_to_global_time(0, svid)
        frame = 0 if first is None or t < first else len(timing.policy.clock().videos[svid].ledger.frames) - 1
    return None if frame is None else int(frame)


class ToolFrames(QObject):
    """The cameras at a time: :meth:`use` a timing, then :meth:`show` a time and the cameras wanted."""

    picture = Signal(str, int, object)      # camera label, frame number, QImage
    failed = Signal(str, str)               # camera label ("" for all), why there is no picture
    _loaded = Signal(int, object)           # internal: token, (timing, svid by camera, cameras) or an error text
    _found = Signal(int, str, str, object)  # internal: generation, label, video id, frame number or an error text

    def __init__(self, session_path: str | Path, capture_id: str, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._path, self._capture = Path(session_path), capture_id
        self._sync: str | None = None
        self._token = self._generation = 0
        self._service = self._timing = None
        self._labels: dict[str, str] = {}               # video id -> camera label
        self._svids: dict[str, str] = {}                # camera label -> video id
        self._pool: ThreadPoolExecutor | None = None    # the one thread that looks frames up
        self._own = None                                # the timing as made on that thread
        self._want: tuple[float, list[str]] | None = None
        self._shown: dict[str, int] = {}                # video id -> the frame asked for
        self._last_show = -MOVING_S
        self._reduced = False
        self._settle = QTimer(self)
        self._settle.setSingleShot(True)
        self._settle.setInterval(SETTLE_MS)
        self._settle.timeout.connect(self._make_whole)
        self._loaded.connect(self._on_loaded)
        self._found.connect(self._on_found)

    # --- the timing
    def use(self, sync_id: str | None) -> None:
        """Take the pictures on timing *sync_id* (a configuration of the capture); nothing when it is already in use."""
        if sync_id == self._sync:
            return
        self._drop()
        self._sync, self._token = sync_id, self._token + 1
        if sync_id is None:
            return
        threading.Thread(target=self._load, args=(self._token, sync_id), daemon=True).start()

    def _load(self, token: int, sync_id: str) -> None:
        from posetrak.db.db import open_session

        try:
            conn = open_session(self._path)
            try:
                timing, svid_by_cam = load_timing(conn, self._capture, sync_id)
                cameras = capture_cameras(conn, self._capture)
            finally:
                conn.close()
            self._loaded.emit(token, (timing, svid_by_cam, cameras))
        except Exception as error:      # shown by the window
            self._loaded.emit(token, str(error) or type(error).__name__)

    def _on_loaded(self, token: int, result) -> None:
        if token != self._token:
            return
        if isinstance(result, str):
            self.failed.emit("", f"No picture: {result.splitlines()[0][:120]}")
            return
        from app.ui.dot_view import make_frame_service

        timing, svid_by_cam, cameras = result
        self._timing = timing
        self._svids = {label: svid_by_cam[cam] for label, (cam, _f) in cameras.items() if cam in svid_by_cam}
        self._labels = {v: k for k, v in self._svids.items()}
        self._service = make_frame_service(_Clock(timing),
                                           [{"shot_video_id": self._svids[label], "file_path": path}
                                            for label, (_c, path) in cameras.items() if label in self._svids])
        self._service.frame_ready.connect(self._on_ready)
        self._service.frame_missing.connect(self._on_missing)
        self._pool = ThreadPoolExecutor(1)
        if self._want is not None:
            self._dispatch()

    # --- showing a time
    def show(self, t: float, labels: list[str]) -> None:
        """Show the cameras *labels* (the first is asked for first) at shared time *t*."""
        if self._want == (t, list(labels)) and self._service is not None:
            return          # asked again for what is shown
        now = time.monotonic()
        moving = now - self._last_show < MOVING_S
        self._last_show = now
        self._want = (t, list(labels))
        if self._service is not None:
            self._limit(moving)
            self._dispatch()
        if moving:
            self._settle.start()

    def _limit(self, reduced: bool) -> None:
        self._reduced = reduced
        if hasattr(self._service, "set_max_width"):
            self._service.set_max_width(PLAY_WIDTH if reduced else None)

    def _make_whole(self) -> None:
        if self._service is not None and self._reduced:
            self._limit(False)
            for svid, ordinal in self._shown.items():
                self._service.request(svid, ordinal)

    def _dispatch(self) -> None:
        self._generation += 1
        t, labels = self._want
        for label in labels:
            svid = self._svids.get(label)
            if svid is not None:
                self._pool.submit(self._find, self._generation, label, svid, t)

    def _find(self, generation: int, label: str, svid: str, t: float) -> None:
        """On the camera's own thread: its frame at *t* (the first lookup of a time map makes its inverse table)."""
        try:
            if generation != self._generation:
                return          # a newer time was asked for meanwhile
            ordinal = ordinal_at(self._own_timing(), svid, t)
            result = ordinal if ordinal is not None else f"no frame at {t:g} s"
        except Exception as error:
            result = str(error) or type(error).__name__
        try:
            self._found.emit(generation, label, svid, result)
        except RuntimeError:        # the window closed
            pass

    def _own_timing(self):
        """The timing as the lookup thread must have it: a time map's evaluator is made on the thread that uses it."""
        if not hasattr(self._timing, "policy"):
            return self._timing
        if self._own is None:
            from posetrak.sync.policy_frames import PolicyFrames

            self._own = PolicyFrames(self._timing.policy)
        return self._own

    def _on_found(self, generation: int, label: str, svid: str, result) -> None:
        if generation != self._generation or self._service is None:
            return
        if isinstance(result, str):
            self.failed.emit(label, f"{label}: {result}")
            return
        self._shown[svid] = result
        if self._service.request(svid, result):
            self._emit(svid, result)

    def _on_ready(self, svid: str, ordinal: int) -> None:
        if self._shown.get(svid) == ordinal:
            self._emit(svid, ordinal)

    def _on_missing(self, svid: str, ordinal: int) -> None:
        if self._shown.get(svid) == ordinal:
            label = self._labels.get(svid, "")
            self.failed.emit(label, f"{label}: {self._service.failure(svid, ordinal) or 'no such frame'}")

    def _emit(self, svid: str, ordinal: int) -> None:
        held = self._service.get(svid, ordinal)
        if held is not None:
            image = QImage.fromData(held[0])
            image.setText("full_width", str(held[5]))      # the picture may be narrower than the video
            self.picture.emit(self._labels[svid], ordinal, image)

    # --- ending
    def _drop(self) -> None:
        self._settle.stop()
        if self._service is not None:
            self._service.shutdown()
        if self._pool is not None:
            self._pool.shutdown(wait=False, cancel_futures=True)
        self._service = self._timing = self._pool = self._own = None
        self._labels, self._svids, self._shown = {}, {}, {}

    def close(self) -> None:
        self._token += 1
        self._sync = None
        self._drop()


class _Clock:
    """What :func:`make_frame_service` reads of a review's data: the timing."""

    def __init__(self, sync) -> None:
        self.clock = self
        self.sync = sync
