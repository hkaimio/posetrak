# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Background hashing of capture videos, and the row that shows its state.

One hasher serves the whole application, so a check outlives the window that
started it. It reads one file at a time on a worker thread, which records the
result on a database connection of its own.
"""

from dataclasses import dataclass
import enum
import functools
from pathlib import Path
import sqlite3

from PySide6.QtCore import QCoreApplication, QObject, Signal
from PySide6.QtWidgets import QHBoxLayout, QLabel, QPushButton, QWidget

from app.setup.job_runner import BackgroundJob
from posetrak.db.video_hashes import database_path, hash_file, store_video_hash, unhashed_videos


class HashStatus(enum.Enum):
    QUEUED = enum.auto()
    CHECKING = enum.auto()
    DONE = enum.auto()
    FAILED = enum.auto()
    CANCELLED = enum.auto()


_ACTIVE = (HashStatus.QUEUED, HashStatus.CHECKING)


@dataclass(frozen=True)
class HashState:
    status: HashStatus
    percent: int = 0  # of the file read, while CHECKING
    reason: str = ""  # why it FAILED


def hash_text(state):
    """What to tell the user about a video without a hash; *state* may be None."""
    if state is None:
        return "file hash (SHA-256) not recorded; press Check files now"
    return {
        HashStatus.QUEUED: "file is waiting to be checked; wait until the check finishes",
        HashStatus.CHECKING: f"file is being checked ({state.percent} %); wait until it finishes",
        HashStatus.DONE: "file checked",
        HashStatus.FAILED: f"file check failed: {state.reason}; correct this, "
                           "then press Check files now",
        HashStatus.CANCELLED: "file check cancelled; press Check files now",
    }[state.status]


class _HashJob(BackgroundJob):
    def __init__(self, database, video_id, path, parent):
        super().__init__(parent)
        self.key = database, video_id
        self.path = path
        self.cancelled = False  # QThread forgets an interruption request when it ends

    def run(self):
        database, video_id = self.key
        path = Path(self.path)
        if not path.is_absolute():
            raise ValueError("stored file path is not absolute")
        if not path.is_file():
            raise ValueError("file not found")
        shown = -1

        def report(done, total):
            nonlocal shown
            percent = min(100, 100 * done // max(total, 1))
            if percent != shown:
                shown = percent
                self.progress.emit(percent, "")

        try:
            identity = hash_file(path, self.isInterruptionRequested, report)
        except InterruptedError as error:
            self.error.emit(str(error))
            return
        while True:
            try:
                stored = store_video_hash(database, video_id, self.path, identity.sha256)
                break
            except sqlite3.OperationalError as error:
                # Another writer holds the database; the hash is worth waiting for.
                if "locked" not in str(error) or self.isInterruptionRequested():
                    raise
        if not stored:
            raise ValueError("the video entry changed during the check")
        self.finished.emit(None)


class VideoHasher(QObject):
    changed = Signal()  # some video's state changed

    def __init__(self):
        super().__init__()
        self._states = {}  # (database path, video id) -> HashState
        self._queue = {}  # same key -> stored file path, in order of arrival
        self._job = None
        QCoreApplication.instance().aboutToQuit.connect(self.shutdown)

    def state(self, conn, video_id):
        return self._states.get((database_path(conn), video_id))

    def check(self, conn, capture_id, *, retry=False):
        """Hash the capture's videos that lack a hash.

        A failed or cancelled check is started again only with *retry*.
        """
        database = database_path(conn)
        if database is None:
            return
        for video_id, path in unhashed_videos(conn, capture_id):
            key = database, video_id
            old = self._states.get(key)
            if (old is None or old.status is HashStatus.DONE
                    or retry and old.status not in _ACTIVE):
                self._queue[key] = path
                self._states[key] = HashState(HashStatus.QUEUED)
        self._start_next()
        self.changed.emit()

    def cancel(self, conn, capture_id):
        database = database_path(conn)
        for video_id, _ in unhashed_videos(conn, capture_id):
            key = database, video_id
            if self._queue.pop(key, None) is not None:
                self._states[key] = HashState(HashStatus.CANCELLED)
            elif self._job is not None and self._job.key == key:
                self._job.cancelled = True
                self._job.requestInterruption()
        self.changed.emit()

    def shutdown(self):
        """Stop all work and forget all states."""
        self._queue.clear()
        if self._job is not None:
            self._job.requestInterruption()
            self._job.wait()
            self._job = None
        self._states.clear()

    def _start_next(self):
        if self._job is not None or not self._queue:
            return
        key = next(iter(self._queue))
        self._job = _HashJob(*key, self._queue.pop(key), self)
        self._job.progress.connect(self._on_progress)
        self._job.finished.connect(self._on_done)
        self._job.error.connect(self._on_failed)
        self._states[key] = HashState(HashStatus.CHECKING)
        self._job.start()

    # A signal still queued from a job that shutdown() dropped must not be taken
    # for the current job: ending that one would wait for it on the UI thread.

    def _on_progress(self, percent, _message):
        if self.sender() is self._job:
            self._states[self._job.key] = HashState(HashStatus.CHECKING, percent)
            self.changed.emit()

    def _on_done(self, _result):
        if self.sender() is self._job:
            self._end(HashState(HashStatus.DONE))

    def _on_failed(self, message):
        if self.sender() is self._job:
            self._end(HashState(HashStatus.CANCELLED) if self._job.cancelled
                      else HashState(HashStatus.FAILED, reason=message))

    def _end(self, state):
        self._job.wait()
        self._states[self._job.key] = state
        self._job.deleteLater()
        self._job = None
        self._start_next()
        self.changed.emit()


@functools.cache
def video_hasher() -> VideoHasher:
    return VideoHasher()


class VideoHashRow(QWidget):
    """The capture's videos that lack a file hash; hidden when none does."""

    failed_changed = Signal()

    def __init__(self, conn, capture_id, labels, parent):
        """*labels* maps capture_videos.id to the camera's display label."""
        super().__init__(parent)
        self._conn = conn
        self._capture_id = capture_id
        self._labels = labels
        self.failed = {}  # camera label -> why the check of its file failed
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        self.label = QLabel()
        self.label.setWordWrap(True)
        row.addWidget(self.label, 1)
        self.check_button = QPushButton("Check files now")
        self.check_button.clicked.connect(
            lambda: video_hasher().check(self._conn, self._capture_id, retry=True))
        self.cancel_button = QPushButton("Cancel check")
        self.cancel_button.clicked.connect(
            lambda: video_hasher().cancel(self._conn, self._capture_id))
        for button in (self.check_button, self.cancel_button):
            button.setAutoDefault(False)
            row.addWidget(button)
        video_hasher().changed.connect(self.refresh)
        self.refresh()

    def refresh(self):
        try:
            pending = unhashed_videos(self._conn, self._capture_id)
        except sqlite3.ProgrammingError:  # the session was closed under this widget
            return
        states = [video_hasher().state(self._conn, video_id) for video_id, _ in pending]
        self.label.setText("\n".join(
            f"{self._labels.get(video_id, Path(path).name)}: {hash_text(state)}"
            for (video_id, path), state in zip(pending, states)))
        self.check_button.setEnabled(any(s is None or s.status not in _ACTIVE for s in states))
        self.cancel_button.setEnabled(any(s and s.status in _ACTIVE for s in states))
        self.setHidden(not pending)
        failed = {self._labels.get(video_id, Path(path).name): state.reason
                  for (video_id, path), state in zip(pending, states) if state and state.status is HashStatus.FAILED}
        if failed != self.failed:
            self.failed = failed
            self.failed_changed.emit()
