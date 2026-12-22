# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""Writes the capture folders of the open session by itself, and the row that shows whether one is up to date.

The writing is done by ``posetrak.db.folder_writer`` in a process of its own; this module decides when: a
minute after the last change, right after a finished run, on request, and before the session is closed. It
notices changes of every window and process by SQLite's own counters, not by being told.
"""

from __future__ import annotations

import json
import logging
import sqlite3
import time
from pathlib import Path

from PySide6.QtCore import QEventLoop, QObject, QProcess, QTimer, QUrl, Qt, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import QHBoxLayout, QLabel, QMessageBox, QProgressDialog, QPushButton, QWidget

from app.setup.job_runner import BackgroundJob
from posetrak.db.folder_writer import PACKAGE_ROOT, FolderState, command, find_folder, folder_state, in_charge
from posetrak.db.trial_export import open_source_readonly

TICK_MS = 5000
IDLE_S = 60.0  # how long nothing may have changed before the folders are written
LONGEST_WAIT_S = 600.0  # they are written after this also when something changes all the time, as during a run
RETRY_S = 300.0  # after a failed write

_log = logging.getLogger(__name__)


class _Check(BackgroundJob):
    """Finds out the state of one capture's folder; for a large capture that is too slow for the window."""

    def __init__(self, path: Path, capture_id: str, parent: QObject) -> None:
        super().__init__(parent)
        self.path, self.capture_id = path, capture_id

    def run(self) -> None:
        conn = open_source_readonly(self.path)
        try:
            self.finished.emit(folder_state(conn, self.capture_id))
        finally:
            conn.close()


class FolderWriter(QObject):
    """Keeps the capture folders of one open session up to date."""

    changed = Signal()  # state() or writing may have changed
    written = Signal()  # a write has ended, well or not

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._conn: sqlite3.Connection | None = None
        self._watched: str | None = None  # captures.id of the page that is shown
        self._state: FolderState | None = None  # of the watched capture
        self._check: _Check | None = None
        self._look_again = False  # something changed while the check was running
        self._process: QProcess | None = None
        self._next: list[str] = []  # captures the user asked to be written
        self._timer = QTimer(self)
        self._timer.setInterval(TICK_MS)
        self._timer.timeout.connect(self.tick)

    # -- the session

    def open(self, conn: sqlite3.Connection, path: Path, registry: Path | None) -> None:
        """Look after the folders of a session from now on.

        Args:
            conn: The application's connection to the session; used on this thread only.
            path: The session database.
            registry: The registry's file, or None.
        """
        self._conn, self._path, self._registry = conn, Path(path), registry
        self._seen, self._runs = self._counters(), self._finished_runs()
        # An earlier program may have been killed before it wrote.
        self._due_since: float | None = time.monotonic()
        self._idle_since = time.monotonic()
        self._left = False  # large captures were left for closing
        self._timer.start()

    def close(self, window: QWidget) -> None:
        """Write what is left, showing a dialog if that takes more than a moment, and stop.

        Args:
            window: The window the dialog belongs to.
        """
        if self._conn is None:
            return
        self._timer.stop()
        self.watch(None)
        self._notice_changes()
        conn, self._conn = self._conn, None
        if self._process is not None or ((self._due_since is not None or self._left) and any(
                in_charge(conn, key) and find_folder(conn, key) for key, in conn.execute("SELECT id FROM captures").fetchall())):
            self._write_last(window)

    def _write_last(self, window: QWidget) -> None:
        loop, last = QEventLoop(), []

        def ended() -> None:
            if last or self._process is not None:
                loop.quit()
            else:  # the write that was running did not include large captures
                last.append(True)
                self._start(large=True)

        self.written.connect(ended)
        dialog = QProgressDialog("Writing the capture folders, so that they can be copied…", "Leave for later", 0, 0,
                                 window)
        dialog.setWindowTitle("Closing the session")
        dialog.setWindowModality(Qt.WindowModality.ApplicationModal)
        dialog.setMinimumDuration(2**31 - 1)  # shown below
        self._next.clear()
        if self._process is None:
            ended()
        QTimer.singleShot(1000, loop.quit)
        if self._process is not None:
            loop.exec(QEventLoop.ProcessEventsFlag.ExcludeUserInputEvents)
        if self._process is not None:
            dialog.canceled.connect(loop.quit)
            dialog.show()
            loop.exec()
        self.written.disconnect(ended)
        if self._process is not None:  # the next program that opens the session makes up for it
            process, self._process = self._process, None
            process.finished.disconnect()
            process.kill()
            process.waitForFinished()
        dialog.deleteLater()

    # -- one capture

    @property
    def writing(self) -> bool:
        return self._process is not None

    def state(self) -> FolderState | None:
        """The state of the watched capture's folder; None until it is known."""
        return self._state

    def watch(self, capture_id: str | None) -> None:
        """Keep :meth:`state` for this capture; None for none."""
        self._watched, self._state = capture_id, None
        if self._check is not None and capture_id is None:
            self._check.wait()
        self._look()

    def write_now(self, capture_id: str) -> None:
        """Write one capture's folder, also a large one; ``written`` tells when that is done.

        The session keeps the folder up to date from then on, also if another session file did.
        """
        if self._process is not None:
            self._next.append(capture_id)
        else:
            self._start(capture_id, large=True)

    def _look(self) -> None:
        if self._watched is None or self._conn is None:
            return
        if self._check is not None:  # it may have read the session before what is looked for now
            self._look_again = True
            return
        self._check = _Check(self._path, self._watched, self)
        self._check.finished.connect(self._looked)
        self._check.error.connect(lambda _text: self._looked(None))
        self._check.start()

    def _looked(self, state: FolderState | None) -> None:
        check, self._check = self._check, None
        check.wait()
        check.deleteLater()
        again, self._look_again = self._look_again, False
        if check.capture_id == self._watched:
            self._state = state
            self.changed.emit()
            if not again:
                return
        self._look()

    # -- when to write

    def _counters(self) -> tuple[int, int]:
        """Two numbers of which one changes with every change of the session, by this connection or another."""
        return self._conn.execute("PRAGMA data_version").fetchone()[0], self._conn.total_changes

    def _finished_runs(self) -> int:
        return sum(self._conn.execute(f"SELECT COUNT(*) FROM {table} WHERE status <> 'running'").fetchone()[0]
                   for table in ("detection_runs", "tracking_runs"))

    def _notice_changes(self) -> bool:
        now, counters = time.monotonic(), self._counters()
        if counters == self._seen:
            return False
        self._seen, self._idle_since = counters, now
        self._due_since = now if self._due_since is None else self._due_since
        before, self._runs = self._runs, self._finished_runs()
        if self._runs > before:
            self._idle_since = now - IDLE_S
        return True

    def tick(self) -> None:
        """Notice what changed, and write when it is time."""
        if self._notice_changes():
            self._look()
        now = time.monotonic()
        if self._due_since is not None and self._process is None and (
                now - self._idle_since >= IDLE_S or now - self._due_since >= LONGEST_WAIT_S):
            self._start()

    def _start(self, capture_id: str | None = None, *, large: bool = False) -> None:
        if capture_id is None:
            self._due_since = None
        program, *arguments = command(self._path, self._registry, capture_id=capture_id, large=large,
                                        take=capture_id is not None)
        self._process = QProcess(self)
        self._process.setWorkingDirectory(str(PACKAGE_ROOT))
        self._process.finished.connect(self._ended)
        self._process.errorOccurred.connect(
            lambda error: self._ended() if error is QProcess.ProcessError.FailedToStart else None)
        self._process.start(program, arguments)
        self.changed.emit()

    def _ended(self, *_status) -> None:
        process, self._process = self._process, None
        output, problems = (bytes(read()).decode("utf-8", "replace").strip() for read in (
            process.readAllStandardOutput, process.readAllStandardError))
        process.deleteLater()
        try:
            states = json.loads(output)
        except ValueError:
            _log.error("writing the capture folders failed: %s", problems or process.errorString())
            states = {}
            retry = True
        else:
            unwritten = [s for s in states.values() if s["state"] in ("pending", "failed")]
            self._left = any(s["large"] for s in unwritten)
            retry = any(s["state"] == "failed" or not s["large"] for s in unwritten)
        if retry and self._due_since is None:
            self._due_since = time.monotonic()
            self._idle_since = time.monotonic() + RETRY_S - IDLE_S
        if self._next:
            self._start(self._next.pop(0), large=True)
        self._look()
        self.changed.emit()
        self.written.emit()


class FolderRow(QWidget):
    """Whether a capture's folder is up to date, with what can be done about it; hidden without a folder."""

    def __init__(self, writer: FolderWriter, capture_id: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._writer, self._capture_id = writer, capture_id
        self._open_after = False  # the folder is shown once the write has ended
        row = QHBoxLayout(self)
        row.setContentsMargins(6, 2, 6, 2)
        self.label = QLabel()
        self.label.setWordWrap(True)
        self.write_button = QPushButton("Write now")
        self.write_button.clicked.connect(self._write_now)
        self.show_button = QPushButton("Show folder")
        self.show_button.setToolTip("Opens the folder; if this session keeps it up to date, after writing what is missing")
        self.show_button.clicked.connect(self._show_folder)
        row.addWidget(self.label, 1)
        for button in (self.write_button, self.show_button):
            button.setFocusPolicy(Qt.FocusPolicy.TabFocus)
            row.addWidget(button)
        writer.changed.connect(self.refresh)
        writer.written.connect(self._written)
        writer.watch(capture_id)
        self.refresh()

    def refresh(self) -> None:
        state = self._writer.state()
        self.setVisible(state is not None and state.state != "none")
        if state is None:
            return
        current, writing = state.state == "current", self._writer.writing
        self.label.setText("Folder: writing…" if writing and state.state in ("pending", "failed") else state.text)
        self.write_button.setVisible(not current)
        self.write_button.setEnabled(not writing)
        self.write_button.setText("Retry" if state.state == "failed" else "Write now")

    def _write_now(self) -> None:
        keeper = self._writer.state().keeper
        if keeper and QMessageBox.question(
                self, "Write the capture folder",
                f"{keeper} keeps this folder up to date.\n\nIf you write it now, this session does that from now on "
                "and the other one no longer writes there. Write now?") != QMessageBox.StandardButton.Yes:
            return
        self._writer.write_now(self._capture_id)

    def _show_folder(self) -> None:
        state = self._writer.state()
        if state.state == "unkept":  # writing it is a decision of its own
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(state.folder)))
            return
        # Also when it was up to date a moment ago: finding that out again is part of the write.
        self._open_after = True
        self._writer.write_now(self._capture_id)

    def _written(self) -> None:
        state = self._writer.state()
        if self._open_after and not self._writer.writing and state is not None and state.folder:
            self._open_after = False
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(state.folder)))
