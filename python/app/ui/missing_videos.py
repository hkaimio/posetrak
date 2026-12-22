# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""The cameras of a capture without a video: a line on the capture page and the windows to add the videos.

``posetrak.db.missing_videos`` says how each camera stands, finds files and adds them; this module shows it.
Everything that touches a drive runs in a :class:`Task` with database connections of its own, because a drive
that sleeps or was removed can take many seconds to answer. A window that is closed does not wait for such a
task: it is told to stop and kept in ``_running`` until it has.
"""

from __future__ import annotations

import atexit
import contextlib
import errno
import functools
import os
import sqlite3
import threading
from collections.abc import Callable, Iterator
from dataclasses import dataclass, replace
from pathlib import Path

import psutil
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QButtonGroup, QComboBox, QDialog, QFileDialog, QFormLayout, QGridLayout, QHBoxLayout, QInputDialog, QLabel,
    QLineEdit, QMessageBox, QProgressBar, QPushButton, QRadioButton, QScrollArea, QTreeWidget, QTreeWidgetItem,
    QVBoxLayout, QWidget,
)

from app.setup.db_context import DBContext
from app.setup.job_runner import BackgroundJob
from app.setup.video_probe import mode_matches
from posetrak.db.capture_folder import VIDEO_SUFFIXES, FolderProblem
from posetrak.db.db import open_registry, open_session
from posetrak.db.folder_writer import find_folder
from posetrak.db.missing_videos import (
    CameraState, CaptureCamera, Match, NotThisVideo, add_video, capture_cameras, find_videos, plan_addition,
    read_file, skip_camera, summary,
)
from posetrak.db.video_hashes import database_path

DRIVE_POLL_S = 2.0
_FILTER = f"Video files ({' '.join(f'*{s} *{s.upper()}' for s in VIDEO_SUFFIXES)});;All files (*)"


# --- work outside the window's thread ----------------------------------------------------------------------


class Task(BackgroundJob):
    """Runs ``work(task)`` in a thread; ``finished`` brings what it returns."""

    def __init__(self, work: Callable[[Task], object]) -> None:
        super().__init__()  # no parent: it may outlive the window that started it
        self._work, self._stop, self._shown = work, threading.Event(), None

    def run(self) -> None:
        """Do the work, in the thread."""
        self.finished.emit(self._work(self))

    def cancel(self) -> None:
        """Ask the work to end; it does so where it calls :meth:`cancelled`."""
        self._stop.set()

    def cancelled(self) -> bool:
        """Whether the work is to end."""
        return self._stop.is_set()

    def wait_cancelled(self, seconds: float) -> bool:
        """Sleep for *seconds*, or until the work is to end; whether it is."""
        return self._stop.wait(seconds)

    def say(self, text: str, done: int = 0, total: int = 0) -> None:
        """Report what is being done, and how far it is when *total* is known; repeated reports are dropped."""
        shown = (100 * done // total if total else -1, text)
        if shown != self._shown:
            self._shown = shown
            self.progress.emit(*shown)


_running: set[Task] = set()


def start(task: Task) -> Task:
    """Start a task, and keep it until its thread has ended."""
    _running.difference_update([t for t in _running if t.isFinished()])
    _running.add(task)
    task.start()
    return task


@atexit.register
def _wait_for_tasks() -> None:
    """A thread that is destroyed while it runs ends the program with an error."""
    for task in _running:
        task.cancel()
    for task in _running:
        task.wait()


@dataclass(frozen=True)
class Databases:
    """Where a task opens its own connections."""

    session: Path
    registry: Path | None

    @classmethod
    def of(cls, conn: sqlite3.Connection, registry: sqlite3.Connection | None) -> Databases | None:
        """The files of two connections; None for a session that is not in a file."""
        path = database_path(conn)
        return cls(path, database_path(registry) if registry is not None else None) if path else None

    @contextlib.contextmanager
    def opened(self) -> Iterator[tuple[sqlite3.Connection, sqlite3.Connection | None]]:
        """The session and the registry (None without one), closed at the end."""
        with contextlib.closing(open_session(self.session)) as conn:
            if self.registry is None:
                yield conn, None
                return
            with contextlib.closing(open_registry(self.registry)) as registry:
                yield conn, registry


def drives() -> set[str]:
    """The drives and cards that can be read now; one that sleeps is not woken."""
    if os.name != "nt":
        return {p.mountpoint for p in psutil.disk_partitions()}
    import ctypes

    # An empty card reader has a drive letter too; asking it must not open a system message.
    ctypes.windll.kernel32.SetThreadErrorMode(1, None)
    return {drive for drive in os.listdrives() if not is_removable(drive) or os.path.isdir(drive)}


def is_removable(path: str | Path) -> bool:
    """Whether a file is on a card or stick, which will not stay in this computer."""
    if os.name != "nt":
        return Path(path).is_relative_to("/media") or Path(path).is_relative_to("/run/media")
    import ctypes

    removable = 2
    return ctypes.windll.kernel32.GetDriveTypeW(Path(path).anchor) == removable


def _watch_drives(task: Task) -> None:
    """Report each drive that appears, until cancelled."""
    known = drives()
    while not task.wait_cancelled(DRIVE_POLL_S):
        now = drives()
        for drive in sorted(now - known):
            task.progress.emit(-1, drive)
        known = now


@dataclass(frozen=True)
class Overview:
    """What the windows show of a capture."""

    cameras: list[CaptureCamera]
    others: list[tuple[str, str]]  # (camera_instances.id, label) of the session's and the registry's other cameras
    has_folder: bool


def look(databases: Databases, capture_id: str, _task: Task) -> Overview:
    """How the capture's cameras stand."""
    with databases.opened() as (conn, registry):
        cameras = capture_cameras(conn, capture_id, registry)
        mine = {c.camera_id for c in cameras}
        known = DBContext(conn, "", registry).list_camera_instances()
        others = [(row["id"], row["label"] or row["id"]) for row in known if row["id"] not in mine]
        return Overview(cameras, others, find_folder(conn, capture_id) is not None)


def _search(databases: Databases, capture_id: str, folder: Path, task: Task):
    """The matches and the other files of a folder, as :func:`find_videos` returns them."""
    with databases.opened() as (conn, registry):
        return find_videos(conn, capture_id, folder, registry, cancelled=task.cancelled)


def _skip(databases: Databases, capture_id: str, camera_id: str, skipped: bool, _task: Task) -> None:
    """Skip a camera, or take that back, and commit."""
    with databases.opened() as (conn, _):
        skip_camera(conn, capture_id, camera_id, skipped)
        conn.commit()


@dataclass(frozen=True)
class Request:
    """A file to add to a capture."""

    camera: str  # camera_instances.id
    label: str
    path: Path
    mode: str | None = None  # camera_modes.id a person chose
    force: bool = False


@dataclass(frozen=True)
class Outcome:
    """What became of a request."""

    request: Request
    kind: str  # "added", "ask" (it can be forced), "mode" (one of modes has to be chosen), "failed" or "cancelled"
    text: str = ""
    modes: tuple[tuple[str, str], ...] = ()  # (camera_modes.id, description)


def _modes_to_choose(ctx: DBContext, request: Request) -> tuple[tuple[str, str], ...]:
    """The modes of the request's camera, if none of them is that of the file."""
    model = None if request.mode else ctx.get_camera_model_id(request.camera)
    modes = ctx.list_camera_modes(model) if model else []
    probe = read_file(request.path).probe if modes and request.path.is_file() else None
    if probe is None or probe.frame_count <= 0 or any(mode_matches(probe, m) for m in modes):
        return ()
    return tuple((m["id"], f"{m['width_px']}x{m['height_px']} at {m['nominal_fps']:g} fps {m['notes'] or ''}".strip())
                 for m in modes)


def _add_one(ctx: DBContext, conn: sqlite3.Connection, capture_id: str, request: Request, in_place: bool,
             task: Task) -> Outcome:
    """Check a file and add it; whatever goes wrong is in the outcome."""
    name = request.path.name
    card = is_removable(request.path)
    try:
        plan = plan_addition(
            ctx, conn, ctx.registry, capture_id, request.camera, request.path, mode=request.mode,
            in_place=in_place and not card, force=request.force,
            progress=lambda text: task.say(text), cancelled=task.cancelled,
            read=lambda done, total: task.say(f"Checking {name}", done, total))
        if card and plan.target is None and plan.note:
            return Outcome(request, "failed", "the capture has no folder to copy it into, and a file on a card "
                                              "cannot be used where it is; copy it to this computer first")
        if plan.target:
            task.say(f"Copying {name}")
        _, unlisted = add_video(ctx, conn, plan, cancelled=task.cancelled,
                                progress=lambda done, total: task.say(f"Copying {name}", done, total))
        return Outcome(request, "added", ". ".join(filter(None, (plan.verify_notes, plan.note, unlisted))))
    except NotThisVideo as exc:
        return Outcome(request, "ask", str(exc))
    except InterruptedError:
        return Outcome(request, "cancelled")
    except OSError as exc:
        return Outcome(request, "failed", "the disk is full" if exc.errno == errno.ENOSPC else str(exc))
    except FolderProblem as exc:
        modes = _modes_to_choose(ctx, request)
        return Outcome(request, "mode" if modes else "failed", str(exc), modes)
    except (ValueError, sqlite3.Error) as exc:
        return Outcome(request, "failed", str(exc))


def _add(databases: Databases, capture_id: str, requests: list[Request], in_place: bool, task: Task) -> list[Outcome]:
    """Add files one after the other; one that fails does not stop the others."""
    with databases.opened() as (conn, registry):
        session_id, = conn.execute("SELECT session_id FROM captures WHERE id = ?", (capture_id,)).fetchone()
        ctx = DBContext(conn, session_id, registry)
        return [Outcome(request, "cancelled") if task.cancelled() else
                _add_one(ctx, conn, capture_id, request, in_place, task) for request in requests]


# --- the windows -------------------------------------------------------------------------------------------


def _plain(text: str = "") -> QLabel:
    """A label that shows text as it is, on several lines when needed."""
    label = QLabel(text)
    label.setTextFormat(Qt.TextFormat.PlainText)
    label.setWordWrap(True)
    return label


class _VideoWindow(QDialog):
    """What both windows have: one task at a time with its progress, and adding files with the questions about them."""

    def __init__(self, conn: sqlite3.Connection, capture_id: str, registry: sqlite3.Connection | None,
                 parent: QWidget | None) -> None:
        super().__init__(parent)
        self.changed = False  # a video was added, or that is not known
        self.capture_id, self.databases = capture_id, Databases.of(conn, registry)
        self.overview: Overview | None = None
        self._task: Task | None = None
        self._then: Callable[[object], None] | None = None
        self._adding = self._closing = False
        self._lines: list[str] = []  # what became of the files, for the person

        self.copy_button = QRadioButton("Copy into the capture folder")
        self.in_place_button = QRadioButton("Use the files where they are")
        self.in_place_button.setToolTip("Such a video does not come along when the capture folder is moved. "
                                        "Files on a card are always copied.")
        self.copy_button.setChecked(True)
        self._where = QButtonGroup(self)
        self.where_label = _plain("The capture has no folder, so files are used where they are.")
        self.where_label.hide()
        self.where_row = QHBoxLayout()
        for button in (self.copy_button, self.in_place_button):
            self._where.addButton(button)
            self.where_row.addWidget(button)
        self.where_row.addWidget(self.where_label, 1)
        self.where_row.addStretch()

        self.status = _plain()
        self.bar = QProgressBar()
        self.cancel_button = QPushButton("Cancel")
        self.cancel_button.clicked.connect(self._cancel)
        self.progress_row = QHBoxLayout()
        self.progress_row.addWidget(self.status, 1)
        self.progress_row.addWidget(self.bar)
        self.progress_row.addWidget(self.cancel_button)
        self.result_label = _plain()
        self.result_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.close_button = QPushButton("Close")
        self.close_button.clicked.connect(self.accept)

    # -- one task at a time

    def _start(self, text: str, work: Callable[..., object], *args, then: Callable[[object], None],
               adding: bool = False) -> None:
        """Run ``work(databases, capture_id, *args, task)`` and give its result to *then*."""
        self._then, self._adding = then, adding
        self._task = Task(functools.partial(work, self.databases, self.capture_id, *args))
        self._task.progress.connect(self._show_progress)
        self._task.finished.connect(self._ended)
        self._task.error.connect(self._failed)
        self._show_progress(-1, text)
        self._show_busy()
        start(self._task)

    def _show_progress(self, percent: int, text: str) -> None:
        """Show what the task does; *percent* is -1 when it is not known how far it is."""
        self.status.setText(text)
        self.bar.setRange(0, 100 if percent >= 0 else 0)
        self.bar.setValue(max(percent, 0))

    def _cancel(self) -> None:
        """Ask the task to end; its result still comes."""
        if self._task is not None:
            self._task.cancel()
            self._show_progress(-1, "Stopping…")

    def _drop_task(self) -> None:
        """Forget the task; one that still runs is stopped and no longer heard."""
        task, self._task = self._task, None
        if task is not None:
            for signal, slot in ((task.progress, self._show_progress), (task.finished, self._ended),
                                 (task.error, self._failed)):
                signal.disconnect(slot)
            task.cancel()

    def _ended(self, result: object) -> None:
        """Pass on the result of the task."""
        self._drop_task()
        self._then(result)
        self._show_busy()

    def _failed(self, text: str) -> None:
        """Show why the task could not do its work."""
        self._drop_task()
        self._show_result([text])
        self._show_busy()
        if self._closing:
            self.accept()

    def _show_result(self, lines: list[str]) -> None:
        """Show what became of the last action."""
        self._lines = lines
        self.result_label.setText("\n".join(lines))

    def _show_busy(self) -> None:
        """Show the progress of a running task, and allow what can be done now."""
        busy = self._task is not None
        for widget in (self.status, self.bar, self.cancel_button):
            widget.setVisible(busy)
        folder = self.overview is None or self.overview.has_folder
        for button in (self.copy_button, self.in_place_button):
            button.setVisible(folder)
            button.setEnabled(not busy)
        self.where_label.setVisible(not folder)

    def done(self, result: int) -> None:
        """Close; while files are added, only after asking, and once the unfinished copy is gone."""
        if self._task is not None and self._adding:
            if not self._closing:
                if QMessageBox.question(self, "Videos are being added",
                                        "Stop adding videos and close?\n\nVideos added already stay; an unfinished "
                                        "copy is removed.") != QMessageBox.StandardButton.Yes:
                    return
                if self._task is not None and self._adding:  # not ended while the question was open
                    self._closing = True
                    self._cancel()
                    return
            else:  # closed again while a drive does not answer: what was added is not known
                self.changed = True
        self._drop_task()
        super().done(result)

    # -- adding

    def add_files(self, requests: list[Request]) -> None:
        """Add files, asking about those that seem to be wrong ones."""
        self._show_result([])
        self._add_more(requests)

    def _add_more(self, requests: list[Request]) -> None:
        """Add files, keeping what is said about those before them."""
        self._start("Checking the files…", _add, requests, self.in_place_button.isChecked(), then=self._added,
                    adding=True)

    def _added(self, outcomes: list[Outcome]) -> None:
        """Say what became of the files, and add again those the person decided about."""
        lines, again = list(self._lines), []
        self.changed |= any(o.kind == "added" for o in outcomes)
        for outcome in outcomes:
            request, name = outcome.request, f"{outcome.request.label}: {outcome.request.path.name}"
            if outcome.kind == "added":
                lines.append(f"{name} was added." + (f" Note: {outcome.text}." if outcome.text else ""))
                continue
            if outcome.kind == "cancelled":
                lines.append(f"{name} was not added: cancelled.")
                continue
            if not self._closing and outcome.kind == "ask" and QMessageBox.question(
                    self, f"Is this the video of {request.label}?", f"{outcome.text}\n\nAdd it all the same?",
                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                    QMessageBox.StandardButton.No) == QMessageBox.StandardButton.Yes:
                again.append(replace(request, force=True))
                continue
            if not self._closing and outcome.kind == "mode" and (mode := self._ask_mode(outcome)):
                again.append(replace(request, mode=mode))
                continue
            lines.append(f"{name} was not added: {outcome.text}")
        self._show_result(lines)
        if self._closing:
            self.accept()
        elif again:
            self._add_more(again)
        else:
            self._all_added(outcomes)

    def _ask_mode(self, outcome: Outcome) -> str | None:
        """The ``camera_modes.id`` the person chooses, or None."""
        names = [name for _, name in outcome.modes]
        name, chosen = QInputDialog.getItem(
            self, "Camera mode", f"No camera mode of {outcome.request.label} fits {outcome.request.path.name}.\n"
            "Which one was it recorded with?", names, 0, False)
        return outcome.modes[names.index(name)][0] if chosen else None

    def _all_added(self, outcomes: list[Outcome]) -> None:
        """Bring the window up to date after files were added, or not; *outcomes* are those of the last round."""
        raise NotImplementedError


class MissingVideosDialog(_VideoWindow):
    """Every camera of a capture with its state, and what can be done about those without a video."""

    def __init__(self, conn: sqlite3.Connection, capture_id: str, registry: sqlite3.Connection | None = None,
                 parent: QWidget | None = None) -> None:
        """Open the window for ``captures.id`` *capture_id* of the session *conn*, which has to be in a file."""
        super().__init__(conn, capture_id, registry, parent)
        self._conn, self._registry = conn, registry
        self.timing_wanted = False  # the person asked for the new videos to be timed
        number, label = conn.execute(
            "SELECT capture_number, label FROM captures WHERE id = ?", (capture_id,)).fetchone()
        self.setWindowTitle(f"Videos · Capture {number}" + (f" · {label}" if label else ""))
        self.resize(860, 560)
        self.summary_label = _plain()
        self._rows = QWidget()
        self._grid = QGridLayout(self._rows)
        area = QScrollArea()
        area.setWidgetResizable(True)
        area.setWidget(self._rows)
        self.search_button = QPushButton("Search a folder or card…")
        self.search_button.clicked.connect(self._choose_folder)
        self.other_button = QPushButton("Add a video of another camera…")
        self.other_button.clicked.connect(self._add_other)
        self.drive_label = _plain()
        self.drive_button = QPushButton("Search it")
        self.drive_button.clicked.connect(lambda: self.search(Path(self._drive)))
        self._drive = ""
        self.found = QTreeWidget()
        self.found.setHeaderLabels(["Camera", "File", "Length", "Why"])
        self.found.setRootIsDecorated(True)
        self.found.itemChanged.connect(lambda *_: self._show_busy())
        self.found.hide()
        self.add_button = QPushButton()
        self.add_button.clicked.connect(self._add_ticked)
        self.timing_button = QPushButton("Find their timing…")
        self.timing_button.clicked.connect(self._want_timing)
        self.timing_button.hide()

        search = QHBoxLayout()
        search.addWidget(self.search_button)
        search.addWidget(self.other_button)
        search.addStretch()
        drive = QHBoxLayout()
        drive.addWidget(self.drive_label, 1)
        drive.addWidget(self.drive_button)
        buttons = QHBoxLayout()
        buttons.addStretch()
        for button in (self.add_button, self.timing_button, self.close_button):
            buttons.addWidget(button)
        layout = QVBoxLayout(self)
        layout.addWidget(self.summary_label)
        layout.addWidget(area, 1)
        layout.addLayout(search)
        layout.addLayout(drive)
        layout.addWidget(self.found, 1)
        layout.addLayout(self.where_row)
        layout.addLayout(self.progress_row)
        layout.addWidget(self.result_label)
        layout.addLayout(buttons)

        self._watcher = Task(_watch_drives)
        self._watcher.progress.connect(self._drive_appeared)
        start(self._watcher)
        self._look()

    def done(self, result: int) -> None:
        """Close, and stop watching for drives."""
        super().done(result)
        if self._task is None:  # closed indeed
            self._watcher.cancel()

    def _look(self) -> None:
        """Find out how the cameras stand."""
        self._start("Looking at the videos…", look, then=self._show_cameras)

    def _show_cameras(self, overview: Overview) -> None:
        """Make the rows of the cameras."""
        self.overview = overview
        self.summary_label.setText(f"Videos of {summary(overview.cameras)}")
        while (item := self._grid.takeAt(0)) is not None:
            item.widget().hide()  # one of them may be the sender of this change
            item.widget().deleteLater()
        for row, camera in enumerate(overview.cameras):
            reason = "" if camera.state is CameraState.SKIPPED else camera.reason
            texts = (camera.label, camera.state.word, camera.recorded, reason)
            for column, text in enumerate(texts):
                label = _plain(text)
                label.setWordWrap(column == 3)
                self._grid.addWidget(label, row, column)
            if camera.lacks_file or camera.state is CameraState.SKIPPED:
                self._add_button(row, 4, "Choose file…", functools.partial(self._choose_file, camera))
            if camera.state is CameraState.SKIPPED:
                self._add_button(row, 5, "Undo skip", functools.partial(self._set_skipped, camera, False))
            elif camera.is_missing:
                self._add_button(row, 5, "Skip", functools.partial(self._set_skipped, camera, True))
        self._grid.setColumnStretch(3, 1)
        self._grid.setRowStretch(len(overview.cameras), 1)

    def _add_button(self, row: int, column: int, text: str, action: Callable[[], None]) -> None:
        """Put a button into a camera's row."""
        button = QPushButton(text)
        button.setAutoDefault(False)
        button.clicked.connect(lambda _checked=False: action())
        self._grid.addWidget(button, row, column)

    def _show_busy(self) -> None:
        """Allow what can be done now, and count the ticked matches."""
        super()._show_busy()
        busy = self._task is not None
        self._rows.setEnabled(not busy)
        ticked = len(self._ticked())
        self.add_button.setText(f"Add {ticked} video{'' if ticked == 1 else 's'}" if ticked else "Add videos")
        self.add_button.setEnabled(not busy and ticked > 0)
        for widget in (self.search_button, self.other_button, self.drive_button, self.found, self.timing_button):
            widget.setEnabled(not busy)
        self.drive_label.setVisible(bool(self._drive))
        self.drive_button.setVisible(bool(self._drive))
        self.timing_button.setVisible(self.changed)

    def _set_skipped(self, camera: CaptureCamera, skipped: bool) -> None:
        """Skip a camera, or take that back."""
        self._show_result([])
        self._start("Writing…", _skip, camera.camera_id, skipped, then=lambda _: self._look())

    def _choose_file(self, camera: CaptureCamera) -> None:
        """Let the person choose the file of a camera, and add it."""
        name, _ = QFileDialog.getOpenFileName(self, f"Video of {camera.label}", "", _FILTER)
        if name:
            self.add_files([Request(camera.camera_id, camera.label, Path(name))])

    def _add_other(self) -> None:
        """Add a video of a camera that has no row."""
        window = AddVideoDialog(self._conn, self.capture_id, self._registry, self)
        window.exec()
        if window.changed:
            self.changed = True
            self._look()

    # -- searching

    def _drive_appeared(self, _percent: int, drive: str) -> None:
        """Offer to search a drive."""
        self._drive = drive
        self.drive_label.setText(f"{drive} was connected.")
        self._show_busy()

    def _choose_folder(self) -> None:
        """Let the person choose what to search."""
        if name := QFileDialog.getExistingDirectory(self, "Folder or card to search"):
            self.search(Path(name))

    def search(self, folder: Path) -> None:
        """Look for the missing videos in a folder; the matches are shown and nothing is added."""
        self._show_result([])
        self.found.clear()
        if str(folder) == self._drive:
            self._drive = ""
        self._start(f"Searching {folder}…", _search, folder, then=functools.partial(self._show_found, folder))

    def _show_found(self, folder: Path, result: tuple[list[Match], list[tuple[Path, str]]]) -> None:
        """List the matches, the certain ones ticked, and the other videos with the reason."""
        matches, others = result
        self.found.blockSignals(True)
        for match in matches:
            item = QTreeWidgetItem([f"{'✓' if match.certain else '?'} {match.camera.label}", match.file.path.name,
                                    f"{int(match.file.length_s) // 60}:{int(match.file.length_s) % 60:02d}",
                                    match.reason])
            item.setToolTip(1, str(match.file.path))
            item.setCheckState(0, Qt.CheckState.Checked if match.certain else Qt.CheckState.Unchecked)
            item.setData(0, Qt.ItemDataRole.UserRole, match)
            self.found.addTopLevelItem(item)
        if others:
            rest = QTreeWidgetItem([f"{len(others)} other video{'' if len(others) == 1 else 's'}"])
            rest.addChildren([QTreeWidgetItem(["", path.name, "", reason]) for path, reason in others])
            self.found.addTopLevelItem(rest)
        self.found.blockSignals(False)
        self.found.expandAll()  # the columns fit the names of the other videos too
        for column in range(3):
            self.found.resizeColumnToContents(column)
        self.found.collapseAll()
        self.found.setVisible(bool(matches or others))
        self._show_result([f"Found in {folder}: " + (
            f"{len(matches)} possible video{'' if len(matches) == 1 else 's'}. Tick those to add."
            if matches else "no video of the cameras above.")])

    def _ticked(self) -> list[Match]:
        """The matches that are ticked."""
        items = [self.found.topLevelItem(i) for i in range(self.found.topLevelItemCount())]
        return [match for item in items if (match := item.data(0, Qt.ItemDataRole.UserRole))
                and item.checkState(0) is Qt.CheckState.Checked]

    # -- adding

    def _add_ticked(self) -> None:
        """Add the ticked matches."""
        self.add_files([Request(m.camera.camera_id, m.camera.label, m.file.path) for m in self._ticked()])

    def _all_added(self, _outcomes: list[Outcome]) -> None:
        """Show the new state of the cameras."""
        self.found.clear()  # its matches are from before
        self.found.hide()
        self._look()

    def _want_timing(self) -> None:
        """Close, and have the capture page open the window that finds the timing."""
        self.timing_wanted = True
        self.accept()


class AddVideoDialog(_VideoWindow):
    """Adds one video file of any camera: one of the capture, of the session or of the registry."""

    def __init__(self, conn: sqlite3.Connection, capture_id: str, registry: sqlite3.Connection | None = None,
                 parent: QWidget | None = None) -> None:
        """Open the window for ``captures.id`` *capture_id* of the session *conn*, which has to be in a file."""
        super().__init__(conn, capture_id, registry, parent)
        self._conn, self._registry = conn, registry
        self.setWindowTitle("Add video")
        self.resize(560, 220)
        self.file_edit = QLineEdit()
        self.file_edit.textChanged.connect(lambda _text: self._show_busy())
        browse = QPushButton("Choose…")
        browse.clicked.connect(self._choose_file)
        file_row = QHBoxLayout()
        file_row.addWidget(self.file_edit, 1)
        file_row.addWidget(browse)
        self.camera_box = QComboBox()
        self.camera_box.setPlaceholderText("Choose a camera")
        self.camera_box.currentIndexChanged.connect(lambda _index: self._show_busy())
        self.manage_button = QPushButton("Manage cameras…")
        self.manage_button.setToolTip("Add a camera that is not in the list")
        self.manage_button.clicked.connect(self._manage_cameras)
        camera_row = QHBoxLayout()
        camera_row.addWidget(self.camera_box, 1)
        camera_row.addWidget(self.manage_button)
        self.add_button = QPushButton("Add")
        self.add_button.setDefault(True)
        self.add_button.clicked.connect(self._add)
        form = QFormLayout()
        form.addRow("File:", file_row)
        form.addRow("Camera:", camera_row)
        buttons = QHBoxLayout()
        buttons.addStretch()
        buttons.addWidget(self.add_button)
        buttons.addWidget(self.close_button)
        layout = QVBoxLayout(self)
        layout.addLayout(form)
        layout.addLayout(self.where_row)
        layout.addLayout(self.progress_row)
        layout.addWidget(self.result_label)
        layout.addStretch()
        layout.addLayout(buttons)
        self._look()

    def _look(self) -> None:
        """Find out which cameras there are."""
        self._start("Looking at the cameras…", look, then=self._show_cameras)

    def _show_cameras(self, overview: Overview) -> None:
        """List the cameras, those of the capture first; none is chosen."""
        self.overview = overview
        self.camera_box.clear()
        for camera in overview.cameras:
            self.camera_box.addItem(f"{camera.label} ({camera.state.word})", (camera.camera_id, camera.label))
        for camera_id, label in overview.others:
            self.camera_box.addItem(label, (camera_id, label))
        self.camera_box.setCurrentIndex(-1)

    def _show_busy(self) -> None:
        """Allow adding once a file and a camera are chosen."""
        super()._show_busy()
        busy = self._task is not None
        for widget in (self.file_edit, self.camera_box, self.manage_button):
            widget.setEnabled(not busy)
        self.add_button.setEnabled(not busy and bool(self.file_edit.text().strip())
                                   and self.camera_box.currentData() is not None)

    def _manage_cameras(self) -> None:
        """Open the camera registry, where a new camera is made."""
        from app.setup.camera_registry import CameraRegistryWidget

        session = self._conn if self._registry is not None else None
        CameraRegistryWidget(self._registry or self._conn, session_conn=session, parent=self).exec()
        self._look()

    def _choose_file(self) -> None:
        """Let the person choose the file."""
        name, _ = QFileDialog.getOpenFileName(self, "Add video to capture", "", _FILTER)
        if name:
            self.file_edit.setText(name)

    def _add(self) -> None:
        """Add the file to the chosen camera."""
        self.add_files([Request(*self.camera_box.currentData(), Path(self.file_edit.text().strip()))])

    def _all_added(self, outcomes: list[Outcome]) -> None:
        """Close when the video was added and there is nothing to read about it."""
        if any(o.kind != "added" for o in outcomes):  # changed can be from an earlier video
            return
        self.file_edit.clear()
        if not any(o.text for o in outcomes):
            self.accept()
        else:
            self._look()


class MissingVideosRow(QWidget):
    """The line on the capture page that says which videos are missing; hidden when none is."""

    find_requested = Signal()

    def __init__(self, conn: sqlite3.Connection, capture_id: str, registry: sqlite3.Connection | None = None,
                 parent: QWidget | None = None) -> None:
        """Show the state of ``captures.id`` *capture_id* once a task has found it out."""
        super().__init__(parent)
        self._databases, self._capture_id = Databases.of(conn, registry), capture_id
        self._task: Task | None = None
        row = QHBoxLayout(self)
        row.setContentsMargins(6, 2, 6, 2)
        self.label = _plain()
        self.label.setStyleSheet("color: #8a5300;")
        self.find_button = QPushButton("Find videos…")
        self.find_button.clicked.connect(self.find_requested)
        self.later_button = QPushButton("Later")
        self.later_button.setToolTip("Hides this line until the capture is opened again")
        self.later_button.clicked.connect(self.hide)
        row.addWidget(self.label, 1)
        for button in (self.find_button, self.later_button):
            button.setFocusPolicy(Qt.FocusPolicy.TabFocus)
            row.addWidget(button)
        self.hide()
        self.refresh()

    def refresh(self) -> None:
        """Find out again how the cameras stand."""
        self.shutdown()
        if self._databases is None:
            return
        self._task = Task(functools.partial(look, self._databases, self._capture_id))
        self._task.finished.connect(self._show)
        start(self._task)

    def shutdown(self) -> None:
        """Stop listening; the task may still wait for a drive."""
        if self._task is not None:
            self._task.finished.disconnect(self._show)
            self._task = None

    def _show(self, overview: Overview) -> None:
        """Show the line if a video is missing."""
        self.shutdown()
        missing = sum(c.is_missing for c in overview.cameras)
        further = [c.label for c in overview.cameras if c.lacks_file and not c.is_missing]
        count = len(overview.cameras)
        self.label.setText(f"⚠ {missing} of {count} cameras {'has' if missing == 1 else 'have'} no video." if missing
                           else f"⚠ A further video of {', '.join(further)} is missing.")
        self.setVisible(bool(missing or further))
