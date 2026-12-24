# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""dot_detection.py — reflective-dot detection in the application: the run, the frame check, the reason a dot is
missing, where the dots go, and carrying earlier decisions to the new run.

Everything that reads video or the session's candidates runs on a worker thread with its own connection. The run
is the pipeline ``detect run --type dots`` starts (:func:`posetrak.detection.dot_run.build_dot_pipeline`); a check
and a reason are the detector's own answers (:class:`posetrak.detection.dot_run.DotChecker`), so a picture here
shows what the command's ``detect check`` prints.
"""
from __future__ import annotations

import html
import queue
import sqlite3
import threading
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtGui import QImage
from PySide6.QtWidgets import QComboBox, QHBoxLayout, QLabel, QPushButton, QScrollArea, QVBoxLayout, QWidget

from app.setup.job_runner import BackgroundJob
from posetrak.analysis.fine_timing import start_alongside
from posetrak.db.db import open_session
from posetrak.detection import step_log
from posetrak.detection.dot_run import DotChecker, build_dot_pipeline, resolve_camera

PICTURE_WIDTH = 1920                    # widest image kept for a picture; the detector reads the full frame

_LIVE: set[QThread] = set()             # threads that outlive the window that started them until they finish


def _keep_alive(thread: QThread) -> None:
    _LIVE.add(thread)
    thread.finished.connect(lambda: _LIVE.discard(thread))


# ---------------------------------------------------------------------------------------------------------
# Where the dots go
# ---------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class AttachItem:
    """A person sequence of the trial's timing that meets the range, and what a run's dots may do to it."""

    sequence: str
    person: str
    state: str                  # "add": no dots yet; "has_dots": it has some; "in_use": tracked or edited, left alone
    dots_from: tuple[str, ...] = ()     # names of the runs its dots came from


def attach_plan(conn: sqlite3.Connection, capture_id: str, sync_id: str, start: float, end: float) -> list[AttachItem]:
    """The person sequences of the capture and timing whose range meets ``[start, end]``, with the state that
    decides whether a new run's dots are added to them, replace theirs, or stay separate. A sequence that has
    tracking results or edits is never touched: the results were computed from the dots it has."""
    from posetrak.db.sync_repository import equivalent_config_ids

    same_timing = equivalent_config_ids(conn, sync_id)
    rows = conn.execute(
        "SELECT s.id, p.person_name FROM pose_observation_sequences s "
        "JOIN sequence_persons p ON p.sequence_id = s.id WHERE s.shot_id = ? "
        f"AND s.sync_config_id IN ({','.join('?' * len(same_timing))}) "
        "AND s.time_start_s < ? AND s.time_end_s > ? ORDER BY p.person_name, s.time_start_s",
        (capture_id, *same_timing, end, start)).fetchall()
    items = []
    for sequence, person in rows:
        used = conn.execute("SELECT 1 FROM tracking_runs WHERE observation_sequence_id = ? "
                            "UNION SELECT 1 FROM pose_observation_edits WHERE sequence_id = ? LIMIT 1",
                            (sequence, sequence)).fetchone()
        names = tuple(r[0] or "an earlier run" for r in conn.execute(
            "SELECT DISTINCT r.name FROM pose_observations o JOIN detection_runs r ON r.id = o.detection_run_id "
            "WHERE o.sequence_id = ? AND o.source = 'dots' ORDER BY r.created_at", (sequence,)))
        has_dots = conn.execute("SELECT 1 FROM pose_observations WHERE sequence_id = ? AND source = 'dots' LIMIT 1",
                                (sequence,)).fetchone()
        items.append(AttachItem(sequence, person, "in_use" if used else "has_dots" if has_dots else "add", names))
    return items


def attach_line(item: AttachItem | None) -> str:
    """The line shown before the run for one sequence (``None``: no sequence meets the range)."""
    if item is None:
        return "No tracked person here; dots stay with the trial"
    if item.state == "add":
        return f"Dots go to: {item.person}"
    if item.state == "has_dots":
        return f"{item.person} has dots from {', '.join(item.dots_from) or 'an earlier run'}"
    return f"{item.person} has dots in use; this run stays separate"


def attach_done(outcomes: list[tuple[str, AttachItem]]) -> str:
    """The line after a run: ``Done · dots added to Person``. *outcomes*: ("added" | "replaced" | "kept" |
    "separate", item)."""
    parts = []
    for kind, label in (("added", "dots added to"), ("replaced", "dots replaced in"), ("separate", "not added to")):
        who = ", ".join(i.person for k, i in outcomes if k == kind)
        if who:
            parts.append(f"{label} {who}")
    parts += [f"{i.person} keeps {', '.join(i.dots_from) or 'its dots'}" for k, i in outcomes if k == "kept"]
    return " · ".join(["Done", *parts])


# ---------------------------------------------------------------------------------------------------------
# The run
# ---------------------------------------------------------------------------------------------------------


class DotRunJob(BackgroundJob):
    """Detect dots over a range as ``detect run --type dots`` does, then attach the run to sequences.

    Progress is reported per camera (``camera_frames``). :meth:`cancel` makes the pipeline stop after the frame
    it is on; the run then ends as ``stopped`` with the run's id and nothing is attached.
    """

    camera_frames = Signal(str, int, int)       # camera label, frames done, frames in the range
    preparing = Signal(str, str)                # camera label, what it is doing before its frames
    attached = Signal(str)                      # the line after the run; the reasons of refusals follow a newline
    stopped = Signal(str)                       # run id of the run that was cancelled, "" if it had none yet

    def __init__(self, session_path: str, capture_id: str, sync_id: str, start: float, end: float,
                 cameras: list[str], options: dict, trial_id: str | None = None,
                 attach: list[AttachItem] | None = None, replace: frozenset[str] = frozenset()) -> None:
        super().__init__()
        self._args = (session_path, capture_id, sync_id, start, end, cameras, options, trial_id)
        self._attach_items, self._replace = attach or [], replace      # replace: sequences whose dots are swapped
        self._stop = threading.Event()

    def cancel(self) -> None:
        self._stop.set()

    def run(self) -> None:
        session_path, capture_id, sync_id, start, end, cameras, options, trial_id = self._args
        session = open_session(Path(session_path))
        try:
            pipeline = build_dot_pipeline(session, capture_id, sync_id, start, end, cameras, options,
                                          trial_id=trial_id, stop_event=self._stop)
            # The detected dots do not depend on it; what works on them afterwards finds the range timed finely.
            start_alongside(session_path, capture_id, start, end, sync_id, cancelled=self._stop.is_set)
            # A run on legacy timing names a camera by its label in on_progress; one on a time map reports the
            # cameras it takes at a time through on_camera_progress, by camera id, and counts them together in on_progress.
            names = {r[0]: r[1] for r in session.execute("SELECT id, label FROM camera_instances")}
            wanted = set(cameras)
            result = pipeline.run(
                on_progress=lambda done, total, label: label in wanted and self.camera_frames.emit(label, done, total),
                on_camera_progress=lambda camera, done, total: self.camera_frames.emit(names.get(camera, camera), done, total),
                on_camera_done=lambda done, total: self.progress.emit(int(100 * done / max(total, 1)),
                                                                      f"{done}/{total} cameras"),
                on_prepare=self.preparing.emit)
            if self._stop.is_set():
                self.stopped.emit(result.detection_run_id)
                return
            if result.status != "complete":
                raise RuntimeError(f"Detection run {result.detection_run_id} ended with status '{result.status}'.")
            self.attached.emit(self._attach(session, result.detection_run_id, cameras))
        except InterruptedError:
            if not self._stop.is_set():
                raise
            self.stopped.emit("")
            return
        finally:
            session.close()         # before `finished`, which has the main thread read the session
        self.finished.emit(result.detection_run_id)

    def _attach(self, session: sqlite3.Connection, run_id: str, cameras: list[str]) -> str:
        from posetrak.db.sequence_dots import add_dots_to_sequence

        if not self._attach_items:
            return "Done"
        ids = {resolve_camera(session, label, "camera") for label in cameras}
        outcomes, reasons = [], []
        for item in self._attach_items:
            if item.state == "in_use" or (item.state == "has_dots" and item.sequence not in self._replace):
                outcomes.append(("separate" if item.state == "in_use" else "kept", item))
                continue
            try:
                add_dots_to_sequence(session, run_id, item.sequence, cameras=ids, replace=item.state == "has_dots")
            except (ValueError, RuntimeError) as error:
                outcomes.append(("separate", item))
                reasons.append(f"{item.person}: {error}")
            else:
                outcomes.append(("replaced" if item.state == "has_dots" else "added", item))
        return "\n".join([attach_done(outcomes), *reasons])


# ---------------------------------------------------------------------------------------------------------
# The check of frames and the reason a dot is missing
# ---------------------------------------------------------------------------------------------------------


def coalesce(requests: list) -> list:
    """The requests worth answering of those that piled up while the worker was busy: the last ``configure``,
    and after it the last ``check`` and ``why`` (an older one is stale); order kept."""
    last = {}
    for i, request in enumerate(requests):
        last[request[0]] = i
    start = last.get("configure", -1)
    return [r for i, r in enumerate(requests) if i == last[r[0]] and (r[0] == "configure" or i > start)]


class DotCheckWorker(QThread):
    """A thread that holds a :class:`DotChecker` (its connection and the cameras' backgrounds) and answers requests
    one after another: frames checked at a time (a camera's background is made on its first check), and the verdict
    at a point of a frame.
    With *run_id* the settings are those the finished run recorded and a verdict also says what the run has at
    the point. Requests that pile up while it works are coalesced (:func:`coalesce`); ``configure`` changes the
    settings, cameras and range the next requests are answered with."""

    picture = Signal(object)        # dict: label, frame, image (QImage), size (w, h), accepted, rejected, generation, background
    verdict = Signal(object)        # the checker's result for a point, plus "lines": its sentences
    failed = Signal(str)
    busy = Signal(str)              # what the worker is doing; "" when it is idle
    working = Signal(str, str, float)   # camera, what ("frame", "check", "background"), share done or -1; what "" ends

    def __init__(self, session_path: str, capture_id: str, sync_id: str, start: float, end: float,
                 cameras: list[str], options: dict | None = None, run_id: str | None = None) -> None:
        super().__init__()
        self._args = (session_path, capture_id, sync_id, start, end, cameras, options, run_id)
        self._requests: queue.Queue = queue.Queue()
        self._frames: dict[str, tuple[int, np.ndarray]] = {}
        self._results: dict[str, tuple] = {}        # camera -> (key, picture) of the last check
        _keep_alive(self)

    def configure(self, start: float, end: float, cameras: list[str], options: dict) -> None:
        self._requests.put(("configure", start, end, cameras, options))

    def check(self, time_s: float, cameras: list[str], generation: int = 0) -> None:
        self._requests.put(("check", time_s, cameras, generation))

    def why(self, label: str, frame: int | None, point: tuple[float, float], time_s: float | None = None,
            radius: float | None = None) -> None:
        """The verdict within *radius* picture pixels of *point* of a camera's frame *frame*, or of its frame at
        *time_s*; without a radius the checker's default."""
        self._requests.put(("why", label, frame, point, time_s, radius))

    def stop(self) -> None:
        self._requests.put(None)

    def run(self) -> None:
        from posetrak.detection import dot_check

        session_path, capture_id, sync_id, start, end, cameras, options, run_id = self._args
        session = open_session(Path(session_path))
        try:
            checker = previous = None
            self._version = 0
            while True:
                batch = [self._requests.get()]
                while not self._requests.empty():
                    batch.append(self._requests.get_nowait())
                if None in batch:
                    break
                for request in coalesce(batch):
                    try:
                        if request[0] == "configure":
                            _, new_start, new_end, new_cameras, options = request
                            self._version += 1
                            if checker is not None and (new_start, new_end, sorted(new_cameras)) == (
                                    start, end, sorted(cameras)) and run_id is None:
                                checker.set_options(options)       # videos, decoded frames and backgrounds stay
                            else:
                                # a new range or cameras: what depends on them is made again; the open
                                # decoders with their checked files and decoded frames are the new checker's
                                previous = checker if run_id is None else None
                                checker, self._results = None, {}
                                if previous is None:
                                    self._frames = {}
                            start, end, cameras = new_start, new_end, new_cameras
                            continue
                        if checker is None:
                            self.busy.emit("Preparing")
                            with step_log.step("", "checker build", f"{start:g}-{end:g} s"):
                                checker = DotChecker(session, session_path, capture_id, sync_id, start, end,
                                                     cameras, options, run_id=run_id, reuse=previous)
                            previous = None
                            checker.on_file_check = lambda label, share: self.working.emit(label, "file", share)
                        if request[0] == "check":
                            self._check_all(checker, request[1], request[2], request[3])
                        else:
                            _, label, frame, point, time_s, radius = request
                            self.busy.emit(f"Looking at {label}")
                            if frame is None:
                                frame = checker.frame_number(label, time_s)
                            held = self._frames.get(label)
                            img = held[1] if held and held[0] == frame else None
                            result = checker.explain(label, frame, point, img, radius)
                            self.verdict.emit({**result, "lines": dot_check.verdict_lines(result),
                                               "why": dot_check.why_line(result)})
                    except Exception as error:  # noqa: BLE001 -- reported in the window; the worker stays usable
                        self.failed.emit(str(error))
                self.busy.emit("")
        finally:
            session.close()

    def _superseded(self) -> bool:
        """Whether a newer request waits: what is left of this one is stale."""
        return not self._requests.empty()

    def _check_all(self, checker: DotChecker, time_s: float, cameras: list[str], generation: int) -> None:
        """The frames first, the large camera first and without a background that is not made yet (its picture is
        marked); then the missing backgrounds, all cameras at a time, each followed by its camera's picture again."""
        checker.check_files(cameras)        # each video file once (the checker keeps it), the cameras at a time
        for label in cameras:
            if self._superseded():
                return
            self._check(checker, label, time_s, generation, wait_for_background=False)
        missing = [label for label in cameras if checker.needs_background(label)]
        if missing and not self._superseded():
            for label in missing:
                self.working.emit(label, "background", 0.0)
            self.busy.emit("Backgrounds of " + ", ".join(missing))
            checker.build_backgrounds(
                missing, lambda label, share: self.working.emit(label, "background", share),
                lambda label: self._check(checker, label, time_s, generation), self._superseded)
        self.working.emit("", "", -1.0)

    def _check(self, checker: DotChecker, label: str, time_s: float, generation: int,
               wait_for_background: bool = True) -> None:
        self.working.emit(label, "frame", -1.0)
        frame = checker.frame_number(label, time_s)
        has_background = not checker.needs_background(label)
        key = (frame, self._version, has_background)
        held = self._results.get(label)
        if held is not None and held[0] == key:                  # the same frame under the same values
            self.picture.emit({**held[1], "generation": generation, "time": time_s})
            return
        self.working.emit(label, "check", -1.0)
        held_frame = self._frames.get(label)
        img = held_frame[1] if held_frame and held_frame[0] == frame else None
        img, accepted, rejected = checker.detect(label, frame, img, wait_for_background)
        self._frames[label] = (frame, img)
        height, width = img.shape[:2]
        with step_log.step(label, "picture"):
            shown = QImage(np.ascontiguousarray(img).data, width, height, 3 * width, QImage.Format_BGR888)
            if width > PICTURE_WIDTH:
                shown = shown.scaledToWidth(PICTURE_WIDTH, Qt.SmoothTransformation)
        picture = {
            "label": label, "frame": frame, "time": time_s, "size": (width, height), "image": shown.copy(),
            "generation": generation,
            "background": has_background or not checker.config.uses_background(),
            "accepted": [(b.cx, b.cy, b.area) for b in accepted],
            "rejected": [(b.cx, b.cy, b.reason, b.value) for b in rejected]}
        self._results[label] = ((frame, self._version, picture["background"]), picture)
        self.picture.emit(picture)


# ---------------------------------------------------------------------------------------------------------
# Carrying decisions to the new run
# ---------------------------------------------------------------------------------------------------------


class CarryJob(QThread):
    """Work out what carrying a trial's decisions to a new run would do (``store=False``), or store them."""

    done = Signal(object)               # the CarryPreview
    failed = Signal(str)

    def __init__(self, session_path: str, trial_id: str, from_run: str, to_run: str, store: bool) -> None:
        super().__init__()
        self._args = (session_path, trial_id, from_run, to_run, store)
        _keep_alive(self)

    def run(self) -> None:
        from posetrak.markers.carry import carry_review

        session_path, trial_id, from_run, to_run, store = self._args
        session = open_session(Path(session_path))
        try:
            self.done.emit(carry_review(session, trial_id, from_run, to_run, store))
        except (ValueError, KeyError, sqlite3.Error) as error:
            self.failed.emit(str(error))
        finally:
            session.close()


def counts_text(preview) -> str:
    """The counts of a carry preview on one line; groups with nothing in them are left out."""
    groups = [f"kept {preview.kept}"]
    if preview.merged or preview.split:
        groups.append(f"check {preview.merged + preview.split} ({preview.merged} merged, {preview.split} split)")
    if preview.outside:
        groups.append(f"not in this run's range {preview.outside}")
    if preview.no_dot:
        groups.append(f"no dot nearby {preview.no_dot}")
    return " · ".join(groups)


CARRY_QUESTION = "Keep your edits of a previous dot detection?"
NOT_OPENABLE = ("The new run has no dot proposals yet; these open in the dot view once they are made "
                "(after Keep, or with Make dot proposals).")


class CarryPanel(QWidget):
    """The question after a run that overlaps an earlier reviewed one, shown in a small dialog: keep that review on
    the new run's dots (Keep), start without it (Skip), or list the decisions that need a check (Show)? Nothing is
    stored before Keep. The earlier runs are named only in the dropdown. A count is made again for each choice and
    only the count of the current choice is shown. The decisions to check are links into the dot view only while
    *openable()* says the new run can be opened there (it has proposals)."""

    finished = Signal(str)                      # the status line to leave behind
    working = Signal(str)                       # Keep was pressed: what is being stored; the host closes the dialog
    store_failed = Signal(str)                  # storing failed (the controls are enabled again); why
    show_tracklet = Signal(str, int, int)       # camera id, tracklet id of the new run, video frame

    def __init__(self, session_path: str, trial_id: str, new_run: str, runs: list, parent: QWidget | None = None,
                 openable: Callable[[], bool] = lambda: True) -> None:
        super().__init__(parent)
        self._args = (session_path, trial_id, new_run)
        self._job: CarryJob | None = None           # the newest job; the results of older ones are dropped
        self._storing = False
        self._openable = openable
        self._runs = {r.run_id: r for r in runs}
        self._preview = None
        self._checks: tuple = ()
        self.title = QLabel(CARRY_QUESTION)
        self.source = QComboBox()
        for r in runs:
            self.source.addItem(f"{r.name} ({r.decisions} decisions)", r.run_id)
        self.source.setToolTip("The earlier detection whose edits to keep; its decisions in this run's range")
        self.show_btn, self.keep_btn, self.skip_btn = QPushButton("Show"), QPushButton("Keep"), QPushButton("Skip")
        self.show_btn.setToolTip("List the decisions that need a check; a click opens the dot view there")
        self.keep_btn.setToolTip("Store the kept decisions on this run")
        self.skip_btn.setToolTip("Leave this run undecided")
        self.counts = QLabel()
        self.rows = QLabel()
        self.rows.setTextFormat(Qt.RichText)
        self.rows.setWordWrap(True)                 # the note on links that cannot open yet is a long line
        self.rows.setTextInteractionFlags(Qt.TextBrowserInteraction)
        self.rows.linkActivated.connect(self._open_row)
        self.scroll = QScrollArea()
        self.scroll.setWidget(self.rows)
        self.scroll.setWidgetResizable(True)
        self.scroll.setMaximumHeight(130)
        self.scroll.hide()
        self.title.setWordWrap(True)
        self.title.setStyleSheet("font-weight: bold;")
        self.counts.setWordWrap(True)
        self.counts.setStyleSheet("color: #505050;")
        self.keep_btn.setDefault(True)
        buttons = QHBoxLayout()                      # Keep is the default answer, last as in a dialog
        buttons.addStretch(1)
        for w in (self.show_btn, self.skip_btn, self.keep_btn):
            buttons.addWidget(w)
        column = QVBoxLayout(self)
        column.addWidget(self.title)
        column.addWidget(self.source)
        column.addWidget(self.counts)
        column.addWidget(self.scroll)
        column.addLayout(buttons)
        self.source.currentIndexChanged.connect(lambda _i: self._plan())
        self.show_btn.clicked.connect(self._toggle_rows)
        self.keep_btn.clicked.connect(lambda: self._start(True))
        self.skip_btn.clicked.connect(self._skip)
        self._plan()

    def _start(self, store: bool) -> None:
        """Count (or with *store*, keep) the current choice on a new job; an older count still running is left to
        end and its result dropped, so the dropdown stays usable while counting."""
        if self._storing:
            return
        for b in (self.show_btn, self.keep_btn):
            b.setEnabled(False)
        if store:               # nothing may change once the work has started
            self._storing = True
            self.skip_btn.setEnabled(False)
            self.source.setEnabled(False)
            self.working.emit(f"Keeping your review from {self._runs[self.source.currentData()].name}…")
        session_path, trial_id, new_run = self._args
        self._job = job = CarryJob(session_path, trial_id, self.source.currentData(), new_run, store)
        job.done.connect(self._on_stored if store else self._on_planned)
        job.failed.connect(self._on_failed)
        job.start()

    def _current(self) -> bool:
        """Whether the signal being handled comes from the newest job (a stale count is dropped)."""
        return self.sender() is None or self.sender() is self._job

    def _skip(self) -> None:
        for w in (self.show_btn, self.keep_btn, self.skip_btn, self.source):
            w.setEnabled(False)
        self.finished.emit("")

    def _plan(self) -> None:
        self.counts.setText("Counting…")
        self.scroll.hide()
        self._start(False)

    def _on_planned(self, preview) -> None:
        if not self._current():
            return
        self._preview, self._checks = preview, preview.checks
        self.counts.setText(counts_text(preview))
        self._fill_rows()
        self.show_btn.setEnabled(bool(self._checks))
        self.keep_btn.setEnabled(preview.kept + preview.merged + preview.split > 0)

    def _fill_rows(self) -> None:
        """The decisions to check: links where the dot view can open the new run, else plain text and why not."""
        lines = [html.escape(f"{c.kind} · {c.camera} · {c.time_s:.2f} s") for c in self._checks]
        if self._openable():
            self.rows.setText("<br>".join(f'<a href="{i}">{line}</a>' for i, line in enumerate(lines)))
        else:
            self.rows.setText("<br>".join([f"<i>{html.escape(NOT_OPENABLE)}</i>", *lines]))

    def _toggle_rows(self) -> None:
        if not self.scroll.isVisible():
            self._fill_rows()                       # proposals may have been made meanwhile
        self.scroll.setVisible(not self.scroll.isVisible())

    def _on_stored(self, preview) -> None:
        if not self._current():
            return
        run = self._runs[self.source.currentData()]
        self.finished.emit(f"Kept {preview.kept + preview.merged + preview.split} of {preview.total} decisions "
                           f"from {run.name}")

    def _on_failed(self, message: str) -> None:
        if not self._current():
            return
        self._storing = False
        self.counts.setText(f"Not kept: {message}")
        self.skip_btn.setEnabled(True)
        self.source.setEnabled(True)
        self.store_failed.emit(f"Not kept: {message}")

    def _open_row(self, index: str) -> None:
        c = self._checks[int(index)]
        self.show_tracklet.emit(c.camera_id, c.tracklet_id, c.frame)
