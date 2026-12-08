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

import queue
import sqlite3
import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtGui import QImage
from PySide6.QtWidgets import QComboBox, QGroupBox, QHBoxLayout, QLabel, QPlainTextEdit, QPushButton, QVBoxLayout, QWidget

from app.setup.job_runner import BackgroundJob
from posetrak.db.db import open_session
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
    stopped = Signal(str)                       # run id of the run that was cancelled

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
            checker = None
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
                                checker, self._frames, self._results = None, {}, {}
                            start, end, cameras = new_start, new_end, new_cameras
                            continue
                        if checker is None:
                            self.busy.emit("Preparing")
                            checker = DotChecker(session, session_path, capture_id, sync_id, start, end, cameras,
                                                 options, run_id=run_id)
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
        marked); then the missing backgrounds, each followed by its camera's picture again."""
        for label in cameras:
            if self._superseded():
                return
            self._check(checker, label, time_s, generation, wait_for_background=False)
        for label in cameras:
            if self._superseded() or not checker.needs_background(label):
                continue
            self.working.emit(label, "background", 0.0)
            self.busy.emit(f"Background of {label}")
            checker.build_background(label, lambda share, label=label: self.working.emit(label, "background", share))
            self._check(checker, label, time_s, generation)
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
        shown = QImage(np.ascontiguousarray(img).data, width, height, 3 * width, QImage.Format_BGR888)
        if width > PICTURE_WIDTH:
            shown = shown.scaledToWidth(PICTURE_WIDTH, Qt.SmoothTransformation)
        picture = {
            "label": label, "frame": frame, "time": time_s, "size": (width, height), "image": shown.copy(),
            "generation": generation, "background": has_background or not checker.config.uses_background(),
            "accepted": [(b.cx, b.cy, b.area) for b in accepted],
            "rejected": [(b.cx, b.cy, b.reason, b.value) for b in rejected]}
        self._results[label] = ((frame, self._version, picture["background"]), picture)
        self.picture.emit(picture)


# ---------------------------------------------------------------------------------------------------------
# Carrying decisions to the new run
# ---------------------------------------------------------------------------------------------------------


class CarryJob(QThread):
    """Plan what carrying a trial's decisions to a new run would store (``store=False``), or store it."""

    planned = Signal(str)
    stored = Signal(str)
    failed = Signal(str)

    def __init__(self, session_path: str, trial_id: str, from_run: str, to_run: str, store: bool) -> None:
        super().__init__()
        self._args = (session_path, trial_id, from_run, to_run, store)
        _keep_alive(self)

    def run(self) -> None:
        from posetrak.markers.carry import plan_carry, store_carry

        session_path, trial_id, from_run, to_run, store = self._args
        session = open_session(Path(session_path))
        try:
            plan, clock = plan_carry(session, trial_id, from_run, to_run)
            text = carry_text(plan, clock)
            if store:
                ranges = store_carry(session, trial_id, from_run, to_run, plan)
                edits = sum(e.kind != "split" for e in plan.edits)
                self.stored.emit(f"{text}\n\nStored {edits} edits and {len(plan.edits) - edits} splits; "
                                 f"ranges copied: {', '.join(ranges) or 'none'}.")
            else:
                self.planned.emit(text)
        except (ValueError, KeyError, sqlite3.Error) as error:
            self.failed.emit(str(error))
        finally:
            session.close()


def carry_text(plan, clock) -> str:
    """The counts of a carry plan per camera and result, the decisions lost and the tracklets that received
    several labels, as the ``markers carry`` command prints them."""
    from posetrak.markers.carry import summarise

    rows, lost, joined = summarise(plan, clock)

    def table(items: list[dict]) -> list[str]:
        keys = list(items[0])
        widths = [max(len(str(k)), *(len(str(r[k])) for r in items)) for k in keys]
        return ["  ".join(str(k).ljust(w) for k, w in zip(keys, widths)),
                *("  ".join(str(r[k]).ljust(w) for k, w in zip(keys, widths)) for r in items)]

    lines = table(rows) if len(rows) > 1 else ["No decision to carry."]
    if joined:
        lines += ["", "Joined (a new tracklet received two labels; check them):", *table(joined)]
    if lost:
        lines += ["", "Lost (fewer than half of the frames matched):", *table(lost)]
    lines.append("")
    lines.append(f"Splits of the earlier review: {plan.splits['carried']} carried, {plan.splits['apart']} on separate "
                 f"tracklets now, {plan.splits['lost']} lost. Edits that decide no frame: {plan.without_effect}.")
    return "\n".join(lines)


class CarryPanel(QGroupBox):
    """Offered after a run: carry the decisions of an earlier run of the trial to the new one, with a summary of
    what would be carried before anything is stored."""

    def __init__(self, session_path: str, trial_id: str, new_run: str, runs: list[tuple[str, str]],
                 parent: QWidget | None = None) -> None:
        super().__init__("Carry decisions", parent)
        self._args = (session_path, trial_id, new_run)
        self._job: CarryJob | None = None
        self.source = QComboBox()
        for run_id, text in runs:
            self.source.addItem(text, run_id)
        self.preview_btn = QPushButton("Show what would be carried")
        self.carry_btn = QPushButton("Carry decisions")
        self.carry_btn.setEnabled(False)
        self.preview_btn.clicked.connect(lambda: self._start(False))
        self.carry_btn.clicked.connect(lambda: self._start(True))
        self.source.currentIndexChanged.connect(lambda _i: self.carry_btn.setEnabled(False))
        self.summary = QPlainTextEdit()
        self.summary.setReadOnly(True)
        self.summary.setMaximumHeight(220)
        self.summary.setStyleSheet("font-family: Consolas, monospace;")
        row = QHBoxLayout()
        row.addWidget(QLabel("From run:"))
        row.addWidget(self.source, 1)
        row.addWidget(self.preview_btn)
        row.addWidget(self.carry_btn)
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel("Decisions are matched by position: candidates of the new run within 3 px of a "
                                "decided one, in the same camera and frame."))
        layout.addLayout(row)
        layout.addWidget(self.summary)

    def _start(self, store: bool) -> None:
        if self._job is not None and self._job.isRunning():
            return
        session_path, trial_id, new_run = self._args
        self.preview_btn.setEnabled(False)
        self.carry_btn.setEnabled(False)
        self.summary.setPlainText("Working…")
        self._job = CarryJob(session_path, trial_id, self.source.currentData(), new_run, store)
        self._job.planned.connect(self._on_planned)
        self._job.stored.connect(self._on_stored)
        self._job.failed.connect(self._on_failed)
        self._job.start()

    def _on_planned(self, text: str) -> None:
        self.summary.setPlainText(text)
        self.preview_btn.setEnabled(True)
        self.carry_btn.setEnabled(True)

    def _on_stored(self, text: str) -> None:
        self.summary.setPlainText(text)
        self.preview_btn.setEnabled(False)

    def _on_failed(self, message: str) -> None:
        self.summary.setPlainText(f"Nothing carried: {message}")
        self.preview_btn.setEnabled(True)


def runs_with_decisions(conn: sqlite3.Connection, trial_id: str, new_run: str) -> list[tuple[str, str]]:
    """Dot runs of the trial, other than *new_run*, that have review decisions: ``(run id, description)``, the run
    with most decisions first."""
    rows = conn.execute(
        "SELECT e.detection_run_id, COUNT(*) n, r.created_at, r.time_start_s, r.time_end_s FROM dot_assignment_edits e "
        "JOIN detection_runs r ON r.id = e.detection_run_id WHERE e.trial_id = ? AND e.detection_run_id != ? "
        "GROUP BY e.detection_run_id ORDER BY n DESC", (trial_id, new_run)).fetchall()
    return [(r[0], f"{r[0][:8]} — {r[1]} decisions, {r[3]:g}–{r[4]:g} s, {str(r[2])[:19]}") for r in rows]
