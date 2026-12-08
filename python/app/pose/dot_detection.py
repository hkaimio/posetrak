# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""dot_detection.py — reflective-dot detection in the application: the run, the frame check, the reason a dot is
missing, and carrying earlier decisions to the new run.

Everything that reads video or the session's candidates runs on a worker thread with its own connection. The run
is the pipeline ``detect run --type dots`` starts (:func:`posetrak.detection.dot_run.build_dot_pipeline`); a check
and a reason are the detector's own answers (:class:`posetrak.detection.dot_run.DotChecker`), so a picture here
shows what the command's ``detect check`` prints.
"""
from __future__ import annotations

import queue
import sqlite3
import threading
from pathlib import Path

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, QThread, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPen
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QGridLayout, QGroupBox, QHBoxLayout, QLabel, QPlainTextEdit, QPushButton,
    QScrollArea, QVBoxLayout, QWidget,
)

from app.setup.job_runner import BackgroundJob
from app.ui.numeric_input import DecimalSpinBox
from posetrak.db.db import open_session
from posetrak.detection.dot_run import DotChecker, build_dot_pipeline, resolve_camera

PICTURE_WIDTH = 1920                    # widest image kept for a picture; the detector reads the full frame
REJECTED_COLOURS = {"too_small": "#ff9a2e", "too_large": "#b36bff", "shape": "#ffe040", "saturation": "#ff5fd2",
                    "background": "#ff4040"}
REJECTED_WORDS = {"too_small": "under the minimum size", "too_large": "over the maximum size",
                  "shape": "not round and not a streak", "saturation": "too saturated", "background": "vetoed by the background"}
ACCEPTED_COLOUR = "#40ff80"

_LIVE: set[QThread] = set()             # threads that outlive the window that started them until they finish


def _keep_alive(thread: QThread) -> None:
    _LIVE.add(thread)
    thread.finished.connect(lambda: _LIVE.discard(thread))


def person_sequences(conn: sqlite3.Connection, capture_id: str, sync_id: str, start: float, end: float) -> list[dict]:
    """The person sequences dots can be attached to: those of the capture and synchronization whose range meets
    ``[start, end]``."""
    from posetrak.db.sync_repository import equivalent_config_ids

    same_timing = equivalent_config_ids(conn, sync_id)
    rows = conn.execute(
        "SELECT s.id, s.time_start_s, s.time_end_s, s.pose_model, p.person_name FROM pose_observation_sequences s "
        "JOIN sequence_persons p ON p.sequence_id = s.id WHERE s.shot_id = ? "
        f"AND s.sync_config_id IN ({','.join('?' * len(same_timing))}) "
        "AND s.time_start_s < ? AND s.time_end_s > ? ORDER BY p.person_name, s.time_start_s",
        (capture_id, *same_timing, end, start))
    return [{"id": r[0], "start": r[1], "end": r[2], "model": r[3], "person": r[4]} for r in rows]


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
    attached = Signal(str)                      # what became of the sequences, as sentences
    stopped = Signal(str)                       # run id of the run that was cancelled

    def __init__(self, session_path: str, capture_id: str, sync_id: str, start: float, end: float,
                 cameras: list[str], options: dict, trial_id: str | None = None,
                 sequences: list[str] | None = None, replace: bool = False) -> None:
        super().__init__()
        self._args = (session_path, capture_id, sync_id, start, end, cameras, options, trial_id)
        self._sequences, self._replace = sequences or [], replace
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
            if self._sequences:
                self.attached.emit(self._attach(session, result.detection_run_id, cameras))
        finally:
            session.close()         # before `finished`, which has the main thread read the session
        self.finished.emit(result.detection_run_id)

    def _attach(self, session: sqlite3.Connection, run_id: str, cameras: list[str]) -> str:
        from posetrak.db.sequence_dots import add_dots_to_sequence

        ids = {resolve_camera(session, label, "camera") for label in cameras}
        lines = []
        for sequence in self._sequences:
            try:
                added = add_dots_to_sequence(session, run_id, sequence, cameras=ids, replace=self._replace)
            except (ValueError, RuntimeError) as error:
                lines.append(f"Not attached to sequence {sequence[:8]}: {error}")
            else:
                lines.append(f"Attached {added.inserted} dot rows to sequence {sequence[:8]}.")
        return "\n".join(lines)


# ---------------------------------------------------------------------------------------------------------
# The check of frames and the reason a dot is missing
# ---------------------------------------------------------------------------------------------------------


class DotCheckWorker(QThread):
    """A thread that holds a :class:`DotChecker` (its connection and the cameras' backgrounds) and answers requests
    one after another: frames checked at a time, and the verdict at a point of a frame. With *run_id* the settings are
    those the finished run recorded and a verdict also says what the run has at the point."""

    picture = Signal(object)        # dict: label, frame, image (QImage), size (w, h), accepted, rejected
    verdict = Signal(object)        # the checker's result for a point, plus "lines": its sentences
    failed = Signal(str)
    busy = Signal(str)              # what the worker is doing; "" when it is idle

    def __init__(self, session_path: str, capture_id: str, sync_id: str, start: float, end: float,
                 cameras: list[str], options: dict | None = None, run_id: str | None = None) -> None:
        super().__init__()
        self._args = (session_path, capture_id, sync_id, start, end, cameras, options, run_id)
        self._requests: queue.Queue = queue.Queue()
        self._frames: dict[str, tuple[int, np.ndarray]] = {}
        _keep_alive(self)

    def check(self, time_s: float, cameras: list[str]) -> None:
        self._requests.put(("check", time_s, cameras))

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
            while (request := self._requests.get()) is not None:
                try:
                    if checker is None:
                        self.busy.emit("Preparing: the first check builds a background, which takes a while")
                        checker = DotChecker(session, session_path, capture_id, sync_id, start, end, cameras, options,
                                             run_id=run_id)
                    if request[0] == "check":
                        for label in request[2]:
                            self.busy.emit(f"Checking {label}")
                            self._check(checker, label, request[1])
                    else:
                        _, label, frame, point, time_s, radius = request
                        self.busy.emit(f"Looking at {label}")
                        if frame is None:
                            frame = checker.frame_number(label, time_s)
                        held = self._frames.get(label)
                        img = held[1] if held and held[0] == frame else None
                        result = checker.explain(label, frame, point, img, radius)
                        self.verdict.emit({**result, "lines": dot_check.verdict_lines(result)})
                except Exception as error:  # noqa: BLE001 -- reported in the window; the worker stays usable
                    self.failed.emit(str(error))
                self.busy.emit("")
        finally:
            session.close()

    def _check(self, checker: DotChecker, label: str, time_s: float) -> None:
        frame = checker.frame_number(label, time_s)
        img, accepted, rejected = checker.detect(label, frame)
        self._frames = {label: (frame, img)}            # one frame in memory: a click asks about the latest
        height, width = img.shape[:2]
        shown = QImage(np.ascontiguousarray(img).data, width, height, 3 * width, QImage.Format_BGR888)
        if width > PICTURE_WIDTH:
            shown = shown.scaledToWidth(PICTURE_WIDTH, Qt.SmoothTransformation)
        self.picture.emit({
            "label": label, "frame": frame, "time": time_s, "size": (width, height), "image": shown.copy(),
            "accepted": [(b.cx, b.cy, b.area) for b in accepted],
            "rejected": [(b.cx, b.cy, b.reason, b.value) for b in rejected]})


class DotPicture(QWidget):
    """A camera frame with the detector's candidates drawn: accepted ones as green rings, rejected blobs as rings
    coloured by the test they failed. The wheel zooms around the cursor, a drag pans, a click asks about the
    place (``clicked``, in pixels of the full frame)."""

    clicked = Signal(float, float)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.image: QImage | None = None
        self.size_px = (1, 1)
        self.accepted: list = []
        self.rejected: list = []
        self.probe: tuple[float, float] | None = None
        self.show_rejected, self.show_small = True, False     # blobs under the minimum size are the most and the least interesting
        self.view: list[float] | None = None            # centre x, centre y, source pixels across; None: whole frame
        self._press: QPointF | None = None
        self._moved = False
        self.setMinimumSize(320, 200)

    def set_result(self, image: QImage, size: tuple[int, int], accepted: list, rejected: list) -> None:
        self.image, self.size_px, self.accepted, self.rejected = image, size, accepted, rejected
        self.probe, self.view = None, None
        self.update()

    def _geometry(self) -> tuple[float, float, float]:
        """Centre x, centre y and widget pixels per source pixel of what is drawn."""
        w, h = self.size_px
        if self.view is None:
            scale = min(self.width() / w, self.height() / h)
            return w / 2, h / 2, scale
        cx, cy, across = self.view
        return cx, cy, self.width() / across

    def to_source(self, pos: QPointF) -> tuple[float, float]:
        cx, cy, scale = self._geometry()
        return cx + (pos.x() - self.width() / 2) / scale, cy + (pos.y() - self.height() / 2) / scale

    def _to_widget(self, x: float, y: float) -> QPointF:
        cx, cy, scale = self._geometry()
        return QPointF((x - cx) * scale + self.width() / 2, (y - cy) * scale + self.height() / 2)

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        p.fillRect(self.rect(), QColor("#101010"))
        if self.image is None:
            return
        w, h = self.size_px
        top_left, bottom_right = self._to_widget(0, 0), self._to_widget(w, h)
        p.drawImage(QRectF(top_left, bottom_right), self.image)
        radius = 10
        p.setBrush(Qt.NoBrush)
        for x, y, _area in self.accepted:
            p.setPen(QPen(QColor(ACCEPTED_COLOUR), 2))
            p.drawEllipse(self._to_widget(x, y), radius, radius)
        for x, y, reason, _value in self.rejected:
            if not self.show_rejected or (reason == "too_small" and not self.show_small):
                continue
            p.setPen(QPen(QColor(REJECTED_COLOURS.get(reason, "#ffffff")), 2, Qt.DashLine))
            p.drawEllipse(self._to_widget(x, y), radius, radius)
        if self.probe is not None:
            p.setPen(QPen(QColor("#40e0ff"), 2))
            pt = self._to_widget(*self.probe)
            p.drawLine(QPointF(pt.x() - 14, pt.y()), QPointF(pt.x() + 14, pt.y()))
            p.drawLine(QPointF(pt.x(), pt.y() - 14), QPointF(pt.x(), pt.y() + 14))

    def wheelEvent(self, e) -> None:
        if self.image is None:
            return
        cx, cy, scale = self._geometry()
        across = self.width() / scale
        new = min(max(across * (0.8 if e.angleDelta().y() > 0 else 1.25), 40.0), self.size_px[0])
        ux, uy = self.to_source(e.position())
        k = new / across
        self.view = [ux - (ux - cx) * k, uy - (uy - cy) * k, new]
        if new >= self.size_px[0]:
            self.view = None
        self.update()

    def mousePressEvent(self, e) -> None:
        self._press, self._moved = e.position(), False

    def mouseMoveEvent(self, e) -> None:
        if self._press is None or self.view is None or not (e.buttons() & Qt.LeftButton):
            return
        d = e.position() - self._press
        if not self._moved and d.manhattanLength() < 5:
            return
        self._moved = True
        _, _, scale = self._geometry()
        self.view[0] -= d.x() / scale
        self.view[1] -= d.y() / scale
        self._press = e.position()
        self.update()

    def mouseReleaseEvent(self, e) -> None:
        if self._press is not None and not self._moved and e.button() == Qt.LeftButton and self.image is not None:
            x, y = self.to_source(e.position())
            if 0 <= x < self.size_px[0] and 0 <= y < self.size_px[1]:
                self.probe = (x, y)
                self.update()
                self.clicked.emit(x, y)
        self._press = None


class CheckFrameDialog(QDialog):
    """The detector run on one frame per camera with the dialog's settings, nothing stored. A click on a picture asks
    why there is no dot there, or why there is one."""

    def __init__(self, session_path: str, capture_id: str, sync_id: str, start: float, end: float,
                 cameras: list[str], options: dict, time_s: float, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Check frame")
        self.resize(1300, 900)
        self._cameras = cameras
        self.worker = DotCheckWorker(session_path, capture_id, sync_id, start, end, cameras, options)
        self.worker.picture.connect(self._on_picture)
        self.worker.verdict.connect(self._on_verdict)
        self.worker.failed.connect(self._on_failed)
        self.worker.busy.connect(self._on_busy)
        self.worker.start()
        self._time = DecimalSpinBox()
        self._time.setDecimals(3)
        self._time.setRange(0.0, 100_000.0)
        self._time.setSuffix(" s")
        self._time.setValue(min(max(time_s, start), end))
        self._time.setToolTip("Shared time of the frame; every camera shows its frame at this time.")
        self._rejected_box = QCheckBox("show rejected blobs")
        self._rejected_box.setChecked(True)
        self._small_box = QCheckBox("also those under the minimum size")
        self._rejected_box.toggled.connect(self._redraw)
        self._small_box.toggled.connect(self._redraw)
        self._check = QPushButton("Check")
        self._check.clicked.connect(self._on_check)
        self._status = QLabel("")
        top = QHBoxLayout()
        for w in (QLabel("Time:"), self._time, self._check, self._rejected_box, self._small_box, self._status):
            top.addWidget(w)
        top.addStretch()
        legend = QLabel("Solid green: accepted candidates. Dashed: rejected blobs — " + ", ".join(
            f'<span style="color:{REJECTED_COLOURS[k]}">{REJECTED_WORDS[k]}</span>' for k in REJECTED_COLOURS)
            + ". Click a picture to ask why there is, or is not, a dot there; wheel zooms, drag pans.")
        legend.setWordWrap(True)
        self._pictures: dict[str, DotPicture] = {}
        self._captions: dict[str, QLabel] = {}
        self._frames: dict[str, int] = {}
        grid = QGridLayout()
        for i, label in enumerate(cameras):
            box = QVBoxLayout()
            caption = QLabel(label)
            picture = DotPicture()
            picture.clicked.connect(lambda x, y, label=label: self._ask(label, x, y))
            box.addWidget(caption)
            box.addWidget(picture, 1)
            holder = QWidget()
            holder.setLayout(box)
            grid.addWidget(holder, i // 2, i % 2)
            self._pictures[label], self._captions[label] = picture, caption
        inner = QWidget()
        inner.setLayout(grid)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(inner)
        self._answer = QPlainTextEdit()
        self._answer.setReadOnly(True)
        self._answer.setMaximumHeight(150)
        self._answer.setPlaceholderText("The answer to a click appears here.")
        layout = QVBoxLayout(self)
        layout.addLayout(top)
        layout.addWidget(legend)
        layout.addWidget(scroll, 1)
        layout.addWidget(self._answer)
        self._on_check()

    def _redraw(self) -> None:
        for picture in self._pictures.values():
            picture.show_rejected, picture.show_small = self._rejected_box.isChecked(), self._small_box.isChecked()
            picture.update()

    def _on_check(self) -> None:
        self._check.setEnabled(False)
        self.worker.check(self._time.value(), self._cameras)

    def _on_picture(self, result: dict) -> None:
        label = result["label"]
        self._pictures[label].set_result(result["image"], result["size"], result["accepted"], result["rejected"])
        self._frames[label] = result["frame"]
        rejected: dict[str, int] = {}
        for _x, _y, reason, _v in result["rejected"]:
            rejected[reason] = rejected.get(reason, 0) + 1
        self._captions[label].setText(
            f"<b>{label}</b> — {result['time']:.3f} s, frame {result['frame']}: {len(result['accepted'])} candidates; "
            f"rejected {sum(rejected.values())}" + "".join(f", {REJECTED_WORDS[k]} {n}" for k, n in sorted(rejected.items())))

    def _ask(self, label: str, x: float, y: float) -> None:
        if label in self._frames:
            self.worker.why(label, self._frames[label], (x, y))

    def _on_verdict(self, result: dict) -> None:
        self._answer.appendPlainText("\n".join(result["lines"]) + "\n")

    def _on_failed(self, message: str) -> None:
        self._answer.appendPlainText(f"Error: {message}\n")
        self._check.setEnabled(True)

    def _on_busy(self, text: str) -> None:
        self._status.setText(text)
        if not text:
            self._check.setEnabled(True)

    def done(self, result: int) -> None:
        self.worker.stop()
        super().done(result)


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
