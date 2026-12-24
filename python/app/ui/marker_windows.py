# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""marker_windows.py — the calibrate and the mask-from-pose tool windows.

Both are windows on the shared shell (:class:`app.ui.tool_shell.ToolWindow`) and call the library functions of their
commands (``calibrate_set``, ``seg_from_pose``) on a worker thread with a connection of its own, so a set made
here is the set the command makes from the same inputs. Each run the job reads is chosen from the range by how much
of it the run covers (:mod:`posetrak.markers.coverage`); the user sees names, never ids.
"""
from __future__ import annotations

import sqlite3
from datetime import datetime
from pathlib import Path

from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtGui import QColor, QGuiApplication, QIcon, QPainter, QPixmap
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDoubleSpinBox, QGridLayout, QHBoxLayout, QLabel, QLineEdit, QMenu, QPushButton,
    QMessageBox, QSizePolicy, QToolButton, QWidget,
)

from app.fine_timing import FineTiming, SkipButton
from app.ui.tool_frames import ToolFrames
from app.ui.tool_shell import BAND_COLOURS, ERROR_COLOUR, Band, ElidedLabel, ToolWindow
from posetrak.db.run_names import CALIBRATION_POSE_VERSION
from posetrak.markers import coverage
from posetrak.markers.calibrate import Cancelled, windows
from posetrak.markers.coverage import Candidate

NONE_TEXT = "none"
WINDOW_S, STRIDE_S = 6.0, 3.0      # the window and stride calibrate_set uses by default


# --- what the capture offers ------------------------------------------------------------------

_NAME_ROLE = Qt.ItemDataRole.UserRole + 1     # a subject's name in the subject list, whose text may add a reason


def subjects_of(conn: sqlite3.Connection, capture_id: str) -> list[tuple[str, str, str]]:
    """(id, name, kind) of the capture's persons and objects."""
    return [(r[0], r[1], r[2]) for r in conn.execute(
        "SELECT id, name, kind FROM capture_subjects WHERE capture_id=? AND deleted=0 ORDER BY kind, label", (capture_id,))]


def session_path_of(conn: sqlite3.Connection) -> Path | None:
    """The file of the main database of *conn*, or None for an in-memory one."""
    row = conn.execute("PRAGMA database_list").fetchone()
    return Path(row[2]) if row and row[2] else None


def sequence_context(conn: sqlite3.Connection, sequence_id: str) -> tuple[str, str | None, str | None] | None:
    """(capture id, subject id, trial id) of a pose-observation sequence."""
    from posetrak.db.manage_subject import subject_id_for_sequence

    row = conn.execute("SELECT dr.shot_id FROM pose_observation_sequences s JOIN detection_runs dr"
                       " ON dr.id=s.detection_run_id WHERE s.id=?", (sequence_id,)).fetchone()
    if row is None:
        return None
    trial = conn.execute("SELECT trial_id FROM tracking_runs WHERE observation_sequence_id=? AND trial_id IS NOT NULL"
                         " ORDER BY posetrak_version IS ?, ran_at DESC LIMIT 1",
                         (sequence_id, CALIBRATION_POSE_VERSION)).fetchone()
    return row[0], subject_id_for_sequence(conn, sequence_id), trial[0] if trial else None


def day(created: str) -> str:
    """``4 Dec`` for an ISO time; empty for none."""
    try:
        d = datetime.fromisoformat(created.replace("Z", "+00:00"))
    except ValueError:
        return ""
    return f"{d.day} {d:%b}"


def extent(spans) -> str:
    """``252.9–305.9 s`` of the whole stretch the spans lie in; ``no data`` for none."""
    return f"{spans[0][0]:g}–{spans[-1][1]:g} s" if spans else "no data"


# --- the worker -------------------------------------------------------------------------------

class JobThread(QThread):
    """Runs ``job(conn, progress, cancelled)`` on a connection of its own to the session."""

    progress = Signal(int, int)
    done = Signal(object)              # the job's result
    failed = Signal(str)
    cancelled_ = Signal()

    def __init__(self, session_path: Path, job, parent=None) -> None:
        super().__init__(parent)
        self.session_path, self.job, self._stop = session_path, job, False

    def cancel(self) -> None:
        self._stop = True

    @property
    def cancelling(self) -> bool:
        """Whether the job was told to stop."""
        return self._stop

    def run(self) -> None:
        from posetrak.db.db import open_session
        try:
            conn = open_session(self.session_path)
            conn.row_factory = sqlite3.Row
            try:
                result = self.job(conn, self.progress.emit, lambda: self._stop)
            finally:
                conn.close()
        except (Cancelled, InterruptedError):
            self.cancelled_.emit()
        except Exception as error:         # shown in the window
            self.failed.emit(str(error) or type(error).__name__)
        else:
            self.done.emit(result)


# --- one line of a window: the run it uses ----------------------------------------------------

def _bar(fraction: float) -> QIcon:
    """A thin coverage bar as an icon for a menu entry."""
    pix = QPixmap(60, 8)
    pix.fill(QColor("#d8d8d8"))
    p = QPainter(pix)
    p.fillRect(0, 0, round(60 * min(max(fraction, 0.0), 1.0)), 8, QColor("#40b070"))
    p.end()
    return QIcon(pix)


class RunLine(QWidget):
    """The run a window uses for one input: its name, extent and date, and [change] where there is a choice.

    The id is in the tooltip and "Copy id" in the context menu, not in the text.
    """

    changed = Signal()

    def __init__(self, none_text: str | None = None) -> None:
        super().__init__()
        self._none_text = none_text
        self.candidates: list[Candidate] = []
        self.current: Candidate | None = None
        self.range = (0.0, 1.0)
        self.label = ElidedLabel()
        self.button = QToolButton()
        self.button.setText("change")
        self.button.clicked.connect(self._pick)
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(self.label, 1)
        row.addWidget(self.button)
        self.setContextMenuPolicy(Qt.CustomContextMenu)
        self.customContextMenuRequested.connect(self._context)

    @property
    def value(self) -> str | None:
        return self.current.id if self.current else None

    def set_candidates(self, candidates: list[Candidate], t0: float, t1: float, keep: str | None = None,
                       prefer: str | None = None, only_covering: bool = False) -> None:
        """Offer *candidates* for the range. The line keeps the run *keep* if it is there (a choice made by hand),
        else *prefer*, else the one covering most of the range. With *only_covering* a run that does not cover the
        whole range is not taken on its own (the line then says *none*)."""
        self.candidates, self.range = candidates, (t0, t1)
        ranked = coverage.choose(candidates, t0, t1)
        by_id = {c.id: c for c in candidates}
        chosen = by_id.get(keep) or by_id.get(prefer) or (ranked[0] if ranked else None)
        if keep == "" and self._none_text:        # the user chose "none"
            chosen = None
        elif chosen is not None and only_covering and chosen.id not in (keep, prefer) \
                and not coverage.covers(chosen.spans, t0, t1):
            chosen = None
        self.current = chosen
        self._show()

    def _show(self) -> None:
        c = self.current
        if c is None:
            self.label.setText(self._none_text or "none")
            self.label.setToolTip("")
        else:
            self.label.setText(f"{c.name} · {extent(c.spans)} · {day(c.created)}".rstrip(" ·"))
            self.label.setToolTip(f"{self.label.text()}\nRun id: {c.id}")
        self.button.setVisible(len(self.candidates) > (1 if self._none_text is None else 0))   # else nothing to change to

    def _pick(self) -> None:
        menu = QMenu(self)
        t0, t1 = self.range
        entries = [(None, f"{self._none_text}", 0.0, "")] if self._none_text else []
        entries += [(c, f"{c.name}", coverage.share(c.spans, t0, t1), day(c.created))
                    for c in coverage.choose(self.candidates, t0, t1)]
        for c, name, share, date in entries:
            action = menu.addAction(_bar(share), f"{name}   {date}".rstrip())
            action.setToolTip(f"Run id: {c.id}" if c else "")
            action.triggered.connect(lambda _=False, c=c: self._choose(c))
        menu.exec(self.button.mapToGlobal(self.button.rect().bottomLeft()))

    def _choose(self, candidate: Candidate | None) -> None:
        self.current = candidate
        self._show()
        self.changed.emit()

    def _context(self, pos) -> None:
        if self.current is None:
            return
        menu = QMenu(self)
        menu.addAction("Copy id").triggered.connect(lambda: QGuiApplication.clipboard().setText(self.current.id))
        menu.exec(self.mapToGlobal(pos))


# --- the base of both windows -----------------------------------------------------------------

class _JobWindow(ToolWindow):
    """A shell window for a job: settings, the cameras at the playhead, the time strip with the Range choice and
    the bands, a status line, Run and Stop."""

    job_finished = Signal(object)

    def __init__(self, title: str, conn: sqlite3.Connection, session_path: Path, capture_id: str,
                 trial_id: str | None, parent: QWidget | None) -> None:
        super().__init__(title, parent)
        self.setAttribute(Qt.WA_DeleteOnClose)
        self._conn, self._session_path, self._capture_id, self._trial_id = conn, session_path, capture_id, trial_id
        self.legend.hide()                       # there is nothing drawn over the pictures
        self.stage.circle = False
        self.why.setStyleSheet(f"color: {ERROR_COLOUR};")
        self.fine_timing = FineTiming()
        self.fine_timing.waiting.connect(self._show_fine_timing)
        self.use_button = QPushButton()
        self.use_button.hide()
        self.use_button.clicked.connect(self._use_covered)
        self.run_bar.layout().insertWidget(1, self.use_button)
        self.run_bar.layout().insertWidget(1, SkipButton(self.fine_timing, "Go on with quick timing"))
        self.thread_: JobThread | None = None
        self._covered: tuple[float, float] | None = None
        self._trial_entries: list[tuple[str, tuple[float, float], bool]] = []
        self.frames = ToolFrames(session_path, capture_id, self)        # the pictures: the dot view's frame service
        self.frames.picture.connect(self._on_picture)
        self.frames.failed.connect(self._on_frame_failed)
        self._cameras_shown: list[str] = []
        self._trial_sync = self._timing_of(trial_id)
        labels = self._camera_labels()
        self.fps = {r[0]: r[1] or 30.0 for r in conn.execute(
            "SELECT COALESCE(ci.label, cv.id), cv.actual_fps FROM capture_videos cv LEFT JOIN camera_instances ci"
            " ON ci.id=cv.camera_instance_id WHERE cv.shot_id=?", (capture_id,))}
        self.set_cameras(labels)
        self.run_requested.connect(self._run_or_stop)
        self.time.range_changed.connect(self._range_changed)
        self.time.playhead_moved.connect(lambda _t: self._ask_frame())
        self.stage.focus_changed.connect(lambda _n: self._ask_frame())

    # to fill in
    def refresh(self) -> None:
        raise NotImplementedError

    def job(self):
        """(callable(conn, progress, cancelled), why not)."""
        raise NotImplementedError

    def finished_ok(self, result) -> None:
        raise NotImplementedError

    # --- helpers
    def _show_fine_timing(self, text: str, _share: float) -> None:
        if self.thread_ is not None and not self.thread_.cancelling:
            self.set_status(text)

    def _timing_of(self, trial_id: str | None) -> str | None:
        """The resolved timing of a trial, None where it has none or the choice is open."""
        if not trial_id:
            return None
        from posetrak.db.sync_repository import resolve_config_id
        from posetrak.db.trial_sync import TimingChoiceRequired, trial_timing
        try:
            config = trial_timing(self._conn, trial_id)
        except TimingChoiceRequired:
            return None
        return resolve_config_id(self._conn, config) if config else None

    def _camera_labels(self) -> list[str]:
        return [r[0] for r in self._conn.execute(
            "SELECT COALESCE(ci.label, cv.id) FROM capture_videos cv LEFT JOIN camera_instances ci"
            " ON ci.id=cv.camera_instance_id WHERE cv.shot_id=? ORDER BY 1", (self._capture_id,))]

    def capture_end(self) -> float:
        rows = self._conn.execute("SELECT last_video_frame, actual_fps FROM capture_videos WHERE shot_id=?",
                                  (self._capture_id,)).fetchall()
        return max(((r[0] or 0) / (r[1] or 30.0) for r in rows), default=0.0)

    def open_range(self, time_range: tuple[float, float] | None) -> None:
        """Show the window on *time_range*, else on the trial it was opened from (clipped to what the chosen runs
        cover), else on the whole capture."""
        trial = self._conn.execute("SELECT time_start_s, time_end_s FROM trials WHERE id=?",
                                   (self._trial_id,)).fetchone() if self._trial_id else None
        end = max(self.capture_end(), trial[1] if trial else 0.0, time_range[1] if time_range else 0.0)
        t0, t1 = time_range or (tuple(trial) if trial else (0.0, end))
        self.open_with(t0, t1, t0, None, (0.0, end))
        self.refresh()
        if time_range is None and self._trial_id:
            self.pick_trial(self._trial_id)

    def set_bands(self, bands: list[tuple]) -> None:
        """Bands as (name, spans) or (name, spans, the spans of the other runs, drawn faintly)."""
        self.time.set_bands([Band(b[0], b[1], BAND_COLOURS.get(b[0].split()[0], "#5090d0"),
                                  coverage.merge(b[2]) if len(b) > 2 else []) for b in bands])

    def show_trials(self, needs_for) -> None:
        """The Range choice: each trial of the capture, clipped to where the runs the window would use for it have
        data. *needs_for(start, end)* gives those as a list of (what, spans). The clipping is said in the item; a trial
        with none of it covered is listed but cannot be chosen."""
        rows = self._conn.execute("SELECT id, name, time_start_s, time_end_s FROM trials WHERE capture_id=?"
                                  " ORDER BY time_start_s", (self._capture_id,)).fetchall()
        tol = coverage.TOLERANCE_S
        self._trial_entries, marks = [], []
        for r in rows:
            a, b = r["time_start_s"], r["time_end_s"]
            if a is None or b is None:
                continue
            needs = needs_for(a, b)
            name, rng, enabled = f"{r['name'] or 'trial'} {a:g}–{b:g} s", (a, b), True
            marks.append((r["name"] or "trial", a, b))
            if needs:
                both = needs[0][1]
                for _what, spans in needs[1:]:
                    both = _intersect(both, spans)
                part = coverage.covered_part(both, a, b, minimum_s=0.0)
                parts = [(what, coverage.covered_part(spans, a, b, minimum_s=0.0)) for what, spans in needs]
                if part is None:
                    missing = [what for what, p in parts if p is None]
                    name = f"{name} ({'no ' + ' or '.join(missing) + ' data' if missing else 'no overlap'})"
                    enabled = False
                elif part[0] - a > tol or b - part[1] > tol:
                    limits = [what for what, p in parts if p is None or p[0] - a > tol or b - p[1] > tol]
                    start, end = (part[0] if part[0] - a > tol else a), (part[1] if b - part[1] > tol else b)
                    name, rng = f"{name} ({' and '.join(limits)} cover only {start:g}–{end:g} s)", (start, end)
            self._trial_entries.append((r["id"], name, rng, enabled))
        self.time.set_marks(marks)
        self.time.set_choices([(n, rng, ok) for _i, n, rng, ok in self._trial_entries])

    def pick_trial(self, trial_id: str) -> None:
        """Put the range on a trial (as the Range choice lists it)."""
        for tid, _name, rng, ok in self._trial_entries:
            if tid == trial_id and ok:
                if max(abs(rng[0] - self.time.range[0]), abs(rng[1] - self.time.range[1])) > 5e-4:
                    self.time.set_range(*rng, emit=True)
                self._show_frame_at(rng[0])

    # --- the pictures
    def use_frames(self, sync_id: str | None, cameras: list[str]) -> None:
        """Show the cameras of the timing *sync_id* at the playhead (the trial's timing where the runs name none)."""
        self.frames.use(sync_id or self._trial_sync)
        self._cameras_shown = list(cameras)
        self._ask_frame()

    def _ask_frame(self) -> None:
        cameras = [n for n in self._cameras_shown if n in self.stage.views]
        for name in cameras:
            if self.stage.views[name].image is None:
                self.stage.views[name].set_busy("Loading frame…")
        self.frames.show(self.time.playhead, sorted(cameras, key=lambda c: c != self.stage.focus))

    def _on_picture(self, label: str, _frame: int, image) -> None:
        view = self.stage.views.get(label)
        if view is None:
            return
        view.set_busy("")
        self.stage.set_image(label, image, False)
        self.why.setText("")

    def _on_frame_failed(self, label: str, message: str) -> None:
        self.why.setText(message.splitlines()[0][:120] if message else "")
        for name in [label] if label else list(self.stage.views):
            if name in self.stage.views:
                self.stage.views[name].set_busy("")

    def _range_changed(self, t0: float, t1: float) -> None:
        if not t0 <= self.time.playhead <= t1:         # the picture shows a frame of the range
            self._show_frame_at(t0)
        self.refresh()

    def block(self, text: str, covered: tuple[float, float] | None = None) -> None:
        """Stop Run with one line saying why, and a button for the covered part where there is one."""
        self.set_status(text, error=True)
        self.run_button.setEnabled(False)
        self._covered = covered
        self.use_button.setVisible(covered is not None)
        if covered:
            self.use_button.setText(f"Use {covered[0]:g}–{covered[1]:g} s")

    def allow(self, text: str = "Ready") -> None:
        """Let Run start."""
        self.set_status(text)
        self.run_button.setEnabled(True)
        self.use_button.hide()
        self._covered = None

    def _use_covered(self) -> None:
        if self._covered:
            self.time.set_range(*self._covered, emit=True)

    # --- the run
    def running(self) -> bool:
        return self.thread_ is not None and self.thread_.isRunning()

    def _run_or_stop(self) -> None:
        if self.running():
            self.thread_.cancel()
            self.run_button.setEnabled(False)
            self.set_status("Stopping after this window…")
            return
        job, why = self.job()
        if job is None:
            self.set_status(why, error=True)
            return
        self.side.setEnabled(False)
        self.use_button.hide()
        self.run_button.setText("Stop")
        self.set_status("")
        self.progress.start()
        t = self.thread_ = JobThread(self._session_path, job, self)
        t.progress.connect(self._progress)
        t.done.connect(self._done)
        t.failed.connect(lambda text: self._ended(f"Failed: {text}"))
        t.cancelled_.connect(lambda: self._ended("Stopped; nothing was stored"))
        t.start()

    def _progress(self, done: int, total: int) -> None:
        self.progress.set_done(done / max(total, 1))
        if done >= total:
            self.set_status("Finishing…")

    def _after(self) -> None:
        self.progress.stop()
        self.side.setEnabled(True)
        self.run_button.setText("Run")
        self.run_button.setEnabled(True)

    def _ended(self, text: str) -> None:
        self._after()
        self.set_status(text, error=text.startswith("Failed"))
        self.refresh_after_stop()

    def refresh_after_stop(self) -> None:
        """Say again what blocks Run, if anything, after a stopped or failed job without losing its message."""
        text, error = self.status.text(), self.status.error
        self.refresh()
        if self.run_button.isEnabled():
            self.set_status(text, error)

    def _done(self, result) -> None:
        self._after()
        self.finished_ok(result)
        self.job_finished.emit(result)

    def wait(self) -> None:
        """Wait for the worker (for tests and for closing)."""
        if self.thread_ is not None:
            self.thread_.wait()

    def closeEvent(self, event) -> None:
        self.frames.close()
        if self.running():
            self.thread_.cancel()
            self.thread_.wait()
        super().closeEvent(event)


def _others(candidates: list[Candidate], chosen: Candidate | None) -> list[tuple[float, float]]:
    """The spans of the runs other than *chosen*, drawn faintly under its band."""
    return [sp for c in candidates if chosen is None or c.id != chosen.id for sp in c.spans]


def _intersect(a, b) -> list[tuple[float, float]]:
    out, i, j = [], 0, 0
    a, b = coverage.merge(a), coverage.merge(b)
    while i < len(a) and j < len(b):
        lo, hi = max(a[i][0], b[j][0]), min(a[i][1], b[j][1])
        if hi > lo:
            out.append((lo, hi))
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return out


def availability(what: list[str], partial: bool = False, subject: str = "") -> str:
    """The red line for data that does not cover the range: ``Dots and pose data are not available for the selected
    time range.``, or with *partial* ``... cover only part of ...``. *what* names only what is missing; *subject*
    adds whose data it is where several are asked for."""
    names = " and ".join(what)
    text = f"{names[0].upper()}{names[1:]} data" + (f" of {subject}" if subject else "")
    many = len(what) > 1
    if partial:
        return f"{text} {'cover' if many else 'covers'} only part of the selected time range."
    return f"{text} {'are' if many else 'is'} not available for the selected time range."


def _others(candidates: list[Candidate], chosen: Candidate | None) -> list[tuple[float, float]]:
    """The spans of the runs other than *chosen*, drawn faintly under its band."""
    return [sp for c in candidates if chosen is None or c.id != chosen.id for sp in c.spans]


def _intersect(a, b) -> list[tuple[float, float]]:
    out, i, j = [], 0, 0
    a, b = coverage.merge(a), coverage.merge(b)
    while i < len(a) and j < len(b):
        lo, hi = max(a[i][0], b[j][0]), min(a[i][1], b[j][1])
        if hi > lo:
            out.append((lo, hi))
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return out


# --- calibrate --------------------------------------------------------------------------------

class CalibrateWindow(_JobWindow):
    """Calibrate a subject's marker placements over a range and store them as a new placement set.

    *subject_id*, *dot_run* and *time_range* preselect what the caller knows; *trial_id* narrows the runs to those
    on the trial's timing.
    """

    def __init__(self, conn, session_path, capture_id, *, subject_id=None, dot_run=None, time_range=None,
                 trial_id=None, parent=None):
        super().__init__("Calibrate markers", conn, session_path, capture_id, trial_id, parent)
        self._manual: dict[str, str | None] = {}
        self._prefer_dots = dot_run
        self.set_id: str | None = None
        self.not_placed: list[str] = []
        self.placements_window = None
        self.subject_box, self.based_box = QComboBox(), QComboBox()
        persons, tracked = [], set()
        for sid, name, kind in subjects_of(conn, capture_id):
            posed = bool(coverage.pose_candidates(conn, capture_id, sid))
            self.subject_box.addItem(name if posed else f"{name} (no pose data: track {name} first)", sid)
            self.subject_box.setItemData(self.subject_box.count() - 1, name, _NAME_ROLE)
            persons += [sid] if kind == "person" else []
            tracked |= {sid} if posed else set()
        if subject_id is None:      # the first tracked person, else the first one; an object only when asked for
            subject_id = next((sid for sid in persons if sid in tracked), persons[0] if persons else None)
        self.subject_box.setCurrentIndex(self.subject_box.findData(subject_id) if subject_id is not None else -1)
        self.parts_holder, self.parts_row = QWidget(), QHBoxLayout()
        self.parts_row.setContentsMargins(0, 0, 0, 0)
        self.parts_holder.setLayout(self.parts_row)
        self.parts: list[QCheckBox] = []
        self.dots_line, self.pose_line, self.mask_line = RunLine(), RunLine(), RunLine(NONE_TEXT)
        self.locked_box = QCheckBox("Refit locked slots")
        self.name_edit = QLineEdit()
        self.name_edit.setToolTip("The name of the new placement set; empty takes the one shown.")
        for box in (self.subject_box, self.based_box):      # as wide as the column, like the other fields
            box.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
            box.setMinimumContentsLength(10)
            box.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.add_group("What to calibrate")
        for label, w in (("Subject", self.subject_box), ("Parts", self.parts_holder), ("Based on", self.based_box)):
            self.settings.addRow(label, w)
        self.add_group("Calibrate from")
        for label, w in (("Dots", self.dots_line), ("Pose", self.pose_line), ("Mask", self.mask_line)):
            self.settings.addRow(label, w)
        self.add_group("Output")
        for label, w in (("Name", self.name_edit), ("", self.locked_box)):
            self.settings.addRow(label, w)
        self.subject_box.currentIndexChanged.connect(self._subject_changed)
        self.name_edit.textChanged.connect(lambda _t: self.refresh())
        self.locked_box.toggled.connect(lambda _c: self.refresh())
        for key, line in (("dots", self.dots_line), ("pose", self.pose_line), ("mask", self.mask_line)):
            line.changed.connect(lambda key=key, line=line: self._chosen_by_hand(key, line))
        self._load_subject()
        self.open_range(time_range)

    # --- what the subject offers
    def _subject(self) -> str | None:
        return self.subject_box.currentData()

    def _subject_name(self) -> str:
        """The chosen subject's name, without the reason the list gives for one that cannot be calibrated."""
        return self.subject_box.currentData(_NAME_ROLE) or ""

    def _subject_changed(self) -> None:
        self._manual.clear()
        self._prefer_dots = None
        self._load_subject()
        self.refresh()

    def _chosen_by_hand(self, key: str, line: RunLine) -> None:
        self._manual[key] = line.value if line.value is not None or key != "mask" else ""
        self.refresh()

    def _load_subject(self) -> None:
        """Read what the subject's runs and sets are; everything that does not depend on the range."""
        sid, conn = self._subject(), self._conn
        timing = None
        if self._trial_id:
            from posetrak.db.trial_sync import TimingChoiceRequired, trial_timing
            try:
                timing = trial_timing(conn, self._trial_id)
            except TimingChoiceRequired:
                timing = None
        self._dots = coverage.dot_candidates(conn, self._capture_id, timing)
        self._pose_all = coverage.pose_candidates(conn, self._capture_id, sid) if sid else []
        self._masks = coverage.mask_candidates(conn, self._capture_id, sid) if sid else []
        self.based_box.clear()
        self.based_box.addItem("model only", None)
        for set_id, name in coverage.set_names(conn, sid) if sid else []:
            self.based_box.addItem(name, set_id)
        subject = self._subject_name() or "subject"
        taken = {r[0] for r in conn.execute("SELECT name FROM marker_placement_sets WHERE subject_id=?", (sid,))}
        n = 1
        while f"{subject} placements {n}" in taken:
            n += 1
        self.name_edit.setPlaceholderText(f"{subject} placements {n}")
        self.setWindowTitle(f"Calibrate markers · {subject}")

    def _poses_on(self, sync: str | None) -> list[Candidate]:
        """The pose runs on the given timing or on none; all of them without a timing."""
        from posetrak.db.sync_repository import same_timing
        return [c for c in self._pose_all if None in (sync, c.sync_id) or same_timing(self._conn, sync, c.sync_id)]

    def _choose_runs(self) -> None:
        t0, t1 = self.time.range
        self.dots_line.set_candidates(self._dots, t0, t1, self._manual.get("dots"), self._prefer_dots)
        sync = self.dots_line.current.sync_id if self.dots_line.current else None
        poses = self._poses_on(sync)
        self.pose_line.set_candidates(poses, t0, t1, self._manual.get("pose"))
        self.mask_line.set_candidates(self._masks, t0, t1, self._manual.get("mask"), only_covering=True)
        self._fill_parts()

    def _needs(self, a: float, b: float) -> list[tuple[str, list]]:
        """The runs of a trial [a, b]: the ones chosen by hand, else those covering most of it."""
        def pick(key: str, candidates: list[Candidate]) -> Candidate | None:
            by_id = {c.id: c for c in candidates}
            return by_id.get(self._manual.get(key)) or next(iter(coverage.choose(candidates, a, b)), None)

        dots = pick("dots", self._dots)
        sync = dots.sync_id if dots else None
        pose = pick("pose", self._poses_on(sync))
        return [("dots", dots.spans if dots else []), ("pose", pose.spans if pose else [])]

    def _fill_parts(self) -> None:
        """The parts of the subject's model: the catalog modules that fit the skeleton of the chosen pose run."""
        pose = self.pose_line.current
        names = coverage.fitting_modules(self._conn, pose.extra.get("skeleton_id") if pose else None)
        if [c.property("module") for c in self.parts] == names:
            return
        ticked = {c.property("module") for c in self.parts if c.isChecked()}
        while self.parts_row.count():
            w = self.parts_row.takeAt(0).widget()
            if w:
                w.deleteLater()
        self.parts = []
        if len(names) == 1:
            label = QLabel(names[0])
            label.setProperty("module", names[0])
            self.parts_row.addWidget(label)
        for name in names:
            box = QCheckBox(name)
            box.setProperty("module", name)
            box.setChecked(not ticked or name in ticked)
            box.toggled.connect(lambda _c: self.refresh())
            self.parts.append(box)
            if len(names) > 1:
                self.parts_row.addWidget(box)
        self.parts_row.addStretch(1)
        self.parts_holder.update()

    def chosen_modules(self) -> list[str]:
        return [c.property("module") for c in self.parts if c.isChecked() or len(self.parts) == 1]

    # --- what blocks Run
    def refresh(self) -> None:
        if self.running():
            return
        self._choose_runs()
        t0, t1 = self.time.range
        dots, pose, mask = self.dots_line.current, self.pose_line.current, self.mask_line.current
        bands = [("dots", dots.spans if dots else [], _others(self._dots, dots)),
                 ("pose", pose.spans if pose else [], _others(self._pose_all, pose))]
        if mask is not None:
            bands.append(("mask", mask.spans))
        self.set_bands(bands)
        self.show_trials(self._needs)
        self.use_frames((dots.sync_id if dots else None) or (pose.sync_id if pose else None), self._camera_labels())
        name = self._subject_name()
        if self._subject() is None:
            return self.block("Choose the person or object to calibrate." if self.subject_box.count()
                              else "This capture has no person or object to calibrate.")
        if not t1 > t0:
            return self.block("The range ends before it starts. Drag its handles or type the times.")
        if dots is None:
            return self.block("This capture has no dots data. Detect dots first (Detect dots window).")
        if pose is None:
            return self.block(f"{name} has no pose data. Track {name} first.")
        if not self.parts:
            return self.block(f"{name} has no marker parts to calibrate.")
        if not self.chosen_modules():
            return self.block("No marker part is selected.")
        uses = [(what, run.spans) for what, run in (("dots", dots), ("pose", pose))]
        none = [what for what, spans in uses if coverage.covered_part(spans, t0, t1, minimum_s=0.0) is None]
        if none:
            return self.block(availability(none))
        part = [what for what, spans in uses if not coverage.covers(spans, t0, t1)]
        if part:
            return self.block(availability(part, partial=True),
                              coverage.covered_part(_intersect(dots.spans, pose.spans), t0, t1))
        self.allow()

    def _set_name(self) -> str:
        return self.name_edit.text().strip() or self.name_edit.placeholderText()

    # --- the run
    def job(self):
        from posetrak.markers.calibrate import calibrate_set
        from posetrak.markers.catalog import catalog_module

        modules = self.chosen_modules()
        t0, t1 = self.time.range
        args = dict(subject=self._subject(), dot=self.dots_line.value, pose=self.pose_line.value,
                    seg=self.mask_line.value, parent=self.based_box.currentData(),
                    include=self.locked_box.isChecked(),
                    name=self.name_edit.text().strip() or self.name_edit.placeholderText())

        def run(conn, progress, cancelled):
            self.fine_timing.of_dots(conn, args["dot"], t0, t1, cancelled)
            set_id, report = calibrate_set(conn, args["subject"], args["dot"], args["pose"], t0, t1,
                                      [catalog_module(m) for m in modules], seg_run=args["seg"],
                                      parent_set=args["parent"], include_locked=args["include"], name=args["name"],
                                      progress=progress, cancelled=cancelled)
            self.not_placed = [row["slot"] for row in report if row["note"].startswith("not placed")]
            return set_id
        return run, ""

    def finished_ok(self, set_id: str) -> None:
        """Ask whether the new set's skeleton becomes the subject's default, then show the set on the placements
        screen, which replaces this window."""
        from app.ui.placements_window import open_placements
        from posetrak.markers import placements

        self.set_id = set_id
        name = self._subject_name()
        used, failed = "not used: the set has no usable slot, so no skeleton", True
        if placements.load_set(self._conn, set_id)[0].skeleton_id is not None:
            used, failed = f"{name}'s default skeleton is unchanged", False
            if QMessageBox.question(
                    self, "Calibrate markers", f"Use this skeleton as the default for {name} in this capture?",
                    QMessageBox.Yes | QMessageBox.No, QMessageBox.Yes) == QMessageBox.Yes:
                placements.use_set(self._conn, set_id)
                used = f"now {name}'s default skeleton; Run tracker preselects it"
        parent = self.parentWidget() and self.parentWidget().window()      # the panel may go, the screen stays
        screen = self.placements_window = open_placements(self._conn, self._capture_id, parent, set_id=set_id)
        lost = f" · not placed, the pose run lost their bone: {', '.join(self.not_placed)}" if self.not_placed else ""
        screen.set_status(f"Saved as {screen.set_box.currentText()} · {used}{lost}", error=failed)
        self.close()


# --- mask from pose ---------------------------------------------------------------------------

class MaskWindow(_JobWindow):
    """Make a mask run from the tracked poses of one or more subjects (``seg from-pose``)."""

    def __init__(self, conn, session_path, capture_id, *, subject_id=None, time_range=None, trial_id=None,
                 pose_run=None, parent=None):
        """*pose_run* (with *subject_id*) is the subject's pose run to start from, such as the calibration pose,
        which is otherwise offered after the tracking runs."""
        super().__init__("Mask from the tracked pose", conn, session_path, capture_id, trial_id, parent)
        self.seg_run: str | None = None
        timing = None
        if trial_id:
            from posetrak.db.trial_sync import TimingChoiceRequired, trial_timing
            try:
                timing = trial_timing(conn, trial_id)
            except TimingChoiceRequired:
                timing = None
        self.rows: list[tuple[str, str, QCheckBox, RunLine, list[Candidate]]] = []
        self._manual: dict[str, str | None] = {}           # subject -> the pose run chosen by hand
        if subject_id is not None and pose_run is not None:
            self._manual[subject_id] = pose_run
        subjects, grid = QWidget(), QGridLayout()          # one row each: tick and name, the pose run it uses
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setHorizontalSpacing(8)
        grid.setColumnStretch(1, 1)
        subjects.setLayout(grid)
        for sid, name, _kind in subjects_of(conn, capture_id):
            candidates = coverage.pose_candidates(conn, capture_id, sid, timing)
            check, line = QCheckBox(name), RunLine("no pose run")
            check.setChecked(bool(candidates) and sid == subject_id)
            check.setEnabled(bool(candidates))
            check.toggled.connect(lambda _c: self.refresh())
            line.changed.connect(lambda sid=sid, line=line: self._chosen_by_hand(sid, line))
            self.rows.append((sid, name, check, line, candidates))
            grid.addWidget(check, len(self.rows) - 1, 0)
            grid.addWidget(line, len(self.rows) - 1, 1)
        self.cameras: dict[str, QCheckBox] = {}
        holder, cells = QWidget(), QGridLayout()           # the cameras in two columns
        cells.setContentsMargins(0, 0, 0, 0)
        holder.setLayout(cells)
        for i, label in enumerate(self._camera_labels()):
            box = QCheckBox(label)
            box.setChecked(True)
            box.toggled.connect(lambda _c: self.refresh())
            cells.addWidget(box, i // 2, i % 2)
            self.cameras[label] = box
        self.seed_box = QDoubleSpinBox()
        self.seed_box.setRange(0.0, 600.0)
        self.seed_box.setValue(5.0)
        self.seed_box.setSuffix(" s")
        self.seed_box.setToolTip("Each camera is seeded afresh from the poses in every window this long; 0 seeds once.")
        self.seed_box.valueChanged.connect(lambda _v: self.refresh())
        self.name_edit = QLineEdit()
        self.name_edit.setPlaceholderText("Mask from pose")
        self.add_group("Make masks for")
        self.settings.addRow(subjects)
        self.add_group("Cameras")
        self.settings.addRow(holder)
        self.add_group("Output")
        for label, w in (("Seed every", self.seed_box), ("Name", self.name_edit)):
            self.settings.addRow(label, w)
        self.open_range(time_range)
        if subject_id is None:           # no subject asked for: those whose pose covers the range
            t0, t1 = self.time.range
            for _sid, _name, check, _line, candidates in self.rows:
                best = coverage.choose(candidates, t0, t1)[:1]
                check.setChecked(bool(best) and coverage.covers(best[0].spans, t0, t1))
            self.refresh()

    def _chosen_by_hand(self, sid: str, line: RunLine) -> None:
        self._manual[sid] = line.value
        self.refresh()

    def _needs(self, a: float, b: float) -> list[tuple[str, list]]:
        """The pose of each ticked subject over a trial [a, b]: the run chosen by hand, else the one covering most."""
        ticked = [(n, sid, c) for sid, n, check, _l, c in self.rows if check.isChecked() and c]
        out = []
        for name, sid, candidates in ticked:
            by_id = {c.id: c for c in candidates}
            run = by_id.get(self._manual.get(sid)) or coverage.choose(candidates, a, b)[0]
            out.append(("pose" if len(ticked) == 1 else f"pose {name}", run.spans))
        return out

    def refresh(self) -> None:
        if self.running():
            return
        t0, t1 = self.time.range
        bands, blocked, syncs = [], None, []
        several = sum(1 for _s, _n, check, _l, c in self.rows if check.isChecked() and c) > 1
        for sid, name, check, line, candidates in self.rows:
            line.set_candidates(candidates, t0, t1, self._manual.get(sid))
            if check.isChecked() and line.current:
                bands.append((f"pose {name}", line.current.spans, _others(candidates, line.current)))
                syncs.append(line.current.sync_id)
                if blocked is None and not coverage.covers(line.current.spans, t0, t1, self.seed_window(), self.seed_window()):
                    none = coverage.covered_part(line.current.spans, t0, t1, minimum_s=0.0) is None
                    blocked = (availability(["pose"], partial=not none, subject=name if several else ""),
                               coverage.covered_part(line.current.spans, t0, t1))
        self.set_bands(bands)
        self.show_trials(self._needs)
        cams = [label for label, box in self.cameras.items() if box.isChecked()]
        self.use_frames(next((x for x in syncs if x), None), cams)
        if not bands:
            return self.block("No subject is selected. Tick a subject that has pose data.")
        if not t1 > t0:
            return self.block("The range ends before it starts. Drag its handles or type the times.")
        if not cams:
            return self.block("No camera is selected.")
        if blocked:
            return self.block(*blocked)
        self.allow()

    def seed_window(self) -> float:
        return max(self.seed_box.value(), 1.0)

    def job(self):
        from posetrak.detection.seg_from_pose import SeedSubject, seg_from_pose

        chosen = [(sid, line.value) for sid, _n, check, line, _c in self.rows if check.isChecked() and line.value]
        t0, t1 = self.time.range
        seed, name = self.seed_box.value(), self.name_edit.text().strip() or None
        skip = tuple(label for label, box in self.cameras.items() if not box.isChecked())

        def run(conn, progress, cancelled):
            subjects = []
            for sid, pose in chosen:
                r = conn.execute("SELECT id, name, kind, label FROM capture_subjects WHERE id=?", (sid,)).fetchone()
                subjects.append(SeedSubject(r["id"], r["name"], r["kind"], r["label"], pose))
            return seg_from_pose(conn, subjects, t0, t1, name=name, skip_cameras=skip, seed_every=seed,
                                 progress=progress, cancelled=cancelled)
        return run, ""

    def finished_ok(self, run_id: str) -> None:
        self.seg_run = run_id
        name = self._conn.execute("SELECT name FROM seg_quality_runs WHERE id=?", (run_id,)).fetchone()
        self.set_status(f"Saved as {name[0] if name and name[0] else 'Mask from pose'}")


# --- entry points -----------------------------------------------------------------------------

def open_calibrate(conn, capture_id, parent=None, **preset) -> CalibrateWindow | None:
    """Show the calibrate window; *preset* is ``subject_id``, ``dot_run``, ``time_range``, ``trial_id``."""
    path = session_path_of(conn)
    return None if path is None else CalibrateWindow(conn, path, capture_id, parent=parent, **preset)


def open_mask_from_pose(conn, capture_id, parent=None, **preset) -> MaskWindow | None:
    """Show the mask window; *preset* is ``subject_id``, ``time_range``, ``trial_id``, ``pose_run``."""
    path = session_path_of(conn)
    return None if path is None else MaskWindow(conn, path, capture_id, parent=parent, **preset)
