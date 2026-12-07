# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Dialogs for the two long marker jobs: calibrating a subject's marker placements
(``posetrak markers calibrate``) and making a mask run from tracked poses
(``posetrak seg from-pose``).

Both dialogs call the same library functions as their commands (``calibrate_set``,
``seg_from_pose``), on a worker thread with its own database connection, so a set made by
the dialog is the set the command makes from the same inputs. The worker reports progress per
window; Cancel stops it at the next window and nothing it was making is kept.
"""
from __future__ import annotations

import sqlite3
from pathlib import Path

from PySide6.QtCore import QThread, Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFormLayout, QHBoxLayout, QLabel, QLineEdit,
    QListWidget, QListWidgetItem, QMessageBox, QProgressBar, QPushButton, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
)

from posetrak.markers.calibrate import Cancelled

RESULT_COLUMNS = ("slot", "bone", "source", "state", "samples", "windows", "cameras", "rms_px", "move_mm", "confidence")


# --- what the capture offers ------------------------------------------------------------------

def subjects_of(conn: sqlite3.Connection, capture_id: str) -> list[tuple[str, str, str]]:
    """(id, name, kind) of the capture's persons and objects."""
    return [(r[0], r[1], r[2]) for r in conn.execute(
        "SELECT id, name, kind FROM capture_subjects WHERE capture_id=? AND deleted=0 ORDER BY kind, label", (capture_id,))]


def dot_runs_of(conn: sqlite3.Connection, capture_id: str) -> list[tuple[str, str]]:
    """(id, text) of the capture's dot detection runs, newest first."""
    return [(r[0], f"{r[0][:8]}  {r[1][:16] if r[1] else ''}") for r in conn.execute(
        "SELECT id, created_at FROM detection_runs WHERE shot_id=? AND detector_type='aruco' ORDER BY created_at DESC",
        (capture_id,))]


def mask_runs_of(conn: sqlite3.Connection, capture_id: str) -> list[tuple[str, str]]:
    """(id, text) of the capture's segmentation runs, newest first; a run made from poses says so."""
    out = []
    for r in conn.execute("SELECT id, name, quality_source, time_start_s, time_end_s FROM seg_quality_runs"
                          " WHERE shot_id=? ORDER BY created_at DESC", (capture_id,)):
        what = r["name"] or ("mask from tracked pose" if r["quality_source"] == "pose-seeded" else r["quality_source"])
        out.append((r["id"], f"{what}  {r['id'][:8]}  {r['time_start_s']:g}-{r['time_end_s']:g} s"))
    return out


def pose_runs_of(conn: sqlite3.Connection, capture_id: str, subject_id: str | None = None) -> list[tuple[str, str]]:
    """(id, text) of the complete tracking runs of the capture, newest first; with *subject_id*, those of that subject."""
    from posetrak.db.manage_subject import subject_id_for_sequence

    out = []
    for r in conn.execute(
            "SELECT tr.id, tr.name, tr.ran_at, tr.observation_sequence_id FROM tracking_runs tr"
            " JOIN pose_observation_sequences s ON s.id=tr.observation_sequence_id"
            " JOIN detection_runs dr ON dr.id=s.detection_run_id"
            " WHERE dr.shot_id=? AND tr.status='complete' ORDER BY tr.ran_at DESC", (capture_id,)):
        if subject_id is not None:
            owners = {x[0] for x in conn.execute("SELECT subject_id FROM tracking_run_persons WHERE run_id=?", (r["id"],))}
            owners.add(subject_id_for_sequence(conn, r["observation_sequence_id"]))
            if subject_id not in owners:
                continue
        out.append((r["id"], f"{r['name'] + '  ' if r['name'] else ''}{r['id'][:8]}  {r['ran_at'][:16]}"))
    return out


def modules_in_catalog() -> list[str]:
    from posetrak.markers.catalog import catalog_dir
    return sorted(p.name.removesuffix(".marker-module.yaml") for p in catalog_dir().glob("*.marker-module.yaml"))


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

    def run(self) -> None:
        from posetrak.db.db import open_session
        try:
            conn = open_session(self.session_path)
            conn.row_factory = sqlite3.Row
            try:
                result = self.job(conn, self.progress.emit, lambda: self._stop)
            finally:
                conn.close()
        except Cancelled:
            self.cancelled_.emit()
        except Exception as error:         # shown in the dialog
            self.failed.emit(str(error) or type(error).__name__)
        else:
            self.done.emit(result)


class _JobDialog(QDialog):
    """A form, a Run button and, while the job works, a progress bar and Cancel."""

    job_finished = Signal(object)

    def __init__(self, conn: sqlite3.Connection, session_path: Path, capture_id: str, title: str, parent=None) -> None:
        super().__init__(parent)
        self.conn, self.session_path, self.capture_id = conn, session_path, capture_id
        self.thread_: JobThread | None = None
        self.setWindowTitle(title)
        self.form_box = QWidget()
        self.form = QFormLayout(self.form_box)
        self.form.setContentsMargins(0, 0, 0, 0)
        self.bar, self.status = QProgressBar(), QLabel()
        self.bar.hide()
        self.status.setWordWrap(True)
        self.buttons = QDialogButtonBox()
        self.run_btn = self.buttons.addButton("Run", QDialogButtonBox.AcceptRole)
        self.cancel_btn = self.buttons.addButton("Cancel", QDialogButtonBox.RejectRole)
        self.run_btn.clicked.connect(self._start)
        self.cancel_btn.clicked.connect(self._cancel)
        self.layout_ = QVBoxLayout(self)
        self.layout_.addWidget(self.form_box)
        self.layout_.addWidget(self.bar)
        self.layout_.addWidget(self.status)
        self.layout_.addWidget(self.buttons)

    # to fill in by the dialogs
    def job(self):
        """(callable(conn, progress, cancelled), error text) - the error when the form is not valid."""
        raise NotImplementedError

    def finished_ok(self, result) -> None:
        raise NotImplementedError

    def _start(self) -> None:
        job, error = self.job()
        if job is None:
            QMessageBox.warning(self, self.windowTitle(), error)
            return
        self.run_btn.setEnabled(False)
        self.bar.setRange(0, 0)
        self.bar.show()
        self.status.setText("Working…")
        t = self.thread_ = JobThread(self.session_path, job, self)
        t.progress.connect(self._progress)
        t.done.connect(self._done)
        t.failed.connect(lambda text: self._stopped(f"Failed: {text}"))
        t.cancelled_.connect(lambda: self._stopped("Cancelled; nothing was stored."))
        t.start()

    def _progress(self, done: int, total: int) -> None:
        self.bar.setRange(0, max(total, 1))
        self.bar.setValue(done)
        self.status.setText(f"{done} of {total} windows")

    def _stopped(self, text: str) -> None:
        self.bar.hide()
        self.status.setText(text)
        self.run_btn.setEnabled(True)

    def _done(self, result) -> None:
        self.bar.hide()
        self.status.setText("Done.")
        self.finished_ok(result)
        self.job_finished.emit(result)

    def _cancel(self) -> None:
        if self.thread_ is not None and self.thread_.isRunning():
            self.thread_.cancel()
            self.status.setText("Cancelling after the current window…")
            self.cancel_btn.setEnabled(False)
            self.thread_.finished.connect(lambda: self.cancel_btn.setEnabled(True))
        else:
            self.reject()

    def done_waiting(self) -> None:
        """Wait for the worker (for tests and for closing)."""
        if self.thread_ is not None:
            self.thread_.wait()

    def closeEvent(self, event) -> None:
        if self.thread_ is not None and self.thread_.isRunning():
            self.thread_.cancel()
            self.thread_.wait()
        super().closeEvent(event)


def _time_box(value: float) -> QDoubleSpinBox:
    box = QDoubleSpinBox()
    box.setDecimals(6)
    box.setRange(0.0, 1.0e6)
    box.setSuffix(" s")
    box.setValue(value)
    return box


class CalibrateDialog(_JobDialog):
    """Calibrate a subject's marker placements over a range and store them as a new placement set.

    *subject_id*, *dot_run* and *time_range* preselect what the caller knows; *selected_set* is the set
    selected afterwards (``use_set``) and shown in the result table.
    """

    def __init__(self, conn, session_path, capture_id, *, subject_id=None, dot_run=None, time_range=None, parent=None):
        super().__init__(conn, session_path, capture_id, "Calibrate marker placements", parent)
        self.subject_box, self.parent_box, self.dot_box = QComboBox(), QComboBox(), QComboBox()
        self.mask_box, self.pose_box = QComboBox(), QComboBox()
        for sid, name, kind in subjects_of(conn, capture_id):
            self.subject_box.addItem(f"{name} ({kind})", sid)
        if subject_id is not None:
            self.subject_box.setCurrentIndex(max(0, self.subject_box.findData(subject_id)))
        for rid, text in dot_runs_of(conn, capture_id):
            self.dot_box.addItem(text, rid)
        if dot_run is not None:
            self.dot_box.setCurrentIndex(max(0, self.dot_box.findData(dot_run)))
        self.mask_box.addItem("none: every dot counts", None)
        for rid, text in mask_runs_of(conn, capture_id):
            self.mask_box.addItem(text, rid)
        self.modules = QListWidget()
        self.modules.setMaximumHeight(110)
        for m in modules_in_catalog():
            item = QListWidgetItem(m)
            item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
            item.setCheckState(Qt.Unchecked)
            self.modules.addItem(item)
        self.start_box, self.end_box = _time_box(time_range[0] if time_range else 0.0), \
            _time_box(time_range[1] if time_range else 0.0)
        self.locked_box = QCheckBox("refit locked slots too")
        self.name_edit = QLineEdit()
        self.name_edit.setPlaceholderText("calibration")
        for label, w in (("Subject", self.subject_box), ("Parent set", self.parent_box), ("Modules", self.modules),
                         ("Dot run", self.dot_box), ("Mask run", self.mask_box), ("Pose run", self.pose_box),
                         ("Start", self.start_box), ("End", self.end_box), ("", self.locked_box),
                         ("Name", self.name_edit)):
            self.form.addRow(label, w)
        self.subject_box.currentIndexChanged.connect(self._subject_changed)
        self._subject_changed()
        self.table = QTableWidget()
        self.table.hide()
        self.layout_.insertWidget(1, self.table)
        self.set_id: str | None = None

    def _subject_changed(self) -> None:
        sid = self.subject_box.currentData()
        self.parent_box.clear()
        self.parent_box.addItem("catalog only", None)
        for r in self.conn.execute("SELECT id, name, origin, created_at FROM marker_placement_sets WHERE subject_id=?"
                                   " ORDER BY created_at DESC, rowid DESC", (sid,)):
            self.parent_box.addItem(f"{r['name']}  {r['id'][:8]}  {r['origin']}", r["id"])
        self.pose_box.clear()
        for rid, text in pose_runs_of(self.conn, self.capture_id, sid):
            self.pose_box.addItem(text, rid)

    def job(self):
        from posetrak.markers.calibrate import calibrate_set
        from posetrak.markers.catalog import catalog_module

        modules = [self.modules.item(i).text() for i in range(self.modules.count())
                   if self.modules.item(i).checkState() == Qt.Checked]
        for what, box in (("subject", self.subject_box), ("dot run", self.dot_box), ("pose run", self.pose_box)):
            if box.currentData() is None:
                return None, f"There is no {what} to use."
        if not modules:
            return None, "Choose at least one module."
        t0, t1 = self.start_box.value(), self.end_box.value()
        if not t1 > t0:
            return None, "The range must end after it starts."
        args = dict(subject=self.subject_box.currentData(), dot=self.dot_box.currentData(),
                    pose=self.pose_box.currentData(), seg=self.mask_box.currentData(),
                    parent=self.parent_box.currentData(), include=self.locked_box.isChecked(),
                    name=self.name_edit.text().strip() or None)

        def run(conn, progress, cancelled):
            mods = [catalog_module(m) for m in modules]
            set_id, _ = calibrate_set(conn, args["subject"], args["dot"], args["pose"], t0, t1, mods,
                                      seg_run=args["seg"], parent_set=args["parent"],
                                      include_locked=args["include"], name=args["name"],
                                      progress=progress, cancelled=cancelled)
            return set_id
        return run, ""

    def finished_ok(self, set_id: str) -> None:
        from posetrak.markers import placements
        from posetrak.markers.calibrate import result_rows

        self.set_id = set_id
        try:
            placements.use_set(self.conn, set_id)
        except ValueError as error:
            self.status.setText(f"Placement set {set_id[:8]} stored, but not selected: {error}")
        else:
            self.status.setText(f"Placement set {set_id[:8]} stored and selected for this subject.")
        rows = result_rows(self.conn, set_id)
        self.table.setColumnCount(len(RESULT_COLUMNS))
        self.table.setHorizontalHeaderLabels(list(RESULT_COLUMNS))
        self.table.setRowCount(len(rows))
        for i, row in enumerate(rows):
            for j, key in enumerate(RESULT_COLUMNS):
                v = row[key]
                self.table.setItem(i, j, QTableWidgetItem("-" if v is None else str(v)))
        self.table.resizeColumnsToContents()
        self.table.horizontalHeader().setStretchLastSection(True)
        self.form_box.hide()                    # the table takes the room
        self.table.show()
        self.resize(max(self.width(), 900), 600)
        self.run_btn.hide()
        self.cancel_btn.setText("Close")


class MaskFromPoseDialog(_JobDialog):
    """Make a mask run from the tracked poses of one or more subjects (``seg from-pose``)."""

    def __init__(self, conn, session_path, capture_id, *, subject_id=None, time_range=None, parent=None):
        super().__init__(conn, session_path, capture_id, "Make a mask from the tracked pose", parent)
        self.subject_rows: list[tuple[str, QCheckBox, QComboBox]] = []
        for sid, name, kind in subjects_of(conn, capture_id):
            check, box = QCheckBox(f"{name} ({kind})"), QComboBox()
            for rid, text in pose_runs_of(conn, capture_id, sid):
                box.addItem(text, rid)
            check.setChecked(sid == subject_id or (subject_id is None and box.count() > 0))
            check.setEnabled(box.count() > 0)
            self.subject_rows.append((sid, check, box))
            self.form.addRow(check, box)
        self.start_box, self.end_box = _time_box(time_range[0] if time_range else 0.0), \
            _time_box(time_range[1] if time_range else 0.0)
        self.seed_box = QDoubleSpinBox()
        self.seed_box.setRange(0.0, 600.0)
        self.seed_box.setValue(5.0)
        self.seed_box.setSuffix(" s")
        self.seed_box.setToolTip("Each camera is seeded afresh from the poses in every window of this length (0: once)")
        self.skip_edit = QLineEdit()
        self.skip_edit.setPlaceholderText("camera names to leave out, separated by commas")
        self.name_edit = QLineEdit()
        for label, w in (("Start", self.start_box), ("End", self.end_box), ("Seed interval", self.seed_box),
                         ("Skip cameras", self.skip_edit), ("Name", self.name_edit)):
            self.form.addRow(label, w)
        self.seg_run: str | None = None

    def job(self):
        from posetrak.detection.seg_from_pose import SeedSubject, seg_from_pose

        chosen = [(sid, box.currentData()) for sid, check, box in self.subject_rows
                  if check.isChecked() and box.currentData()]
        if not chosen:
            return None, "Choose a subject that has a pose run."
        t0, t1 = self.start_box.value(), self.end_box.value()
        if not t1 > t0:
            return None, "The range must end after it starts."
        seed, name = self.seed_box.value(), self.name_edit.text().strip() or None
        skip = tuple(s.strip() for s in self.skip_edit.text().split(",") if s.strip())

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
        self.status.setText(f"Mask run {run_id[:8]} made.")
        self.run_btn.hide()
        self.cancel_btn.setText("Close")


# --- entry points -----------------------------------------------------------------------------

def session_path_of(conn: sqlite3.Connection) -> Path | None:
    """The file of the main database of *conn*, or None for an in-memory one."""
    row = conn.execute("PRAGMA database_list").fetchone()
    return Path(row[2]) if row and row[2] else None


def open_calibrate(conn, capture_id, parent=None, **preset) -> CalibrateDialog | None:
    """Show the calibrate dialog; *preset* is ``subject_id``, ``dot_run``, ``time_range``."""
    path = session_path_of(conn)
    if path is None:
        return None
    dlg = CalibrateDialog(conn, path, capture_id, parent=parent, **preset)
    dlg.setAttribute(Qt.WA_DeleteOnClose)
    dlg.open()
    return dlg


def open_mask_from_pose(conn, capture_id, parent=None, **preset) -> MaskFromPoseDialog | None:
    path = session_path_of(conn)
    if path is None:
        return None
    dlg = MaskFromPoseDialog(conn, path, capture_id, parent=parent, **preset)
    dlg.setAttribute(Qt.WA_DeleteOnClose)
    dlg.open()
    return dlg


def sequence_context(conn: sqlite3.Connection, sequence_id: str) -> tuple[str, str | None] | None:
    """(capture id, subject id) of a pose-observation sequence."""
    from posetrak.db.manage_subject import subject_id_for_sequence

    row = conn.execute("SELECT dr.shot_id FROM pose_observation_sequences s JOIN detection_runs dr"
                       " ON dr.id=s.detection_run_id WHERE s.id=?", (sequence_id,)).fetchone()
    return None if row is None else (row[0], subject_id_for_sequence(conn, sequence_id))
