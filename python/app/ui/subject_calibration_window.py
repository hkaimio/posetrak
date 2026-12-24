# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""The Subject calibration window: check a calibration trial, measure a body or reuse one, then fit its markers.

Design: ``docs/roadmap/features/subject-calibration/design.md``. The window is a stepper per
(trial, person). Each step's state is read from ``subject_calibrations``; nothing is kept in the window
except a result that has not been accepted yet. Steps 3-5 (dots, markers, use) are in
:mod:`app.ui.subject_calibration_markers`.
"""

from __future__ import annotations

import json
import sqlite3
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PySide6.QtCore import Qt, QThread, QTimer, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSplitter,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from app.ui.subject_calibration_markers import MarkerSteps
from posetrak.db.db import open_registry, open_session
from posetrak.subject import body as bc
from posetrak.subject import dimensions as subject_dimensions
from posetrak.subject import measure
from posetrak.subject.calibrations import CALIBRATION_ROLE, accepted_calibration, latest_results, use_in_session
from posetrak.subject.check import check_trial, pose_sequence
from posetrak.subject.pose import VERSION as CALIBRATION_POSE_VERSION

_FAIL = QColor("#ffd9d9")
_WARN = QColor("#ffedc2")
_FEW_FRAMES = 0.5   # a camera seeing the whole person in a smaller share is marked


class _Worker(QThread):
    """Runs ``fn(session_conn, registry_conn)`` with connections of its own thread."""

    done = Signal(object, str)  # (result, error message)

    def __init__(self, session_path: str, registry_path: str, fn: Callable, parent=None) -> None:
        super().__init__(parent)
        self._args = session_path, registry_path, fn

    def run(self) -> None:  # noqa: D401
        session_path, registry_path, fn = self._args
        result, error = None, ""
        try:
            session, registry = open_session(Path(session_path)), open_registry(Path(registry_path))
            try:
                result = fn(session, registry)
            finally:
                session.close()
                registry.close()
        except Exception as exc:  # shown to the user; a worker must not die silently
            error = str(exc) or type(exc).__name__
        self.done.emit(result, error)


def _table(headers: list[str]) -> QTableWidget:
    table = QTableWidget(0, len(headers))
    table.setHorizontalHeaderLabels(headers)
    table.verticalHeader().setVisible(False)
    table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
    table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
    table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
    table.horizontalHeader().setStretchLastSection(True)
    return table


def _fill(table: QTableWidget, rows: list[list[str]], colours: list[QColor | None] | None = None) -> None:
    table.setRowCount(len(rows))
    for r, row in enumerate(rows):
        for c, text in enumerate(row):
            item = QTableWidgetItem(text)
            if colours and colours[r] is not None:
                item.setBackground(colours[r])
                item.setForeground(QColor("black"))
            table.setItem(r, c, item)


def _mm(value: float | None, signed: bool = False) -> str:
    return "" if value is None else f"{value:+.0f}" if signed else f"{value:.0f}"


class SubjectCalibrationWindow(QDialog):
    """The steps of the calibration of one person on one calibration trial: check, body, dots, markers, use."""

    data_changed = Signal()  # a result was stored

    def __init__(self, conn: sqlite3.Connection, session_path: str, registry_conn: sqlite3.Connection,
                 *, trial_id: str | None = None, person_id: str | None = None,
                 other_sessions: tuple[str, ...] = (), parent=None) -> None:
        super().__init__(parent)
        self._conn = conn
        self._session_path = str(session_path)
        self._registry = registry_conn
        self._registry_path = next(r[2] for r in registry_conn.execute("PRAGMA database_list") if r[1] == "main")
        # Other session databases a skeleton may have been calibrated in.
        self._other_sessions = [str(p) for p in other_sessions
                                if Path(p).exists() and Path(p).resolve() != Path(self._session_path).resolve()]
        self._worker: _Worker | None = None
        self._waiting = ""  # what the work in progress waits for
        self._pending: measure.Measurement | measure.Comparison | None = None
        self._excluded: set[str] = set()
        self._export_id: str | None = None  # the accepted body result the Body page shows
        self._video = None
        self._views_time: float | None = None  # s, the time the camera views show
        self._time_line = None  # its mark on the chart
        self._started = 0.0

        self.setWindowTitle("Subject calibration")
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.setWindowFlag(Qt.WindowType.WindowMaximizeButtonHint)
        self.resize(1100, 820)
        self._build()
        self._load_trials(trial_id, person_id)

    # ------------------------------------------------------------------
    # Layout
    # ------------------------------------------------------------------

    def _build(self) -> None:
        self._trial_combo = QComboBox()
        self._trial_combo.setMinimumWidth(260)
        self._person_combo = QComboBox()
        self._person_combo.setMinimumWidth(160)
        self._views_btn = QPushButton("Show camera views")
        self._views_btn.setCheckable(True)
        self._views_btn.toggled.connect(self._show_views)
        top = QHBoxLayout()
        top.addWidget(QLabel("Trial:"))
        top.addWidget(self._trial_combo)
        top.addWidget(QLabel("Person:"))
        top.addWidget(self._person_combo)
        top.addStretch()
        top.addWidget(self._views_btn)

        self._steps = QListWidget()
        self._steps.setFixedWidth(190)
        self._steps.setWordWrap(True)
        self._stack = QStackedWidget()
        self._stack.addWidget(self._build_check_page())
        self._stack.addWidget(self._build_body_page())
        self._markers = MarkerSteps(self)
        for page in self._markers.pages():
            self._stack.addWidget(page)
        self._steps.currentRowChanged.connect(self._stack.setCurrentIndex)
        self._steps.currentRowChanged.connect(self._markers.page_shown)

        self._status = QLabel()
        self._status.setWordWrap(True)
        self._progress = QProgressBar()
        self._progress.setRange(0, 0)
        self._progress.setMaximumWidth(160)
        self._progress.hide()
        self._clock = QTimer(self)
        self._clock.setInterval(200)
        self._clock.timeout.connect(self._tick)
        bottom = QHBoxLayout()
        bottom.addWidget(self._progress)
        bottom.addWidget(self._status, stretch=1)
        bottom.addWidget(self._markers.skip_button)

        stepper = QWidget()
        row = QHBoxLayout(stepper)
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(self._steps)
        row.addWidget(self._stack, stretch=1)
        self._views_pane = QWidget()
        self._views_layout = QVBoxLayout(self._views_pane)
        self._views_layout.setContentsMargins(0, 0, 0, 0)
        self._views_pane.hide()
        self._splitter = QSplitter(Qt.Orientation.Horizontal)
        self._splitter.addWidget(self._views_pane)
        self._splitter.addWidget(stepper)

        root = QVBoxLayout(self)
        root.addLayout(top)
        root.addWidget(self._splitter, stretch=1)
        root.addLayout(bottom)

        self._trial_combo.currentIndexChanged.connect(self._load_persons)
        self._person_combo.currentIndexChanged.connect(self._subject_changed)

    def _build_check_page(self) -> QWidget:
        page = QWidget()
        v = QVBoxLayout(page)
        self._check_verdict = QLabel()
        self._check_verdict.setWordWrap(True)
        v.addWidget(self._check_verdict)
        self._parts_table = _table(["Part", "Needed", "Result", "Measured", "What is missing"])
        self._parts_table.setWordWrap(True)
        v.addWidget(self._parts_table, stretch=3)
        v.addWidget(QLabel("Cameras used to calibrate the person:"))
        self._camera_table = _table(["Use", "Camera", "Whole person detected", "Keypoint error"])
        self._camera_table.itemChanged.connect(self._camera_ticked)
        v.addWidget(self._camera_table, stretch=2)
        self._keypoint_label = QLabel()
        self._keypoint_label.setWordWrap(True)
        v.addWidget(self._keypoint_label)
        buttons = QHBoxLayout()
        self._check_btn = QPushButton("Check again")
        self._check_btn.clicked.connect(self._run_check)
        self._continue_btn = QPushButton("Continue to Body")
        self._continue_btn.clicked.connect(lambda: self._steps.setCurrentRow(1))
        buttons.addWidget(self._check_btn)
        buttons.addStretch()
        buttons.addWidget(self._continue_btn)
        v.addLayout(buttons)
        return page

    def _build_body_page(self) -> QWidget:
        inner = QWidget()
        v = QVBoxLayout(inner)
        actions = QHBoxLayout()
        self._measure_btn = QPushButton("Measure")
        self._measure_btn.setToolTip("Median body dimensions and keypoint offsets from this trial")
        self._measure_btn.clicked.connect(self._run_measure)
        actions.addWidget(self._measure_btn)
        actions.addStretch()
        v.addLayout(actions)
        self._use_box = QVBoxLayout()
        v.addLayout(self._use_box)
        self._body_title = QLabel()
        self._body_title.setWordWrap(True)
        v.addWidget(self._body_title)
        self._dim_table = _table([])
        self._dim_table.setMinimumHeight(300)
        self._dim_table.currentCellChanged.connect(lambda row, *_: self._draw_chart(row))
        v.addWidget(self._dim_table)
        self._keypoint_summary = QLabel()
        self._keypoint_summary.setWordWrap(True)
        v.addWidget(self._keypoint_summary)
        self._figure = Figure(figsize=(6, 2.4))
        self._figure.set_layout_engine("tight")
        self._canvas = FigureCanvasQTAgg(self._figure)
        self._canvas.setMinimumHeight(220)
        self._canvas.setToolTip("Click to show the camera views at that time")
        self._canvas.mpl_connect("button_press_event", self._chart_clicked)
        v.addWidget(self._canvas)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(inner)
        page = QWidget()
        outer = QVBoxLayout(page)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(scroll)
        accept = QHBoxLayout()
        accept.addStretch()
        self._export_btn = QPushButton("Export dimensions...")
        self._export_btn.setToolTip("Write the calibrated body dimensions to a file for character tools")
        self._export_btn.clicked.connect(self._export_dimensions)
        accept.addWidget(self._export_btn)
        self._accept_btn = QPushButton("Accept")
        self._accept_btn.clicked.connect(self._accept)
        accept.addWidget(self._accept_btn)
        outer.addLayout(accept)
        return page

    # ------------------------------------------------------------------
    # Trial and person
    # ------------------------------------------------------------------

    def _load_trials(self, trial_id: str | None, person_id: str | None) -> None:
        trials = self._conn.execute(
            "SELECT t.id, t.name, c.label, c.capture_number FROM trials t "
            "JOIN captures c ON c.id = t.capture_id WHERE t.role = ? "
            "ORDER BY c.capture_number, t.time_start_s", (CALIBRATION_ROLE,)).fetchall()
        name = None
        if person_id:
            row = self._conn.execute("SELECT name, capture_id FROM capture_persons WHERE id = ?",
                                     (person_id,)).fetchone()
            name = row["name"] if row else None
            if trial_id is None and row:
                # A trial of the person's own capture, else of one that shows a person of that name.
                found = self._conn.execute(
                    "SELECT t.id FROM trials t JOIN capture_persons p ON p.capture_id = t.capture_id "
                    "WHERE t.role = ? AND p.name = ? ORDER BY t.capture_id = ? DESC, t.time_start_s LIMIT 1",
                    (CALIBRATION_ROLE, name, row["capture_id"])).fetchone()
                trial_id = found and found["id"]
        self._wanted_person = name
        self._trial_combo.blockSignals(True)
        for t in trials:
            capture = t["label"] or f"Capture {t['capture_number']}"
            self._trial_combo.addItem(f"{capture}: {t['name'] or 'Unnamed trial'}", t["id"])
        self._trial_combo.setCurrentIndex(max(self._trial_combo.findData(trial_id), 0) if trials else -1)
        self._trial_combo.blockSignals(False)
        self._load_persons()

    def _load_persons(self) -> None:
        wanted = self._person_combo.currentText() or self._wanted_person
        self._person_combo.blockSignals(True)
        self._person_combo.clear()
        for row in self._conn.execute(
                "SELECT p.id, p.name FROM capture_persons p JOIN trials t ON t.capture_id = p.capture_id "
                "WHERE t.id = ? ORDER BY p.name", (self._trial_combo.currentData(),)):
            self._person_combo.addItem(row["name"], row["id"])
        self._person_combo.setCurrentIndex(max(self._person_combo.findText(wanted or ""), 0)
                                           if self._person_combo.count() else -1)
        self._person_combo.blockSignals(False)
        self._subject_changed()

    def _ids(self) -> tuple[str, str] | None:
        trial_id, person_id = self._trial_combo.currentData(), self._person_combo.currentData()
        return (trial_id, person_id) if trial_id and person_id else None

    def _results(self) -> dict:
        return latest_results(self._conn, *self._ids()) if self._ids() else {}

    def _subject_changed(self) -> None:
        self._pending = None
        self._excluded.clear()
        self._status.setText("")
        self._drop_views()
        self._show_all()
        if not self._ids():
            self._status.setText(
                "No calibration trial with a person: mark a trial as \"Subject calibration trial\"."
                if self._trial_combo.count() == 0 else "The trial's capture has no person.")
            self._set_busy(False)
            return
        self._steps.setCurrentRow(1 if "check" in self._results() else 0)
        self._set_busy(False)
        if "check" not in self._results():
            self._run_check()

    def _show_all(self) -> None:
        results = self._results()
        self._show_steps(results)
        self._show_check(results.get("check"))
        self._show_use_buttons()
        self._show_body(results.get("body"))
        self._markers.refresh()

    def _show_steps(self, results: dict) -> None:
        check, body = results.get("check"), results.get("body")
        states = []
        if check is None:
            states.append("not run")
        else:
            failed = [p["name"] for p in json.loads(check["metrics_json"])["parts"]
                      if p["required"] and not p["ok"]]
            states.append(f"missing: {', '.join(failed)}" if failed else "passed")
        if body is None:
            states.append("not done")
        else:
            state = "accepted" if body["accepted_at"] else "not accepted"
            if check is not None and check["created_at"] > body["created_at"]:
                state += ", out of date (trial checked again)"
            states.append(state)
        current = self._steps.currentRow()
        self._steps.blockSignals(True)
        self._steps.clear()
        states += self._markers.states()
        for title, state in zip(("1  Check", "2  Body", "3  Dots", "4  Markers", "5  Use"), states):
            self._steps.addItem(QListWidgetItem(f"{title}\n{state}"))
        self._steps.setCurrentRow(max(current, 0))
        self._steps.blockSignals(False)

    # ------------------------------------------------------------------
    # Step 1: check
    # ------------------------------------------------------------------

    def _show_check(self, row: sqlite3.Row | None) -> None:
        metrics = json.loads(row["metrics_json"]) if row is not None else {"parts": [], "cameras": {},
                                                                          "keypoints": {}}
        parts = metrics["parts"]
        failed = [p for p in parts if p["required"] and not p["ok"]]
        _fill(self._parts_table,
              [[p["name"], "required" if p["required"] else "optional",
                ("ok" if p["ok"] else "MISSING") if p["required"] else ("found" if p["ok"] else "not found"),
                p["value"], p["missing"]] for p in parts],
              [_FAIL if p["required"] and not p["ok"] else None for p in parts])
        self._parts_table.resizeRowsToContents()
        if row is None:
            self._check_verdict.setText("")
        elif failed:
            self._check_verdict.setText(
                "<b>The trial lacks " + ", ".join(p["name"] for p in failed) + ".</b> Record it again if you can. "
                "You can go on: what the missing parts would fit is less certain.")
        else:
            self._check_verdict.setText("<b>The trial has every required part.</b>")
        self._continue_btn.setText("Go on with a warning" if failed else "Continue to Body")

        cameras = metrics["cameras"]
        self._camera_table.blockSignals(True)
        # checks stored without the camera errors have neither key
        errors, warnings = metrics.get("reprojection_px", {}), metrics.get("warnings", [])
        flagged = {label for label in cameras if any(w.startswith(f"{label}:") for w in warnings)}
        _fill(self._camera_table,
              [["", label, f"{share:.0%}", f"{errors[label]:.0f} px" if label in errors else ""]
               for label, share in cameras.items()],
              [_WARN if share < _FEW_FRAMES or label in flagged else None for label, share in cameras.items()])
        for r, label in enumerate(cameras):
            item = self._camera_table.item(r, 0)
            item.setFlags(Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsEnabled)
            item.setCheckState(Qt.CheckState.Unchecked if label in self._excluded else Qt.CheckState.Checked)
        self._camera_table.blockSignals(False)
        poor = {k: v for k, v in metrics["keypoints"].items() if v < _FEW_FRAMES}
        if poor:
            warnings = warnings + ["Seen by fewer than three cameras in over half of the frames: "
                                   + ", ".join(f"{k} ({v:.0%})" for k, v in poor.items())]
        self._keypoint_label.setText("\n".join(warnings))

    def _camera_ticked(self, item: QTableWidgetItem) -> None:
        if item.column() != 0:
            return
        label = self._camera_table.item(item.row(), 1).text()
        if item.checkState() == Qt.CheckState.Checked:
            self._excluded.discard(label)
        else:
            self._excluded.add(label)

    def _run_check(self) -> None:
        if not self._ids():
            return
        trial_id, person_id = self._ids()
        self._start("Checking the trial", lambda session, _: check_trial(session, trial_id, person_id),
                    self._check_done)

    def _check_done(self, result) -> None:
        self._status.setText(f"Checked {result.frames} frames in {time.monotonic() - self._started:.1f} s.")
        self._show_all()
        self.data_changed.emit()

    # ------------------------------------------------------------------
    # Step 2: body
    # ------------------------------------------------------------------

    def _calibrated_skeletons(self) -> list[tuple[str, str, str | None]]:
        """(skeleton id, button text, other session's path) of the person's calibrated skeletons, newest first."""
        name = self._person_combo.currentText()
        rows = self._registry.execute(
            "SELECT id, name, created_at FROM skeletons WHERE person_label = ? AND source = ? "
            "ORDER BY created_at DESC", (name, measure.SKELETON_SOURCE)).fetchall()
        found = []
        for skeleton_id, skeleton_name, created_at in rows:
            path, where = None, None
            for candidate in [None, *self._other_sessions]:
                where = self._calibrated_in(candidate, skeleton_id)
                if where:
                    path = candidate
                    break
            where = "session not found" if where is None else "this session" if path is None else where
            found.append((skeleton_id, f"Use {skeleton_name}  ({where}, calibrated {created_at[:10]})", path))
        return found

    def _calibrated_in(self, session_path: str | None, skeleton_id: str) -> str | None:
        """The session's name if a body result in it made the skeleton, else None."""
        conn = self._conn
        try:
            if session_path:
                conn = sqlite3.connect(f"file:{Path(session_path).as_posix()}?mode=ro", uri=True)
            if bc.body_calibration_of_skeleton(conn, skeleton_id) is None:
                return None
            row = conn.execute("SELECT location, recorded_at FROM mocap_sessions LIMIT 1").fetchone()
            if row is None:
                return Path(session_path or self._session_path).stem
            return "session " + " ".join(filter(None, (row[0], str(row[1])[:10])))
        except sqlite3.Error:
            return None  # an older or unreadable database
        finally:
            if session_path and conn is not self._conn:
                conn.close()

    def _show_use_buttons(self) -> None:
        while self._use_box.count():
            self._use_box.takeAt(0).widget().deleteLater()
        for skeleton_id, text, path in (self._calibrated_skeletons() if self._ids() else []):
            btn = QPushButton(text)
            btn.setToolTip("Take this skeleton as it is, and compare it with what this trial measures")
            btn.clicked.connect(lambda _=False, s=skeleton_id, p=path: self._run_use(s, p))
            self._use_box.addWidget(btn, alignment=Qt.AlignmentFlag.AlignLeft)

    def _run_measure(self) -> None:
        if not self._ids():
            return
        (trial_id, person_id), exclude, path = self._ids(), tuple(self._excluded), self._session_path

        def job(session, registry):
            subject = measure.load_subject(session, path, trial_id, person_id, exclude=exclude)
            return measure.measure_body(session, registry, subject)

        self._start("Measuring the body", job, self._measured)

    def _measured(self, result: measure.Measurement) -> None:
        self._pending = result
        self._status.setText(f"Measured in {time.monotonic() - self._started:.1f} s. Not saved until you accept.")
        self._show_body(self._results().get("body"))

    def _run_use(self, skeleton_id: str, source: str | None) -> None:
        if not self._ids():
            return
        (trial_id, person_id), exclude, path = self._ids(), tuple(self._excluded), self._session_path

        def job(session, registry):
            subject = measure.load_subject(session, path, trial_id, person_id, exclude=exclude)
            try:
                return measure.compare_skeleton(session, registry, subject, skeleton_id, source)
            except LookupError:
                return (skeleton_id,)  # its session is not known: ask for it

        self._start("Comparing the skeleton with this trial", job, self._compared)

    def _compared(self, result) -> None:
        if isinstance(result, tuple):
            chosen, _ = QFileDialog.getOpenFileName(
                self, "Choose the session this skeleton was calibrated in", str(Path(self._session_path).parent),
                "Session databases (*.db)")
            if chosen and chosen not in self._other_sessions:
                self._other_sessions.insert(0, chosen)
                self._run_use(result[0], chosen)
            else:
                self._status.setText("The skeleton's calibration was not found; nothing was changed.")
            return
        self._pending = result
        self._status.setText(f"Compared in {time.monotonic() - self._started:.1f} s. Not saved until you accept.")
        self._show_body(self._results().get("body"))

    def _show_body(self, row: sqlite3.Row | None) -> None:
        """The result waiting to be accepted, else the stored one."""
        pending = self._pending
        self._accept_btn.setEnabled(pending is not None)
        self._export_id = row["id"] if pending is None and row is not None and row["accepted_at"] else None
        self._export_btn.setEnabled(self._export_id is not None)
        self._figure.clear()
        self._time_line = None
        dimensions, comparison, keypoints, title = None, None, [], "No body result yet."
        if isinstance(pending, measure.Measurement):
            dimensions, keypoints = pending.dimensions, pending.keypoints
            title = f"<b>Measured on this trial</b> (from {pending.base_name}), not saved."
        elif isinstance(pending, measure.Comparison):
            comparison = pending.rows
            keypoints = _keypoint_rows(pending.models)
            title = (f"<b>{pending.skeleton_name}</b> against this trial's keypoint medians, not saved. "
                     "A large difference means a changed person or a wrong choice.")
        elif row is not None:
            metrics = json.loads(row["metrics_json"])
            dimensions, comparison = metrics.get("dimensions"), metrics.get("comparison")
            keypoints = _keypoint_rows(bc.load_keypoint_models(self._conn, row["id"]))
            title = (f"<b>Saved result</b> of {row['created_at'][:16].replace('T', ' ')} UTC"
                     + ("" if row["accepted_at"] else ", not accepted") + ". Measure again to see the charts.")
        self._body_title.setText(title)

        table = self._dim_table
        table.blockSignals(True)
        if dimensions is not None:
            headers = ["Dimension", "Length mm", "Spread mm", "Uncertain mm", "Left − right", "Default mm",
                       "Change mm", "Flags"]
            # Recomputed here so that results stored without the flag show it too.
            skeleton_id = pending.base_id if pending is not None else row["skeleton_id"]
            odd = bc.disproportionate({d["dimension"]: d["length_mm"] / 1000 for d in dimensions},
                                      bc.skeleton_lengths(measure.root_skeleton(self._conn, self._registry, skeleton_id)))
            flags = [", ".join(f for f, on in (("unstable", d["unstable"]),
                                               ("out of proportion", d["dimension"] in odd)) if on)
                     for d in dimensions]
            rows = [[d["dimension"], _mm(d["length_mm"]), _mm(d["chunk_spread_mm"]), _mm(d.get("uncertainty_mm")),
                     _mm(d["left_right_mm"], True),
                     _mm(d["default_mm"]), _mm(d["change_mm"], True), flag]
                    for d, flag in zip(dimensions, flags)]
            colours = [_WARN if flag else None for flag in flags]
        else:
            headers = ["Dimension", "This trial mm", "Skeleton mm", "Difference mm", "Spread mm"]
            rows = [[d["dimension"], _mm(d["trial_mm"]), _mm(d["skeleton_mm"]), _mm(d["difference_mm"], True),
                     _mm(d["chunk_spread_mm"])] for d in comparison or []]
            colours = None
        table.setRowCount(0)
        table.setColumnCount(len(headers))
        table.setHorizontalHeaderLabels(headers)
        _fill(table, rows, colours)
        table.blockSignals(False)
        table.setVisible(bool(rows))

        worst = sorted((k for k in keypoints if k["worst_bin_spread_mm"] is not None),
                       key=lambda k: -k["worst_bin_spread_mm"])[:5]
        self._keypoint_summary.setText(
            f"Keypoint model: {len(keypoints)} keypoints. Largest spread by view direction: "
            + ", ".join(f"{k['keypoint']} {k['worst_bin_spread_mm']:.0f} mm" for k in worst) + "."
            if keypoints else "")
        self._canvas.setVisible(isinstance(pending, measure.Measurement))
        if isinstance(pending, measure.Measurement):
            table.setCurrentCell(0, 0)
            self._draw_chart(0)

    def _draw_chart(self, row: int) -> None:
        """The selected dimension's keypoint distance over the trial, with its other side."""
        m = self._pending
        if not isinstance(m, measure.Measurement) or not 0 <= row < len(m.dimensions):
            return
        name = m.dimensions[row]["dimension"]
        names = [name[:-1] + "L", name[:-1] + "R"] if name.endswith((".L", ".R")) else [name]
        self._figure.clear()
        ax = self._figure.add_subplot(111)
        t = m.times - m.times[0]
        for n, colour in zip(names, ("#1f6fb2", "#d9731a")):
            if n not in m.distances:
                continue
            values = m.distances[n] * 1000
            ax.plot(t, values, color=colour, lw=0.6, alpha=0.5)
            if np.isfinite(values).any():
                ax.axhline(np.nanmedian(values), color=colour, lw=1.2, label=f"{n} median")
        ax.axhline(m.default_keypoint_mm[name], color="#777", ls="--", lw=1, label="base skeleton")
        seen = np.concatenate([m.distances[n] for n in names if n in m.distances]) * 1000
        if np.isfinite(seen).any():
            low, high = np.nanpercentile(seen, [1, 99])
            pad = max(high - low, 20) * 0.3
            ax.set_ylim(min(low, m.default_keypoint_mm[name]) - pad, max(high, m.default_keypoint_mm[name]) + pad)
        ax.set_title(f"{name}: distance between its keypoints", fontsize=9)
        ax.set_xlabel("s from the trial's start", fontsize=8)
        ax.set_ylabel("mm", fontsize=8)
        ax.tick_params(labelsize=8)
        ax.legend(fontsize=7, loc="upper right")
        self._time_line = ax.axvline(0, color="black", lw=1, visible=False)
        self._mark_time(self._views_time)
        self._canvas.draw_idle()

    def _chart_clicked(self, event) -> None:
        if event.inaxes is None or not isinstance(self._pending, measure.Measurement):
            return
        t = float(self._pending.times[0] + event.xdata)
        self._views_btn.setChecked(True)
        if self._video is not None:
            self._video.seek(t)  # emits no time_changed
            self._mark_time(t)

    def _mark_time(self, t: float | None) -> None:
        """Move the chart's mark of the time the camera views show."""
        self._views_time = t
        if t is None or self._time_line is None or not isinstance(self._pending, measure.Measurement):
            return
        self._time_line.set_xdata([t - self._pending.times[0]] * 2)
        self._time_line.set_visible(True)
        self._canvas.draw_idle()

    def _accept(self) -> None:
        pending = self._pending
        if pending is None:
            return
        try:
            if isinstance(pending, measure.Measurement):
                skeleton_id, calibration_id = measure.accept_measurement(self._conn, self._registry, pending)
            else:
                calibration_id = measure.accept_used(self._conn, self._registry, pending)
        except (OSError, ValueError, sqlite3.Error) as exc:
            QMessageBox.critical(self, "Not saved", str(exc))
            return
        self._pending = None
        person = self._person_combo.currentText()
        answer = QMessageBox.question(
            self, "Use this skeleton?", f"Use this skeleton as the default for {person} in this session?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No, QMessageBox.StandardButton.Yes)
        if answer == QMessageBox.StandardButton.Yes:
            use_in_session(self._conn, calibration_id)
            self._status.setText(f"Saved. Run tracker now preselects this skeleton for {person}.")
        else:
            self._status.setText(f"Saved. {person}'s default skeleton is unchanged.")
        self._show_all()
        self._set_busy(self.busy)  # the pose button of open views needs the accepted result
        self.data_changed.emit()

    def _export_dimensions(self) -> None:
        path, _ = QFileDialog.getSaveFileName(
            self, "Export dimensions", f"{self._person_combo.currentText()}.subject-dimensions.json",
            "Subject dimensions (*.json)")
        if not path:
            return
        try:
            data = subject_dimensions.export_dimensions(self._conn, self._registry, self._export_id)
            subject_dimensions.write_dimensions(path, data)
        except (OSError, ValueError) as exc:
            QMessageBox.critical(self, "Not exported", str(exc))
            return
        self._status.setText(f"Dimensions written to {path}")

    # ------------------------------------------------------------------
    # Camera views
    # ------------------------------------------------------------------

    def _show_views(self, shown: bool) -> None:
        self._views_pane.setVisible(shown)
        self._views_btn.setText("Hide camera views" if shown else "Show camera views")
        if shown and self._video is None:
            self._build_views()

    def _build_views(self) -> None:
        from app.ui.content_panels import PersonCropGridWidget

        if not self._ids():
            return
        trial_id, person_id = self._ids()
        trial = self._conn.execute("SELECT * FROM trials WHERE id = ?", (trial_id,)).fetchone()
        try:
            sequence_id = pose_sequence(self._conn, trial, person_id)["id"]
        except ValueError as exc:
            self._status.setText(str(exc))
            return
        self._sequence_id = sequence_id
        self._overlay_combo = QComboBox()
        self._pose_btn = QPushButton("Make the calibration pose")
        self._pose_btn.setToolTip("Fit the accepted skeleton to every frame of this trial, to see it on the cameras")
        self._pose_btn.clicked.connect(self._run_pose)
        bar = QWidget()
        row = QHBoxLayout(bar)
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(self._overlay_combo, stretch=1)
        row.addWidget(self._pose_btn)
        self._video = PersonCropGridWidget(self._conn, sequence_id)
        self._video.seek(trial["time_start_s"])
        self._video.time_changed.connect(self._mark_time)
        self._mark_time(trial["time_start_s"])
        self._overlay_combo.currentIndexChanged.connect(
            lambda _: self._video.set_tracking_run(self._overlay_combo.currentData()))
        self._views_layout.addWidget(bar)
        self._views_layout.addWidget(self._video, stretch=1)
        self._splitter.setSizes([self.width() // 2, self.width() // 2])
        self._list_overlays()
        self._set_busy(self.busy)

    def _list_overlays(self) -> None:
        """Offer the calibration poses and tracking runs of the sequence; show the newest calibration pose."""
        runs = self._conn.execute(
            "SELECT r.id, r.ran_at, r.posetrak_version, s.name FROM tracking_runs r "
            "LEFT JOIN skeletons s ON s.id = r.skeleton_id "
            "WHERE r.observation_sequence_id = ? ORDER BY r.ran_at DESC, r.rowid DESC",
            (self._sequence_id,)).fetchall()
        poses = [(f"Calibration pose: {r['name'] or '?'}", r) for r in runs
                 if (r["posetrak_version"] or "").startswith(CALIBRATION_POSE_VERSION)]
        tracked = [(f"Tracking run: {r['name'] or '?'}", r) for r in runs
                   if not (r["posetrak_version"] or "").startswith(CALIBRATION_POSE_VERSION)]
        combo = self._overlay_combo
        combo.blockSignals(True)
        combo.clear()
        combo.addItem("No skeleton overlay", None)
        for text, r in poses + tracked:
            combo.addItem(f"{text}, {str(r['ran_at'])[:16].replace('T', ' ')}", r["id"])
        combo.blockSignals(False)
        combo.setCurrentIndex(1 if poses else 0)

    def _run_pose(self) -> None:
        if not self._ids():
            return
        (trial_id, person_id), exclude, path = self._ids(), tuple(self._excluded), self._session_path

        def job(session, registry):
            subject = measure.load_subject(session, path, trial_id, person_id, exclude=exclude)
            skeleton_id, _, pose = measure.make_pose(session, registry, subject)
            return measure.store_pose(session, registry, subject, skeleton_id, pose)

        self._start("Making the calibration pose", job, self._posed)

    def _posed(self, run_id: str) -> None:
        self._status.setText(f"Calibration pose made in {time.monotonic() - self._started:.1f} s.")
        if self._video is not None:
            self._list_overlays()
        self._show_all()  # the Markers step needs the pose
        self.data_changed.emit()

    def _drop_views(self) -> None:
        if self._video is not None:
            self._video.shutdown()
            self._video = None
        self._views_time = None
        while self._views_layout.count():
            self._views_layout.takeAt(0).widget().deleteLater()
        self._views_btn.setChecked(False)

    # ------------------------------------------------------------------
    # Background work
    # ------------------------------------------------------------------

    def _start(self, what: str, job: Callable, then: Callable) -> None:
        self._started, self._what = time.monotonic(), what
        self._set_busy(True)
        self._tick()
        worker = _Worker(self._session_path, self._registry_path, job, self)

        def done(result, error: str) -> None:
            self._worker = None
            self._set_busy(False)
            if error:
                self._status.setText(f"{what} failed: {error}")
            else:
                then(result)

        worker.done.connect(done)
        self._worker = worker
        worker.start()

    @property
    def busy(self) -> bool:
        return self._worker is not None

    def cancelled(self) -> bool:
        """Whether the work in progress is to stop, asked by it: the window is closing."""
        return QThread.currentThread().isInterruptionRequested()

    def show_fine_timing(self, text: str, _share: float) -> None:
        """Show how far the fine timing is that the work in progress waits for."""
        self._waiting = text
        if self.busy:
            self._tick()

    def _tick(self) -> None:
        self._status.setText(f"{self._waiting} · " * bool(self._waiting) + f"{self._what}… {time.monotonic() - self._started:.0f} s")

    def _set_busy(self, busy: bool) -> None:
        self._progress.setVisible(busy)
        self._clock.start() if busy else self._clock.stop()
        for widget in (self._trial_combo, self._person_combo):
            widget.setEnabled(not busy)
        for i in range(self._use_box.count()):
            self._use_box.itemAt(i).widget().setEnabled(not busy)
        for widget in (self._check_btn, self._measure_btn):
            widget.setEnabled(not busy and self._ids() is not None)
        if self._video is not None:
            self._pose_btn.setEnabled(not busy and accepted_calibration(self._conn, self._ids()[1], "body") is not None)
        self._accept_btn.setEnabled(not busy and self._pending is not None)
        self._export_btn.setEnabled(not busy and self._export_id is not None)
        self._markers.set_busy(busy)

    def done(self, result: int) -> None:  # every way a dialog closes
        if self._worker is not None:
            self._worker.done.disconnect()
            self._worker.requestInterruption()
            self._worker.wait()
            self._worker = None
        if self._video is not None:
            self._video.shutdown()
        self._markers.shutdown()
        super().done(result)


def _keypoint_rows(models: list[bc.KeypointModel]) -> list[dict]:
    """The name and worst view spread of stored keypoint models."""
    return [{"keypoint": k.name,
             "worst_bin_spread_mm": float(np.nanmax(k.spread)) * 1000 if np.isfinite(k.spread).any() else None}
            for k in models]
