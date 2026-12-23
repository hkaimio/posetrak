# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""Steps 3-5 of the Subject calibration window: dots, markers and their use.

Design: ``docs/roadmap/features/subject-calibration/design.md`` (section 2, items 6-8). The pages read
everything from the session; the library is :mod:`posetrak.subject.markers`.

* **3 Dots**: the dot detection covering the trial (an existing one is used), "Detect dots…" opens the
  dot detection window on the trial, and "Make a mask…" the mask window on the calibration pose. A mask is
  optional: without one, the dots near a slot are the person's.
* **4 Markers**: "Fit markers" runs the window fit on the calibration pose, the refit and the
  cross-validated score in the background, and lists only the slots that are not sure, with the reason.
  "Open in the dot view" shows the trial's dots with Showing: Calibration; each decision made there is
  picked up within a few seconds and refits in the background, with the score shown anew.
* **5 Use**: after Accept, "Use this skeleton with its dot slots for <person> in this session?", Yes by
  default, as after the body step.
"""

from __future__ import annotations

import json
import sqlite3
import time

from PySide6.QtCore import QObject, Qt, QTimer
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QCheckBox, QHBoxLayout, QLabel, QMessageBox, QPushButton, QVBoxLayout, QWidget,
)

from app.fine_timing import FineTiming, SkipButton
from posetrak.subject import markers
from posetrak.subject.calibrations import latest_results, use_in_session

_UNSURE = QColor("#ffedc2")
POLL_MS = 3000          # how often the markers page looks for new decisions


def _px(spread: dict | None) -> str:
    if not spread or spread.get("median") is None:
        return ""
    return f"{spread['median']:.1f} ({spread['p10']:.1f}-{spread['p90']:.1f})"


def _share(spread: dict | None) -> str:
    if not spread or spread.get("median") is None:
        return ""
    return f"{spread['median']:.0%} ({spread['p10']:.0%}-{spread['p90']:.0%})"


def score_text(overall: dict) -> str:
    """The cross-validated score in one sentence."""
    px, near = overall.get("px", {}), overall.get("nearest", {})
    if px.get("median") is None:
        return "No labelled dots to score yet."
    return (f"Cross-validated over {px['n']} folds, each a part of the trial left out: "
            f"{px['median']:.1f} px from the slot "
            f"(folds {px['p10']:.1f}-{px['p90']:.1f}), nearest slot right for {near['median']:.0%} "
            f"of the tracklets (folds {near['p10']:.0%}-{near['p90']:.0%}).")


class MarkerSteps(QObject):
    """The pages of steps 3-5, driven by the :class:`~app.ui.subject_calibration_window.SubjectCalibrationWindow`
    *window* (its connections, the person and trial chosen, its background worker and status line)."""

    def __init__(self, window) -> None:
        super().__init__(window)
        self.w = window
        self._inputs: markers.Inputs | None = None
        self._why: str | None = None          # why the inputs cannot be read
        self._stamp: tuple | None = None      # (trial and person, decisions) the shown result was fitted with
        self._tools: list = []                # windows opened from here
        self._dot_window = None
        self._fine_timing = FineTiming()
        self._fine_timing.waiting.connect(window.show_fine_timing)
        self.skip_button = SkipButton(self._fine_timing, "Go on with quick timing")
        self._poll = QTimer(self)
        self._poll.setInterval(POLL_MS)
        self._poll.timeout.connect(self._look_for_decisions)
        self.dots_page, self.markers_page, self.use_page = self._build_dots(), self._build_markers(), self._build_use()

    def pages(self) -> list[QWidget]:
        return [self.dots_page, self.markers_page, self.use_page]

    # --- layout -------------------------------------------------------------------------------------

    def _build_dots(self) -> QWidget:
        page = QWidget()
        v = QVBoxLayout(page)
        self._dots_text = QLabel()
        self._dots_text.setWordWrap(True)
        self._dots_text.setTextFormat(Qt.TextFormat.RichText)
        v.addWidget(self._dots_text)
        row = QHBoxLayout()
        self._detect_btn = QPushButton("Detect dots…")
        self._detect_btn.setToolTip("Open the dot detection window on this trial")
        self._detect_btn.clicked.connect(self._detect_dots)
        self._mask_btn = QPushButton("Make a mask from the calibration pose…")
        self._mask_btn.setToolTip("Optional: only dots on the person's mask are then the person's")
        self._mask_btn.clicked.connect(self._make_mask)
        row.addWidget(self._detect_btn)
        row.addWidget(self._mask_btn)
        row.addStretch()
        v.addLayout(row)
        v.addStretch()
        go = QHBoxLayout()
        go.addStretch()
        self._to_markers = QPushButton("Continue to Markers")
        self._to_markers.clicked.connect(lambda: self.w._steps.setCurrentRow(3))
        go.addWidget(self._to_markers)
        v.addLayout(go)
        return page

    def _build_markers(self) -> QWidget:
        from app.ui.subject_calibration_window import _table

        page = QWidget()
        v = QVBoxLayout(page)
        row = QHBoxLayout()
        self._fit_btn = QPushButton("Fit markers")
        self._fit_btn.setToolTip("Find the dots' slots on the calibration pose, refit them and score them")
        self._fit_btn.clicked.connect(lambda: self.run_fit(again=self._result() is not None))
        self._view_btn = QPushButton("Open in the dot view")
        self._view_btn.setToolTip("Decide the unsure slots' dots; each decision refits in the background")
        self._view_btn.clicked.connect(self.open_dot_view)
        row.addWidget(self._fit_btn)
        row.addWidget(self._view_btn)
        row.addStretch()
        self._all_box = QCheckBox("All slots")
        self._all_box.toggled.connect(lambda _on: self._show_result())
        row.addWidget(self._all_box)
        v.addLayout(row)
        self._markers_title = QLabel()
        self._markers_title.setWordWrap(True)
        v.addWidget(self._markers_title)
        self._score = QLabel()
        self._score.setWordWrap(True)
        v.addWidget(self._score)
        self._slot_table = _table(["Slot", "Bone", "Why unsure", "Held-out px (folds)", "Nearest (folds)",
                                   "Cameras", "Labelled"])
        v.addWidget(self._slot_table, stretch=1)
        self._live = QLabel()
        self._live.setWordWrap(True)
        v.addWidget(self._live)
        go = QHBoxLayout()
        go.addStretch()
        self._accept_btn = QPushButton("Accept")
        self._accept_btn.clicked.connect(self._accept)
        go.addWidget(self._accept_btn)
        v.addLayout(go)
        return page

    def _build_use(self) -> QWidget:
        page = QWidget()
        v = QVBoxLayout(page)
        self._use_text = QLabel()
        self._use_text.setWordWrap(True)
        v.addWidget(self._use_text)
        row = QHBoxLayout()
        self._use_btn = QPushButton("Use it")
        self._use_btn.clicked.connect(self._use)
        row.addWidget(self._use_btn)
        row.addStretch()
        v.addLayout(row)
        v.addStretch()
        return page

    # --- state --------------------------------------------------------------------------------------

    def _result(self) -> sqlite3.Row | None:
        ids = self.w._ids()
        return latest_results(self.w._conn, *ids).get("markers") if ids else None

    def _load(self) -> None:
        self._inputs, self._why = None, None
        ids = self.w._ids()
        if ids is None:
            return
        try:
            self._inputs = markers.load_inputs(self.w._conn, *ids)
        except ValueError as exc:
            self._why = str(exc)

    def states(self) -> list[str]:
        """The state lines of steps 3, 4 and 5 for the step list."""
        self._load()
        inp, result = self._inputs, self._result()
        if inp is None:
            return ["needs an accepted body"] * 2 + ["not done"]
        dots = "found" if inp.dot_run else "not detected"
        if result is None:
            fitted = "not done"
        else:
            unsure = len(json.loads(result["metrics_json"]).get("unsure", {}))
            fitted = ("accepted" if result["accepted_at"] else f"{unsure} unsure") + (
                ", out of date (body changed)" if result["parent_id"] != inp.body_id else "")
        used = self.in_use(result)
        return [dots, fitted, "in use" if used else "not in use"]

    def in_use(self, result: sqlite3.Row | None) -> bool:
        if result is None or not result["accepted_at"]:
            return False
        return self.w._conn.execute("SELECT 1 FROM capture_persons WHERE default_calibration_id = ?",
                                    (result["id"],)).fetchone() is not None

    def refresh(self) -> None:
        """Show the stored state on all three pages."""
        if self._inputs is None and self._why is None:
            self._load()
        self._show_dots()
        self._show_result()
        self._show_use()
        self.set_busy(self.w.busy)

    def page_shown(self, index: int) -> None:
        """Called with the stack's index when the step list changes page."""
        if index == 3 and self._result() is not None:
            if self._stamp is None or self._stamp[0] != self.w._ids():
                self._stamp = self._current_stamp()
            self._poll.start()
        else:
            self._poll.stop()

    def _current_stamp(self) -> tuple:
        """(trial and person, the state of their decisions)."""
        inp = self._inputs
        return self.w._ids(), markers.decisions_stamp(self.w._conn, inp.trial_id, inp.dot_run) if inp else ()

    # --- step 3 -------------------------------------------------------------------------------------

    def _show_dots(self) -> None:
        inp = self._inputs
        if inp is None:
            self._dots_text.setText(self._why or "")
            return
        conn = self.w._conn
        lines = []
        if inp.dot_run:
            row = conn.execute("SELECT created_at FROM detection_runs WHERE id = ?", (inp.dot_run,)).fetchone()
            lines.append(f"<b>Dots:</b> the dot detection of {str(row[0])[:16].replace('T', ' ')} covers the trial "
                         "and is used.")
        else:
            lines.append("<b>Dots:</b> no dot detection covers the whole trial. Detect dots on it.")
        if inp.pose_run:
            lines.append("<b>Calibration pose:</b> made with the accepted body.")
        else:
            lines.append("<b>Calibration pose:</b> none with the accepted body. Make it with \"Show camera views\", "
                         "\"Make the calibration pose\".")
        if inp.seg_run:
            name = conn.execute("SELECT name FROM seg_quality_runs WHERE id = ?", (inp.seg_run,)).fetchone()
            lines.append(f"<b>Mask:</b> {name[0] if name and name[0] else 'a mask run'} covers the trial; only dots on "
                         "it are the person's.")
        else:
            lines.append("<b>Mask:</b> none (optional). The dots near a slot are taken as the person's.")
        self._dots_text.setText("<br>".join(lines))

    def _detect_dots(self) -> None:
        from app.ui.dot_detection_window import open_dot_detection

        if self._inputs is None:
            return
        window = open_dot_detection(self.w._conn, self.w._session_path, self._inputs.trial_id, self.w)
        window.auto_propose = False         # the calibration makes its own proposals from the fitted placements
        window.run_finished.connect(lambda _run: self.after_tool())
        self._keep(window)

    def _make_mask(self) -> None:
        from app.ui.marker_windows import open_mask_from_pose

        inp = self._inputs
        if inp is None:
            return
        window = open_mask_from_pose(self.w._conn, inp.capture_id, self.w, subject_id=inp.person_id,
                                     time_range=(inp.t0, inp.t1), trial_id=inp.trial_id,
                                     pose_run=inp.pose_run)
        if window is not None:
            window.job_finished.connect(lambda _r: self.after_tool())
            self._keep(window)

    def _keep(self, window) -> None:
        self._tools.append(window)
        window.destroyed.connect(lambda *_: self._tools.remove(window) if window in self._tools else None)
        window.show()

    def after_tool(self) -> None:
        """A tool window stored something: read the inputs again."""
        self._load()
        self.w._show_all()

    # --- step 4 -------------------------------------------------------------------------------------

    def run_fit(self, again: bool = False) -> None:
        """Fit (with *again*, from the window fit on) in the background."""
        self._load()
        inp = self._inputs
        if inp is None or self.w.busy:
            return
        if (why := inp.missing()) is not None:
            self.w._status.setText(why)
            return
        stamp = self._current_stamp()

        fine_timing, cancelled = self._fine_timing, self.w.cancelled

        def job(session, registry):
            fine_timing.of_dots(session, inp.dot_run, inp.t0, inp.t1, cancelled)
            return markers.fit_markers(session, registry, markers.load_inputs(session, inp.trial_id, inp.person_id),
                                       again=again, cancelled=cancelled)

        self._poll.stop()
        self.w._start("Fitting the markers" if again or self._result() is None else "Refitting after the decisions",
                      job, lambda result: self._fitted(result, stamp))

    def _fitted(self, result: markers.MarkerFit, stamp: tuple) -> None:
        self._stamp = stamp
        unsure = len(result.metrics["unsure"])
        self.w._status.setText(f"Markers fitted in {time.monotonic() - self.w._started:.0f} s: {unsure} slots unsure. "
                               "Not used until you accept.")
        self.w._show_all()
        self.w.data_changed.emit()
        if self._dot_window is not None:
            self._dot_window.view.show_source("calibration")
        if self.w._steps.currentRow() == 3:
            self._poll.start()

    def _look_for_decisions(self) -> None:
        if self.w.busy or self._inputs is None or self._result() is None:
            return
        now = self._current_stamp()
        if self._stamp is None or now[0] != self._stamp[0]:      # another trial or person since
            self._stamp = now
        elif now != self._stamp:
            self.run_fit(again=False)

    def _show_result(self) -> None:
        row = self._result()
        table = self._slot_table
        if row is None:
            missing = self._inputs.missing() if self._inputs is not None else None
            self._markers_title.setText(self._why or (f"Not fitted yet: {missing}." if missing else "Not fitted yet."))
            self._score.setText("")
            table.setRowCount(0)
            self._live.setText("")
            return
        from app.ui.subject_calibration_window import _fill

        metrics = json.loads(row["metrics_json"])
        labels = metrics.get("labels", {})
        state = "accepted" if row["accepted_at"] else "not accepted"
        self._markers_title.setText(
            f"<b>Fitted {row['created_at'][:16].replace('T', ' ')} UTC</b>, {state}: {len(metrics['slots'])} slots, "
            f"{len(metrics['unsure'])} not sure. Learnt from {labels.get('human', 0)} decided tracklets and "
            f"{labels.get('sure', 0)} sure proposals.")
        self._score.setText(score_text(metrics["overall"]))
        shown = [s for s in metrics["slots"] if self._all_box.isChecked() or s["unsure"]]
        shown.sort(key=lambda s: (not s["unsure"], s["slot"]))
        _fill(table, [[s["slot"], s["bone"], ", ".join(markers.REASONS[r] for r in s["unsure"]), _px(s["px"]),
                       _share(s["nearest"]), "" if s["cameras"] is None else str(s["cameras"]),
                       "" if s["tracklets"] is None else str(s["tracklets"])] for s in shown],
              [_UNSURE if s["unsure"] else None for s in shown])
        self._live.setText("Decisions made in the dot view refit the markers in the background."
                           if not row["accepted_at"] else "")

    def open_dot_view(self) -> None:
        """The dot view of the trial's dots in a window of its own, showing the calibration."""
        from app.ui.dot_view import DotView, data_for, warm_clock

        inp = self._inputs
        if inp is None or inp.dot_run is None:
            return
        if self._dot_window is not None:
            self._dot_window.raise_()
            self._dot_window.activateWindow()
            return
        try:
            data = data_for(self.w._conn, inp.trial_id, inp.dot_run)
            warm_clock(data)
            view = DotView(data)
        except (ValueError, OSError, KeyError, sqlite3.Error) as exc:
            self.w._status.setText(f"The dot view cannot be opened: {exc}")
            return
        holder = _DotWindow(view, f"Dots: {inp.person_name}, calibration trial", self.w)
        holder.destroyed.connect(lambda *_: setattr(self, "_dot_window", None))
        self._dot_window = holder
        view.show_source("calibration")
        view.refit_box.setChecked(False)     # this window refits and stores the markers after each decision
        view.refit_box.hide()
        holder.show()

    def _accept(self) -> None:
        row = self._result()
        if row is None:
            return
        markers.accept(self.w._conn, row["id"])
        person = self.w._person_combo.currentText()
        answer = QMessageBox.question(
            self.w, "Use this skeleton?", f"Use this skeleton with its dot slots as the default for {person} in this session?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No, QMessageBox.StandardButton.Yes)
        if answer == QMessageBox.StandardButton.Yes:
            use_in_session(self.w._conn, row["id"])
            self.w._status.setText(f"Saved. Run tracker now preselects the skeleton with dot slots for {person}.")
        else:
            self.w._status.setText(f"Saved. {person}'s default skeleton is unchanged.")
        self.w._show_all()
        self.w._steps.setCurrentRow(4)
        self.w.data_changed.emit()

    # --- step 5 -------------------------------------------------------------------------------------

    def _show_use(self) -> None:
        row = self._result()
        person = self.w._person_combo.currentText()
        if row is None or not row["accepted_at"]:
            self._use_text.setText("Accept the markers (step 4) first.")
            self._use_btn.setEnabled(False)
            return
        name = self.w._conn.execute("SELECT name FROM skeletons WHERE id = ?", (row["skeleton_id"],)).fetchone()
        skeleton = name[0] if name else "the skeleton"
        if self.in_use(row):
            self._use_text.setText(f"<b>{skeleton}</b> is {person}'s skeleton in this session. Run tracker "
                                   "preselects it.")
            self._use_btn.setEnabled(False)
        else:
            self._use_text.setText(f"Use <b>{skeleton}</b>, the body with its dot slots, for {person} in this session?")
            self._use_btn.setEnabled(not self.w.busy)

    def _use(self) -> None:
        row = self._result()
        if row is None or not row["accepted_at"]:
            return
        use_in_session(self.w._conn, row["id"])
        self.w._status.setText(f"Run tracker now preselects the skeleton with dot slots for "
                               f"{self.w._person_combo.currentText()}.")
        self.w._show_all()
        self.w.data_changed.emit()

    # --- shared ---------------------------------------------------------------------------------------

    def set_busy(self, busy: bool) -> None:
        inp, row = self._inputs, self._result()
        ready = inp is not None and inp.missing() is None
        self._detect_btn.setEnabled(not busy and inp is not None)
        self._mask_btn.setEnabled(not busy and inp is not None and inp.pose_run is not None)
        self._fit_btn.setEnabled(not busy and ready)
        self._fit_btn.setText("Fit markers again" if row is not None else "Fit markers")
        self._view_btn.setEnabled(not busy and row is not None)
        self._accept_btn.setEnabled(not busy and row is not None and not row["accepted_at"])
        self._to_markers.setEnabled(inp is not None)

    def shutdown(self) -> None:
        self._poll.stop()
        if self._dot_window is not None:
            self._dot_window.close()
        for window in list(self._tools):
            window.close()


class _DotWindow(QWidget):
    """The dot view in a window of its own."""

    def __init__(self, view, title: str, parent: QWidget) -> None:
        super().__init__(parent, Qt.WindowType.Window)
        self.view = view
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.setWindowTitle(title)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(view)
        self.resize(1400, 900)

    def closeEvent(self, event) -> None:
        if not self.view.confirm_close():
            event.ignore()
            return
        self.view.shutdown()
        super().closeEvent(event)
