# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""The camera positions step's panel: use a calibration of the session, or make a new one.

``use_with_question`` is the one way a screen gives a capture a calibration: it asks what has
to be asked (have the cameras moved, which tracking runs keep the calibration being
replaced, consent for an unverified lens calibration) and then makes the capture use it.
"""

from __future__ import annotations

import sqlite3
from dataclasses import replace
from enum import Enum
from html import escape

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from app.ui.capture_steps import set_primary, tone_colour
from posetrak.db.calibrations import (
    Calibration,
    UsePlan,
    calibrations_for_capture,
    local_time,
    plan_use,
    rename_calibration,
    use_calibration,
)
from posetrak.db.capture_status import TimingKind, TimingStatus

_RUNS_NAMED = 8
_ROW_HEIGHT, _ROWS_SHOWN = 24, 4  # the list scrolls beyond this, to leave height for the pictures


def _floor(calibration: Calibration) -> str:
    return {True: "floor", False: "no floor", None: "floor unknown"}[calibration.floor]


def _described(calibration: Calibration) -> str:
    return (f"{escape(calibration.name)} · {calibration.covered} of {calibration.cameras} "
            f"cameras · {_floor(calibration)}")


class UseCalibrationDialog(QDialog):
    """The questions of one :class:`UsePlan`; accepting answers them all."""

    def __init__(self, plan: UsePlan, *, made_here: bool = False, note: str = "",
                 parent: QWidget | None = None) -> None:
        super().__init__(parent)
        new, current = plan.new, plan.current
        self.setWindowTitle("Replace the camera calibration?" if current
                            else "Use this calibration?")
        self.setMinimumWidth(520)
        layout = QVBoxLayout(self)
        amber = tone_colour(self.palette(), "todo")

        def say(html: str, colour: str = "") -> None:
            label = QLabel(f"<span style='color:{colour}'>{html}</span>" if colour else html)
            label.setTextFormat(Qt.TextFormat.RichText)
            label.setWordWrap(True)
            layout.addWidget(label)

        if current:
            say(f"<b>In use:</b> {_described(current)}<br><b>New:</b> {_described(new)}")
        coverage = f"It places {new.covered} of this capture's {new.cameras} cameras."
        if plan.ask_moved:
            source = (f"was calculated from <b>{escape(new.source_capture)}</b>"
                      if new.source_capture else "was not recorded as calculated from any capture")
            when = local_time(new.calibrated_at)
            dated = "" if when in new.name else f" ({when})"  # a default name holds it already
            say(f"<b>{escape(new.name)}</b>{dated} {source}. {coverage}")
            say("<b>Have the cameras moved since then?</b>")
            say("The application does not check saved stage markers against a calibration, so "
                "it cannot tell." if plan.session_has_stage_markers else
                "No stage markers are saved in this session, so this cannot be checked.")
        elif new.covered < new.cameras:
            say(coverage, amber)
        if current:
            runs = plan.affected_runs
            if runs:
                listed = "<br>".join(escape(r.describe()) for r in runs[:_RUNS_NAMED])
                if len(runs) > _RUNS_NAMED:
                    listed += f"<br>and {len(runs) - _RUNS_NAMED} more"
                one = len(runs) == 1
                say(f"<b>{len(runs)} tracking run{'' if one else 's'} of this capture "
                    f"{'was' if one else 'were'} made with the one in use:</b><br>{listed}")
                say(f"{'It keeps' if one else 'They keep'} that calibration. Old and new "
                    "results are then in different world frames.", amber)
            else:
                say("No tracking run of this capture was made with the one in use.")
            if plan.current_has_stage_markers:
                say("Stage markers saved from the calibration in use stay in its frame.")
        if note:
            say(escape(note), amber)
        if made_here:
            say("The new calibration is saved in the session either way.")

        self.consent = QCheckBox("Use anyway: lens calibration is not verified.")
        self.consent.setVisible(plan.needs_consent)
        layout.addWidget(self.consent)

        buttons = QDialogButtonBox()
        if plan.ask_moved:
            text = "Not moved: replace" if current else "Not moved: use it"
        else:
            text = "Replace" if current else "Use"
        self.accept_button = buttons.addButton(text, QDialogButtonBox.ButtonRole.AcceptRole)
        self.cancel_button = buttons.addButton(QDialogButtonBox.StandardButton.Cancel)
        self.accept_button.setAutoDefault(False)
        self.cancel_button.setDefault(True)  # Enter changes nothing
        self.accept_button.setEnabled(not plan.needs_consent)
        self.consent.toggled.connect(self.accept_button.setEnabled)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)


def use_with_question(
    parent: QWidget | None,
    conn: sqlite3.Connection,
    capture_id: str,
    calibration_id: str,
    *,
    made_here: bool = False,
    note: str = "",
) -> bool:
    """Ask what has to be asked and make the capture use the calibration; True if it does.

    *made_here* says that the user has just calculated or imported it for this capture,
    so whether the cameras have moved is not asked. *note* is an extra warning.
    """
    try:
        plan = plan_use(conn, capture_id, calibration_id)
        if made_here:
            plan = replace(plan, ask_moved=False)
        consent = False
        if plan.asks:
            dialog = UseCalibrationDialog(plan, made_here=made_here, note=note, parent=parent)
            if dialog.exec() != QDialog.DialogCode.Accepted:
                return False
            consent = dialog.consent.isChecked()
        use_calibration(conn, capture_id, calibration_id, cameras_not_moved=True,
                        replace=True, allow_provisional=consent)
    except (ValueError, sqlite3.Error) as error:
        QMessageBox.warning(parent, "Calibration not changed", str(error))
        return False
    return True


class Method(Enum):
    WAND = "Wand video…"
    BOX = "Box video…"
    CONTROL_POINTS = "Control points and markers…"
    STAGE_MARKERS = "Stage markers…"
    IMPORT = "Import file (TOML)…"


_DESCRIPTIONS = {
    Method.WAND: "wand pauses; floor from a wand lying flat",
    Method.BOX: "a marker box or rig carried around and set down",
    Method.CONTROL_POINTS: "points set manually or from detected markers",
    Method.STAGE_MARKERS: "re-place cameras from saved fixed markers (“Load Markers…”)",
    Method.IMPORT: "a Pose2Sim cameras file",
}


def method_refusals(timing: TimingStatus, *, registry: bool, stage_markers: bool) -> dict:
    """Why each method cannot be used on the capture; "" where it can."""
    videos = "" if timing.cameras else "this capture has no videos"
    wand = videos or ("" if timing.kind is TimingKind.WAND and timing.selected
                      else "needs wand timing")
    if not wand and not registry:
        wand = "the camera registry is not available"
    box = videos or {TimingKind.MANUAL: "", TimingKind.WAND: "does not work on wand timing yet"}.get(
        timing.kind, "needs timing")
    return {
        Method.WAND: wand,
        Method.BOX: box,
        Method.CONTROL_POINTS: videos,
        Method.STAGE_MARKERS: videos or (
            "" if stage_markers else "no stage markers saved in this session"),
        Method.IMPORT: "",
    }


class CalibrationPanel(QWidget):
    """The session's calibrations, each with "Use", beside the ways to calculate one."""

    used = Signal()                 # the capture uses another calibration
    method_requested = Signal(object)  # a Method

    def __init__(self, conn: sqlite3.Connection, capture_id: str, *, registry: bool,
                 parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._conn = conn
        self._capture_id = capture_id
        self._registry = registry
        self.calibrations: list[Calibration] = []

        self.table = QTableWidget(0, 6)
        self.table.setHorizontalHeaderLabels(
            ["Name", "Calculated from", "Cameras here", "Fit error", "Floor", ""])
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self.table.verticalHeader().setVisible(False)
        self.table.verticalHeader().setMinimumSectionSize(_ROW_HEIGHT)
        self.table.verticalHeader().setDefaultSectionSize(_ROW_HEIGHT)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setFocusPolicy(Qt.FocusPolicy.TabFocus)  # arrow keys stay with the pictures
        self.rename_button = QPushButton("Rename…")
        self.rename_button.clicked.connect(self._rename)
        self.table.itemSelectionChanged.connect(
            lambda: self.rename_button.setEnabled(bool(self.table.selectedItems())))

        listed = QVBoxLayout()
        listed.addWidget(QLabel(
            f"<b>Use a calibration of this session</b> <span style='color:{tone_colour(self.palette(), 'todo')}'>"
            "· only if the cameras have not moved since</span>"))
        listed.addWidget(self.table)
        foot = QHBoxLayout()
        foot.addWidget(QLabel("* used by a tracking run. Tracking runs keep the calibration "
                              "they were made with."), 1)
        foot.addWidget(self.rename_button)
        listed.addLayout(foot)
        listed.addStretch()

        methods = QGridLayout()
        methods.setVerticalSpacing(2)
        methods.addWidget(QLabel("<b>New calibration</b> from this capture"), 0, 0, 1, 2)
        self.method_buttons: dict[Method, QPushButton] = {}
        self.method_texts: dict[Method, QLabel] = {}
        for row, method in enumerate(Method, 1):
            button = QPushButton(method.value)
            button.setFocusPolicy(Qt.FocusPolicy.TabFocus)
            button.clicked.connect(
                lambda _checked=False, m=method: self.method_requested.emit(m))
            text = QLabel()
            self.method_buttons[method], self.method_texts[method] = button, text
            methods.addWidget(button, row, 0)
            methods.addWidget(text, row, 1)
        methods.setRowStretch(len(Method) + 1, 1)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(6, 0, 6, 4)
        layout.addLayout(listed, 3)
        layout.addLayout(methods, 2)

    def show_capture(self, timing: TimingStatus, *, primary: bool) -> None:
        """Read the calibrations again and enable what the capture allows. With *primary*
        the first of the usual methods that can be used is the next thing to do."""
        stage_markers = self._conn.execute(
            "SELECT 1 FROM scene_marker_bodies m JOIN captures c ON c.session_id = m.session_id "
            "WHERE c.id = ?", (self._capture_id,)).fetchone() is not None
        refusals = method_refusals(timing, registry=self._registry, stage_markers=stage_markers)
        wanted = next((m for m in (Method.WAND, Method.CONTROL_POINTS) if not refusals[m]), None)
        for method, button in self.method_buttons.items():
            refusal = refusals[method]
            button.setEnabled(not refusal)
            button.setToolTip(refusal or _DESCRIPTIONS[method])
            set_primary(button, primary and method is wanted)
            text = self.method_texts[method]
            text.setText(f"<i>{escape(refusal)}</i>" if refusal else _DESCRIPTIONS[method])
            text.setToolTip(refusal or _DESCRIPTIONS[method])
            text.setMinimumWidth(1)  # a narrow window cuts the description, not the table
        self._fill()

    def _fill(self) -> None:
        selected = self._selected()
        self.calibrations = calibrations_for_capture(self._conn, self._capture_id)
        self.table.clearContents()
        self.table.setRowCount(len(self.calibrations))
        for row, found in enumerate(self.calibrations):
            source = found.source_capture or (
                "imported file" if found.method == "pose2sim" else "not recorded")
            if found.source_capture_id == self._capture_id:
                source = "this capture"
            elif found.source_capture and not found.source_present:
                source += " (not in this session)"
            span = ("" if found.start_s is None
                    else f", {found.start_s:.3f}–{found.end_s:.3f} s")
            cells = (
                (found.name + (" *" if found.used_by_runs else ""),
                 f"{found.name}\nCalculated {local_time(found.calibrated_at)}", False),
                (source, source + span, False),
                (f"{found.covered} of {found.cameras}", "", found.covered < found.cameras),
                ("unknown" if found.fit_px is None else f"{found.fit_px:.1f} px",
                 "Largest reprojection error of a camera, as the method measures it", False),
                (_floor(found).replace("floor unknown", "unknown"), "", found.floor is False),
            )
            for column, (text, tip, amber) in enumerate(cells):
                item = QTableWidgetItem(("⚠ " if amber else "") + text)
                item.setToolTip(tip or text)
                if amber:
                    item.setForeground(QColor(tone_colour(self.palette(), "todo")))
                self.table.setItem(row, column, item)
            if found.in_use:
                self.table.setItem(row, 5, QTableWidgetItem("in use"))
                continue
            use = QPushButton("Use")
            use.setFocusPolicy(Qt.FocusPolicy.TabFocus)
            use.setEnabled(found.covered > 0)
            use.setToolTip("" if found.covered else "It places none of this capture's cameras.")
            use.clicked.connect(
                lambda _checked=False, key=found.calibration_id: self._use(key))
            self.table.setCellWidget(row, 5, use)
        ids = [c.calibration_id for c in self.calibrations]
        if selected in ids:
            self.table.selectRow(ids.index(selected))
        self.rename_button.setEnabled(bool(self.table.selectedItems()))
        rows = max(1, min(len(self.calibrations), _ROWS_SHOWN))
        self.table.setFixedHeight(self.table.horizontalHeader().sizeHint().height()
                                  + rows * _ROW_HEIGHT + 2 * self.table.frameWidth())

    def _selected(self) -> str | None:
        rows = {item.row() for item in self.table.selectedItems()}
        return self.calibrations[rows.pop()].calibration_id if rows else None

    def _use(self, calibration_id: str) -> None:
        if use_with_question(self, self._conn, self._capture_id, calibration_id):
            self.used.emit()

    def _rename(self) -> None:
        key = self._selected()
        if key is None:
            return
        found = next(c for c in self.calibrations if c.calibration_id == key)
        name, accepted = QInputDialog.getText(
            self, "Rename calibration",
            "Name (empty: method, date and time):", text=found.name)
        if not accepted:
            return
        try:
            rename_calibration(self._conn, key, name)
        except (ValueError, sqlite3.Error) as error:
            QMessageBox.warning(self, "Not renamed", str(error))
            return
        self.used.emit()  # the step names the calibration in use
