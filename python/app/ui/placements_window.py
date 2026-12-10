# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""placements_window.py — the placements screen: one placement set of a subject, over the camera pictures.

The table lists the set's slots, the catalog slots it has no row for and the clusters its calibration left
unplaced. Selecting a slot marks where the set predicts it in the pictures, from the bones of a tracking run.
Changes (accept, reject, lock, edit, a slot added from a cluster) are collected and written as one new set on
Save, by the same functions as ``posetrak markers edit``, ``use``, ``import`` and ``export``.
"""
from __future__ import annotations

import sqlite3
from pathlib import Path

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QPen
from PySide6.QtWidgets import (
    QAbstractItemView, QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFileDialog, QFormLayout,
    QHBoxLayout, QInputDialog, QLabel, QLineEdit, QMessageBox, QPushButton, QSizePolicy, QSplitter, QTableWidget,
    QTableWidgetItem, QVBoxLayout, QWidget,
)

from app.ui.marker_windows import day, session_path_of, subjects_of
from app.ui.tool_frames import ToolFrames, capture_cameras
from app.ui.tool_shell import BAND_COLOURS, Band, ToolWindow
from posetrak.markers import coverage, placements
from posetrak.markers.calibrate import result_rows, slots_of
from posetrak.markers.catalog import catalog_module

COLUMNS = (
    ("slot", "Slot"), ("bone", "Bone"), ("source", "Source"), ("state", "State"), ("lock", "Lock"),
    ("samples", "Samples"), ("windows", "Windows"), ("cameras", "Cameras"), ("spread_mm", "Spread (mm)"),
    ("rms_px", "RMS (px)"), ("confidence", "Confidence"), ("move_mm", "Moved (mm)"),
    ("disagreement_mm", "Locked off by (mm)"), ("note", "Note"),
)
# A reviewed slot: symbol and colour (blue and vermilion stay apart for colour-blind users).
REVIEW_MARKS = {"accepted": ("✓", "#0072b2"), "rejected": ("✗", "#d55e00")}
CLUSTER_COLUMNS = ("Cluster", "Bone", "Offset (mm)", "Samples", "Windows")


def fill_table(table: QTableWidget, headers: list[str], rows: list[list]) -> None:
    table.setColumnCount(len(headers))
    table.setHorizontalHeaderLabels(headers)
    table.setRowCount(len(rows))
    for i, row in enumerate(rows):
        for j, v in enumerate(row):
            item = QTableWidgetItem("-" if v is None else str(v))
            if isinstance(v, (int, float)):
                item.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
            table.setItem(i, j, item)
    table.resizeColumnsToContents()


def new_table() -> QTableWidget:
    table = QTableWidget()
    table.setEditTriggers(QAbstractItemView.NoEditTriggers)
    table.setSelectionBehavior(QAbstractItemView.SelectRows)
    table.setAlternatingRowColors(True)
    table.verticalHeader().hide()
    return table


class EditRowDialog(QDialog):
    """Offset and normal of a slot in millimetres of the bone frame, and the physical marker."""

    def __init__(self, row: placements.Row, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle(f"Edit {row.marker_name}")
        self.row = row

        def boxes(values, step) -> tuple[QHBoxLayout, list[QDoubleSpinBox]]:
            line, out = QHBoxLayout(), []
            for v in values:
                box = QDoubleSpinBox()
                box.setRange(-5000.0, 5000.0)
                box.setDecimals(3 if step < 1 else 1)
                box.setSingleStep(step)
                box.setValue(v)
                line.addWidget(box)
                out.append(box)
            return line, out

        offset, self.offset_boxes = boxes([1000 * v for v in row.offset], 1.0)
        normal, self.normal_boxes = boxes(row.normal or (0.0, 0.0, 1.0), 0.1)
        self.normal_check = QCheckBox("has a normal")
        self.normal_check.setChecked(row.normal is not None)
        self.type_edit = QLineEdit(row.marker_type or "")
        form = QFormLayout(self)
        form.addRow("Offset x y z (mm)", offset)
        form.addRow("", self.normal_check)
        form.addRow("Normal x y z", normal)
        form.addRow("Marker", self.type_edit)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        form.addRow(buttons)
        self._shown = [b.value() for b in self.offset_boxes], self._normal(), self.type_edit.text()

    def _normal(self):
        return tuple(b.value() for b in self.normal_boxes) if self.normal_check.isChecked() else None

    def changes(self) -> dict:
        """What was changed, as ``offset`` (metres), ``normal`` and ``type``; unchanged values are left out."""
        offset, normal, kind = self._shown
        out = {}
        if [b.value() for b in self.offset_boxes] != offset:
            out["offset"] = tuple(b.value() / 1000.0 for b in self.offset_boxes)
        if self._normal() != normal:
            out["normal"] = self._normal()
        if self.type_edit.text() != kind:
            out["type"] = self.type_edit.text().strip() or None
        return out


class PlacementsWindow(ToolWindow):
    """The placement sets of a capture's subjects. *notes* (slot -> text) is what a refit said about the set
    it is opened on."""

    def __init__(self, conn: sqlite3.Connection, session_path: Path, capture_id: str, *, subject_id=None,
                 set_id=None, notes: dict[str, str] | None = None, parent: QWidget | None = None) -> None:
        super().__init__("Marker placements", parent)
        self.setAttribute(Qt.WA_DeleteOnClose)
        self._conn, self._session_path, self._capture_id = conn, session_path, capture_id
        self._notes = (set_id, notes or {})
        self.set_id: str | None = None
        self._head = None
        self._rows: dict[str, placements.Row] = {}
        self.pending: dict[str, dict] = {}              # what Save writes; see edit_set
        self._previous: str | None = None
        self._poses: dict[str, object] = {}
        self._pose = None
        self._states = None
        self._names: list[str] = []                     # the slot of each table row
        self.legend.hide()
        self.run_button.hide()
        self.progress.hide()
        self.stage.circle = False

        self.subject_box, self.set_box = QComboBox(), QComboBox()
        for box in (self.subject_box, self.set_box):
            box.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
            box.setMinimumContentsLength(10)
            box.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.about_label, self.use_label = QLabel(), QLabel()
        self.about_label.setWordWrap(True)
        self.use_label.setWordWrap(True)
        self.use_button, self.back_button = QPushButton("Use for tracking"), QPushButton("Use previous set")
        self.back_button.hide()
        self.name_edit = QLineEdit()
        self.save_button, self.revert_button = QPushButton("Save as new version"), QPushButton("Drop changes")
        self.import_button, self.export_button = QPushButton("Import…"), QPushButton("Export…")
        self.add_group("Set")
        for label, w in (("Subject", self.subject_box), ("Set", self.set_box), ("", self.about_label)):
            self.settings.addRow(label, w)
        self.add_group("Tracking")
        for w in (self.use_label, self.use_button, self.back_button):
            self.settings.addRow(w)
        self.add_group("Changes")
        self.settings.addRow("Name", self.name_edit)
        self.settings.addRow(self.save_button)
        self.settings.addRow(self.revert_button)
        self.add_group("File")
        self.settings.addRow(self.import_button)
        self.settings.addRow(self.export_button)

        self.table, self.clusters = new_table(), new_table()
        self.table.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.clusters.setSelectionMode(QAbstractItemView.SingleSelection)
        actions = QHBoxLayout()
        self.buttons: dict[str, QPushButton] = {}
        for key, text in (("accept", "Accept"), ("reject", "Reject"), ("lock", "Lock"), ("unlock", "Unlock"),
                          ("edit", "Edit…"), ("add", "Add slot from cluster…")):
            b = self.buttons[key] = QPushButton(text)
            b.clicked.connect(lambda _=False, key=key: self.act(key))
            actions.addWidget(b)
        actions.addStretch(1)
        below = QWidget()
        column = QVBoxLayout(below)
        column.setContentsMargins(0, 0, 0, 0)
        column.addLayout(actions)
        column.addWidget(self.table, 4)
        self.cluster_label = QLabel("Unplaced clusters")
        column.addWidget(self.cluster_label)
        column.addWidget(self.clusters, 1)
        pictures = QWidget()
        above = QVBoxLayout(pictures)
        above.setContentsMargins(0, 0, 0, 0)
        for w in (self.stage, self.why, self.time):
            self.centre.removeWidget(w)
            above.addWidget(w)
        above.setStretchFactor(self.stage, 1)
        splitter = QSplitter(Qt.Vertical)
        splitter.addWidget(pictures)
        splitter.addWidget(below)
        splitter.setSizes([420, 380])
        self.centre.addWidget(splitter, 1)

        self.frames = ToolFrames(session_path, capture_id, self)
        self.frames.picture.connect(self._on_picture)
        self.frames.failed.connect(lambda _label, message: self.why.setText(message[:120]))
        self._cameras = capture_cameras(conn, capture_id)           # label -> (camera instance id, file)
        self.fps = {r[0]: r[1] or 30.0 for r in conn.execute(
            "SELECT COALESCE(ci.label, cv.id), cv.actual_fps FROM capture_videos cv LEFT JOIN camera_instances ci"
            " ON ci.id=cv.camera_instance_id WHERE cv.shot_id=?", (capture_id,))}
        self.set_cameras(list(self._cameras))
        for name, view in self.stage.views.items():
            view.overlay = lambda p, to_widget, name=name: self._draw(p, to_widget, name)

        for sid, name, _kind in subjects_of(conn, capture_id):
            self.subject_box.addItem(name, sid)
        if set_id is not None:
            subject_id = placements.load_set(conn, set_id)[0].subject_id
        if subject_id is None:           # the first subject that has a set
            with_sets = {r[0] for r in conn.execute("SELECT DISTINCT subject_id FROM marker_placement_sets")}
            subject_id = next((self.subject_box.itemData(i) for i in range(self.subject_box.count())
                               if self.subject_box.itemData(i) in with_sets), None)
        self.subject_box.setCurrentIndex(max(0, self.subject_box.findData(subject_id)))
        self.subject_box.currentIndexChanged.connect(lambda _i: self._change(lambda: self.load_sets()))
        self.set_box.currentIndexChanged.connect(lambda _i: self._change(lambda: self.show_set(self.set_box.currentData())))
        self.use_button.clicked.connect(self.use)
        self.back_button.clicked.connect(self.put_back)
        self.save_button.clicked.connect(self.save)
        self.revert_button.clicked.connect(self.drop)
        self.import_button.clicked.connect(self.import_file)
        self.export_button.clicked.connect(self.export_file)
        self.table.itemSelectionChanged.connect(self._selected)
        self.clusters.itemSelectionChanged.connect(self._buttons)
        self.time.playhead_moved.connect(lambda _t: self._ask_frame())
        self.stage.focus_changed.connect(lambda _n: self._ask_frame())
        self.resize(1300, 900)
        self.open_with(0.0, 1.0, 0.0)
        self.load_sets(set_id)

    # --- loading
    def subject(self) -> str | None:
        return self.subject_box.currentData()

    def _change(self, then) -> None:
        """Another subject or set was picked: unsaved changes are dropped only when the user says so."""
        if self.pending and not self._discard():
            self.set_box.blockSignals(True)
            self.subject_box.blockSignals(True)
            self.subject_box.setCurrentIndex(self.subject_box.findData(self._head.subject_id))
            self.set_box.setCurrentIndex(self.set_box.findData(self.set_id))
            self.set_box.blockSignals(False)
            self.subject_box.blockSignals(False)
            return
        self.pending = {}
        then()

    def _discard(self) -> bool:
        return QMessageBox.question(self, "Unsaved changes", "Drop the changes that are not saved?",
                                    QMessageBox.Discard | QMessageBox.Cancel) == QMessageBox.Discard

    def load_sets(self, keep: str | None = None) -> None:
        sid = self.subject()
        self.set_box.blockSignals(True)
        self.set_box.clear()
        for set_id, name in coverage.set_names(self._conn, sid) if sid else []:
            self.set_box.addItem(name, set_id)
        self.set_box.setCurrentIndex(max(0, self.set_box.findData(keep)) if self.set_box.count() else -1)
        self.set_box.blockSignals(False)
        self.setWindowTitle(f"Marker placements · {self.subject_box.currentText()}")
        self.show_set(self.set_box.currentData())

    def show_set(self, set_id: str | None) -> None:
        self.set_id, self.pending = set_id, {}
        self._previous = None
        self.back_button.hide()
        if set_id is None:
            self._head, self._rows = None, {}
            self.set_status("No placements yet. Calibrate, or import a file.")
        else:
            self._head, rows = placements.load_set(self._conn, set_id)
            self._rows = {r.marker_name: r for r in rows}
            self.set_status("")
        self.name_edit.setPlaceholderText(self._head.name if self._head else "")
        self.name_edit.clear()
        self._load_pose()
        self._refresh_header()
        self.refresh_tables()

    def _refresh_header(self) -> None:
        head = self._head
        if head is None:
            self.about_label.setText("")
        else:
            parent = None
            if head.parent_id:
                parent = dict(coverage.set_names(self._conn, head.subject_id)).get(head.parent_id)
            self.about_label.setText(" · ".join(filter(None, [
                head.origin, day(head.created_at), f"from {parent}" if parent else "",
                f"fitted on {head.time_start_s:g}–{head.time_end_s:g} s" if head.time_start_s is not None else ""])))
        current = placements.default_skeleton(self._conn, self.subject()) if self.subject() else None
        row = self._conn.execute("SELECT name FROM skeletons WHERE id=?", (current,)).fetchone() if current else None
        in_use = head is not None and current is not None and current == head.skeleton_id
        self.use_label.setText("This set is in use." if in_use else f"Tracking uses: {row[0] if row else 'nothing set'}")
        self.use_button.setEnabled(head is not None and not in_use)

    # --- the table
    def _view(self, slot: str) -> placements.Row | None:
        """A slot as Save would write it."""
        row = self._rows.get(slot)
        change = self.pending.get(slot, {})
        if row is None and "cluster" in change:
            c = self._cluster(change["cluster"])
            row = placements.Row(slot, c["parent_joint"], (c["offset_x"], c["offset_y"], c["offset_z"]),
                                 source="manual", locked=True)
        if row is None:
            return None
        fields = dict(row.__dict__)
        if "review" in change:
            fields["review"] = change["review"]
        for key in ("offset", "normal"):
            if key in change:
                fields.update({key: change[key], "source": "manual", "locked": True, "review": None})
        if "type" in change:
            fields["marker_type"] = change["type"]
        if "locked" in change:
            fields["locked"] = change["locked"]
        return placements.Row(**fields)

    def _cluster(self, idx: int) -> sqlite3.Row:
        return self._conn.execute("SELECT * FROM marker_unplaced_clusters WHERE set_id=? AND cluster_idx=?",
                                  (self.set_id, idx)).fetchone()

    def missing_slots(self) -> list[str]:
        """Catalog slots that fit the subject's model and have no row."""
        if self._head is None:
            return []
        names = coverage.fitting_modules(self._conn, self._head.base_skeleton_id)
        have = set(self._rows) | {s for s, c in self.pending.items() if "cluster" in c}
        kind = self._conn.execute("SELECT kind FROM capture_subjects WHERE id=?", (self.subject(),)).fetchone()[0]
        if kind != "person":
            return []
        return sorted({s.name for s in slots_of([catalog_module(m) for m in names])} - have)

    def refresh_tables(self) -> None:
        selected = self.selected_slots()
        found = {r["slot"]: r for r in result_rows(self._conn, self.set_id)} if self.set_id else {}
        notes = self._notes[1] if self.set_id == self._notes[0] else {}
        rows = []
        for slot in [*self._rows, *(s for s, c in self.pending.items() if "cluster" in c)]:
            row, r = self._view(slot), found.get(slot, {"samples": None, "windows": None, "cameras": None,
                                                       "rms_px": None, "spread_mm": None, "move_mm": None})
            rows.append({**r, "slot": slot, "bone": row.parent_joint, "source": row.source,
                         "state": row.review or ("new" if r.get("state") == "new" else ""),
                         "lock": "locked" if row.locked else "", "confidence": row.confidence,
                         "disagreement_mm": None if row.locked_disagreement_m is None
                         else round(1000 * row.locked_disagreement_m, 1),
                         "note": "not saved" if slot in self.pending else notes.get(slot)})
        rows += [{"slot": s, "state": "missing", "note": notes.get(s)} for s in self.missing_slots()]
        self._names = [r["slot"] for r in rows]
        shown = [(k, h) for k, h in COLUMNS if any(r.get(k) not in (None, "") for r in rows)]
        self.table.blockSignals(True)
        fill_table(self.table, [h for _k, h in shown],
                   [[r.get(k) if r.get(k) != "" else "" for k, _h in shown] for r in rows])
        for i, r in enumerate(rows):
            if r.get("state") in REVIEW_MARKS:
                mark, colour = REVIEW_MARKS[r["state"]]
                item = self.table.item(i, [k for k, _h in shown].index("state"))
                item.setText(f"{mark} {r['state']}")
                item.setBackground(QColor(colour))
                item.setForeground(QColor("#ffffff"))
        self.table.resizeColumnsToContents()
        self.table.blockSignals(False)
        self._select(selected)
        clusters = []
        if self.set_id:
            used = {c["cluster"] for c in self.pending.values() if "cluster" in c}
            clusters = [[r["cluster_idx"], r["parent_joint"],
                         ", ".join(f"{1000 * r[f'offset_{a}']:.0f}" for a in "xyz"), r["n_samples"], r["n_windows"]]
                        for r in self._conn.execute(
                            "SELECT * FROM marker_unplaced_clusters WHERE set_id=? ORDER BY cluster_idx",
                            (self.set_id,)) if r["cluster_idx"] not in used]
        fill_table(self.clusters, list(CLUSTER_COLUMNS), clusters)
        self.clusters.setVisible(bool(clusters))
        self.cluster_label.setVisible(bool(clusters))
        self.save_button.setEnabled(bool(self.pending))
        self.revert_button.setEnabled(bool(self.pending))
        self.import_button.setEnabled(self.subject() is not None)
        self.export_button.setEnabled(self.set_id is not None)
        self._buttons()

    def selected_slots(self) -> list[str]:
        rows = sorted({i.row() for i in self.table.selectedIndexes()})
        return [self._names[i] for i in rows if i < len(self._names)]

    def _select(self, slots: list[str]) -> None:
        self.table.blockSignals(True)
        self.table.clearSelection()
        mode = self.table.selectionMode()
        self.table.setSelectionMode(QAbstractItemView.MultiSelection)
        for slot in slots:
            if slot in self._names:
                self.table.selectRow(self._names.index(slot))
        self.table.setSelectionMode(mode)
        self.table.blockSignals(False)
        self._update_views()

    def _selected(self) -> None:
        self._buttons()
        self._update_views()

    def _buttons(self) -> None:
        slots = [s for s in self.selected_slots() if self._view(s) is not None]
        for key in ("accept", "reject", "lock", "unlock"):
            self.buttons[key].setEnabled(bool(slots))
        self.buttons["edit"].setEnabled(len(slots) == 1 and slots[0] in self._rows)
        self.buttons["add"].setEnabled(bool(self.clusters.selectedIndexes()))

    # --- actions
    def act(self, key: str) -> None:
        slots = [s for s in self.selected_slots() if self._view(s) is not None]
        if key == "add":
            return self._add_slot()
        if key == "edit":
            dialog = EditRowDialog(self._view(slots[0]), self)
            if dialog.exec() == QDialog.Accepted and dialog.changes():
                self.pending.setdefault(slots[0], {}).update(dialog.changes())
                self.pending[slots[0]].pop("locked", None)
        else:
            field, value = {"accept": ("review", "accepted"), "reject": ("review", "rejected"),
                            "lock": ("locked", True), "unlock": ("locked", False)}[key]
            edited = [s for s in slots if {"offset", "normal"} & set(self.pending.get(s, {}))]
            if field == "review" and edited:       # a new place is judged in a version of its own
                self.set_status(f"Save the edit of {', '.join(edited)} before judging it.", error=True)
                return
            for slot in slots:
                self.pending.setdefault(slot, {})[field] = value
        self.refresh_tables()

    def _add_slot(self) -> None:
        cluster = int(self.clusters.item(self.clusters.selectedIndexes()[0].row(), 0).text())
        name, ok = QInputDialog.getItem(self, "Add slot", "Slot name:", self.missing_slots(), 0, True)
        name = name.strip()
        if not ok or not name:
            return
        if name in self._rows or name in self.pending:
            self.set_status(f"The set already has {name}.", error=True)
            return
        self.pending[name] = {"cluster": cluster}
        self.refresh_tables()
        self._select([name])

    def drop(self) -> None:
        self.pending = {}
        self.refresh_tables()

    def save(self) -> None:
        review = {s: c["review"] for s, c in self.pending.items() if "review" in c}
        locked = {s: c["locked"] for s, c in self.pending.items() if "locked" in c}
        changes = {key: {s: c[key] for s, c in self.pending.items() if key in c}
                   for key in ("offset", "normal", "type", "cluster")}
        try:
            new_id = placements.edit_set(
                self._conn, self.set_id,
                accept=tuple(s for s, v in review.items() if v == "accepted"),
                reject=tuple(s for s, v in review.items() if v == "rejected"),
                lock=tuple(s for s, v in locked.items() if v), unlock=tuple(s for s, v in locked.items() if not v),
                offsets=changes["offset"], normals=changes["normal"], types=changes["type"], add=changes["cluster"],
                name=self.name_edit.text().strip() or None)
        except (ValueError, sqlite3.Error) as error:
            self.set_status(str(error), error=True)
            return
        self.pending = {}
        self.load_sets(new_id)
        self.set_status(f"Saved as {self.set_box.currentText()} · not yet used for tracking")

    def use(self) -> None:
        if self.pending:
            self.set_status("Save the changes first.", error=True)
            return
        try:
            previous = placements.use_set(self._conn, self.set_id)
        except (ValueError, sqlite3.Error) as error:
            self.set_status(str(error), error=True)
            return
        self._previous = previous
        self._refresh_header()
        row = self._conn.execute("SELECT name FROM skeletons WHERE id=?", (previous,)).fetchone()
        self.set_status(f"Now used for tracking · before: {row[0] if row else 'nothing set'}")
        made = self._conn.execute("SELECT name FROM marker_placement_sets WHERE skeleton_id=?", (previous,)).fetchone()
        before = f"the set {made[0]}" if made else f"the skeleton {row[0]}" if row else "nothing set"
        self.back_button.setToolTip(f"Tracking goes back to what it used before: {before}")
        self.back_button.show()

    def put_back(self) -> None:
        placements.set_default_skeleton(self._conn, self.subject(), self._previous)
        self.back_button.hide()
        self._refresh_header()
        self.set_status(self.use_label.text())

    # --- files
    def _base_skeleton(self) -> str:
        if self._head is not None:
            return self._head.base_skeleton_id
        current = placements.default_skeleton(self._conn, self.subject())
        if current is None:
            raise ValueError("Set the subject's skeleton first.")
        return placements.base_of(self._conn, current, self.subject())

    def import_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Import placements", "", "Attachment sets (*.yaml *.yml)")
        if not path:
            return
        try:
            new_id = placements.import_attachment(self._conn, Path(path).read_text(encoding="utf-8"), self.subject(),
                                                  self._base_skeleton(), parent_id=self.set_id)
        except Exception as error:          # an arbitrary file: whatever it is, say why not
            self.set_status(f"Not imported: {error}".splitlines()[0], error=True)
            return
        self.load_sets(new_id)
        self.set_status(f"Imported as {self.set_box.currentText()}")

    def export_file(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "Export placements", f"{self.set_box.currentText()}.yaml",
                                              "Attachment sets (*.yaml)")
        if not path:
            return
        try:
            Path(path).write_text(placements.export_attachment(self._conn, self.set_id), encoding="utf-8")
        except (ValueError, OSError, sqlite3.Error) as error:
            self.set_status(f"Not exported: {error}", error=True)
            return
        self.set_status(f"Exported to {Path(path).name}")

    # --- the pictures
    def _load_pose(self) -> None:
        """The bones of a tracking run on the set's skeleton: the set's own pose run, else the newest."""
        self._pose = None
        head = self._head
        if head is None:
            return
        poses = [c for c in coverage.pose_candidates(self._conn, self._capture_id, head.subject_id)
                 if c.extra.get("skeleton_id")
                 and placements.same_bones(self._conn, c.extra["skeleton_id"], head.base_skeleton_id)]
        poses.sort(key=lambda c: c.id != head.pose_run_id)
        if not poses or not poses[0].spans:
            self.why.setText("No tracking run on this skeleton: slots are not shown in the pictures.")
            return
        from posetrak.calibration.session_cameras import load_camera_states
        from posetrak.markers.bones import BodyPose

        self.why.setText("")
        run = poses[0]
        try:
            if run.id not in self._poses:
                self._poses[run.id] = BodyPose(self._conn, run.id, max_gap_s=0.05)
            if self._states is None:
                self._states = load_camera_states(self._conn, self._capture_id)
        except Exception as error:
            self.why.setText(f"Slots are not shown in the pictures: {error}"[:120])
            return
        self._pose = self._poses[run.id]
        spans = run.spans
        start = head.time_start_s
        if start is None or not any(a <= start <= b for a, b in spans):
            start = spans[0][0]
        self.time.set_limits(spans[0][0], spans[-1][1])
        self.time.set_range(spans[0][0], spans[-1][1])
        self.time.set_bands([Band("pose", spans, BAND_COLOURS["pose"])])
        if not any(a <= self.time.playhead <= b for a, b in spans):
            self.time.set_playhead(start)
        self.frames.use(run.sync_id)
        self._ask_frame()

    def _ask_frame(self) -> None:
        if self._pose is not None:
            self.frames.show(self.time.playhead, sorted(self._cameras, key=lambda c: c != self.stage.focus))

    def _on_picture(self, label: str, _frame: int, image) -> None:
        if label in self.stage.views:
            self.stage.set_image(label, image, False)
            self.why.setText("")

    def predicted(self, camera_id: str) -> list[tuple[str, float, float]]:
        """(slot, x, y) in the camera's full-frame pixels of the selected slots at the playhead."""
        frames = None if self._pose is None else self._pose.joint_frames(self.time.playhead)
        state = (self._states or {}).get(camera_id)
        if frames is None or state is None:
            return []
        import cv2

        out = []
        for slot in self.selected_slots():
            row = self._view(slot)
            if row is None or row.parent_joint not in frames:
                continue
            F = frames[row.parent_joint]
            point = F[:3, :3] @ np.asarray(row.offset) + F[:3, 3]
            if not np.isfinite(point).all() or (state.R @ point + state.t.ravel())[2] <= 0:
                continue
            project = cv2.fisheye.projectPoints if state.fisheye else cv2.projectPoints
            px, _ = project(point.reshape(1, 1, 3), cv2.Rodrigues(state.R)[0], state.t.reshape(3, 1), state.K_orig,
                            state.dist)
            out.append((slot, float(px[0, 0, 0]), float(px[0, 0, 1])))
        return out

    def _draw(self, painter, to_widget, label: str) -> None:
        view = self.stage.views[label]
        full = view.image.text("full_width")
        k = view.image.width() / float(full) if full else 1.0      # a picture may be narrower than the video
        painter.setBrush(Qt.NoBrush)
        for slot, x, y in self.predicted(self._cameras[label][0]):
            at: QPointF = to_widget(x * k, y * k)
            review = self._view(slot).review
            mark, colour = REVIEW_MARKS.get(review, ("", "#ffe040"))
            painter.setPen(QPen(QColor(colour), 3 if mark else 2, Qt.DashLine if review == "rejected" else Qt.SolidLine))
            painter.drawEllipse(at, 9, 9)
            if mark:                                # beside the circle, so that the dot under it stays visible
                badge = QRectF(at.x() - 22, at.y() - 22, 14, 14)
                painter.fillRect(badge, QColor(colour))
                painter.setPen(QColor("#ffffff"))
                painter.drawText(badge, Qt.AlignCenter, mark)
                painter.setPen(QColor(colour))
            if not view.thumbnail:
                painter.drawText(at + QPointF(11, 4), slot)

    def _update_views(self) -> None:
        for view in self.stage.views.values():
            view.update()

    def closeEvent(self, event) -> None:
        if self.pending and not self._discard():
            event.ignore()
            return
        self.pending = {}
        self.frames.close()
        super().closeEvent(event)


def open_placements(conn, capture_id, parent=None, **preset) -> PlacementsWindow | None:
    """Show the placements screen; *preset* is ``subject_id``, ``set_id``, ``notes``."""
    path = session_path_of(conn)
    return None if path is None else PlacementsWindow(conn, path, capture_id, parent=parent, **preset)
