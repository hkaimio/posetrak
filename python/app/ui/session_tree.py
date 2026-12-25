# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""session_tree.py — Tree widget displaying the session hierarchy."""

from __future__ import annotations

import sqlite3
from enum import Enum

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QFont
from PySide6.QtWidgets import (
    QApplication,
    QInputDialog,
    QMessageBox,
    QMenu,
    QTreeWidget,
    QTreeWidgetItem,
)

from app.ui.delete_dialog import confirm_and_delete, report_failure
from posetrak.db.capture_status import tree_label
from posetrak.db.deletion import DeletionRefused, Kind, delete
from posetrak.db.run_names import rename, tracking_run_names
from posetrak.db.run_status import INTERRUPTED, display_status
from posetrak.db.seg_revisions import rename_segmentation
from posetrak.subject.calibrations import CALIBRATION_ROLE, set_trial_role

_KIND = Qt.ItemDataRole.UserRole
_ID   = Qt.ItemDataRole.UserRole + 1


class ItemKind(str, Enum):
    CAPTURE            = "capture"
    TRIAL              = "trial"
    SEGMENTATION_GROUP = "segmentation_group"
    SEGMENTATION_RUN   = "segmentation_run"
    DETECTION_RUN      = "detection_run"
    PERSON_TRACK       = "person_track"
    OBJECT_TRACK       = "object_track"  # marker-based-mocap design doc §7.1
    TRACKING_RUN       = "tracking_run"


class SessionTreeWidget(QTreeWidget):
    """Read-only tree view of one session DB.

    Emits ``*_selected`` signals when the user clicks an item; T3.4 connects
    these to the content panel.
    """

    capture_selected               = Signal(str)  # capture_id
    trial_selected                 = Signal(str)  # trial_id
    segmentation_run_selected      = Signal(str)  # seg_quality_run_id (row click)
    segmentation_run_open_requested = Signal(str)  # seg_quality_run_id ("Open / Continue…")
    detection_run_selected         = Signal(str)  # run_id
    person_track_selected          = Signal(str)  # sequence_id
    object_track_selected          = Signal(str)  # sequence_id (marker-based-mocap object)
    tracking_run_selected          = Signal(str)  # tracking_run_id
    selection_changed              = Signal(str, str)  # kind.value, item_id
    calibrate_requested            = Signal(str)  # sequence_id of a person or object ("Calibrate markers…")
    mask_from_pose_requested       = Signal(str)  # sequence_id ("Make a mask from the tracked pose…")
    # "Calibrate subject…": (trial_id, "") from a calibration trial, ("", sequence_id) from a person
    subject_calibration_requested  = Signal(str, str)
    selection_lost                 = Signal()  # a rebuild no longer found the selected item

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setHeaderHidden(True)
        self.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.customContextMenuRequested.connect(self._on_context_menu)
        self.currentItemChanged.connect(self._on_item_changed)
        self.itemClicked.connect(self._on_item_clicked)
        self._kept_over_reload = False  # the current item's panel may be older than the tree
        self._conn: sqlite3.Connection | None = None
        self.fine_job = None  # the window's FineTimingJob, for "Fine timing" on a trial
        self._filter = ""

    # ------------------------------------------------------------------
    # Public
    # ------------------------------------------------------------------

    def load(self, conn: sqlite3.Connection) -> None:
        self.clear()  # nothing of the previous session stays selected
        self._conn = conn
        self.reload()

    def unload(self) -> None:
        self._conn = None
        self.clear()

    def reload(self) -> None:
        """Rebuild the items. The current item stays current without being announced as a new selection;
        the next click on it announces it, so that its panel can be brought up to date."""
        selected_id = self._current_id()
        blocked = self.blockSignals(True)
        self.clear()
        if self._conn is not None:
            self._populate()
            self.set_filter(self._filter)
            self._restore_selection(selected_id)
        self.blockSignals(blocked)
        self._kept_over_reload = self.currentItem() is not None
        if selected_id is not None and not self._kept_over_reload:
            self.selection_lost.emit()

    def set_filter(self, text: str) -> None:
        """Show only the items whose label or id contains *text* (case-insensitive), their ancestors and, for a
        matching item, all its descendants; an empty text shows everything."""
        self._filter = text
        needle = text.strip().lower()

        def visit(item: QTreeWidgetItem, ancestor_matches: bool) -> bool:
            own = not needle or needle in item.text(0).lower() or needle in str(item.data(0, _ID) or "").lower()
            below = False
            for i in range(item.childCount()):
                below |= visit(item.child(i), ancestor_matches or own)
            show = own or below or ancestor_matches
            item.setHidden(not show)
            if needle and below:
                item.setExpanded(True)
            return own or below

        for i in range(self.topLevelItemCount()):
            visit(self.topLevelItem(i), False)

    # ------------------------------------------------------------------
    # Mouse: a right click only opens the context menu. The base class would also make the item
    # current, which loads its panel.
    # ------------------------------------------------------------------

    def mousePressEvent(self, event) -> None:  # noqa: N802
        if event.button() != Qt.MouseButton.RightButton:
            super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        if not event.buttons() & Qt.MouseButton.RightButton:
            super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        if event.button() != Qt.MouseButton.RightButton:
            super().mouseReleaseEvent(event)

    def focusInEvent(self, event) -> None:  # noqa: N802
        # With no current item the base class makes the first one current when the focus arrives. After a
        # menu or a dialog that must not load a panel; moving there with the keyboard does.
        if event.reason() in (Qt.FocusReason.TabFocusReason, Qt.FocusReason.BacktabFocusReason):
            super().focusInEvent(event)
            return
        had_current = self.currentItem() is not None
        blocked = self.blockSignals(True)
        super().focusInEvent(event)
        self.blockSignals(blocked)
        if not had_current and self.currentItem() is not None:
            self._kept_over_reload = True  # a click on it shows its panel

    # ------------------------------------------------------------------
    # Private — population
    # ------------------------------------------------------------------

    def _populate(self) -> None:
        conn = self._conn
        session_row = conn.execute(
            "SELECT id FROM mocap_sessions ORDER BY recorded_at LIMIT 1"
        ).fetchone()
        if session_row is None:
            return
        session_id = session_row["id"]

        captures = conn.execute(
            "SELECT id, label, capture_number FROM captures "
            "WHERE session_id = ? ORDER BY capture_number",
            (session_id,),
        ).fetchall()

        for cap in captures:
            label = cap["label"] or f"Capture {cap['capture_number']}"
            state = tree_label(conn, cap["id"])
            separator = "  " if state == "✓" else "  · "
            cap_item = _make_item(ItemKind.CAPTURE, cap["id"], label + separator + state)
            cap_item.setToolTip(0, cap_item.text(0))  # the state of a long name is cut off
            self._add_capture_children(cap_item, cap["id"])
            self.addTopLevelItem(cap_item)
            cap_item.setExpanded(True)

    def _add_capture_children(self, parent: QTreeWidgetItem, capture_id: str) -> None:
        conn = self._conn

        # Trials first
        trials = conn.execute(
            "SELECT id, name, time_start_s, time_end_s, role "
            "FROM trials WHERE capture_id = ? ORDER BY time_start_s",
            (capture_id,),
        ).fetchall()
        for tr in trials:
            name = tr["name"] or "Unnamed trial"
            if tr["time_start_s"] is not None and tr["time_end_s"] is not None:
                name += f"  ({tr['time_start_s']:.1f}s – {tr['time_end_s']:.1f}s)"
            if tr["role"] == CALIBRATION_ROLE:
                name += "  [calibration]"
            tr_item = _make_item(ItemKind.TRIAL, tr["id"], name)
            tr_item.setExpanded(True)
            for dr in self._load_detection_runs(capture_id, trial_id=tr["id"]):
                tr_item.addChild(self._make_detection_run_item(dr))
            parent.addChild(tr_item)

        # Segmentations — grouped under a single "Segmentation" folder that
        # is itself a capture-level child, never nested under a trial even
        # when trial_id is set (see segmentation-ui-improvements design
        # doc, Issue 1): a segmentation routinely spans several trials or
        # predates trial boundaries entirely, unlike a detection run's
        # normal one-trial-scoped case, so the conditional trial/capture
        # nesting used for detection runs above would make the same row
        # jump parents as its range is extended. The group folder itself
        # isn't a real row -- id is just the capture_id, unused beyond
        # menu/selection dispatch.
        seg_runs = self._load_segmentation_runs(capture_id)
        if seg_runs:
            group_item = _make_item(ItemKind.SEGMENTATION_GROUP, capture_id, "Segmentation")
            group_item.setExpanded(True)
            for sq in seg_runs:
                group_item.addChild(self._make_segmentation_run_item(sq, trials))
            parent.addChild(group_item)

        # Detection runs not in any trial
        for dr in self._load_detection_runs(capture_id, trial_id=None):
            parent.addChild(self._make_detection_run_item(dr))

    def _load_segmentation_runs(self, capture_id: str):
        return self._conn.execute(
            "SELECT sq.id, sq.name, sq.time_start_s, sq.time_end_s, sq.created_at, "
            "       sq.quality_source, "
            "       (SELECT COUNT(*) FROM seg_masks_latest m WHERE m.seg_quality_run_id = sq.id) "
            "           AS n_masks "
            "FROM seg_quality_runs sq WHERE sq.shot_id = ? ORDER BY sq.created_at",
            (capture_id,),
        ).fetchall()

    def _make_segmentation_run_item(self, sq, trials) -> QTreeWidgetItem:
        label = sq["name"] or f"Segmentation  [{sq['quality_source']}]"
        if sq["time_start_s"] is not None and sq["time_end_s"] is not None:
            label += f"  ({sq['time_start_s']:.1f}s – {sq['time_end_s']:.1f}s)"
        label += f"  •  {sq['n_masks']} masks"
        item = _make_item(ItemKind.SEGMENTATION_RUN, sq["id"], label)

        tooltip_lines = [
            f"Created {_fmt_ts(sq['created_at'])}",
            "Time range shown is the range initially marked when this "
            "segmentation was created -- editing may have since covered "
            "more than this if the range was extended in a later session.",
        ]
        overlapping = _overlapping_trial_names(sq, trials)
        if overlapping:
            tooltip_lines.append("Covers: " + ", ".join(overlapping))
        item.setToolTip(0, "\n".join(tooltip_lines))
        return item

    def _load_detection_runs(self, capture_id: str, trial_id: str | None):
        if trial_id is None:
            return self._conn.execute(
                "SELECT id, name, detector_model, status, created_at, time_start_s, time_end_s "
                "FROM detection_runs "
                "WHERE shot_id = ? AND trial_id IS NULL ORDER BY created_at",
                (capture_id,),
            ).fetchall()
        return self._conn.execute(
            "SELECT id, name, detector_model, status, created_at, time_start_s, time_end_s "
            "FROM detection_runs "
            "WHERE shot_id = ? AND trial_id = ? ORDER BY created_at",
            (capture_id, trial_id),
        ).fetchall()

    def _make_detection_run_item(self, dr) -> QTreeWidgetItem:
        ts = _fmt_ts(dr["created_at"])
        status = display_status(self._conn, "detection_runs", dr["id"], dr["status"])
        label = f"{dr['name'] or 'Detection'}  {dr['time_start_s']:.1f}\u2013{dr['time_end_s']:.1f} s  {ts[:10]}"
        if status != "complete":
            label += f"  ({status})"
        item = _make_item(ItemKind.DETECTION_RUN, dr["id"], label)
        item.setToolTip(0, f"Detector {dr['detector_model']}\nRun {ts}\n{dr['id']}")
        if status in ("failed", INTERRUPTED):
            _grey(item)
        item.setExpanded(True)
        self._add_person_tracks(item, dr["id"])
        self._add_object_tracks(item, dr["id"])
        return item

    def _add_person_tracks(self, parent: QTreeWidgetItem, detection_run_id: str) -> None:
        # Excludes object sequences (marker-based-mocap design doc §7.1) --
        # those have no sequence_persons row and get their own branch via
        # _add_object_tracks, keyed by detection_runs.capture_object_id
        # rather than by "has no person name" (an ordinary person sequence
        # can also briefly have no sequence_persons row right after
        # finalising, so absence alone isn't a safe object signal).
        rows = self._conn.execute(
            "SELECT pos.id, pos.name, "
            "    GROUP_CONCAT(sp.person_name, ', ') AS person_names "
            "FROM pose_observation_sequences pos "
            "LEFT JOIN sequence_persons sp ON sp.sequence_id = pos.id "
            "JOIN detection_runs dr ON dr.id = pos.detection_run_id "
            "WHERE pos.detection_run_id = ? AND dr.capture_object_id IS NULL "
            "GROUP BY pos.id "
            "ORDER BY pos.time_start_s",
            (detection_run_id,),
        ).fetchall()
        for row in rows:
            label = row["person_names"] or row["name"] or "Person"
            seq_item = _make_item(ItemKind.PERSON_TRACK, row["id"], label)
            seq_item.setExpanded(True)
            self._add_tracking_runs(seq_item, row["id"])
            parent.addChild(seq_item)

    def _add_object_tracks(self, parent: QTreeWidgetItem, detection_run_id: str) -> None:
        """Object analog of _add_person_tracks (marker-based-mocap design
        doc §7.1) -- a finalised object sequence, labeled by
        its capture_objects row's own name rather than a person name."""
        rows = self._conn.execute(
            "SELECT pos.id, co.name AS object_name "
            "FROM pose_observation_sequences pos "
            "JOIN detection_runs dr ON dr.id = pos.detection_run_id "
            "JOIN capture_objects co ON co.id = dr.capture_object_id "
            "WHERE pos.detection_run_id = ? "
            "ORDER BY pos.time_start_s",
            (detection_run_id,),
        ).fetchall()
        for row in rows:
            seq_item = _make_item(ItemKind.OBJECT_TRACK, row["id"], row["object_name"] or "Object")
            seq_item.setExpanded(True)
            self._add_tracking_runs(seq_item, row["id"])
            parent.addChild(seq_item)

    def _add_tracking_runs(self, parent: QTreeWidgetItem, sequence_id: str) -> None:
        runs = self._conn.execute(
            "SELECT tr.id, tr.name, s.name AS skel_name, tr.ran_at, tr.notes, tr.status, tr.failure "
            "FROM tracking_runs tr "
            "LEFT JOIN skeletons s ON s.id = tr.skeleton_id "
            "WHERE tr.observation_sequence_id = ? ORDER BY tr.ran_at",
            (sequence_id,),
        ).fetchall()
        names = tracking_run_names(self._conn, [run["id"] for run in runs])
        for run in runs:
            status = display_status(self._conn, "tracking_runs", run["id"], run["status"])
            label = tracking_run_label(run["id"], names[run["id"]], run["skel_name"], run["ran_at"], status)
            item = _make_item(ItemKind.TRACKING_RUN, run["id"], label)
            item.setToolTip(0, "\n".join(x for x in (run["name"], run["id"], run["notes"], run["failure"]) if x))
            if status != "complete":
                _grey(item)
            parent.addChild(item)

    # ------------------------------------------------------------------
    # Private — selection
    # ------------------------------------------------------------------

    def _on_item_changed(self, current: QTreeWidgetItem, _prev) -> None:
        if current is None:
            return
        self._kept_over_reload = False
        kind = current.data(0, _KIND)
        if not isinstance(kind, ItemKind):
            kind = ItemKind(kind)
        item_id: str = current.data(0, _ID)
        if kind == ItemKind.CAPTURE:
            self.capture_selected.emit(item_id)
        elif kind == ItemKind.TRIAL:
            self.trial_selected.emit(item_id)
        elif kind == ItemKind.SEGMENTATION_RUN:
            self.segmentation_run_selected.emit(item_id)
        elif kind == ItemKind.DETECTION_RUN:
            self.detection_run_selected.emit(item_id)
        elif kind == ItemKind.PERSON_TRACK:
            self.person_track_selected.emit(item_id)
        elif kind == ItemKind.OBJECT_TRACK:
            self.object_track_selected.emit(item_id)
        elif kind == ItemKind.TRACKING_RUN:
            self.tracking_run_selected.emit(item_id)
        self.selection_changed.emit(kind.value, item_id)

    def _on_item_clicked(self, item: QTreeWidgetItem, _column: int) -> None:
        # A click that changes the current item has already announced it.
        if self._kept_over_reload:
            self._on_item_changed(item, item)

    def _current_id(self) -> str | None:
        item = self.currentItem()
        return item.data(0, _ID) if item else None

    def restore_selection(self, item_id: str | None) -> None:
        if item_id is None:
            return
        for item in _iter_items(self):
            if item.data(0, _ID) == item_id:
                self.setCurrentItem(item)
                return

    def _restore_selection(self, item_id: str | None) -> None:
        self.restore_selection(item_id)

    # ------------------------------------------------------------------
    # Private — context menu
    # ------------------------------------------------------------------

    def _on_context_menu(self, pos) -> None:
        item = self.itemAt(pos)
        if item is None:
            return
        kind = item.data(0, _KIND)
        if not isinstance(kind, ItemKind):
            kind = ItemKind(kind)
        item_id: str = item.data(0, _ID)
        if kind == ItemKind.SEGMENTATION_GROUP:
            return  # a folder, with nothing to do on it
        menu = QMenu(self)
        {
            ItemKind.CAPTURE:            self._capture_menu,
            ItemKind.TRIAL:              self._trial_menu,
            ItemKind.SEGMENTATION_RUN:   self._segmentation_run_menu,
            ItemKind.DETECTION_RUN:      self._detection_run_menu,
            ItemKind.PERSON_TRACK:       self._person_track_menu,
            ItemKind.OBJECT_TRACK:       self._object_track_menu,
            ItemKind.TRACKING_RUN:       self._tracking_run_menu,
        }[kind](menu, item_id)
        menu.exec(self.viewport().mapToGlobal(pos))

    def _capture_menu(self, menu: QMenu, capture_id: str) -> None:
        menu.addAction("Delete capture").triggered.connect(
            lambda: self._delete(Kind.CAPTURE, capture_id)
        )

    def _trial_menu(self, menu: QMenu, trial_id: str) -> None:
        menu.addAction("Rename…").triggered.connect(
            lambda: self._rename_trial(trial_id)
        )
        calibration = menu.addAction("Subject calibration trial")
        calibration.setCheckable(True)
        row = self._conn and self._conn.execute("SELECT role FROM trials WHERE id = ?", (trial_id,)).fetchone()
        calibration.setChecked(bool(row) and row[0] == CALIBRATION_ROLE)
        calibration.triggered.connect(lambda checked: self._set_trial_role(trial_id, checked))
        if calibration.isChecked():
            menu.addAction("Calibrate subject…").triggered.connect(
                lambda: self.subject_calibration_requested.emit(trial_id, ""))
        if self.fine_job is not None:
            why = self.fine_job.trial_refusal(self._conn, trial_id)
            fine = menu.addAction("Fine timing" + (f" ({why})" if why else ""))
            fine.setEnabled(not why)
            fine.triggered.connect(lambda: self.fine_job.start_trial(self._conn, trial_id))
        menu.addSeparator()
        menu.addAction("Delete trial").triggered.connect(
            lambda: self._delete(Kind.TRIAL, trial_id)
        )

    def _segmentation_run_menu(self, menu: QMenu, seg_run_id: str) -> None:
        menu.addAction("Open / Continue…").triggered.connect(
            lambda: self.segmentation_run_open_requested.emit(seg_run_id)
        )
        menu.addAction("Rename…").triggered.connect(
            lambda: self._rename_segmentation_run(seg_run_id)
        )
        menu.addSeparator()
        menu.addAction("Delete segmentation").triggered.connect(
            lambda: self._delete_segmentation_run(seg_run_id)
        )

    def _detection_run_menu(self, menu: QMenu, run_id: str) -> None:
        menu.addAction("Rename…").triggered.connect(lambda: self._rename_detection_run(run_id))
        menu.addAction("Copy run id").triggered.connect(lambda: QApplication.clipboard().setText(run_id))
        menu.addSeparator()
        menu.addAction("Delete run").triggered.connect(
            lambda: self._delete(Kind.DETECTION_RUN, run_id)
        )

    def _marker_job_actions(self, menu: QMenu, seq_id: str) -> None:
        menu.addAction("Calibrate markers…").triggered.connect(lambda: self.calibrate_requested.emit(seq_id))
        menu.addAction("Make a mask from the tracked pose…").triggered.connect(
            lambda: self.mask_from_pose_requested.emit(seq_id))
        menu.addSeparator()

    def _person_track_menu(self, menu: QMenu, seq_id: str) -> None:
        menu.addAction("Calibrate subject…").triggered.connect(
            lambda: self.subject_calibration_requested.emit("", seq_id))
        menu.addAction("Rename…").triggered.connect(
            lambda: self._rename_person(seq_id)
        )
        self._marker_job_actions(menu, seq_id)
        menu.addAction("Delete person").triggered.connect(
            lambda: self._delete(Kind.SEQUENCE, seq_id)
        )

    def _object_track_menu(self, menu: QMenu, seq_id: str) -> None:
        # No rename here -- an object sequence's display name comes from
        # its capture_objects row (renamed via CaptureObjectsSection), not
        # the sequence itself.
        self._marker_job_actions(menu, seq_id)
        menu.addAction("Delete object sequence").triggered.connect(
            lambda: self._delete(Kind.SEQUENCE, seq_id)
        )

    def _rename_detection_run(self, run_id: str) -> None:
        current = self._conn.execute("SELECT name FROM detection_runs WHERE id = ?", (run_id,)).fetchone()
        name, ok = QInputDialog.getText(self, "Rename detection run", "Run name (empty clears it):",
                                        text=(current["name"] if current and current["name"] else ""))
        if ok:
            rename(self._conn, "detection_runs", run_id, name)
            self.reload()

    def _tracking_run_menu(self, menu: QMenu, run_id: str) -> None:
        menu.addAction("Rename…").triggered.connect(lambda: self._rename_tracking_run(run_id))
        menu.addAction("Copy run id").triggered.connect(lambda: QApplication.clipboard().setText(run_id))
        menu.addSeparator()
        menu.addAction("Delete run").triggered.connect(
            lambda: self._delete(Kind.TRACKING_RUN, run_id)
        )

    # ------------------------------------------------------------------
    # Private — rename helpers
    # ------------------------------------------------------------------

    def _rename_tracking_run(self, run_id: str) -> None:
        current = self._conn.execute("SELECT name FROM tracking_runs WHERE id = ?", (run_id,)).fetchone()
        name, ok = QInputDialog.getText(self, "Rename tracking run", "Run name (empty clears it):",
                                        text=(current["name"] if current and current["name"] else ""))
        if not ok:
            return
        self._conn.execute("UPDATE tracking_runs SET name = ? WHERE id = ?", (name.strip() or None, run_id))
        self._conn.commit()
        self.reload()

    def _rename_trial(self, trial_id: str) -> None:
        current = self._conn.execute(
            "SELECT name FROM trials WHERE id = ?", (trial_id,)
        ).fetchone()
        current_name = current["name"] if current else ""
        name, ok = QInputDialog.getText(self, "Rename trial", "Trial name:", text=current_name or "")
        if not ok:
            return
        self._conn.execute("UPDATE trials SET name = ? WHERE id = ?", (name.strip(), trial_id))
        self._conn.commit()
        self.reload()

    def _set_trial_role(self, trial_id: str, calibration: bool) -> None:
        set_trial_role(self._conn, trial_id, CALIBRATION_ROLE if calibration else None)
        self.reload()

    def _rename_person(self, seq_id: str) -> None:
        current = self._conn.execute(
            "SELECT name FROM pose_observation_sequences WHERE id = ?", (seq_id,)
        ).fetchone()
        current_name = current["name"] if current else ""
        name, ok = QInputDialog.getText(self, "Rename person", "Person name:", text=current_name or "")
        if not ok:
            return
        self._conn.execute(
            "UPDATE pose_observation_sequences SET name = ? WHERE id = ?",
            (name.strip(), seq_id),
        )
        self._conn.commit()
        self.reload()

    def _rename_segmentation_run(self, seg_run_id: str) -> None:
        current = self._conn.execute(
            "SELECT name FROM seg_quality_runs WHERE id = ?", (seg_run_id,)
        ).fetchone()
        current_name = current["name"] if current else ""
        name, ok = QInputDialog.getText(
            self, "Rename segmentation", "Name:", text=current_name or ""
        )
        if not ok:
            return
        rename_segmentation(self._conn, seg_run_id, name)
        self.reload()

    # ------------------------------------------------------------------
    # Private — delete helpers
    # ------------------------------------------------------------------

    def _delete_segmentation_run(self, seg_run_id: str) -> None:
        """Delete a segmentation and its masks.

        Deliberately a pragmatic warning rather than a precise "was this
        used?" check: detection_runs has no column recording which
        seg_quality_run it was created from, so detecting real downstream
        usage would need a fuzzy time/coverage-overlap heuristic. Any
        detection run already built from this segmentation keeps its own
        data untouched either way -- deleting only removes this row's
        ability to be selected or continued for *future* pose-extraction
        jobs. See segmentation-ui-improvements design doc, Issue 1.
        """
        if not _ask_delete(
            self,
            "Delete this segmentation?\n\n"
            "Any detection runs already created from it keep their own "
            "data -- this only removes the segmentation itself, which "
            "will no longer be selectable or continuable afterwards.",
        ):
            return
        try:
            delete(self._conn, Kind.SEGMENTATION, seg_run_id)
        except (DeletionRefused, sqlite3.Error) as error:
            report_failure(self, error)
            return
        self.reload()

    def _delete(self, kind: Kind, item_id: str) -> None:
        name = next((i.text(0).strip() for i in _iter_items(self) if i.data(0, _ID) == item_id), item_id)
        if confirm_and_delete(self, self._conn, kind, item_id, name):
            self.reload()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_item(kind: ItemKind, item_id: str, label: str) -> QTreeWidgetItem:
    item = QTreeWidgetItem([label])
    item.setData(0, _KIND, kind)
    item.setData(0, _ID, item_id)
    return item


def tracking_run_label(
    run_id: str, name: str | None, skeleton: str | None, ran_at: str | None, status: str = "complete"
) -> str:
    """Tree text of a tracking run: its name (or "Tracking run"), the first 8 characters of its id, skeleton and time.

    A run that is not complete (running, failed or interrupted) gets its status appended.
    """
    label = f"{name or 'Tracking run'}  ·{run_id[:8]}·  [{skeleton or '?'}]  {_fmt_ts(ran_at)}"
    return label if status == "complete" else f"{label}  ({status})"


def _grey(item: QTreeWidgetItem) -> None:
    from PySide6.QtGui import QColor
    item.setForeground(0, QColor("gray"))


def _fmt_ts(ts: str | None) -> str:
    if not ts:
        return ""
    return ts[:16].replace("T", " ")


def _ask_delete(parent, message: str = "Delete this item and all its data?") -> bool:
    return QMessageBox.question(
        parent,
        "Confirm delete",
        message,
        QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
    ) == QMessageBox.StandardButton.Yes


def _overlapping_trial_names(sq, trials) -> list[str]:
    """Trial names whose [time_start_s, time_end_s) intersects *sq*'s own
    range -- computed on demand, never stored, so it can't go stale the
    way sq's own recorded range already can (see the tooltip note in
    _make_segmentation_run_item)."""
    if sq["time_start_s"] is None or sq["time_end_s"] is None:
        return []
    names = []
    for tr in trials:
        if tr["time_start_s"] is None or tr["time_end_s"] is None:
            continue
        if tr["time_start_s"] < sq["time_end_s"] and tr["time_end_s"] > sq["time_start_s"]:
            names.append(tr["name"] or "Unnamed trial")
    return names


def _iter_items(tree: QTreeWidget):
    """Yield all QTreeWidgetItems in tree."""
    stack = [tree.invisibleRootItem()]
    while stack:
        node = stack.pop()
        for i in range(node.childCount()):
            child = node.child(i)
            yield child
            stack.append(child)
