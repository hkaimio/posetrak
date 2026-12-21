# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""Dialog for fixing which camera recorded each video of a capture.

Opened from the capture panel's "Cameras…" button. The rows are the capture's
videos (by file name); choosing another camera for a row and exchanging the
cameras of two rows is done here, never by swapping file paths, so that the
sync points stay with their videos (see ``posetrak.db.reassign_camera``).
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QLabel,
    QMessageBox,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
)

from posetrak.db.db import current_id, set_capture_video_intrinsics
from posetrak.db.reassign_camera import (
    Assignment,
    CameraReassignError,
    reassign_cameras,
    runs_referencing_capture,
)


class ReassignCameraDialog(QDialog):
    def __init__(self, conn: sqlite3.Connection, capture_id: str, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Reassign cameras")
        self.setMinimumWidth(560)
        self._conn = conn
        self._capture_id = capture_id
        self.changed = False

        cameras = conn.execute("SELECT id, label FROM camera_instances ORDER BY label").fetchall()
        self._videos = conn.execute(
            "SELECT id, file_path, camera_instance_id FROM capture_videos "
            "WHERE shot_id = ? ORDER BY file_path", (capture_id,)).fetchall()

        self._table = QTableWidget(len(self._videos), 2)
        self._table.setHorizontalHeaderLabels(["Video", "Camera"])
        self._table.horizontalHeader().setStretchLastSection(True)
        self._table.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self._table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self._combos: list[QComboBox] = []
        for row, (_, path, cam_id) in enumerate(self._videos):
            item = QTableWidgetItem(Path(path).name)
            item.setToolTip(path)
            self._table.setItem(row, 0, item)
            combo = QComboBox()
            for cid, label in cameras:
                combo.addItem(label, cid)
            combo.setCurrentIndex(combo.findData(cam_id))
            self._table.setCellWidget(row, 1, combo)
            self._combos.append(combo)
        self._table.resizeColumnToContents(0)

        hint = QLabel(
            "Change the camera of a video, or exchange the cameras of two videos. File paths and "
            "sync points stay with their videos. Intrinsics follow the camera mode of the new camera."
        )
        hint.setWordWrap(True)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Apply | QDialogButtonBox.StandardButton.Close)
        buttons.button(QDialogButtonBox.StandardButton.Apply).clicked.connect(lambda: self._apply())
        buttons.rejected.connect(self.reject)

        layout = QVBoxLayout(self)
        layout.addWidget(hint)
        layout.addWidget(self._table, 1)
        layout.addWidget(buttons)

    def assignments(self) -> list[Assignment]:
        """The rows whose camera was changed."""
        return [
            Assignment(vid, combo.currentData())
            for (vid, _, cam_id), combo in zip(self._videos, self._combos)
            if combo.currentData() != cam_id
        ]

    def _apply(self, *, confirm_recompute: bool | None = None) -> None:
        todo = self.assignments()
        if not todo:
            return
        if confirm_recompute is None:
            existing = {k: n for k, n in runs_referencing_capture(self._conn, self._capture_id).items() if n}
            confirm_recompute = False
            if existing:
                what = ", ".join(f"{n} {k}" for k, n in existing.items())
                confirm_recompute = QMessageBox.question(
                    self, "Results exist",
                    f"This capture has {what}, which keep the old camera ids.\n\n"
                    "Reassign the cameras anyway and recompute them afterwards?",
                ) == QMessageBox.StandardButton.Yes
                if not confirm_recompute:
                    return
        try:
            warnings = reassign_cameras(self._conn, self._capture_id, todo, confirm_recompute=confirm_recompute)
        except CameraReassignError as exc:
            QMessageBox.warning(self, "Cannot reassign cameras", str(exc))
            return
        self.changed = True
        if warnings:
            QMessageBox.information(self, "Cameras reassigned", "\n\n".join(warnings))
        self.accept()


class SetIntrinsicsDialog(QDialog):
    """Choose the lens calibration (from the registry) of one camera's videos in a capture."""

    def __init__(self, conn: sqlite3.Connection, registry: sqlite3.Connection,
                 capture_id: str, parent=None) -> None:
        """Build the dialog for the cameras that have videos in a capture.

        Args:
            conn: Session database.
            registry: Registry database that holds the calibrations.
            capture_id: captures.id of the capture.
            parent: Parent widget.
        """
        super().__init__(parent)
        self.setWindowTitle("Set intrinsics")
        self.setMinimumWidth(560)
        self._conn = conn
        self._registry = registry
        self._capture_id = capture_id
        self.changed = False

        self._camera = QComboBox()
        self._calibration = QComboBox()
        rows = conn.execute(
            "SELECT DISTINCT v.camera_instance_id, i.label FROM capture_videos v "
            "JOIN camera_instances i ON i.id = v.camera_instance_id "
            "WHERE v.shot_id = ? ORDER BY i.label", (capture_id,)).fetchall()
        for camera_id, label in rows:
            self._camera.addItem(label, camera_id)
        self._camera.currentIndexChanged.connect(self._fill_calibrations)
        self._fill_calibrations()

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Apply | QDialogButtonBox.StandardButton.Close)
        buttons.button(QDialogButtonBox.StandardButton.Apply).clicked.connect(lambda: self._apply())
        buttons.rejected.connect(self.reject)
        layout = QFormLayout(self)
        layout.addRow("Camera:", self._camera)
        layout.addRow("Calibration:", self._calibration)
        layout.addRow(buttons)

    def _fill_calibrations(self) -> None:
        """List the calibrations of the selected camera's model, with the one in use selected."""
        camera_id = self._camera.currentData()
        current = self._conn.execute(
            "SELECT intrinsics_calibration_id FROM capture_videos "
            "WHERE shot_id = ? AND camera_instance_id = ?", (self._capture_id, camera_id)).fetchone()
        self._calibration.clear()
        for calib_id, when, tool, fx, width, height, notes in self._registry.execute(
            "SELECT c.id, c.calibrated_at, c.calibration_tool, c.fx, m.width_px, m.height_px, c.notes "
            "FROM intrinsics_calibrations c JOIN camera_modes m ON m.id = c.camera_mode_id "
            "JOIN camera_instances i ON i.camera_model_id = m.camera_model_id "
            "WHERE i.id = ? ORDER BY c.calibrated_at DESC",
                (current_id(self._registry, "camera_instances", camera_id),)):
            self._calibration.addItem(
                f"{when[:10]}  {width}x{height}  fx {fx:.0f}  {tool}  {notes or ''}  [{calib_id[:8]}]",
                calib_id)
        if current:
            self._calibration.setCurrentIndex(max(0, self._calibration.findData(
                current_id(self._registry, "intrinsics_calibrations", current[0]))))

    def _apply(self) -> None:
        """Set the chosen calibration, show refusals and warnings, and close on success."""
        if self._calibration.currentData() is None:
            return
        try:
            warnings = set_capture_video_intrinsics(
                self._conn, self._registry, self._capture_id,
                self._camera.currentData(), self._calibration.currentData())
        except ValueError as exc:
            QMessageBox.warning(self, "Cannot set intrinsics", str(exc))
            return
        self.changed = True
        if warnings:
            QMessageBox.information(self, "Intrinsics set", "\n\n".join(warnings))
        self.accept()
