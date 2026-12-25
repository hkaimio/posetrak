# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""The row of a capture's page that exports the capture into its folder and says when that was last done."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt, QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import QHBoxLayout, QLabel, QPushButton, QWidget

from app.ui.missing_videos import Databases, Task, start
from posetrak.db.folder_writer import FolderState, export_capture, folder_state

_exports: dict[tuple[Path, str], Task] = {}  # the last export of a capture; it goes on when its page is left


class FolderRow(QWidget):
    """When a capture was last exported, with buttons to do it and to open the folder; hidden without a folder."""

    ended = Signal(str)  # an export ended: why it failed, or ""

    def __init__(self, databases: Databases, capture_id: str, parent: QWidget | None = None) -> None:
        """Look the state up.

        Args:
            databases: The files of the session and the registry.
            capture_id: ``captures.id``.
            parent: The page.
        """
        super().__init__(parent)
        self._databases, self._capture_id = databases, capture_id
        self._folder: Path | None = None
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        self.label = QLabel()
        self.label.setWordWrap(True)
        self.export_button = QPushButton("Export capture")
        self.export_button.setToolTip("Writes everything about the capture to capture.db in its folder, to open it in "
                                      "another session")
        self.export_button.clicked.connect(self._export)
        self.show_button = QPushButton("Show folder")
        self.show_button.clicked.connect(
            lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(str(self._folder))))
        row.addWidget(self.label, 1)
        for button in (self.export_button, self.show_button):
            button.setFocusPolicy(Qt.FocusPolicy.TabFocus)
            row.addWidget(button)
        self.hide()
        self._look()

    def _look(self) -> None:
        def state(_task: Task) -> FolderState:
            with self._databases.opened() as (conn, _registry):
                return folder_state(conn, self._capture_id)

        task = Task(state)
        task.finished.connect(self._show)
        start(task)

    def _show(self, state: FolderState) -> None:
        self._folder = state.folder
        self.setVisible(state.folder is not None)
        self.label.setText(f"Folder: {state.text}")
        running = _exports.get((self._databases.session, self._capture_id))
        if running is not None and not running.isFinished():
            self._follow(running)

    def _export(self) -> None:
        databases, capture_id = self._databases, self._capture_id
        task = Task(lambda _task: export_capture(databases.session, databases.registry, capture_id))
        _exports[databases.session, capture_id] = task
        self._follow(task)
        start(task)

    def _follow(self, task: Task) -> None:
        self.label.setText("Exporting…")
        self.export_button.setEnabled(False)
        task.finished.connect(self._exported)

    def _exported(self, problem: str) -> None:
        self.export_button.setEnabled(True)
        if problem:
            self.label.setText(problem)
        else:
            self._look()
        self.ended.emit(problem)
