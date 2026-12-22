# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""Brings capture folders into the open session with ``posetrak capture import`` and shows what it did.

The command runs in a process of its own: it checks every video, which can take minutes, and stopping the
process undoes the unfinished import, because each folder is imported in one transaction.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

from PySide6.QtCore import QProcess, QProcessEnvironment, Qt
from PySide6.QtWidgets import (
    QDialog, QHBoxLayout, QInputDialog, QLabel, QListWidget, QListWidgetItem, QPlainTextEdit, QProgressBar, QPushButton,
    QVBoxLayout, QWidget,
)

from app.setup.job_runner import confirm_stop_and_close
from app.ui.missing_videos import Task, start
from posetrak.db.capture_db import FILE_NAME
from posetrak.db.folder_writer import PACKAGE_ROOT

_MARKS = (FILE_NAME, "capture.json", "manifest.json")
_DIFFERENCE = re.compile(r"^  (.*) \[--use-folder (\S+)\]$", re.MULTILINE)
_CAPTURE = re.compile(r"^capture_id: (\S+)$", re.MULTILINE)


def capture_folders(folder: Path) -> list[Path]:
    """The capture folders a person means by choosing *folder*: itself, else those directly in it."""
    def is_one(path: Path) -> bool:
        return any((path / name).is_file() for name in _MARKS)

    return [folder] if is_one(folder) else sorted(p for p in folder.iterdir() if p.is_dir() and is_one(p))


class OpenCaptureFolderDialog(QDialog):
    """Imports the capture folders in a chosen folder one after the other."""

    def __init__(self, folder: Path, session_path: Path, session_id: str, registry_path: Path | None,
                 parent: QWidget | None = None) -> None:
        """Start importing.

        Args:
            folder: A capture folder, or one with capture folders in it.
            session_path: The session database.
            session_id: ``mocap_sessions.id`` that new captures are added to.
            registry_path: The registry, or None.
            parent: The window this one belongs to.
        """
        super().__init__(parent)
        self.setWindowTitle("Open capture folder")
        self.resize(760, 480)
        self.capture_ids: list[str] = []  # captures.id of what was imported
        # Absolute, because the command runs in another working directory.
        folder, self._session_path, self._session_id = folder.absolute(), session_path.absolute(), session_id
        self._registry_path = registry_path.absolute() if registry_path else None
        self._waiting: list[tuple[Path, tuple[str, ...]]] = []  # (folder, further options)
        self._process: QProcess | None = None
        self._stopped = False
        self.status = QLabel(f"Looking for captures in {folder}…")
        self.status.setTextFormat(Qt.TextFormat.PlainText)
        self.status.setWordWrap(True)
        self.bar = QProgressBar()
        self.bar.setRange(0, 0)
        self.output = QPlainTextEdit()
        self.output.setReadOnly(True)
        self.differences = QListWidget()
        self.differences_label = QLabel("These differ in the folder. What is in this session was kept; tick what to "
                                        "take from the folder instead:")
        self.differences_label.setWordWrap(True)
        self.take_button = QPushButton("Use the folder's version")
        self.take_button.clicked.connect(self._take_folder_versions)
        self.close_button = QPushButton()
        self.close_button.clicked.connect(self.reject)
        buttons = QHBoxLayout()
        buttons.addStretch()
        buttons.addWidget(self.take_button)
        buttons.addWidget(self.close_button)
        layout = QVBoxLayout(self)
        for widget in (self.status, self.bar):
            layout.addWidget(widget)
        layout.addWidget(self.output, 2)
        layout.addWidget(self.differences_label)
        layout.addWidget(self.differences, 1)
        layout.addLayout(buttons)
        self._show_running(True)
        self._task: Task | None = Task(lambda _task: capture_folders(folder))
        self._task.finished.connect(self._found)
        self._task.error.connect(self._not_found)
        start(self._task)

    def _found(self, folders: list[Path]) -> None:
        """Import the folders that were found."""
        self._task = None
        if not folders:
            self._not_found("No capture was found there. A capture folder holds a capture.db, a capture.json or a "
                            "manifest.json.")
            return
        self._waiting = [(folder, ()) for folder in folders]
        self._next()

    def _not_found(self, text: str) -> None:
        """Say why nothing is imported."""
        self._task = None
        self._show_running(False)
        self.status.setText(text)

    def _show_running(self, running: bool) -> None:
        """Show the progress, or the differences once all is done."""
        self.bar.setVisible(running)
        self.close_button.setText("Cancel" if running else "Close")
        for widget in (self.differences_label, self.differences, self.take_button):
            widget.setVisible(not running and self.differences.count() > 0)

    def _next(self) -> None:
        """Import the next folder; after the last one say how many there were."""
        if not self._waiting:
            self._show_running(False)
            count = len(self.capture_ids)
            self.status.setText(
                f"{count} capture{'' if count == 1 else 's'} opened." if count else "Nothing was opened.")
            return
        self._folder, options = self._waiting.pop(0)
        self._show_running(True)
        self.status.setText(f"Opening {self._folder}…")
        self.output.appendPlainText(f"{self._folder}")
        self._text = ""
        registry = ["--registry", str(self._registry_path)] if self._registry_path else []
        self._process = QProcess(self)
        environment = QProcessEnvironment.systemEnvironment()
        environment.insert("PYTHONUTF8", "1")
        self._process.setProcessEnvironment(environment)
        self._process.setWorkingDirectory(str(PACKAGE_ROOT))
        self._process.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
        self._process.readyRead.connect(self._read)
        self._process.finished.connect(self._ended)
        self._process.errorOccurred.connect(
            lambda error: self._ended(1) if error is QProcess.ProcessError.FailedToStart else None)
        self._process.start(sys.executable, [
            "-c", "from posetrak.cli.main import main; main()", "--session", str(self._session_path), *registry,
            "capture", "import", str(self._folder), "--session-id", self._session_id, *options])

    def _read(self) -> None:
        """Show what the command has printed since the last time."""
        text = bytes(self._process.readAll()).decode("utf-8", "replace").replace("\r\n", "\n")
        self._text += text
        self.output.appendPlainText(text.rstrip("\n"))

    def _ended(self, exit_code: int, *_status) -> None:
        """Take the capture and the differences from the output, or ask for a number that is free."""
        self._read()
        self._process = None  # the window owns the ended process, and deletes it with itself
        if self._stopped:
            return
        found = _CAPTURE.search(self._text)
        if exit_code == 0 and found:
            if found[1] not in self.capture_ids:
                self.capture_ids.append(found[1])
            for text, key in _DIFFERENCE.findall(self._text):
                item = QListWidgetItem(text)
                item.setCheckState(Qt.CheckState.Unchecked)
                item.setData(Qt.ItemDataRole.UserRole, (self._folder, key))
                self.differences.addItem(item)
        elif "pass --number" in self._text:
            number, chosen = QInputDialog.getInt(
                self, "Capture number", f"This session has another capture with the number of {self._folder.name}.\n"
                "Open it as capture number:", 1, 1, 9_999_999)
            if chosen:
                self._waiting.insert(0, (self._folder, ("--number", str(number))))
        self._next()

    def _take_folder_versions(self) -> None:
        """Import again with the folder's version of what is ticked."""
        chosen: dict[Path, list[str]] = {}
        for index in range(self.differences.count()):
            item = self.differences.item(index)
            if item.checkState() is Qt.CheckState.Checked:
                folder, key = item.data(Qt.ItemDataRole.UserRole)
                chosen.setdefault(folder, []).extend(("--use-folder", key))
        if not chosen:
            return
        # Importing again lists what still differs in these folders.
        for index in reversed(range(self.differences.count())):
            if self.differences.item(index).data(Qt.ItemDataRole.UserRole)[0] in chosen:
                self.differences.takeItem(index)
        self._waiting = [(folder, tuple(options)) for folder, options in chosen.items()]
        self._next()

    def done(self, result: int) -> None:
        """Close; a running import is stopped after asking, which leaves the session as it was before it."""
        if self._process is not None:
            if not confirm_stop_and_close(self):
                return
            self._stopped = True
            if self._process is not None:  # it can have ended while the question was open
                self._process.kill()
                self._process.waitForFinished(5000)
        if self._task is not None:
            self._task.finished.disconnect(self._found)
            self._task.error.disconnect(self._not_found)
            self._task = None
        super().done(result)
