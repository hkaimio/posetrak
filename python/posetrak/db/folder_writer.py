# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""Exports a capture into its capture folder as ``capture.db``, and tells when that was last done.

People work in the session; the file is a copy that is written only when a person asks for it. A ``capture.db``
that this session has neither written nor imported holds work from elsewhere. It is never replaced; importing the
folder first solves it.
"""

from __future__ import annotations

import datetime
import errno
import os
import sqlite3
import subprocess
import sys
import uuid
from dataclasses import dataclass
from pathlib import Path

from posetrak.db import capture_json
from posetrak.db.capture_db import FILE_NAME, capture_db_id, capture_folder_of, write_capture_db

#: Where the command line is started, so that it is this copy of the package that runs.
PACKAGE_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class FolderState:
    """When a capture was last exported into its folder."""

    folder: Path | None  # None: the capture has no folder
    exported_at: datetime.datetime | None = None  # local time of the file; None: there is none
    problem: str = ""  # why it cannot be exported now

    @property
    def text(self) -> str:
        """The state in words, for every program that shows it."""
        if self.folder is None:
            return "No capture folder"
        if self.problem:
            return f"Cannot be exported: {self.problem}"
        if self.exported_at is None:
            return "Not exported yet"
        today = self.exported_at.date() == datetime.datetime.now().date()
        return f"Last exported {self.exported_at:%H:%M}" if today else f"Last exported {self.exported_at:%Y-%m-%d %H:%M}"

    def view(self) -> dict:
        """The state as plain values for JSON."""
        return {"text": self.text, "problem": self.problem, "folder": self.folder.as_posix() if self.folder else None,
                "exported_at": self.exported_at.isoformat(timespec="seconds") if self.exported_at else None}


def _row(session: sqlite3.Connection, capture_id: str) -> tuple[str | None, str | None, str | None]:
    """``folder``, ``file_id`` and ``writing_id`` of the capture."""
    return session.execute("SELECT folder, file_id, writing_id FROM capture_folder_writes WHERE capture_id = ?",
                           (capture_id,)).fetchone() or (None, None, None)


def _set(session: sqlite3.Connection, capture_id: str, **values) -> None:
    with session:
        session.execute("INSERT INTO capture_folder_writes (capture_id) VALUES (?) ON CONFLICT DO NOTHING",
                        (capture_id,))
        session.execute(f"UPDATE capture_folder_writes SET {', '.join(f'{c} = ?' for c in values)} "
                        "WHERE capture_id = ?", (*values.values(), capture_id))


def foreign_work(session: sqlite3.Connection, capture_id: str, folder: Path) -> str:
    """Why nothing of a capture may be written into a folder.

    Args:
        session: The session database.
        capture_id: ``captures.id``.
        folder: The folder.

    Returns:
        A sentence for the user; "" if it may be written.

    Raises:
        OSError: If the folder cannot be read.
    """
    if capture_json.holds_other_capture(session, capture_id, folder):
        return f"{folder} holds another capture"
    if capture_db_id(folder) in (None, *_row(session, capture_id)[1:]):
        return ""
    return (f"its {FILE_NAME} has work that is not in this session. Take it in first with: "
            f"posetrak capture import \"{folder}\"")


def find_folder(session: sqlite3.Connection, capture_id: str) -> Path | None:
    """The capture folder of a capture: the one its videos are in, else the noted one; None if it has none.

    Args:
        session: The session database.
        capture_id: ``captures.id``.
    """
    noted = _row(session, capture_id)[0]
    return capture_folder_of(session, capture_id) or (Path(noted) if noted and Path(noted).is_dir() else None)


def folder_state(session: sqlite3.Connection, capture_id: str) -> FolderState:
    """When a capture was last exported, and whether it can be now.

    Args:
        session: The session database; only read.
        capture_id: ``captures.id``.
    """
    if (folder := find_folder(session, capture_id)) is None:
        return FolderState(None)
    try:
        at = datetime.datetime.fromtimestamp((folder / FILE_NAME).stat().st_mtime)
    except FileNotFoundError:
        at = None
    return FolderState(folder, at, foreign_work(session, capture_id, folder))


def failure(exc: Exception) -> str:
    """Why an export failed, for the user."""
    if getattr(exc, "errno", None) == errno.ENOSPC or "disk is full" in str(exc):
        return "the disk is full"
    if isinstance(exc, PermissionError):
        return f"another program has a file of the folder open, or it is write-protected ({exc.filename})"
    return str(exc)


def write_folder(session: sqlite3.Connection, capture_id: str, folder: Path,
                 registry: sqlite3.Connection | None = None) -> Path:
    """Write everything about a capture into a folder.

    Args:
        session: The session, without an open transaction.
        capture_id: ``captures.id``.
        folder: The capture folder, or another one for a copy.
        registry: Where the camera descriptions of ``capture.json`` are read from too; None for only the session.

    Returns:
        The ``capture.db`` written.

    Raises:
        ValueError: If the folder has work that is not in this session, or the capture cannot be copied.
        OSError: If a file cannot be written.
        sqlite3.Error: If a database cannot be read or written.
    """
    folder = Path(folder).resolve()
    own, name = find_folder(session, capture_id), str(uuid.uuid4())
    is_own = own is None or own.resolve() == folder
    if foreign := foreign_work(session, capture_id, folder):
        raise ValueError(foreign if is_own else f"{folder} has a {FILE_NAME} that is not of this session's last "
                         "export; choose another folder")
    # Recorded before the file exists, so that a file whose writer died before recording it is known. Of a copy
    # elsewhere nothing else is recorded: the file in the capture's own folder stays the known one.
    _set(session, capture_id, writing_id=name, **(dict(folder=folder.as_posix()) if is_own else {}))
    path = write_capture_db(session, capture_id, folder, file_id=name)
    capture_json.copy_timing(session, capture_id, folder)
    capture_json.write(folder, capture_json.build(session, capture_id, folder, registry))
    if is_own:
        _set(session, capture_id, file_id=name)
    return path


def export_capture(session_path: Path, registry_path: Path | None, capture_id: str) -> str:
    """Export a capture with ``posetrak capture write-folder`` in a process of its own, and wait for it.

    A large capture takes neither the time nor the memory of the program that asks.

    Args:
        session_path: The session database.
        registry_path: The registry, or None for the default one.
        capture_id: ``captures.id``.

    Returns:
        Why it failed, for the user; "" if it did not.
    """
    registry = ["--registry", str(Path(registry_path).resolve())] if registry_path else []
    try:
        done = subprocess.run(
            [sys.executable, "-c", "from posetrak.cli.main import main; main()", "--session",
             str(Path(session_path).resolve()), *registry, "capture", "write-folder", "--capture", capture_id],
            cwd=PACKAGE_ROOT, env={**os.environ, "PYTHONUTF8": "1"}, stdin=subprocess.DEVNULL, capture_output=True,
            text=True, encoding="utf-8", errors="replace",
            creationflags=getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0))
    except OSError as exc:
        return str(exc)
    lines = done.stderr.strip().splitlines()
    return "" if done.returncode == 0 else (lines[-1] if lines else "the export ended").removeprefix("Error: ")


def yield_to_others() -> None:
    """Run at a lower priority than the program the user works in."""
    if os.name == "nt":
        import ctypes

        below_normal, this_process = 0x4000, ctypes.c_void_p(-1)
        ctypes.windll.kernel32.SetPriorityClass(this_process, below_normal)
    else:
        os.nice(10)
