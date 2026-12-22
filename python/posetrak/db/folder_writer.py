# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""Keeps the ``capture.db`` of the capture folders up to date.

People work in the session; the file in the folder is a copy that programs write by themselves. The capture
daemon and the application run this module as a program of its own (:func:`command`), so that a large capture
takes neither their time nor their memory. One run writes every capture that changed since its last complete
write, which it finds by comparing a hash of the capture's rows (:func:`capture_state_sha256`) with the one
``capture_folder_writes`` keeps. So a write that was interrupted, or never started because the program was
killed, is made up for by the next run, whichever program starts it.

- One run at a time per session (a lock file beside it); another one waits, and then finds the work done.
- Nothing is written while a take is recording: the daemon holds a second lock (:func:`recording_lock`),
  and a write in progress stops when it is taken.
- A capture that took longer than :data:`LARGE_S` is written only when asked for with *large*: on closing
  and on the user's request.
- A session database writes a folder only when it is in charge of it: it recorded or imported the capture, or
  a person asked it to write the folder (:func:`~posetrak.db.capture_db.take_charge`). That is recorded with
  the path of the database, so a copy of it, or one that was moved, writes nothing by itself.
- A ``capture.db`` that this session has neither written nor imported holds work from elsewhere. It is
  never replaced; importing the folder first solves it. Nothing here imports.
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import datetime
import errno
import hashlib
import json
import os
import platform
import sqlite3
import sys
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from posetrak.db import capture_json
from posetrak.db.capture_db import (
    FILE_NAME, ITEMS, RESULTS, capture_db_id, capture_folder_of, session_place, take_charge, write_capture_db,
)
from posetrak.db.db import open_session
from posetrak.db.file_lock import FileLock
from posetrak.db.transfer_plan import RootSelection, build_plan
from posetrak.db.trial_export import open_source_readonly
from posetrak.db.video_indexes import TABLES as INDEX_TABLES

LARGE_S = 10.0
#: Where ``python -m posetrak.db.folder_writer`` is started, so that it is this copy of the package that runs.
PACKAGE_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class FolderState:
    """Whether a capture's folder can be copied as it is."""

    state: str  # "none" (no capture folder), "unkept" (not by this session), "current", "pending" or "failed"
    folder: Path | None = None
    written_at: str | None = None  # UTC, ISO 8601
    reason: str = ""  # why it failed
    seconds: float | None = None  # what the last write took
    keeper: str = ""  # with "unkept": the other session database that keeps the folder up to date, if one does

    @property
    def large(self) -> bool:
        return (self.seconds or 0) > LARGE_S

    @property
    def text(self) -> str:
        """The state in words, for every program that shows it."""
        if self.state == "current":
            at = datetime.datetime.fromisoformat(self.written_at).astimezone()
            today = at.date() == datetime.datetime.now().astimezone().date()
            return f"Folder up to date · {at:%H:%M}" if today else f"Folder up to date · {at:%Y-%m-%d %H:%M}"
        if self.state == "unkept":
            return (f"Folder is kept up to date by another session file: {self.keeper}" if self.keeper
                    else "Folder is not kept up to date by this session")
        if self.state == "pending":
            wait = f" (takes about {self.seconds:.0f} s, so it is done on closing)" if self.large else ""
            return "Folder: changes not written yet" + wait
        return f"Folder could not be written: {self.reason}" if self.state == "failed" else "No capture folder"

    def view(self) -> dict:
        """The state as plain values for JSON."""
        return {"state": self.state, "text": self.text, "reason": self.reason, "written_at": self.written_at,
                "large": self.large, "keeper": self.keeper, "folder": self.folder.as_posix() if self.folder else None}


def capture_state_sha256(session: sqlite3.Connection, capture_id: str) -> str:
    """A hash that changes when anything ``capture.db`` holds of a capture changes.

    Rows that a person can change count with all their values. Of results, which are only ever added, their
    number per run, sequence or calibration counts. Unfinished work does not count, as it is not written.

    Args:
        session: The session database.
        capture_id: ``captures.id``.

    Returns:
        SHA-256, hexadecimal.
    """
    plan = build_plan(session, (RootSelection("captures", (capture_id,)),), "full", table_copy=True,
                      only_capture=capture_id, skip_tables=frozenset({*RESULTS, *INDEX_TABLES, "seg_masks"}))
    digest = hashlib.sha256()
    ids = {}
    for table in plan.tables:
        digest.update(repr((table.table, table.columns, table.rows)).encode())
        if "id" in table.columns:
            at = table.columns.index("id")
            ids[table.table] = sorted(row[at] for row in table.rows)
        blobs = [c for c in table.stored if c not in table.columns]
        for row in table.rows if blobs and table.table in ITEMS else ():
            values = session.execute(f"SELECT {', '.join(blobs)} FROM {table.table} WHERE rowid = ?", row[:1])
            digest.update(repr(tuple(values.fetchone())).encode())
    for table, (columns, parent) in RESULTS.items():
        for key in ids.get(parent, ()):
            n = session.execute(f"SELECT COUNT(*) FROM {table} WHERE {columns[0]} = ?", (key,)).fetchone()[0]
            digest.update(f"{table}:{key}:{n};".encode())
    return digest.hexdigest()


def _row(session: sqlite3.Connection, capture_id: str) -> dict:
    cursor = session.execute("SELECT * FROM capture_folder_writes WHERE capture_id = ?", (capture_id,))
    row = cursor.fetchone()
    return dict(zip([d[0] for d in cursor.description], row or [None] * len(cursor.description)))


def _set(session: sqlite3.Connection, capture_id: str, **values) -> None:
    with session:
        session.execute("INSERT INTO capture_folder_writes (capture_id) VALUES (?) ON CONFLICT DO NOTHING",
                        (capture_id,))
        session.execute(f"UPDATE capture_folder_writes SET {', '.join(f'{c} = ?' for c in values)} "
                        "WHERE capture_id = ?", (*values.values(), capture_id))


def _in_charge(session: sqlite3.Connection, row: dict) -> bool:
    path, computer = session_place(session)
    return (row["kept_by"] is not None and os.path.normcase(row["kept_by"]) == os.path.normcase(path)
            and row["kept_on"] == computer)


def in_charge(session: sqlite3.Connection, capture_id: str) -> bool:
    """Whether this session database keeps the capture's folder up to date, so that programs may write to it.

    Args:
        session: The session database.
        capture_id: ``captures.id``.
    """
    return _in_charge(session, _row(session, capture_id))


def _keeper(row: dict) -> str:
    """The other session database that is in charge of a folder, for the user; "" if none is, or it is gone."""
    if not row["kept_by"]:
        return ""
    if row["kept_on"] != platform.node():
        return f"{row['kept_by']} on {row['kept_on']}"
    return row["kept_by"] if Path(row["kept_by"]).is_file() else ""


def _foreign_work(session: sqlite3.Connection, capture_id: str, folder: Path, row: dict) -> str:
    """Why the folder's ``capture.db`` must not be replaced; "" if it may be."""
    if capture_json.holds_other_capture(session, capture_id, folder):
        return f"{folder} holds another capture"
    there = capture_db_id(folder)
    if there is None or there in (row["file_id"], row["writing_id"]):
        return ""
    return (f"its {FILE_NAME} has work that is not in this session. Take it in first with: "
            f"posetrak capture import \"{folder}\"")


def find_folder(session: sqlite3.Connection, capture_id: str) -> Path | None:
    """The capture folder of a capture: the one its videos are in, else the noted one; None if it has none.

    Args:
        session: The session database.
        capture_id: ``captures.id``.
    """
    noted = _row(session, capture_id)["folder"]
    return capture_folder_of(session, capture_id) or (Path(noted) if noted and Path(noted).is_dir() else None)


def folder_state(session: sqlite3.Connection, capture_id: str) -> FolderState:
    """Whether the ``capture.db`` in a capture's folder has everything the session has of the capture.

    Args:
        session: The session database; only read.
        capture_id: ``captures.id``.

    Returns:
        The state.
    """
    row = _row(session, capture_id)
    folder = find_folder(session, capture_id)
    if folder is None:
        return FolderState("none")
    if not _in_charge(session, row):
        return FolderState("unkept", folder, keeper=_keeper(row))
    found = FolderState("pending", folder, row["written_at"], row["error"] or "", row["duration_s"])
    if foreign := _foreign_work(session, capture_id, folder, row):
        return dataclasses.replace(found, state="failed", reason=foreign)
    if found.reason:
        return dataclasses.replace(found, state="failed")
    if (folder / FILE_NAME).is_file() and row["content_sha256"] == capture_state_sha256(session, capture_id):
        return dataclasses.replace(found, state="current")
    return found


def _failure(exc: Exception) -> str:
    if getattr(exc, "errno", None) == errno.ENOSPC or "disk is full" in str(exc):
        return "the disk is full"
    if isinstance(exc, PermissionError):
        return f"another program has a file of the folder open, or it is write-protected ({exc.filename})"
    return str(exc)


def write_folder(session: sqlite3.Connection, capture_id: str, folder: Path, registry: sqlite3.Connection | None = None,
                 cancelled: Callable[[], bool] = lambda: False) -> Path:
    """Write everything about a capture into its folder and record that, or why it failed.

    Args:
        session: The session, without an open transaction.
        capture_id: ``captures.id``.
        folder: The capture folder.
        registry: Where the camera descriptions of ``capture.json`` are read from too; None for only the session.
        cancelled: See :func:`~posetrak.db.capture_db.write_capture_db`.

    Returns:
        The ``capture.db`` written.

    Raises:
        ValueError: If the folder has work that is not in this session, or the capture cannot be copied.
        OSError: If a file cannot be written.
        sqlite3.Error: If a database cannot be read or written.
        InterruptedError: If it was cancelled; that is not recorded as a failure.
    """
    folder = Path(folder).resolve()
    try:
        if foreign := _foreign_work(session, capture_id, folder, _row(session, capture_id)):
            raise ValueError(foreign)
        # Taken first: what changes during the write differs from it, and is written the next time.
        content, name, started = capture_state_sha256(session, capture_id), str(uuid.uuid4()), time.monotonic()
        # Recorded before the file exists, so that a file whose writer died before recording it is known.
        _set(session, capture_id, writing_id=name, folder=folder.as_posix())
        path = write_capture_db(session, capture_id, folder, file_id=name, cancelled=cancelled)
        capture_json.copy_timing(session, capture_id, folder)
        capture_json.write(folder, capture_json.build(session, capture_id, folder, registry))
    except InterruptedError:
        raise
    except (ValueError, OSError, sqlite3.Error) as exc:
        with contextlib.suppress(sqlite3.Error):  # the disk of the session may be the full one
            if _row(session, capture_id)["error"] != _failure(exc):  # a repeated failure is no change of the session
                _set(session, capture_id, error=_failure(exc))
        raise
    now = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
    _set(session, capture_id, file_id=name, writing_id=None, content_sha256=content, written_at=now,
         duration_s=time.monotonic() - started, error=None)
    return path


def recording_lock(session_path: Path) -> FileLock:
    """The lock the capture daemon holds while a take is recording; no folder is written then."""
    return FileLock(Path(f"{session_path}.recording"))


def is_recording(session_path: Path) -> bool:
    """Whether a capture daemon is recording a take into the session."""
    lock = recording_lock(session_path)
    free = lock.acquire()
    lock.release()
    return not free


@contextlib.contextmanager
def only_writer(session_path: Path):
    """Wait until no other program writes folders of the session, and keep them waiting inside the block."""
    lock = FileLock(Path(f"{session_path}.folder-writer"))
    while not lock.acquire():
        time.sleep(0.1)
    try:
        yield
    finally:
        lock.release()


def write_changed(session_path: Path, registry_path: Path | None = None, *, capture_id: str | None = None,
                  large: bool = False, take: bool = False) -> dict[str, dict]:
    """Write the folders of the captures that changed since they were last written.

    Args:
        session_path: The session database.
        registry_path: The registry, if there is one.
        capture_id: Only this capture; None for every one.
        large: Also those whose last write took longer than :data:`LARGE_S`.
        take: A person asked for it: also a folder this session is not in charge of, which it then is.

    Returns:
        ``captures.id`` -> :meth:`FolderState.view` and the capture's ``number``, for the captures that have a folder.
    """
    checked = [0.0, False]

    def recording() -> bool:
        if time.monotonic() - checked[0] > 0.5:
            checked[:] = time.monotonic(), is_recording(session_path)
        return checked[1]

    states = {}
    with only_writer(session_path), contextlib.closing(open_session(session_path)) as session, \
            contextlib.ExitStack() as stack:
        registry = None
        if registry_path is not None and Path(registry_path).is_file():
            registry = stack.enter_context(contextlib.closing(open_source_readonly(Path(registry_path))))
        captures = session.execute("SELECT id, capture_number FROM captures WHERE ? IN (id, '') ORDER BY 2",
                                   (capture_id or "",)).fetchall()
        for key, number in captures:
            state = folder_state(session, key)
            if take and state.state == "unkept" and take_charge(session, key, state.folder):
                session.commit()
                state = folder_state(session, key)
            if state.state in ("pending", "failed") and (large or not state.large) and not recording():
                try:
                    write_folder(session, key, state.folder, registry, recording)
                    state = folder_state(session, key)
                except InterruptedError:
                    pass  # still to be written
                except (ValueError, OSError, sqlite3.Error) as exc:
                    state = dataclasses.replace(state, state="failed", reason=_failure(exc))
            if state.state != "none":
                states[key] = state.view() | {"number": number}
    return states


# --- as a program of its own -------------------------------------------------------------------------------


def command(session_path: Path, registry_path: Path | None = None, *, capture_id: str | None = None,
            large: bool = False, take: bool = False) -> list[str]:
    """The command line that runs :func:`write_changed` with these arguments, in :data:`PACKAGE_ROOT`.

    It prints the result as JSON.
    """
    options = ["--registry", str(registry_path)] if registry_path else []
    options += ["--capture", capture_id] if capture_id else []
    return [sys.executable, "-m", "posetrak.db.folder_writer", str(Path(session_path).resolve()), *options,
            *(["--large"] if large else []), *(["--take"] if take else [])]


def _yield_to_others() -> None:
    """Run at a lower priority than the program the user works in."""
    if os.name == "nt":
        import ctypes

        below_normal, this_process = 0x4000, ctypes.c_void_p(-1)
        ctypes.windll.kernel32.SetPriorityClass(this_process, below_normal)
    else:
        os.nice(10)


def main() -> None:
    parser = argparse.ArgumentParser(description="Write the capture folders of a session that are not up to date.")
    parser.add_argument("session", type=Path)
    parser.add_argument("--registry", type=Path)
    parser.add_argument("--capture")
    parser.add_argument("--large", action="store_true")
    parser.add_argument("--take", action="store_true")
    args = parser.parse_args()
    _yield_to_others()
    print(json.dumps(write_changed(args.session, args.registry, capture_id=args.capture, large=args.large,
                                   take=args.take)))


if __name__ == "__main__":
    main()
