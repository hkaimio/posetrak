# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""The file hash of a capture video: computing, verifying and recording it.

``capture_videos.sha256`` is the identity wand analysis and the readers of its
results compare a file with. A recorded hash is never replaced here: only a
missing one is filled in.

Reading a video in full takes long, so each computer keeps its own note of the
files it has hashed (``verified_files_schema.sql``), and :func:`verified_sha256`
reads a file again only when its state differs from the noted one. This trusts
the media folder to this extent: a rewrite that keeps path, file identity, size
and modification time is not noticed without a full check. Nothing a session
database says is used, so a session or a video location that came from another
computer is hashed here before it is trusted.
"""

from contextlib import closing
from dataclasses import dataclass
import hashlib
import importlib.resources
import logging
import os
from pathlib import Path
import platform
import sqlite3
import threading

from posetrak.db.db import DEFAULT_REGISTRY_PATH, _connect
from posetrak.db.video_indexes import FileState

_log = logging.getLogger(__name__)

_CHUNK = 1024 * 1024
# How long one write attempt waits for another writer; the caller retries, and can
# be cancelled between attempts.
_WRITE_WAIT_MS = 500
# The note of verified files only saves time: wait briefly, then do without it.
_STORE_WAIT_S = 5.0
_SCHEMA = importlib.resources.files("posetrak.db.sql") / "verified_files_schema.sql"
STORE_ENV = "POSETRAK_VERIFIED_FILES"  # path of the store, instead of the default
FULL_CHECK_ENV = "POSETRAK_FULL_HASH"  # set and not "0": every check reads the whole file
_store_failure_logged = False


class FileChanged(ValueError):
    """The file was changed or replaced while it was read."""


@dataclass(frozen=True)
class FileIdentity:
    """A file as it was when it was read completely."""

    sha256: str  # lowercase hex of the content
    size: int  # bytes
    mtime_ns: int  # modification time, nanoseconds since the epoch


def file_state(path) -> FileState:
    """The file as the file system describes it now."""
    stat = Path(path).stat()
    identity = f"{stat.st_dev}:{stat.st_ino}" if stat.st_ino else None
    return FileState(str(path), identity, stat.st_size, stat.st_mtime_ns)


def verified_files_path() -> Path:
    """This computer's note of verified files: beside the registry."""
    override = os.environ.get(STORE_ENV)
    if override:
        return Path(override)
    registry = os.environ.get("POSETRAK_REGISTRY") or DEFAULT_REGISTRY_PATH
    return Path(registry).with_name("verified-files.db")


def _open_store(path):
    return closing(sqlite3.connect(path, timeout=_STORE_WAIT_S))


def _store_failed(error):
    global _store_failure_logged
    if not _store_failure_logged:
        _store_failure_logged = True
        _log.warning("%s cannot be used, files are hashed in full: %s", verified_files_path(), error)


def _noted_sha256(state: FileState):
    """The hash this computer read from the file in exactly this state, or None."""
    try:
        store = verified_files_path()
        if not store.is_file():
            return None
        with _open_store(store) as connection:
            row = connection.execute(
                "SELECT sha256 FROM verified_files WHERE computer=? AND path=? "
                "AND file_identity IS ? AND byte_size=? AND mtime_ns=?",
                (platform.node(), os.path.abspath(state.path), state.identity, state.byte_size,
                 state.mtime_ns)).fetchone()
    except (OSError, sqlite3.Error, ValueError, OverflowError) as error:
        _store_failed(error)
        return None
    return None if row is None else row[0]


def _note(state: FileState, sha256, expected):
    """Note a complete read. One that differs from *expected* is not noted, and
    only withdraws a note it has shown to be wrong."""
    key = platform.node(), os.path.abspath(state.path)
    try:
        store = verified_files_path()
        store.parent.mkdir(parents=True, exist_ok=True)
        with _open_store(store) as connection:
            connection.executescript(_SCHEMA.read_text(encoding="utf-8"))
            with connection:
                if expected in (None, sha256):
                    connection.execute(
                        "INSERT OR REPLACE INTO verified_files VALUES "
                        "(?,?,?,?,?,?,strftime('%Y-%m-%dT%H:%M:%SZ','now'))",
                        (*key, state.identity, state.byte_size, state.mtime_ns, sha256))
                else:
                    connection.execute(
                        "DELETE FROM verified_files WHERE computer=? AND path=? AND sha256<>?",
                        (*key, sha256))
    except (OSError, sqlite3.Error, ValueError, OverflowError) as error:
        _store_failed(error)


_file_locks: dict[str, threading.Lock] = {}
_file_locks_guard = threading.Lock()


def _file_lock(path) -> threading.Lock:
    with _file_locks_guard:
        return _file_locks.setdefault(os.path.normcase(os.path.abspath(path)), threading.Lock())


def verified_sha256(path, expected=None, cancelled=lambda: False, *, full=False, progress=None) -> str:
    """The SHA-256 of a file's content; the caller compares it with *expected*.

    The file is not read if this computer noted a hash for its present path,
    file identity, size and modification time, and that hash is *expected* (or
    nothing is expected). Otherwise, and always with *full* or with
    ``POSETRAK_FULL_HASH`` set, the whole file is read.

    Raises as :func:`hash_file`.
    """
    # One thread at a time per file: a second caller (another decoder of the same video) waits for the first
    # to note the hash, then finds it, instead of reading the whole file again.
    with _file_lock(path):
        if not full and os.environ.get(FULL_CHECK_ENV, "") in ("", "0"):
            if cancelled():
                raise InterruptedError("File check cancelled")
            noted = _noted_sha256(file_state(path))
            if noted is not None and expected in (None, noted):
                return noted
        return hash_file(path, cancelled, progress or (lambda done, total: None), expected=expected).sha256


def hash_file(path, cancelled=lambda: False, progress=lambda done, total: None, *,
              expected=None) -> FileIdentity:
    """Read and hash a file in chunks, and note the result for
    :func:`verified_sha256` unless it differs from an *expected* hash.

    *progress* is called with the bytes read and the file size after every chunk.

    Raises
    ------
    InterruptedError
        If *cancelled* returns True between two chunks.
    FileChanged
        If the file was changed or replaced while it was read; nothing is noted.
    OSError
        If the file cannot be read.
    """
    before = file_state(path)
    digest = hashlib.sha256()
    done = 0
    with Path(path).open("rb") as stream:
        while block := stream.read(_CHUNK):
            if cancelled():
                raise InterruptedError("File check cancelled")
            digest.update(block)
            done += len(block)
            progress(done, before.byte_size)
    if file_state(path) != before:
        raise FileChanged("file changed while it was being read")
    _note(before, digest.hexdigest(), expected)
    return FileIdentity(digest.hexdigest(), before.byte_size, before.mtime_ns)


def database_path(session):
    """The file of a session connection, or None for a database without one."""
    name = session.execute("PRAGMA database_list").fetchone()[2]
    return Path(name) if name else None


def unhashed_videos(session, capture_id):
    """``(video id, stored file path)`` of the capture's videos without a hash."""
    return [
        (row[0], row[1])
        for row in session.execute(
            "SELECT id,file_path FROM capture_videos WHERE shot_id=? AND sha256 IS NULL "
            "ORDER BY file_path,id",
            (capture_id,),
        )
    ]


def store_video_hash(database, video_id, file_path, sha256) -> bool:
    """Record the hash on a connection of its own.

    Returns False, writing nothing, if the video already has a hash or no longer
    refers to *file_path*.
    """
    if not Path(database).is_file():
        raise ValueError("session database not found")
    session = _connect(Path(database))
    try:
        session.execute(f"PRAGMA busy_timeout = {_WRITE_WAIT_MS}")
        with session:
            return session.execute(
                "UPDATE capture_videos SET sha256=? WHERE id=? AND file_path=? AND sha256 IS NULL",
                (sha256, video_id, file_path),
            ).rowcount == 1
    finally:
        session.close()
