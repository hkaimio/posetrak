# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""The file hash of a capture video: computing it and recording it.

``capture_videos.sha256`` is the identity wand analysis and the readers of its
results compare a file with. A recorded hash is never replaced here: only a
missing one is filled in.
"""

from dataclasses import dataclass
import hashlib
from pathlib import Path

from posetrak.db.db import _connect

_CHUNK = 1024 * 1024
# How long one write attempt waits for another writer; the caller retries, and can
# be cancelled between attempts.
_WRITE_WAIT_MS = 500


@dataclass(frozen=True)
class FileIdentity:
    """A file as it was when it was read completely."""

    sha256: str  # lowercase hex of the content
    size: int  # bytes
    mtime_ns: int  # modification time, nanoseconds since the epoch


def hash_file(path, cancelled=lambda: False, progress=lambda done, total: None) -> FileIdentity:
    """Hash a file in chunks.

    *progress* is called with the bytes read and the file size after every chunk.

    Raises
    ------
    InterruptedError
        If *cancelled* returns True between two chunks.
    ValueError
        If the file was changed or replaced while it was read.
    OSError
        If the file cannot be read.
    """
    path = Path(path)
    identity = lambda s: (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns)
    before = path.stat()
    digest = hashlib.sha256()
    done = 0
    with path.open("rb") as stream:
        while block := stream.read(_CHUNK):
            if cancelled():
                raise InterruptedError("File check cancelled")
            digest.update(block)
            done += len(block)
            progress(done, before.st_size)
    if identity(path.stat()) != identity(before):
        raise ValueError("file changed while it was being read")
    return FileIdentity(digest.hexdigest(), before.st_size, before.st_mtime_ns)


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
