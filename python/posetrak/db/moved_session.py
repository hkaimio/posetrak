# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""A session directory that was moved or copied: missing files are looked for beside the session file.

A session stores full paths. A stored path that exists is used as it is, also when it leads to the original of a
copied session: two equal files are as good as each other. A file that is missing is looked for in the directory
of the session file at the end of its stored path, the longest part first (:func:`find_moved`), and
:func:`follow_move`, which ``open_session`` calls, stores where it is.

Camera file names repeat from day to day, so a video is taken only when something that is quick to read confirms
it (:func:`_confirmed`). Opening a session never reads whole videos; ``posetrak video relocate --by-hash`` does.

Not changed:

- ``capture_folder_writes.kept_by``: a moved or copied session file writes to no capture folder until a person asks.
- ``capture_videos.source_path``: a record of where a file came from.
- ``video_source_locations``: a record of files that were read completely. The first reader that needs the index of
  a moved video checks the file's hash and adds the new place
  (:class:`posetrak.analysis.video_index.SessionIndexProvider`).
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import re
import sqlite3
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath, PureWindowsPath

_log = logging.getLogger(__name__)
_told: set[tuple[str, str]] = set()  # what this process has logged, so that a program that opens often says it once


@dataclass(frozen=True)
class Change:
    """A stored path that is missing and where the file or folder is now."""

    table: str
    key: str  # the row's primary key
    old: str
    new: str


@dataclass
class Moved:
    """Where the missing files of a session are, seen from where its database is now."""

    changes: list[Change] = field(default_factory=list)
    missing: int = 0  # videos that were not found
    unconfirmed: int = 0  # those of them for which there is a file that may be the video

    @property
    def videos(self) -> dict[str, str]:
        """``capture_videos.id`` -> present path, of the videos whose stored path is not the present one."""
        return {c.key: c.new for c in self.changes if c.table == "capture_videos"}

    @property
    def text(self) -> str:
        """What happened, in one line for the user; empty when nothing was found."""
        found = len(self.videos)
        if not found + self.unconfirmed:
            return ""
        return (f"This session was moved: {found} video{'' if found == 1 else 's'} found here"
                + (f", {self.missing} not found" if self.missing else "") + "."
                + (f" To check {self.unconfirmed} more by reading the whole file: posetrak video relocate --by-hash"
                   if self.unconfirmed else ""))


def _ends(path: str, here: Path) -> list[Path]:
    """The places in *here* at which the end of a stored path may be, the longest end first.

    The path is read by the rules of the system it was written on, which need not be this one.
    """
    pure = (PureWindowsPath if re.match(r"[A-Za-z]:|[\\/]{2}", path) else PurePosixPath)(path)
    if not pure.is_absolute() or ".." in pure.parts:
        return []
    return [here.joinpath(*pure.parts[n:]) for n in range(1, len(pure.parts))]


def _json(path: Path) -> dict:
    with contextlib.suppress(OSError, ValueError):
        content = json.loads(path.read_text(encoding="utf-8"))
        return content if isinstance(content, dict) else {}
    return {}


def _confirmed(conn: sqlite3.Connection, video: str, capture: str, sha256: str | None, path: Path) -> bool | None:
    """Whether a file is a capture video, told without reading all of it.

    Args:
        conn: The session database.
        video: ``capture_videos.id``.
        capture: Its ``shot_id``.
        sha256: Its hash, or None.
        path: An existing file.

    Returns:
        True or False by the hash and size in the file's copy sidecar, by the video's id, which is calculated from
        the size and both ends of the file, or by the size of the content the session has indexed. None if none of
        them tells.
    """
    from posetrak.db.db import video_id_for

    size, sidecar = path.stat().st_size, _json(path.with_name(path.name + ".json"))
    if sha256 and sidecar.get("sha256"):
        return sidecar["sha256"] == sha256 and sidecar.get("size", size) == size  # a file still being copied is short
    if video_id_for(capture, path) == video:
        return True
    known = None
    with contextlib.suppress(ValueError):
        if uuid.UUID(video).version == 5:
            return None  # another file, or one that a person gave the video later; an equal size does not settle it
    with contextlib.suppress(sqlite3.OperationalError):  # a session of an older version has no such table
        known = conn.execute("SELECT byte_size FROM video_source_assets WHERE sha256 = ?", (sha256,)).fetchone()
    return known[0] == size if known else None


def _bundle_of(path: Path, hashes: dict[str, str]) -> bool:
    """Whether a folder has an analysis of exactly these videos (id -> SHA-256), or of one of them."""
    there = {k: v.get("sha256") for k, v in _json(path / "sources.json").items() if isinstance(v, dict)}
    return bool(hashes) and hashes.items() <= there.items()


def find_moved(conn: sqlite3.Connection, database: Path,
               by_hash: Callable[[Path, str], bool] | None = None) -> Moved:
    """Map the missing files of a session to where they are beside the session file; nothing is written.

    Works on a connection that is read only.

    Args:
        conn: The session database.
        database: Its file, as it was opened.
        by_hash: Asked whether a file has a SHA-256 when nothing quicker tells; None leaves such a video missing.

    Returns:
        The new places, and how many videos are still missing.

    Raises:
        OSError: If a file that may be a video cannot be read.
        sqlite3.Error: If the session cannot be read.
    """
    here, moved, drives, lost = Path(os.path.abspath(database)).parent, Moved(), {}, []

    def gone(path: str) -> bool:
        anchor = Path(path).anchor  # asked once: a server that is away answers slowly
        if anchor not in drives:
            drives[anchor] = os.path.isdir(anchor or ".")
        return not (drives[anchor] and os.path.exists(path))

    def look(table: str, key: str, old: str | None, fits: Callable[[Path], bool]) -> bool:
        """Whether a path is in order or found; one of another computer's system counts as missing."""
        if not old or not (ends := _ends(old, here)) or not gone(old):
            return True
        lost.append(old)
        new = next((p for p in ends if p.exists() and fits(p)), None)
        if new is not None:
            moved.changes.append(Change(table, key, old, str(new) if "\\" in old else new.as_posix()))
        return new is not None

    unsure = set()
    for video, capture, path, sha256 in conn.execute("SELECT id, shot_id, file_path, sha256 FROM capture_videos").fetchall():
        def fits(candidate: Path) -> bool:
            sure = candidate.is_file() and _confirmed(conn, video, capture, sha256, candidate)
            if sure is None and sha256:
                sure = by_hash(candidate, sha256) if by_hash else unsure.add(video)
            return bool(sure)

        moved.missing += not look("capture_videos", video, path, fits)
    moved.unconfirmed = len(unsure - moved.videos.keys())
    tables = {name for name, in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
    if "camera_timings" in tables:
        for key, video, sha256, path in conn.execute("SELECT id, video_id, video_sha256, bundle FROM camera_timings").fetchall():
            look("camera_timings", key, path, lambda p: _bundle_of(p, {video: sha256}))
    if "capture_folder_writes" in tables:
        for capture, path in conn.execute("SELECT capture_id, folder FROM capture_folder_writes").fetchall():
            look("capture_folder_writes", capture, path,
                 lambda p: _json(p / "capture.json").get("capture", {}).get("id") == capture)
    if lost and "sync_wand_analyses" in tables:  # large records, so read only after something was missing
        for key, raw in conn.execute("SELECT sync_config_id, manifest_json FROM sync_wand_analyses").fetchall():
            with contextlib.suppress(ValueError, AttributeError, KeyError, TypeError):  # a damaged record stays as it is
                manifest = json.loads(raw)
                wanted = {k: v["sha256"] for k, v in manifest["sources"].items()}
                look("sync_wand_analyses", key, _bundle_path(manifest)[2], lambda p: _bundle_of(p, wanted))
    return moved


def _bundle_path(manifest: dict) -> tuple[str, str, str | None]:
    """The bundle folder an analysis record names, and the two keys it is under."""
    for part, name in (("offline_admission", "bundle"), ("carried", "path")):
        if path := manifest.get(part, {}).get(name):
            return part, name, path
    return "", "", None


def store_moved(conn: sqlite3.Connection, moved: Moved) -> None:
    """Write what :func:`find_moved` found, in one transaction.

    Args:
        conn: The session database, without an open transaction. A path that another program changed meanwhile
            stays as that one left it.
        moved: The new places.

    Raises:
        sqlite3.Error: If the session cannot be written; then nothing is.
    """
    from posetrak.sync.from_analysis import fingerprint

    columns = {"capture_videos": ("id", "file_path"), "camera_timings": ("id", "bundle"),
               "capture_folder_writes": ("capture_id", "folder")}
    conn.execute("BEGIN IMMEDIATE")
    with conn:
        for c in moved.changes:
            if c.table in columns:
                key, column = columns[c.table]
                conn.execute(f"UPDATE {c.table} SET {column} = ? WHERE {key} = ? AND {column} = ?", (c.new, c.key, c.old))
                continue
            raw, digest = conn.execute("SELECT manifest_json, manifest_sha256 FROM sync_wand_analyses "
                                       "WHERE sync_config_id = ?", (c.key,)).fetchone()
            manifest = json.loads(raw)
            part, name, path = _bundle_path(manifest)
            if path == c.old and fingerprint(manifest) == digest:  # a new hash would make a damaged record look intact
                manifest[part][name] = c.new
                conn.execute("UPDATE sync_wand_analyses SET manifest_json = ?, manifest_sha256 = ? WHERE sync_config_id = ?",
                             (json.dumps(manifest, sort_keys=True), fingerprint(manifest), c.key))


def follow_move(conn: sqlite3.Connection, database: Path, on_move: Callable[[str], None] | None = None) -> None:
    """Store where the missing files of a session are, if they are beside the session file.

    What was done is logged as a warning, once per program. A session that cannot be read or written now is
    opened with the paths it has, and the next opening tries again.

    Args:
        conn: The session database, of the present schema version and without an open transaction.
        database: Its file, as it was opened.
        on_move: Called with one line for the user when something was found.
    """
    try:
        moved = find_moved(conn, database)
        if moved.changes:
            store_moved(conn, moved)
        text = moved.text
    except (OSError, sqlite3.Error) as exc:
        text = f"Missing videos could not be looked for beside the session: {exc}"
    if not text:
        return
    if (key := (str(database), text)) not in _told:
        _told.add(key)
        _log.warning("%s", text)
    if on_move is not None:
        on_move(text)
