# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""Copies a capture folder into the session's directory, to ``videos/capture-NNN/``, before it is imported.

Each file is written under another name and gets its own when its content is verified, so an interrupted
copy leaves nothing that looks whole and can be repeated. The original is only read. A video is never
replaced by another one. Another file of the folder (``capture.json``, ``capture.db``, sidecars) is replaced
when the source's is newer, so that what a session has written into its copy is not undone by an older one.
"""

from __future__ import annotations

import json
import shutil
import sqlite3
from collections.abc import Callable
from pathlib import Path

from pipeline.capture.offload_manifest import capture_dir
from posetrak.db import capture_db, capture_json
from posetrak.db.capture_folder import MANIFEST, VIDEO_SUFFIXES, FolderProblem, _sidecar, folder_capture_number
from posetrak.db.missing_videos import _copy
from posetrak.db.video_hashes import verified_sha256


def size_to_copy(folder: Path) -> int:
    """Bytes of the files of a capture folder."""
    return sum(p.stat().st_size for p in _files(folder))


def _files(folder: Path) -> list[Path]:
    return sorted(p for p in folder.rglob("*") if p.is_file() and p.suffix not in (".partial", ".part", ".lock"))


def _identity(folder: Path) -> tuple[str | None, int | None]:
    """(captures.id, capture number) that a folder states itself; None where it does not."""
    try:
        if (doc := capture_json.read(folder)) is not None:
            return doc["capture"]["id"], doc["capture"].get("number")
    except ValueError:
        pass  # the import says what is wrong with it
    if (folder / capture_db.FILE_NAME).is_file():
        try:
            with capture_db.open_capture_db(folder) as source:
                return tuple(source.execute("SELECT id, capture_number FROM captures").fetchone())
        except (capture_db.CaptureDbUnusable, sqlite3.Error):
            pass
    return None, None


def _recorded(path: Path) -> str | None:
    """The SHA-256 a video's sidecar states."""
    return (_sidecar(path) or {}).get("sha256") if path.suffix.lower() in VIDEO_SUFFIXES else None


def _same(one: Path, other: Path) -> bool:
    return one.stat().st_size == other.stat().st_size and verified_sha256(one) == verified_sha256(other)


def copy_into_session(conn: sqlite3.Connection, database: Path, session_id: str, folder: Path,
                      number: int | None = None, *, dry_run: bool = False,
                      say: Callable[[str], None] = lambda text: None) -> tuple[Path, int | None, str | None]:
    """Copy a capture folder into the session's directory, with the videos of the capture that lie elsewhere.

    The paths of videos the session has already are changed to the copies, and committed.

    Args:
        conn: The session database, without an open transaction.
        database: Its file; the copy goes to ``videos/capture-NNN/`` beside it.
        session_id: ``mocap_sessions.id``.
        folder: The capture folder.
        number: Number of a new capture; None for the folder's, else the next free one.
        dry_run: Say what would be copied, and copy nothing.
        say: Called with lines of text, and with ``Copying N%`` while copying.

    Returns:
        (the folder to import: the copy, or *folder* on a dry run; the capture's number; ``captures.id``
        when the session has the capture already).

    Raises:
        FolderProblem: If the number is taken, the target holds another capture, the disk has not room, or
            a file does not have its recorded content.
        OSError: If a file cannot be copied.
    """
    folder = folder.resolve()
    stated_id, stated_number = _identity(folder)
    capture_id = stated_id
    if capture_id is None:  # only the videos' content says which capture this is
        hashes = [h for p in _files(folder) if (h := _recorded(p))]
        found = conn.execute(
            f"SELECT DISTINCT v.shot_id FROM capture_videos v JOIN captures c ON c.id = v.shot_id "
            f"WHERE c.session_id = ? AND v.sha256 IN ({','.join('?' * len(hashes))})", (session_id, *hashes)).fetchall()
        capture_id = found[0][0] if len(found) == 1 else None
    row = conn.execute("SELECT capture_number FROM captures WHERE id = ? AND session_id = ?",
                       (capture_id, session_id)).fetchone()
    if row is not None:
        number = row[0]
    else:
        number = number or folder_capture_number(folder) or stated_number
        taken = {n for n, in conn.execute("SELECT capture_number FROM captures WHERE session_id = ?", (session_id,))}
        if number is None:
            number = max((n for n in taken if n), default=0) + 1
        elif number in taken:
            raise FolderProblem(f"The session has a capture number {number} already; pass --number.")
    target = capture_dir(database.resolve().parent / "videos", number)
    if folder != target and (target.is_relative_to(folder) or folder.is_relative_to(target)):
        raise FolderProblem(f"{folder} cannot be copied to {target}, which is inside it or around it")

    videos = [] if row is None else [(key, Path(path), sha, label) for key, path, sha, label in conn.execute(
        "SELECT v.id, v.file_path, v.sha256, i.label FROM capture_videos v "
        "JOIN camera_instances i ON i.id = v.camera_instance_id WHERE v.shot_id = ?", (capture_id,))]
    copies: dict[Path, tuple[Path, str | None]] = {}  # target file -> (source file, its recorded SHA-256)
    if folder != target:
        copies = {target / p.relative_to(folder): (p, _recorded(p)) for p in _files(folder)}
    moved = {}  # capture_videos.id -> its file in the target
    for key, path, sha, label in videos:
        if path.resolve().is_relative_to(target):
            continue
        if path.resolve().is_relative_to(folder):
            moved[key] = target / path.resolve().relative_to(folder)
        elif path.is_file():
            moved[key] = target / label / path.name
            if moved[key] in copies and not _same(path, copies[moved[key]][0]):
                raise FolderProblem(f"{path} and {copies[moved[key]][0]} are different files of the same name")
            copies[moved[key]] = (path, sha)
        else:
            say(f"WARNING: {path} is not there and is not copied")

    if target.is_dir():
        other = _identity(target)[0]
        if other and capture_id and other != capture_id:
            raise FolderProblem(f"{target} holds another capture; pass --number.")
        ours = {path.resolve() for _, path, _, _ in videos}
        for path in _files(target):
            if path.suffix.lower() in VIDEO_SUFFIXES and path.resolve() not in ours and not (
                    path in copies and _same(copies[path][0], path)):
                raise FolderProblem(f"{target} holds another capture: {path.relative_to(target)} is not this one's "
                                    "video; pass --number.")

    todo = []
    for path, (source, sha) in copies.items():
        if path.is_file():
            if _same(source, path):
                continue
            if path.suffix.lower() in VIDEO_SUFFIXES:
                raise FolderProblem(f"{source} and {path} are different files of the same name; the copy is kept")
            if source.stat().st_mtime <= path.stat().st_mtime:
                say(f"WARNING: {path} is newer than {source} and is kept; to take in what changed in the source, "
                    "import it without --copy")
                continue
        todo.append((source, path, sha))
    total = sum(source.stat().st_size for source, _, _ in todo)
    if todo:
        say(f"{'Would copy' if dry_run else 'Copying'} {len(todo)} files ({total / 1e9:.1f} GB) to {target}")
    if dry_run:
        return folder, number, capture_id if row else None
    near = next(p for p in (target, *target.parents) if p.exists())
    if total > (free := shutil.disk_usage(near).free):
        raise FolderProblem(f"the videos need {total / 1e9:.1f} GB, but only {free / 1e9:.1f} GB are free in {near}")

    done, shown = 0, -1
    for source, path, sha in todo:
        def progress(read: int, _size: int) -> None:
            nonlocal shown
            if (percent := 100 * (done + read) // max(total, 1)) != shown:
                shown = percent
                say(f"Copying {percent}%")

        expected = sha or verified_sha256(source)
        if path.is_file():
            path.unlink()  # an older capture.json, sidecar or the like
        try:
            _copy(source, path, expected, progress, lambda: False)
        except OSError as exc:
            exc.add_note(f"{source} was not copied; SHA-256 {expected} was expected")
            raise
        done += source.stat().st_size
    with conn:
        for key, path in moved.items():
            if path.is_file():
                conn.execute("UPDATE capture_videos SET file_path = ? WHERE id = ?", (path.as_posix(), key))
        if row is not None and (target / MANIFEST).is_file():
            conn.execute("UPDATE capture_folder_writes SET folder = ? WHERE capture_id = ?",
                         (target.as_posix(), capture_id))
    return target, number, capture_id if row else None
