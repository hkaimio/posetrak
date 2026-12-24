# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""Which cameras of a capture have no video, and adding the videos later.

:func:`capture_cameras` is the one place that says how a camera of a capture stands; the commands, the
capture daemon and the application show what it returns. The cameras of a capture are

- those the capture daemon told to record it (``capture_events``),
- those in the copy list of its folder (``manifest.json``),
- those with a video.

A capture that was not made by the daemon has neither events nor a copy list. Its cameras are those with a
video, so one is missing only when its file is gone. A video of any other camera can be added to any capture.

:func:`find_videos` proposes files of a folder for the cameras without a video and never adds one.
:func:`plan_addition` checks a file against a camera and the take, and :func:`add_video` adds it.
"""

from __future__ import annotations

import contextlib
import datetime
import enum
import functools
import json
import os
import shutil
import sqlite3
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path

from app.setup.db_context import DBContext
from app.setup.video_probe import VideoProbeResult, _probe_cv2, mode_matches
from pipeline.capture import offload_manifest
from posetrak.db.capture_control import utc_now_iso
from posetrak.db.capture_db import DAMAGED, folder_above
from posetrak.db.capture_folder import (
    VIDEO_SUFFIXES, FolderProblem, PlannedVideo, _instance, plan_chosen_videos, register_videos,
)
from posetrak.db.capture_json import holds_other_capture, read as read_capture_json
from posetrak.db.db import video_id_for
from posetrak.db.folder_writer import find_folder
from posetrak.db.video_hashes import _note, file_state, hash_file, verified_sha256
from posetrak.db.video_origin import read_origin

#: How much a recording may be longer or shorter than the time between its start and stop, in seconds.
LENGTH_TOLERANCE_S = 3.0
#: How far a file's clock may be off, whole hours aside: cameras are often in another time zone.
CLOCK_TOLERANCE_S = 300.0
_CHUNK = 1 << 20


class CameraState(enum.StrEnum):
    """How a camera of a capture stands; the values are part of the JSON output."""

    VIDEO = "video"
    MISSING = "missing"
    COPY_FAILED = "copy_failed"
    SKIPPED = "skipped"

    @property
    def word(self) -> str:
        """The state for a person."""
        return "has a video" if self is CameraState.VIDEO else self.replace("_", " ")


@dataclass(frozen=True)
class ExpectedFile:
    """A video that is known to exist but is not here."""

    path: str  # on the camera ("100GOPRO/GX010038.MP4") where that is known, else the file name
    size: int | None = None  # bytes
    sha256: str | None = None
    video_id: str | None = None  # capture_videos.id, when the capture has the video but not its file

    @property
    def name(self) -> str:
        return self.path.rsplit("/", 1)[-1]


@dataclass(frozen=True)
class CaptureCamera:
    """A camera of a capture and whether its video is there."""

    camera_id: str  # camera_instances.id as the session has it
    label: str
    state: CameraState
    reason: str = ""  # why there is no video, or what is still missing of it
    files: tuple[ExpectedFile, ...] = ()  # the known files that are not here
    serials: tuple[str, ...] = ()  # serial numbers, or their last characters
    mode_id: str | None = None  # camera_modes.id it was armed with
    #: Earliest and latest time the recording can have started and stopped, on the capture computer's
    #: clock, seconds since the epoch; None when not known.
    start: tuple[float, float] | None = None
    stop: tuple[float, float] | None = None

    @property
    def is_missing(self) -> bool:
        return self.state in (CameraState.MISSING, CameraState.COPY_FAILED)

    @property
    def lacks_file(self) -> bool:
        """Whether a video of it is to be looked for: it has none, or a further one is missing."""
        return self.is_missing or (self.state is CameraState.VIDEO and bool(self.files))

    @property
    def recorded(self) -> str:
        """When it recorded, by the local clock: "recorded 14:02:10-14:03:12"; empty when not known."""
        if not (self.start and self.stop):
            return ""
        first, last = (datetime.datetime.fromtimestamp(at) for at in (self.start[0], self.stop[1]))
        return f"recorded {first:%H:%M:%S}-{last:%H:%M:%S}"

    def view(self) -> dict:
        """The camera as plain values for JSON; ``recorded`` is UTC, ISO 8601."""
        def iso(at):
            return at and datetime.datetime.fromtimestamp(at, datetime.timezone.utc).isoformat(timespec="seconds")

        return {"camera_id": self.camera_id, "camera": self.label, "state": str(self.state), "word": self.state.word,
                "reason": self.reason, "files": [{"file": f.path, "size": f.size} for f in self.files],
                "recorded": [iso(self.start and self.start[0]), iso(self.stop and self.stop[1])]}


def _times(row: sqlite3.Row, what: str) -> tuple[float, float] | None:
    stamps = [datetime.datetime.fromisoformat(row[f"{what}_{step}_ts"]).timestamp()
              for step in ("cmd", "ack", "confirm") if row[f"{what}_{step}_ts"]]
    return (min(stamps), max(stamps)) if stamps else None


def _query(conn: sqlite3.Connection, sql: str, values: tuple = ()) -> list[sqlite3.Row]:
    cursor = conn.cursor()
    cursor.row_factory = sqlite3.Row
    return cursor.execute(sql, values).fetchall()


def _serials(conns: list[sqlite3.Connection]) -> dict[str, set[str]]:
    """``camera_instances.id`` -> the serial numbers it is known by."""
    found: dict[str, set[str]] = {}
    for conn in conns:
        for sql in ("SELECT id, serial_number FROM camera_instances",
                    "SELECT camera_instance_id, gopro_serial FROM control_endpoints"):
            for key, serial in conn.execute(sql):
                if serial:
                    found.setdefault(key, set()).add(serial)
    return found


def _size(count: int) -> str:
    return f"{count / 1e9:.2f} GB" if count >= 1e9 else f"{count / 1e6:.1f} MB"


def _recorded_size(path: Path) -> int | None:
    """The size the copy sidecar of a file states, which stays when the video itself is left behind."""
    with contextlib.suppress(OSError, ValueError, TypeError, KeyError):
        return int(json.loads(path.with_name(path.name + ".json").read_text(encoding="utf-8"))["size"])
    return None


def _outstanding(rows: list[sqlite3.Row], entry, camera_dir: Path | None) -> tuple[list[ExpectedFile], str, bool]:
    """(files that are not here, why in words, whether copying one failed) of one camera."""
    files, reasons, failed = [], [], False
    for row in rows:
        path, damaged = Path(row["file_path"]), row["verify_notes"] == DAMAGED
        if damaged or not path.is_file():
            files.append(ExpectedFile(row["source_path"] or path.name, _recorded_size(path), row["sha256"], row["id"]))
            reasons.append(f"{path.name} is damaged or incomplete" if damaged else f"{path.name} is not there")
    known = {row["source_path"] for row in rows}
    known |= {Path(row["file_path"]).relative_to(camera_dir).as_posix() for row in rows
              if camera_dir and Path(row["file_path"]).is_relative_to(camera_dir)}
    for name in entry.files if entry else ():
        if name in known:
            continue
        size, there = entry.sizes.get(name), camera_dir / name
        files.append(ExpectedFile(name, size))
        part = there.with_name(there.name + offload_manifest.PART_SUFFIX)
        of = f" of {_size(size)}" if size else ""
        if there.is_file():
            reasons.append(f"{there.name} was copied, but not added to the capture")
        elif part.is_file():
            failed = True
            reasons.append(f"copying {there.name} from the camera stopped at {_size(part.stat().st_size)}{of}")
        else:
            failed = True
            reasons.append(f"{there.name}{f' ({_size(size)})' if size else ''} is listed, but is not in the capture folder")
    return files, "; ".join(reasons), failed


def capture_cameras(conn: sqlite3.Connection, capture_id: str, registry: sqlite3.Connection | None = None,
                    folder: Path | None = None) -> list[CaptureCamera]:
    """The cameras of a capture and how each stands.

    A camera with a usable video has the state VIDEO also when another of its files is missing; ``files``
    and ``reason`` then name that one. Files are looked for on disk, so this can wait for a slow drive.

    Args:
        conn: The session database; only read.
        capture_id: ``captures.id``.
        registry: Where serial numbers the session lacks are read from; None to read the session only.
        folder: The capture folder; None for the one the session knows.

    Returns:
        The cameras by label.
    """
    folder = folder or find_folder(conn, capture_id)
    # Another capture's folder can have the place of this one's.
    listed = offload_manifest.load(folder) if folder and not holds_other_capture(conn, capture_id, folder) else {}
    entries = {entry.camera_instance_id: (label, entry) for label, entry in listed.items()}
    events = {r["camera_instance_id"]: r for r in _query(
        conn, "SELECT * FROM capture_events WHERE capture_id = ?", (capture_id,))}
    videos: dict[str, list[sqlite3.Row]] = {}
    for row in _query(conn, "SELECT * FROM capture_videos WHERE shot_id = ? ORDER BY file_path", (capture_id,)):
        videos.setdefault(row["camera_instance_id"], []).append(row)
    labels = dict(conn.execute("SELECT id, label FROM camera_instances").fetchall())
    serials = _serials([conn] + ([registry] if registry is not None else []))
    cameras = []
    for key in {*events, *entries, *videos}:
        label, entry = entries.get(key, (None, None))
        event, rows = events.get(key), videos.get(key, [])
        files, reason, failed = _outstanding(rows, entry, folder / label if label else None)
        if len(rows) > sum(f.video_id is not None for f in files):
            state = CameraState.VIDEO
        elif event and event["skipped_at"]:
            state = CameraState.SKIPPED
        else:
            state = CameraState.COPY_FAILED if failed else CameraState.MISSING
            reason = reason or "no video of it was copied"
        cameras.append(CaptureCamera(
            key, labels.get(key) or label or key, state, reason, tuple(files), tuple(sorted(serials.get(key, ()))),
            event and event["camera_mode_id"], event and _times(event, "start"), event and _times(event, "stop")))
    return sorted(cameras, key=lambda c: c.label)


def summary(cameras: list[CaptureCamera]) -> str:
    """How many cameras have a video, in words: "3 of 4 cameras, 1 skipped"."""
    skipped = sum(c.state is CameraState.SKIPPED for c in cameras)
    return (f"{sum(c.state is CameraState.VIDEO for c in cameras)} of {len(cameras)} cameras"
            + (f", {skipped} skipped" if skipped else ""))


def pick_camera(cameras: list[CaptureCamera], name: str) -> CaptureCamera | None:
    """The camera with this label or ``camera_instances.id`` (or the beginning of one); None if it is not one."""
    return next((c for c in cameras if name in (c.label, c.camera_id)), None) or next(
        (c for c in cameras if len(name) >= 8 and c.camera_id.startswith(name)), None)


def skip_camera(conn: sqlite3.Connection, capture_id: str, camera_id: str, skipped: bool = True) -> None:
    """Say that no video of a camera will come, or take that back; the caller commits.

    Args:
        conn: The session database.
        capture_id: ``captures.id``.
        camera_id: A camera of :func:`capture_cameras`.
        skipped: False to undo.

    Raises:
        ValueError: If the camera is not one of the capture, or has a video.
    """
    camera = next((c for c in capture_cameras(conn, capture_id) if c.camera_id == camera_id), None)
    if camera is None:
        raise ValueError(f"camera {camera_id} is not one of the capture's cameras")
    if camera.state is CameraState.VIDEO and skipped:
        raise ValueError(f"{camera.label} has a video in the capture, so there is nothing to skip")
    conn.execute(
        "INSERT INTO capture_events (capture_id, camera_instance_id, confidence, status, skipped_at) "
        "VALUES (?, ?, 'manual', 'ok', ?) ON CONFLICT (capture_id, camera_instance_id) DO UPDATE SET "
        "skipped_at = excluded.skipped_at", (capture_id, camera_id, utc_now_iso() if skipped else None))


# --- matching ----------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class VideoFile:
    """A video file as far as its headers tell."""

    path: Path
    size: int
    probe: VideoProbeResult
    serial: str | None
    created: float  # seconds since the epoch, by the camera's clock; the file's own time if it states none

    @property
    def length_s(self) -> float | None:
        return self.probe.frame_count / self.probe.container_fps if (
            self.probe.frame_count > 0 and self.probe.container_fps > 0) else None


@dataclass(frozen=True)
class Match:
    """A file that may be a camera's missing video."""

    camera: CaptureCamera
    file: VideoFile
    certain: bool  # False: only a person can tell
    reason: str


def read_file(path: Path) -> VideoFile:
    """Read what a video file says about itself; the video is not decoded.

    Raises:
        OSError: If the file cannot be read.
    """
    origin, stat = read_origin(path), Path(path).stat()
    return VideoFile(Path(path), stat.st_size, _probe_cv2(path), origin.serial_number,
                     origin.created.timestamp() if origin.created else stat.st_mtime)


def _of_camera(serial: str, camera: CaptureCamera) -> bool:
    return any(serial.endswith(known) for known in camera.serials)


def _length_differs(camera: CaptureCamera, file: VideoFile) -> bool | None:
    """Whether the file's length is not the recording's; None when one of them is not known."""
    if not (camera.start and camera.stop and file.length_s):
        return None
    shortest, longest = camera.stop[0] - camera.start[1], camera.stop[1] - camera.start[0]
    return not shortest - LENGTH_TOLERANCE_S <= file.length_s <= longest + LENGTH_TOLERANCE_S


def _clock_gap(camera: CaptureCamera, file: VideoFile) -> float | None:
    """Seconds between the file's time and the recording's start or end, whole hours aside; None if not that day."""
    if not (camera.start and camera.stop):
        return None
    gaps = [abs(file.created - at) for at in (*camera.start, *camera.stop)]
    return min(min(gap % 3600, -gap % 3600) for gap in gaps) if min(gaps) < 14 * 3600 else None


def _listed(capture_id: str, camera: CaptureCamera, file: VideoFile) -> ExpectedFile | None:
    """The known missing file that this is, by its content or by name and size."""
    for wanted in camera.files:
        if wanted.video_id and video_id_for(capture_id, file.path) == wanted.video_id:
            return wanted
        if wanted.name.lower() == file.path.name.lower():
            if wanted.size == file.size if wanted.size else (
                    wanted.sha256 and verified_sha256(file.path, wanted.sha256) == wanted.sha256):
                return wanted
    return None


def problems_of(capture_id: str, camera: CaptureCamera, file: VideoFile,
                others: dict[str, str] | None = None) -> list[str]:
    """Why a file does not look like this camera's video of this take.

    Args:
        capture_id: ``captures.id``.
        camera: The camera.
        file: The file.
        others: Serial number -> label of the known cameras, to name the one the file is from.

    Returns:
        One sentence each; empty when nothing speaks against it.
    """
    if _listed(capture_id, camera, file):
        return []
    problems = []
    if file.serial and not _of_camera(file.serial, camera):
        owner = next((label for serial, label in (others or {}).items() if file.serial.endswith(serial)), None)
        if owner or camera.serials:
            problems.append(f"it was recorded by {owner or 'another camera'} (serial number {file.serial}), "
                            f"not by {camera.label}")
    for wanted in camera.files if not problems else ():
        if wanted.name.lower() == file.path.name.lower() and wanted.size:
            problems.append(f"it has {_size(file.size)}, the {wanted.name} of {camera.label} has {_size(wanted.size)}: "
                            + ("the copy is incomplete" if file.size < wanted.size else "it is another file"))
    if _length_differs(camera, file):
        problems.append(f"it is {file.length_s:.0f} s long, but the take was {camera.stop[1] - camera.start[0]:.0f} s: "
                        "it is from another take")
    return problems


def _known_serials(conns: list[sqlite3.Connection]) -> dict[str, str]:
    labels = {key: label for conn in reversed(conns) for key, label in conn.execute(
        "SELECT id, label FROM camera_instances")}
    return {serial: labels.get(key) or key for key, serials in _serials(conns).items() for serial in serials}


def _rank(capture_id: str, camera: CaptureCamera, file: VideoFile) -> tuple[int, float, str] | None:
    """(how strong the evidence is, 1 the strongest; clock difference; the reason) of a possible match."""
    if _listed(capture_id, camera, file):
        return 1, 0.0, "it is the file the camera listed"
    gap = _clock_gap(camera, file)
    at_the_time, length_fits = gap is not None and gap <= CLOCK_TOLERANCE_S, _length_differs(camera, file) is False
    order = gap if gap is not None else float("inf")
    if file.serial and _of_camera(file.serial, camera):
        return (2, order, "serial number and length match") if length_fits else (
            3, order, "serial number matches, the length of the take is not known")
    if length_fits:
        return (4, order, "length and time of day match") if at_the_time else (5, order, "only the length matches")
    return (6, order, "only the time of day matches") if at_the_time else None


def find_videos(conn: sqlite3.Connection, capture_id: str, folder: Path,
                registry: sqlite3.Connection | None = None, *, cancelled: Callable[[], bool] = lambda: False,
                ) -> tuple[list[Match], list[tuple[Path, str]]]:
    """Look through a folder or card for the missing videos of a capture. Nothing is added.

    A file is proposed for one camera, and a camera gets the best file for each video it lacks. When several
    files fit equally by serial number and length, the one nearest in time is proposed as uncertain.

    Args:
        conn: The session database.
        capture_id: ``captures.id``.
        folder: Searched with everything below it.
        registry: The registry, for serial numbers; or None.
        cancelled: Asked before each file; the search ends early when it says True.

    Raises:
        OSError: If the folder cannot be read, for example because its drive was removed.

    Returns:
        The proposals by camera, and the other video files with why they were not proposed.
    """
    cameras = [c for c in capture_cameras(conn, capture_id, registry) if c.files or c.is_missing]
    others = _known_serials([conn] + ([registry] if registry is not None else []))
    have = {Path(p).resolve() for p, in conn.execute(
        "SELECT file_path FROM capture_videos WHERE shot_id = ? AND verify_notes IS NOT ?", (capture_id, DAMAGED))}
    candidates, rest, paths = [], {}, []
    for path in Path(folder).rglob("*"):  # a whole drive can take minutes to list
        if cancelled():
            break
        if path.suffix.lower() in VIDEO_SUFFIXES:
            paths.append(path)
    for path in sorted(paths):
        if cancelled():
            break
        if path.resolve() in have or not path.is_file():
            continue
        try:
            file = read_file(path)
        except OSError as exc:
            rest[path] = f"cannot be read: {exc}"
            continue
        against = {c.camera_id: problems_of(capture_id, c, file, others) for c in cameras}
        named = [c for c in cameras if (file.serial and _of_camera(file.serial, c))
                 or path.name.lower() in {f.name.lower() for f in c.files}]
        rest[path] = next((f"not for {c.label}: {against[c.camera_id][0]}" for c in named if against[c.camera_id]),
                          "matches no camera without a video")
        if file.length_s is None:
            rest[path] = "cannot be read as a video; its copy may be incomplete"
            continue
        candidates += [(*found, c, file) for c in cameras
                       if not against[c.camera_id] and (found := _rank(capture_id, c, file))]
    if not Path(folder).is_dir():  # listing a folder that is gone looks like listing an empty one
        raise FileNotFoundError(f"{folder} is no longer there; was the drive removed?")
    candidates.sort(key=lambda m: (m[0], m[1], m[4].path))
    matches: list[Match] = []
    for rank, _, reason, camera, file in candidates:
        mine = [m for m in matches if m.camera is camera]
        if file.path not in rest or (mine and (rank > 1 or len(mine) >= len(camera.files))):
            continue
        rivals = sum(m[0] == rank and m[3] is camera for m in candidates) if rank == 2 else 1
        if rivals > 1:
            reason += f", as for {rivals - 1} other {'file' if rivals == 2 else 'files'}; this one is nearest in time"
        matches.append(Match(camera, file, rank <= 2 and rivals == 1, reason))
        del rest[file.path]
    return sorted(matches, key=lambda m: m.camera.label), list(rest.items())


# --- adding ------------------------------------------------------------------------------------------------


class NotThisVideo(FolderProblem):
    """The file looks like one of another take or camera; it can be added all the same with ``force``."""


@dataclass(frozen=True)
class Addition:
    """A checked file, ready for :func:`add_video`."""

    capture_id: str
    planned: PlannedVideo  # with the path of the original
    target: Path | None  # where it is copied to; None: it is used where it is
    source_path: str | None  # capture_videos.source_path
    verify_status: str  # capture_videos.verify_status
    verify_notes: str | None = None  # capture_videos.verify_notes
    note: str = ""  # what a person should know about where the file is
    restores: str | None = None  # capture_videos.id whose file this is
    folder: Path | None = None  # the capture folder it is copied into


def _choose_mode(ctx: DBContext, camera_id: str, armed: str | None, given: str | None,
                 probe: VideoProbeResult) -> tuple[str | None, str, str]:
    """(mode id or None to leave the choice to the caller's default, verify_status, note) for a file."""
    model = ctx.get_camera_model_id(camera_id)
    modes = {m["id"]: m for m in ctx.list_camera_modes(model)} if model else {}
    fits = [key for key, mode in modes.items() if mode_matches(probe, mode)]
    seen = f"{probe.width}x{probe.height} at {probe.container_fps:.2f} fps"
    if given or armed in fits:
        chosen = next((key for key in modes if given and key.startswith(given)), given) or armed
        return chosen, "ok" if chosen in fits else "mode_mismatch", "" if chosen in fits else f"the file is {seen}"
    if armed in modes:
        return (fits[0] if fits else None), "mode_mismatch", f"the camera was armed with another mode; the file is {seen}"
    if len(fits) == 1:
        return fits[0], "ok", ""
    note = f"{len(fits)} modes of the camera fit the file, and one was assumed" if fits else f"the file is {seen}"
    return None, "mode_assumed" if fits else "mode_mismatch", note


def _free_path(path: Path, sha256: str) -> Path:
    """*path*, or with a number when another file has it; one with the same content may be used."""
    for n in range(2, 1000):
        if not path.exists() or (path.is_file() and verified_sha256(path, sha256) == sha256):
            return path
        path = path.with_name(f"{path.stem.removesuffix(f'-{n - 1}') if n > 2 else path.stem}-{n}{path.suffix}")
    raise FolderProblem(f"no free name for {path}")


def plan_addition(ctx: DBContext, conn: sqlite3.Connection, registry: sqlite3.Connection | None, capture_id: str,
                  camera: str | None, path: Path, *, mode: str | None = None, in_place: bool = False,
                  force: bool = False, progress: Callable[[str], None] = lambda text: None,
                  read: Callable[[int, int], None] = lambda done, total: None,
                  cancelled: Callable[[], bool] = lambda: False) -> Addition:
    """Check a video file against a camera and a take, and decide where it goes. Nothing is written.

    Args:
        ctx: The session's wizard write gateway.
        conn: The session database.
        registry: The registry, or None.
        capture_id: ``captures.id``.
        camera: Label or id of a camera of the capture, the session or the registry; None for the one whose
            serial number the file states.
        path: The file.
        mode: ``camera_modes.id``; None for the mode the camera was armed with or the one the file fits.
        in_place: Use the file where it is instead of copying it into the capture folder.
        force: Add it although it looks like a file of another take or camera.
        progress: Called with a line of text before the file is read in full.
        read: Called with the bytes read and the file's size while it is.
        cancelled: Asked many times a second while the file is read in full.

    Returns:
        What :func:`add_video` needs.

    Raises:
        NotThisVideo: If it does not look like this camera's video of this take, and not *force*.
        FolderProblem: If the file cannot be added at all.
        InterruptedError: If it was cancelled.
        OSError: If the file cannot be read.
    """
    path, sha256_of = Path(os.path.abspath(path)), functools.partial(verified_sha256, cancelled=cancelled, progress=read)
    if not path.is_file():
        raise FolderProblem(f"{path} not found")
    conns = [conn] + ([registry] if registry is not None else [])
    file = read_file(path)
    if camera is None and file.serial:
        camera = ctx.camera_with_serial(file.serial)
    known = pick_camera(capture_cameras(conn, capture_id, registry), camera) if camera else None
    if known is None and (found := _instance(conns, camera, False) if camera else None):
        known = CaptureCamera(*found, CameraState.MISSING, serials=tuple(_serials(conns).get(found[0], ())))
    if known is None or file.length_s is None:  # says what is wrong
        plan_chosen_videos(ctx, conn, registry, [(camera, path)], capture_id=capture_id)
        raise FolderProblem(f"{path} cannot be added")

    problems = problems_of(capture_id, known, file, _known_serials(conns))
    wanted = _listed(capture_id, known, file)
    if known.state is CameraState.VIDEO and wanted is None:
        problems.append(f"{known.label} has its video in the capture already")
    same = conn.execute("SELECT file_path FROM capture_videos WHERE id = ?",
                        (video_id_for(capture_id, path),)).fetchone()
    if same and not (wanted and wanted.video_id):
        problems.append(f"it is already a video of this capture: {same[0]}")
    if problems and not force:
        raise NotThisVideo("\n".join(f"{path}: {p}" for p in problems))

    if wanted and wanted.video_id:
        progress(f"Checking {path} ({_size(file.size)})")
        sha256 = sha256_of(path, wanted.sha256)
        if wanted.sha256 not in (None, sha256):
            raise FolderProblem(f"{path}: its content is not that of the capture's video {wanted.name}: SHA-256 "
                                f"{sha256}, recorded was {wanted.sha256}. The copy is damaged")
        row = _query(conn, "SELECT * FROM capture_videos WHERE id = ?", (wanted.video_id,))[0]
        planned = PlannedVideo(known.label, known.camera_id, path, row["camera_mode_id"],
                               row["intrinsics_calibration_id"], row["actual_fps"], file.probe.frame_count,
                               file.probe.width, file.probe.height, sha256)
        checked = ("ok", None) if row["verify_notes"] == DAMAGED else (row["verify_status"], row["verify_notes"])
        plan = Addition(capture_id, planned, None, row["source_path"], *checked, restores=wanted.video_id)
    else:
        chosen, status, note = _choose_mode(ctx, known.camera_id, known.mode_id, mode, file.probe)
        planned, = plan_chosen_videos(ctx, conn, registry, [(known.camera_id, path)],
                                      {known.camera_id: chosen} if chosen else None, capture_id, progress, sha256_of)
        # A renamed file still is the one the camera listed, when only that one is missing.
        if wanted is None and known.is_missing and len(known.files) == 1 and not known.files[0].video_id:
            wanted = known.files[0]
        plan = Addition(capture_id, planned, None, wanted and wanted.path, status, note or None)

    folder = find_folder(conn, capture_id)
    if folder and path.is_relative_to(folder.resolve()):
        return plan
    if in_place or folder is None:
        # A capture's folder is the one its videos are in, so the session would write into this one from now on.
        above = folder_above(path)
        if above and (folder or holds_other_capture(conn, capture_id, above)):
            raise FolderProblem(f"{path} is in another capture folder, {above}, so it cannot be used where it is; "
                                + ("copy it instead" if folder else "copy it out of there first"))
        note = ("the capture has no folder, so the file is used where it is" if folder is None else
                "the file is used where it is, so it does not come along when the capture folder is moved")
        return replace(plan, note=note)
    if holds_other_capture(conn, capture_id, folder):
        raise FolderProblem(f"{folder} holds another capture; use the file where it is instead")
    target = _free_path(folder / known.label / (wanted.path if wanted else path.name), planned.sha256)
    if not target.exists() and (free := shutil.disk_usage(folder).free) < file.size:
        raise FolderProblem(f"{path} has {_size(file.size)}, but only {_size(free)} are free in {folder}")
    return replace(plan, target=target, folder=folder, source_path=plan.source_path or path.as_posix())


def _copy(source: Path, target: Path, sha256: str, progress: Callable[[int, int], None],
          cancelled: Callable[[], bool]) -> None:
    """Copy a file under a temporary name, read the copy back, and give it its name only when it is right."""
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".partial")
    size, done = source.stat().st_size, 0
    try:
        with open(source, "rb") as original, open(partial, "wb") as copy:
            while block := original.read(_CHUNK):
                if cancelled():
                    raise InterruptedError("the copy was cancelled")
                copy.write(block)
                done += len(block)
                progress(done, size)
            copy.flush()
            os.fsync(copy.fileno())
        shutil.copystat(source, partial)
        if hash_file(partial, cancelled, expected=sha256).sha256 != sha256:
            raise OSError(f"the copy of {source} differs from the original; the drive may be failing")
        if target.exists():
            raise FileExistsError(f"{target} exists already")
        os.rename(partial, target)
        _note(file_state(target), sha256, sha256)  # so that it is not read again here
    finally:
        partial.unlink(missing_ok=True)


def add_video(ctx: DBContext, conn: sqlite3.Connection, plan: Addition, *,
              progress: Callable[[int, int], None] = lambda done, total: None,
              cancelled: Callable[[], bool] = lambda: False) -> tuple[str, str]:
    """Copy a checked file into the capture folder, unless it is used where it is, and add it to the capture.

    The original is only read, and no other file is replaced. When anything fails the copy is removed and the
    session is as before. The copy gets the sidecar and the entry in ``manifest.json`` that a copy made by the
    capture daemon has.

    Args:
        ctx: The session's wizard write gateway.
        conn: The session database, without an open transaction; it is committed.
        plan: From :func:`plan_addition`.
        progress: Called with the bytes copied and the file's size.
        cancelled: Asked many times a second; the copy ends when it says True.

    Returns:
        ``capture_videos.id``, and what a person should know although the video was added; empty when all went well.

    Raises:
        OSError: If the file cannot be copied, for example because the disk is full.
        InterruptedError: If it was cancelled.
        ValueError: If the capture cannot take it.
        sqlite3.Error: If the session cannot be written.
    """
    planned, target, made = plan.planned, plan.target, []
    try:
        if target is not None:
            if not target.exists():
                _copy(planned.path, target, planned.sha256, progress, cancelled)
                made.append(target)
            sidecar = target.with_name(target.name + ".json")
            if not sidecar.exists():
                made.append(sidecar)
                sidecar.write_text(json.dumps({
                    "camera": planned.camera_label, "camera_path": plan.source_path, "size": target.stat().st_size,
                    "sha256": planned.sha256, "copied_at": utc_now_iso(), "camera_info": {
                        "w": planned.width, "h": planned.height, "fps": planned.fps, "fps_denom": 1}}, indent=2),
                    encoding="utf-8")
        here = replace(planned, path=target or planned.path)
        video_id = plan.restores
        if video_id is None:
            video_id, lens = _in_folder(conn, plan.folder or find_folder(conn, plan.capture_id), plan)
            here = replace(here, intrinsics_id=here.intrinsics_id or lens)
            _, (video_id,) = register_videos(ctx, [here], capture_id=plan.capture_id, existing=True,
                                             ids={here.path: video_id} if video_id else None)
        else:
            conn.execute("UPDATE capture_events SET skipped_at = NULL WHERE capture_id = ? AND camera_instance_id = ?",
                         (plan.capture_id, planned.instance_id))
        conn.execute(
            "UPDATE capture_videos SET file_path = ?, sha256 = ?, collected_at = COALESCE(?, collected_at), "
            "source_path = ?, verify_status = ?, verify_notes = ? WHERE id = ?",
            (here.path.as_posix(), planned.sha256, utc_now_iso() if target else None, plan.source_path,
             plan.verify_status, plan.verify_notes, video_id))
        conn.commit()
    except BaseException:
        conn.rollback()
        for path in made:
            path.unlink(missing_ok=True)
        raise
    if target is not None:  # last: a listed file that is not there counts as missing
        try:
            _list_in_manifest(plan, target)
        except OSError as exc:  # the video is stored by now, so this is no failure of adding it
            return video_id, f"the video was added, but the copy list of {plan.folder} could not be written: {exc}"
    return video_id, ""


def _in_folder(conn: sqlite3.Connection, folder: Path | None, plan: Addition) -> tuple[str | None, str | None]:
    """The id and the lens calibration the capture folder lists the file with, known by its content.

    The folder's timing names its videos by these ids, so it can be imported once the video has the same one.

    Returns:
        ``capture_videos.id``, None when the folder does not list the file; and ``intrinsics_calibrations.id``, None
        when it lists none or the session does not have it.
    """
    try:
        doc = read_capture_json(folder) if folder else None
    except ValueError:
        doc = None
    if doc is None or doc["capture"]["id"] != plan.capture_id:
        return None, None
    for video in (v for entries in (doc.get("videos") or {}).values() for v in entries):
        if (video.get("sha256"), video["camera_instance_id"]) == (plan.planned.sha256, plan.planned.instance_id):
            known, lens = (conn.execute(f"SELECT id FROM {table} WHERE id = ?", (video.get(key),)).fetchone()
                           for table, key in (("capture_videos", "id"),
                                              ("intrinsics_calibrations", "intrinsics_calibration_id")))
            return None if known else video["id"], lens and lens[0]
    return None, None


def _list_in_manifest(plan: Addition, target: Path) -> None:
    label = plan.planned.camera_label
    name = target.relative_to(plan.folder / label).as_posix()
    entry = offload_manifest.load(plan.folder).get(label)
    offload_manifest.record(
        plan.folder, label, entry.camera_instance_id if entry else plan.planned.instance_id,
        entry.mode_id if entry else plan.planned.mode_id, list(dict.fromkeys([*(entry.files if entry else ()), name])),
        (entry.sizes if entry else {}) | {name: target.stat().st_size})
