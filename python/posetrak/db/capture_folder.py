# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""Register a capture folder written by the camera daemon into a session.

The daemon copies each camera's files into ``<folder>/<camera label>/`` and
writes ``manifest.json``::

    {"cameras": {"<label>": {"camera_instance_id": "<uuid>",
                             "mode_id": "<uuid>" or null,
                             "files": ["100GOPRO/GX010112.MP4", ...]}}}

with file paths relative to the camera's directory, and a sidecar
``<file>.json`` beside every video holding its ``size``, ``sha256`` and the
camera's own ``camera_info`` (``w``, ``h``, ``fps``, ``fps_denom``).

Registration reads the manifest, resolves every camera, mode and lens, checks
every file against its sidecar, and only then writes the capture through the
setup wizard's :class:`~app.setup.db_context.DBContext`, in one transaction.
A file the manifest does not list (a camera the daemon does not control) is
added with an explicit camera.
"""

from __future__ import annotations

import json
import re
import sqlite3
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from app.setup.db_context import DBContext
from app.setup.video_probe import VideoProbeResult, default_mode, mode_matches, probe_video
from posetrak.db.db import current_id
from posetrak.db.video_hashes import verified_sha256

MANIFEST = "manifest.json"
VIDEO_SUFFIXES = (".mp4", ".mov")


class FolderProblem(ValueError):
    """The folder cannot be registered; the message lists every reason, one per line."""


@dataclass(frozen=True)
class FolderVideo:
    """One video file of a capture folder, as the manifest or the caller names it."""

    camera: str                  # manifest camera label, or the camera the caller named
    path: Path
    instance_id: str | None      # the manifest's camera_instances.id; None for a file it does not list
    mode_id: str | None          # the manifest's camera_modes.id; None when it records none
    sidecar: dict | None         # the parsed ``<file>.json``; None when there is none


@dataclass(frozen=True)
class PlannedVideo:
    """A video resolved and checked, ready to be written."""

    camera_label: str
    instance_id: str
    path: Path
    mode_id: str
    intrinsics_id: str | None
    fps: float
    frame_count: int
    width: int
    height: int
    sha256: str


@dataclass(frozen=True)
class MissingVideo:
    """A file the manifest lists that is not in the folder: its copy failed, or it was left behind."""

    camera: str                  # manifest camera label
    instance_id: str | None      # the manifest's camera_instances.id
    file: str                    # path relative to the camera's directory
    path: Path                   # where the file belongs


def capture_folders(folder: Path) -> list[Path]:
    """The capture folders a person means by choosing *folder*: itself, else those directly in it."""
    def is_one(path: Path) -> bool:
        return any((path / name).is_file() for name in ("capture.db", "capture.json", MANIFEST))

    return [folder] if is_one(folder) else sorted(p for p in folder.iterdir() if p.is_dir() and is_one(p))


def read_manifest(
    folder: Path, extra: list[tuple[str, Path]] = (), *, manifest_optional: bool = False
) -> tuple[list[FolderVideo], list[Path], list[MissingVideo]]:
    """Read a capture folder's manifest and sidecars.

    Args:
        folder: The capture folder.
        extra: (camera label or id, path) of files the manifest does not list.
        manifest_optional: Take a folder without a manifest as one that lists no files.

    Returns:
        The videos, the video files under *folder* that neither the manifest nor
        *extra* names, and the files the manifest names that are not there.

    Raises:
        FolderProblem: If the manifest is missing or malformed, or a file of
            *extra* does not exist.
    """
    folder = Path(folder)
    try:
        if manifest_optional and not (folder / MANIFEST).exists():
            cameras = {}
        else:
            cameras = json.loads((folder / MANIFEST).read_text(encoding="utf-8"))["cameras"]
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise FolderProblem(f"{folder / MANIFEST}: not a readable capture manifest ({exc})") from exc
    videos, missing, problems = [], [], []
    for label, entry in cameras.items():
        for name in entry.get("files", []):
            path = folder / label / name
            if not path.is_file():
                missing.append(MissingVideo(label, entry.get("camera_instance_id"), name, path))
                continue
            videos.append(FolderVideo(label, path, entry.get("camera_instance_id"),
                                      entry.get("mode_id"), _sidecar(path)))
    for camera, path in extra:
        path = Path(path) if Path(path).is_absolute() else folder / path
        if not path.is_file():
            problems.append(f"{camera}: {path} not found")
            continue
        videos.append(FolderVideo(camera, path, None, None, _sidecar(path)))
    if problems:
        raise FolderProblem("\n".join(problems))
    named = {v.path.resolve() for v in videos}
    unlisted = sorted(p for p in folder.rglob("*")
                      if p.suffix.lower() in VIDEO_SUFFIXES and p.resolve() not in named)
    return videos, unlisted, missing


def _sidecar(path: Path) -> dict | None:
    side = path.with_name(path.name + ".json")
    if not side.is_file():
        return None
    try:
        return json.loads(side.read_text(encoding="utf-8"))
    except ValueError as exc:
        raise FolderProblem(f"{side}: unreadable sidecar ({exc})") from exc


def _sidecar_probe(sidecar: dict | None) -> VideoProbeResult | None:
    """The resolution and frame rate the camera reported, as a probe result; None if not recorded."""
    info = (sidecar or {}).get("camera_info") or {}
    try:
        fps = float(info["fps"]) / float(info.get("fps_denom") or 1)
        return VideoProbeResult(width=int(info["w"]), height=int(info["h"]),
                                container_fps=fps, frame_count=0)
    except (KeyError, ValueError, TypeError):
        return None


def _instance(conns: list[sqlite3.Connection], camera: str, by_id: bool) -> tuple[str, str] | None:
    """(id, label) of a camera instance in the first database that has it."""
    for conn in conns:
        if by_id:
            rows = conn.execute("SELECT id, label FROM camera_instances WHERE id = ?", (camera,)).fetchall()
        else:
            rows = conn.execute("SELECT id, label FROM camera_instances WHERE label = ? OR id LIKE ?",
                                (camera, camera + "%")).fetchall()
        if len(rows) == 1:
            return rows[0][0], rows[0][1]
    # A manifest from before the camera was merged into another registry row names the replaced id.
    for conn in conns if by_id else ():
        merged = current_id(conn, "camera_instances", camera)
        if merged != camera:
            return _instance([conn], merged, True)
    return None


def plan_videos(ctx: DBContext, conn: sqlite3.Connection, registry: sqlite3.Connection | None,
                videos: list[FolderVideo], modes: dict[str, str] | None = None,
                progress=lambda text: None, lenses: dict[Path, str] | None = None,
                taken: set[Path] | None = None,
                sha256_of: Callable[..., str] | None = None) -> list[PlannedVideo]:
    """Resolve each video's camera, mode and lens, and check its file against its sidecar.

    A camera instance is looked up in the session, then in the registry. A mode
    the manifest leaves out is the one of the camera model's modes (the
    session's, else the registry's, as in the setup wizard) that matches the
    resolution and frame rate in the sidecar, or of the file where there is no
    sidecar. The lens is the one *lenses* names for the file when the session or the registry
    has it as a calibration of the video's mode, else the mode's default calibration.

    Args:
        ctx: The session's wizard write gateway (used for its mode and lens lookups).
        conn: The session database.
        registry: The registry, or None.
        videos: From :func:`read_manifest`.
        modes: camera label or instance id -> camera_modes.id, chosen by the caller.
        progress: Called with a line of text before each file is hashed.
        lenses: Video file -> intrinsics_calibrations.id it was recorded with (from capture.json).
        taken: Files that may not be added again; None for every video of the session.
        sha256_of: As in :func:`plan_chosen_videos`.

    Returns:
        One planned video per input video.

    Raises:
        FolderProblem: Listing every camera, mode or file that cannot be resolved
            or does not match its sidecar; nothing is written.
    """
    modes = modes or {}
    conns = [conn] + ([registry] if registry is not None else [])
    problems, resolved = [], []
    where = "session" if taken is None else "capture"
    if taken is None:
        taken = {Path(r[0]).resolve() for r in conn.execute("SELECT file_path FROM capture_videos")}
    for v in videos:
        if v.path.resolve() in taken:
            problems.append(f"{v.camera}: {v.path} is already a video of this {where}")
            continue
        found = _instance(conns, v.instance_id or v.camera, v.instance_id is not None)
        if found is None:
            problems.append(_unknown_camera(v, conns))
            continue
        instance_id, label = found
        if v.instance_id is None and v.sidecar is None:
            pass  # a file the daemon did not copy has no hash to check against
        elif v.sidecar is None:
            problems.append(f"{v.camera}: {v.path} has no sidecar {v.path.name}.json to check it against")
            continue
        probe = probe_video(v.path)
        wanted = modes.get(v.camera) or modes.get(label) or modes.get(instance_id) or v.mode_id
        mode_id, problem = _mode(ctx, instance_id, label, wanted, _sidecar_probe(v.sidecar) or probe)
        if problem:
            problems.append(problem)
            continue
        size = (v.sidecar or {}).get("size")
        if size is not None and size != v.path.stat().st_size:
            problems.append(f"{v.camera}: {v.path} has {v.path.stat().st_size} bytes, its sidecar says {size}")
            continue
        lens_id = (lenses or {}).get(v.path)
        if not (lens_id and any(c.execute(
                "SELECT 1 FROM intrinsics_calibrations WHERE id = ? AND camera_mode_id = ?",
                (lens_id, mode_id)).fetchone() for c in conns)):
            lens = ctx.default_calibration(mode_id)
            lens_id = lens["id"] if lens else None
        resolved.append((v, instance_id, label, mode_id, lens_id, probe))
    if problems:
        raise FolderProblem("\n".join(problems))

    planned = []
    for v, instance_id, label, mode_id, lens_id, probe in resolved:
        expected = (v.sidecar or {}).get("sha256")
        progress(f"Checking {v.path} ({v.path.stat().st_size / 1e9:.1f} GB)")
        sha = (sha256_of or verified_sha256)(v.path, expected)
        if expected is not None and sha != expected:
            problems.append(f"{v.camera}: {v.path} has SHA-256 {sha}, its sidecar says {expected}: "
                            "the copy differs from the camera's file")
            continue
        planned.append(PlannedVideo(label, instance_id, v.path, mode_id, lens_id, probe.container_fps,
                                    probe.frame_count, probe.width, probe.height, sha))
    if problems:
        raise FolderProblem("\n".join(problems))
    return planned


def plan_chosen_videos(ctx: DBContext, conn: sqlite3.Connection, registry: sqlite3.Connection | None,
                       files: list[tuple[str | None, Path]], modes: dict[str, str] | None = None,
                       capture_id: str | None = None, progress=lambda text: None,
                       sha256_of: Callable[..., str] | None = None) -> list[PlannedVideo]:
    """Resolve and check video files a user picked, with the defaults of the New capture wizard.

    A file without a camera gets the one whose serial number the file states. The camera mode is the one
    *modes* names, else the wizard's proposal (:func:`~app.setup.video_probe.default_mode`); the lens is
    the mode's default calibration. A file may be in several captures, but only once in each.

    Args:
        ctx: The session's wizard write gateway.
        conn: The session database.
        registry: The registry, or None.
        files: (camera label or id, or None; absolute path) of each file.
        modes: camera label or instance id -> camera_modes.id, chosen by the caller.
        capture_id: The capture the files are added to; None for a new one.
        progress: Called with a line of text before each file is hashed.
        sha256_of: Hashes a file, as :func:`~posetrak.db.video_hashes.verified_sha256`, which None stands for;
            for a caller that shows how far it is or can stop it.

    Returns:
        One planned video per file, for :func:`register_videos`.

    Raises:
        FolderProblem: Listing everything that cannot be resolved; nothing is written.
    """
    conns = [conn] + ([registry] if registry is not None else [])
    problems, videos, seen = [], [], set()
    for camera, path in files:
        if path.resolve() in seen:
            problems.append(f"{path} is given twice")
            continue
        seen.add(path.resolve())
        if not path.is_file():
            problems.append(f"{path} not found")
            continue
        try:
            probe = probe_video(path)
        except ValueError as exc:  # an unsupported picture orientation
            problems.append(f"{path}: {exc}")
            continue
        if probe.frame_count <= 0:
            problems.append(f"{path} cannot be read as a video")
            continue
        if camera is None:
            serial = probe.serial_number
            camera = ctx.camera_with_serial(serial) if serial else None
            if camera is None:
                problems.append(f"{path}: " + (f"no camera has the serial number {serial} it states"
                                              if serial else "it states no camera serial number")
                                + f"; name its camera with --video CAMERA={path.name}")
                continue
        found = _instance(conns, camera, False)
        model = ctx.get_camera_model_id(found[0]) if found else None
        mode = default_mode(probe, ctx.list_camera_modes(model)) if model else None
        videos.append(FolderVideo(camera, path, None, mode["id"] if mode else None, None))
    if problems:
        raise FolderProblem("\n".join(problems))
    taken = {Path(r[0]).resolve() for r in conn.execute(
        "SELECT file_path FROM capture_videos WHERE shot_id = ?", (capture_id,))}
    return plan_videos(ctx, conn, registry, videos, modes, progress, taken=taken, sha256_of=sha256_of)


def _unknown_camera(v: FolderVideo, conns: list[sqlite3.Connection]) -> str:
    if v.instance_id is None:
        return (f"{v.camera}: no camera with this label or id in the session or the registry "
                f"(for {v.path.name}); list them with: posetrak camera list")
    text = (f"{v.camera}: camera instance {v.instance_id} is in neither the session nor the registry. "
            "Copy it into the session from a session or registry that has it: posetrak --session DB "
            f"session add-camera --from OTHER.db --camera {v.instance_id}")
    same = {r[0] for c in conns for r in c.execute(
        "SELECT id FROM camera_instances WHERE label = ?", (v.camera,))}
    if same:
        text += (f". A camera labelled {v.camera} exists under another id ({', '.join(sorted(same))}): "
                 "the daemon's camera ids are not those")
    return text


def _mode(ctx: DBContext, instance_id: str, label: str, wanted: str | None,
          probe: VideoProbeResult) -> tuple[str | None, str | None]:
    """(mode id, None), or (None, why not)."""
    model = ctx.get_camera_model_id(instance_id)
    candidates = ctx.list_camera_modes(model) if model else []
    if wanted:
        if any(m["id"] == wanted for m in candidates):
            return wanted, None
        merged = current_id(ctx.registry, "camera_modes", wanted)
        hits = [m["id"] for m in candidates if m["id"].startswith(wanted) or m["id"] == merged]
        if len(hits) == 1:
            return hits[0], None
        return None, f"{label}: camera mode {wanted} is not a mode of this camera's model"
    matching = [m for m in candidates if mode_matches(probe, m)]
    if len(matching) == 1:
        return matching[0]["id"], None
    seen = f"{probe.width}x{probe.height} at {probe.container_fps:.3f} fps"
    listed = "; ".join(f"{m['id']} {m['width_px']}x{m['height_px']} {m['nominal_fps']} fps "
                       f"{m['notes'] or ''}".strip() for m in (matching or candidates)) or "none"
    if matching:
        return None, (f"{label}: {len(matching)} modes match {seen}: {listed}. "
                      f"Choose one with --mode {label}=MODE_ID")
    return None, (f"{label}: no mode of the camera's model matches {seen} (modes: {listed}). "
                  "Add one with: posetrak camera-mode add, or choose one with "
                  f"--mode {label}=MODE_ID")


def register_videos(ctx: DBContext, planned: list[PlannedVideo], *, label: str = "",
                    capture_number: int | None = None, capture_id: str | None = None,
                    existing: bool = False, ids: dict[Path, str] | None = None) -> tuple[str, list[str]]:
    """Write a capture and its videos as the setup wizard does; the caller commits.

    Args:
        ctx: The session's wizard write gateway.
        planned: From :func:`plan_videos`.
        label: The capture's label.
        capture_number: Its number; None for the next free one.
        capture_id: The capture's id to keep; None makes a new one.
        existing: Add the videos to the existing capture *capture_id* instead of creating it.
        ids: Video file -> the capture_videos.id to keep; a file not in it gets a new id.

    Returns:
        (captures.id, capture_videos.id per planned video).
    """
    if not existing:
        capture_id = ctx.create_shot(label=label, capture_number=capture_number, shot_id=capture_id)
    ids = ids or {}
    video_ids = []
    for p in planned:
        ctx.upsert_camera_records(p.instance_id, p.mode_id, p.intrinsics_id)
        ctx.upsert_session_camera(p.instance_id)
        video_ids.append(ctx.create_shot_video(
            capture_id, p.instance_id, p.path.as_posix(), p.fps, max(p.frame_count, 1),
            p.width, p.height, p.mode_id, p.intrinsics_id, sha256=p.sha256, video_id=ids.get(p.path)))
    return capture_id, video_ids


def folder_capture_number(folder: Path) -> int | None:
    """The number in a folder name such as ``capture-031``; None if it has none."""
    match = re.search(r"(\d+)$", Path(folder).name)
    return int(match.group(1)) if match else None
