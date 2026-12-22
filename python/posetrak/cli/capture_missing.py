# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""``capture missing``, ``find-videos``, ``add-video`` and ``skip-camera``: cameras without a video.

Adds the commands to the ``capture`` group of ``posetrak.cli.session``; the work is done by
``posetrak.db.missing_videos``, which the application and the capture daemon use too.
"""

from __future__ import annotations

import contextlib
import datetime
import json
import os
import sqlite3
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import click

from posetrak.cli._output import print_table
from posetrak.cli.session import (
    _open_registry, _open_session_required, _pairs, _print_planned, _resolve, _video_files, capture_group,
)

_CAPTURE = click.option("--capture", required=True, metavar="N", help="Capture number, id or unique id prefix.")


@dataclass(frozen=True)
class _Open:
    conn: sqlite3.Connection
    registry: sqlite3.Connection | None
    capture_id: str
    number: int


@contextlib.contextmanager
def _opened(obj: dict, capture: str | None) -> Iterator[_Open]:
    """The session, the registry if there is one, and the capture (none: an empty id)."""
    conn, registry = _open_session_required(obj), None
    try:
        if obj.get("registry") and Path(obj["registry"]).is_file():
            registry = _open_registry(obj)
        capture_id = _resolve(conn, "captures", capture) or ""
        row = conn.execute("SELECT capture_number FROM captures WHERE id = ?", (capture_id,)).fetchone()
        yield _Open(conn, registry, capture_id, row[0] if row else 0)
    finally:
        conn.close()
        if registry is not None:
            registry.close()


def _clock(at: float | None) -> str:
    return f"{datetime.datetime.fromtimestamp(at):%H:%M:%S}" if at else "?"


def print_missing(cameras: list, number: int) -> None:
    """Print the cameras of a capture that lack a video, and the commands that help.

    Args:
        cameras: From :func:`~posetrak.db.missing_videos.capture_cameras`.
        number: The capture's number.
    """
    from posetrak.db.missing_videos import CameraState

    for c in cameras:
        if c.state is CameraState.VIDEO and not c.files:
            continue
        recorded = f", recorded {_clock(c.start[0])}-{_clock(c.stop[1])}" if c.start and c.stop else ""
        reason = f": {c.reason}" if c.reason and c.state is not CameraState.SKIPPED else ""
        click.echo(f"  {c.label}: {c.state.word}{recorded}{reason}")
    if any(c.is_missing or (c.state is CameraState.VIDEO and c.files) for c in cameras):
        click.echo(f"Look for them with: posetrak capture find-videos --capture {number} FOLDER; add one with: "
                   f"posetrak capture add-video --capture {number} --camera LABEL --file PATH; or: "
                   f"posetrak capture skip-camera --capture {number} --camera LABEL", err=True)


@capture_group.command("missing")
@click.option("--capture", default=None, metavar="N",
              help="Capture number, id or unique id prefix. Default: every capture that lacks a video.")
@click.pass_obj
def capture_missing(obj: dict, capture: str | None) -> None:
    """List the cameras of a capture that have no video.

    Expected are the cameras that the capture daemon told to record the capture
    and those in the copy list of its folder. A camera started by hand is not
    expected, but its video can be added at any time. In a capture that was not
    made by the daemon a video is missing only when its file is gone.
    """
    from posetrak.db.missing_videos import CameraState, capture_cameras, summary

    with _opened(obj, capture) as at:
        found = [(key, number, capture_cameras(at.conn, key, at.registry)) for key, number in at.conn.execute(
            "SELECT id, capture_number FROM captures WHERE ? IN (id, '') ORDER BY capture_number", (at.capture_id,))]
    if capture is None:
        found = [f for f in found if any(c.is_missing or (c.state is CameraState.VIDEO and c.files) for c in f[2])]
    if obj["json_mode"]:
        click.echo(json.dumps([{"capture_id": key, "number": number, "summary": summary(cameras),
                                "cameras": [c.view() for c in cameras]} for key, number, cameras in found]))
        return
    for _, number, cameras in found:
        click.echo(f"Capture {number}: videos of {summary(cameras)}")
        print_missing(cameras, number)
    if not found:
        click.echo("No capture lacks a video.")


@capture_group.command("skip-camera")
@_CAPTURE
@click.option("--camera", required=True, metavar="LABEL", help="A camera of the capture (label or id).")
@click.option("--undo", is_flag=True, help="Count the camera as missing again.")
@click.pass_obj
def capture_skip_camera(obj: dict, capture: str, camera: str, undo: bool) -> None:
    """Say that no video of a camera will come, so that it no longer counts as missing.

    Adding a video of the camera later undoes it too. The capture folder carries
    it to other computers.
    """
    from posetrak.db.missing_videos import capture_cameras, pick_camera, skip_camera, summary

    with _opened(obj, capture) as at:
        found = pick_camera(capture_cameras(at.conn, at.capture_id), camera)
        if found is None:
            raise click.ClickException(f"{camera} is not one of the cameras of capture {at.number}; list them with: "
                                       f"posetrak capture missing --capture {at.number}")
        try:
            skip_camera(at.conn, at.capture_id, found.camera_id, not undo)
            at.conn.commit()
        except (ValueError, sqlite3.Error) as exc:
            raise click.ClickException(str(exc)) from exc
        click.echo(f"Capture {at.number}: videos of {summary(capture_cameras(at.conn, at.capture_id))}")


@capture_group.command("find-videos")
@_CAPTURE
@click.argument("folder", type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.pass_obj
def capture_find_videos(obj: dict, capture: str, folder: Path) -> None:
    """Look through FOLDER, or a card, for the missing videos of a capture.

    Nothing is added: the command that adds each file is printed. "yes" means that
    it is the file the camera listed, or that the camera's serial number and the
    length of the take match. "?" means that only a person can tell: the length or
    the time of day fits, and camera clocks are often wrong.
    """
    from posetrak.db.missing_videos import find_videos

    with _opened(obj, capture) as at:
        matches, others = find_videos(at.conn, at.capture_id, folder, at.registry)
    if obj["json_mode"]:
        click.echo(json.dumps({
            "matches": [{"camera_id": m.camera.camera_id, "camera": m.camera.label, "file": m.file.path.as_posix(),
                         "certain": m.certain, "reason": m.reason, "length_s": m.file.length_s} for m in matches],
            "others": [{"file": path.as_posix(), "reason": reason} for path, reason in others]}))
        return
    for m in matches:
        click.echo(f"{'yes' if m.certain else '?  '} {m.camera.label}: {m.file.path} ({m.file.length_s:.0f} s): {m.reason}")
        click.echo(f"    posetrak capture add-video --capture {at.number} --camera {m.camera.label} "
                   f"--file \"{m.file.path}\"")
    for path, reason in others:
        click.echo(f"-   {path}: {reason}")
    if not matches:
        click.echo("No file was found for the capture's missing videos.")


@capture_group.command("add-video")
@_CAPTURE
@click.option("--camera", default=None, metavar="LABEL",
              help="Camera of --file: label or id, in the capture, the session or the registry. Default: the camera "
                   "whose serial number the file states.")
@click.option("--file", "file", default=None, type=click.Path(path_type=Path), metavar="PATH", help="A video file.")
@click.option("--video", "videos", multiple=True, metavar="[CAMERA=]PATH",
              help="A video file with its camera, for several files at once. Repeatable.")
@click.option("--mode", "modes", multiple=True, metavar="[CAMERA=]MODE_ID",
              help="Camera mode; CAMERA= is needed with --video. Default: the mode the camera was armed with, else "
                   "the one that fits the file. Repeatable.")
@click.option("--in-place", is_flag=True, help="Use the file where it is instead of copying it into the capture folder.")
@click.option("--force", is_flag=True, help="Add a file although it looks like one of another take or camera.")
@click.pass_obj
def capture_add_video(obj: dict, capture: str, camera: str | None, file: Path | None, videos: tuple[str, ...],
                      modes: tuple[str, ...], in_place: bool, force: bool) -> None:
    """Add video files to a capture.

    Frame count, frame rate, camera mode and lens come from the file and the
    registry. A file that looks like one of another take or camera is refused,
    unless --force is given. The file is copied into the capture folder and the
    copy is compared with the original, which stays as it is; no other file is
    replaced. With --in-place, and in a capture without a folder, the file is
    used where it is.

    Every file is checked before the first one is added.
    """
    from app.setup.db_context import DBContext
    from posetrak.db.capture_folder import FolderProblem
    from posetrak.db.missing_videos import NotThisVideo, add_video, plan_addition

    if (file is None) == (not videos) or (camera and file is None):
        raise click.UsageError("Give --camera and --file, or --video for several files.")
    files = [(camera, Path(os.path.abspath(file)))] if file else _video_files(videos)
    if len({path for _, path in files}) < len(files):
        raise click.ClickException("A file is given twice.")
    own_mode = modes[0] if file and len(modes) == 1 and "=" not in modes[0] else None
    by_camera = {} if own_mode else dict(_pairs(modes, "--mode"))
    with _opened(obj, capture) as at:
        session_id, = at.conn.execute("SELECT session_id FROM captures WHERE id = ?", (at.capture_id,)).fetchone()
        ctx = DBContext(at.conn, session_id, at.registry)
        plans, problems = [], []
        for name, path in files:
            try:
                plans.append(plan_addition(
                    ctx, at.conn, at.registry, at.capture_id, name, path, mode=own_mode or by_camera.get(name),
                    in_place=in_place, force=force, progress=lambda text: click.echo(text, err=True)))
            except NotThisVideo as exc:
                problems.append(f"{exc}\nIf you are sure, add it all the same with --force.")
            except (FolderProblem, OSError) as exc:
                problems.append(str(exc))
        if problems:
            raise click.ClickException("Nothing was written:\n" + "\n".join(problems))
        added, notes = [], []
        try:
            for plan in plans:
                if plan.target and not plan.target.exists():
                    click.echo(f"Copying to {plan.target}", err=True)
                notes.append(add_video(ctx, at.conn, plan)[1])
                added.append(plan)
        except (ValueError, OSError, sqlite3.Error) as exc:
            done = ", ".join(p.planned.camera_label for p in added)
            raise click.ClickException(f"{plan.planned.path} was not added: {exc}"
                                       + (f". Added before it: {done}" if done else "")) from exc
    _print_planned([p.planned for p in plans], obj["json_mode"])
    for plan, unlisted in zip(plans, notes, strict=True):
        for note in filter(None, (plan.verify_notes, plan.note, unlisted)):
            click.echo(f"NOTE: {plan.planned.camera_label}: {note}", err=True)
    click.echo(f"capture_id: {at.capture_id}")
    click.echo("Time the new video with: posetrak --session DB sync analyze --capture "
               f"{at.number} (cameras timed before are not read again)", err=True)
