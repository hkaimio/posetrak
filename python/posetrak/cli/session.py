# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""Session, capture, extrinsics, and sync commands."""

from __future__ import annotations

import os
import sqlite3
from pathlib import Path

import click

from posetrak.cli._calibration import consent_options, give_capture
from posetrak.db.calibrations import calibration_name
from posetrak.db.db import (
    add_session_camera,
    create_mocap_session,
    create_session,
    open_registry,
    open_session,
    resolve_id_prefix,
    seed_bundled_defaults,
    set_capture_video_intrinsics,
    update_mocap_session,
)
from posetrak.db.import_extrinsics import import_extrinsics
from posetrak.db.reassign_camera import Assignment, CameraReassignError, reassign_cameras
from posetrak.db.trial_export import open_source_readonly

from posetrak.cli._camera import resolve_camera_instance

from posetrak.cli._output import print_table, print_record


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


def _open_session_required(obj: dict) -> sqlite3.Connection:
    """Open session DB from ctx.obj; fail clearly if not provided."""
    path = obj.get("session")
    if not path:
        raise click.UsageError(
            "A session DB path is required. Use --session PATH or set $POSETRAK_SESSION_DB."
        )
    try:
        return open_session(Path(path))
    except (FileNotFoundError, ValueError) as exc:
        raise click.ClickException(f"Error opening session DB: {exc}") from exc


def _open_registry(obj: dict) -> sqlite3.Connection:
    path = obj["registry"]
    try:
        return open_registry(Path(path))
    except (FileNotFoundError, ValueError) as exc:
        raise click.ClickException(f"Error opening registry: {exc}") from exc


def _resolve(conn: sqlite3.Connection, table: str, prefix: str | None) -> str | None:
    if prefix is None:
        return None
    try:
        return resolve_id_prefix(conn, table, prefix)
    except ValueError as exc:
        raise click.ClickException(str(exc)) from exc


def _session_row_id(conn: sqlite3.Connection, given: str | None) -> str:
    """The mocap session *given* (id or prefix), or the database's only one."""
    if given is not None:
        return _resolve(conn, "mocap_sessions", given)
    rows = conn.execute("SELECT id FROM mocap_sessions").fetchall()
    if len(rows) != 1:
        raise click.ClickException(f"The database has {len(rows)} mocap sessions; pass --session-id UUID.")
    return rows[0][0]


def _parse_camera_instances(
    values: tuple[str, ...] | None,
) -> str | dict[str, str] | None:
    if not values:
        return None
    values = list(values)
    if len(values) == 1 and "=" not in values[0]:
        return values[0]
    result: dict[str, str] = {}
    for v in values:
        if "=" not in v:
            raise click.UsageError(f"--camera-instance value {v!r} is ambiguous.")
        key, _, uuid = v.partition("=")
        if not key or not uuid:
            raise click.UsageError(f"Malformed --camera-instance value: {v!r}")
        result[key] = uuid
    return result


# ---------------------------------------------------------------------------
# session group
# ---------------------------------------------------------------------------


@click.group("session")
def session_group() -> None:
    """Manage mocap sessions."""


@session_group.command("list")
@click.pass_obj
def session_list(obj: dict) -> None:
    """List mocap sessions in a session database."""
    conn = _open_session_required(obj)
    try:
        rows = conn.execute(
            "SELECT id, recorded_at, location FROM mocap_sessions ORDER BY recorded_at"
        ).fetchall()
    except sqlite3.Error as exc:
        conn.close()
        raise click.ClickException(str(exc)) from exc
    finally:
        conn.close()

    if not rows:
        if not obj["json_mode"]:
            click.echo("(no sessions)")
        return

    print_table(
        [{"id": r[0], "recorded_at": r[1], "location": r[2] or ""} for r in rows],
        columns=["id", "recorded_at", "location"],
        json_mode=obj["json_mode"],
    )


@session_group.command("create")
@click.option("--date", default="", metavar="ISO_DATE",
              help="Recording date (ISO format). Defaults to today.")
@click.option("--location", default="", metavar="S")
@click.option("--notes", default="", metavar="S")
@click.pass_obj
def session_create(obj: dict, date: str, location: str, notes: str) -> None:
    """Create a new mocap session in a session database."""
    path = obj.get("session")
    if not path:
        raise click.UsageError(
            "A session DB path is required. Use --session PATH or set $POSETRAK_SESSION_DB."
        )
    sess_path = Path(path)
    is_new = not sess_path.exists()
    try:
        conn = open_session(sess_path) if not is_new else create_session(sess_path)
    except (FileNotFoundError, ValueError) as exc:
        raise click.ClickException(f"Error opening session db: {exc}") from exc

    if is_new:
        # create_session() only applies the schema; seed the same bundled
        # defaults create_registry() seeds a fresh registry with, so a
        # session created this way isn't stuck with an empty skeleton
        # picker and an all-NULL baseline tracker config (2026-08-23
        # e2e-testing follow-up).
        seed_bundled_defaults(conn)

    try:
        session_id = create_mocap_session(
            conn,
            recorded_at=date or None,
            location=location or "",
            notes=notes or "",
        )
    finally:
        conn.close()

    click.echo(f"session_id: {session_id}")


@session_group.command("show")
@click.argument("session_id", metavar="ID_OR_PREFIX")
@click.pass_obj
def session_show(obj: dict, session_id: str) -> None:
    """Show details for a mocap session."""
    conn = _open_session_required(obj)
    try:
        resolved = _resolve(conn, "mocap_sessions", session_id)
        row = conn.execute(
            "SELECT id, recorded_at, location, notes FROM mocap_sessions WHERE id = ?",
            (resolved,),
        ).fetchone()
    except sqlite3.Error as exc:
        conn.close()
        raise click.ClickException(str(exc)) from exc
    finally:
        conn.close()

    if row is None:
        raise click.ClickException(f"Session not found: {session_id}")

    print_record(
        {"id": row[0], "recorded_at": row[1], "location": row[2] or "", "notes": row[3] or ""},
        json_mode=obj["json_mode"],
    )


@session_group.command("edit")
@click.argument("session_id", metavar="ID_OR_PREFIX")
@click.option("--location", default=None, metavar="S", help='"" clears the location.')
@click.option("--notes", default=None, metavar="S", help='"" clears the notes.')
@click.pass_obj
def session_edit(obj: dict, session_id: str, location: str | None, notes: str | None) -> None:
    """Change the location or notes of a mocap session."""
    if location is None and notes is None:
        raise click.UsageError("Give --location, --notes or both.")
    conn = _open_session_required(obj)
    try:
        resolved = _resolve(conn, "mocap_sessions", session_id)
        update_mocap_session(conn, resolved, location=location, notes=notes)
    except (sqlite3.Error, ValueError) as exc:
        raise click.ClickException(str(exc)) from exc
    finally:
        conn.close()
    click.echo(f"session_id: {resolved}")


# ---------------------------------------------------------------------------
# session add-camera
# ---------------------------------------------------------------------------


def _resolve_mode_and_intrinsics(
    conn: sqlite3.Connection,
    camera_instance_id: str,
    camera_label: str,
    capture_id: str | None,
) -> tuple[str, str]:
    """Return (camera_mode_id, intrinsics_calibration_id) for *camera_instance_id*.

    *conn* may be a full session DB (with capture history) or a bare
    registry (camera_models/modes/instances/intrinsics only, no captures
    table at all). Resolution order:

    1. If *capture_id* is given, use exactly that capture's capture_videos
       row for this camera.
    2. Otherwise, if this camera has capture_videos history, look for a
       single distinct (mode, intrinsics) pair across every capture that
       used it — cameras are session-wide, but their calibration can change
       between captures (a lens getting bumped, refocused, recalibrated),
       so this only auto-resolves when there's genuinely one answer.
    3. Otherwise (a bare registry, or a camera never used in a capture),
       fall back to its camera_modes.default_intrinsics_calibration_id.
    """
    if capture_id is not None:
        resolved_capture = _resolve(conn, "captures", capture_id)
        row = conn.execute(
            "SELECT camera_mode_id, intrinsics_calibration_id FROM capture_videos "
            "WHERE shot_id = ? AND camera_instance_id = ?",
            (resolved_capture, camera_instance_id),
        ).fetchone()
        if row is None:
            raise click.ClickException(
                f"Camera {camera_label!r} was not used in capture {capture_id!r}."
            )
        if row["intrinsics_calibration_id"] is None:
            raise click.ClickException(
                f"Camera {camera_label!r} in capture {capture_id!r} has no "
                "intrinsics calibration recorded."
            )
        return row["camera_mode_id"], row["intrinsics_calibration_id"]

    try:
        pairs = conn.execute(
            "SELECT DISTINCT camera_mode_id, intrinsics_calibration_id, shot_id "
            "FROM capture_videos "
            "WHERE camera_instance_id = ? AND intrinsics_calibration_id IS NOT NULL",
            (camera_instance_id,),
        ).fetchall()
    except sqlite3.OperationalError:
        pairs = []  # bare registry: no capture_videos table at all

    distinct = {(r["camera_mode_id"], r["intrinsics_calibration_id"]) for r in pairs}
    if len(distinct) == 1:
        return next(iter(distinct))
    if len(distinct) > 1:
        by_capture = ", ".join(f"{r['shot_id']}→{r['intrinsics_calibration_id']}" for r in pairs)
        raise click.ClickException(
            f"Camera {camera_label!r} has {len(distinct)} different intrinsics "
            f"calibrations across captures in the source ({by_capture}). "
            "Pass --capture to pick which one."
        )

    # No capture_videos history at all (bare registry, or camera never used
    # in a capture yet) — fall back to the mode's own recorded default.
    row = conn.execute(
        "SELECT cmo.id AS mode_id, cmo.default_intrinsics_calibration_id AS intr_id "
        "FROM camera_modes cmo "
        "JOIN camera_instances ci ON ci.camera_model_id = cmo.camera_model_id "
        "WHERE ci.id = ? AND cmo.default_intrinsics_calibration_id IS NOT NULL",
        (camera_instance_id,),
    ).fetchall()
    if len(row) == 1:
        return row[0]["mode_id"], row[0]["intr_id"]
    raise click.ClickException(
        f"Could not determine a camera mode/intrinsics calibration for "
        f"{camera_label!r} automatically. Pass --capture to pick one "
        "explicitly, or the source has no calibration for this camera at all."
    )


@session_group.command("add-camera")
@click.option("--from", "from_path", required=True, metavar="PATH",
              help="Source database (a session DB or a registry) to copy the "
                   "camera's registry rows from.")
@click.option("--camera", "cameras", multiple=True, required=True, metavar="LABEL",
              help="Camera to clone, by label or camera_instances.id prefix. Repeatable.")
@click.option("--capture", "capture_id", default=None, metavar="ID",
              help="Disambiguate which capture's mode/intrinsics to use, if a "
                   "camera was recalibrated between captures in the source.")
@click.option("--session-id", "mocap_session_id", default=None, metavar="UUID",
              help="mocap_sessions.id to add the camera(s) to. Only needed if "
                   "the target session DB already has more than one — a fresh "
                   "DB's sole session, or a newly created one, is used "
                   "automatically.")
@click.pass_obj
def session_add_camera(
    obj: dict,
    from_path: str,
    cameras: tuple[str, ...],
    capture_id: str | None,
    mocap_session_id: str | None,
) -> None:
    """Clone one or more cameras' registry rows into a session.

    Copies camera_models/camera_modes/camera_instances/intrinsics_calibrations
    for each --camera from the source DB (any session or registry) into the
    target session database (created if it doesn't exist yet), and links
    each one via session_cameras. Does not touch captures, videos, trials,
    or tracking data — this is camera setup only, e.g. to start a new
    session pre-configured with an existing session's camera intrinsics.

    Examples:

        posetrak --session tutorial1.db session add-camera \\
            --from ukemi-tommi-20260509.db --capture 6ca933a5 \\
            --camera insta_ace2_pro --camera gopro-11_mini_02 --camera pixel9
    """
    path = obj.get("session")
    if not path:
        raise click.UsageError(
            "A session DB path is required. Use --session PATH or set $POSETRAK_SESSION_DB."
        )
    sess_path = Path(path)
    is_new = not sess_path.exists()
    try:
        session_conn = open_session(sess_path) if not is_new else create_session(sess_path)
    except (FileNotFoundError, ValueError) as exc:
        raise click.ClickException(f"Error opening session db: {exc}") from exc

    if is_new:
        # See session_create's identical seeding for why: create_session()
        # doesn't seed bundled defaults on its own (2026-08-23 e2e-testing
        # follow-up).
        seed_bundled_defaults(session_conn)

    try:
        source_conn = open_source_readonly(Path(from_path))
    except Exception as exc:  # noqa: BLE001
        session_conn.close()
        raise click.ClickException(f"Error opening source {from_path!r}: {exc}") from exc

    try:
        if mocap_session_id is not None:
            session_id = _resolve(session_conn, "mocap_sessions", mocap_session_id)
        else:
            existing = session_conn.execute("SELECT id FROM mocap_sessions").fetchall()
            if len(existing) == 0:
                session_id = create_mocap_session(session_conn)
            elif len(existing) == 1:
                session_id = existing[0][0]
            else:
                raise click.ClickException(
                    f"{len(existing)} mocap_sessions rows exist in {sess_path} — "
                    "pass --session-id UUID to pick one."
                )

        for label_or_id in cameras:
            camera_instance_id = resolve_camera_instance(source_conn, label_or_id)
            camera_label = source_conn.execute(
                "SELECT label FROM camera_instances WHERE id = ?", (camera_instance_id,)
            ).fetchone()[0]
            camera_mode_id, intrinsics_id = _resolve_mode_and_intrinsics(
                source_conn, camera_instance_id, camera_label, capture_id
            )
            try:
                add_session_camera(
                    session_conn, source_conn, session_id,
                    camera_instance_id, camera_mode_id, intrinsics_id,
                    label=camera_label,
                )
            except sqlite3.IntegrityError as exc:
                raise click.ClickException(
                    f"Camera {camera_label!r} could not be added: {exc}"
                ) from exc
            click.echo(f"Added camera {camera_label!r} (instance={camera_instance_id})")
    finally:
        source_conn.close()
        session_conn.close()

    click.echo(f"session_id: {session_id}")


# ---------------------------------------------------------------------------
# capture group
# ---------------------------------------------------------------------------


@click.group("capture")
def capture_group() -> None:
    """Manage captures within a session.

    Commands take a capture by its number in the session, its id or a unique
    prefix of the id. A pure number of up to 7 digits (40) is always the capture
    number, never the beginning of an id; 8 or more digits are always an id.
    """


@capture_group.command("list")
@click.option("--session-id", "session", default=None, metavar="UUID",
              help="Filter by mocap_sessions.id")
@click.pass_obj
def capture_list(obj: dict, session: str | None) -> None:
    """List captures in a session database."""
    conn = _open_session_required(obj)
    try:
        q = "SELECT id, session_id, capture_number, label, extrinsic_calibration_id FROM captures"
        params: list = []
        if session:
            q += " WHERE session_id = ?"
            params.append(session)
        q += " ORDER BY capture_number"
        rows = conn.execute(q, params).fetchall()
    except sqlite3.Error as exc:
        conn.close()
        raise click.ClickException(str(exc)) from exc
    finally:
        conn.close()

    if not rows:
        if not obj["json_mode"]:
            click.echo("(no captures)")
        return

    print_table(
        [
            {
                "id": r[0],
                "session_id": r[1],
                "capture_number": str(r[2] or ""),
                "label": r[3] or "",
                "extrinsic_calibration_id": r[4] or "",
            }
            for r in rows
        ],
        columns=["id", "session_id", "capture_number", "label", "extrinsic_calibration_id"],
        json_mode=obj["json_mode"],
    )


@capture_group.command("show")
@click.argument("capture_id", metavar="NUMBER_OR_ID")
@click.pass_obj
def capture_show(obj: dict, capture_id: str) -> None:
    """Show details for one capture, including its video files.

    The capture is its number in the session, its id or a unique prefix of the id.
    folder says when the capture was last exported into its capture folder.
    """
    from posetrak.db.folder_writer import folder_state

    conn = _open_session_required(obj)
    try:
        resolved = _resolve(conn, "captures", capture_id)
        row = conn.execute(
            "SELECT id, session_id, capture_number, label, extrinsic_calibration_id, notes "
            "FROM captures WHERE id = ?",
            (resolved,),
        ).fetchone()
        if row is None:
            raise click.ClickException(f"Capture not found: {capture_id}")

        video_rows = conn.execute(
            """
            SELECT cv.id, ci.label AS camera_label, cv.file_path, cv.actual_fps
            FROM capture_videos cv
            JOIN camera_instances ci ON ci.id = cv.camera_instance_id
            WHERE cv.shot_id = ?
            ORDER BY ci.label
            """,
            (resolved,),
        ).fetchall()
        folder = folder_state(conn, resolved)
    except sqlite3.Error as exc:
        conn.close()
        raise click.ClickException(str(exc)) from exc
    finally:
        conn.close()

    videos = [
        {
            "id":         r["id"],
            "camera":     r["camera_label"] or "",
            "file_path":  r["file_path"],
            "fps":        r["actual_fps"],
            "exists":     Path(r["file_path"]).exists(),
        }
        for r in video_rows
    ]

    json_mode: bool = obj["json_mode"]
    record = {
        "id": row[0],
        "session_id": row[1],
        "capture_number": row[2],
        "label": row[3] or "",
        "extrinsic_calibration_id": row[4] or "",
        "notes": row[5] or "",
        "folder": folder.view() if obj["json_mode"] else folder.text,
    }

    if json_mode:
        record["videos"] = videos
        print_record(record, json_mode=True)
    else:
        print_record(record, json_mode=False)
        if videos:
            click.echo("")
            click.echo("Videos:")
            print_table(
                [
                    {
                        "id":        v["id"],
                        "camera":    v["camera"],
                        "file_path": v["file_path"],
                        "fps":       str(v["fps"]),
                        "exists":    "yes" if v["exists"] else "NO",
                    }
                    for v in videos
                ],
                columns=["id", "camera", "file_path", "fps", "exists"],
                json_mode=False,
            )


def _print_planned(planned: list, json_mode: bool) -> None:
    """Print the videos of a :class:`~posetrak.db.capture_folder.PlannedVideo` list, and those without a lens."""
    rows = [{"camera": p.camera_label, "file": p.path.as_posix(), "frames": str(p.frame_count),
             "fps": f"{p.fps:.3f}", "mode": p.mode_id[:8], "lens": (p.intrinsics_id or "NONE")[:8],
             "sha256": p.sha256[:12]} for p in planned]
    print_table(rows, columns=["camera", "file", "frames", "fps", "mode", "lens", "sha256"], json_mode=json_mode)
    for p in planned:
        if p.intrinsics_id is None:
            click.echo(f"WARNING: {p.camera_label}'s mode {p.mode_id} has no default lens calibration; "
                       "set one for this capture with: posetrak capture set-intrinsics CAPTURE CAMERA "
                       "CALIBRATION, for coming ones with: posetrak calib default CALIBRATION", err=True)


_VIDEO_OPTIONS = (
    click.option("--video", "videos", multiple=True, metavar="[CAMERA=]PATH",
                 help="A video file, with its camera (label or camera_instances.id, in the session or the "
                      "registry). Without CAMERA it is the camera whose serial number the file states. "
                      "Repeatable."),
    click.option("--mode", "modes", multiple=True, metavar="CAMERA=MODE_ID",
                 help="Camera mode of CAMERA's videos. Default: the only mode of the camera's model, else the "
                      "first that matches the file's resolution and frame rate. Repeatable."),
)


def _video_options(command):
    for option in reversed(_VIDEO_OPTIONS):
        command = option(command)
    return command


def _video_files(values: tuple[str, ...]) -> list[tuple[str | None, Path]]:
    """(camera or None, absolute path) of each ``[CAMERA=]PATH``."""
    files = []
    for value in values:
        camera, sep, path = value.partition("=")
        if not sep or Path(value).is_file():
            camera, path = None, value
        files.append((camera, Path(os.path.abspath(path))))
    return files


def _write_videos(obj: dict, conn: sqlite3.Connection, videos: tuple[str, ...], modes: tuple[str, ...], *,
                  session_id: str, label: str = "", number: int | None = None,
                  extra=lambda capture_id: None) -> str:
    """Check *videos* and write them to a new capture, in one transaction.

    *extra* is called with the capture's id for what else belongs in the transaction. Returns that id.
    """
    from app.setup.db_context import DBContext
    from posetrak.db.capture_folder import FolderProblem, plan_chosen_videos, register_videos

    registry_path = obj.get("registry")
    registry = _open_registry(obj) if registry_path and Path(registry_path).is_file() else None
    try:
        ctx = DBContext(conn, session_id, registry)
        try:
            planned = plan_chosen_videos(ctx, conn, registry, _video_files(videos), dict(_pairs(modes, "--mode")),
                                         progress=lambda text: click.echo(text, err=True))
        except FolderProblem as exc:
            raise click.ClickException(f"Nothing was written:\n{exc}") from exc
        try:
            capture_id, _ = register_videos(ctx, planned, label=label, capture_number=number)
            extra(capture_id)
            conn.commit()
        except (ValueError, sqlite3.Error) as exc:
            conn.rollback()
            raise click.ClickException(f"Nothing was written: {exc}") from exc
    finally:
        if registry is not None:
            registry.close()
    _print_planned(planned, obj["json_mode"])
    return capture_id


@capture_group.command("create")
@click.option("--session-id", "mocap_session_id", default=None, metavar="UUID",
              help="mocap_sessions.id; only needed when the database has more than one")
@click.option("--number", type=int, default=None, metavar="N", help="Capture number. Default: the next free one.")
@click.option("--label", default="", metavar="S")
@click.option("--notes", default="", metavar="S")
@_video_options
@click.option("--person", "persons", multiple=True, metavar="NAME[=SKELETON]",
              help="A person in the capture, with the default skeleton (id, name or id prefix in the session). "
                   "Repeatable.")
@click.option("--object", "objects", multiple=True, metavar="NAME=BODY",
              help="An object tracked with markers, with its marker body (id, name or id prefix in the "
                   "session). Repeatable.")
@click.pass_obj
def capture_create(obj: dict, mocap_session_id: str | None, number: int | None, label: str, notes: str,
                   videos: tuple[str, ...], modes: tuple[str, ...], persons: tuple[str, ...],
                   objects: tuple[str, ...]) -> None:
    """Create a capture from video files, as New capture does in the application.

    Cameras known only to the registry are copied into the session. Each video
    gets the default lens calibration of its camera mode, and the hash of its
    content is stored. Everything is checked first: either the whole capture is
    written or nothing. Videos can be added later with 'capture add-video'.

    The capture gets no camera calibration: solve one from it, or give it one of
    the session with 'extrinsics use'.

    Example:

        posetrak --session S.db capture create --label "walk 1" \\
            --video cam1=/data/walk1/cam1.mp4 --video /data/walk1/GX010112.MP4 \\
            --person Ann
    """
    from posetrak.db.manage_subject import NewObject, NewPerson, create_capture_subjects

    conn = _open_session_required(obj)
    try:
        session_id = _session_row_id(conn, mocap_session_id)
        if number is not None and conn.execute(
                "SELECT 1 FROM captures WHERE session_id = ? AND capture_number = ?",
                (session_id, number)).fetchone():
            raise click.ClickException(f"The session has a capture number {number} already.")
        people = []
        for value in persons:
            name, _, skeleton = value.partition("=")
            people.append(NewPerson(name.strip(), _resolve(conn, "skeletons", skeleton or None)))
        props = [NewObject(name.strip(), _resolve(conn, "marker_body_definitions", body))
                 for name, body in _pairs(objects, "--object")]
        names = [subject.name for subject in (*people, *props)]
        if "" in names or len(set(names)) < len(names):
            raise click.UsageError("Persons and objects of a capture need different, non-empty names.")

        def subjects(capture_id: str) -> None:
            conn.execute("UPDATE captures SET notes = ? WHERE id = ?", (notes or None, capture_id))
            create_capture_subjects(conn, capture_id, people, props)

        capture_id = _write_videos(obj, conn, videos, modes, session_id=session_id, label=label, number=number,
                                   extra=subjects)
    finally:
        conn.close()
    click.echo(f"capture_id: {capture_id}")


def _pairs(values: tuple[str, ...], option: str) -> list[tuple[str, str]]:
    """Split repeated ``KEY=VALUE`` option values."""
    out = []
    for v in values:
        key, sep, val = v.partition("=")
        if not sep or not key or not val:
            raise click.UsageError(f"{option} must be CAMERA=VALUE, got {v!r}")
        out.append((key, val))
    return out


@capture_group.command("import")
@click.argument("folders", nargs=-1, required=True, type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.option("--session-id", "mocap_session_id", default=None, metavar="UUID",
              help="mocap_sessions.id; only needed when the database has more than one")
@click.option("--number", type=int, default=None, metavar="N",
              help="Capture number. Default: the number ending the folder name (capture-031 -> 31), "
                   "else the next free one.")
@click.option("--label", default=None, metavar="S", help="Capture label. Default: the folder name.")
@click.option("--add-video", "add_videos", multiple=True, metavar="CAMERA=PATH",
              help="A video the manifest does not list, with its camera (label or camera_instances.id, "
                   "in the session or the registry). PATH may be relative to FOLDER. Repeatable.")
@click.option("--mode", "modes", multiple=True, metavar="CAMERA=MODE_ID",
              help="Camera mode of CAMERA's videos, where the manifest records none and the file's "
                   "resolution and frame rate match several. Repeatable.")
@click.option("--to-registry", is_flag=True,
              help="Also add the cameras, modes, lenses and plans of FOLDER/capture.json that the registry "
                   "lacks to the registry. Without it they are added to the session only.")
@click.option("--use-folder", "use_folder", multiple=True, metavar="ID",
              help="Take the folder's version of a listed difference, by the ID in the list; 'all' for every "
                   "one. Repeatable.")
@click.option("--copy", is_flag=True,
              help="Copy the capture folder to videos/capture-NNN/ beside the session first, and import that.")
@click.option("--dry-run", is_flag=True, help="Resolve and check everything; write nothing.")
@click.pass_obj
def capture_import(obj: dict, folders: tuple[Path, ...], copy: bool, mocap_session_id: str | None, number: int | None,
                   label: str | None, add_videos: tuple[str, ...], modes: tuple[str, ...],
                   to_registry: bool, use_folder: tuple[str, ...], dry_run: bool) -> None:
    """Bring capture folders into the session, or what changed in them since.

    FOLDERS are capture folders, or folders with capture folders in them. Each is
    imported by itself; one that fails does not stop the others.

    With --copy the videos come into the session's directory: the capture folder
    is copied to videos/capture-NNN/ beside the session database, with the number
    the capture has here, and imported from there. Every file is verified, and
    the original is not changed. An interrupted copy goes on when the command is
    repeated. For a capture that is here already, its videos are copied there and
    their paths changed.

    FOLDER/capture.db holds everything about the capture: trials, persons,
    props, calibrations, timings, detections, edits and tracking runs. What
    changed only in the folder is taken, what changed only here stays, and
    what changed in both stays as it is here and is listed with an ID;
    --use-folder ID takes the folder's version instead. What was deleted here
    does not come back, and nothing here is deleted. Results are only added.
    A missing or damaged video is listed and stops nothing.

    Then, and for a folder without a capture.db (or with one of a newer
    Posetrak) instead, the rest of the folder is read:

    Reads FOLDER/manifest.json (camera label -> camera instance, mode, files)
    and each video's sidecar <file>.json. Cameras are found in the session,
    else in the registry. A camera mode the manifest leaves out is the camera
    model's mode that matches the resolution and frame rate in the sidecar;
    the lens is the mode's default calibration. Every file is hashed and must
    match its sidecar. Nothing is written unless every video that is there resolves.

    A listed video that is not in FOLDER, and a camera that recorded the capture
    without a video being copied, are named and left out; the rest is imported.
    With capture.json, importing the folder again adds a video that has arrived since;
    'capture add-video' adds one from anywhere, and 'capture find-videos' looks for them.

    When the daemon also wrote FOLDER/capture.json, the capture and its videos
    keep their ids, name, comments, camera events, plan (unless one was chosen
    here) and bookmarks (merged by id: an undone bookmark never comes back, a
    note fills only an empty one), and
    cameras that neither
    the session nor the registry has are added to the session from its camera
    snapshot. Each video gets the lens calibration it was recorded with. The
    timing results in FOLDER/timing/ are stored when their videos match the
    ones they were analysed from (a different lens is noted, never refused).
    A Ready one is selected when the capture has no selected timing. Importing
    the same folder again adds only what is new.

    The capture gets no camera calibration: solve one from it, or give it one
    of the session with 'extrinsics use'.

    Example:

        posetrak --session S.db capture import /data/captures/capture-031 \
            --add-video ace2pro=ace2pro/VID_0001.mp4
    """
    from posetrak.db.capture_folder import capture_folders

    found = [f for folder in folders for f in (capture_folders(folder) or [folder])]
    if len(found) > 1 and (number is not None or label is not None or add_videos):
        raise click.UsageError("--number, --label and --add-video go with one capture folder only.")
    options = dict(mocap_session_id=mocap_session_id, number=number, label=label, add_videos=add_videos,
                   modes=modes, to_registry=to_registry, use_folder=use_folder, dry_run=dry_run)
    failed = []
    for folder in found:
        try:
            _import_one(obj, folder, copy, **options)
        except click.ClickException as exc:
            if len(found) == 1:
                raise
            exc.show()
            failed.append(folder)
    if failed:
        raise click.ClickException(f"Not imported: {', '.join(map(str, failed))}")


def _import_one(obj: dict, folder: Path, copy: bool, *, mocap_session_id: str | None, number: int | None,
                label: str | None, add_videos: tuple[str, ...], modes: tuple[str, ...], to_registry: bool,
                use_folder: tuple[str, ...], dry_run: bool) -> None:
    """Import one capture folder, after copying it into the session's directory with *copy*.

    Args:
        obj: The command's context object.
        folder: The capture folder.
        copy: As ``--copy``; the other arguments are the options of ``capture import``.

    Raises:
        click.ClickException: If nothing of the folder was imported.
    """
    from app.setup.db_context import DBContext
    from posetrak.cli.capture_missing import print_missing
    from posetrak.db import capture_db, capture_json, folder_writer, missing_videos
    from posetrak.db.copy_capture import copy_into_session
    from posetrak.db.capture_control import merge_bookmarks
    from posetrak.db.capture_plans import copy_plan
    from posetrak.db.capture_folder import (
        FolderProblem, folder_capture_number, plan_videos, read_manifest, register_videos,
    )
    from posetrak.db.registry_items import RegistryItemsError, snapshot_warnings

    folder = folder.resolve()
    conn = _open_session_required(obj)
    registry = None
    try:
        registry_path = obj.get("registry")
        if registry_path and Path(registry_path).is_file():
            registry = _open_registry(obj)
        session_id = _session_row_id(conn, mocap_session_id)
        ctx = DBContext(conn, session_id, registry)
        name, here = folder.name, None
        if copy:
            try:
                folder, copied_number, here = copy_into_session(
                    conn, Path(obj["session"]), session_id, folder, number, dry_run=dry_run,
                    say=lambda text: click.echo(text, err=True))
            except (OSError, ValueError, sqlite3.Error) as exc:
                why = " ".join([folder_writer.failure(exc), *getattr(exc, "__notes__", [])])
                raise click.ClickException(f"{folder} was not imported: {why}") from exc
            number = copied_number
        try:
            doc = capture_json.read(folder)
        except ValueError as exc:
            raise click.ClickException(str(exc)) from exc
        if to_registry and (doc is None or registry is None):
            raise click.ClickException("--to-registry needs FOLDER/capture.json and a registry.")
        capture_id, existing, ids, expected, lenses, merge = None, False, {}, {}, {}, None
        if (folder / capture_db.FILE_NAME).is_file():
            try:
                merge = capture_db.import_capture_db(
                    conn, folder, session_id, number=number if number is not None else folder_capture_number(folder),
                    use_folder=use_folder, progress=lambda text: click.echo(text, err=True))
                if label is not None:
                    conn.execute("UPDATE captures SET label = ? WHERE id = ?", (label, merge.capture_id))
                if doc is not None and doc["capture"]["id"] != merge.capture_id:
                    raise click.ClickException(f"{folder}: {capture_db.FILE_NAME} and {capture_json.FILE_NAME} "
                                               "are of different captures.")
                _print_merge(merge)
            except capture_db.CaptureDbUnusable as exc:
                click.echo(f"WARNING: {exc}", err=True)
            except (ValueError, sqlite3.Error) as exc:
                raise click.ClickException(f"{folder} was not imported: {exc}") from exc
        if merge is None and use_folder:
            raise click.ClickException(f"--use-folder needs a readable {capture_db.FILE_NAME} in the folder.")
        try:
            videos, unlisted, missing = read_manifest(folder, _pairs(add_videos, "--add-video"),
                                                      manifest_optional=merge is not None)
            for path in unlisted:
                click.echo(f"WARNING: {path} is not in the manifest and is not registered; add it with "
                           f"--add-video CAMERA={path.relative_to(folder).as_posix()}", err=True)
            if merge is not None:
                capture_id, existing = merge.capture_id, True
                if doc is None:  # nothing but capture.db says which file is which
                    named = {folder / p for _, p in _pairs(add_videos, "--add-video")}
                    videos = [v for v in videos if v.path in named]
                    missing = []  # the import of capture.db has listed them
            elif doc is None and here is not None:
                capture_id, existing = here, True
                have = {Path(r[0]).resolve() for r in conn.execute(
                    "SELECT file_path FROM capture_videos WHERE shot_id = ?", (here,))}
                videos = [v for v in videos if v.path.resolve() not in have]
                missing = [m for m in missing if m.path.resolve() not in have]
            if doc is not None:
                capture_id = doc["capture"]["id"]
                row = conn.execute("SELECT session_id FROM captures WHERE id = ?", (capture_id,)).fetchone()
                if row is not None and row[0] != session_id:
                    raise click.ClickException(f"Capture {capture_id} of {folder} is in another mocap session "
                                               f"({row[0]}) of this database.")
                existing = row is not None
                known = {r[0] for r in conn.execute("SELECT id FROM capture_videos")}
                known |= merge.known_videos if merge else set()
                # A video that the document does not list is known by its file.
                files = {Path(r[0]).resolve() for r in conn.execute(
                    "SELECT file_path FROM capture_videos WHERE shot_id = ?", (capture_id,))}
                files |= merge.known_files if merge else set()
                entries = capture_json.video_ids(doc)
                new = []
                for v in videos:
                    entry = entries.get((v.camera, v.path.relative_to(folder / v.camera).as_posix())) \
                        if v.path.is_relative_to(folder / v.camera) else None
                    if v.path.resolve() in files or (entry is not None and entry["id"] in known):
                        continue  # imported before
                    if entry is not None:
                        ids[v.path], expected[v.path] = entry["id"], entry.get("sha256")
                        lenses[v.path] = entry.get("intrinsics_calibration_id")
                    new.append(v)
                videos = new
                missing = [m for m in missing
                           if entries.get((m.camera, m.file), {}).get("id") not in known
                           and m.path.resolve() not in files]
                if registry is not None:
                    for line in snapshot_warnings(registry, doc.get("cameras") or {}):
                        click.echo(f"WARNING: {line}", err=True)
                for line in capture_json.add_snapshot_cameras(conn, registry, doc, to_registry=to_registry):
                    click.echo(f"Added from {capture_json.FILE_NAME}: {line}", err=True)
            if missing and doc is None and not videos and not existing:
                raise FolderProblem("\n".join(f"{m.camera}: {m.path} is in the manifest but not in the folder"
                                              for m in missing))
            planned = plan_videos(ctx, conn, registry, videos, dict(_pairs(modes, "--mode")),
                                  progress=lambda text: click.echo(text, err=True), lenses=lenses)
            differ = [f"{p.camera_label}: {p.path} has SHA-256 {p.sha256}, {capture_json.FILE_NAME} says "
                      f"{expected[p.path]}" for p in planned if expected.get(p.path) not in (None, p.sha256)]
            if differ:
                raise FolderProblem("\n".join(differ))
        except (FolderProblem, RegistryItemsError) as exc:
            raise click.ClickException(f"{folder} was not registered:\n{exc}") from exc
        for m in missing:
            click.echo(f"WARNING: {m.camera}: {m.path} is missing and is left out", err=True)
        if not existing:
            if number is None:
                number = folder_capture_number(folder)
            if number is None and doc is not None:
                number = doc["capture"].get("number")
            if number is not None and conn.execute(
                    "SELECT 1 FROM captures WHERE session_id = ? AND capture_number = ?",
                    (session_id, number)).fetchone():
                raise click.ClickException(f"The session has a capture number {number} already; pass --number.")
        if label is None:
            label = (doc["capture"].get("label") if doc else None) or name
        _print_planned(planned, obj["json_mode"])
        if dry_run:
            click.echo("Dry run: nothing written.", err=True)
            return
        try:
            capture_id, _ = register_videos(ctx, planned, label=label, capture_number=number,
                                            capture_id=capture_id, existing=existing, ids=ids)
            if doc is not None:
                if merge is None:
                    notes = doc["capture"].get("notes") or ""
                    # A name or comment given on this computer is kept; an empty one is filled.
                    conn.execute("UPDATE captures SET label = COALESCE(NULLIF(label, ''), ?), "
                                 "notes = COALESCE(NULLIF(notes, ''), ?) WHERE id = ?", (label, notes, capture_id))
                else:  # only what was added to the folder after its capture.db was written
                    doc = merge.newer_in(doc)
                events = capture_json.add_events(conn, capture_id, doc)
                plan = capture_json.add_plans(conn, capture_id, doc)
                marks = merge_bookmarks(conn, capture_id, doc.get("bookmarks") or [])
                # After the videos, in the same transaction: a stored result refers to them.
                timing = capture_json.add_timing(conn, capture_id, folder, doc)
                if to_registry:
                    for p in doc.get("plans") or []:
                        copy_plan(p, registry)
            if merge is None:
                capture_db.note_folder(conn, capture_id, folder)
            calibrated = conn.execute("SELECT extrinsic_calibration_id FROM captures WHERE id = ?",
                                      (capture_id,)).fetchone()[0]
            conn.commit()
            if to_registry:
                registry.commit()
            cameras = missing_videos.capture_cameras(conn, capture_id, folder=folder)
            number, = conn.execute("SELECT capture_number FROM captures WHERE id = ?", (capture_id,)).fetchone()
        except (ValueError, sqlite3.Error) as exc:
            conn.rollback()
            raise click.ClickException(f"{folder} was not registered: {exc}") from exc
    finally:
        conn.close()
        if registry is not None:
            registry.close()
    click.echo(f"capture_id: {capture_id}")
    if any(c.state is not missing_videos.CameraState.VIDEO or c.files for c in cameras):
        without = [c.label for c in cameras if c.is_missing]
        click.echo(f"videos of {missing_videos.summary(cameras)}"
                   + (f"; missing: {', '.join(without)}" if without else ""))
        print_missing(cameras, number)
    if doc is not None:
        click.echo(f"{'Already in the session; ' if existing and not (merge and merge.new) else ''}{len(planned)} videos, {events} camera "
                   f"events and {marks[0]} bookmarks added, {marks[1]} bookmarks updated from "
                   f"{capture_json.FILE_NAME}", err=True)
        click.echo(f"plan: {plan['name']} ({plan['id'][:12]})" if plan else "plan: none")
        for line in timing:
            click.echo(line)
    if calibrated:
        return
    click.echo("The capture has no camera calibration yet. If the cameras did not move since a calibration of "
               "the session, give it that one: posetrak --session DB extrinsics use CALIBRATION --capture "
               f"{capture_id} --cameras-not-moved", err=True)


def _print_merge(merge) -> None:
    """Print what a ``capture.db`` brought, the differences and the videos without a file."""
    from posetrak.db.capture_db import ITEMS

    for verb, counts in (("added", merge.added), ("updated", merge.updated)):
        items = [f"{n} {table}" for table, n in counts.items() if table in ITEMS]
        rest = sum(n for table, n in counts.items() if table not in ITEMS)
        items += [f"{rest} other rows"] if rest else []
        click.echo(f"capture.db: {', '.join(items) or 'nothing'} {verb}", err=True)
    if merge.differences:
        click.echo(f"{len(merge.differences)} differences:")
        for d in merge.differences:
            click.echo(f"  {d.text}" + (f" [--use-folder {d.key}]" if d.can_use_folder else ""))
    for line in merge.missing_videos:
        click.echo(f"WARNING: video {line}", err=True)
    if merge.selected_timing:
        click.echo(f"selected timing: {merge.selected_timing[:12]}")


@capture_group.command("export")
@click.option("--capture", required=True, metavar="N", help="Capture number, id or unique id prefix")
@click.option("--folder", default=None, type=click.Path(file_okay=False, path_type=Path),
              help="The capture folder. Default: the one the capture's videos are in.")
@click.pass_obj
def capture_export(obj: dict, capture: str, folder: Path | None) -> None:
    """Export a capture: write everything about it into its folder, to open it in another session.

    Writes FOLDER/capture.db with the capture's trials, persons, props,
    calibrations, timings, detections, edits and tracking runs, and brings
    FOLDER/capture.json and FOLDER/timing/ up to date. Runs that are still
    running are left out. Read it on the other computer with 'capture import'.

    Nothing writes capture.db by itself: this command does, and Export
    capture in the application and on the phone. 'capture show' says when it
    was last done. A capture.db with work that is not in the session yet is
    not replaced: import the folder first. To move a whole session, copy its
    directory instead.
    """
    from posetrak.db import folder_writer

    conn = _open_session_required(obj)
    registry = None
    try:
        capture_id = _resolve(conn, "captures", capture)
        folder = folder or folder_writer.find_folder(conn, capture_id)
        if folder is None:
            raise click.ClickException("The capture's videos are not in a capture folder; pass --folder.")
        if obj.get("registry") and Path(obj["registry"]).is_file():
            registry = _open_registry(obj)
        path = folder_writer.write_folder(conn, capture_id, folder, registry)
    except (ValueError, OSError, sqlite3.Error) as exc:
        raise click.ClickException(f"The capture was not exported: {folder_writer.failure(exc)}") from exc
    finally:
        conn.close()
        if registry is not None:
            registry.close()
    click.echo(f"Wrote {path} ({path.stat().st_size / 1e6:.1f} MB)")


@capture_group.command("set-intrinsics")
@click.argument("capture_id", metavar="CAPTURE")
@click.argument("camera", metavar="CAMERA")
@click.argument("calibration_id", metavar="CALIBRATION")
@click.pass_obj
def capture_set_intrinsics(obj: dict, capture_id: str, camera: str, calibration_id: str) -> None:
    """Set the lens calibration of CAMERA's videos in CAPTURE.

    CAPTURE is its number in the session or its id. CAMERA is a camera label
    or camera_instances.id; CALIBRATION is an
    intrinsics_calibrations.id of the registry. Ids may be unique prefixes.
    """
    registry = _open_registry(obj)
    conn = _open_session_required(obj)
    try:
        capture = _resolve(conn, "captures", capture_id)
        row = conn.execute("SELECT id FROM camera_instances WHERE label = ?", (camera,)).fetchone()
        camera_id = row[0] if row else _resolve(conn, "camera_instances", camera)
        calibration = _resolve(registry, "intrinsics_calibrations", calibration_id)
        try:
            warnings = set_capture_video_intrinsics(conn, registry, capture, camera_id, calibration)
        except ValueError as exc:
            raise click.ClickException(str(exc)) from exc
    finally:
        conn.close()
        registry.close()
    click.echo(f"intrinsics_id: {calibration}")
    for w in warnings:
        click.echo(f"WARNING: {w}", err=True)


@capture_group.command("reassign-camera")
@click.option("--capture", required=True, metavar="N|ID", help="Capture number, id or unique id prefix")
@click.option("--assign", "assignments", multiple=True, required=True, metavar="VIDEO=CAMERA",
              help="Move a video to a camera: capture_videos.id (or prefix) = camera label or "
                   "camera_instances.id (or prefix). Repeat to exchange the cameras of videos.")
@click.option("--camera-mode", "modes", multiple=True, metavar="VIDEO=MODE_ID",
              help="Camera mode of the new camera, for a video moved to a camera of another "
                   "model whose model has several modes")
@click.option("--recompute", is_flag=True,
              help="Allow the change although detection or tracking results exist for the "
                   "capture; they keep the old camera ids and must be recomputed")
@click.pass_obj
def capture_reassign_camera(
    obj: dict, capture: str, assignments: tuple[str, ...], modes: tuple[str, ...], recompute: bool,
) -> None:
    """Change which camera recorded a video, keeping its sync points.

    Fixes a wrong camera label. Never swap file paths between videos instead:
    the sync points belong to the video row and would stay with the wrong file.
    """
    conn = _open_session_required(obj)
    try:
        capture_id = _resolve(conn, "captures", capture)
        video_ids = [r[0] for r in conn.execute("SELECT id FROM capture_videos WHERE shot_id = ?", (capture_id,))]

        def video(prefix: str) -> str:
            hits = [v for v in video_ids if v.startswith(prefix)]
            if len(hits) != 1:
                raise click.ClickException(f"{prefix!r} matches {len(hits)} videos of the capture")
            return hits[0]

        def pairs(values: tuple[str, ...], opt: str) -> dict[str, str]:
            out = {}
            for v in values:
                key, sep, val = v.partition("=")
                if not sep or not key or not val:
                    raise click.UsageError(f"{opt} must be VIDEO=VALUE, got {v!r}")
                out[video(key)] = val
            return out

        mode_by_video = pairs(modes, "--camera-mode")
        todo = []
        for vid, cam in pairs(assignments, "--assign").items():
            row = conn.execute("SELECT id FROM camera_instances WHERE label = ?", (cam,)).fetchone()
            cam_id = row[0] if row else _resolve(conn, "camera_instances", cam)
            todo.append(Assignment(vid, cam_id, mode_by_video.get(vid)))
        try:
            warnings = reassign_cameras(conn, capture_id, todo, confirm_recompute=recompute)
        except CameraReassignError as exc:
            raise click.ClickException(str(exc)) from exc
    finally:
        conn.close()
    click.echo(f"Reassigned {len(todo)} video(s).")
    for w in warnings:
        click.echo(f"WARNING: {w}", err=True)


# ---------------------------------------------------------------------------
# extrinsics group
# ---------------------------------------------------------------------------


@click.group("extrinsics")
def extrinsics_group() -> None:
    """Manage extrinsic calibrations."""


@extrinsics_group.command("import")
@click.option("--session-id", "session", default=None, metavar="UUID",
              help="mocap_sessions.id; only needed when the database has more than one")
@click.option("--calib", required=True, metavar="TOML_PATH")
@click.option("--camera-instance", multiple=True, metavar="SPEC",
              help="cam1=<uuid> pairs or single UUID")
@click.option("--method", default="pose2sim", metavar="S")
@click.option("--capture", "shot", default=None, metavar="UUID",
              help="Capture number, id or unique id prefix to link after import (sets extrinsic_calibration_id)")
@consent_options
@click.pass_obj
def extrinsics_import(
    obj: dict,
    session: str | None,
    calib: str,
    camera_instance: tuple[str, ...],
    method: str,
    shot: str | None,
    **consent: bool,
) -> None:
    """Import extrinsic calibration from a Pose2Sim TOML file."""
    cam_inst = _parse_camera_instances(camera_instance)
    if cam_inst is None:
        raise click.UsageError("At least one --camera-instance is required.")

    registry = _open_registry(obj)
    conn = _open_session_required(obj)
    try:
        # Resolved first, so that a mistyped capture stores nothing.
        shot_id = _resolve(conn, "captures", shot) if shot else None
        session_id = _session_row_id(conn, session)
        try:
            result = import_extrinsics(
                conn,
                session_id,
                Path(calib),
                cam_inst,
                registry=registry,
                method=method or "pose2sim",
            )
        except Exception as exc:  # noqa: BLE001
            raise click.ClickException(f"Error importing extrinsics: {exc}") from exc

        click.echo(f"extrinsic_calibration_id: {result.extrinsic_calibration_id}")
        for cam_key, iid in result.camera_instance_ids.items():
            click.echo(f"  {cam_key}  instance={iid}")
        if result.skipped:
            click.echo(f"  skipped: {', '.join(sorted(result.skipped))}")
        if shot_id:
            give_capture(conn, shot_id, result.extrinsic_calibration_id, stored=True, **consent)
            click.echo(f"linked to capture {shot_id}")
    finally:
        conn.close()
        registry.close()


@extrinsics_group.command("list")
@click.option("--session-id", "session", default=None, metavar="UUID",
              help="Filter by mocap_sessions.id")
@click.pass_obj
def extrinsics_list(obj: dict, session: str | None) -> None:
    """List extrinsic calibrations in a session database."""
    conn = _open_session_required(obj)
    try:
        q = ("SELECT e.id, e.session_id, e.calibrated_at, e.method, "
             "COALESCE(e.source_start_s, w.start_s), COALESCE(e.source_end_s, w.end_s), "
             "w.extrinsic_calibration_id, e.name, e.source_capture_label FROM extrinsic_calibrations e "
             "LEFT JOIN wand_extrinsic_candidates w ON w.extrinsic_calibration_id=e.id")
        params: list = []
        if session:
            q += " WHERE session_id = ?"
            params.append(session)
        q += " ORDER BY calibrated_at"
        rows = conn.execute(q, params).fetchall()
    except sqlite3.Error as exc:
        conn.close()
        raise click.ClickException(str(exc)) from exc
    finally:
        conn.close()

    if not rows:
        if not obj["json_mode"]:
            click.echo("(no extrinsic calibrations)")
        return

    print_table(
        [{"id": r[0], "session_id": r[1], "calibrated_at": r[2], "method": r[3] or "",
          "solve_range": (f"[{r[4]:g}, {r[5]:g}) s" if r[4] is not None
                          else "whole take" if r[6] is not None else ""),
          "start_s": r[4], "end_s": r[5],
          "name": calibration_name(r[3], r[2], r[7]), "calculated_from": r[8] or ""} for r in rows],
        columns=["id", "session_id", "name", "method", "calculated_from", "solve_range"],
        json_mode=obj["json_mode"],
    )


# ---------------------------------------------------------------------------
# sync group
# ---------------------------------------------------------------------------


@click.group("sync")
def sync_group() -> None:
    """Synchronise cameras: analyse, select and inspect the timing of captures."""


@sync_group.command("list")
@click.option("--capture", "shot", default=None, metavar="UUID",
              help="Only this capture (number, id or unique id prefix)")
@click.pass_obj
def sync_list(obj: dict, shot: str | None) -> None:
    """List sync configs in a session database."""
    conn = _open_session_required(obj)
    try:
        q = "SELECT id, shot_id, name FROM sync_configs"
        params: list = []
        if shot:
            q += " WHERE shot_id = ?"
            params.append(_resolve(conn, "captures", shot))
        rows = conn.execute(q, params).fetchall()
    except sqlite3.Error as exc:
        conn.close()
        raise click.ClickException(str(exc)) from exc
    finally:
        conn.close()

    if not rows:
        if not obj["json_mode"]:
            click.echo("(no sync configs)")
        return

    print_table(
        [{"id": r[0], "shot_id": r[1], "name": r[2]} for r in rows],
        columns=["id", "shot_id", "name"],
        json_mode=obj["json_mode"],
    )


@sync_group.command("rename")
@click.argument("config")
@click.argument("name")
@click.pass_obj
def sync_rename(obj: dict, config: str, name: str) -> None:
    """Give sync config CONFIG (id, name or id prefix) the name NAME; an empty NAME clears it."""
    from posetrak.db.run_names import rename

    conn = _open_session_required(obj)
    try:
        rename(conn, "sync_configs", resolve_id_prefix(conn, "sync_configs", config), name)
    except ValueError as exc:
        raise click.ClickException(str(exc)) from exc
    finally:
        conn.close()
