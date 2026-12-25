# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Timing commands of the sync group: analysis, selection, refinement, readouts.

Decoder imports stay behind analyze.
"""

from dataclasses import asdict
from functools import wraps
import json
import sqlite3
from pathlib import Path
import click
from posetrak.analysis import wand_demonstrator as service
from posetrak.analysis.wand_first_pass import first_pass_dir
from posetrak.cli._camera import resolve_camera_instance
from posetrak.cli.session import sync_group

NO_BEACON = ("Nothing says which beacon this capture was recorded with, so the T-wand was looked for. If it was a "
             "beacon, name its survey with --target FILE.")


def guarded(function):
    @wraps(function)
    def invoke(*args, **kwargs):
        try:
            return function(*args, **kwargs)
        except service.StaleInputs as error:
            click.echo("Stale inputs: " + str(error), err=True)
            raise click.exceptions.Exit(3)
        except (KeyboardInterrupt, InterruptedError):
            click.echo("Cancelled; no selection changed", err=True)
            raise click.exceptions.Exit(130)
        except (
            ValueError,
            OSError,
            RuntimeError,
            sqlite3.Error,
            KeyError,
            TypeError,
        ) as error:
            click.echo(str(error), err=True)
            raise click.exceptions.Exit(1)

    return invoke


def session_database(function):
    """Give the command the session of the global ``--session`` as its ``database`` argument."""
    @wraps(function)
    def invoke(*args, **kwargs):
        path = click.get_current_context().obj.get("session")
        if not path:
            raise click.UsageError("A session DB path is required. Use --session PATH or set $POSETRAK_SESSION_DB.")
        if not Path(path).is_file():
            raise click.UsageError(f"There is no session DB at {path}.")
        return function(*args, database=Path(path), **kwargs)

    return invoke


@sync_group.command("analyze")
@session_database
@click.option("--capture", "capture_id", required=True, help="Capture number, id or unique id prefix.")
@click.option("--camera", "cameras", multiple=True, metavar="LABEL",
              help="Time this camera and put it together with those timed before; repeat for several "
                   "(default: every camera that is not timed yet).")
@click.option("--output", type=click.Path(path_type=Path),
              help="New analysis directory. Default: <session>.wand-analyses/<time> beside the session.")
@click.option("--bundle", type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.option("--request", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("--sources", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("--target", type=click.Path(exists=True, dir_okay=False, path_type=Path),
              help="Without --request: the wand target file (default: a stored beacon target whose markers are "
                   "seen in the capture, else the one the capture was timed with, else the capture daemon's, "
                   "else the bundled T-wand target).")
@click.option("--check-windows", type=click.IntRange(1), default=None,
              help="Without --request: held-out check windows per camera (default: automatic).")
@click.option("--whole", is_flag=True,
              help="Without --request: read whole videos, of the cameras named with --camera or of all. Takes much "
                   "longer; for a camera whose quick timing failed or needs a look.")
@click.option("--again", is_flag=True,
              help="Without --request: read the cameras named with --camera, or all, although they are timed, "
                   "for example with a newer decoder.")
@click.option("--workers", type=click.IntRange(1, 4), default=3, show_default=True)
@click.option("--resource-cap", type=click.IntRange(1, 24))
@click.option("--cache", type=click.Path(path_type=Path))
@click.pass_context
@guarded
def analyze(
    ctx,
    database,
    capture_id,
    cameras,
    output,
    bundle,
    request,
    sources,
    target,
    check_windows,
    whole,
    again,
    workers,
    resource_cap,
    cache,
):
    """Time the cameras that are not timed yet and store the timing of the capture.

    Each camera is timed once, by itself, and stays as it is; the capture's timing is put
    together from the cameras without reading their videos again. After a stop or a failure the
    same command goes on with the cameras that are missing. A camera that failed or does not
    agree with the others is left out of the timing and named.

    With a target that stays still, such as a beacon, a camera is timed quickly: from a few
    pictures and three short stretches of its video. --whole reads every frame instead. A
    camera read whole before keeps that timing.

    With neither --bundle nor --request and --sources, the capture's videos are
    analyzed as the "Create wand sync" dialog does by default: every video with
    a camera mode, lens and file, automatic check windows, and without --target
    the target chosen from the markers seen in the capture: a beacon target stored
    with the session (beacon calibrate) whose markers are seen, else the target the capture
    was timed with before, else that of the capture daemon that records this session, else the
    bundled T-wand target.
    A video without a recorded file hash is hashed first.
    Use --bundle to reuse retained numeric artifacts instead of decoding videos.
    A capture without a selected timing gets this one if it is Ready, by the capture daemon's
    rule. A timing that was selected automatically is replaced by a better one, and a
    timing you selected is never replaced. Progress is
    JSONL on stderr; final output follows --json.
    """
    if (target or check_windows or cameras or whole or again) and (bundle or request or sources):
        raise click.UsageError("--camera, --target, --check-windows, --whole and --again replace "
                               "--request/--sources and --bundle")
    request = service.read_request(request) if request else None
    sources = service.read_json(sources) if sources else None
    output = output or service.default_output(database)
    reread = kept = frozenset()
    guessed = False  # whether the T-wand is looked for only because no beacon is known
    with service.connect(database) as conn:
        from posetrak.db.db import resolve_id_prefix
        from posetrak.db.wand_analysis import (
            renew_selection, select_ready_timing, selected_wand_config_id, wand_qualification,
        )

        capture_id = resolve_id_prefix(conn, "captures", capture_id)
        if bundle is None and request is None and sources is None:
            if target is None:
                from posetrak.analysis.wand_targets import choose_for_capture
                from posetrak.data.wand import TARGET_PATH
                from posetrak.db.wand_analysis import list_wand_videos, timing_request

                choice = choose_for_capture(database, list_wand_videos(conn, capture_id),
                                            timing_request(conn, capture_id))
                target = choice.path
                guessed = Path(target) == Path(TARGET_PATH)
                click.echo(f"Target: {choice.reason} ({target})", err=True)
            else:
                click.echo(f"Target: given with --target ({target})", err=True)
            static = service.is_static(service.read_target(target)[0])
            _prepare_videos(conn, database, capture_id, static)
            request, sources = service.default_inputs(
                conn, capture_id, target_path=target, validation_windows=check_windows, quick=not whole)
            wanted = {resolve_camera_instance(conn, c): c for c in cameras}
            if cameras:
                sources = _only(conn, capture_id, sources, wanted)
                request["videos"] = [v for v in request["videos"] if v["video_id"] in sources]
                kept = frozenset(k for k, s in sources.items() if s["camera_id"] not in wanted)
            if again:
                reread = frozenset(sources) - kept
            click.echo(f"Timing {len(sources)} camera(s), "
                       + (f"{len(reread)} of them again" if again else "those timed before without reading their videos")
                       + f", into {output}", err=True)
        result = service.analyze(
            conn,
            capture_id,
            output=output,
            bundle=bundle,
            request=request,
            sources=sources,
            workers=workers,
            resource_cap=resource_cap,
            cache=cache,
            progress=lambda e: click.echo(json.dumps(e), err=True),
            first_pass_dir=first_pass_dir(database),
            again=reread,
            keep=kept,
        )
        key = result["sync_config_id"]
        before = selected_wand_config_id(conn, capture_id)
        try:
            if before is None:
                select_ready_timing(conn, capture_id, key, wand_qualification(conn, key).bundle, selected_by="daemon")
            else:
                renew_selection(conn, capture_id, key)
        except (ValueError, OSError, sqlite3.Error) as error:  # the timing is stored all the same
            result["selection_error"] = str(error)
        result["selected_sync_config_id"] = selected_wand_config_id(conn, capture_id)
        result["selected_by_itself"] = result["selected_sync_config_id"] == key != before
        unread = all(v.get("level") == "none" for v in result["cameras"].values())
        result["advice"] = NO_BEACON if guessed and unread else service.summary_advice(conn, result)
    click.echo(
        json.dumps(result)
        if ctx.obj.get("json_mode")
        else service.render_summary(result)
    )


def _only(conn, capture_id, sources, cameras):
    """Keep the sources of *cameras* and of the cameras timed before.

    Args:
        conn: The session.
        capture_id: The capture.
        sources: ``{video id: source}`` of the cameras that can be timed.
        cameras: ``{camera instance id: the name given}``.

    Returns:
        The kept ``{video id: source}``.

    Raises:
        ValueError: If one of *cameras* has no video that can be timed.
    """
    missing = cameras.keys() - {s["camera_id"] for s in sources.values()}
    if missing:
        raise ValueError("No video that can be timed: " + ", ".join(sorted(cameras[c] for c in missing)))
    timed = {row[0] for row in conn.execute(
        "SELECT t.video_id FROM camera_timings t JOIN capture_videos v ON v.id=t.video_id WHERE v.shot_id=?",
        (capture_id,))}
    return {key: s for key, s in sources.items() if s["camera_id"] in cameras or key in timed}


def _camera_lines(conn, capture_id):
    """One dict per camera of the capture: its label and, when it is timed, its newest stored timing."""
    return [dict(camera=label, status=status, mode=mode, created_at=created, timings=count)
            for label, status, mode, created, count in conn.execute(
                "SELECT c.label,t.status,t.mode,MAX(t.created_at),COUNT(t.id) FROM capture_videos v "
                "JOIN camera_instances c ON c.id=v.camera_instance_id LEFT JOIN camera_timings t ON t.video_id=v.id "
                "WHERE v.shot_id=? GROUP BY c.id ORDER BY c.label", (capture_id,))]


def _prepare_videos(conn, database, capture_id, static=False):
    """Hash the capture's videos that have no recorded hash; report those the analysis skips.

    Args:
        conn: The session, open through ``service.connect``.
        database: Its path, for the hash store's own connection.
        capture_id: The capture.
        static: Whether the target is static, so that each camera needs its mode's readout.
    """
    from posetrak.db.video_hashes import store_video_hash, verified_sha256
    from posetrak.db.wand_analysis import list_wand_videos

    for video_id, path in conn.execute(
            "SELECT id, file_path FROM capture_videos WHERE shot_id = ? AND sha256 IS NULL",
            (capture_id,)).fetchall():
        if Path(path).is_file():
            click.echo(f"Hashing {path}", err=True)
            store_video_hash(database, video_id, path, verified_sha256(path))
    for video in list_wand_videos(conn, capture_id):
        if problems := service.source_problems(video, static):
            loud = "WARNING: no timing for this camera. " if static and video.readout is None else ""
            click.echo(f"{loud}Skipping {video.path}: {'; '.join(problems)}", err=True)
        elif static:
            click.echo(f"Static target: {Path(video.path).name} uses readout {video.readout.describe()}",
                       err=True)


def _timing_line(timing):
    """One line on a ``StoredTiming``: id, name, state in words, selected, where it was analysed."""
    return (f"  {timing.config_id[:8]}  {timing.name or 'unnamed'}: {timing.words}"
            + (", selected" if timing.selected else "")
            + (" (analysed on the capture computer)" if timing.carried else "")
            + (f"; {timing.reasons[0]}" if timing.status == "unreadable" else ""))


def _moment(context, parameter, values):
    """The callback of ``--at``: ``FRAME=FRAME`` as two numbers."""
    pairs = [v.split("=") for v in values]
    if any(len(p) != 2 or not all(n.strip().isdecimal() for n in p) for p in pairs):
        raise click.BadParameter("Give two frame numbers, as in 120=95")
    return [(int(a), int(b)) for a, b in pairs]


def _tell_manual(conn, capture_id):
    """Print the capture's timing in use, and its manual syncs and left out cameras."""
    from posetrak.db.capture_status import timing_status
    from posetrak.db.manual_sync import listed

    if words := timing_status(conn, capture_id).words:
        click.echo(f"Timing: {words}")
    for camera in listed(conn, capture_id):
        click.echo(f"  camera {camera.camera}: {camera.words}")


@sync_group.command("link")
@session_database
@click.option("--capture", "capture_id", required=True, metavar="N|ID",
              help="The capture: its number in the session, its id or a unique prefix of the id.")
@click.option("--camera", required=True, metavar="LABEL", help="The camera without timing (label or id).")
@click.option("--with", "other", metavar="LABEL", help="A camera that the beacon or wand timed.")
@click.option("--at", "moments", multiple=True, metavar="FRAME=FRAME", callback=_moment,
              help="The same moment in both videos: frame of --camera = frame of --with, counted from 0. Twice at "
                   "least, near the start and near the end.")
@click.option("--remove", is_flag=True, help="Take the manual sync of --camera away.")
@guarded
def link(database, capture_id, camera, other, moments, remove):
    """Manual sync of one camera that the beacon or wand could not time.

    Find the same moment in that camera and in a timed one, twice, far apart. The clocks of the other
    cameras do not change. How accurate a manual sync is, is not known. When the beacon or wand times
    the camera later, that timing is used instead.
    """
    from posetrak.db import manual_sync
    from posetrak.db.db import resolve_id_prefix

    if remove == bool(other or moments) or not remove and not (other and moments):
        raise click.UsageError("Give --with and --at, or only --remove")
    with service.connect(database) as conn:
        capture_id = resolve_id_prefix(conn, "captures", capture_id)
        camera = resolve_camera_instance(conn, camera)
        if remove:
            manual_sync.remove(conn, capture_id, camera)
        else:
            manual_sync.link(conn, capture_id, camera, resolve_camera_instance(conn, other), moments)
        conn.commit()
        _tell_manual(conn, capture_id)


@sync_group.command("leave-out")
@session_database
@click.option("--capture", "capture_id", required=True, metavar="N|ID",
              help="The capture: its number in the session, its id or a unique prefix of the id.")
@click.option("--camera", required=True, metavar="LABEL", help="The camera that is not to be timed (label or id).")
@click.option("--undo", is_flag=True, help="Take it back; a manual sync the camera had is used again.")
@guarded
def leave_out(database, capture_id, camera, undo):
    """Say that a camera is not to be timed, so that it does not count as missing.

    It is remembered with the capture. Tracking does not use the camera.
    """
    from posetrak.db import manual_sync
    from posetrak.db.db import resolve_id_prefix

    with service.connect(database) as conn:
        capture_id = resolve_id_prefix(conn, "captures", capture_id)
        manual_sync.leave_out(conn, capture_id, resolve_camera_instance(conn, camera), not undo)
        conn.commit()
        _tell_manual(conn, capture_id)


@sync_group.command("select")
@session_database
@click.option("--capture", "capture_id", required=True, metavar="N|ID",
              help="The capture: its number in the session, its id or a unique prefix of the id.")
@click.option("--sync-config", "config_id", help="Which stored timing, when the capture has several (id, name or id prefix).")
@click.option("--bundle", type=click.Path(exists=True, file_okay=False, path_type=Path),
              help="The timing's analysis bundle (default: the folder recorded when it was stored).")
@click.option("--accept-unknown-uncertainty", is_flag=True,
              help='For "Ready, see notes": accept that the uncertainty of its times is unknown.')
@click.option("--accept-excluded-intervals", is_flag=True,
              help='For "Ready, see notes": accept that its excluded frames have no timing.')
@guarded
def select(
    database,
    capture_id,
    config_id,
    bundle,
    accept_unknown_uncertainty,
    accept_excluded_intervals,
):
    """Check a stored timing again and make it the capture's selected timing.

    A capture's only stored timing needs no --sync-config; several are listed. A Ready
    result needs no acknowledgement. "Ready, see notes" needs both --accept options: it
    may time a camera only coarsely and leaves some frames without timing. "Needs a
    look" cannot be selected.
    """
    from posetrak.db.db import resolve_id_prefix
    from posetrak.db.wand_analysis import stored_timings
    from posetrak.sync.qualification_text import state_word

    with service.connect(database) as conn:
        capture_id = resolve_id_prefix(conn, "captures", capture_id)
        stored = {t.config_id: t for t in stored_timings(conn, capture_id)}
        if config_id is not None:
            config_id = resolve_id_prefix(conn, "sync_configs", config_id)
        elif len(stored) == 1:
            config_id = next(iter(stored))
        elif stored:
            raise ValueError("The capture has several stored timings; choose one with --sync-config:\n"
                             + "\n".join(_timing_line(t) for t in stored.values()))
        else:
            raise ValueError("The capture has no stored timing; make one with: posetrak sync analyze")
        timing = stored.get(config_id)
        if timing is not None:
            if timing.status == "partial" and not (accept_unknown_uncertainty and accept_excluded_intervals):
                raise ValueError(
                    f"The timing is \"{state_word('partial')}\" ({', '.join(timing.reasons)}): its uncertainty is "
                    "unknown and some frames have no timing. Select it with --accept-unknown-uncertainty "
                    "--accept-excluded-intervals")
            bundle = bundle or timing.bundle
            if not bundle or not Path(bundle).is_dir():
                raise ValueError(f"The timing's analysis bundle is not at {bundle or 'a recorded place'}; "
                                 "give its folder with --bundle")
        elif bundle is None:
            raise ValueError(f"{config_id} is not a stored wand timing of the capture")
        receipt = service.select(
            conn,
            capture_id,
            config_id,
            bundle,
            accept_unknown_uncertainty=accept_unknown_uncertainty,
            accept_excluded_intervals=accept_excluded_intervals,
        )
    click.echo(json.dumps(receipt))


@sync_group.command("show")
@session_database
@click.option("--sync-config", "config_id", help="Report this stored timing in full.")
@click.option("--capture", "capture_id", metavar="N|ID",
              help="List the stored timings of a capture (its number or id), its cameras and its ingestion analysis.")
@click.option("--state-root", type=click.Path(path_type=Path),
              help="The capture daemon's wand_output_dir, when it is not beside the session.")
@click.pass_context
@guarded
def summary(ctx, database, config_id, capture_id, state_root):
    """Read stored timing coverage without decoding or writing to the database."""
    if (config_id is None) == (capture_id is None):
        raise ValueError("Choose either --sync-config or --capture")
    with service.connect(database, readonly=True) as conn:
        if capture_id is not None:
            from pipeline.capture.wand_ingestion import (
                default_root, read_state, state_path, timing_view, view_line, with_manual,
            )
            from posetrak.analysis.fine_timing import fine_stretches
            from posetrak.db.db import resolve_id_prefix
            from posetrak.db.manual_sync import listed
            from posetrak.db.wand_analysis import stored_timings
            from posetrak.sync.qualification_text import advice

            capture_id = resolve_id_prefix(conn, "captures", capture_id)
            stored = stored_timings(conn, capture_id)
            state = read_state(database, capture_id, state_root)
            analysed_here = state_path(state_root or default_root(database), capture_id).exists()
            if stored and not analysed_here:
                # Imported, or analysed without the daemon: the session's results are all there is to say.
                current = next((t for t in stored if t.selected), stored[-1])
                state = dict(capture_id=capture_id, state="stored", reason=None,
                             config_id=current.config_id, outcome=current.status)
            manual = listed(conn, capture_id)
            if ctx.obj.get("json_mode"):
                click.echo(json.dumps(dict(state, manual_syncs=[dict(asdict(m), words=m.words) for m in manual],
                                           timings=[asdict(t) for t in stored],
                                           camera_timings=_camera_lines(conn, capture_id),
                                           fine_stretches=fine_stretches(conn, capture_id))))
                return
            click.echo(f"Capture {capture_id}: {len(stored)} stored timing{'' if len(stored) == 1 else 's'}")
            for timing in stored:
                click.echo(_timing_line(timing))
            fine = fine_stretches(conn, capture_id)
            words = {m.camera: m.words for m in manual}
            for line in _camera_lines(conn, capture_id):
                state_text = "not timed" if line["status"] is None else (
                    f"timed {'quickly ' if line['mode'] == 'quick' else ''}"
                    f"{line['created_at'][:16].replace('T', ' ')} UTC"
                    + ("" if line["status"] == "fine_decoded" else f", without fine timing ({line['status']})"))
                if line["camera"] in words:
                    state_text += "; " + words[line["camera"]]
                click.echo(f"  camera {line['camera']}: {state_text}")
                for a, b in fine.get(line["camera"], ()):
                    click.echo(f"    fine from {a:.1f} to {b:.1f} s")
            if analysed_here or not stored:
                view = timing_view(with_manual(conn, state))
                if view["advice"] == advice(["retry"], {}):  # it says to run this command
                    view["advice"] = ("Time it here: posetrak --session DB sync analyze --capture "
                                      f"{state.get('number') or capture_id}")
                click.echo(f"Ingestion analysis: {view_line(view)}")
                if view["advice"]:
                    click.echo(f"  What to do: {view['advice']}")
                for camera in view["cameras"]:
                    if camera["reason"] and view["reason"] is None:  # else the reason names them already
                        click.echo(f"  {camera['camera']}: {camera['state']}, {camera['reason']}")
            return
        result = service.summary(conn, config_id)
        result["advice"] = service.summary_advice(conn, result)
    click.echo(
        json.dumps(result)
        if ctx.obj.get("json_mode")
        else service.render_summary(result)
    )

@sync_group.command("refine")
@session_database
@click.option("--trial", help="The trial whose range to time finely (id, name or unique id prefix).")
@click.option("--capture", "capture_id", help="Capture number, id or unique id prefix; with --start and --end.")
@click.option("--start", type=float, help="Start of the range on the capture's timing, seconds.")
@click.option("--end", type=float, help="End of the range, seconds.")
@click.option("--parent", help="Moving wand: the selected timing to refine.")
@click.option("--request", type=click.Path(exists=True, dir_okay=False, path_type=Path),
              help="Moving wand: the decode request.")
@click.option("--sources", type=click.Path(exists=True, dir_okay=False, path_type=Path),
              help="Moving wand: the source file.")
@click.option("--output", type=click.Path(path_type=Path), help="Moving wand: the new analysis directory.")
@click.option("--workers", type=click.IntRange(1, 4), help="Cameras read at once (default: 3; moving wand: 4).")
@click.option("--resource-cap", type=click.IntRange(1, 24), default=24, show_default=True,
              help="Moving wand: threads used at most.")
@click.option("--set-effective", is_flag=True, help="Moving wand: use the result for the trial.")
@click.pass_context
@guarded
def refine(ctx, database, trial, capture_id, start, end, parent, request,
           sources, output, workers, resource_cap, set_effective):
    """Time a range finely, frame by frame, starting from the capture's quick or whole timing.

    With a beacon that stays still give only the range: --trial, or --capture with --start and
    --end. Only the video of the range is read, and of it only what was not read before; after a
    stop the same command goes on. The trial, and all that uses the capture's timing, takes the
    finer times from then on; runs made before keep theirs. A camera that cannot be timed finely
    in the range keeps its quick timing, and its line says why. Progress is JSONL on stderr.

    A wand that was moved is refined with --parent, --request, --sources and --output.
    """
    from posetrak.analysis.wand_refinement import refine as run_refinement
    from posetrak.db.db import resolve_id_prefix

    moving = dict(parent=parent, request=request, sources=sources, output=output)
    if any(moving.values()) and not all(moving.values()):
        raise click.UsageError("A moving wand needs all of --parent, --request, --sources and --output")
    if set_effective and not parent:
        raise click.UsageError("--set-effective is for a moving wand; a trial uses its fine timing by itself")
    request_doc = service.read_request(request) if request else None
    with service.connect(database) as conn:
        parent_id = resolve_id_prefix(conn, "sync_configs", parent) if parent else None
        if trial is not None:
            if any(v is not None for v in (capture_id, start, end)):
                raise ValueError("Use either --trial or --capture with --start and --end")
            trial = resolve_id_prefix(conn, "trials", trial)
            capture_id, start, end = conn.execute(
                "SELECT capture_id,time_start_s,time_end_s FROM trials WHERE id=?", (trial,)
            ).fetchone()
        elif capture_id is None or start is None or end is None:
            raise ValueError("Refinement requires --trial or --capture with --start and --end")
        else:
            capture_id = resolve_id_prefix(conn, "captures", capture_id)
        if parent is None:
            from posetrak.analysis.fine_timing import refine_range
            from posetrak.db.trial_sync import trial_timing

            timing = refine_range(
                conn, capture_id, start, end, config_id=trial_timing(conn, trial) if trial else None,
                workers=workers or 3, progress=lambda e: click.echo(json.dumps(e), err=True))
            if ctx.obj.get("json_mode"):
                click.echo(json.dumps(dict(asdict(timing), words=timing.words)))
                return
            click.echo(f"{timing.words}\nSync configuration: {timing.sync_config_id}")
            for camera in timing.cameras:
                click.echo(f"  camera {camera.camera}: {camera.words}")
            return
        result = run_refinement(
            conn, capture_id, parent_id, start, end, request=request_doc,
            sources=service.read_json(sources), output=output, workers=workers or 4,
            resource_cap=resource_cap, trial_id=trial, set_effective=set_effective,
            progress=lambda e: click.echo(json.dumps(e), err=True),
            first_pass_dir=first_pass_dir(database),
        )
    click.echo(json.dumps(result))


@sync_group.group("readout")
def readout_group():
    """The effective readout of each camera mode, which a static timing target needs.

    A moving wand fits each camera's readout itself. A static target (its file says
    "static": true) covers too few image rows to fit it, so its analysis uses the
    readout stored for the camera's mode and skips a camera whose mode has none.
    set and keep write the session and, when it holds the mode, the registry.
    """


def _registry(ctx):
    """The registry database, or None when its file does not exist."""
    from posetrak.db.db import open_registry

    path = Path((ctx.obj or {}).get("registry") or "")
    return open_registry(path) if path.is_file() else None


def _store_readout(ctx, conn, mode_id, readout_ms, source, sync_config_id):
    """Store a mode's readout in the session and, when it holds the mode, the registry.

    Returns:
        Where it was stored, in words.
    """
    from posetrak.db.db import current_id
    from posetrak.db.mode_readouts import set_mode_readout

    value = set_mode_readout(conn, mode_id, readout_ms, source, sync_config_id)
    conn.commit()
    places = "session"
    registry = _registry(ctx)
    if registry is not None:
        with registry:
            kept_id = current_id(registry, "camera_modes", mode_id)
            if registry.execute("SELECT 1 FROM camera_modes WHERE id = ?", (kept_id,)).fetchone():
                set_mode_readout(registry, kept_id, readout_ms, source, sync_config_id)
                places += " and registry"
        registry.close()
    return f"{mode_id[:8]}: {value.describe()} (stored in the {places})"


def _mode_names(conn):
    """camera_modes.id -> a readable name: the camera model and the mode's name or size."""
    return {
        r[0]: f"{r[1] or ''} {r[2] or ''} {r[3] or f'{r[4]}x{r[5]} {r[6]:g} fps'}".strip()
        for r in conn.execute(
            "SELECT m.id, cm.manufacturer, cm.model_name, m.name, m.width_px, m.height_px, m.nominal_fps "
            "FROM camera_modes m LEFT JOIN camera_models cm ON cm.id = m.camera_model_id")
    }


@readout_group.command("show")
@session_database
@click.option("--sync-config", "config_id", help="Also show the readouts this wand analysis fitted, per mode.")
@guarded
def readout_show(database, config_id):
    """List the session's camera modes with their readouts."""
    from posetrak.db.db import resolve_id_prefix
    from posetrak.db.mode_readouts import fitted_readouts, mode_readout

    with service.connect(database, readonly=True) as conn:
        fitted = {}
        if config_id:
            fitted = fitted_readouts(conn, resolve_id_prefix(conn, "sync_configs", config_id))
        used = {r[0] for r in conn.execute(
            "SELECT DISTINCT camera_mode_id FROM capture_videos WHERE camera_mode_id IS NOT NULL")}
        for mode_id, name in sorted(_mode_names(conn).items(), key=lambda kv: kv[1]):
            if mode_id not in used and mode_id not in fitted:
                continue
            stored = mode_readout(conn, mode_id)
            line = f"{mode_id[:8]}  {name}: {stored.describe() if stored else 'no readout'}"
            if mode_id in fitted:
                value, fits, reason = fitted[mode_id]
                fits_text = ", ".join(f"{v:.2f}" for v in fits) or "none"
                line += (f"; analysis fits {fits_text} ms -> "
                         + (f"keeps {value:.2f} ms" if value is not None else f"nothing to keep: {reason}"))
            click.echo(line)


@readout_group.command("set")
@session_database
@click.option("--mode", "mode_id", required=True, help="camera_modes.id or a unique prefix.")
@click.option("--ms", "readout_ms", type=float, required=True, help="Effective readout in milliseconds.")
@click.pass_context
@guarded
def readout_set(ctx, database, mode_id, readout_ms):
    """Enter a camera mode's readout by hand, such as a bench measurement."""
    from posetrak.db.db import resolve_id_prefix
    from posetrak.db.mode_readouts import USER

    with service.connect(database) as conn:
        mode_id = resolve_id_prefix(conn, "camera_modes", mode_id)
        click.echo(_store_readout(ctx, conn, mode_id, readout_ms, USER, None))


@readout_group.command("keep")
@session_database
@click.option("--sync-config", "config_id", required=True, help="A wand analysis of a moving, lit wand.")
@click.pass_context
@guarded
def readout_keep(ctx, database, config_id):
    """Keep the readouts a moving-wand analysis fitted, for each mode whose fit is confident.

    A mode's fit is kept when its cameras reached a fine clock, their fits lie inside the
    decoder's range and agree within 2 ms; the median is kept. Do not keep an analysis of
    a static target.
    """
    from posetrak.db.db import resolve_id_prefix
    from posetrak.db.mode_readouts import WAND_ANALYSIS, fitted_readouts

    with service.connect(database) as conn:
        config_id = resolve_id_prefix(conn, "sync_configs", config_id)
        kept = 0
        for mode_id, (value, fits, reason) in fitted_readouts(conn, config_id).items():
            if value is None:
                click.echo(f"{mode_id[:8]}: not kept, {reason}")
                continue
            click.echo(_store_readout(ctx, conn, mode_id, value, WAND_ANALYSIS, config_id)
                       + f" from fits {', '.join(f'{v:.2f}' for v in fits)} ms")
            kept += 1
    if not kept:
        raise click.ClickException("No readout kept")
