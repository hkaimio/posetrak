# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Explicit offline wand workflows; decoder imports stay behind analyze."""

from dataclasses import asdict
from functools import wraps
import json
import sqlite3
from pathlib import Path
import click
from posetrak.analysis import wand_demonstrator as service
from posetrak.analysis.wand_first_pass import first_pass_dir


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


@click.group("wand")
def wand_group():
    """Analyze and explicitly select observed-only wand timing on scratch sessions."""


@wand_group.command("scratch-copy")
@click.option(
    "--source",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    required=True,
)
@click.option(
    "--database", type=click.Path(dir_okay=False, path_type=Path), required=True
)
@guarded
def scratch_copy(source, database):
    """Read-only SQLite backup with an explicit scratch-provenance sidecar."""
    click.echo(json.dumps(service.copy_session(source, database)))


def database_options(function):
    function = click.option(
        "--allow-live",
        is_flag=True,
        help="Explicitly authorize writes to an unmarked existing session.",
    )(function)
    return click.option(
        "--database",
        type=click.Path(exists=True, dir_okay=False, path_type=Path),
        required=True,
    )(function)


@wand_group.command("analyze")
@database_options
@click.option("--capture-id", required=True, help="Capture number, id or unique id prefix.")
@click.option("--output", type=click.Path(path_type=Path),
              help="New analysis directory. Default: <session>.wand-analyses/<time> beside the session.")
@click.option("--bundle", type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.option("--request", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("--sources", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("--target", type=click.Path(exists=True, dir_okay=False, path_type=Path),
              help="Without --request: the wand target file (default: chosen from the tags seen in "
                   "the capture, a stored beacon target or the bundled T-wand target).")
@click.option("--check-windows", type=click.IntRange(1), default=None,
              help="Without --request: held-out check windows per camera (default: automatic).")
@click.option("--workers", type=click.IntRange(1, 4), default=3, show_default=True)
@click.option("--resource-cap", type=click.IntRange(1, 24))
@click.option("--cache", type=click.Path(path_type=Path))
@click.pass_context
@guarded
def analyze(
    ctx,
    database,
    allow_live,
    capture_id,
    output,
    bundle,
    request,
    sources,
    target,
    check_windows,
    workers,
    resource_cap,
    cache,
):
    """Run native decode, numerical validation, qualification and idempotent storage.

    With neither --bundle nor --request and --sources, the capture's videos are
    analyzed as the "Create wand sync" dialog does by default: every video with
    a camera mode, lens and file, automatic check windows, and without --target
    the target chosen from the tags seen in the capture: a beacon target stored
    with the session (wand beacon survey) whose tags are seen, else the bundled
    T-wand target. A video without a recorded file hash is hashed first.
    Use --bundle to reuse retained numeric artifacts instead of decoding videos.
    Analysis never selects. Progress is JSONL on stderr; final output follows --json.
    """
    if (target or check_windows) and (bundle or request or sources):
        raise click.UsageError("--target and --check-windows replace --request/--sources and --bundle")
    request = service.read_request(request) if request else None
    sources = service.read_json(sources) if sources else None
    output = output or service.default_output(database)
    with service.connect(database, allow_live=allow_live) as conn:
        from posetrak.db.db import resolve_id_prefix

        capture_id = resolve_id_prefix(conn, "captures", capture_id)
        if bundle is None and request is None and sources is None:
            if target is None:
                from posetrak.analysis.wand_targets import choose_for_capture
                from posetrak.db.wand_analysis import list_wand_videos

                choice = choose_for_capture(database, list_wand_videos(conn, capture_id))
                target = choice.path
                click.echo(f"Target chosen from the capture's tags: {choice.reason} ({target})",
                           err=True)
            static = service.is_static(service.read_target(target)[0])
            _prepare_videos(conn, database, capture_id, static)
            request, sources = service.default_inputs(
                conn, capture_id, target_path=target, validation_windows=check_windows)
            click.echo(f"Analyzing {len(sources)} video(s), {request['options']['validation_windows']} "
                       f"check windows per camera, into {output}", err=True)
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
        )
    click.echo(
        json.dumps(result)
        if ctx.obj.get("json_mode")
        else service.render_summary(result)
    )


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
    from posetrak.sync.qualification_text import state_word

    return (f"  {timing.config_id[:8]}  {timing.name or 'unnamed'}: {state_word(timing.status)}"
            + (", selected" if timing.selected else "")
            + (" (analysed on the capture computer)" if timing.carried else "")
            + (f"; {timing.reasons[0]}" if timing.status == "unreadable" else ""))


@wand_group.command("select")
@database_options
@click.option("--capture", "--capture-id", "capture_id", required=True, metavar="N|ID",
              help="The capture: its number in the session, its id or a unique prefix of the id.")
@click.option("--config-id", help="Which stored timing, when the capture has several (id, name or id prefix).")
@click.option("--bundle", type=click.Path(exists=True, file_okay=False, path_type=Path),
              help="The timing's analysis bundle (default: the folder recorded when it was stored).")
@click.option("--accept-unknown-uncertainty", is_flag=True,
              help='For "Ready, see notes": accept that the uncertainty of its times is unknown.')
@click.option("--accept-excluded-intervals", is_flag=True,
              help='For "Ready, see notes": accept that its excluded frames have no timing.')
@guarded
def select(
    database,
    allow_live,
    capture_id,
    config_id,
    bundle,
    accept_unknown_uncertainty,
    accept_excluded_intervals,
):
    """Check a stored timing again and make it the capture's selected timing.

    A capture's only stored timing needs no --config-id; several are listed. A Ready
    result needs no acknowledgement. "Ready, see notes" needs both --accept options: it
    may time a camera only coarsely and leaves some frames without timing. "Needs a
    look" cannot be selected.
    """
    from posetrak.db.db import resolve_id_prefix
    from posetrak.db.wand_analysis import stored_timings
    from posetrak.sync.qualification_text import state_word

    with service.connect(database, allow_live=allow_live) as conn:
        capture_id = resolve_id_prefix(conn, "captures", capture_id)
        stored = {t.config_id: t for t in stored_timings(conn, capture_id)}
        if config_id is not None:
            config_id = resolve_id_prefix(conn, "sync_configs", config_id)
        elif len(stored) == 1:
            config_id = next(iter(stored))
        elif stored:
            raise ValueError("The capture has several stored timings; choose one with --config-id:\n"
                             + "\n".join(_timing_line(t) for t in stored.values()))
        else:
            raise ValueError("The capture has no stored timing; make one with: posetrak wand analyze")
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


@wand_group.command("summary")
@click.option(
    "--database",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    required=True,
)
@click.option("--config-id", help="Report this stored timing in full.")
@click.option("--capture", "--capture-id", "capture_id", metavar="N|ID",
              help="List the stored timings of a capture (its number or id) and its ingestion analysis.")
@click.option("--state-root", type=click.Path(path_type=Path),
              help="The capture daemon's wand_output_dir, when it is not beside the session.")
@click.pass_context
@guarded
def summary(ctx, database, config_id, capture_id, state_root):
    """Read stored timing coverage without decoding or writing to the database."""
    if (config_id is None) == (capture_id is None):
        raise ValueError("Choose either --config-id or --capture-id")
    with service.connect(database, readonly=True) as conn:
        if capture_id is not None:
            from pipeline.capture.wand_ingestion import (
                default_root, read_state, state_path, timing_view, view_line,
            )
            from posetrak.db.db import resolve_id_prefix
            from posetrak.db.wand_analysis import stored_timings

            capture_id = resolve_id_prefix(conn, "captures", capture_id)
            stored = stored_timings(conn, capture_id)
            state = read_state(database, capture_id, state_root)
            analysed_here = state_path(state_root or default_root(database), capture_id).exists()
            if stored and not analysed_here:
                # Imported, or analysed without the daemon: the session's results are all there is to say.
                current = next((t for t in stored if t.selected), stored[-1])
                state = dict(capture_id=capture_id, state="stored", reason=None,
                             config_id=current.config_id, outcome=current.status)
            if ctx.obj.get("json_mode"):
                click.echo(json.dumps(dict(state, timings=[asdict(t) for t in stored])))
                return
            click.echo(f"Capture {capture_id}: {len(stored)} stored timing{'' if len(stored) == 1 else 's'}")
            for timing in stored:
                click.echo(_timing_line(timing))
            if analysed_here or not stored:
                view = timing_view(state)
                click.echo(f"Ingestion analysis: {view_line(view)}")
                for camera in view["cameras"]:
                    if camera["reason"] and view["reason"] is None:  # else the reason names them already
                        click.echo(f"  {camera['camera']}: {camera['state']}, {camera['reason']}")
            return
        result = service.summary(conn, config_id)
    click.echo(
        json.dumps(result)
        if ctx.obj.get("json_mode")
        else service.render_summary(result)
    )

@wand_group.command("refine")
@database_options
@click.option("--trial")
@click.option("--capture-id", help="Capture number, id or unique id prefix.")
@click.option("--start", type=float)
@click.option("--end", type=float)
@click.option("--parent", required=True)
@click.option("--request", type=click.Path(exists=True, dir_okay=False, path_type=Path), required=True)
@click.option("--sources", type=click.Path(exists=True, dir_okay=False, path_type=Path), required=True)
@click.option("--output", type=click.Path(path_type=Path), required=True)
@click.option("--workers", type=click.IntRange(1, 4), default=4, show_default=True)
@click.option("--resource-cap", type=click.IntRange(1, 24), default=24, show_default=True)
@click.option("--set-effective", is_flag=True)
@guarded
def refine(database, allow_live, trial, capture_id, start, end, parent, request,
           sources, output, workers, resource_cap, set_effective):
    """Store a trial-range wand refinement against the selected capture clock."""
    from posetrak.analysis.wand_refinement import refine as run_refinement
    from posetrak.db.db import resolve_id_prefix

    request_doc = service.read_request(request)
    with service.connect(database, allow_live=allow_live) as conn:
        parent_id = resolve_id_prefix(conn, "sync_configs", parent)
        if trial is not None:
            if any(v is not None for v in (capture_id, start, end)):
                raise ValueError("Use either --trial or --capture-id with --start and --end")
            trial = resolve_id_prefix(conn, "trials", trial)
            capture_id, start, end = conn.execute(
                "SELECT capture_id,time_start_s,time_end_s FROM trials WHERE id=?", (trial,)
            ).fetchone()
        elif capture_id is None or start is None or end is None:
            raise ValueError("Refinement requires --trial or --capture-id with --start and --end")
        else:
            capture_id = resolve_id_prefix(conn, "captures", capture_id)
        result = run_refinement(
            conn, capture_id, parent_id, start, end, request=request_doc,
            sources=service.read_json(sources), output=output, workers=workers,
            resource_cap=resource_cap, trial_id=trial, set_effective=set_effective,
            progress=lambda e: click.echo(json.dumps(e), err=True),
            first_pass_dir=first_pass_dir(database),
        )
    click.echo(json.dumps(result))


@wand_group.group("readout")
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
@click.option("--database", type=click.Path(exists=True, dir_okay=False, path_type=Path), required=True)
@click.option("--config-id", help="Also show the readouts this wand analysis fitted, per mode.")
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
@database_options
@click.option("--mode", "mode_id", required=True, help="camera_modes.id or a unique prefix.")
@click.option("--ms", "readout_ms", type=float, required=True, help="Effective readout in milliseconds.")
@click.pass_context
@guarded
def readout_set(ctx, database, allow_live, mode_id, readout_ms):
    """Enter a camera mode's readout by hand, such as a bench measurement."""
    from posetrak.db.db import resolve_id_prefix
    from posetrak.db.mode_readouts import USER

    with service.connect(database, allow_live=allow_live) as conn:
        mode_id = resolve_id_prefix(conn, "camera_modes", mode_id)
        click.echo(_store_readout(ctx, conn, mode_id, readout_ms, USER, None))


@readout_group.command("keep")
@database_options
@click.option("--config-id", required=True, help="A wand analysis of a moving, lit wand.")
@click.pass_context
@guarded
def readout_keep(ctx, database, allow_live, config_id):
    """Keep the readouts a moving-wand analysis fitted, for each mode whose fit is confident.

    A mode's fit is kept when its cameras reached a fine clock, their fits lie inside the
    decoder's range and agree within 2 ms; the median is kept. Do not keep an analysis of
    a static target.
    """
    from posetrak.db.db import resolve_id_prefix
    from posetrak.db.mode_readouts import WAND_ANALYSIS, fitted_readouts

    with service.connect(database, allow_live=allow_live) as conn:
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


@wand_group.group("beacon")
def beacon_group():
    """Static timing beacons: boards of LED banks that stay still for the whole take."""


def _bank_option(value):
    """BANK=TAG -> (bank id, tag id)."""
    try:
        bank, tag = (int(part) for part in value.split("="))
    except ValueError:
        raise click.BadParameter(f"{value!r}: give BANK=TAG, such as 1=58") from None
    return bank, tag


@beacon_group.command("survey")
@click.option("--database", type=click.Path(exists=True, dir_okay=False, path_type=Path), required=True)
@click.option("--capture-id", required=True, help="Capture number, id or unique id prefix.")
@click.option("--start", type=float, required=True,
              help="Start of the still moment, seconds from the start of each video.")
@click.option("--end", type=float, required=True, help="Its end; 1-2 s is enough.")
@click.option("--bank", "banks", multiple=True, required=True,
              help="BANK=TAG: the firmware's bank number and the ArUco tag it is bound to; once per bank.")
@click.option("--tag-size", type=float, required=True, help="Side of the beacon tags, metres.")
@click.option("--reverse", "reversed_banks", type=int, multiple=True,
              help="A bank whose LED 0 is on its tag's right (seen face on); once per bank.")
@click.option("--body", type=click.Path(exists=True, dir_okay=False, path_type=Path),
              help="The marker body resting in view (default: the bundled T-wand body).")
@click.option("--id", "target_id", help="The target's identity (default: beacon-<tags>-<time>).")
@click.option("--output", type=click.Path(dir_okay=False, path_type=Path),
              help="Target file (default: stored with the session, where wand analyze finds it).")
@click.pass_context
@guarded
def beacon_survey(ctx, database, capture_id, start, end, banks, tag_size, reversed_banks, body,
                  target_id, output):
    """Survey a static beacon from a moment in which a known marker body rests in view.

    The cameras and the beacon tags are solved from the median ArUco corners of the
    moment, and each bank's LEDs triangulated from a max-minus-min image of it. Writes
    a static target file with a report; refuses when a bank is found by fewer than two
    cameras or its LEDs disagree by more than a quarter of the LED pitch.
    """
    import datetime

    import numpy as np
    import yaml

    from posetrak.analysis import beacon_survey as bs
    from posetrak.analysis.wand_targets import store_target
    from posetrak.data.wand import BODY_PATH
    from posetrak.db.db import resolve_id_prefix
    from posetrak.db.wand_analysis import list_wand_videos

    if not 0 <= start < end:
        raise click.BadParameter("give 0 <= --start < --end")
    pairs = [_bank_option(b) for b in banks]
    banks = dict(pairs)
    if len(banks) != len(pairs) or len(set(banks.values())) != len(pairs):
        raise click.BadParameter("each bank once, each with its own tag")
    doc = yaml.safe_load((body or BODY_PATH).read_text(encoding="utf-8"))
    markers = {int(m["id"]): np.array(m["corners"], float) for m in doc["markers"]}
    dictionary = doc["markers"][0].get("dictionary", "DICT_4X4_1000")
    with service.connect(database, readonly=True) as conn:
        capture_id = resolve_id_prefix(conn, "captures", capture_id)
        labels = dict(conn.execute("SELECT id, label FROM camera_instances"))
        videos = list_wand_videos(conn, capture_id)
    views = []
    for video in videos:
        name = labels.get(video.camera_id, video.camera_id)
        if video.camera_model is None or not Path(video.path).is_file():
            click.echo(f"Skipping {name}: intrinsics or file missing", err=True)
            continue
        click.echo(f"Reading {name}: {Path(video.path).name}", err=True)
        offset = video.first_frame / video.fps if video.fps else 0.0
        corners, lit, frames = bs.read_still(video.path, start + offset, end + offset, dictionary)
        model = video.camera_model
        views.append(bs.StillView(name, np.array(model["K"], float), np.array(model["distortion"], float),
                                  corners, lit, frames))
    tags = sorted(banks.values())
    target_id = target_id or (f"beacon-{'-'.join(map(str, tags))}-"
                              f"{datetime.datetime.now():%Y%m%d-%H%M%S}")
    provenance = (f"Static beacon surveyed by posetrak wand beacon survey from capture {capture_id}, "
                  f"{start:g}-{end:g} s, resting marker body {doc.get('name', 'unknown')}; "
                  f"tags {tag_size:g} m; LEDs triangulated from max-minus-min centres")
    target, report = bs.survey(views, markers, banks, tag_size, dictionary=dictionary,
                               reversed_banks=set(reversed_banks), target_id=target_id,
                               provenance=provenance)
    click.echo(json.dumps(report) if ctx.obj.get("json_mode") else bs.render_report(report))
    if target is None:
        raise click.ClickException("Survey refused; no target written")
    target["provenance"] += "; bank cameras: " + "; ".join(
        f"{b['bank']}: {', '.join(b['cameras'])}" for b in report["banks"])
    if output is None:
        output = store_target(database, target)
    else:
        if output.exists():
            raise click.ClickException(f"{output} exists")
        output.write_text(json.dumps(target, indent=1) + "\n", encoding="utf-8")
    output.with_suffix(".survey-report.json").write_text(json.dumps(report, indent=1) + "\n",
                                                         encoding="utf-8")
    click.echo(f"Target {target_id} written to {output}")


@beacon_group.command("walkaround")
@click.option("--database", type=click.Path(exists=True, dir_okay=False, path_type=Path), required=True,
              help="The session the target is stored with; its intrinsics are searched first.")
@click.option("--video", type=click.Path(exists=True, dir_okay=False, path_type=Path), required=True,
              help="One camera walked slowly around the beacon, all its LEDs lit.")
@click.option("--intrinsics", required=True, metavar="ID",
              help="Intrinsics calibration of that camera in the mode that filmed the video (an id from "
                   "`posetrak calib list`, a unique prefix is enough); the session's, else the registry's.")
@click.option("--bank", "banks", multiple=True, required=True,
              help="BANK=TAG: the firmware's bank number and the ArUco tag it is bound to; once per bank.")
@click.option("--tag-size", type=float, required=True, help="Side of the beacon tags, metres.")
@click.option("--reverse", "reversed_banks", type=int, multiple=True,
              help="A bank whose LED 0 is on its tag's right (seen face on); once per bank.")
@click.option("--anchor-markers", default="", metavar="ID[:SIZE],...",
              help="Still ArUco markers near the beacon, not part of it, that link tags no frame sees "
                   "together (faces back to back); size in metres, default the tag size.")
@click.option("--dictionary", default="DICT_4X4_1000", show_default=True, help="ArUco dictionary of the tags.")
@click.option("--stride", type=int, default=5, show_default=True, help="Use every Nth frame.")
@click.option("--first-frame", type=int, default=0, help="First frame to use.")
@click.option("--last-frame", type=int, default=None, help="Frame to stop before (default: the end).")
@click.option("--max-blur-px", type=float, default=4.0, show_default=True,
              help="Skip frames whose tag edges are wider than this many pixels (about 3 when sharp in 4K).")
@click.option("--workers", type=int, default=None,
              help="Processes that read the video, each a part of it (default: one per core, at most 8).")
@click.option("--id", "target_id", help="The target's identity (default: beacon-<tags>-<time>).")
@click.option("--output", type=click.Path(dir_okay=False, path_type=Path),
              help="Target file (default: stored with the session, where wand analyze finds it).")
@click.pass_context
@guarded
def beacon_walkaround(ctx, database, video, intrinsics, banks, tag_size, reversed_banks, anchor_markers,
                      dictionary, stride, first_frame, last_frame, max_blur_px, workers, target_id, output):
    """Survey a static beacon from one camera walked around it with all LEDs lit.

    The camera pose of every sharp frame and the beacon tags' poses are fitted together to the
    tag corners, in the frame of the tag of the lowest bank number; each LED is triangulated
    over the frames that found its bank. Writes the same static target as `beacon survey`,
    with a report; refuses when a bank is seen in too few frames or directions, or its LEDs
    disagree by more than a quarter of the LED pitch.
    """
    import datetime

    from posetrak.analysis import beacon_survey as bs
    from posetrak.analysis.wand_targets import store_target
    from posetrak.calibration.video_marker_body import parse_marker_sizes
    from posetrak.cli.marker_body import _find_intrinsics

    if stride < 1:
        raise click.BadParameter("give --stride 1 or more")
    if workers is not None and workers < 1:
        raise click.BadParameter("give --workers 1 or more")
    pairs = [_bank_option(b) for b in banks]
    banks = dict(pairs)
    if len(banks) != len(pairs) or len(set(banks.values())) != len(pairs):
        raise click.BadParameter("each bank once, each with its own tag")
    try:
        anchors = {int(k): v for k, v in
                   parse_marker_sizes(anchor_markers, tag_size, "--anchor-markers").items()}
    except ValueError as error:
        raise click.BadParameter(str(error)) from None
    calibration = _find_intrinsics(ctx.obj, str(database), intrinsics)
    log = (lambda message: click.echo(message, err=True))
    walk = bs.read_walkaround(video, calibration.state, banks, set(banks.values()) | set(anchors),
                              dictionary, stride=stride, first_frame=first_frame, last_frame=last_frame,
                              max_blur_px=max_blur_px, workers=workers, log=log,
                              image_size=None if None in (calibration.image_width, calibration.image_height)
                              else (calibration.image_width, calibration.image_height))
    tags = sorted(banks.values())
    target_id = target_id or (f"beacon-{'-'.join(map(str, tags))}-"
                              f"{datetime.datetime.now():%Y%m%d-%H%M%S}")
    provenance = (f"Static beacon surveyed by posetrak wand beacon walkaround from {video.name}, "
                  f"intrinsics {calibration.calibration_id}; tags {tag_size:g} m; frame of tag "
                  f"{banks[min(banks)]}; LEDs triangulated over the camera track")
    target, report = bs.survey_walkaround(
        walk, calibration.state.K, banks, tag_size, dictionary=dictionary, anchors=anchors,
        reversed_banks=set(reversed_banks), target_id=target_id, provenance=provenance, log=log)
    click.echo(json.dumps(report) if ctx.obj.get("json_mode") else bs.render_walkaround_report(report))
    if target is None:
        raise click.ClickException("Survey refused; no target written")
    if output is None:
        output = store_target(database, target)
    else:
        if output.exists():
            raise click.ClickException(f"{output} exists")
        output.write_text(json.dumps(target, indent=1) + "\n", encoding="utf-8")
    output.with_suffix(".survey-report.json").write_text(json.dumps(report, indent=1) + "\n",
                                                         encoding="utf-8")
    click.echo(f"Target {target_id} written to {output}")
