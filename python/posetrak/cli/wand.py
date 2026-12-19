# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Explicit offline wand workflows; decoder imports stay behind analyze."""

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
@click.option("--capture-id", required=True)
@click.option("--output", type=click.Path(path_type=Path),
              help="New analysis directory. Default: <session>.wand-analyses/<time> beside the session.")
@click.option("--bundle", type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.option("--request", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("--sources", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("--target", type=click.Path(exists=True, dir_okay=False, path_type=Path),
              help="Without --request: the wand target file (default: the bundled T-wand target).")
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
    a camera mode, lens and file, the bundled wand target, automatic check
    windows. A video without a recorded file hash is hashed first.
    Use --bundle to reuse retained numeric artifacts instead of decoding videos.
    Analysis never selects. Progress is JSONL on stderr; final output follows --json.
    """
    if (target or check_windows) and (bundle or request or sources):
        raise click.UsageError("--target and --check-windows replace --request/--sources and --bundle")
    request = service.read_request(request) if request else None
    sources = service.read_json(sources) if sources else None
    output = output or service.default_output(database)
    with service.connect(database, allow_live=allow_live) as conn:
        if bundle is None and request is None and sources is None:
            from posetrak.data.wand import TARGET_PATH

            static = service.is_static(service.read_target(target or TARGET_PATH)[0])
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


@wand_group.command("select")
@database_options
@click.option("--capture-id", required=True)
@click.option("--config-id", required=True)
@click.option(
    "--bundle",
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    required=True,
)
@click.option("--accept-unknown-uncertainty", is_flag=True)
@click.option("--accept-excluded-intervals", is_flag=True)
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
    """Revalidate and select explicitly; partial results require both acknowledgements."""
    with service.connect(database, allow_live=allow_live) as conn:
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
@click.option("--config-id")
@click.option("--capture-id")
@click.option("--state-root", type=click.Path(path_type=Path))
@click.pass_context
@guarded
def summary(ctx, database, config_id, capture_id, state_root):
    """Read stored timing coverage without decoding or writing to the database."""
    if (config_id is None) == (capture_id is None):
        raise ValueError("Choose either --config-id or --capture-id")
    with service.connect(database, readonly=True) as conn:
        if capture_id is not None:
            if (
                conn.execute(
                    "SELECT 1 FROM captures WHERE id=?", (capture_id,)
                ).fetchone()
                is None
            ):
                raise ValueError("Unknown capture")
            from pipeline.capture.wand_ingestion import read_state

            state = read_state(database, capture_id, state_root)
            click.echo(
                json.dumps(state)
                if ctx.obj.get("json_mode")
                else f"Capture {capture_id}: {state['state']}; {state.get('reason') or state.get('outcome', '')}"
            )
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
@click.option("--capture-id")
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
    from posetrak.db.mode_readouts import set_mode_readout

    value = set_mode_readout(conn, mode_id, readout_ms, source, sync_config_id)
    conn.commit()
    places = "session"
    registry = _registry(ctx)
    if registry is not None:
        with registry:
            if registry.execute("SELECT 1 FROM camera_modes WHERE id = ?", (mode_id,)).fetchone():
                set_mode_readout(registry, mode_id, readout_ms, source, sync_config_id)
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
