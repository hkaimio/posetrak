# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Explicit offline wand workflows; decoder imports stay behind analyze."""

from functools import wraps
import json
import sqlite3
from pathlib import Path
import click
from posetrak.analysis import wand_demonstrator as service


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
@click.option("--output", type=click.Path(path_type=Path), required=True)
@click.option("--bundle", type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.option("--request", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("--sources", type=click.Path(exists=True, dir_okay=False, path_type=Path))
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
    workers,
    resource_cap,
    cache,
):
    """Run native decode, numerical validation, qualification and idempotent storage.

    Use --bundle to reuse retained numeric artifacts instead of decoding videos.
    Analysis never selects. Progress is JSONL on stderr; final output follows --json.
    """
    request_path = request
    request = service.read_json(request) if request else None
    if request:
        for video in request["videos"]:
            video["path"] = str((request_path.parent / video["path"]).resolve())
    sources = service.read_json(sources) if sources else None
    with service.connect(database, allow_live=allow_live) as conn:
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
        )
    click.echo(
        json.dumps(result)
        if ctx.obj.get("json_mode")
        else service.render_summary(result)
    )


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

    request_doc = service.read_json(request)
    for video in request_doc["videos"]:
        video["path"] = str((request.parent / video["path"]).resolve())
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
        )
    click.echo(json.dumps(result))
