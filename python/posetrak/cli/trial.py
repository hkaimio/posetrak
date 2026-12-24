# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""trial.py — Trial management, export, and import commands.

Commands
--------
trial list          List trials in the session DB (group with one sub-command).
export OUTPUT.db    Export data from the current session to a new DB.
import SOURCE.db    Import data from an exported DB into the current session.
"""

from __future__ import annotations

import sys
import sqlite3
import tempfile
from pathlib import Path

import click

from posetrak.cli._camera import resolve_camera_instance
from posetrak.cli._output import fail, print_table
from posetrak.db.db import (
    REGISTRY_SCHEMA_VERSION,
    SESSION_SCHEMA_VERSION,
    create_session,
    generate_id,
    get_schema_version,
    open_registry,
    open_session,
    resolve_id_prefix,
)
from posetrak.db.trial_export import (
    AnchorSpec,
    ExportScope,
    export_trials,
    import_trials,
    open_source_readonly,
)
from posetrak.db.video_export import VideoExportError, plan_clip, resolve_sync_config, run_ffmpeg_extract


# ---------------------------------------------------------------------------
# trial list
# ---------------------------------------------------------------------------


@click.group("trial")
def trial_group() -> None:
    """Manage trials."""


@trial_group.group("sync")
def trial_sync_group():
    """Inspect or explicitly change a trial's effective synchronization."""


def _trial_sync_session(ctx, *, readonly=False):
    from posetrak.analysis.wand_demonstrator import connect

    session_path = ctx.obj.get("session")
    if not session_path:
        fail("--session / POSETRAK_SESSION_DB is required for trial sync.")
    return connect(Path(session_path), readonly=readonly)


@trial_sync_group.command("set")
@click.argument("trial")
@click.argument("config")
@click.option("--reason")
@click.pass_context
def cmd_sync_set(ctx, trial, config, reason):
    from posetrak.db.trial_sync import set_trial_effective_config

    try:
        with _trial_sync_session(ctx) as conn:
            trial = resolve_id_prefix(conn, "trials", trial)
            config = resolve_id_prefix(conn, "sync_configs", config)
            entry = set_trial_effective_config(conn, trial, config, reason)
    except (ValueError, OSError, sqlite3.Error) as error:
        fail(str(error))
    click.echo(f"{trial} uses {config} (history {entry})")


@trial_sync_group.command("show")
@click.argument("trial")
@click.pass_context
def cmd_sync_show(ctx, trial):
    from posetrak.db.trial_sync import trial_effective_config

    try:
        with _trial_sync_session(ctx, readonly=True) as conn:
            trial = resolve_id_prefix(conn, "trials", trial)
            config = trial_effective_config(conn, trial)
    except (ValueError, OSError, sqlite3.Error) as error:
        fail(str(error))
    click.echo(config if config else "No effective sync configuration")


@trial_sync_group.command("history")
@click.argument("trial")
@click.pass_context
def cmd_sync_history(ctx, trial):
    from posetrak.db.trial_sync import trial_config_history

    try:
        with _trial_sync_session(ctx, readonly=True) as conn:
            trial = resolve_id_prefix(conn, "trials", trial)
            entries = trial_config_history(conn, trial)
    except (ValueError, OSError, sqlite3.Error) as error:
        fail(str(error))
    for entry, _, config, when, reason in entries:
        click.echo(f"{entry}\t{config}\t{when}\t{reason or ''}")


@trial_group.command("list")
@click.pass_context
def cmd_list(ctx: click.Context) -> None:
    """List trials in the session database.

    Falls back to listing captures when no trials are defined.

    Example:

        posetrak --session session.db trial list
    """
    session_path: str | None = ctx.obj.get("session")
    if session_path is None:
        fail("--session / POSETRAK_SESSION_DB is required for 'trial list'.")

    json_mode: bool = ctx.obj.get("json_mode", False)

    try:
        conn = open_session(Path(session_path))
    except Exception as exc:
        fail(str(exc))

    rows = conn.execute("""
        SELECT
            t.id,
            t.name,
            t.time_start_s,
            t.time_end_s,
            c.label  AS capture_label,
            (SELECT COUNT(*) FROM detection_runs dr WHERE dr.trial_id = t.id)
                AS n_detections,
            (SELECT COUNT(*) FROM tracking_runs WHERE trial_id = t.id)
                AS n_tracking_runs
        FROM trials t
        JOIN captures c ON c.id = t.capture_id
        ORDER BY c.label, t.time_start_s
    """).fetchall()

    if not rows:
        cap_rows = conn.execute("""
            SELECT
                c.id,
                c.label,
                c.capture_number,
                (SELECT COUNT(*) FROM trials      t  WHERE t.capture_id  = c.id) AS n_trials,
                (SELECT COUNT(*) FROM detection_runs dr WHERE dr.shot_id  = c.id) AS n_detections,
                (SELECT COUNT(*) FROM tracking_runs tr
                 JOIN pose_observation_sequences s ON s.id = tr.observation_sequence_id
                 WHERE s.shot_id = c.id) AS n_tracking_runs
            FROM captures c
            ORDER BY c.capture_number
        """).fetchall()

        if not cap_rows:
            click.echo("No captures or trials found.")
            return

        click.echo("No trials defined. Showing captures:\n", err=True)
        print_table(
            [dict(r) for r in cap_rows],
            columns=["id", "label", "capture_number", "n_trials", "n_detections", "n_tracking_runs"],
            json_mode=json_mode,
        )
        return

    print_table(
        [dict(r) for r in rows],
        columns=["id", "name", "capture_label", "time_start_s", "time_end_s", "n_detections", "n_tracking_runs"],
        json_mode=json_mode,
    )


# ---------------------------------------------------------------------------
# trial create
# ---------------------------------------------------------------------------


@trial_group.command("create")
@click.option("--capture", "capture_id", required=True, metavar="ID",
              help="Capture number, id or unique id prefix.")
@click.option("--name", "name", required=True, metavar="NAME",
              help="Trial name.")
@click.option("--start", "time_start_s", type=float, default=None, metavar="S",
              help="Trial start time in seconds.")
@click.option("--end", "time_end_s", type=float, default=None, metavar="S",
              help="Trial end time in seconds.")
@click.pass_context
def cmd_create(
    ctx: click.Context,
    capture_id: str,
    name: str,
    time_start_s: float | None,
    time_end_s: float | None,
) -> None:
    """Create a new trial within a capture.

    Example:

        posetrak --session session.db trial create --capture 13af67f5 --name "Sprint 1" --start 10.0 --end 30.0
    """
    session_path: str | None = ctx.obj.get("session")
    if session_path is None:
        fail("--session / POSETRAK_SESSION_DB is required for 'trial create'.")

    try:
        conn = open_session(Path(session_path))
    except Exception as exc:
        fail(str(exc))

    try:
        capture_id = resolve_id_prefix(conn, "captures", capture_id)
    except ValueError as exc:
        fail(str(exc))

    trial_id = generate_id()
    conn.execute(
        "INSERT INTO trials (id, capture_id, name, time_start_s, time_end_s) "
        "VALUES (?, ?, ?, ?, ?)",
        (trial_id, capture_id, name, time_start_s, time_end_s),
    )
    conn.commit()
    conn.close()

    click.echo(f"trial_id: {trial_id}")


# ---------------------------------------------------------------------------
# trial show
# ---------------------------------------------------------------------------


@trial_group.command("show")
@click.argument("trial_id", metavar="TRIAL_ID")
@click.pass_context
def cmd_show(ctx: click.Context, trial_id: str) -> None:
    """Show details of a trial including its detection runs and tracking runs.

    TRIAL_ID accepts a unique prefix (first 8 characters suffice).

    Example:

        posetrak --session session.db trial show abc12345
    """
    session_path: str | None = ctx.obj.get("session")
    if session_path is None:
        fail("--session / POSETRAK_SESSION_DB is required for 'trial show'.")

    json_mode: bool = ctx.obj.get("json_mode", False)

    try:
        conn = open_session(Path(session_path))
    except Exception as exc:
        fail(str(exc))

    try:
        trial_id = resolve_id_prefix(conn, "trials", trial_id)
    except ValueError as exc:
        fail(str(exc))

    trial = conn.execute(
        "SELECT t.id, t.name, t.time_start_s, t.time_end_s, c.label AS capture_label "
        "FROM trials t JOIN captures c ON c.id = t.capture_id "
        "WHERE t.id = ?",
        (trial_id,),
    ).fetchone()

    if trial is None:
        fail(f"Trial not found: {trial_id}")

    detection_runs = conn.execute(
        "SELECT id, detector_model, pose_model, status, created_at "
        "FROM detection_runs WHERE trial_id = ? ORDER BY created_at",
        (trial_id,),
    ).fetchall()

    tracking_runs = conn.execute(
        "SELECT tr.id, COALESCE(sp.person_name, 'unnamed') AS person_name, "
        "       tr.status, tr.ran_at "
        "FROM tracking_runs tr "
        "LEFT JOIN pose_observation_sequences pos ON pos.id = tr.observation_sequence_id "
        "LEFT JOIN sequence_persons sp ON sp.sequence_id = pos.id "
        "WHERE tr.trial_id = ? "
        "ORDER BY tr.ran_at",
        (trial_id,),
    ).fetchall()

    if json_mode:
        import json
        click.echo(json.dumps({
            "id": trial["id"],
            "name": trial["name"],
            "capture_label": trial["capture_label"],
            "time_start_s": trial["time_start_s"],
            "time_end_s": trial["time_end_s"],
            "detection_runs": [dict(r) for r in detection_runs],
            "tracking_runs": [dict(r) for r in tracking_runs],
        }))
        return

    click.echo(f"Trial:    {trial['name']} ({trial['id'][:8]}…)")
    click.echo(f"Capture:  {trial['capture_label']}")
    start = f"{trial['time_start_s']:.3f} s" if trial["time_start_s"] is not None else "—"
    end = f"{trial['time_end_s']:.3f} s" if trial["time_end_s"] is not None else "—"
    click.echo(f"Range:    {start} -> {end}")
    click.echo()

    if detection_runs:
        click.echo(f"Detection runs ({len(detection_runs)}):")
        print_table(
            [dict(r) for r in detection_runs],
            columns=["id", "detector_model", "pose_model", "status", "created_at"],
            json_mode=False,
        )
    else:
        click.echo("Detection runs: none")

    click.echo()

    if tracking_runs:
        click.echo(f"Tracking runs ({len(tracking_runs)}):")
        print_table(
            [dict(r) for r in tracking_runs],
            columns=["id", "person_name", "status", "ran_at"],
            json_mode=False,
        )
    else:
        click.echo("Tracking runs: none")

    conn.close()


# ---------------------------------------------------------------------------
# trial export-video
# ---------------------------------------------------------------------------


@trial_group.command("export-video")
@click.option("--trial", "trial_id", default=None, metavar="ID",
              help="Trial ID or prefix — uses its recorded time_start_s/time_end_s.")
@click.option("--capture", "capture_id_opt", default=None, metavar="ID",
              help="Capture number, id or unique id prefix. Required with --start/--end instead of --trial.")
@click.option("--start", "start_s", type=float, default=None, metavar="S",
              help="Master-timeline range start, in seconds. Used instead of --trial.")
@click.option("--end", "end_s", type=float, default=None, metavar="S",
              help="Master-timeline range end, in seconds. Used instead of --trial.")
@click.option("--before", type=float, default=0.0, metavar="S",
              help="Extra seconds of padding before the range start.")
@click.option("--after", type=float, default=0.0, metavar="S",
              help="Extra seconds of padding after the range end.")
@click.option("--camera", "cameras", multiple=True, required=True, metavar="LABEL",
              help="Camera to extract, by label or camera_instances.id prefix. Repeatable.")
@click.option("--sync-config", "sync_config_id", default=None, metavar="ID",
              help="Disambiguate which sync config to use, if the capture has more than one.")
@click.option("--output-dir", "output_dir", required=True, metavar="DIR",
              help="Directory to write <camera-label>.mp4 clips into.")
@click.option("--overwrite", is_flag=True, default=False,
              help="Overwrite existing output files (ffmpeg default: refuse).")
@click.option("--dry-run", is_flag=True, default=False,
              help="Print the computed per-camera plan without running ffmpeg.")
@click.pass_context
def cmd_export_video(
    ctx: click.Context,
    trial_id: str | None,
    capture_id_opt: str | None,
    start_s: float | None,
    end_s: float | None,
    before: float,
    after: float,
    cameras: tuple[str, ...],
    sync_config_id: str | None,
    output_dir: str,
    overwrite: bool,
    dry_run: bool,
) -> None:
    """Extract per-camera video clips for a time range, sync-mapped from
    the capture's master timeline onto each camera's own footage.

    Requires ffmpeg/ffprobe on PATH. Clips are stream-copied (no
    re-encode): fast and lossless, but the actual start can land up to one
    keyframe interval earlier than requested (never later, so the range
    you asked for is never cut short).

    Examples:

        posetrak --session ukemi.db trial export-video \\
            --trial c426e57d --before 2 --after 2 \\
            --camera insta_ace2_pro --camera gopro-11_mini_02 --camera pixel9 \\
            --output-dir D:/mocap/tutorial1-template

        posetrak --session ukemi.db trial export-video \\
            --capture 6ca933a5 --start 90 --end 100 \\
            --camera pixel9 --output-dir clips/
    """
    session_path: str | None = ctx.obj.get("session")
    if session_path is None:
        fail("--session / POSETRAK_SESSION_DB is required for 'trial export-video'.")

    try:
        conn = open_source_readonly(Path(session_path))
    except Exception as exc:  # noqa: BLE001
        fail(f"Cannot open session: {exc}")

    if trial_id is not None:
        try:
            resolved_trial = resolve_id_prefix(conn, "trials", trial_id)
        except ValueError as exc:
            fail(str(exc))
        trial = conn.execute(
            "SELECT capture_id, time_start_s, time_end_s FROM trials WHERE id = ?",
            (resolved_trial,),
        ).fetchone()
        if trial["time_start_s"] is None or trial["time_end_s"] is None:
            fail(f"Trial {trial_id!r} has no recorded time_start_s/time_end_s.")
        capture_id = trial["capture_id"]
        master_start = trial["time_start_s"] - before
        master_end = trial["time_end_s"] + after
    else:
        if capture_id_opt is None or start_s is None or end_s is None:
            fail("Either --trial, or --capture with --start/--end, is required.")
        try:
            capture_id = resolve_id_prefix(conn, "captures", capture_id_opt)
        except ValueError as exc:
            fail(str(exc))
        master_start = start_s - before
        master_end = end_s + after

    try:
        resolved_sync_config = resolve_sync_config(conn, capture_id, sync_config_id)
    except VideoExportError as exc:
        fail(str(exc))

    plans = []
    for label in cameras:
        try:
            camera_instance_id = resolve_camera_instance(conn, label)
            plan = plan_clip(
                conn,
                capture_id=capture_id,
                sync_config_id=resolved_sync_config,
                camera_instance_id=camera_instance_id,
                camera_label=label,
                master_start_s=master_start,
                master_end_s=master_end,
            )
        except (click.ClickException, VideoExportError) as exc:
            conn.close()
            fail(str(exc))
        plans.append(plan)

    conn.close()

    click.echo(
        f"Master range: [{master_start:.3f}, {master_end:.3f}]s "
        f"({master_end - master_start:.3f}s)"
    )
    for plan in plans:
        click.echo(
            f"  {plan.camera_label:<20} container [{plan.container_start_s:.3f}s "
            f".. +{plan.container_duration_s:.3f}s]  src={plan.source_path}"
        )

    if dry_run:
        click.echo("Dry run — no files written.")
        return

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for plan in plans:
        out_path = out_dir / f"{plan.camera_label}.mp4"
        click.echo(f"Extracting {plan.camera_label} -> {out_path} ...")
        try:
            run_ffmpeg_extract(plan, out_path, overwrite=overwrite)
        except VideoExportError as exc:
            fail(str(exc))
    click.echo("Done.")


# ---------------------------------------------------------------------------
# Shared helpers for export / import
# ---------------------------------------------------------------------------


def _default_scope(anchor: AnchorSpec) -> ExportScope:
    if anchor.tracking_run_ids:
        return ExportScope.FULL
    if anchor.detection_ids or anchor.trial_ids:
        return ExportScope.DETECTION_ONLY
    return ExportScope.CAPTURE_ONLY


def _resolve_anchors(
    conn,
    trial_ids: tuple[str, ...],
    capture_ids: tuple[str, ...],
    detection_ids: tuple[str, ...],
    tracking_run_ids: tuple[str, ...],
) -> AnchorSpec:
    """Resolve ID prefixes to full UUIDs; fail loudly if ambiguous or missing."""

    def resolve(table: str, ids: tuple[str, ...]) -> list[str]:
        result = []
        for id_ in ids:
            try:
                result.append(resolve_id_prefix(conn, table, id_))
            except ValueError as exc:
                fail(str(exc))
        return result

    return AnchorSpec(
        trial_ids=resolve("trials", trial_ids),
        capture_ids=resolve("captures", capture_ids),
        detection_ids=resolve("detection_runs", detection_ids),
        tracking_run_ids=resolve("tracking_runs", tracking_run_ids),
    )


# ---------------------------------------------------------------------------
# export
# ---------------------------------------------------------------------------


@click.command("export")
@click.argument("output", metavar="OUTPUT.db")
@click.option("--trial",        "trial_ids",        multiple=True, metavar="ID", help="Trial ID or prefix (repeatable).")
@click.option("--capture",      "capture_ids",      multiple=True, metavar="ID", help="Capture number, id or unique id prefix (repeatable).")
@click.option("--detection",    "detection_ids",    multiple=True, metavar="ID", help="Detection run ID or prefix (repeatable).")
@click.option("--tracking-run", "tracking_run_ids", multiple=True, metavar="ID", help="Tracking run ID or prefix (repeatable).")
@click.option(
    "--scope",
    type=click.Choice([s.value for s in ExportScope], case_sensitive=False),
    default=None,
    help=(
        "Data scope: capture-only | trial-only | detection-only | full. "
        "Default depends on anchor type."
    ),
)
@click.option("--include-cache", is_flag=True, default=False,
              help="Include frame_cache_entries (large; excluded by default).")
@click.option("--skip-tables", default="", metavar="TABLE,...",
              help="Comma-separated table names to skip (useful for known-corrupted tables).")
@click.option("--dry-run", is_flag=True, default=False,
              help="Count rows that would be copied without writing anything.")
@click.pass_context
def cmd_export(
    ctx: click.Context,
    output: str,
    trial_ids: tuple[str, ...],
    capture_ids: tuple[str, ...],
    detection_ids: tuple[str, ...],
    tracking_run_ids: tuple[str, ...],
    scope: str | None,
    include_cache: bool,
    skip_tables: str,
    dry_run: bool,
) -> None:
    """Export session data to a new portable database.

    At least one anchor flag (--trial, --capture, --detection, --tracking-run)
    selects what to export. Without any anchor, all captures are exported.
    Anchor IDs accept a unique prefix (first 8 characters suffice).

    Scope controls how much data is included:

    \b
      capture-only    — camera, session, capture infrastructure
      trial-only      — above + trial metadata
      detection-only  — above + detection runs, observations, edits
      full            — above + tracking runs, configs, skeletons

    Default scope: capture -> capture-only; trial/detection -> detection-only;
    tracking-run -> full.

    Examples:

        posetrak -s session.db export backup.db --capture 13af67f5 --scope full
        posetrak -s session.db export backup.db --trial <id> --dry-run
        posetrak -s session.db export backup.db --skip-tables pose_observation_edits
    """
    session_path: str | None = ctx.obj.get("session")
    if session_path is None:
        fail("--session / POSETRAK_SESSION_DB is required for 'export'.")

    output_path = Path(output)
    if output_path.exists() and not dry_run:
        fail(f"Output already exists: {output_path}  (delete it first or use --dry-run)")

    skip_set = {t.strip() for t in skip_tables.split(",") if t.strip()}

    try:
        src = open_source_readonly(Path(session_path))
    except Exception as exc:
        fail(f"Cannot open source session: {exc}")

    dst = None
    staging = None
    try:
        # Resolve prefixes against the source DB
        anchor = _resolve_anchors(src, trial_ids, capture_ids, detection_ids, tracking_run_ids)

        resolved_scope = ExportScope(scope) if scope else _default_scope(anchor)

        click.echo(f"Source:  {session_path}", err=True)
        click.echo(f"Output:  {output_path}", err=True)
        click.echo(f"Scope:   {resolved_scope.value}", err=True)
        if dry_run:
            click.echo("Mode:    dry-run (no files written)", err=True)
        if skip_set:
            click.echo(f"Skipped: {', '.join(sorted(skip_set))}", err=True)
        click.echo("", err=True)

        # A refused transfer discards the staged output.
        if not dry_run:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            staging = tempfile.TemporaryDirectory(prefix=f".{output_path.name}.transfer-", dir=output_path.parent)
            staged = Path(staging.name) / output_path.name
            dst = create_session(staged)

        result = export_trials(
            src, dst, anchor,
            scope=resolved_scope,
            include_cache=include_cache,
            skip_tables=skip_set,
            on_progress=lambda msg: click.echo(msg, err=True),
            dry_run=dry_run,
        )
        if not dry_run:
            _publish_export(dst, staged, output_path)
            dst = None
    except (ValueError, OSError, sqlite3.DatabaseError) as exc:
        fail(str(exc))
    finally:
        src.close()
        if dst is not None:
            dst.close()
        if staging is not None:
            staging.cleanup()

    click.echo("", err=True)
    errors = [t for t in result.tables if t.error]
    if errors:
        click.echo(f"Completed with {len(errors)} warning(s):", err=True)
        for t in errors:
            click.echo(f"  {t.table}: {t.error}", err=True)
    else:
        click.echo(f"Done. {result.total_rows} rows {'would be ' if dry_run else ''}copied.", err=True)
    _echo_notes(result)

    sys.exit(0 if result.success else 1)


# ---------------------------------------------------------------------------
# import
# ---------------------------------------------------------------------------


@click.command("import")
@click.argument("source", metavar="SOURCE.db")
@click.option("--trial",     "trial_ids",     multiple=True, metavar="ID", help="Trial ID or prefix to import (default: all).")
@click.option("--capture",   "capture_ids",   multiple=True, metavar="ID", help="Capture number, id or unique id prefix to import (default: all).")
@click.option("--detection", "detection_ids", multiple=True, metavar="ID", help="Detection run ID or prefix to import (default: all).")
@click.option("--sync-registry", is_flag=True, default=False,
              help="Also mirror camera/skeleton/config data in a separate registry transaction.")
@click.option("--skip-tables", default="", metavar="TABLE,...",
              help="Comma-separated table names to skip.")
@click.option("--use-source", multiple=True, metavar="ID",
              help="Take the source's version of a listed difference, by the ID in the list; 'all' for every "
                   "one. Repeatable.")
@click.option("--dry-run", is_flag=True, default=False,
              help="Show what would be imported without writing anything.")
@click.pass_context
def cmd_import(
    ctx: click.Context,
    source: str,
    trial_ids: tuple[str, ...],
    capture_ids: tuple[str, ...],
    detection_ids: tuple[str, ...],
    sync_registry: bool,
    skip_tables: str,
    use_source: tuple[str, ...],
    dry_run: bool,
) -> None:
    """Import what is new in SOURCE.db into the current session.

    SOURCE.db is typically a file produced by 'export'. All data in SOURCE.db
    is imported (full scope) unless anchor flags narrow the selection.
    Anchor IDs accept a unique prefix (first 8 characters suffice).

    An item that is here already (the same id) is not added again, and new
    items under it are. If it differs, the version here stays and it is listed
    with an ID; --use-source ID takes the source's version instead. Which side
    was changed is not known. A detection run, tracking run or timing never
    changes: another version of one is not taken, nor is anything that depends
    on it, and the rest is imported. The same goes for a new item with a name
    that another one here has, such as a person that was added on both sides,
    and for masks that show it. A new person whose mask number is taken gets
    another one, and its masks keep showing it; a camera mode whose name is
    taken gets a number after it. An item that was deleted here comes back.

    A dry run makes the import and undoes it, so it needs write access.

    A session (and, with --sync-registry, a registry) made by an older version
    is upgraded first, after a copy of it is saved beside it. A dry run
    upgrades nothing.

    Examples:

        posetrak -s session.db import backup.db --dry-run
        posetrak -s session.db import backup.db --trial <id>
        posetrak -s session.db import backup.db --skip-tables pose_observation_edits
    """
    session_path: str | None = ctx.obj.get("session")
    if session_path is None:
        fail("--session / POSETRAK_SESSION_DB is required for 'import'.")

    registry_path: str = ctx.obj["registry"]
    skip_set = {t.strip() for t in skip_tables.split(",") if t.strip()}

    try:
        src = open_source_readonly(Path(source))
    except Exception as exc:
        fail(f"Cannot open source: {exc}")

    dst_session = None
    dst_registry = None
    try:
        anchor = _resolve_anchors(src, trial_ids, capture_ids, detection_ids, ())
        dst_session = _open_import_destination(
            session_path, open_session, SESSION_SCHEMA_VERSION, dry_run=dry_run, writable=True)
        if sync_registry:
            dst_registry = _open_import_destination(
                registry_path, open_registry, REGISTRY_SCHEMA_VERSION, dry_run=dry_run)
        click.echo(f"Source:  {source}", err=True)
        click.echo(f"Session: {session_path}", err=True)
        if sync_registry:
            click.echo(f"Registry: {registry_path} (independent transaction)", err=True)
        if dry_run:
            click.echo("Mode:    dry-run (no files written)", err=True)
        if skip_set:
            click.echo(f"Skipped: {', '.join(sorted(skip_set))}", err=True)
        result = import_trials(src, dst_session, dst_registry, anchor, skip_tables=skip_set, use_source=use_source,
                               dry_run=dry_run, on_progress=lambda msg: click.echo(msg, err=True))
    except (ValueError, OSError, sqlite3.DatabaseError) as exc:
        fail(str(exc))
    finally:
        src.close()
        if dst_session is not None:
            dst_session.close()
        if dst_registry is not None:
            dst_registry.close()

    click.echo("", err=True)
    errors = [t for t in result.tables if t.error]
    if errors:
        click.echo(f"Completed with {len(errors)} warning(s):", err=True)
        for t in errors:
            click.echo(f"  {t.table}: {t.error}", err=True)
    else:
        click.echo(f"Done. {result.total_rows} rows {'would be ' if dry_run else ''}imported.", err=True)
    _echo_notes(result)
    if result.differences:
        click.echo(f"{len(result.differences)} differences:")
    for d in result.differences:
        click.echo(f"  {d.text}" + (f" [--use-source {d.key}]" if d.can_use_folder else ""))

    sys.exit(0 if result.success else 1)


def _echo_notes(result) -> None:
    if result.notes:
        click.echo("Not carried, or kept as the destination had it:", err=True)
        for note in result.notes:
            click.echo(f"  {note}", err=True)


def _open_import_destination(path, upgrading_open, current_version, *, dry_run, writable=False):
    """Open an existing database to import into, upgrading an older one first.

    A database that needs no upgrade keeps its journal mode. A dry run upgrades
    nothing, so for an older database it returns None: the rows are then only
    counted. *writable* opens it for writing in a dry run as well, which makes
    the import and undoes it.
    """
    import sqlite3
    uri = Path(path).resolve().as_uri() + ("?mode=ro" if dry_run and not writable else "?mode=rw")

    def connect():
        connection = sqlite3.connect(uri, uri=True)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys=ON")
        return connection

    connection = connect()
    version = get_schema_version(connection)
    if not 1 <= version < current_version:
        return connection
    connection.close()
    if dry_run:
        click.echo(
            f"{path} has schema version {version}: import saves a copy of it and upgrades "
            f"it to {current_version}. This dry run does not compare against its rows.",
            err=True,
        )
        return None
    upgrading_open(Path(path)).close()
    return connect()


def _publish_export(connection, staged, destination):
    """Publish a complete standalone database without replacing a competing output."""
    import os
    checkpoint = connection.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
    if checkpoint and checkpoint[0]:
        raise ValueError("Cannot checkpoint staged export")
    connection.execute("PRAGMA journal_mode=DELETE").fetchone()
    connection.close()
    # Both paths share a directory/filesystem. A hard link atomically refuses replacement.
    os.link(staged, destination)
