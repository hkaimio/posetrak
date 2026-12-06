# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""seg.py — CLI commands for segmentation mask revisions."""
from __future__ import annotations

from pathlib import Path

import click

import sqlite3

from posetrak.cli._output import fail, print_table
from posetrak.db.db import open_session, resolve_id_prefix
from posetrak.db.seg_revisions import prune


@click.group("seg")
def seg_group() -> None:
    """Segmentation mask revisions."""


@seg_group.command("prune")
@click.argument("seg_run", required=False)
@click.option("--dry-run", is_flag=True, default=False, help="Report what would be removed and change nothing.")
@click.pass_context
def cmd_prune(ctx: click.Context, seg_run: str | None, dry_run: bool) -> None:
    """Remove mask revisions nothing needs.

    Keeps the newest saved revision of each segmentation and every revision that a detection run or a
    tracking run recorded (whatever its status, running included); an open revision is never touched.
    Without SEG_RUN (prefix accepted) every segmentation of the session is pruned. Never automatic.
    """
    session_path = ctx.obj.get("session")
    if session_path is None:
        fail("--session / POSETRAK_SESSION_DB is required for 'seg prune'.")
    try:
        session = open_session(Path(session_path))
        run_ids = ([resolve_id_prefix(session, "seg_quality_runs", seg_run)] if seg_run
                   else [r[0] for r in session.execute("SELECT id FROM seg_quality_runs ORDER BY created_at")])
    except (FileNotFoundError, ValueError) as exc:
        fail(str(exc))
    verb = "would remove" if dry_run else "removed"
    for run_id in run_ids:
        result = prune(session, run_id, dry_run=dry_run)
        if result.revisions_removed:
            click.echo(f"{run_id}: {verb} revisions {result.revisions_removed}: {result.rows_removed} masks deleted, "
                       f"{result.rows_moved} carried to the next kept revision")
    session.close()


@seg_group.command("from-pose")
@click.option("--subject", multiple=True, required=True,
              help="Person or object, by id, name or id prefix. Repeatable; its mask value is its registry label.")
@click.option("--pose-run", multiple=True, required=True,
              help="Tracking run that poses the subject: one per subject, in their order.")
@click.option("--start", type=float, required=True, help="Seconds on the tracking runs' timing.")
@click.option("--end", type=float, required=True)
@click.option("--trial", help="Trial the run is made for (id, name or prefix); optional.")
@click.option("--name", help="Name of the segmentation run.")
@click.option("--seed-every", type=float, default=5.0, show_default=True,
              help="Seconds per window; each camera is seeded afresh from the poses in every window (0: one seed).")
@click.option("--skip-camera", multiple=True, help="Leave out cameras whose label contains this; repeatable.")
@click.pass_context
def cmd_from_pose(ctx, subject, pose_run, start, end, trial, name, seed_every, skip_camera):
    """Make a mask run from the tracked poses of subjects, with no hand clicks.

    Each camera's seed is SAM2 clicked at the projected bones of a person and markers of an object, then
    Cutie follows it over the range. Prints the segmentation run id.
    """
    from posetrak.detection.seg_from_pose import SeedSubject, seg_from_pose

    session_path = ctx.obj.get("session")
    if session_path is None:
        fail("--session / POSETRAK_SESSION_DB is required for 'seg from-pose'.")
    if len(subject) != len(pose_run):
        fail("give one --pose-run per --subject")
    try:
        conn = open_session(Path(session_path))
        conn.row_factory = sqlite3.Row
        subjects = []
        for given, run in zip(subject, pose_run):
            row = conn.execute("SELECT * FROM capture_subjects WHERE id = ?",
                               (resolve_id_prefix(conn, "capture_subjects", given),)).fetchone()
            subjects.append(SeedSubject(row["id"], row["name"], row["kind"], row["label"],
                                        resolve_id_prefix(conn, "tracking_runs", run)))
        if len({s.id for s in subjects}) != len(subjects):
            fail("a subject is given twice")
        trial_id = resolve_id_prefix(conn, "trials", trial) if trial else None
        run_id = seg_from_pose(conn, subjects, start, end, trial_id=trial_id, name=name, skip_cameras=skip_camera,
                               seed_every=seed_every,
                               report=lambda line: click.echo(line, err=True))
    except (ValueError, RuntimeError, OSError, sqlite3.Error) as error:
        fail(str(error))
    table = [{"subject": s.name, "label": s.label, "pose_run": s.pose_run[:8]} for s in subjects]
    if ctx.obj["json_mode"]:
        import json
        click.echo(json.dumps({"seg_run": run_id, "subjects": table}))
        return
    print_table(table, ["subject", "label", "pose_run"], json_mode=False)
    click.echo(f"segmentation run {run_id}")
