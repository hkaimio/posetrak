# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""markers.py — the dot-marker review from the command line.

Commands
--------
markers range       Mark a time range of a review as learn or score.
markers progress    Decisions made, per range and camera.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import click

from posetrak.cli._output import fail, print_table
from posetrak.db.db import open_session, resolve_id_prefix
from posetrak.markers.ranges import ROLES, RunClock, add_range, load_ranges, progress, shown_proposals
from posetrak.markers.review import load_edits


@click.group("markers")
def markers_group() -> None:
    """Review of reflective-dot marker assignments."""


def _open(ctx, trial: str, dot_run: str):
    session = ctx.obj.get("session")
    if not session:
        fail("--session / POSETRAK_SESSION_DB is required.")
    try:
        conn = open_session(Path(session))
        conn.row_factory = sqlite3.Row
        return conn, resolve_id_prefix(conn, "trials", trial), resolve_id_prefix(conn, "detection_runs", dot_run)
    except (ValueError, OSError, sqlite3.Error) as error:
        fail(str(error))


_trial = click.option("--trial", required=True, help="Trial id, name or id prefix.")
_dot_run = click.option("--dot-run", required=True, help="Dot detection run id or id prefix.")


@markers_group.command("range")
@_trial
@_dot_run
@click.option("--name", required=True)
@click.option("--start", type=float, required=True, help="Seconds on the detection run's timing.")
@click.option("--end", type=float, required=True)
@click.option("--role", type=click.Choice(ROLES), required=True)
@click.pass_context
def cmd_range(ctx, trial, dot_run, name, start, end, role):
    """Mark a time range of a review as learn or score and print its id."""
    conn, trial, dot_run = _open(ctx, trial, dot_run)
    try:
        click.echo(add_range(conn, trial, dot_run, name, start, end, role))
    except ValueError as error:
        fail(str(error))


@markers_group.command("progress")
@_trial
@_dot_run
@click.pass_context
def cmd_progress(ctx, trial, dot_run):
    """Decisions made, per range and camera.

    Counts are of tracklets (parts of split ones) with time in the range. proposed: with a proposed
    slot; decided: of those, decided by a person; time: the share of their time in the range that
    is decided; check: undecided ones whose proposal is not high; other: decided ones without a
    proposed slot; bulk: decided in bulk; flagged: decided ones on a slot that another dot holds at
    the same time.
    """
    conn, trial, dot_run = _open(ctx, trial, dot_run)
    clock = RunClock(conn, dot_run)
    ranges = load_ranges(conn, trial, dot_run)
    edits: dict = {}
    for e in load_edits(conn, trial, dot_run):
        edits.setdefault((e.camera_id, e.tracklet_id), []).append(e)
    proposals = shown_proposals(conn, dot_run, ranges, clock)
    cameras = sorted({p.camera_id for p in proposals}, key=lambda c: clock.labels.get(c, c))
    rows = [{"range": c.range.name, "role": c.range.role, "start": c.range.time_start_s, "end": c.range.time_end_s,
             "camera": clock.labels.get(c.camera_id, c.camera_id), "proposed": c.proposed, "decided": c.decided,
             "time": f"{int(100 * c.decided_s / c.proposed_s)}%" if c.proposed_s else "-", "check": c.to_check,
             "other": c.other_decided, "bulk": c.bulk, "flagged": c.flagged}
            for c in progress(clock, ranges, proposals, edits, cameras)]
    print_table(rows, ["range", "role", "start", "end", "camera", "proposed", "decided", "time", "check",
                       "other", "bulk", "flagged"], json_mode=ctx.obj["json_mode"])
