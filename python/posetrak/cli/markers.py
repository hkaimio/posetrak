# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""markers.py — the dot-marker review from the command line.

Commands
--------
markers range       Mark a time range of a review as learn or score.
markers progress    Decisions made, per range and camera.
markers carry       Copy the decisions of a review to a new detection run.
markers import      Store an attachment set file as a placement set of a subject.
markers export      Write a placement set as an attachment set file.
"""

from __future__ import annotations

import json
import sqlite3
from collections import Counter
from pathlib import Path

import click

from posetrak.cli._output import fail, print_record, print_table
from posetrak.db.db import open_session, resolve_id_prefix
from posetrak.markers.carry import MAX_PX, RESULTS, plan_carry, store_carry
from posetrak.markers.placements import export_attachment, import_attachment, load_set
from posetrak.markers.ranges import ROLES, RunClock, add_range, load_ranges, progress, shown_proposals
from posetrak.markers.review import load_edits


@click.group("markers")
def markers_group() -> None:
    """Reflective-dot markers: placements and the review of assignments."""


def _open(ctx, *wanted: tuple[str, str | None]):
    """The session, and the id behind each (table, id, name or prefix) of *wanted*; None stays None."""
    session = ctx.obj.get("session")
    if not session:
        fail("--session / POSETRAK_SESSION_DB is required.")
    try:
        conn = open_session(Path(session))
        conn.row_factory = sqlite3.Row
        return conn, *(None if given is None else resolve_id_prefix(conn, table, given) for table, given in wanted)
    except (ValueError, OSError, sqlite3.Error) as error:
        fail(str(error))


def _review(ctx, trial: str, *dot_runs: str):
    return _open(ctx, ("trials", trial), *(("detection_runs", r) for r in dot_runs))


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
    conn, trial, dot_run = _review(ctx, trial, dot_run)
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
    conn, trial, dot_run = _review(ctx, trial, dot_run)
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


@markers_group.command("carry")
@_trial
@click.option("--from-run", required=True, help="Dot detection run the decisions are on.")
@click.option("--to-run", required=True, help="Dot detection run of the same capture to copy them to.")
@click.option("--max-px", type=click.FloatRange(min=0.0), default=MAX_PX, show_default=True,
              help="Furthest apart the two runs' candidates of one dot may be, pixels.")
@click.option("--dry-run", is_flag=True, help="Report what would be carried and store nothing.")
@click.pass_context
def cmd_carry(ctx, trial, from_run, to_run, max_px, dry_run):
    """Copy the decisions and ranges of a review to a new detection run, by candidate position.

    A decision is a stretch of a tracklet part with one label. carried: on one new tracklet;
    divided: on several, each gets its part; joined: a new tracklet received it and another label,
    split between them; check those. lost: fewer than half of its frames matched. Frames of a new
    tracklet beyond what had been decided stay undecided. Proposals are not copied: run a proposal
    pass on the new run.
    """
    conn, trial, from_run, to_run = _review(ctx, trial, from_run, to_run)
    try:
        plan, clock = plan_carry(conn, trial, from_run, to_run, max_px)
    except ValueError as error:
        fail(str(error))
    label = lambda cam: clock.labels.get(cam, cam)
    counts = Counter((label(d.edit.camera_id), d.result) for d in plan.decisions)
    cameras = sorted({c for c, _ in counts})
    rows = [{"camera": c, **{r: counts[c, r] for r in RESULTS}} for c in cameras]
    rows.append({"camera": "all", **{r: sum(row[r] for row in rows) for r in RESULTS}})
    lost = [{"camera": label(d.edit.camera_id), "tracklet": d.edit.tracklet_id,
             "start": round(clock.time_of(d.edit.camera_id, d.first_frame), 2),
             "end": round(clock.time_of(d.edit.camera_id, d.last_frame + 1), 2),
             "decision": d.edit.slot if d.edit.kind == "assign" else " ".join(filter(None, (d.edit.kind, d.edit.slot))),
             "frames": d.frames, "matched": d.matched_frames, "untracked": d.untracked}
            for d in plan.decisions if d.result == "lost"]
    joined = [{"camera": label(j.camera_id), "new tracklet": j.tracklet_id,
               "start": round(clock.time_of(j.camera_id, j.runs[0][0]), 2),
               "labels": ", ".join(f"{slot or kind} {a}-{b} (#{old})" for a, b, kind, slot, old in j.runs)}
              for j in plan.joined]
    ranges = [] if dry_run else store_carry(conn, trial, from_run, to_run, plan)
    if ctx.obj["json_mode"]:
        click.echo(json.dumps({"stored": not dry_run, "cameras": rows, "lost": lost, "joined": joined,
                               "splits": plan.splits, "without_effect": plan.without_effect, "ranges": ranges}))
        return
    print_table(rows, ["camera", *RESULTS], json_mode=False)
    if joined:
        click.echo("\nJoined:")
        print_table(joined, list(joined[0]), json_mode=False)
    if lost:
        click.echo("\nLost:")
        print_table(lost, list(lost[0]), json_mode=False)
    click.echo(f"\nSplits of the old review: {plan.splits['carried']} carried, {plan.splits['apart']} on separate "
               f"tracklets now, {plan.splits['lost']} lost. Edits that decide no frame: {plan.without_effect}.")
    stored = sum(e.kind != "split" for e in plan.edits)
    click.echo(f"{'Would store' if dry_run else 'Stored'} {stored} edits and {len(plan.edits) - stored} splits"
               + (f"; ranges copied: {', '.join(ranges) or 'none'}" if not dry_run else "") + ".")


@markers_group.command("import")
@click.argument("file", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("--subject", required=True, help="Person or object, by id, name or id prefix.")
@click.option("--base-skeleton", required=True, help="Skeleton whose bone frames the offsets are in.")
@click.option("--name", help="Name of the set; by default the module name in the file.")
@click.option("--parent", help="Placement set this one follows.")
@click.option("--drop", multiple=True, metavar="SLOT", help="Leave this marker of the file out; repeatable.")
@click.pass_context
def cmd_import(ctx, file, subject, base_skeleton, name, parent, drop):
    """Store the attachment set FILE as a new placement set and compose its skeleton."""
    conn, subject, base_skeleton, parent = _open(ctx, ("capture_subjects", subject), ("skeletons", base_skeleton),
                                                 ("marker_placement_sets", parent))
    try:
        set_id = import_attachment(conn, file.read_text(encoding="utf-8"), subject, base_skeleton, name=name,
                                   parent_id=parent, drop=drop)
    except (ValueError, KeyError, OSError, sqlite3.Error) as error:
        fail(str(error))
    head, rows = load_set(conn, set_id)
    record = {"placement_set": set_id, "skeleton": head.skeleton_id, "markers": len(rows),
              "in_skeleton": sum(r.usable for r in rows) if head.skeleton_id else 0}
    print_record(record, json_mode=ctx.obj["json_mode"])


@markers_group.command("export")
@click.argument("placement_set", metavar="SET")
@click.option("--output", type=click.Path(dir_okay=False, path_type=Path), help="File to write; else standard output.")
@click.pass_context
def cmd_export(ctx, placement_set, output):
    """Write the placement set SET as an attachment set."""
    conn, set_id = _open(ctx, ("marker_placement_sets", placement_set))
    try:
        text = export_attachment(conn, set_id)
        if output is None:
            click.echo(text, nl=False)
        else:
            output.write_text(text, encoding="utf-8")
    except (ValueError, OSError, sqlite3.Error) as error:
        fail(str(error))
