# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""markers.py — the dot-marker review from the command line.

Commands
--------
markers propose     Assign dot tracklets to the slots of a placement set and store the proposals.
markers range       Mark a time range of a review as learn or score.
markers progress    Decisions made, per range and camera.
markers carry       Copy the decisions of a review to a new detection run.
markers import      Store an attachment set file as a placement set of a subject.
markers export      Write a placement set as an attachment set file.
markers calibrate   Find where a subject's markers sit on its skeleton, from dots and a pose run.
markers sets        List the placement sets of a subject.
markers show        The rows of one placement set and its unplaced clusters.
markers edit        Accept, reject, lock, unlock, move or add slots: a new set.
markers use         Make a set's skeleton the subject's default.
markers freeze      Store the decisions of a range, or a truth file, as frozen truth.
markers refit       Fit a new placement set from frozen truth.
markers score       Score proposals or tracking runs against frozen truth.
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
from posetrak.markers.evaluate import report
from posetrak.markers.calibrate import calibrate_set
from posetrak.markers.catalog import catalog_dir, load_marker_module
from posetrak.markers.placements import (
    edit_set, export_attachment, import_attachment, load_set, newest_set, use_set)
from posetrak.markers.proposals import MAX_COST_PX, propose_from_sets
from posetrak.markers.ranges import ROLES, RunClock, add_range, load_ranges, progress, resolve_proposal_set, shown_proposals
from posetrak.markers.review import load_edits
from posetrak.markers.scores import figures, score_proposals, score_tracking
from posetrak.markers.truth import freeze_file, freeze_range, load_truth, refit_from_truth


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


@markers_group.command("propose")
@click.option("--subject", multiple=True,
              help="Person or object, by id, name or id prefix: its newest placement set is used. Repeatable.")
@click.option("--set", "set_", multiple=True, help="Placement set to use instead; repeatable, one per subject.")
@_dot_run
@click.option("--pose-run", multiple=True, required=True,
              help="Tracking run whose poses predict the slots: one for all subjects, or one per subject in their order.")
@click.option("--start", type=float, required=True, help="Seconds on the detection run's timing.")
@click.option("--end", type=float, required=True)
@click.option("--seg-run", help="Segmentation whose mask the tracklets must lie on; without one, those near a slot.")
@click.option("--seg-revision", type=int, help="Mask revision; default: the newest saved one.")
@click.option("--mask-label", type=int, multiple=True,
              help="A subject's label in the masks, one per subject; default: as registered.")
@click.option("--skip-camera", multiple=True, help="Leave out cameras whose label contains this; repeatable.")
@click.option("--max-cost", type=float, multiple=True,
              help=f"Furthest a tracklet may be from a slot it is proposed as, px: one, or one per subject."
                   f" Default {MAX_COST_PX:g}.")
@click.option("--sure-limit", type=float, multiple=True,
              help="Furthest a proposal tagged high may be from its slot, px: one, or one per subject;"
                   " default: 30 for a person, 10 for a rigid object.")
@click.option("--extend", is_flag=True, help="Add the rows to the newest proposal set of the run instead of starting one.")
@click.pass_context
def cmd_propose(ctx, subject, set_, dot_run, pose_run, start, end, seg_run, seg_revision, mask_label, skip_camera,
                max_cost, sure_limit, extend):
    """Assign the dot tracklets of a time range to the slots of placement sets and store them.

    With several subjects it is one pass: a tracklet gets at most one slot among the slots of all of
    them. It is listed if it lies on the mask of a subject with a mask label, or near a slot of one
    without.
    """
    if bool(subject) == bool(set_):
        fail("give --subject or --set.")
    named = len(subject or set_)
    wanted = ([("capture_subjects", s) for s in subject] or [("marker_placement_sets", s) for s in set_])
    conn, dot_run, seg_run, *found = _open(ctx, ("detection_runs", dot_run), ("seg_quality_runs", seg_run), *wanted,
                                           *(("tracking_runs", r) for r in pose_run))
    set_ids = [newest_set(conn, s) for s in found[:named]] if subject else found[:named]
    if None in set_ids:
        fail(f"subject {subject[set_ids.index(None)]} has no placement set: import one first.")
    try:
        proposal_set, rows = propose_from_sets(
            conn, set_ids, dot_run, found[named:], start, end, seg_run=seg_run, seg_revision=seg_revision,
            mask_labels=mask_label or None, skip_cameras=skip_camera, max_costs=max_cost or (MAX_COST_PX,),
            sure_limits=sure_limit or (None,), extend=extend)
    except (ValueError, KeyError, OSError, sqlite3.Error) as error:
        fail(str(error))
    tags = Counter(r.confidence for r in rows)
    reasons = Counter(r.check_reason for r in rows if r.check_reason)
    record = {"proposal_set": proposal_set, "placement_set": ", ".join(set_ids), "tracklets": len(rows),
              "tags": dict(sorted(tags.items())), "check_reasons": dict(sorted(reasons.items()))}
    if len(set_ids) > 1:
        names = dict(conn.execute("SELECT id, name FROM capture_subjects").fetchall())
        with_slot = Counter(names[r.subject_id] for r in rows if r.subject_id)
        record["with_slot"] = dict(sorted(with_slot.items()))
    print_record(record, json_mode=ctx.obj["json_mode"])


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
@click.option("--fitted-range", type=(float, float), metavar="START END",
              help="Footage the file was fitted on, seconds; with --dot-run and --pose-run.")
@click.option("--dot-run", help="Dot detection run of that footage.")
@click.option("--pose-run", help="Pose run of that fit.")
@click.pass_context
def cmd_import(ctx, file, subject, base_skeleton, name, parent, drop, fitted_range, dot_run, pose_run):
    """Store the attachment set FILE as a new placement set and compose its skeleton."""
    if len({fitted_range is None, dot_run is None, pose_run is None}) > 1:
        fail("--fitted-range, --dot-run and --pose-run go together.")
    conn, subject, base_skeleton, parent, dot_run, pose_run = _open(
        ctx, ("capture_subjects", subject), ("skeletons", base_skeleton), ("marker_placement_sets", parent),
        ("detection_runs", dot_run), ("tracking_runs", pose_run))
    try:
        set_id = import_attachment(conn, file.read_text(encoding="utf-8"), subject, base_skeleton, name=name,
                                   parent_id=parent, drop=drop,
                                   fitted_on=None if fitted_range is None else (dot_run, pose_run, *fitted_range))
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


@markers_group.command("freeze")
@click.option("--range", "range_", help="Review range to freeze, by id, name or id prefix.")
@click.option("--from-json", "from_json", type=click.Path(exists=True, dir_okay=False, path_type=Path),
              help="Truth file to store instead; needs --subject.")
@click.option("--name", required=True)
@click.option("--description")
@click.option("--subject", help="Subject of the file's slots, or of decisions that name none.")
@click.pass_context
def cmd_freeze(ctx, range_, from_json, name, description, subject):
    """Store human decisions as frozen truth and print its id and, for a range, the decided, bulk
    and undecided tracklets per camera."""
    if (range_ is None) == (from_json is None) or (from_json is not None and subject is None):
        fail("give --range, or --from-json with --subject.")
    conn, range_id, subject = _open(ctx, ("dot_review_ranges", range_), ("capture_subjects", subject))
    try:
        if from_json is None:
            truth_id, counts = freeze_range(conn, range_id, name, description=description, subject_id=subject)
        else:
            truth_id, counts = freeze_file(conn, from_json, name, subject, description=description), []
    except (ValueError, KeyError, OSError, sqlite3.Error) as error:
        fail(str(error))
    head, segments = load_truth(conn, truth_id)
    if ctx.obj["json_mode"]:
        click.echo(json.dumps({"truth": truth_id, "start": head.time_start_s, "end": head.time_end_s,
                               "segments": len(segments), "cameras": counts}))
        return
    click.echo(f"{truth_id}: {len(segments)} segments, {head.time_start_s:g}-{head.time_end_s:g} s")
    if counts:
        print_table(counts, ["camera", "decided", "bulk", "undecided"], json_mode=False)


@markers_group.command("refit")
@click.option("--set", "set_", required=True, help="Placement set to start from.")
@click.option("--truth", multiple=True, required=True, help="Truth set; repeatable.")
@click.option("--pose-run", required=True)
@click.option("--name", help="Name of the new set.")
@click.option("--add-slots/--no-add-slots", default=True, show_default=True, help="Add slots found in the truth.")
@click.option("--include-locked", is_flag=True, help="Refit locked slots too.")
@click.pass_context
def cmd_refit(ctx, set_, truth, pose_run, name, add_slots, include_locked):
    """Fit a new placement set from frozen truth and report each slot."""
    conn, set_id, pose_run, *truth_ids = _open(ctx, ("marker_placement_sets", set_), ("tracking_runs", pose_run),
                                               *(("dot_truth_sets", t) for t in truth))
    try:
        for truth_id in truth_ids:
            row = conn.execute("SELECT t.name FROM dot_truth_sets t JOIN dot_review_ranges r ON r.id=t.range_id"
                               " WHERE t.id=? AND r.role='score'", (truth_id,)).fetchone()
            if row:
                click.echo(f"warning: '{row[0]}' froze a score range: scores on it will not be independent", err=True)
        new_id, slots = refit_from_truth(conn, set_id, truth_ids, pose_run, add_slots=add_slots,
                                         include_locked=include_locked, name=name)
    except (ValueError, KeyError, OSError, sqlite3.Error) as error:
        fail(str(error))
    if ctx.obj["json_mode"]:
        click.echo(json.dumps({"placement_set": new_id, "slots": slots}))
        return
    print_table([{k: "-" if v is None else v for k, v in r.items()} for r in slots],
                ["slot", "method", "samples", "cameras", "spread_mm", "moved_mm", "note"], json_mode=False)
    click.echo(f"placement set {new_id}")


@markers_group.command("score")
@click.option("--truth", required=True, help="Truth set.")
@click.option("--subject", required=True, help="Person or object scored.")
@click.option("--run", "runs", multiple=True, help="Tracking run to score; repeatable.")
@click.option("--proposals", help="Proposal set to score, by id or id prefix.")
@click.option("--details", is_flag=True, help="Also print confidence classes, weak slots and confusions.")
@click.pass_context
def cmd_score(ctx, truth, subject, runs, proposals, details):
    """Score proposals or tracking runs against frozen truth and store the result."""
    if bool(runs) == (proposals is not None):
        fail("give --run (repeatable) or --proposals.")
    conn, truth_id, subject, *run_ids = _open(ctx, ("dot_truth_sets", truth), ("capture_subjects", subject),
                                              *(("tracking_runs", r) for r in runs))
    try:
        if proposals is not None:
            found = resolve_proposal_set(conn, proposals)[0]
            scored = [(found, *score_proposals(conn, truth_id, subject, found))]
        else:
            scored = [(r, *score_tracking(conn, truth_id, subject, r)) for r in run_ids]
        records, results = [], []
        for what, score_id, left_out in scored:
            row = conn.execute("SELECT independence, independence_reason, shown_in_review FROM dot_scores WHERE id=?",
                               (score_id,)).fetchone()
            f = figures(conn, score_id)
            results.append(f)
            records.append({"scored": what, "score": score_id, "independence": row[0], "reason": row[1],
                            "shown_in_review": bool(row[2]), "precision": f["precision"], "recall": f["recall"],
                            "high_precision": f["high_precision"], "unassigned_placed": f["unassigned_placed"],
                            "tracklets_left_out": left_out, "bulk_frames": f["bulk_frames"],
                            "across_subjects": sum(f["across"].values()),
                            "unverified": f["unverified"]})
    except (ValueError, KeyError, OSError, sqlite3.Error) as error:
        fail(str(error))
    if ctx.obj["json_mode"]:
        click.echo(json.dumps(records))
        return
    for record, f in zip(records, results):
        for key in ("precision", "recall", "high_precision", "unassigned_placed"):
            record[key] = "-" if record[key] is None else f"{100 * record[key]:.1f}%"
        record["unverified"] = ", ".join(record["unverified"]) or "-"
        record["reason"] = record["reason"] or "-"
        print_record(record, json_mode=False)
        if details:
            click.echo(report({**f, "precision": f["precision"] or 0.0, "recall": f["recall"] or 0.0}, 10))
            if f["across"]:
                top = sorted(f["across"].items(), key=lambda kv: -kv[1])[:10]
                click.echo("  across subjects (given, truth): " + ", ".join(f"{a} for {b} {n}" for (a, b), n in top))


@markers_group.command("calibrate")
@click.option("--subject", required=True, help="Person or object, by id, name or id prefix.")
@_dot_run
@click.option("--pose-run", required=True, help="Tracking run whose poses place the bones.")
@click.option("--seg-run", help="Segmentation whose mask the subject's dots must lie on; default: all dots count.")
@click.option("--mask-label", type=int, help="The subject's label in the masks; default: as registered.")
@click.option("--start", type=float, required=True, help="Seconds on the detection run's timing.")
@click.option("--end", type=float, required=True)
@click.option("--module", multiple=True, required=True,
              help="Catalog module name (catalog/modules/NAME.marker-module.yaml); repeatable.")
@click.option("--parent", help="Placement set to start from: its locked rows are kept.")
@click.option("--include-locked", is_flag=True, help="Let the fit move locked slots too.")
@click.option("--name", help="Name of the new set.")
@click.pass_context
def cmd_calibrate(ctx, subject, dot_run, pose_run, seg_run, mask_label, start, end, module, parent, include_locked, name):
    """Calibrate a subject's marker placements and store them as a new set."""
    conn, subject, dot_run, pose_run, seg_run, parent = _open(
        ctx, ("capture_subjects", subject), ("detection_runs", dot_run), ("tracking_runs", pose_run),
        ("seg_quality_runs", seg_run), ("marker_placement_sets", parent))
    try:
        modules = [load_marker_module((catalog_dir() / f"{m}.marker-module.yaml").read_text(encoding="utf-8"))
                   for m in module]
        set_id, rows = calibrate_set(conn, subject, dot_run, pose_run, start, end, modules, seg_run=seg_run,
                                     mask_label=mask_label, parent_set=parent, include_locked=include_locked, name=name)
    except (ValueError, KeyError, OSError, sqlite3.Error) as error:
        fail(str(error))
    if ctx.obj["json_mode"]:
        click.echo(json.dumps({"placement_set": set_id, "slots": rows}))
        return
    print_table([{k: "-" if v is None else v for k, v in r.items()} for r in rows],
                ["slot", "bone", "samples", "windows", "spread_mm", "confidence", "note"], json_mode=False)
    click.echo(f"placement set {set_id}")


@markers_group.command("sets")
@click.option("--subject", required=True, help="Person or object, by id, name or id prefix.")
@click.pass_context
def cmd_sets(ctx, subject):
    """The placement sets of a subject, newest first."""
    conn, subject = _open(ctx, ("capture_subjects", subject))
    rows = [dict(r) for r in conn.execute(
        "SELECT s.id, s.name, s.origin, s.parent_id, s.created_at, s.skeleton_id,"
        " (SELECT COUNT(*) FROM marker_placements p WHERE p.set_id=s.id) AS slots"
        " FROM marker_placement_sets s WHERE s.subject_id=? ORDER BY s.created_at DESC, s.rowid DESC", (subject,))]
    print_table(rows, ["id", "name", "origin", "parent_id", "slots", "created_at"], json_mode=ctx.obj["json_mode"])


@markers_group.command("show")
@click.argument("placement_set")
@click.pass_context
def cmd_show(ctx, placement_set):
    """The rows of a placement set, and the clusters its calibration left unplaced."""
    conn, set_id = _open(ctx, ("marker_placement_sets", placement_set))
    head, rows = load_set(conn, set_id)
    table = [{"slot": r.marker_name, "bone": r.parent_joint, "offset_mm": ", ".join(f"{1000 * v:.1f}" for v in r.offset),
              "source": r.source, "review": r.review or "-", "locked": "yes" if r.locked else "",
              "samples": r.n_samples if r.n_samples is not None else "-", "confidence": r.confidence or "-"}
             for r in rows]
    clusters = [dict(r) for r in conn.execute(
        "SELECT cluster_idx, parent_joint, offset_x, offset_y, offset_z, n_samples, n_windows"
        " FROM marker_unplaced_clusters WHERE set_id=? ORDER BY cluster_idx", (set_id,))]
    if ctx.obj["json_mode"]:
        click.echo(json.dumps({"set": head.__dict__, "slots": table, "unplaced_clusters": clusters}))
        return
    click.echo(f"{head.name} ({head.origin}, {head.created_at})")
    print_table(table, ["slot", "bone", "offset_mm", "source", "review", "locked", "samples", "confidence"], json_mode=False)
    if clusters:
        click.echo("unplaced clusters:")
        print_table(clusters, ["cluster_idx", "parent_joint", "offset_x", "offset_y", "offset_z", "n_samples", "n_windows"],
                    json_mode=False)


def _offset(text: str) -> tuple[str, tuple[float, float, float]]:
    slot, _, value = text.partition("=")
    parts = value.split(",")
    if not slot or len(parts) != 3:
        raise click.BadParameter("use SLOT=x,y,z (metres in the bone frame)")
    return slot, tuple(float(v) for v in parts)


@markers_group.command("edit")
@click.argument("placement_set")
@click.option("--accept", multiple=True, help="Slot to mark accepted; repeatable.")
@click.option("--reject", multiple=True, help="Slot to mark rejected, out of the skeleton.")
@click.option("--lock", multiple=True, help="Slot to lock.")
@click.option("--unlock", multiple=True, help="Slot to unlock.")
@click.option("--offset", multiple=True, help="SLOT=x,y,z: set the offset by hand (metres, bone frame); locks the slot.")
@click.option("--add", multiple=True, help="SLOT=cluster:N: add a slot at an unplaced cluster of the set; locks it.")
@click.option("--name", help="Name of the new set; default: the set's.")
@click.pass_context
def cmd_edit(ctx, placement_set, accept, reject, lock, unlock, offset, add, name):
    """Write a new placement set with the changes made to the rows of SET."""
    conn, set_id = _open(ctx, ("marker_placement_sets", placement_set))
    try:
        added = {}
        for text in add:
            slot, _, ref = text.partition("=cluster:")
            if not slot or not ref.isdigit():
                raise ValueError("use --add SLOT=cluster:N")
            added[slot] = int(ref)
        new_id = edit_set(conn, set_id, accept=accept, reject=reject, lock=lock, unlock=unlock,
                          offsets=dict(_offset(o) for o in offset), add=added, name=name)
    except (ValueError, KeyError, sqlite3.Error) as error:
        fail(str(error))
    print_record({"placement_set": new_id}, json_mode=ctx.obj["json_mode"])


@markers_group.command("use")
@click.argument("placement_set")
@click.pass_context
def cmd_use(ctx, placement_set):
    """Make the skeleton of SET the default one of its subject."""
    conn, set_id = _open(ctx, ("marker_placement_sets", placement_set))
    try:
        previous = use_set(conn, set_id)
    except (ValueError, sqlite3.Error) as error:
        fail(str(error))
    print_record({"placement_set": set_id, "previous_default_skeleton": previous}, json_mode=ctx.obj["json_mode"])
