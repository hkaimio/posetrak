# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""``posetrak subject``: subject calibration (``docs/roadmap/features/subject-calibration/design.md``)."""

from __future__ import annotations

import json
import sqlite3
import sys
import time
from dataclasses import asdict
from pathlib import Path

import click

from posetrak.cli._output import fail, print_record, print_table
from posetrak.db.db import open_registry, open_session, resolve_id_prefix


@click.group("subject")
def subject_group() -> None:
    """Calibrate the subjects of a session."""


@subject_group.command("check-trial")
@click.argument("trial", metavar="TRIAL")
@click.option("--subject", default=None, metavar="PERSON", help="Name or id of the person; default: the only one.")
@click.option("--no-save", is_flag=True, help="Do not store the result.")
@click.pass_context
def cmd_check_trial(ctx: click.Context, trial: str, subject: str | None, no_save: bool) -> None:
    """Check that TRIAL contains what the calibration of a person needs.

    Parts that are missing are named; the check never refuses a trial.
    """
    from posetrak.subject.check import check_trial

    if ctx.obj.get("session") is None:
        fail("--session / POSETRAK_SESSION_DB is required.")
    try:
        conn = open_session(Path(ctx.obj["session"]))
        trial_id = resolve_id_prefix(conn, "trials", trial)
        capture_id = conn.execute("SELECT capture_id FROM trials WHERE id = ?", (trial_id,)).fetchone()[0]
        people = conn.execute("SELECT id, name FROM capture_persons WHERE capture_id = ? ORDER BY name",
                              (capture_id,)).fetchall()
        chosen = [p for p in people if subject is None or p["name"] == subject or p["id"].startswith(subject)]
        if len(chosen) != 1:
            fail(f"choose the person with --subject: {', '.join(p['name'] for p in people) or 'none in the capture'}")
        result = check_trial(conn, trial_id, chosen[0]["id"], store=not no_save)
    except (OSError, ValueError) as exc:
        fail(str(exc))

    if ctx.obj.get("json_mode"):
        click.echo(json.dumps({**asdict(result), "failed": result.failed}))
        return
    for p in result.parts:
        verdict = ("ok" if p.ok else "MISSING") if p.required else ("found" if p.ok else "not found")
        click.echo(f"{p.name:22s} {'required' if p.required else 'optional'}  {verdict:9s} {p.value}")
    click.echo("whole person detected, share of frames: "
               + ", ".join(f"{c} {v:.0%}" for c, v in result.cameras.items()))
    click.echo("seen by 3 cameras or more: " + ", ".join(f"{k} {v:.0%}" for k, v in result.keypoints.items()))
    for p in result.parts:
        if p.missing:
            click.echo(p.missing)
    click.echo("median reprojection of the limb keypoints: "
               + ", ".join(f"{c} {v:.0f} px" for c, v in result.reprojection_px.items()))
    for warning in result.warnings:
        click.echo(f"warning: {warning}")
    click.echo(f"{result.frames} frames in {result.seconds:.1f} s" + ("" if no_save else f"; stored as {result.id}"))


def _trial_subject(conn, session_path: str, trial: str, subject: str | None, sequence_ref: str | None,
                   exclude: tuple[str, ...]):
    """The :class:`posetrak.subject.measure.Subject` the command's options name."""
    from posetrak.subject import measure

    trial_id = resolve_id_prefix(conn, "trials", trial)
    capture_id = conn.execute("SELECT capture_id FROM trials WHERE id = ?", (trial_id,)).fetchone()[0]
    people = conn.execute("SELECT id, name FROM capture_persons WHERE capture_id = ? ORDER BY name",
                          (capture_id,)).fetchall()
    chosen = [p for p in people if subject is None or p["name"] == subject or p["id"].startswith(subject)]
    if len(chosen) != 1:
        fail(f"choose the person with --subject: {', '.join(p['name'] for p in people) or 'none in the capture'}")
    return measure.load_subject(conn, session_path, trial_id, chosen[0]["id"], exclude=exclude,
                                sequence_ref=sequence_ref)


@subject_group.command("calibrate-body")
@click.argument("trial")
@click.option("--subject", default=None, help="Person of the capture (name or id). Default: the only one.")
@click.option("--sequence", "sequence_ref", default=None, help="Pose sequence (id or prefix). Default: the one the "
              "trial check uses: detected for the trial, else the newest covering it.")
@click.option("--base", default=None, help="Skeleton whose dimensions and keypoint offsets are calibrated. Default: "
              "the subject's default skeleton without its dot slots, else 'Default male'.")
@click.option("--use", "use_ref", default=None, help="Use this calibrated skeleton instead of measuring: its "
              "keypoint model is copied from the body result that made it, and its keypoint distances are compared "
              "with this trial's medians.")
@click.option("--use-session", default=None, type=click.Path(exists=True, dir_okay=False),
              help="With --use: the session database the skeleton was calibrated in, when not this one.")
@click.option("--exclude-camera", "exclude", multiple=True, help="Camera label to leave out (repeatable).")
@click.option("--name", default=None, help="Name of the new skeleton. Default: '<subject> body <trial>'.")
@click.option("--accept", is_flag=True, help="Store the result as accepted (as the window's Accept does).")
@click.option("--dry-run", is_flag=True, help="Measure and print; store nothing.")
@click.option("--shoulder-centre", type=click.Choice(["keypoint", "functional"]), default="functional",
              show_default=True, help="Shoulder joint centre of the written skeleton: the clavicle-chain fit over "
              "the trial (shoulder width, arm and elbow keypoint offsets), or the arm keypoints with "
              "the nominal offsets. A trial without a fit gives the latter. The fit is printed and stored either "
              "way.")
@click.pass_obj
def cmd_calibrate_body(obj, trial, subject, sequence_ref, base, use_ref, use_session, exclude, name, accept,
                       dry_run, shoulder_centre):
    """Measure body dimensions and the keypoint model of a subject on a calibration trial.

    Stores a registry skeleton named for the subject (person_label set), copied into the session, a
    'body' row of subject_calibrations and its subject_keypoint_models rows.
    """
    from posetrak.subject import body as bc
    from posetrak.subject import measure

    if not obj.get("session"):
        fail("--session / POSETRAK_SESSION_DB is required.")
    t_start = time.perf_counter()
    session = open_session(Path(obj["session"]))
    session.row_factory = sqlite3.Row
    registry = open_registry(Path(obj["registry"]))
    json_mode = obj.get("json_mode", False)
    try:
        try:
            who = _trial_subject(session, obj["session"], trial, subject, sequence_ref, exclude)
            click.echo(f"trial {who.trial_name} {who.t0:.1f}-{who.t1:.1f} s, sequence {who.sequence_id[:8]}, "
                       f"{who.person_name}, cameras {', '.join(who.cameras.labels)}", err=True)
            if use_ref:
                try:
                    used = measure.compare_skeleton(session, registry, who, use_ref, use_session)
                except LookupError as exc:
                    fail(f"{exc}" + ("" if use_session else "; give the session it was made in with --use-session"))
                click.echo(f"keypoint distances: this trial's medians against {used.skeleton_name} in its rest pose",
                           err=True)
                print_table(used.rows, list(used.rows[0]), json_mode=json_mode)
                if dry_run:
                    return
                cid = measure.accept_used(session, registry, used, accept=accept)
                click.echo(f"calibration_id: {cid}  (keypoint model of {len(used.models)} keypoints copied from "
                           f"{used.source_calibration_id})", err=True)
                return
            measured = measure.measure_body(session, registry, who, base, shoulder_centre)
        except ValueError as exc:
            fail(str(exc))

        dims, cal = measured.dimensions, measured.calibration
        kps = bc.keypoint_rows(cal)
        if not json_mode:
            print_table(dims, list(dims[0]), json_mode=False)
            worst = sorted(kps, key=lambda r: -(r["worst_bin_spread_mm"] or 0))[:5]
            click.echo("\nkeypoints with the largest view spread:")
            print_table(worst, ["keypoint", "parent_joint", "worst_bin", "worst_bin_spread_mm",
                                "worst_bin_shift_mm"], json_mode=False)
            rows = [{"hand": side, "digit": digit, "segments_mm": [round(v * 1000, 1) for v in r["segments_m"]],
                     "frames": r["frames"]} for side, digits in measured.hands.items() for digit, r in digits.items()]
            if rows:
                click.echo("\nfinger segments from the base, straight-digit frames:")
                print_table(rows, list(rows[0]), json_mode=False)
        result = {"skeleton_id": None, "calibration_id": None, "base_skeleton_id": measured.base_id,
                  "method": "median", "trial_id": who.trial_id, "subject_id": who.person_id, **who.method(),
                  "up": [round(float(v), 3) for v in cal.up], "up_from": "floor" if who.floor_z else "person",
                  "shoulder_centre": cal.shoulder_centre, **measure.shoulder_metrics(cal)}
        if not dry_run:
            result["skeleton_id"], result["calibration_id"] = measure.accept_measurement(
                session, registry, measured, name=name, accept=accept)
        result["seconds"] = round(time.perf_counter() - t_start, 1)
        if json_mode:
            sys.stdout.write(json.dumps({**result, "dimensions": dims, "keypoints": kps, "hands": measured.hands}) + "\n")
        else:
            click.echo("")
            for k, v in result.items():
                click.echo(f"{k}: {v}")
    finally:
        session.close()
        registry.close()


@subject_group.command("calibration-pose")
@click.argument("trial")
@click.option("--subject", default=None, help="Person of the capture (name or id). Default: the only one.")
@click.option("--sequence", "sequence_ref", default=None, help="Pose sequence (id or prefix). Default: as calibrate-body.")
@click.option("--skeleton", "skeleton_ref", default=None, help="Skeleton to pose. Default: that of the subject's "
              "accepted body calibration.")
@click.option("--exclude-camera", "exclude", multiple=True, help="Camera label to leave out (repeatable).")
@click.option("--fps", default=60.0, show_default=True, help="Poses per second.")
@click.option("--dry-run", is_flag=True, help="Fit and print; store nothing.")
@click.pass_obj
def cmd_calibration_pose(obj, trial, subject, sequence_ref, skeleton_ref, exclude, fps, dry_run):
    """Pose a subject's skeleton on every frame of a calibration trial.

    Stored as a tracking run named 'Calibration pose ...', usable wherever a tracking run is asked for
    (markers calibrate and propose, masks from pose).
    """
    from posetrak.subject import measure

    if not obj.get("session"):
        fail("--session / POSETRAK_SESSION_DB is required.")
    t_start = time.perf_counter()
    session = open_session(Path(obj["session"]))
    session.row_factory = sqlite3.Row
    registry = open_registry(Path(obj["registry"]))
    try:
        try:
            who = _trial_subject(session, obj["session"], trial, subject, sequence_ref, exclude)
            skeleton_id, skeleton_name, posed = measure.make_pose(session, registry, who, skeleton_ref, fps)
        except ValueError as exc:
            fail(str(exc) + ("; run calibrate-body --accept or give --skeleton"
                             if "accepted body calibration" in str(exc) else ""))
        result = {"run_id": None, "trial": who.trial_name, "subject": who.person_name, "skeleton": skeleton_name,
                  "range_s": [round(who.t0, 3), round(who.t1, 3)], "frames": len(posed.times),
                  "posed_frames": int(posed.valid.sum()), "keypoint_residual_mm": round(posed.residual_mm, 1)}
        if not dry_run:
            result["run_id"] = measure.store_pose(session, registry, who, skeleton_id, posed, fps)
        result["seconds"] = round(time.perf_counter() - t_start, 1)
        print_record(result, json_mode=obj.get("json_mode", False))
    finally:
        session.close()
        registry.close()


@subject_group.command("export-dimensions")
@click.argument("ref", metavar="CALIBRATION|PERSON")
@click.option("-o", "--output", "output", required=True, type=click.Path(dir_okay=False),
              help="JSON file to write.")
@click.pass_obj
def cmd_export_dimensions(obj, ref, output):
    """Write the dimensions file of an accepted body calibration.

    CALIBRATION is a result id (prefix); PERSON is a person's name, giving their newest accepted body result.
    """
    from posetrak.subject import dimensions

    if not obj.get("session"):
        fail("--session / POSETRAK_SESSION_DB is required.")
    session = open_session(Path(obj["session"]))
    registry = open_registry(Path(obj["registry"]))
    try:
        try:
            data = dimensions.export_dimensions(session, registry, dimensions.find_calibration(session, ref))
            dimensions.write_dimensions(output, data)
        except (OSError, ValueError) as exc:
            fail(str(exc))
        print_record({"output": str(output), "subject": data["subject"]["label"],
                      "calibration_id": data["subject"]["calibration_id"]}, json_mode=obj.get("json_mode", False))
    finally:
        session.close()
        registry.close()


@subject_group.command("fit-keypoints")
@click.option("--reference", "reference_ref", required=True, metavar="RUN",
              help="Tracking run that uses the dots but no keypoint (every keypoint marker gated off).")
@click.option("--start", "t0", type=float, default=None, help="Start of the time range (s); default: the run's.")
@click.option("--end", "t1", type=float, default=None, help="End of the time range (s); default: the run's.")
@click.option("--skip", "skip_s", type=float, default=3.0, show_default=True,
              help="Seconds left out at the start, where a run without keypoints settles from the rest pose.")
@click.option("--base", "bases", multiple=True, metavar="SKELETON",
              help="Skeleton to write a bias-corrected copy of (repeatable); default: the reference's skeleton.")
@click.option("--config", "config_ref", default=None, metavar="CONFIG",
              help="Tracker config to derive one with the fitted noise table from; without it no config is written.")
@click.option("--name", default=None, help="Name of the written skeletons and config. Default: from the reference.")
@click.option("--dry-run", is_flag=True, help="Fit and print; store nothing.")
@click.pass_obj
def cmd_fit_keypoints(obj, reference_ref, t0, t1, skip_s, bases, config_ref, name, dry_run):
    """Fit the pose model's keypoint biases and noise table from a dots-only tracking run.

    Writes, into the session, a copy of each --base skeleton with its keypoint markers moved by the fitted
    bias (in the parent joint frame), and with --config a tracker config whose keypoint_noise_model is the
    fitted table, with the reference it was fitted on recorded in it.
    """
    from posetrak.db.manage_config import edit_config
    from posetrak.db.manage_skeleton import import_skeleton_str
    from posetrak.subject import keypoint_errors as ke

    if not obj.get("session"):
        fail("--session / POSETRAK_SESSION_DB is required.")
    session = open_session(Path(obj["session"]))
    session.row_factory = sqlite3.Row
    try:
        run_id = resolve_id_prefix(session, "tracking_runs", reference_ref)
        fit, ref = ke.fit_keypoint_model(session, obj["session"], run_id, t0=t0, t1=t1, skip_s=skip_s)
        origin = ke.provenance(session, ref, skip_s)
        base_ids = [resolve_id_prefix(session, "skeletons", b) for b in bases] or [origin["reference_skeleton"]]
        config_id = resolve_id_prefix(session, "tracker_configs", config_ref) if config_ref else None
    except (OSError, ValueError, LookupError) as exc:
        fail(str(exc))
    label = name or f"keypoints fitted on run {run_id[:8]}"
    print_table(fit.rows, ["class", "confidence", "detections", "outliers %", "sigma px"],
                json_mode=obj.get("json_mode", False))
    bias_rows = [{"landmark": lm, "class": fit.model["keypoints"].get(lm, {}).get("class", ""),
                  "factor": fit.model["keypoints"].get(lm, {}).get("factor", ""),
                  "bias mm (parent joint frame)": " ".join(f"{v * 1000:+.1f}" for v in d)}
                 for lm, d in sorted(fit.bias.items())]
    print_table(bias_rows, list(bias_rows[0]) if bias_rows else ["landmark"], json_mode=obj.get("json_mode", False))
    if dry_run:
        return
    written = {"skeletons": {}, "tracker_config": None}
    for base_id in base_ids:
        base = session.execute("SELECT name, yaml_content FROM skeletons WHERE id = ?", (base_id,)).fetchone()
        text, moved = ke.corrected_skeleton(base["yaml_content"], ref, fit.bias, f"{base['name']} ({label})")
        new_id = import_skeleton_str(session, text, name=f"{base['name']} ({label})", parent_id=base_id,
                                     source="posetrak subject fit-keypoints",
                                     notes=json.dumps({"keypoint_bias_from": origin}))
        written["skeletons"][new_id] = {"base": base_id, "markers_moved": moved}
    if config_id:
        written["tracker_config"] = edit_config(session, config_id, keypoint_noise_model=ke.table_json(fit, origin),
                                                name=label, is_named=True)
    click.echo(json.dumps(written, indent=1))
