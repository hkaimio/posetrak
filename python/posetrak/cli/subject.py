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
import numpy as np
import yaml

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
    click.echo(f"{result.frames} frames in {result.seconds:.1f} s" + ("" if no_save else f"; stored as {result.id}"))


def _find_skeleton(session, registry, ref: str) -> tuple[str, str, str]:
    """(id, name, yaml) of a skeleton given by id, name or id prefix, from the session or the registry."""
    for conn in (session, registry):
        try:
            sid = resolve_id_prefix(conn, "skeletons", ref)
        except ValueError:
            continue
        row = conn.execute("SELECT id, name, yaml_content FROM skeletons WHERE id = ?", (sid,)).fetchone()
        return row[0], row[1] or row[0][:12], row[2]
    fail(f"skeleton {ref!r} is in neither the session nor the registry")


def _copy_skeleton_chain(src, dst, skeleton_id: str) -> None:
    """Copy a skeleton and its parents (``parent_id``) from *src* into *dst* where missing."""
    from posetrak.db.manage_skeleton import copy_skeleton

    if skeleton_id is None or dst.execute("SELECT 1 FROM skeletons WHERE id = ?", (skeleton_id,)).fetchone():
        return
    _copy_skeleton_chain(src, dst, src.execute("SELECT parent_id FROM skeletons WHERE id = ?", (skeleton_id,)).fetchone()[0])
    copy_skeleton(src, dst, skeleton_id)


def _trial_subject_sequence(session, trial: str, subject: str | None, sequence_ref: str | None):
    """(trial id, trial row with its capture's calibration, person row, pose sequence row, start, end)."""
    from posetrak.subject.check import pose_sequence

    trial_id = resolve_id_prefix(session, "trials", trial)
    tr = session.execute(
        "SELECT t.*, c.extrinsic_calibration_id, c.session_id, e.floor FROM trials t "
        "JOIN captures c ON c.id = t.capture_id "
        "LEFT JOIN extrinsic_calibrations e ON e.id = c.extrinsic_calibration_id WHERE t.id = ?",
        (trial_id,)).fetchone()
    people = session.execute("SELECT id, name, default_skeleton_id FROM capture_persons WHERE capture_id = ? "
                             "ORDER BY name", (tr["capture_id"],)).fetchall()
    chosen = [p for p in people if subject is None or p["name"] == subject or p["id"].startswith(subject)]
    if len(chosen) != 1:
        fail(f"choose the person with --subject: {', '.join(p['name'] for p in people) or 'none in the capture'}")
    person = chosen[0]
    if sequence_ref:
        seq = session.execute(
            "SELECT s.id, s.time_start_s, s.time_end_s, s.detection_run_id, sp.person_id "
            "FROM pose_observation_sequences s JOIN sequence_persons sp ON sp.sequence_id = s.id "
            "AND ? IN (sp.subject_id, sp.capture_person_id) WHERE s.id = ?",
            (person["id"], resolve_id_prefix(session, "pose_observation_sequences", sequence_ref))).fetchone()
        if seq is None:
            fail(f"the sequence does not show {person['name']}")
    else:
        try:
            seq = pose_sequence(session, tr, person["id"])
        except ValueError as exc:
            fail(str(exc))
    t0, t1 = max(tr["time_start_s"], seq["time_start_s"]), min(tr["time_end_s"], seq["time_end_s"])
    return trial_id, tr, person, seq, t0, t1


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
@click.option("--method", type=click.Choice(["median", "bundle"]), default="median", show_default=True,
              help="median: median keypoint distances with the base skeleton's keypoint offsets. bundle: then a "
              "bundle adjustment of poses, dimensions and keypoint offsets with a Cauchy loss.")
@click.option("--exclude-camera", "exclude", multiple=True, help="Camera label to leave out (repeatable).")
@click.option("--name", default=None, help="Name of the new skeleton. Default: '<subject> body <trial>'.")
@click.option("--accept", is_flag=True, help="Store the result as accepted (as the window's Accept does).")
@click.option("--dry-run", is_flag=True, help="Measure and print; store nothing.")
@click.pass_obj
def cmd_calibrate_body(obj, trial, subject, sequence_ref, base, use_ref, use_session, method, exclude, name, accept,
                       dry_run):
    """Measure body dimensions and the keypoint model of a subject on a calibration trial.

    Stores a registry skeleton named for the subject (person_label set), copied into the session, a
    'body' row of subject_calibrations and its subject_keypoint_models rows.
    """
    from datetime import datetime, timezone

    from posetrak.db.manage_skeleton import import_skeleton_str
    from posetrak.markers.placements import base_of
    from posetrak.subject import body as bc
    from posetrak.subject.calibrations import add_result

    if not obj.get("session"):
        fail("--session / POSETRAK_SESSION_DB is required.")
    t_start = time.perf_counter()
    session = open_session(Path(obj["session"]))
    session.row_factory = sqlite3.Row
    registry = open_registry(Path(obj["registry"]))
    json_mode = obj.get("json_mode", False)
    try:
        trial_id, tr, person, seq, t0, t1 = _trial_subject_sequence(session, trial, subject, sequence_ref)

        cams = bc.load_cameras(obj["session"], tr["extrinsic_calibration_id"], tr["session_id"])
        unknown = set(exclude) - set(cams.labels)
        if unknown:
            fail(f"unknown camera {sorted(unknown)}; cameras: {', '.join(cams.labels)}")
        cams = cams.subset([i for i, lab in enumerate(cams.labels) if lab not in exclude])
        kp = bc.load_keypoints(session, seq["id"], seq["person_id"], cams, t0, t1)
        click.echo(f"trial {tr['name']} {t0:.1f}-{t1:.1f} s, sequence {seq['id'][:8]}, {person['name']}, "
                   f"cameras {', '.join(cams.labels)}", err=True)
        accepted_at = datetime.now(timezone.utc).isoformat() if accept else None
        common = {"trial_range_s": [t0, t1], "sequence_id": seq["id"], "cameras": cams.labels}

        if use_ref:
            sid, sname, syaml = _find_skeleton(session, registry, use_ref)
            source_conn = session
            source_id = bc.body_calibration_of_skeleton(session, sid)
            if source_id is None and use_session:
                source_conn = sqlite3.connect(f"file:{Path(use_session).as_posix()}?mode=ro", uri=True)
                source_id = bc.body_calibration_of_skeleton(source_conn, sid)
            if source_id is None:
                fail(f"no body calibration made {sname} in this session"
                     + (" or in --use-session" if use_session else "; give the session it was made in with --use-session"))
            models = bc.load_keypoint_models(source_conn, source_id)
            model = bc.BodyModel(yaml.safe_load(syaml), "soma77", set(kp.names))
            X = bc.triangulate_keypoints(kp, cams, model.names, model.min_conf)
            stats = bc.median_dimensions(model, X, kp.times)
            rest = model.rest_keypoint_lengths(np.ones(len(model.dims)))
            rows = [{"dimension": d.name, "trial_mm": round(stats[d.name].keypoint_median * 1000, 1),
                     "skeleton_mm": round(rest[d.name] * 1000, 1),
                     "difference_mm": round((stats[d.name].keypoint_median - rest[d.name]) * 1000, 1),
                     "chunk_spread_mm": round(stats[d.name].chunk_spread * 1000, 1)} for d in model.dims]
            click.echo(f"keypoint distances: this trial's medians against {sname} in its rest pose", err=True)
            print_table(rows, list(rows[0]), json_mode=json_mode)
            if dry_run:
                return
            _copy_skeleton_chain(registry, session, sid)
            session.commit()
            cid = add_result(session, person["id"], trial_id, "body",
                             method={"used_skeleton": sid, "source_session": use_session, **common},
                             metrics={"comparison": rows}, skeleton_id=sid, source_calibration_id=source_id,
                             pose_detection_run_id=seq["detection_run_id"], accepted_at=accepted_at)
            bc.store_keypoint_models(session, cid, models)
            click.echo(f"calibration_id: {cid}  (keypoint model of {len(models)} keypoints copied from "
                       f"{source_id})", err=True)
            return

        base_ref = base
        if base_ref is None and person["default_skeleton_id"]:
            # Without the default's dot slots: marker calibration needs a slot-free skeleton of these bones.
            base_ref = base_of(session, person["default_skeleton_id"], person["id"])
        base_ref = base_ref or "Default male"
        base_id, base_name, base_yaml = _find_skeleton(session, registry, base_ref)
        skeleton = yaml.safe_load(base_yaml)
        cal = bc.calibrate(skeleton, kp, cams, bundle=(method == "bundle"),
                           up=np.array([0.0, 0.0, 1.0]) if tr["floor"] == 1 else None)
        defaults = cal.model.joint_lengths(np.ones(len(cal.model.dims)))
        dims = bc.dimension_rows(cal, defaults)
        kps = bc.keypoint_rows(cal)
        if not json_mode:
            print_table(dims, list(dims[0]), json_mode=False)
            worst = sorted(kps, key=lambda r: -(r["worst_bin_spread_mm"] or 0))[:5]
            click.echo("\nkeypoints with the largest view spread:")
            print_table(worst, ["keypoint", "parent_joint", "offset_change_mm", "worst_bin", "worst_bin_spread_mm",
                                "worst_bin_shift_mm"], json_mode=False)
        result = {"skeleton_id": None, "calibration_id": None, "base_skeleton_id": base_id, "method": method,
                  "trial_id": trial_id, "subject_id": person["id"], **common,
                  "up": [round(float(v), 3) for v in cal.up], "up_from": "floor" if tr["floor"] == 1 else "person"}
        if cal.bundle:
            result["bundle"] = {"frames": cal.bundle.frames, "observations": cal.bundle.observations,
                                "evaluations": cal.bundle.nfev, "status": cal.bundle.status}
        if not dry_run:
            label = name or f"{person['name']} body {tr['name']}"
            out_yaml = bc.calibrated_skeleton(skeleton, cal.model, cal.scales, cal.moffset, label)
            # The new skeleton's parent is the base, in both databases.
            _copy_skeleton_chain(session, registry, base_id)
            _copy_skeleton_chain(registry, session, base_id)
            new_id = import_skeleton_str(
                registry, out_yaml, name=label, parent_id=base_id, person_label=person["name"],
                source="subject calibration",
                notes=f"{method} on trial {trial_id} ({t0:.1f}-{t1:.1f} s), sequence {seq['id']}")
            registry.commit()
            _copy_skeleton_chain(registry, session, new_id)
            session.commit()
            method_json = {k: v for k, v in result.items() if k not in ("skeleton_id", "calibration_id", "trial_id",
                                                                       "subject_id")}
            cid = add_result(session, person["id"], trial_id, "body", method=method_json,
                             metrics={"dimensions": dims}, skeleton_id=new_id,
                             pose_detection_run_id=seq["detection_run_id"], accepted_at=accepted_at)
            bc.store_keypoint_models(session, cid, cal.keypoints)
            result.update(skeleton_id=new_id, calibration_id=cid)
        result["seconds"] = round(time.perf_counter() - t_start, 1)
        if json_mode:
            sys.stdout.write(json.dumps({**result, "dimensions": dims, "keypoints": kps}) + "\n")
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
    from posetrak.subject import body as bc
    from posetrak.subject.calibrations import accepted_calibration
    from posetrak.subject.pose import fit_pose, store_pose_run

    if not obj.get("session"):
        fail("--session / POSETRAK_SESSION_DB is required.")
    t_start = time.perf_counter()
    session = open_session(Path(obj["session"]))
    session.row_factory = sqlite3.Row
    registry = open_registry(Path(obj["registry"]))
    try:
        trial_id, tr, person, seq, t0, t1 = _trial_subject_sequence(session, trial, subject, sequence_ref)
        if skeleton_ref is None:
            accepted = accepted_calibration(session, person["id"], "body")
            if accepted is None:
                fail(f"{person['name']} has no accepted body calibration; run calibrate-body --accept or give "
                     "--skeleton")
            skeleton_ref = accepted["skeleton_id"]
        skeleton_id, skeleton_name, skeleton_yaml = _find_skeleton(session, registry, skeleton_ref)
        cams = bc.load_cameras(obj["session"], tr["extrinsic_calibration_id"], tr["session_id"])
        unknown = set(exclude) - set(cams.labels)
        if unknown:
            fail(f"unknown camera {sorted(unknown)}; cameras: {', '.join(cams.labels)}")
        cams = cams.subset([i for i, lab in enumerate(cams.labels) if lab not in exclude])
        kp = bc.load_keypoints(session, seq["id"], seq["person_id"], cams, t0, t1, fps)
        try:
            pose = fit_pose(skeleton_yaml, kp, cams)
        except ValueError as exc:
            fail(str(exc))
        result = {"run_id": None, "trial": tr["name"], "subject": person["name"], "skeleton": skeleton_name,
                  "range_s": [round(t0, 3), round(t1, 3)], "frames": len(pose.times),
                  "posed_frames": int(pose.valid.sum()), "keypoint_residual_mm": round(pose.residual_mm, 1)}
        if not dry_run:
            _copy_skeleton_chain(registry, session, skeleton_id)
            session.commit()
            result["run_id"] = store_pose_run(
                session, pose, sequence_id=seq["id"], person_id=seq["person_id"], subject_id=person["id"],
                skeleton_id=skeleton_id, trial_id=trial_id, extrinsic_calibration_id=tr["extrinsic_calibration_id"],
                camera_labels=cams.labels, name=f"Calibration pose {person['name']} {tr['name']}",
                notes=f"{int(pose.valid.sum())} of {len(pose.times)} frames posed at {fps:g} per second")
        result["seconds"] = round(time.perf_counter() - t_start, 1)
        print_record(result, json_mode=obj.get("json_mode", False))
    finally:
        session.close()
        registry.close()
