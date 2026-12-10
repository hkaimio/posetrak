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

from posetrak.cli._output import fail, print_table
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


def _resolve_subject(conn, capture_id: str, subject: str | None, candidates: list[sqlite3.Row]) -> str:
    persons = conn.execute("SELECT id, name FROM capture_persons WHERE capture_id = ?", (capture_id,)).fetchall()
    if subject:
        hit = [p["id"] for p in persons if subject in (p["id"], p["name"]) or p["id"].startswith(subject)]
        if len(hit) != 1:
            fail(f"subject {subject!r} matches {len(hit)} persons of the capture: "
                 + ", ".join(p["name"] for p in persons))
        return hit[0]
    ids = {c["capture_person_id"] for c in candidates if c["capture_person_id"]}
    if len(ids) != 1:
        fail("give --subject: the trial's pose sequences show " + (", ".join(sorted(ids)) or "no named person"))
    return ids.pop()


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


@subject_group.command("calibrate-body")
@click.argument("trial")
@click.option("--subject", default=None, help="Person of the capture (name or id). Default: the one the trial's "
              "pose sequence shows.")
@click.option("--sequence", "sequence_ref", default=None, help="Pose sequence (id or prefix). Default: the SOMA-77 "
              "sequence of the subject that covers most of the trial.")
@click.option("--base", default=None, help="Skeleton whose dimensions and keypoint offsets are calibrated. Default: "
              "the subject's default skeleton, else 'Default male'.")
@click.option("--use", "use_ref", default=None, help="Use this calibrated skeleton instead of measuring: only "
              "compare its keypoint distances with this trial's medians.")
@click.option("--method", type=click.Choice(["median", "bundle"]), default="median", show_default=True,
              help="median: median keypoint distances with the base skeleton's keypoint offsets. bundle: then a "
              "bundle adjustment of poses, dimensions and keypoint offsets with a Cauchy loss.")
@click.option("--exclude-camera", "exclude", multiple=True, help="Camera label to leave out (repeatable).")
@click.option("--name", default=None, help="Name of the new skeleton. Default: '<subject> body <trial>'.")
@click.option("--dry-run", is_flag=True, help="Measure and print; store nothing.")
@click.pass_obj
def cmd_calibrate_body(obj, trial, subject, sequence_ref, base, use_ref, method, exclude, name, dry_run):
    """Measure body dimensions and the keypoint model of a subject on a calibration trial.

    Stores a registry skeleton named for the subject (person_label set), copied into the session.
    """
    from posetrak.db.manage_skeleton import copy_skeleton, import_skeleton_str
    from posetrak.skeleton import body_calibration as bc

    if not obj.get("session"):
        fail("--session / POSETRAK_SESSION_DB is required.")
    t_start = time.perf_counter()
    session = open_session(Path(obj["session"]))
    session.row_factory = sqlite3.Row
    registry = open_registry(Path(obj["registry"]))
    try:
        trial_id = resolve_id_prefix(session, "trials", trial)
        tr = session.execute(
            "SELECT t.name, t.capture_id, t.time_start_s, t.time_end_s, c.extrinsic_calibration_id, c.session_id, "
            "e.floor FROM trials t JOIN captures c ON c.id = t.capture_id "
            "LEFT JOIN extrinsic_calibrations e ON e.id = c.extrinsic_calibration_id WHERE t.id = ?", (trial_id,)).fetchone()
        t0, t1 = tr["time_start_s"], tr["time_end_s"]
        candidates = session.execute(
            "SELECT s.id, s.time_start_s, s.time_end_s, sp.person_id, sp.capture_person_id "
            "FROM pose_observation_sequences s JOIN sequence_persons sp ON sp.sequence_id = s.id "
            "WHERE s.shot_id = ? AND s.pose_model LIKE 'soma77%' AND s.time_start_s < ? AND s.time_end_s > ? "
            "ORDER BY s.rowid DESC", (tr["capture_id"], t1, t0)).fetchall()
        subject_id = _resolve_subject(session, tr["capture_id"], subject, candidates)
        person = session.execute("SELECT name, default_skeleton_id FROM capture_persons WHERE id = ?",
                                 (subject_id,)).fetchone()
        if sequence_ref:
            seq_id = resolve_id_prefix(session, "pose_observation_sequences", sequence_ref)
            candidates = [c for c in candidates if c["id"] == seq_id]
        candidates = [c for c in candidates if c["capture_person_id"] == subject_id]
        if not candidates:
            fail(f"no SOMA-77 pose sequence of {person['name']} overlaps trial {tr['name']!r}")
        seq = max(candidates, key=lambda c: min(t1, c["time_end_s"]) - max(t0, c["time_start_s"]))
        t0, t1 = max(t0, seq["time_start_s"]), min(t1, seq["time_end_s"])

        cams = bc.load_cameras(obj["session"], tr["extrinsic_calibration_id"], tr["session_id"])
        unknown = set(exclude) - set(cams.labels)
        if unknown:
            fail(f"unknown camera {sorted(unknown)}; cameras: {', '.join(cams.labels)}")
        cams = cams.subset([i for i, lab in enumerate(cams.labels) if lab not in exclude])
        kp = bc.load_keypoints(session, seq["id"], seq["person_id"], cams, t0, t1)
        click.echo(f"trial {tr['name']} {t0:.1f}-{t1:.1f} s, sequence {seq['id'][:8]}, {person['name']}, "
                   f"cameras {', '.join(cams.labels)}", err=True)

        if use_ref:
            sid, sname, syaml = _find_skeleton(session, registry, use_ref)
            model = bc.BodyModel(yaml.safe_load(syaml), "soma77", set(kp.names))
            X = bc.triangulate_keypoints(kp, cams, model.names, model.min_conf)
            stats = bc.median_dimensions(model, X, kp.times)
            rest = model.rest_keypoint_lengths(np.ones(len(model.dims)))
            rows = [{"dimension": d.name, "trial_mm": round(stats[d.name].keypoint_median * 1000, 1),
                     "skeleton_mm": round(rest[d.name] * 1000, 1),
                     "difference_mm": round((stats[d.name].keypoint_median - rest[d.name]) * 1000, 1),
                     "chunk_spread_mm": round(stats[d.name].chunk_spread * 1000, 1)} for d in model.dims]
            click.echo(f"keypoint distances: this trial's medians against {sname} in its rest pose", err=True)
            print_table(rows, list(rows[0]), json_mode=obj.get("json_mode", False))
            return

        base_ref = base or person["default_skeleton_id"] or "Default male"
        base_id, base_name, base_yaml = _find_skeleton(session, registry, base_ref)
        skeleton = yaml.safe_load(base_yaml)
        cal = bc.calibrate(skeleton, kp, cams, bundle=(method == "bundle"),
                           up=np.array([0.0, 0.0, 1.0]) if tr["floor"] == 1 else None)
        defaults = cal.model.joint_lengths(np.ones(len(cal.model.dims)))
        dims = bc.dimension_rows(cal, defaults)
        kps = bc.keypoint_rows(cal)
        json_mode = obj.get("json_mode", False)
        if not json_mode:
            print_table(dims, list(dims[0]), json_mode=False)
            worst = sorted(kps, key=lambda r: -(r["worst_bin_spread_mm"] or 0))[:5]
            click.echo("\nkeypoints with the largest view spread:")
            print_table(worst, ["keypoint", "parent_joint", "offset_change_mm", "worst_bin", "worst_bin_spread_mm",
                                "worst_bin_shift_mm"], json_mode=False)
        new_id = None
        if not dry_run:
            label = name or f"{person['name']} body {tr['name']}"
            out_yaml = bc.calibrated_skeleton(skeleton, cal.model, cal.scales, cal.moffset, label)
            # The new skeleton's parent is the base, in both databases.
            if registry.execute("SELECT 1 FROM skeletons WHERE id = ?", (base_id,)).fetchone() is None:
                copy_skeleton(session, registry, base_id)
            copy_skeleton(registry, session, base_id)
            new_id = import_skeleton_str(
                registry, out_yaml, name=label, parent_id=base_id, person_label=person["name"],
                source="subject calibration",
                notes=f"{method} on trial {trial_id} ({t0:.1f}-{t1:.1f} s), sequence {seq['id']}")
            copy_skeleton(registry, session, new_id)
            session.commit()
            registry.commit()
        result = {"skeleton_id": new_id, "base_skeleton_id": base_id, "method": method, "trial_id": trial_id,
                  "sequence_id": seq["id"], "subject_id": subject_id, "cameras": cams.labels,
                  "up": [round(float(v), 3) for v in cal.up],
                  "up_from": "floor" if tr["floor"] == 1 else "person",
                  "seconds": round(time.perf_counter() - t_start, 1)}
        if cal.bundle:
            result["bundle"] = {"frames": cal.bundle.frames, "observations": cal.bundle.observations,
                                "evaluations": cal.bundle.nfev, "status": cal.bundle.status}
        if json_mode:
            sys.stdout.write(json.dumps({**result, "dimensions": dims, "keypoints": kps}) + "\n")
        else:
            click.echo("")
            for k, v in result.items():
                click.echo(f"{k}: {v}")
    finally:
        session.close()
        registry.close()
