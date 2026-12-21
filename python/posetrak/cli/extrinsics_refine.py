# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0
"""``posetrak extrinsics refine``: a capture's cameras refined from what tracking runs observed."""

from __future__ import annotations

import sqlite3

import click

from posetrak.calibration.camera_refinement import (
    METHOD, Priors, capture_cameras, refine_cameras, run_point_groups, store_refinement, wand_point_groups,
)
from posetrak.cli._calibration import consent_options, give_capture
from posetrak.cli.session import _open_registry, _open_session_required, _resolve, extrinsics_group
from posetrak.db.db import set_capture_video_intrinsics


def _echo_residuals(title, before, after):
    """Print residuals before and after side by side.

    Args:
        title: Heading of the table.
        before: Residuals of the starting cameras.
        after: Residuals of the refined cameras.
    """
    click.echo(f"\n{title} (leave-one-camera-out, observed minus projected, px)")
    click.echo(f"  {'camera':16s} {'kind':5s} {'n':>6s}  {'before mean x, y':>17s} {'rms':>5s}"
               f"   {'after mean x, y':>16s} {'rms':>5s}")
    after_by = {(r.label, r.kind): r for r in after}
    for b in before:
        a = after_by.get((b.label, b.kind))
        line = (f"  {b.label:16s} {b.kind:5s} {b.n:6d}  ({b.mean_px[0]:+6.2f}, {b.mean_px[1]:+6.2f}) "
                f"{b.rms_px:5.2f}")
        if a is not None:
            line += f"   ({a.mean_px[0]:+6.2f}, {a.mean_px[1]:+6.2f}) {a.rms_px:5.2f}"
        click.echo(line)


@extrinsics_group.command("refine")
@click.option("--capture", required=True, metavar="ID_OR_PREFIX", help="Capture number, id or unique id prefix")
@click.option("--run", "runs", multiple=True, required=True, metavar="ID_OR_PREFIX",
              help="tracking_runs.id whose observations are fitted; repeat for several runs. All must have "
                   "used the same calibration, which is the one refined.")
@click.option("--check-run", "check_runs", multiple=True, metavar="ID_OR_PREFIX",
              help="tracking_runs.id held out of the fit, whose residuals are reported before and after.")
@click.option("--marker", "markers", multiple=True, metavar="PATTERN",
              help="Use only markers whose name matches this shell pattern; repeat for several. "
                   "Default: every marker.")
@click.option("--lens", "lens_options", multiple=True, metavar="LABEL=ID_OR_PREFIX",
              help="Lens calibration (intrinsics_calibrations.id) the runs used for a camera, where neither "
                   "the calibration nor the capture says it; repeat for several cameras.")
@click.option("--every", default=24, show_default=True, help="Use every n-th tracker step.")
@click.option("--min-cameras", default=3, show_default=True,
              help="Least cameras that must have seen a point for it to be used.")
@click.option("--wand-corners", type=click.Path(exists=True, dir_okay=False),
              help='JSON file of wand corners, {"groups": [{"<camera label>": [u, v], ...}, ...]} in raw '
                   "image pixels, fitted with the run's points; they carry the wand's metric scale.")
@click.option("--wand-weight", default=3.0, show_default=True, help="Weight of a wand corner against a point.")
@click.option("--rotation-prior", default=2.0, show_default=True,
              help="Standard deviation of each camera's rotation change, degrees; 0 holds rotations fixed.")
@click.option("--centre-prior", default=0.05, show_default=True,
              help="Standard deviation of each coordinate of each camera centre's change, metres; 0 holds "
                   "the centres fixed.")
@click.option("--focal-prior", default=0.02, show_default=True,
              help="Standard deviation of each camera's relative focal-length change; 0 holds the focal "
                   "lengths fixed.")
@click.option("--loss-px", default=3.0, show_default=True,
              help="Scale of the robust loss on a reprojection error, pixels.")
@click.option("--max-evaluations", default=400, show_default=True, help="Most solver evaluations.")
@click.option("--dry-run", is_flag=True, help="Fit and report without storing anything.")
@click.option("--use", "use", is_flag=True,
              help="Make the capture use the new calibration and its lens calibrations at once.")
@consent_options
@click.pass_obj
def extrinsics_refine(obj, capture, runs, check_runs, markers, lens_options, every, min_cameras, wand_corners,
                      wand_weight, rotation_prior, centre_prior, focal_prior, loss_px, max_evaluations, dry_run, use,
                      **consent):
    """Refine a capture's cameras from the observations of tracking runs.

    Fits each camera's rotation, centre and focal length, with a prior on each, to the points the runs
    observed in several cameras (and optionally wand corners), and stores the result as a new calibration
    with new lens calibrations for the changed focal lengths. Nothing existing is changed. Prints each
    camera's change and its leave-one-camera-out residuals before and after.
    """
    conn = _open_session_required(obj)
    try:
        capture_id = _resolve(conn, "captures", capture)
        run_ids = [_resolve(conn, "tracking_runs", r) for r in runs]
        check_ids = [_resolve(conn, "tracking_runs", r) for r in check_runs]
        bases = {conn.execute("SELECT extrinsic_calibration_id FROM tracking_runs WHERE id = ?",
                              (r,)).fetchone()[0] for r in run_ids + check_ids}
        if len(bases) != 1:
            raise click.ClickException(f"the runs used {len(bases)} different calibrations; refine one at a time")
        base = bases.pop()
        lenses = {}
        for value in lens_options:
            label, sep, lens = value.partition("=")
            if not sep:
                raise click.UsageError(f"--lens must be LABEL=ID, got {value!r}")
            lenses[label] = _resolve(conn, "intrinsics_calibrations", lens)
        cameras = capture_cameras(conn, capture_id, base, lenses)
        current = dict(conn.execute(
            "SELECT ci.label, v.intrinsics_calibration_id FROM capture_videos v"
            " JOIN camera_instances ci ON ci.id = v.camera_instance_id WHERE v.shot_id = ?", (capture_id,)))
        for label, cam in cameras.items():
            if current.get(label) not in (None, cam.intrinsics_id):
                click.echo(f"{label}: lens calibration {cam.intrinsics_id} of {base}, not {current[label]} "
                           "that the capture uses now")
        if len(cameras) < 2:
            raise click.ClickException(f"calibration {base} places {len(cameras)} camera(s) of the capture")
        groups = [g for r in run_ids
                  for g in run_point_groups(conn, r, every=every, min_cameras=min_cameras, markers=markers)]
        if wand_corners:
            groups += wand_point_groups(wand_corners, cameras, weight=wand_weight)
        held_out = {r: run_point_groups(conn, r, every=every, min_cameras=min_cameras, markers=markers)
                    for r in check_ids}
        click.echo(f"Refining {base} on {len(cameras)} cameras: {sum(g.kind == 'run' for g in groups)} run "
                   f"points, {sum(g.kind == 'wand' for g in groups)} wand corners")
        priors = Priors(rotation_prior, centre_prior, focal_prior)
        try:
            result = refine_cameras({k: c.camera for k, c in cameras.items()}, groups, priors=priors,
                                    loss_px=loss_px, max_evaluations=max_evaluations, held_out=held_out)
        except ValueError as exc:
            raise click.ClickException(str(exc)) from exc

        click.echo(f"\n  {'camera':16s} {'rotation':>9s} {'centre shift mm (x, y, z)':>27s} {'focal':>8s}")
        for label, change in result.changes.items():
            d = change.centre_shift_m * 1000
            click.echo(f"  {label:16s} {change.rotation_deg:8.3f}° ({d[0]:+7.1f}, {d[1]:+7.1f}, {d[2]:+7.1f})"
                       f" {change.focal_scale:8.4f}")
        _echo_residuals("Fitted points", result.before, result.after)
        for run, (before, after) in result.held_out.items():
            _echo_residuals(f"Held-out run {run}", before, after)
        if dry_run:
            return

        registry = _open_registry(obj)
        try:
            inputs = {"runs": run_ids, "lenses": lenses, "check_runs": check_ids, "markers": list(markers),
                      "every": every, "min_cameras": min_cameras, "wand_corners": wand_corners,
                      "wand_weight": wand_weight if wand_corners else None,
                      "priors": {"rotation_deg": rotation_prior, "centre_m": centre_prior, "focal": focal_prior},
                      "loss_px": loss_px, "evaluations": result.evaluations}
            stored = store_refinement(conn, registry, capture_id=capture_id, base_calibration_id=base,
                                      cameras=cameras, result=result, inputs=inputs, method=METHOD)
            click.echo(f"\nStored calibration {stored.calibration_id} (method {METHOD}).")
            for label, lens_id in stored.lens_ids.items():
                click.echo(f"  lens calibration of {label}: {lens_id}")
            # Every camera's lens calibration that goes with the new calibration, where the capture uses another.
            attach = {label: stored.lens_ids.get(label, cam.intrinsics_id) for label, cam in cameras.items()}
            attach = {label: lens for label, lens in attach.items() if current.get(label) != lens}
            if use:
                # The calibration first: a missing confirmation then leaves the capture as it was.
                give_capture(conn, capture_id, stored.calibration_id, stored=True, **consent)
                for label, lens_id in attach.items():
                    set_capture_video_intrinsics(conn, registry, capture_id, cameras[label].camera_instance_id,
                                                 lens_id)
                click.echo(f"Capture {capture_id} uses {stored.calibration_id} and its lens calibrations.")
            else:
                click.echo("Use it with:")
                for label, lens_id in attach.items():
                    click.echo(f"  posetrak capture set-intrinsics {capture_id} {label} {lens_id}")
                click.echo(f"  posetrak extrinsics use {stored.calibration_id} --capture {capture_id} --replace"
                           + (" --allow-provisional" if stored.lens_ids else ""))
        except (ValueError, sqlite3.Error) as exc:
            raise click.ClickException(str(exc)) from exc
        finally:
            registry.close()
    finally:
        conn.close()
