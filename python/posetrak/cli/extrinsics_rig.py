# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""Marker-body-based extrinsics commands: anchor-rig, reanchor, box-video.

See docs/roadmap/features/extrinsics-improvements/
extrinsics-improvements-design.md, section 9 (Tier A/B) and section 10.
These commands replace the throwaway prototype scripts
(``tools/test_rig_anchor_capture1.py``, ``tools/test_reanchor_capture2.py``)
that validated the underlying mechanism against real footage (see
status.md, 2026-08-11/12) -- everything solver-facing here is already
implemented and tested in ``fiducial_markers.py``/``extrinsics_solver.py``;
this module is only the CLI plumbing (frame reading, camera/intrinsics
resolution, DB persistence) around that already-validated core.

Adds commands to the existing ``extrinsics`` group (defined in
``posetrak.cli.session``) rather than creating a new top-level group.
"""

from __future__ import annotations

import math
import sqlite3
import struct
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import click
import yaml

from posetrak.detection.frame_source import iter_frames

from app.setup.box_video import (
    BoxVideoError,
    BoxVideoParams,
    calibrate_from_box_video,
    format_report,
)
from app.setup.extrinsics_solver import (
    CamCalibState,
    MarkerGroup,
    run_calibration,
    write_extrinsics_to_db,
)
from app.setup.fiducial_markers import (
    ArucoDetector,
    MarkerRigDetector,
    anchor_from_marker_rig,
    load_marker_body_yaml,
    merge_detections_into_groups,
)

from posetrak.db.manage_marker_body import (
    copy_marker_body_to_session,
    delete_scene_marker_body,
    import_marker_body_str,
    list_scene_marker_bodies,
    list_scene_marker_group_names,
    upsert_scene_marker_body,
)
from posetrak.cli.session import extrinsics_group, _open_session_required, _open_registry, _resolve, _session_row_id
from posetrak.cli._output import print_table
from posetrak.cli._calibration import consent_options, give_capture
from posetrak.db.calibrations import CalibrationOrigin, calibration_for_capture
from posetrak.calibration.wand_extrinsics import (
    WandCalibrationRefusal,
    analyze_wand_capture,
    quality_text,
    recompose_floor,
)
from posetrak.calibration.wand_ground_frame import GroundFrameRefusal, floor_check_coverage
from posetrak.calibration.session_cameras import load_camera_states
from posetrak.calibration.turned_camera import estimate_turn, store_turned
from posetrak.db.intrinsics import resolve_intrinsics
from posetrak.db.wand_candidates import apply_wand_candidate, store_wand_candidate


def _parse_wand_tape_baselines(values):
    baselines = {}
    for raw in values:
        try:
            pair, distance_text = raw.split("=", 1)
            labels = pair.split("/")
            distance = float(distance_text)
        except (ValueError, TypeError):
            raise click.BadParameter("expected CAMERA_A/CAMERA_B=METRES") from None
        if (len(labels) != 2 or not all(labels) or labels[0] == labels[1]
                or not math.isfinite(distance) or distance <= 0):
            raise click.BadParameter("expected distinct camera labels and a positive finite distance")
        key = "/".join(sorted(labels))
        if key in baselines:
            raise click.BadParameter(f"duplicate baseline for {key}")
        baselines[key] = distance
    return baselines


# ---------------------------------------------------------------------------
# Camera spec parsing (shared by both commands)
# ---------------------------------------------------------------------------


@dataclass
class _CameraSpec:
    label: str
    camera_mode: str | None
    video_path: str
    frame_idx: int


def _parse_camera_spec(raw: str) -> _CameraSpec:
    # "|"-separated, not ":" -- a Windows drive letter ("D:/...") makes ":"
    # unusable as the field separator for video_path.
    parts = raw.split("|")
    if len(parts) != 4:
        raise click.UsageError(
            f"--camera must be 'label|camera_mode|video_path|frame_idx', got {raw!r}"
        )
    label, mode, video_path, frame_idx = parts
    try:
        idx = int(frame_idx)
    except ValueError:
        raise click.UsageError(f"--camera frame_idx must be an integer, got {frame_idx!r}")
    return _CameraSpec(label=label, camera_mode=mode or None, video_path=video_path, frame_idx=idx)


def _read_one_frame(path: str, frame_idx: int) -> np.ndarray:
    for _, img in iter_frames(path, frame_idx, frame_idx + 1):
        return img
    raise click.ClickException(f"Could not read frame {frame_idx} from {path}")


def _resolve_intrinsics(conn: sqlite3.Connection, camera_label: str, camera_mode: str | None) -> dict:
    """Resolve one camera_instances.label (+ optional camera_mode substring)
    to K/K_orig/dist/fisheye, from whichever DB *conn* is (session DBs
    mirror camera_modes/intrinsics_calibrations from the registry, so no
    separate registry connection is needed here).

    Deliberately does not silently pick a calibration when a camera model
    has more than one recording mode -- see fiducial_markers.load_rig_config
    era prototype (characterize_rig_from_video.py's _load_intrinsics) for
    the live bug this guards against (an ACE2 Pro's "MEGA mode" vs
    "4K 120 fps linear" modes are genuinely different FOV/distortion
    profiles, not just different resolutions).
    """
    old_factory = conn.row_factory
    conn.row_factory = sqlite3.Row
    try:
        modes = conn.execute(
            """
            SELECT cm.id, cm.width_px, cm.height_px, cm.nominal_fps, cm.notes,
                   cm.default_intrinsics_calibration_id
            FROM camera_instances ci
            JOIN camera_modes cm ON cm.camera_model_id = ci.camera_model_id
            WHERE ci.label = ?
            """,
            (camera_label,),
        ).fetchall()
        if not modes:
            raise click.ClickException(
                f"No camera_modes found for camera_instances.label={camera_label!r}"
            )
        if camera_mode:
            needle = camera_mode.lower()
            modes = [m for m in modes if needle in (m["notes"] or "").lower()]
        if len(modes) != 1:
            lines = "\n".join(
                f"  id={m['id']}  {m['width_px']}x{m['height_px']}@{m['nominal_fps']}fps  "
                f"notes={m['notes']!r}"
                for m in modes
            )
            raise click.ClickException(
                f"{camera_label!r} has {len(modes)} matching camera_modes for "
                f"camera_mode={camera_mode!r} (need exactly 1). Candidates:\n{lines}"
            )
        mode = modes[0]
        calib_id = mode["default_intrinsics_calibration_id"]
        row = None
        if calib_id is not None:
            row = conn.execute(
                "SELECT * FROM intrinsics_calibrations WHERE id = ?", (calib_id,)
            ).fetchone()
        if row is None:
            row = conn.execute(
                "SELECT * FROM intrinsics_calibrations WHERE camera_mode_id = ? "
                "ORDER BY calibrated_at DESC LIMIT 1",
                (mode["id"],),
            ).fetchone()
        if row is None:
            raise click.ClickException(
                f"camera_modes.id={mode['id']} ({mode['notes']!r}) has no intrinsics_calibrations"
            )
    finally:
        conn.row_factory = old_factory

    return resolve_intrinsics(row)


def _label_to_instance_id(conn: sqlite3.Connection) -> dict[str, str]:
    old_factory = conn.row_factory
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute("SELECT id, label FROM camera_instances").fetchall()
    finally:
        conn.row_factory = old_factory
    return {r["label"]: r["id"] for r in rows}


# ---------------------------------------------------------------------------
# anchor-rig
# ---------------------------------------------------------------------------


@extrinsics_group.command("anchor-rig")
@click.option("--session-id", "session_row", default=None, metavar="UUID",
              help="mocap_sessions.id; only needed when the database has more than one")
@click.option("--marker-body", required=True, metavar="ID_OR_PREFIX",
              help="marker_body_definitions.id (or prefix) for the calibration rig")
@click.option("--camera", "cameras", multiple=True, required=True, metavar="SPEC",
              help="'label|camera_mode|video_path|frame_idx' (repeatable, one per camera)")
@click.option("--rig-dict", default="DICT_4X4_50", show_default=True)
@click.option("--scattered-dict", default="DICT_5X5_50", show_default=True,
              help="Dictionary for ordinary scattered scene tags (Tier B), if any")
@click.option("--tag-size", type=float, default=None, metavar="METRES",
              help="Physical side length of scattered tags. Without this, scattered tags "
                   "still help the solve as free correspondences but their poses cannot be "
                   "persisted to scene_marker_bodies (no known local geometry to solve for).")
@click.option("--min-marker-perimeter-rate", type=float, default=0.01, show_default=True)
@click.option("--method", default="rig-anchor", show_default=True)
@click.option("--capture", default=None, metavar="UUID",
              help="Capture number, id or unique id prefix to link (sets extrinsic_calibration_id)")
@click.option("--name", "group_name", required=True, metavar="NAME",
              help="Name grouping this room's scene markers (e.g. 'room7') so a later "
                   "capture can pick it by name via 'reanchor --name' or the GUI's "
                   "\"Load Markers…\". Required -- matches the GUI's Save Markers flow, "
                   "which always asks for a name (see extrinsics-ux-redesign.md, UX Phase 5).")
@consent_options
@click.pass_obj
def extrinsics_anchor_rig(
    obj: dict,
    session_row: str | None,
    marker_body: str,
    cameras: tuple[str, ...],
    rig_dict: str,
    scattered_dict: str,
    tag_size: float | None,
    min_marker_perimeter_rate: float,
    method: str,
    capture: str | None,
    group_name: str,
    **consent: bool,
) -> None:
    """Anchor a capture's cameras from a portable calibration rig.

    Detects the named marker body (a rig, section 10) across the given
    cameras/frames, uses it to fix the world frame (no per-camera solvePnP
    ambiguity -- a rig's markers are non-coplanar by design, see
    anchor_from_marker_rig), solves the cameras, and writes the result
    straight to extrinsic_calibrations/extrinsic_entries -- the same
    write path the GUI uses (write_extrinsics_to_db), not a TOML
    round-trip. Also upserts the rig's own anchor pose (identity, by
    construction) and any sized scattered tags into scene_marker_bodies.
    """
    conn = _open_session_required(obj)
    try:
        session_id = _session_row_id(conn, session_row)
        body_id = _resolve(conn, "marker_body_definitions", marker_body)
        body_row = conn.execute(
            "SELECT yaml_content FROM marker_body_definitions WHERE id = ?", (body_id,)
        ).fetchone()
        if body_row is None:
            raise click.ClickException(f"Marker body not found: {marker_body}")
        rig_config = load_marker_body_yaml(body_row[0], rig_id=body_id)

        specs = [_parse_camera_spec(c) for c in cameras]
        label_to_instance = _label_to_instance_id(conn)

        rig_detector = MarkerRigDetector(
            rig_config, dictionary=rig_dict, min_marker_perimeter_rate=min_marker_perimeter_rate,
        )
        scattered_detector = ArucoDetector(
            dictionary=scattered_dict, min_marker_perimeter_rate=min_marker_perimeter_rate,
        )

        states: list[CamCalibState] = []
        rig_detections_by_camera: dict[str, list] = {}
        scattered_groups: dict[str, MarkerGroup] = {}

        for spec in specs:
            intr = _resolve_intrinsics(conn, spec.label, spec.camera_mode)
            img = _read_one_frame(spec.video_path, spec.frame_idx)
            states.append(CamCalibState(
                video_id=spec.label, label=spec.label,
                K=intr["K"], K_orig=intr["K_orig"], dist=intr["dist"], fisheye=intr["fisheye"],
                image=img,
            ))
            rig_dets = rig_detector.detect(img, video_id=spec.label, frame_idx=spec.frame_idx)
            rig_detections_by_camera[spec.label] = rig_dets
            scattered_dets = scattered_detector.detect(img, video_id=spec.label, frame_idx=spec.frame_idx)
            merge_detections_into_groups(
                scattered_dets, scattered_groups, size=tag_size, dictionary=scattered_dict
            )
            click.echo(f"{spec.label}: {len(rig_dets)} rig marker(s), "
                       f"{len(scattered_dets)} scattered tag detection(s)")

        cps = anchor_from_marker_rig(rig_detections_by_camera, rig_config)
        if not cps:
            raise click.ClickException(
                "Rig was not detected in any camera -- cannot anchor. Check --rig-dict and "
                "--min-marker-perimeter-rate, or that the rig is actually visible."
            )

        result = run_calibration(
            states, control_points=cps, marker_groups=list(scattered_groups.values()),
            cp_only=False,
        )
        if result.unsolved:
            click.echo(f"WARNING: {len(result.unsolved)} camera(s) unsolved: {result.unsolved}",
                       err=True)

        capture_id = _resolve(conn, "captures", capture) if capture else None
        calib_id = write_extrinsics_to_db(
            result, conn, session_id, label_to_instance, method=method,
            origin=CalibrationOrigin(capture_id))

        # The rig defines the world frame for this solve, by construction --
        # its own anchor pose is the identity transform (see
        # anchor_from_marker_rig's docstring).
        upsert_scene_marker_body(
            conn, session_id, label=f"rig:{rig_config.rig_id}",
            R=np.eye(3), t=np.zeros(3), group_name=group_name,
            marker_body_definition_id=body_id, is_primary_anchor=True,
            source_extrinsic_calibration_id=calib_id,
        )

        n_tags_saved = 0
        if tag_size is not None:
            for marker_id, pose in result.marker_poses.items():
                R, _ = cv2.Rodrigues(pose.rvec)
                upsert_scene_marker_body(
                    conn, session_id, label=f"tag:{marker_id}", group_name=group_name,
                    R=R, t=pose.tvec,
                    marker_type="aruco", dictionary=scattered_dict, marker_id=marker_id,
                    marker_size=pose.size, source_extrinsic_calibration_id=calib_id,
                )
                n_tags_saved += 1
        elif scattered_groups:
            click.echo(
                f"NOTE: {len(scattered_groups)} scattered tag(s) detected but --tag-size not "
                f"given -- they helped the solve but were not persisted to scene_marker_bodies."
            )

        click.echo(f"\nextrinsic_calibration_id: {calib_id}")
        for s in result.cameras.values():
            if s.R is None:
                continue
            C = -s.R.T @ s.t.flatten()
            click.echo(f"  {s.label:20s}  ({C[0]:+.3f}, {C[1]:+.3f}, {C[2]:+.3f})")
        click.echo(f"scene_marker_bodies: 1 rig anchor + {n_tags_saved} tag(s) saved")
        if capture_id:
            give_capture(conn, capture_id, calib_id, stored=True, **consent)
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# box-video
# ---------------------------------------------------------------------------


@extrinsics_group.command("box-video")
@click.option("--capture", required=True, metavar="UUID", help="Capture number, id or unique id prefix; its videos must be synchronised")
@click.option("--marker-body", required=True, metavar="ID_OR_PREFIX",
              help="marker_body_definitions.id (or prefix) of the calibration box")
@click.option("--reference-camera", required=True, metavar="LABEL",
              help="camera_instances.label scanned for moments when the box is at rest")
@click.option("--start", "time_start", type=float, default=6.0, show_default=True, metavar="SECONDS",
              help="Start of the scanned range on the synchronised timeline")
@click.option("--end", "time_end", type=float, default=33.0, show_default=True, metavar="SECONDS",
              help="End of the scanned range; the box must be set down inside it")
@click.option("--rig-dict", default="DICT_4X4_50", show_default=True,
              help="ArUco dictionary for box markers whose body definition names none")
@click.option("--min-marker-perimeter-rate", type=float, default=0.01, show_default=True)
@click.option("--world-z-offset", type=float, default=0.0, show_default=True, metavar="METRES",
              help="Added to the box's Z so that world Z=0 is e.g. the floor below the box's "
                   "reference marker")
@click.option("--exclude-window-ts", default="", metavar="SECONDS,SECONDS",
              help="Synchronised-timeline times of stationary windows to drop (nearest window "
                   "within 0.5 s); take them from a previous run's window list")
@click.option("--min-window-corners", type=int, default=8, show_default=True,
              help="Windows with fewer detected box corners (all cameras together) are dropped")
@click.option("--max-median-error", type=float, default=5.0, show_default=True, metavar="PX",
              help="The calibration fails when any camera's median reprojection error exceeds this, "
                   "or its 90th-percentile error four times this")
@click.option("--residuals", "residuals_csv", type=click.Path(dir_okay=False), default=None,
              help="Write every box-corner observation's reprojection error to this CSV file")
@click.option("--store", "write", is_flag=True,
              help="Store the calibration as a new extrinsic_calibrations row and link it to the "
                   "capture. Without it nothing is written (dry run).")
@click.option("--method", default="moving-box-anchor", show_default=True)
@consent_options
@click.pass_obj
def extrinsics_box_video(
    obj: dict,
    capture: str,
    marker_body: str,
    reference_camera: str,
    time_start: float,
    time_end: float,
    rig_dict: str,
    min_marker_perimeter_rate: float,
    world_z_offset: float,
    exclude_window_ts: str,
    min_window_corners: int,
    max_median_error: float,
    residuals_csv: str | None,
    write: bool,
    method: str,
    **consent: bool,
) -> None:
    """Calibrate a capture's cameras from a video of a handheld calibration box.

    The box is carried through the scene in view of all cameras and set down.
    Moments when it is at rest in the reference camera are looked up in every
    camera through the capture's sync table; the window seen by the most
    cameras fixes the world frame, which is then aligned to the box's final
    rest position. A per-camera error table is always printed. Exit status is
    non-zero, and nothing is written, when any camera is unsolved, has no box
    observations, or has a median reprojection error above --max-median-error or a
    90th-percentile error above four times it.
    """
    conn = _open_session_required(obj)
    try:
        capture_id = _resolve(conn, "captures", capture)
        session_id = conn.execute(
            "SELECT session_id FROM captures WHERE id = ?", (capture_id,)
        ).fetchone()[0]
        body_id = _resolve(conn, "marker_body_definitions", marker_body)
        config = load_marker_body_yaml(
            conn.execute("SELECT yaml_content FROM marker_body_definitions WHERE id = ?",
                         (body_id,)).fetchone()[0],
            rig_id=body_id,
        )
        try:
            exclude = [float(t) for t in exclude_window_ts.split(",") if t.strip()]
        except ValueError:
            raise click.UsageError(f"--exclude-window-ts must be comma-separated numbers: {exclude_window_ts!r}")
        params = BoxVideoParams(
            reference_camera=reference_camera, time_start_s=time_start, time_end_s=time_end,
            min_marker_perimeter_rate=min_marker_perimeter_rate, rig_dict=rig_dict,
            world_z_offset=world_z_offset, exclude_window_ts=exclude,
            min_window_corners=min_window_corners, max_median_error_px=max_median_error,
        )
        try:
            res = calibrate_from_box_video(conn, capture_id, config, params, progress=click.echo)
        except BoxVideoError as exc:
            raise click.ClickException(str(exc))

        click.echo("\n" + format_report(res))
        if residuals_csv:
            with open(residuals_csv, "w", encoding="utf-8") as f:
                f.write("corner,camera,error_px\n")
                f.writelines(f"{n},{c},{e:.3f}\n" for n, c, e in res.residuals)
        if not res.ok:
            raise SystemExit(1)

        for s in res.calibration.cameras.values():
            C = -s.R.T @ s.t.flatten()
            click.echo(f"  {s.label:22s} ({C[0]:+.3f}, {C[1]:+.3f}, {C[2]:+.3f})")
        if write:
            calib_id = write_extrinsics_to_db(
                res.calibration, conn, session_id, _label_to_instance_id(conn), method=method,
                origin=CalibrationOrigin(capture_id, params.time_start_s, params.time_end_s),
                fit_px={row.label: row.median_px for row in res.rows},
            )
            click.echo(f"\nextrinsic_calibration_id: {calib_id}")
            give_capture(conn, capture_id, calib_id, stored=True, **consent)
            click.echo(f"linked to capture {capture_id}")
        else:
            click.echo("\n(dry run -- pass --store to store this calibration)")
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# reanchor
# ---------------------------------------------------------------------------


@extrinsics_group.command("reanchor")
@click.option("--session-id", "session_row", default=None, metavar="UUID",
              help="mocap_sessions.id; only needed when the database has more than one")
@click.option("--camera", "cameras", multiple=True, required=True, metavar="SPEC",
              help="'label|camera_mode|video_path|frame_idx' (repeatable, one per camera)")
@click.option("--tag-dict", default="DICT_5X5_50", show_default=True)
@click.option("--min-marker-perimeter-rate", type=float, default=0.01, show_default=True)
@click.option("--method", default="reanchor", show_default=True)
@click.option("--capture", default=None, metavar="UUID",
              help="Capture number, id or unique id prefix to link (sets extrinsic_calibration_id)")
@click.option("--name", "group_name", required=True, metavar="NAME",
              help="Re-anchor from this named group's markers (see 'anchor-rig --name' "
                   "and 'extrinsics scene-marker groups'). Required -- matches the GUI's "
                   "Load Markers… flow, which always picks a named config (see "
                   "extrinsics-ux-redesign.md, UX Phase 5).")
@consent_options
@click.pass_obj
def extrinsics_reanchor(
    obj: dict,
    session_row: str | None,
    cameras: tuple[str, ...],
    tag_dict: str,
    min_marker_perimeter_rate: float,
    method: str,
    capture: str | None,
    group_name: str,
    **consent: bool,
) -> None:
    """Re-anchor a capture's cameras from previously-solved scattered tags.

    No physical rig needed -- reads this session's scene_marker_bodies
    rows with known geometry (dictionary/marker_id/marker_size set,
    i.e. tags a prior 'anchor-rig' or 'reanchor' run already solved and
    persisted) and reuses anchor_from_marker_rig completely unmodified:
    those tags' already-known world positions are just another
    MarkerRigConfig source (design doc section 9, Tier B).
    """
    conn = _open_session_required(obj)
    try:
        session_id = _session_row_id(conn, session_row)

        old_factory = conn.row_factory
        conn.row_factory = sqlite3.Row
        try:
            tag_rows = conn.execute(
                "SELECT * FROM scene_marker_bodies WHERE session_id = ? "
                "AND marker_body_definition_id IS NULL AND dictionary = ? AND group_name = ? "
                "AND marker_id IS NOT NULL AND marker_size IS NOT NULL",
                (session_id, tag_dict, group_name),
            ).fetchall()
        finally:
            conn.row_factory = old_factory

        if not tag_rows:
            raise click.ClickException(
                f"No previously-solved scattered tags found for this session "
                f"(dictionary={tag_dict!r}, group={group_name!r}). Run 'anchor-rig' with "
                f"--tag-size first, or check 'extrinsics scene-marker groups' for the "
                f"right --name."
            )

        from app.setup.extrinsics_solver import marker_local_corners
        from app.setup.fiducial_markers import MarkerRigConfig

        marker_corners: dict[str, np.ndarray] = {}
        for row in tag_rows:
            R = np.array(struct.unpack("<9d", bytes(row["R"]))).reshape(3, 3)
            t = np.array(struct.unpack("<3d", bytes(row["t"])))
            local = marker_local_corners(row["marker_size"])
            marker_corners[row["marker_id"]] = (R @ local.T).T + t
        rig_config = MarkerRigConfig(rig_id="scene_tags", marker_corners=marker_corners)
        click.echo(f"Re-anchoring from {len(marker_corners)} previously-known tag(s): "
                   f"{sorted(marker_corners)}")

        specs = [_parse_camera_spec(c) for c in cameras]
        label_to_instance = _label_to_instance_id(conn)
        detector = ArucoDetector(
            dictionary=tag_dict, min_marker_perimeter_rate=min_marker_perimeter_rate,
        )

        states: list[CamCalibState] = []
        detections_by_camera: dict[str, list] = {}
        for spec in specs:
            intr = _resolve_intrinsics(conn, spec.label, spec.camera_mode)
            img = _read_one_frame(spec.video_path, spec.frame_idx)
            states.append(CamCalibState(
                video_id=spec.label, label=spec.label,
                K=intr["K"], K_orig=intr["K_orig"], dist=intr["dist"], fisheye=intr["fisheye"],
                image=img,
            ))
            all_dets = detector.detect(img, video_id=spec.label, frame_idx=spec.frame_idx)
            known_dets = [d for d in all_dets if d.marker_id in marker_corners]
            detections_by_camera[spec.label] = known_dets
            click.echo(f"{spec.label}: {len(known_dets)} known tag(s) seen "
                       f"(of {len(all_dets)} total {tag_dict} detections)")

        cps = anchor_from_marker_rig(detections_by_camera, rig_config)
        if not cps:
            raise click.ClickException("No known tag was detected in any camera -- cannot re-anchor.")

        result = run_calibration(states, control_points=cps, cp_only=False)
        if result.unsolved:
            click.echo(f"WARNING: {len(result.unsolved)} camera(s) unsolved: {result.unsolved}",
                       err=True)

        capture_id = _resolve(conn, "captures", capture) if capture else None
        calib_id = write_extrinsics_to_db(
            result, conn, session_id, label_to_instance, method=method,
            origin=CalibrationOrigin(capture_id))

        click.echo(f"\nextrinsic_calibration_id: {calib_id}")
        for s in result.cameras.values():
            if s.R is None:
                continue
            C = -s.R.T @ s.t.flatten()
            click.echo(f"  {s.label:20s}  ({C[0]:+.3f}, {C[1]:+.3f}, {C[2]:+.3f})")
        if capture_id:
            give_capture(conn, capture_id, calib_id, stored=True, **consent)
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# turned-camera
# ---------------------------------------------------------------------------


@extrinsics_group.command("turned-camera")
@click.option("--capture", required=True, metavar="UUID", help="Capture number, id or unique id prefix")
@click.option("--camera", required=True, metavar="LABEL", help="The camera that was turned.")
@click.option("--reference-frame", required=True, type=int,
              help="Frame of this camera's video from when the calibration was made.")
@click.option("--frame", required=True, type=int, help="Frame of the same video after the turn.")
@click.option("--store", "write", is_flag=True,
              help="Store the calibration and make the capture use it. Without it only the turn is shown.")
@consent_options
@click.pass_obj
def extrinsics_turned_camera(obj: dict, capture: str, camera: str, reference_frame: int, frame: int,
                             write: bool, **consent: bool) -> None:
    """Re-anchor one camera that was turned after the calibration.

    The turn is read from the static things the camera sees in two frames of its own video. The other
    cameras keep their positions, and the camera its place. The capture's calibration is the one for
    --reference-frame; the new one is right from the turn on.
    """
    conn = _open_session_required(obj)
    try:
        capture_id = _resolve(conn, "captures", capture)
        conn.row_factory = sqlite3.Row
        instance_id = _label_to_instance_id(conn).get(camera)
        if instance_id is None:
            raise click.ClickException(f"no camera {camera!r}")
        state = load_camera_states(conn, capture_id).get(instance_id)
        if state is None:
            raise click.ClickException(f"the capture's calibration does not place {camera}")
        turn = estimate_turn(_read_one_frame(state.file_path, reference_frame),
                             _read_one_frame(state.file_path, frame), state)
        click.echo(f"{camera}: turned {turn.degrees:.3f} deg ({turn.matches} features, "
                   f"median residual {turn.residual_px:.1f} px)")
        if not write:
            click.echo("(dry run -- pass --store to store the calibration)")
            return
        current = conn.execute("SELECT extrinsic_calibration_id FROM captures WHERE id = ?",
                               (capture_id,)).fetchone()[0]
        with conn:
            calib_id = store_turned(conn, current, instance_id, turn, capture_id)
        click.echo(f"extrinsic_calibration_id: {calib_id}")
        give_capture(conn, capture_id, calib_id, stored=True, **consent)
        click.echo(f"linked to capture {capture_id}")
    except ValueError as exc:
        raise click.ClickException(str(exc)) from exc
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# scene-marker (view/prune scene_marker_bodies -- e.g. a portable rig's own
# anchor row once it's been physically removed, or a scattered tag whose
# position has moved -- see design doc section 9)
# ---------------------------------------------------------------------------


@extrinsics_group.group("scene-marker")
def scene_marker_group() -> None:
    """Inspect and prune this session's stored scene markers
    (scene_marker_bodies -- design doc section 9 Tier A/B anchors)."""


@scene_marker_group.command("list")
@click.option("--session-id", "session_row", default=None, metavar="UUID",
              help="mocap_sessions.id; only needed when the database has more than one")
@click.pass_obj
def scene_marker_list(obj: dict, session_row: str | None) -> None:
    """List every scene marker stored for a session, across every group."""
    conn = _open_session_required(obj)
    try:
        session_id = _session_row_id(conn, session_row)
        rows = list_scene_marker_bodies(conn, session_id)
    finally:
        conn.close()

    if not rows:
        if not obj["json_mode"]:
            click.echo("No scene markers stored for this session.")
        return

    print_table(
        [dict(r) for r in rows],
        columns=[
            "label", "group_name", "marker_body_definition_id", "marker_type", "dictionary",
            "marker_id", "marker_size", "is_primary_anchor", "updated_at",
        ],
        json_mode=obj["json_mode"],
    )


@scene_marker_group.command("groups")
@click.option("--session-id", "session_row", default=None, metavar="UUID",
              help="mocap_sessions.id; only needed when the database has more than one")
@click.pass_obj
def scene_marker_groups(obj: dict, session_row: str | None) -> None:
    """List named scene-marker groups for a session (e.g. one per room),
    with a marker count and last-updated time -- for picking the right
    --name for 'reanchor'. 'anchor-rig'/'reanchor' both require --name
    (design doc, UX Phase 5); groups from before that requirement was
    added may still show an ungrouped ('') entry, prunable via
    'scene-marker delete'."""
    conn = _open_session_required(obj)
    try:
        session_id = _session_row_id(conn, session_row)
        rows = list_scene_marker_group_names(conn, session_id)
    finally:
        conn.close()

    if not rows:
        if not obj["json_mode"]:
            click.echo("No named scene-marker groups stored for this session.")
        return

    print_table(
        [dict(r) for r in rows],
        columns=["group_name", "n_markers", "last_updated"],
        json_mode=obj["json_mode"],
    )


@scene_marker_group.command("delete")
@click.option("--session-id", "session_row", default=None, metavar="UUID",
              help="mocap_sessions.id; only needed when the database has more than one")
@click.option("--group", "group_name", default=None, metavar="NAME",
              help="The marker's group (see 'scene-marker groups'). Omit for the "
                   "ungrouped default -- markers saved without --name.")
@click.argument("label", metavar="LABEL")
@click.pass_obj
def scene_marker_delete(obj: dict, session_row: str | None, group_name: str | None, label: str) -> None:
    """Delete one stored scene marker by its (group, label) (see
    'scene-marker list'/'scene-marker groups').

    For pruning stale entries -- e.g. a portable rig's own anchor row
    ("rig:<name>") once it's been physically removed from the scene, or a
    scattered tag ("tag:<id>") whose physical position has moved.
    """
    conn = _open_session_required(obj)
    try:
        session_id = _session_row_id(conn, session_row)
        deleted = delete_scene_marker_body(conn, session_id, label, group_name=group_name)
    finally:
        conn.close()

    if not deleted:
        group_str = f" in group {group_name!r}" if group_name else ""
        raise click.ClickException(
            f"No scene marker found with label {label!r}{group_str} for this session."
        )
    click.echo(f"Deleted scene marker {label!r}.")


@extrinsics_group.command("wand-video")
@click.option("--capture", required=True, metavar="UUID", help="Capture number, id or unique id prefix.")
@click.option("--sync-config", required=True, metavar="ID_OR_PREFIX",
              help="Pinned sync_configs.id used to select stationary instants.")
@click.option("--marker-body", required=True, metavar="ID_OR_PREFIX",
              help="marker_body_definitions.id (or prefix) for the calibrated wand model.")
@click.option("--camera", "camera_labels", multiple=True, metavar="LABEL",
              help="Camera label to include (repeatable); default is every capture camera.")
@click.option("--workers", type=click.IntRange(1, 24), default=4, show_default=True,
              help="Marker-scan workers per video (at most 4 are used); videos are scanned side by side "
                   "while the CPU cores last.")
@click.option("--start", "start_s", type=float, help="Inclusive start on the pinned shared clock, in seconds.")
@click.option("--end", "end_s", type=float, help="Exclusive end on the pinned shared clock, in seconds.")
@click.option("--minimum-poses", type=click.IntRange(10), default=10, show_default=True)
@click.option("--ground-stop", metavar="INDEX_OR_TIME",
              help="Explicitly confirm a proposed stationary interval was flat on the floor; use proposal index or time:<seconds>.")
@click.option("--ground-minimum-hold", type=click.FloatRange(min=0.1), default=3.0, show_default=True)
@click.option("--ground-minimum-cameras", type=click.IntRange(2), default=2, show_default=True)
@click.option("--tape-baseline", "tape_baselines", multiple=True, metavar="A/B=METRES",
              help="Optional independent tape baseline (repeatable; labels are sorted for matching).")
@click.option("--store", is_flag=True,
              help="Store the result as an unapplied candidate. Without this, run a dry analysis.")
@click.pass_obj
def extrinsics_wand_video(obj, capture, sync_config, marker_body, camera_labels,
                          workers, minimum_poses, ground_stop, ground_minimum_hold,
                          ground_minimum_cameras, tape_baselines, store, start_s, end_s):
    """Solve a detached wand-video extrinsics candidate from stationary stops."""
    session = _open_session_required(obj)
    registry = _open_registry(obj)
    try:
        capture_id = _resolve(session, "captures", capture)
        config_id = _resolve(session, "sync_configs", sync_config)
        body_id = _resolve(session, "marker_body_definitions", marker_body)
        session_row = session.execute(
            "SELECT session_id FROM captures WHERE id=?", (capture_id,)
        ).fetchone()
        if session_row is None:
            raise click.ClickException(f"Capture not found: {capture}")
        click.echo("Scanning and solving wand stops; source videos are read-only.")
        parsed_baselines = _parse_wand_tape_baselines(tape_baselines)
        try:
            analysis = analyze_wand_capture(
                session, registry, capture_id=capture_id, sync_config_id=config_id,
                marker_body_definition_id=body_id, camera_labels=camera_labels or None,
                tape_baselines_m=parsed_baselines,
                workers=workers, minimum_poses=minimum_poses, ground_stop=ground_stop,
                ground_minimum_hold_s=ground_minimum_hold,
                ground_minimum_cameras=ground_minimum_cameras, progress=click.echo,
                start_s=start_s, end_s=end_s,
            )
        except WandCalibrationRefusal as exc:
            click.echo(f"Refused: {exc}", err=True)
            if exc.exclusions:
                click.echo("Exclusions: " + ", ".join(
                    f"{reason}={count}" for reason, count in sorted(exc.exclusions.items())
                ), err=True)
            if exc.eligible_poses:
                click.echo(f"Eligible stop intervals before solve refusal: {len(exc.eligible_poses)}", err=True)
            raise click.ClickException("no candidate was stored") from exc

        summary = analysis.diagnostics
        click.echo(f"Solve range: [{start_s:g}, {end_s:g}) s" if start_s is not None
                   else "Solve range: whole take")
        proposal = summary.get("ground_stop_proposal", {})
        for row in proposal.get("proposals", []):
            click.echo(
                f"Ground stop {row['index']}: {row['start_s']:.3f}..{row['end_s']:.3f}s "
                f"({row['duration_s']:.2f}s; {len(row['cameras'])} cameras; "
                f"support={row['support_mix']}; pair spread={row['pair_spread_ms']:.2f}ms)"
            )
        if not proposal.get("proposals"):
            click.echo(f"No ground-stop proposal: {proposal.get('refusal_reason')}")
        ground = summary.get("ground_frame", {})
        click.echo(f"Coordinate frame: {summary.get('coordinate_frame', 'camera-origin')}")
        if ground.get("status") != "ready":
            click.echo(f"Ground frame {ground.get('status')}: {ground.get('message', ground.get('reason'))}")
        else:
            for camera_row in ground.get("cameras", []):
                click.echo(
                    f"Ground camera {camera_row['camera']}: height={camera_row['height_m']:.3f}m "
                    f"uncertainty={camera_row['height_uncertainty_m']:.3f}m "
                    f"axis tilt={camera_row['optical_axis_tilt_deg']:.2f}deg"
                )
            if ground["floor_check"].get("warning"):
                click.echo(f"Warning: {ground['floor_check']['warning']}", err=True)
            click.echo(floor_check_coverage(ground["floor_check"]))
        click.echo(
            f"Selected {summary['used_stop_count']}/{summary['selected_stop_count']} stops; "
            f"support={summary['support_mix']}; averaging={summary['averaging_comparison']['selected']}"
        )
        primary = analysis.selected.diagnostics["splits"][0]["held_out"]
        reprojection = ", ".join(
            f"{label}={metrics['p95']:.2f}px (n={metrics['n']})"
            for label, metrics in sorted(primary["reprojection_px"].items())
            if metrics["p95"] is not None
        )
        rigid_p95 = primary["rigid_shape_rms_m"]["p95"]
        click.echo(
            f"Held-out reprojection p95: {reprojection}; rigid-shape p95="
            f"{rigid_p95 * 1000:.2f} mm" if rigid_p95 is not None
            else f"Held-out reprojection p95: {reprojection}; rigid-shape p95 unavailable"
        )
        click.echo(quality_text(analysis.selected.diagnostics)[1])
        for split in analysis.selected.diagnostics["splits"]:
            baseline_text = "; ".join(
                f"{pair}={distance:.3f}m" for pair, distance in split["baselines_m"].items()
            )
            rigid = split["held_out"]["rigid_shape_rms_m"]["p95"]
            rigid_text = "n/a" if rigid is None else f"{rigid * 1000:.2f}mm"
            click.echo(f"{split['name']} baselines: {baseline_text}; rigid-shape p95={rigid_text}")
        for pair, values in analysis.selected.diagnostics["tape_comparison"].items():
            click.echo(f"{pair}: estimated={values['estimated_m']:.3f} m "
                       f"tape={values['tape_m']:.3f} m delta={values['difference_m']:+.3f} m "
                       f"({values['difference_percent']:+.1f}%)")
        if not store:
            click.echo("Dry analysis only; pass --store to create an unapplied candidate.")
            return
        candidate_diagnostics = dict(summary)
        candidate_diagnostics["solver"] = analysis.selected.diagnostics
        candidate_diagnostics["stops"] = analysis.selected.diagnostics["stops"]
        try:
            candidate_id = store_wand_candidate(
                session, session_id=session_row[0], capture_id=capture_id,
                sync_config_id=config_id, marker_body_definition_id=body_id,
                calibration=analysis.candidate_calibration or analysis.selected.calibration,
                camera_instance_ids=analysis.camera_instance_ids,
                diagnostics=candidate_diagnostics,
                provisional=analysis.selected.provisional,
                start_s=start_s, end_s=end_s,
            )
        except (ValueError, sqlite3.Error) as exc:
            raise click.ClickException(f"candidate storage failed atomically: {exc}") from exc
        click.echo(f"Unapplied candidate: {candidate_id}")
    finally:
        session.close()
        registry.close()


def _parse_body_vector(value, option):
    try:
        result = [float(component.strip()) for component in value.split(",")]
    except (AttributeError, ValueError) as exc:
        raise click.BadParameter("expected three comma-separated numbers", param_hint=option) from exc
    if len(result) != 3 or not np.isfinite(result).all():
        raise click.BadParameter("expected three finite comma-separated numbers", param_hint=option)
    return result


@extrinsics_group.command("set-floor-offset")
@click.option("--marker-body", required=True, metavar="ID_OR_PREFIX")
@click.option("--join-body", required=True, metavar="X,Y,Z",
              help="Measured T-junction point in wand-body metres.")
@click.option("--leg-axis-body", required=True, metavar="X,Y,Z",
              help="Measured unit direction along the T leg.")
@click.option("--hat-axis-body", required=True, metavar="X,Y,Z",
              help="Measured unit direction along the T crossbar.")
@click.option("--join-to-floor-m", required=True, type=click.FloatRange(min=0.0),
              help="Measured perpendicular distance from junction to the floor contact plane.")
@click.option("--uncertainty-m", required=True, type=click.FloatRange(min=0.0),
              help="Measurement uncertainty for the floor offset, in metres.")
@click.option("--method", required=True, help="Measurement method and provenance.")
@click.pass_obj
def extrinsics_wand_set_floor_offset(obj, marker_body, join_body, leg_axis_body,
                                     hat_axis_body, join_to_floor_m, uncertainty_m, method):
    """Create an immutable marker-body revision with measured floor geometry."""
    session = _open_session_required(obj)
    registry = _open_registry(obj)
    try:
        body_id = _resolve(session, "marker_body_definitions", marker_body)
        row = session.execute(
            "SELECT name,yaml_content FROM marker_body_definitions WHERE id=?", (body_id,)
        ).fetchone()
        if row is None:
            raise click.ClickException(f"Marker body not found: {marker_body}")
        payload = yaml.safe_load(row["yaml_content"]) or {}
        if not isinstance(payload, dict):
            raise click.ClickException("Marker-body YAML root must be a mapping")
        payload["ground_reference"] = {
            "schema": "posetrak.wand-ground-reference.v1",
            "join_definition": "closest-point intersection of the fitted centerlines of the four LED banks",
            "join_body_xyz_m": _parse_body_vector(join_body, "--join-body"),
            "leg_axis_body": _parse_body_vector(leg_axis_body, "--leg-axis-body"),
            "hat_axis_body": _parse_body_vector(hat_axis_body, "--hat-axis-body"),
            "join_to_floor_m": float(join_to_floor_m),
            "uncertainty_m": float(uncertainty_m),
            "method": method,
        }
        content = yaml.safe_dump(payload, sort_keys=False, allow_unicode=True)
        new_id = import_marker_body_str(
            registry, content, name=f"{row['name']} floor-measured revision",
            source=f"measured floor geometry added to marker body {body_id}",
        )
        copy_marker_body_to_session(registry, session, new_id)
        session.commit()
        click.echo(f"Created marker-body revision: {new_id}")
        click.echo("The original revision is unchanged; use the new ID for a grounded candidate.")
    finally:
        session.close()
        registry.close()


@extrinsics_group.command("set-floor")
@click.argument("candidate", metavar="ID_OR_PREFIX")
@click.option("--primary", type=int, metavar="PERIOD",
              help="Period that sets the origin and X direction. Without it the periods are listed.")
@click.option("--floor", "secondaries", type=int, multiple=True, metavar="PERIOD",
              help="Further period with the wand on the same floor (repeatable).")
@click.option("--marker-body", metavar="ID_OR_PREFIX",
              help="Wand revision holding the floor offset; default is the one solved with.")
@click.option("--store", is_flag=True,
              help="Store the result as a new unapplied candidate.")
@click.pass_obj
def extrinsics_wand_set_floor(obj, candidate, primary, secondaries, marker_body, store):
    """Choose the floor of a stored wand candidate from its stationary periods."""
    if primary is None and (secondaries or store):
        raise click.UsageError("--floor and --store need --primary")
    conn = _open_session_required(obj)
    try:
        candidate_id = _resolve(conn, "extrinsic_calibrations", candidate)
        body_id = marker_body and _resolve(conn, "marker_body_definitions", marker_body)
        try:
            review, arguments = recompose_floor(
                conn, candidate_id, primary=primary, secondaries=secondaries,
                marker_body_definition_id=body_id)
        except GroundFrameRefusal as exc:
            raise click.ClickException(str(exc)) from exc
        _echo_floor_review(review, listing=primary is None)
        if store:
            try:
                new_id = store_wand_candidate(conn, **arguments)
            except (ValueError, sqlite3.Error) as exc:
                raise click.ClickException(f"candidate storage failed atomically: {exc}") from exc
            click.echo(f"Unapplied candidate: {new_id}")
        elif primary is not None:
            click.echo("Dry run; pass --store to create an unapplied candidate.")
    finally:
        conn.close()


def _echo_floor_review(review, *, listing):
    rows = {row["period_id"]: row for row in review["periods"]}
    if listing:
        click.echo(f"Heights and tilts are against period {review['stops'][0]['period_id']}, "
                   "the earliest usable one. Choose with --primary and --floor.")
    for period in review["observations"]:
        markers = sorted({marker for seen in period["corners"].values() for marker in seen})
        text = (f"Period {period['id']}: {period['start_s']:.2f}-{period['end_s']:.2f} s; "
                f"cameras {', '.join(sorted(period['corners'])) or 'none'}; "
                f"markers {', '.join(markers) or 'none'}")
        row = rows.get(period["id"])
        if row is None:
            click.echo(f"{text}; not usable: {period['reason']}")
            continue
        role = "" if listing else f", {row['role']}"
        click.echo(f"{text}; height {row['height_residual_m'] * 100:+.1f} cm, "
                   f"tilt {row['direction_difference_deg']:.2f} deg, {row['kind']}{role}")
    if not listing:
        click.echo(f"Selected stops: {len(review['stops'])}"
                   + ("" if review["stop_spread_m"] is None
                      else f", up to {review['stop_spread_m']:.2f} m apart"))
        for row in review["stops"]:
            text = (f"  period {row['period_id']}: height residual "
                    f"{row['height_residual_m'] * 1000:+.1f} mm, direction difference "
                    f"{row['direction_difference_deg']:.2f} deg, rigid fit RMS "
                    f"{row['rigid_fit_rms_m'] * 1000:.1f} mm")
            left_out = row["leave_one_out"]
            if left_out:
                text += (f"; left out: up {left_out['up_change_deg']:.2f} deg, camera height up to "
                         f"{left_out['largest_camera_height_change_m'] * 1000:.1f} mm")
            click.echo(text)
        for camera in review["cameras"]:
            click.echo(f"Ground camera {camera['camera']}: height={camera['height_m']:.3f}m "
                       f"axis tilt={camera['optical_axis_tilt_deg']:.2f}deg")
        click.echo("These numbers show how well the stops agree with each other and with the "
                   "camera solve. They are not accuracy figures.")
    for warning in review["warnings"]:
        # A single stop is what a listing computes, not a choice to warn about.
        if not (listing and warning.startswith("One stop only")):
            click.echo(f"Warning: {warning}", err=True)
    click.echo(floor_check_coverage(review["floor_check"]))


@extrinsics_group.command("use")
@click.argument("calibration", metavar="ID_OR_PREFIX")
@click.option("--capture", required=True, metavar="ID_OR_PREFIX", help="Capture number, id or unique id prefix")
@consent_options
@click.pass_obj
def extrinsics_use(obj, calibration, capture, **consent):
    """Make a capture use a calibration of its session, from whichever capture it came."""
    conn = _open_session_required(obj)
    try:
        calibration_id = _resolve(conn, "extrinsic_calibrations", calibration)
        capture_id = _resolve(conn, "captures", capture)
        give_capture(conn, capture_id, calibration_id, **consent)
        used = calibration_for_capture(conn, capture_id, calibration_id)
        click.echo(f"Capture {capture_id} uses {used.name} ({calibration_id}); "
                   f"it places {used.covered} of {used.cameras} cameras.")
    finally:
        conn.close()


@extrinsics_group.command("apply")
@click.argument("candidate", metavar="ID_OR_PREFIX")
@click.option("--allow-provisional", is_flag=True,
              help="Confirm that a candidate based on provisional intrinsics may be linked.")
@click.pass_obj
def extrinsics_apply_wand_candidate(obj, candidate, allow_provisional):
    """Link a reviewed wand candidate to its source capture."""
    conn = _open_session_required(obj)
    try:
        candidate_id = _resolve(conn, "extrinsic_calibrations", candidate)
        row = conn.execute(
            "SELECT provisional FROM wand_extrinsic_candidates WHERE extrinsic_calibration_id=?",
            (candidate_id,),
        ).fetchone()
        if row is None:
            raise click.ClickException(f"Extrinsics calibration {candidate!r} is not a wand candidate")
        try:
            capture_id = apply_wand_candidate(conn, candidate_id, allow_provisional=allow_provisional)
        except (ValueError, sqlite3.Error) as exc:
            raise click.ClickException(str(exc)) from exc
        click.echo(f"Linked candidate {candidate_id} to capture {capture_id}; "
                   f"provisional={bool(row[0])}, confirmation={bool(row[0] and allow_provisional)}")
    finally:
        conn.close()
