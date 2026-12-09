# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Atomic persistence and explicit application of wand extrinsics candidates."""

from __future__ import annotations

from dataclasses import dataclass
import datetime
import json
from math import isfinite
import sqlite3
import struct

from posetrak.db.calibrations import (
    CalibrationOrigin,
    CameraPosition,
    frame_has_floor,
    held_out_px,
    insert_calibration,
)


def store_wand_candidate(
    conn: sqlite3.Connection,
    *,
    session_id: str,
    capture_id: str,
    sync_config_id: str,
    marker_body_definition_id: str,
    calibration,
    camera_instance_ids: dict[str, str],
    diagnostics: dict,
    provisional: bool,
    start_s: float | None = None,
    end_s: float | None = None,
) -> str:
    """Atomically store an unapplied pose set, camera entries and provenance."""
    if start_s is not None or end_s is not None:
        if (start_s is None or end_s is None or not isfinite(start_s)
                or not isfinite(end_s) or start_s >= end_s):
            raise ValueError("wand candidate range requires finite shared times with start before end")
    capture = conn.execute(
        "SELECT session_id FROM captures WHERE id = ?", (capture_id,)
    ).fetchone()
    if capture is None or capture[0] != session_id:
        raise ValueError("candidate capture is missing or belongs to another session")
    sync = conn.execute(
        "SELECT shot_id FROM sync_configs WHERE id = ?", (sync_config_id,)
    ).fetchone()
    if sync is None or sync[0] != capture_id:
        raise ValueError("candidate clock must belong to the selected capture")
    if not diagnostics.get("stops"):
        raise ValueError("candidate diagnostics must identify selected stops")

    fits = held_out_px(diagnostics)
    positions = []
    for label, camera in calibration.cameras.items():
        if camera.R is None or camera.t is None:
            raise ValueError(f"camera {label!r} has no solved pose")
        instance_id = camera_instance_ids.get(label)
        if not instance_id:
            raise ValueError(f"camera {label!r} has no camera instance identity")
        positions.append(CameraPosition(
            instance_id, struct.pack("<9d", *camera.R.reshape(-1)),
            struct.pack("<3d", *camera.t.reshape(-1)), fits.get(label)))
    if len(positions) < 2:
        raise ValueError("a candidate requires at least two solved cameras")
    metadata = json.dumps(diagnostics, sort_keys=True, separators=(",", ":"), allow_nan=False)
    origin = CalibrationOrigin(capture_id, start_s, end_s,
                               frame_has_floor(diagnostics), bool(provisional))

    with conn:
        candidate_id = insert_calibration(
            conn, session_id=session_id, method="wand-video-candidate",
            positions=positions, origin=origin)
        conn.execute(
            "INSERT INTO wand_extrinsic_candidates "
            "(extrinsic_calibration_id,capture_id,sync_config_id,marker_body_definition_id,"
            "diagnostics_json,provisional,start_s,end_s) VALUES (?,?,?,?,?,?,?,?)",
            (candidate_id, capture_id, sync_config_id, marker_body_definition_id,
             metadata, int(provisional), start_s, end_s),
        )
    return candidate_id


@dataclass(frozen=True)
class WandCandidateSummary:
    """Review facts of one stored extrinsics candidate. None means not recorded."""

    candidate_id: str
    sync_config_id: str
    cameras: tuple[str, ...]  # labels of the cameras with a solved pose
    coordinate_frame: str | None  # frame of the stored camera poses
    gauge_camera: str | None  # camera that fixed the gauge of the solve
    start_s: float | None  # shared-time solve range; both None for the whole capture
    end_s: float | None
    reprojection_p95_px: tuple[tuple[str, float | None], ...]  # held-out, per camera
    rigid_p95_m: float | None  # held-out rigid-shape error
    provisional: bool  # intrinsics
    provisional_timing: bool | None  # the timing guard used by the solve
    applied_at: str | None
    in_use: bool  # the capture currently references this calibration


def _coordinate_frame(diagnostics: dict) -> str | None:
    return (diagnostics.get("coordinate_frame")
            or diagnostics.get("solver", {}).get("gauge", {}).get("kind"))


def unknown_up_warning(conn: sqlite3.Connection, run_id: str) -> str | None:
    """Warning for exporting a run whose camera poses have no ground frame, else None.

    Where a calibration does not record whether it has a floor, nothing is known
    and None is returned.
    """
    row = conn.execute(
        "SELECT e.floor,w.diagnostics_json FROM tracking_runs r "
        "JOIN extrinsic_calibrations e ON e.id=r.extrinsic_calibration_id "
        "LEFT JOIN wand_extrinsic_candidates w ON w.extrinsic_calibration_id=e.id WHERE r.id=?",
        (run_id,),
    ).fetchone()
    if row is None:
        return None
    floor = row[0]
    if floor is None and row[1] is not None:
        floor = frame_has_floor(json.loads(row[1]))
    if floor is None or floor:
        return None
    return ("Up and ground are unknown: this run used camera positions relative to one "
            "camera, with no floor alignment. The export assumes Z is up, so the result "
            "is probably tilted and offset from the floor.")


def list_wand_candidates(
    conn: sqlite3.Connection, capture_id: str
) -> list[WandCandidateSummary]:
    """Every wand extrinsics candidate of the capture, oldest first."""
    rows = conn.execute(
        "SELECT w.extrinsic_calibration_id,w.sync_config_id,w.diagnostics_json,w.start_s,"
        "w.end_s,w.provisional,w.applied_at,c.extrinsic_calibration_id "
        "FROM wand_extrinsic_candidates w JOIN captures c ON c.id=w.capture_id "
        "JOIN extrinsic_calibrations e ON e.id=w.extrinsic_calibration_id "
        "WHERE w.capture_id=? ORDER BY e.calibrated_at,e.rowid",
        (capture_id,),
    ).fetchall()
    result = []
    for key, sync, raw, start_s, end_s, provisional, applied_at, current in rows:
        cameras = tuple(r[0] for r in conn.execute(
            "SELECT COALESCE(i.label,x.camera_instance_id) AS label FROM extrinsic_entries x "
            "LEFT JOIN camera_instances i ON i.id=x.camera_instance_id "
            "WHERE x.extrinsic_calibration_id=? ORDER BY label",
            (key,),
        ))
        diagnostics = json.loads(raw)
        solver = diagnostics.get("solver", {})
        splits = solver.get("splits") or [{}]
        held_out = splits[0].get("held_out", {})
        guard = diagnostics.get("guard_source")
        result.append(WandCandidateSummary(
            candidate_id=key,
            sync_config_id=sync,
            cameras=cameras,
            coordinate_frame=_coordinate_frame(diagnostics),
            gauge_camera=solver.get("gauge", {}).get("camera"),
            start_s=start_s,
            end_s=end_s,
            reprojection_p95_px=tuple(
                (label, metrics.get("p95"))
                for label, metrics in sorted(held_out.get("reprojection_px", {}).items())
            ),
            rigid_p95_m=held_out.get("rigid_shape_rms_m", {}).get("p95"),
            provisional=bool(provisional),
            provisional_timing=None if guard is None else "provisional" in guard.lower(),
            applied_at=applied_at,
            in_use=current == key,
        ))
    return result


class ApplyRefused(ValueError):
    """A candidate may not be applied; *code* names why, for callers with their own wording."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


def apply_wand_candidate(
    conn: sqlite3.Connection,
    candidate_id: str,
    *,
    allow_provisional: bool = False,
) -> str:
    """Link a stored candidate to its source capture, with explicit provisional consent."""
    row = conn.execute(
        "SELECT w.capture_id,w.provisional,w.applied_at,c.session_id,e.session_id "
        "FROM wand_extrinsic_candidates w "
        "JOIN extrinsic_calibrations e ON e.id=w.extrinsic_calibration_id "
        "JOIN captures c ON c.id=w.capture_id "
        "WHERE w.extrinsic_calibration_id=?",
        (candidate_id,),
    ).fetchone()
    if row is None:
        raise ValueError(f"unknown wand extrinsics candidate {candidate_id!r}")
    capture_id, provisional, applied_at, capture_session, calibration_session = row
    if capture_session != calibration_session:
        raise ValueError("candidate and capture belong to different sessions")
    if provisional and not allow_provisional:
        raise ApplyRefused(
            "provisional_intrinsics",
            "candidate uses provisional intrinsics; pass --allow-provisional to apply")
    current = conn.execute(
        "SELECT extrinsic_calibration_id FROM captures WHERE id=?", (capture_id,)
    ).fetchone()[0]
    if current not in (None, candidate_id):
        raise ApplyRefused(
            "other_calibration", "capture already references a different extrinsics calibration")
    if applied_at is not None and current == candidate_id:
        return capture_id

    now = datetime.datetime.now(datetime.timezone.utc).isoformat()
    with conn:
        conn.execute(
            "UPDATE captures SET extrinsic_calibration_id=? WHERE id=?",
            (candidate_id, capture_id),
        )
        conn.execute(
            "UPDATE wand_extrinsic_candidates SET applied_at=?,provisional_confirmation=? "
            "WHERE extrinsic_calibration_id=?",
            (now, int(bool(provisional and allow_provisional)), candidate_id),
        )
    return capture_id
