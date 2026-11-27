# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Atomic persistence and explicit application of wand extrinsics candidates."""

from __future__ import annotations

import datetime
import json
from math import isfinite
import sqlite3
import struct

from posetrak.db.db import generate_id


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

    rows = []
    for label, camera in calibration.cameras.items():
        if camera.R is None or camera.t is None:
            raise ValueError(f"camera {label!r} has no solved pose")
        instance_id = camera_instance_ids.get(label)
        if not instance_id:
            raise ValueError(f"camera {label!r} has no camera instance identity")
        rows.append((instance_id, struct.pack("<9d", *camera.R.reshape(-1)),
                     struct.pack("<3d", *camera.t.reshape(-1))))
    if len(rows) < 2:
        raise ValueError("a candidate requires at least two solved cameras")
    metadata = json.dumps(diagnostics, sort_keys=True, separators=(",", ":"), allow_nan=False)
    candidate_id = generate_id()
    now = datetime.datetime.now(datetime.timezone.utc).isoformat()

    with conn:
        conn.execute(
            "INSERT INTO extrinsic_calibrations (id,session_id,calibrated_at,method) VALUES (?,?,?,?)",
            (candidate_id, session_id, now, "wand-video-candidate"),
        )
        conn.executemany(
            "INSERT INTO extrinsic_entries (extrinsic_calibration_id,camera_instance_id,R,t) "
            "VALUES (?,?,?,?)",
            [(candidate_id, camera_id, rotation, translation)
             for camera_id, rotation, translation in rows],
        )
        conn.execute(
            "INSERT INTO wand_extrinsic_candidates "
            "(extrinsic_calibration_id,capture_id,sync_config_id,marker_body_definition_id,"
            "diagnostics_json,provisional,start_s,end_s) VALUES (?,?,?,?,?,?,?,?)",
            (candidate_id, capture_id, sync_config_id, marker_body_definition_id,
             metadata, int(provisional), start_s, end_s),
        )
    return candidate_id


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
        raise ValueError("candidate uses provisional intrinsics; pass --allow-provisional to apply")
    current = conn.execute(
        "SELECT extrinsic_calibration_id FROM captures WHERE id=?", (capture_id,)
    ).fetchone()[0]
    if current not in (None, candidate_id):
        raise ValueError("capture already references a different extrinsics calibration")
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
