# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""The camera calibrations of a session: storing one with its origin, listing them for a
capture, and giving a capture the one it uses.

A calibration belongs to the session. Any capture may use it, so what it was calculated from,
how well it fits, whether it has a floor and whether its lens calibrations are verified are
stored on the calibration itself, and stay with it when the source capture is deleted.
Nothing here reads video or knows whether a camera has moved; the caller asks the user.
"""

from __future__ import annotations

import datetime
import json
import sqlite3
from collections.abc import Sequence
from dataclasses import dataclass

_METHOD_NAMES = {
    "wand-video-candidate": "Wand",
    "moving-box-anchor": "Box video",
    "rig-anchor": "Rig",
    "reanchor": "Stage markers",
    "pose2sim": "Imported file",
    "auto-sift": "Control points and markers",
}


def local_time(stored: str | None) -> str:
    """A stored time as local date and time; a bare date and other text as they are."""
    text = stored or ""
    if len(text) <= 10:  # a bare date has no time of day to show
        return text
    try:
        stamp = datetime.datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return text
    return (stamp.astimezone() if stamp.tzinfo else stamp).strftime("%Y-%m-%d %H:%M")


def calibration_name(method: str | None, calibrated_at: str | None, name: str | None = None) -> str:
    """The user's *name*, else the method and local date and time as far as they are stored."""
    if name:
        return name
    label = _METHOD_NAMES.get(method, method or "Calibration")
    when = local_time(calibrated_at)
    return f"{label}, {when}" if when else label


def frame_has_floor(diagnostics: dict) -> bool | None:
    """Whether the world frame of a wand result has a floor; None where not recorded."""
    frame = (diagnostics.get("coordinate_frame")
             or diagnostics.get("solver", {}).get("gauge", {}).get("kind"))
    return None if frame is None else frame != "camera-origin"


def held_out_px(diagnostics: dict) -> dict[str, float | None]:
    """95th percentile of the held-out reprojection error of a wand result, per camera label."""
    splits = diagnostics.get("solver", {}).get("splits") or [{}]
    return {label: metrics.get("p95")
            for label, metrics in splits[0].get("held_out", {}).get("reprojection_px", {}).items()}


@dataclass(frozen=True)
class CameraPosition:
    camera_instance_id: str
    R: bytes  # extrinsic_entries.R
    t: bytes  # extrinsic_entries.t
    fit_px: float | None = None


@dataclass(frozen=True)
class CalibrationOrigin:
    """What a calibration was calculated from and what is known about it; None is unknown."""

    capture_id: str | None = None
    start_s: float | None = None  # shared time of that capture; both None for no range
    end_s: float | None = None
    floor: bool | None = None
    provisional: bool | None = None  # an unverified lens calibration was used


def insert_calibration(
    conn: sqlite3.Connection,
    *,
    session_id: str,
    method: str | None,
    positions: Sequence[CameraPosition],
    origin: CalibrationOrigin = CalibrationOrigin(),
    calibrated_at: str | None = None,
    calibration_id: str | None = None,
) -> str:
    """Store a calibration and its camera positions; returns its id. The caller commits."""
    from posetrak.db.db import generate_id

    calibration_id = calibration_id or generate_id()
    source = None
    if origin.capture_id is not None:
        source = conn.execute(
            "SELECT label FROM captures WHERE id = ?", (origin.capture_id,)).fetchone()
        if source is None:
            raise ValueError(f"unknown source capture {origin.capture_id!r}")
    conn.execute(
        "INSERT INTO extrinsic_calibrations (id, session_id, calibrated_at, method,"
        " source_capture_id, source_capture_label, source_start_s, source_end_s, floor, provisional)"
        " VALUES (?,?,?,?,?,?,?,?,?,?)",
        (calibration_id, session_id,
         calibrated_at or datetime.datetime.now(datetime.timezone.utc).isoformat(), method,
         origin.capture_id, source and source[0], origin.start_s, origin.end_s,
         None if origin.floor is None else int(origin.floor),
         None if origin.provisional is None else int(origin.provisional)),
    )
    conn.executemany(
        "INSERT INTO extrinsic_entries (extrinsic_calibration_id, camera_instance_id, R, t, fit_px)"
        " VALUES (?,?,?,?,?)",
        [(calibration_id, p.camera_instance_id, p.R, p.t, p.fit_px) for p in positions],
    )
    return calibration_id


@dataclass(frozen=True)
class Calibration:
    """A calibration of the session, seen from one capture. None is not recorded."""

    calibration_id: str
    name: str
    method: str | None
    calibrated_at: str
    source_capture_id: str | None
    source_capture: str | None  # label of the source capture
    source_present: bool        # the source capture is in this database
    start_s: float | None
    end_s: float | None
    floor: bool | None
    provisional: bool | None
    fit_px: float | None        # largest per-camera fit error
    covered: int                # cameras of the capture it places
    cameras: int                # cameras of the capture
    in_use: bool                # the capture uses it
    used_by_runs: bool          # a tracking run of any capture used it


_SELECT = (
    "SELECT e.id, e.name, e.method, e.calibrated_at,"
    " COALESCE(e.source_capture_id, w.capture_id), COALESCE(c.label, e.source_capture_label),"
    " c.id IS NOT NULL, COALESCE(e.source_start_s, w.start_s), COALESCE(e.source_end_s, w.end_s),"
    " e.floor, COALESCE(e.provisional, w.provisional), w.diagnostics_json,"
    " (SELECT MAX(x.fit_px) FROM extrinsic_entries x WHERE x.extrinsic_calibration_id = e.id),"
    " EXISTS(SELECT 1 FROM tracking_runs r WHERE r.extrinsic_calibration_id = e.id)"
    " FROM extrinsic_calibrations e"
    " LEFT JOIN wand_extrinsic_candidates w ON w.extrinsic_calibration_id = e.id"
    " LEFT JOIN captures c ON c.id = COALESCE(e.source_capture_id, w.capture_id)"
)


def _capture(conn: sqlite3.Connection, capture_id: str) -> tuple[str, str | None]:
    """(session id, id of the calibration in use) of a capture."""
    row = conn.execute(
        "SELECT session_id, extrinsic_calibration_id FROM captures WHERE id = ?",
        (capture_id,)).fetchone()
    if row is None:
        raise ValueError(f"unknown capture {capture_id!r}")
    return row[0], row[1]


def _read(conn: sqlite3.Connection, capture_id: str, where: str, params: tuple) -> list[Calibration]:
    in_use = _capture(conn, capture_id)[1]
    cameras = {r[0] for r in conn.execute(
        "SELECT camera_instance_id FROM capture_videos WHERE shot_id = ?", (capture_id,))}
    found = []
    for (key, name, method, calibrated_at, source_id, source, present, start_s, end_s, floor,
         provisional, diagnostics, fit_px, used_by_runs) in conn.execute(
            f"{_SELECT} WHERE {where} ORDER BY e.calibrated_at DESC, e.rowid DESC", params).fetchall():
        placed = {r[0] for r in conn.execute(
            "SELECT camera_instance_id FROM extrinsic_entries WHERE extrinsic_calibration_id = ?",
            (key,))}
        if diagnostics is not None:  # a wand result also records these with its solve
            solve = json.loads(diagnostics)
            if floor is None:
                floor = frame_has_floor(solve)
            if fit_px is None:
                fit_px = max((p for p in held_out_px(solve).values() if p is not None),
                             default=None)
        found.append(Calibration(
            key, calibration_name(method, calibrated_at, name), method, calibrated_at,
            source_id, source, bool(present), start_s, end_s,
            None if floor is None else bool(floor),
            None if provisional is None else bool(provisional), fit_px,
            len(placed & cameras), len(cameras), key == in_use, bool(used_by_runs)))
    return found


def calibrations_for_capture(conn: sqlite3.Connection, capture_id: str) -> list[Calibration]:
    """Every calibration of the capture's session, newest first."""
    return _read(conn, capture_id, "e.session_id = ?", (_capture(conn, capture_id)[0],))


def calibration_for_capture(
    conn: sqlite3.Connection, capture_id: str, calibration_id: str
) -> Calibration:
    """One calibration seen from a capture of the same session."""
    found = _read(conn, capture_id, "e.id = ? AND e.session_id = ?",
                  (calibration_id, _capture(conn, capture_id)[0]))
    if not found:
        raise ValueError(f"calibration {calibration_id!r} is not in the capture's session")
    return found[0]
