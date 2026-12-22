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


def _solve(diagnostics: str) -> dict:
    """The stored record of a wand solve; empty where it cannot be read."""
    try:
        found = json.loads(diagnostics)
    except ValueError:
        return {}
    return found if isinstance(found, dict) else {}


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
            solve = _solve(diagnostics)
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


def calibrations_of_capture(conn: sqlite3.Connection, capture_id: str) -> list[Calibration]:
    """The calibrations calculated from the capture, and the one it uses; newest first."""
    return _read(
        conn, capture_id,
        "COALESCE(e.source_capture_id, w.capture_id) = ? OR e.id = "
        "(SELECT extrinsic_calibration_id FROM captures WHERE id = ?)",
        (capture_id, capture_id))


def missing_calibration_text(conn: sqlite3.Connection, capture_id: str, needed_by: str) -> str:
    """Why a capture without a calibration cannot be used, and the command that gives it one.

    Names the session's calibration when exactly one places every camera of the
    capture; never assigns it.

    Args:
        conn: The session database.
        capture_id: A capture that uses no calibration.
        needed_by: What needs it, e.g. ``"detect assign"``.

    Returns:
        The message, several sentences.
    """
    number = conn.execute("SELECT capture_number FROM captures WHERE id = ?", (capture_id,)).fetchone()
    name = f"capture {number[0]} ({capture_id[:8]})" if number and number[0] is not None else (
        f"capture {capture_id[:8]}")
    found = calibrations_for_capture(conn, capture_id)
    fitting = [c for c in found if c.cameras and c.covered == c.cameras]
    text = (f"{needed_by} needs calibrated cameras, and {name} uses no camera calibration. If its cameras "
            "did not move since a calibration of the session was made, give the capture that calibration: "
            f"posetrak --session DB extrinsics use CALIBRATION --capture {capture_id[:8]} --cameras-not-moved"
            "; otherwise calibrate the cameras from a capture first.")
    if len(fitting) == 1:
        c = fitting[0]
        flags = " --cameras-not-moved" if c.source_capture_id != capture_id else ""
        flags += " --allow-provisional" if c.provisional else ""
        source = f", made from capture {c.source_capture}" if c.source_capture else ""
        text += (f" The session has exactly one calibration that places all {c.cameras} cameras of the "
                 f"capture: {c.name} ({c.calibration_id}{source}). If the cameras did not move: "
                 f"posetrak --session DB extrinsics use {c.calibration_id[:8]} --capture {capture_id[:8]}{flags}")
    elif fitting:
        text += (f" The session has {len(fitting)} calibrations that place all its cameras: "
                 + ", ".join(f"{c.name} ({c.calibration_id[:8]})" for c in fitting) + ".")
    else:
        text += " No calibration of the session places all the capture's cameras."
        partial = sorted((c for c in found if c.covered >= 2), key=lambda c: -c.covered)[:3]
        if partial:
            text += (" Only the cameras a calibration places are used; these place the most: "
                     + ", ".join(f"{c.name} ({c.calibration_id[:8]}) {c.covered} of {c.cameras}"
                                 for c in partial) + ".")
    return text


def keep_origin(conn: sqlite3.Connection, capture_id: str) -> None:
    """Write onto the calibrations of a capture what is read from the capture and from its
    wand solve records, so that it stays when they are deleted. The caller commits."""
    for found in calibrations_of_capture(conn, capture_id):
        if found.source_capture_id != capture_id:
            continue
        _write_origin(conn, conn, found, found.source_capture)


def _write_origin(source: sqlite3.Connection, target: sqlite3.Connection, found: Calibration,
                  source_label: str | None) -> None:
    """Write what *source* knows of a calibration's origin onto its row in *target*."""
    target.execute(
        "UPDATE extrinsic_calibrations SET source_capture_id = ?, source_capture_label = ?,"
        " source_start_s = ?, source_end_s = ?, floor = ?, provisional = ? WHERE id = ?",
        (found.source_capture_id, source_label, found.start_s, found.end_s, found.floor,
         found.provisional, found.calibration_id))
    record = source.execute(
        "SELECT diagnostics_json FROM wand_extrinsic_candidates"
        " WHERE extrinsic_calibration_id = ?", (found.calibration_id,)).fetchone()
    if record is None:
        return
    for label, fit in held_out_px(_solve(record[0])).items():
        target.execute(
            "UPDATE extrinsic_entries SET fit_px = ? WHERE fit_px IS NULL"
            " AND extrinsic_calibration_id = ? AND camera_instance_id IN"
            " (SELECT id FROM camera_instances WHERE label = ?)",
            (fit, found.calibration_id, label))


def note_other_origins(source: sqlite3.Connection, target: sqlite3.Connection, capture_id: str) -> None:
    """Write onto the calibrations copied with one capture where the others came from.

    A calibration calculated from another capture is copied without that capture. Its row in
    *target* gets that capture's number and name as the label, and what is otherwise read from
    the capture and its wand solve. The caller commits.

    Args:
        source: The session the calibrations were copied from.
        target: The database holding the copies.
        capture_id: ``captures.id`` of the capture that was copied.
    """
    for key, in target.execute("SELECT id FROM extrinsic_calibrations").fetchall():
        found = _read(source, capture_id, "e.id = ?", (key,))[0]
        row = source.execute("SELECT capture_number, label FROM captures WHERE id = ? AND id <> ?",
                             (found.source_capture_id, capture_id)).fetchone()
        if row is not None:
            _write_origin(source, target, found, " ".join(str(v) for v in row if v not in (None, "")))


@dataclass(frozen=True)
class AffectedRun:
    """A tracking run of a capture, made with the calibration being replaced."""

    run_id: str
    name: str | None
    subjects: tuple[str, ...]
    trial: str | None
    ran_at: str

    def describe(self) -> str:
        what = self.name or ", ".join(self.subjects) or f"run {self.run_id[:8]}"
        return " · ".join(part for part in (what, self.trial, local_time(self.ran_at)) if part)


def runs_using(
    conn: sqlite3.Connection, capture_id: str, calibration_id: str
) -> tuple[AffectedRun, ...]:
    """The tracking runs of the capture that used the calibration, oldest first."""
    rows = conn.execute(
        "SELECT r.id, r.name, t.name, r.ran_at FROM tracking_runs r"
        " JOIN pose_observation_sequences s ON s.id = r.observation_sequence_id"
        " LEFT JOIN trials t ON t.id = r.trial_id"
        " WHERE s.shot_id = ? AND r.extrinsic_calibration_id = ? ORDER BY r.ran_at, r.rowid",
        (capture_id, calibration_id)).fetchall()
    return tuple(AffectedRun(run, name, tuple(r[0] for r in conn.execute(
        "SELECT s.name FROM tracking_run_persons p JOIN capture_subjects s ON s.id = p.subject_id"
        " WHERE p.run_id = ? ORDER BY p.person_id", (run,))), trial, ran_at)
        for run, name, trial, ran_at in rows)


@dataclass(frozen=True)
class UsePlan:
    """What has to be asked before a capture uses a calibration."""

    capture_id: str
    new: Calibration
    current: Calibration | None         # the calibration it replaces
    ask_moved: bool                     # calculated elsewhere: have the cameras moved?
    affected_runs: tuple[AffectedRun, ...]  # runs of this capture made with ``current``
    session_has_stage_markers: bool
    current_has_stage_markers: bool
    needs_consent: bool                 # unverified lens calibration

    @property
    def asks(self) -> bool:
        return self.ask_moved or self.current is not None or self.needs_consent


def replaces_another(conn: sqlite3.Connection, capture_id: str, calibration_id: str) -> bool:
    """Whether the capture uses a calibration other than this one."""
    return _capture(conn, capture_id)[1] not in (None, calibration_id)


def plan_use(conn: sqlite3.Connection, capture_id: str, calibration_id: str) -> UsePlan:
    session_id, in_use = _capture(conn, capture_id)
    new = calibration_for_capture(conn, capture_id, calibration_id)
    if new.in_use:  # nothing changes, so there is nothing to ask
        return UsePlan(capture_id, new, None, False, (), False, False, False)
    current = None if in_use is None else calibration_for_capture(conn, capture_id, in_use)
    markers = "SELECT 1 FROM scene_marker_bodies WHERE session_id = ?"
    return UsePlan(
        capture_id, new, current,
        ask_moved=new.source_capture_id != capture_id,
        affected_runs=() if current is None else runs_using(conn, capture_id, in_use),
        session_has_stage_markers=conn.execute(markers, (session_id,)).fetchone() is not None,
        current_has_stage_markers=conn.execute(
            f"{markers} AND source_extrinsic_calibration_id = ?",
            (session_id, in_use)).fetchone() is not None,
        needs_consent=bool(new.provisional))


class UseRefused(ValueError):
    """A capture may not use the calibration yet; *code* says which consent is missing:
    ``no_cameras``, ``cameras_moved``, ``replace`` or ``provisional``."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


def use_calibration(
    conn: sqlite3.Connection,
    capture_id: str,
    calibration_id: str,
    *,
    cameras_not_moved: bool = False,
    replace: bool = False,
    allow_provisional: bool = False,
) -> UsePlan:
    """Make the capture use a calibration of its session; no row is copied.

    Each argument is the user's answer to one question of :func:`plan_use`, and a question
    that applies and was not answered refuses the change. ``cameras_not_moved`` is needed for
    a calibration not calculated from this capture, ``replace`` where the capture uses another
    one (tracking runs made with that one keep it) and ``allow_provisional`` for one with an
    unverified lens calibration. Returns the plan that was carried out.
    """
    plan = plan_use(conn, capture_id, calibration_id)
    if plan.new.in_use:
        return plan
    if not plan.new.covered:
        raise UseRefused("no_cameras", "the calibration places none of this capture's cameras")
    if plan.current is not None and not replace:
        runs = "".join(f"\n  {run.describe()}" for run in plan.affected_runs)
        raise UseRefused(
            "replace",
            f"the capture uses {plan.current.name}; "
            + (f"these tracking runs were made with it and keep it:{runs}" if runs
               else "no tracking run of this capture was made with it"))
    if plan.ask_moved and not cameras_not_moved:
        source = plan.new.source_capture or "a capture that is not recorded"
        raise UseRefused(
            "cameras_moved",
            f"{plan.new.name} was not calculated from this capture (source: {source}); "
            "confirm that the cameras have not moved since")
    if plan.needs_consent and not allow_provisional:
        raise UseRefused("provisional", "the calibration uses an unverified lens calibration")
    with conn:
        conn.execute("UPDATE captures SET extrinsic_calibration_id = ? WHERE id = ?",
                     (calibration_id, capture_id))
        # A wand result records that its own capture has used it.
        conn.execute(
            "UPDATE wand_extrinsic_candidates SET applied_at = ?, provisional_confirmation = ?"
            " WHERE extrinsic_calibration_id = ? AND capture_id = ?",
            (datetime.datetime.now(datetime.timezone.utc).isoformat(), int(plan.needs_consent),
             calibration_id, capture_id))
    return plan


def rename_calibration(conn: sqlite3.Connection, calibration_id: str, name: str) -> None:
    """Name a calibration; an empty name returns to the method, date and time."""
    with conn:
        if not conn.execute("UPDATE extrinsic_calibrations SET name = ? WHERE id = ?",
                            (name.strip() or None, calibration_id)).rowcount:
            raise ValueError(f"unknown calibration {calibration_id!r}")
