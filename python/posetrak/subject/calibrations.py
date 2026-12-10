# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""Calibration trials and the stored results of their steps (``subject_calibrations``)."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone

from posetrak.db.db import generate_id

CALIBRATION_ROLE = "calibration"
KINDS = ("check", "body", "markers")


def set_trial_role(conn: sqlite3.Connection, trial_id: str, role: str | None) -> None:
    """Mark a trial as a calibration trial (``'calibration'``) or as an ordinary one (None)."""
    with conn:
        if conn.execute("UPDATE trials SET role = ? WHERE id = ?", (role, trial_id)).rowcount == 0:
            raise ValueError(f"trial not found: {trial_id!r}")


def calibration_trials(conn: sqlite3.Connection, capture_id: str) -> list[sqlite3.Row]:
    """The capture's calibration trials, by start time."""
    return conn.execute("SELECT * FROM trials WHERE capture_id = ? AND role = ? ORDER BY time_start_s, name",
                        (capture_id, CALIBRATION_ROLE)).fetchall()


def add_result(conn: sqlite3.Connection, subject_id: str, trial_id: str, kind: str, *, method: dict,
               metrics: dict, **columns: str | None) -> str:
    """Store one step result and return its id. *columns* are further ``subject_calibrations`` columns."""
    row = {"id": generate_id(), "subject_id": subject_id, "trial_id": trial_id, "kind": kind,
           "method_json": json.dumps(method), "metrics_json": json.dumps(metrics),
           "created_at": datetime.now(timezone.utc).isoformat(), **columns}
    with conn:
        conn.execute(f"INSERT INTO subject_calibrations ({', '.join(row)}) VALUES ({', '.join('?' * len(row))})",
                     tuple(row.values()))
    return row["id"]


def latest_results(conn: sqlite3.Connection, trial_id: str, subject_id: str) -> dict[str, sqlite3.Row]:
    """The newest result of each kind for the subject on the trial: its step state."""
    rows = conn.execute("SELECT * FROM subject_calibrations WHERE trial_id = ? AND subject_id = ? "
                        "ORDER BY created_at, rowid", (trial_id, subject_id)).fetchall()
    return {r["kind"]: r for r in rows}


def accepted_calibration(conn: sqlite3.Connection, subject_id: str, kind: str | None = None) -> sqlite3.Row | None:
    """The result whose skeleton Run tracker preselects for the person *subject_id*, or None.

    That is the last accepted body or markers result (of *kind* only, if given) made on a calibration trial of the person's
    session. A person has one ``capture_persons`` row per capture, so rows of other captures of the
    session are matched by name.
    """
    return conn.execute(
        "SELECT c.*, t.name AS trial_name FROM capture_persons me "
        "JOIN captures mine ON mine.id = me.capture_id "
        "JOIN captures other ON other.session_id = mine.session_id "
        "JOIN capture_persons p ON p.capture_id = other.id AND p.name = me.name "
        "JOIN subject_calibrations c ON c.subject_id = p.id "
        "JOIN trials t ON t.id = c.trial_id AND t.role = ? "
        "WHERE me.id = ? AND c.accepted_at IS NOT NULL AND c.skeleton_id IS NOT NULL AND c.kind = IFNULL(?, c.kind) "
        "ORDER BY c.accepted_at DESC, c.rowid DESC LIMIT 1",
        (CALIBRATION_ROLE, subject_id, kind)).fetchone()


def use_in_session(conn: sqlite3.Connection, calibration_id: str) -> int:
    """Make the result's skeleton the default of its person in every capture of the session.

    Returns the number of ``capture_persons`` rows changed. A person has one row per capture, so rows
    are matched by name.
    """
    row = conn.execute(
        "SELECT c.skeleton_id, p.name, mine.session_id FROM subject_calibrations c "
        "JOIN capture_persons p ON p.id = c.subject_id JOIN captures mine ON mine.id = p.capture_id "
        "WHERE c.id = ?", (calibration_id,)).fetchone()
    if row is None or row[0] is None:
        raise ValueError(f"calibration {calibration_id!r} has no skeleton")
    with conn:
        return conn.execute(
            "UPDATE capture_persons SET default_skeleton_id = ?, default_calibration_id = ? WHERE name = ? "
            "AND capture_id IN (SELECT id FROM captures WHERE session_id = ?)",
            (row[0], calibration_id, row[1], row[2])).rowcount


def calibration_in_use(conn: sqlite3.Connection, subject_id: str) -> sqlite3.Row | None:
    """:func:`accepted_calibration`, if the user chose to use it for the person in some capture."""
    row = accepted_calibration(conn, subject_id)
    if row is None or conn.execute("SELECT 1 FROM capture_persons WHERE default_calibration_id = ?",
                                   (row["id"],)).fetchone() is None:
        return None
    return row
