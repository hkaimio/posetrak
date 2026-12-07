# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""dot_outcomes.py — what a tracking run did with a dot tracklet.

A run made with the ``dots`` explanation topic records, for every dot candidate of a step, whether it won a slot or why not
(``tracking_dot_outcomes``). A tracklet is a run of candidates of one camera, so its outcome
rows say how the run treated it: which share of its steps it was assigned, outside every gate,
excluded by a modifier, and so on, and which slot it was nearest to.
"""
from __future__ import annotations

import json
import sqlite3
from collections import Counter
from dataclasses import dataclass
from statistics import median

from posetrak.tracker.explain import not_recorded

NOT_RECORDED = not_recorded("dots")

OUTCOME_TEXT = {
    "assigned": "assigned",
    "slot_taken": "slot taken",
    "outside_gate": "outside gate",
    "excluded": "excluded",
    "no_slot": "no slot",
}


@dataclass(frozen=True)
class OutcomeShare:
    outcome: str
    steps: int
    share: float            # of the tracklet's recorded steps
    slot: str | None        # the slot most often named by those rows; None for no_slot
    median_cost: float | None
    excluded_by: str        # the modifier most often named; '' unless excluded


def recorded(conn: sqlite3.Connection, run_id: str) -> bool:
    """Whether the run has outcome rows (runs from before the table, or made without the ``dots``
    explanation topic, have none)."""
    return conn.execute("SELECT 1 FROM tracking_dot_outcomes WHERE run_id=? LIMIT 1", (run_id,)).fetchone() is not None


def tracklet_outcomes(conn: sqlite3.Connection, run_id: str, camera_label: str, tracklet_id: int,
                      person_id: int | None = None) -> list[OutcomeShare]:
    """The outcomes of one tracklet of a camera in a run, most frequent first; empty if none were
    recorded for it."""
    run = conn.execute("SELECT active_camera_ids, marker_names FROM tracking_runs WHERE id=?", (run_id,)).fetchone()
    cameras, markers = json.loads(run[0] or "[]"), json.loads(run[1] or "[]")
    if camera_label not in cameras:
        return []
    sql = ("SELECT outcome, marker_idx, mahal_cost, excluded_by FROM tracking_dot_outcomes"
           " WHERE run_id=? AND camera_idx=? AND tracklet_id=?")
    args: list = [run_id, cameras.index(camera_label), tracklet_id]
    if person_id is not None:
        sql += " AND person_id=?"
        args.append(person_id)
    rows = conn.execute(sql, args).fetchall()
    groups: dict[str, list] = {}
    for row in rows:
        groups.setdefault(row[0], []).append(row)
    result = []
    for outcome, members in groups.items():
        slots = Counter(markers[m[1]] for m in members if m[1] is not None)
        by = Counter(m[3] for m in members if m[3])
        costs = [m[2] for m in members if m[2] is not None]
        result.append(OutcomeShare(outcome, len(members), len(members) / len(rows),
                                   slots.most_common(1)[0][0] if slots else None,
                                   median(costs) if costs else None,
                                   by.most_common(1)[0][0] if by else ""))
    return sorted(result, key=lambda s: -s.steps)


def describe(conn: sqlite3.Connection, run_id: str, camera_label: str, tracklet_id: int,
             person_id: int | None = None) -> str:
    """One line for the "why" box: the share of steps per outcome, with the nearest slot and cost."""
    if not recorded(conn, run_id):
        return NOT_RECORDED
    shares = tracklet_outcomes(conn, run_id, camera_label, tracklet_id, person_id)
    if not shares:
        return "the run never offered this tracklet to its dot assignment"
    parts = []
    for s in shares:
        text = f"{OUTCOME_TEXT[s.outcome]} {round(100 * s.share)} %"
        if s.outcome == "excluded" and s.excluded_by:
            text += f" by {s.excluded_by}"
        if s.slot is not None and s.outcome != "assigned":
            text += f", nearest {s.slot}"
        if s.median_cost is not None and s.outcome in ("outside_gate", "slot_taken"):
            text += f", cost {s.median_cost:.1f}"
        parts.append(text)
    return "; ".join(parts)
