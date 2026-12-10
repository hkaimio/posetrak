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
from datetime import datetime
from statistics import median

from posetrak.tracker.explain import not_recorded

NOT_RECORDED = not_recorded("dots")
NEVER_OFFERED = "the run never offered this tracklet to its dot assignment"
DEFAULT_GATE = 9.21                    # the tracker's assignment gate where a configuration names none
MODIFIER_TEXT = {"segmentation_mask": "mask", "tracklet_assignment": "its decision or proposal",
                 "candidate_ownership": "dot ownership", "keypoint_class": "keypoint type",
                 "reacquisition_gate": "reacquisition check", "cross_view_corroboration": "other cameras"}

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
    return summarise(conn.execute(sql, args).fetchall(), markers)


def summarise(rows: list, markers: list[str]) -> list[OutcomeShare]:
    """The shares of outcome rows (outcome, marker_idx, mahal_cost, excluded_by), most frequent first."""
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


def line(shares: list[OutcomeShare], gate: float | None = None) -> str:
    """The shares as one line; with *gate*, a cost is given against it."""
    if not shares:
        return NEVER_OFFERED
    parts = []
    for s in shares:
        text = f"{OUTCOME_TEXT[s.outcome]} {round(100 * s.share)} %"
        if s.outcome == "excluded" and s.excluded_by:
            text += f" by {MODIFIER_TEXT.get(s.excluded_by, s.excluded_by)}"
        if s.slot is not None and s.outcome != "assigned":
            text += f", nearest {s.slot}"
        if s.median_cost is not None and s.outcome in ("outside_gate", "slot_taken"):
            text += f", cost {s.median_cost:.1f}"
            if gate is not None and s.outcome == "outside_gate":
                text += f" against gate {gate:.1f}"
        parts.append(text)
    return "; ".join(parts)


def describe(conn: sqlite3.Connection, run_id: str, camera_label: str, tracklet_id: int,
             person_id: int | None = None) -> str:
    """One line for the "why" box: the share of steps per outcome, with the nearest slot and cost."""
    if not recorded(conn, run_id):
        return NOT_RECORDED
    return line(tracklet_outcomes(conn, run_id, camera_label, tracklet_id, person_id))


def runs_of(conn: sqlite3.Connection, detection_run_id: str, trial_id: str,
            subjects: set[str]) -> list[tuple[str, str]]:
    """(tracking run id, display name) of the complete runs that were given dot rules of
    *detection_run_id*, whose tracklet ids they share, for one of *subjects* in *trial_id*; newest first."""
    out: dict[str, str] = {}
    for run_id, name, ran_at, trial, subject in conn.execute(
            "SELECT r.id, r.name, r.ran_at, p.dot_edits_trial_id, p.subject_id FROM tracking_run_persons p"
            " JOIN tracking_runs r ON r.id = p.run_id WHERE p.dot_detection_run_id=? AND r.status='complete'"
            " ORDER BY r.ran_at DESC", (detection_run_id,)):
        if (trial is None or trial == trial_id) and (subject is None or subject in subjects):
            out[run_id] = name or f"of {_local(ran_at)}"
    names = list(out.values())
    return [(run_id, name if names.count(name) == 1 else f"{name} ({run_id[:4]})")
            for run_id, name in out.items()]


def _local(utc: str) -> str:
    try:
        return datetime.fromisoformat(utc.replace("Z", "+00:00")).astimezone().strftime("%d.%m. %H:%M")
    except ValueError:
        return utc


@dataclass(frozen=True)
class RunOutcomes:
    """All outcome rows of one run for some of its subjects, held by tracklet."""

    markers: list[str]
    rows: dict            # (camera label, tracklet id) -> [(outcome, marker_idx, cost, excluded_by, frame, person)]
    subjects: dict        # person_id -> capture_subjects.id
    gates: dict           # person_id -> the assignment gate its dots were given
    recorded: bool

    def line(self, camera_label: str, tracklet_id: int) -> str:
        """:func:`describe` of the tracklet, with the gate."""
        if not self.recorded:
            return NOT_RECORDED
        rows = self.rows.get((camera_label, tracklet_id), [])
        persons = Counter(r[5] for r in rows)
        return line(summarise(rows, self.markers), self.gates[persons.most_common(1)[0][0]] if rows else None)

    def assigned(self) -> dict:
        """(camera label, tracklet id) -> [(video frame, marker name, subject id)] of the assigned steps,
        in frame order."""
        out = {}
        for key, rows in self.rows.items():
            found = sorted((r[4], self.markers[r[1]], self.subjects[r[5]]) for r in rows if r[0] == "assigned")
            if found:
                out[key] = found
        return out


def load_run(conn: sqlite3.Connection, run_id: str, subjects: set[str]) -> RunOutcomes:
    """The outcome rows of a run for those of its subjects that are in *subjects* (or unnamed). About
    400 000 rows per minute of footage, so a reader with a window calls it off its GUI thread."""
    cameras, markers, config = conn.execute(
        "SELECT active_camera_ids, marker_names, tracker_config_id FROM tracking_runs WHERE id=?", (run_id,)).fetchone()
    cameras, markers = json.loads(cameras or "[]"), json.loads(markers or "[]")
    general, person, obj = conn.execute(
        "SELECT dot_assignment_gate_mahalanobis, person_dot_gate_mahalanobis, object_dot_gate_mahalanobis"
        " FROM tracker_configs WHERE id=?", (config,)).fetchone() or (None, None, None)
    persons, gates = {}, {}
    for person_id, subject, capture_object in conn.execute(
            "SELECT person_id, subject_id, capture_object_id FROM tracking_run_persons WHERE run_id=?", (run_id,)):
        if subject is None or subject in subjects:
            persons[person_id] = subject
            gates[person_id] = (obj if capture_object else person) or general or DEFAULT_GATE
    rows: dict = {}
    for cam, tracklet, outcome, marker, cost, excluded, frame, who in conn.execute(
            "SELECT camera_idx, tracklet_id, outcome, marker_idx, mahal_cost, excluded_by, video_frame, person_id"
            " FROM tracking_dot_outcomes WHERE run_id=?", (run_id,)):
        if who in persons:
            rows.setdefault((cameras[cam], tracklet), []).append((outcome, marker, cost, excluded, frame, who))
    return RunOutcomes(markers, rows, persons, gates, recorded(conn, run_id))
