# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""ranges.py — the time ranges of a dot review, the proposals shown in them and the progress made.

A range is used either to learn from (``learn``) or only to score against (``score``); time outside
every range is learning footage. The review lists every tracklet that any proposal pass of the
detection run listed, each with its newest proposal, so that a pass over another time does not take
earlier ones out of view. A tracklet reaching into a score range keeps the proposal of the set pinned
on that range instead, whatever later passes say: the score has to say what the reviewer saw. The
pin is made when the range is first shown and a proposal set covers it.

Times are seconds on the detection run's timing. A *clock* here is anything with ``time_of(camera,
frame)`` and ``frame_at(camera, time)``.
"""
from __future__ import annotations

import sqlite3
import uuid
from dataclasses import dataclass, replace

from posetrak.calibration.session_cameras import load_run_timing, require_file_numbering
from posetrak.markers.review import (
    SECTION_SLOTS, Edit, Proposal, decisions, is_decided, overlaps, parts, tracklet_segments,
)

ROLES = ("learn", "score")


class RunClock:
    """Frames and times of the cameras of a detection run."""

    def __init__(self, conn: sqlite3.Connection, detection_run_id: str) -> None:
        """*conn* must return rows by name (``sqlite3.Row``)."""
        self.sync, self.svid_by_cam = load_run_timing(conn, detection_run_id)
        self.labels = {r[0]: r[1] for r in conn.execute("SELECT id, label FROM camera_instances")}
        # Frames per video of a time map; empty for manual sync points.
        self.frame_counts = require_file_numbering(self.sync, self.labels)

    def time_of(self, cam: str, frame: int) -> float:
        svid = self.svid_by_cam[cam]
        t = self.sync.frame_to_global_time(frame, svid)
        if t is None:  # past the last frame of a time map video: one frame period on per frame
            last = self.frame_counts[svid] - 1
            end, before = (self.sync.frame_to_global_time(f, svid) for f in (last, last - 1))
            t = end + (frame - last) * (end - before)
        return t

    def frame_at(self, cam: str, t: float) -> int:
        svid = self.svid_by_cam[cam]
        frame = self.sync.lookup(t, svid)
        if frame is None:  # outside a time map video: its nearer end
            frame = 0 if t < self.time_of(cam, 0) else self.frame_counts[svid] - 1
        return int(frame)


@dataclass(frozen=True)
class Range:
    id: str
    name: str
    time_start_s: float
    time_end_s: float
    role: str                          # learn | score
    shown_proposal_set: str | None = None

    def meets(self, t0: float, t1: float) -> bool:
        """Whether the span [t0, t1) has time in the range."""
        return t0 < self.time_end_s and t1 > self.time_start_s


def load_ranges(conn: sqlite3.Connection, trial_id: str, detection_run_id: str) -> list[Range]:
    """The ranges of the trial for the run, by start time."""
    return [Range(*r) for r in conn.execute(
        "SELECT id, name, time_start_s, time_end_s, role, shown_proposal_set FROM dot_review_ranges"
        " WHERE trial_id=? AND detection_run_id=? ORDER BY time_start_s, time_end_s, name",
        (trial_id, detection_run_id))]


def add_range(conn: sqlite3.Connection, trial_id: str, detection_run_id: str, name: str, t0: float, t1: float,
              role: str) -> str:
    """Store a range and return its id.

    Raises
    ------
    ValueError
        For an empty name or span, an unknown role, a name in use, or an overlap involving a score
        range.
    """
    name = name.strip()
    if role not in ROLES:
        raise ValueError(f"role must be one of {', '.join(ROLES)}")
    if not name:
        raise ValueError("a range needs a name")
    if not t1 > t0:
        raise ValueError(f"a range must end after it starts ({t0:g} - {t1:g} s)")
    for other in load_ranges(conn, trial_id, detection_run_id):
        if other.name == name:
            raise ValueError(f"there is already a range '{name}'")
        if "score" in (role, other.role) and other.meets(t0, t1):
            raise ValueError(f"a score range overlaps no other range: '{other.name}' is {other.role}, "
                             f"{other.time_start_s:g}-{other.time_end_s:g} s")
    range_id = str(uuid.uuid4())
    conn.execute(
        "INSERT INTO dot_review_ranges (id, trial_id, detection_run_id, name, time_start_s, time_end_s, role)"
        " VALUES (?,?,?,?,?,?,?)", (range_id, trial_id, detection_run_id, name, t0, t1, role))
    conn.commit()
    return range_id


def remove_range(conn: sqlite3.Connection, range_id: str) -> None:
    conn.execute("DELETE FROM dot_review_ranges WHERE id=?", (range_id,))
    conn.commit()


def shown_proposals(conn: sqlite3.Connection, detection_run_id: str, ranges: list[Range], clock,
                    *, pin: bool = False) -> list[Proposal]:
    """One proposal per tracklet any pass listed, as the review shows it (see the module docstring).

    A tracklet in a score range that the pinned set does not list is returned without a slot. A
    score range without a pinned set gets the newest set listing a tracklet in it; with *pin* that
    choice is stored, which is what putting the range on screen means.
    """
    rows = conn.execute(
        "SELECT proposal_set, camera_instance_id, tracklet_id, first_frame, last_frame, slot_name, cost_px,"
        " margin_px, support, confidence, check_reason, switch_first_frame, switch_last_frame, switch_slot,"
        " unsettled_previous_slot, placement_set_id"
        " FROM dot_assignment_proposals WHERE detection_run_id=? ORDER BY created_at, rowid",
        (detection_run_id,)).fetchall()
    newest: dict[tuple[str, int], Proposal] = {}
    sets: dict[str, dict[tuple[str, int], Proposal]] = {}
    for set_id, *values in (tuple(r) for r in rows):
        p = Proposal(*values)
        newest[p.camera_id, p.tracklet_id] = sets.setdefault(set_id, {})[p.camera_id, p.tracklet_id] = p
    shown = dict(newest)
    score = [r for r in ranges if r.role == "score"]
    spans = {key: (clock.time_of(p.camera_id, p.first_frame), clock.time_of(p.camera_id, p.last_frame + 1))
             for key, p in newest.items()} if score else {}
    for r in score:
        inside = [key for key, span in spans.items() if r.meets(*span)]
        pinned = r.shown_proposal_set
        if pinned is None:
            pinned = next((s for s in reversed(sets) if any(k in sets[s] for k in inside)), None)
            if pinned is None:
                continue
            if pin:
                conn.execute("UPDATE dot_review_ranges SET shown_proposal_set=? WHERE id=?", (pinned, r.id))
                conn.commit()
        for key in inside:
            shown[key] = sets.get(pinned, {}).get(key) or replace(
                newest[key], slot=None, support="alone", confidence="none", check_reason=None,
                switch_first_frame=None, switch_last_frame=None, switch_slot=None, placement_set_id=None)
    return list(shown.values())


@dataclass
class Cell:
    """Progress of one camera in one range. Counts are of tracklet parts (a tracklet that has not
    been split is one part) with time in the range; seconds are their time inside it."""

    range: Range
    camera_id: str
    proposed: int = 0                  # parts with a proposed slot
    decided: int = 0                   # of those, decided by a person
    proposed_s: float = 0.0
    decided_s: float = 0.0
    to_check: int = 0                  # undecided, proposal not high
    other_decided: int = 0             # decided parts without a proposed slot
    bulk: int = 0                      # decided parts whose latest decision was made in bulk
    flagged: int = 0                   # decided parts on a slot that another dot holds at the same time
    first_undecided: tuple[int, int, int] | None = None    # (tracklet id, first, last frame of the part)


def progress(clock, ranges: list[Range], proposals: list[Proposal],
             edits: dict[tuple[str, int], list[Edit]], cameras: list[str]) -> list[Cell]:
    """A :class:`Cell` per range and camera of *cameras*, range by range. *proposals* are those on
    screen (:func:`shown_proposals`), *edits* those of the review by (camera, tracklet id), oldest
    first."""
    by_cam: dict[str, list[Proposal]] = {c: [] for c in cameras}
    for p in proposals:
        by_cam[p.camera_id].append(p)
    out = []
    for r in ranges:
        for cam, mine in by_cam.items():
            cell, first_at = Cell(r, cam), float("inf")
            held, claims = [], []      # slot spans of each decided part; all slot spans in the range
            for p in mine:
                if not r.meets(clock.time_of(cam, p.first_frame), clock.time_of(cam, p.last_frame + 1)):
                    continue
                own = edits.get((cam, p.tracklet_id), [])
                segs = [(f0, f1, slot, origin, max(clock.time_of(cam, f0), r.time_start_s),
                         min(clock.time_of(cam, f1 + 1), r.time_end_s))
                        for f0, f1, slot, origin in tracklet_segments(p.first_frame, p.last_frame, p, own)]
                claims += [(s, a, b) for _, _, s, _, a, b in segs if s is not None and s not in SECTION_SLOTS and b > a]
                for part in parts(p.first_frame, p.last_frame, own):
                    t0 = max(clock.time_of(cam, part[0]), r.time_start_s)
                    t1 = min(clock.time_of(cam, part[1] + 1), r.time_end_s)
                    if t1 <= t0:
                        continue
                    done = is_decided(part, own)
                    if p.slot is not None:
                        cell.proposed += 1
                        cell.proposed_s += t1 - t0
                        if done:
                            cell.decided += 1
                            cell.decided_s += t1 - t0
                        else:
                            cell.to_check += p.confidence != "high"
                            if t0 < first_at:
                                first_at, cell.first_undecided = t0, (p.tracklet_id, *part)
                    elif done:
                        cell.other_decided += 1
                    if done:
                        cell.bulk += decisions(part, own)[-1].method == "bulk"
                        held.append([(s, a, b) for f0, f1, s, origin, a, b in segs
                                     if origin == "edit" and part[0] <= f0 and f1 <= part[1]])
            twice = overlaps(claims)
            cell.flagged = sum(any(s == slot and a < t1 and b > t0 for s, a, b in spans for slot, t0, t1 in twice)
                               for spans in held)
            out.append(cell)
    return out
