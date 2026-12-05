# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""review.py — storage of dot-assignment proposals and the human edits made over them.

A proposal says which slot a dot tracklet probably is (see autolabel.py); an edit is a
human decision. :func:`effective_slot` combines them: the latest assign, reject or other edit
covering a frame wins, then the proposal unless a forbid edit rules it out. A split edit decides
nothing; it cuts a tracklet into :func:`parts` that are reviewed separately.

A tracklet a human has classed as clutter or as another subject's marker has the pseudo-slot
:data:`NOT_A_MARKER` or :data:`OTHER_SUBJECT`; one nobody has decided about has no slot.
"""
from __future__ import annotations

import json
import sqlite3
import uuid
from collections import Counter
from dataclasses import dataclass


NOT_A_MARKER = "<not a marker>"
OTHER_SUBJECT = "<other subject>"
SECTION_SLOTS = (NOT_A_MARKER, OTHER_SUBJECT)      # pseudo-slots: any number of dots may have one at once


@dataclass(frozen=True)
class Edit:
    camera_id: str
    tracklet_id: int
    kind: str                      # assign | forbid | reject | other | split
    slot: str | None
    first_frame: int | None = None
    last_frame: int | None = None
    created_at: str = ""
    id: str = ""                   # the stored row's id; empty for an edit not stored yet
    method: str | None = None      # one | bulk | carried; None: a split, or not recorded
    subject_id: str | None = None
    carried_from_id: str | None = None   # the edit of another detection run this one was copied from

    def covers(self, frame: int) -> bool:
        return self.first_frame is None or self.first_frame <= frame <= (self.last_frame or self.first_frame)


@dataclass(frozen=True)
class Proposal:
    camera_id: str
    tracklet_id: int
    first_frame: int
    last_frame: int
    slot: str | None            # None: on the subject but no slot fitted
    cost_px: float
    margin_px: float
    support: str
    confidence: str
    check_reason: str | None = None           # why a proposal with a slot is not ``high``; see autolabel.py
    switch_first_frame: int | None = None     # the stretch sitting on another slot, if there is one
    switch_last_frame: int | None = None
    switch_slot: str | None = None            # the nearer slot in that stretch
    # saved from a review whose refit had changed this proposal with nobody having decided: the slot
    # before, "" for none
    unsettled_previous_slot: str | None = None
    placement_set_id: str | None = None       # the placement set that predicted the slot, if recorded
    subject_id: str | None = None             # capture_subjects.id of whose slot it is, if recorded
    pose_run_id: str | None = None            # the tracking run that predicted the bones, if recorded


def save_proposals(conn: sqlite3.Connection, detection_run_id: str, pose_run_id: str | None,
                   rows: list[Proposal], subject_id: str | None = None, proposal_set: str | None = None) -> str:
    """Write *rows* as a new proposal set, or add them to *proposal_set* (a further time range of the
    same set); returns the set's id. A row that names no subject or pose run is *subject_id*'s, from
    *pose_run_id*."""
    proposal_set = proposal_set or str(uuid.uuid4())
    conn.executemany(
        "INSERT INTO dot_assignment_proposals (id, detection_run_id, subject_id, camera_instance_id, tracklet_id,"
        " first_frame, last_frame, slot_name, cost_px, margin_px, support, confidence, pose_run_id, proposal_set,"
        " check_reason, switch_first_frame, switch_last_frame, switch_slot, unsettled_previous_slot,"
        " placement_set_id) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        [(str(uuid.uuid4()), detection_run_id, (r.subject_id or subject_id) if r.slot is not None else None,
          r.camera_id, r.tracklet_id, r.first_frame, r.last_frame,
          r.slot, r.cost_px, r.margin_px, r.support, r.confidence, r.pose_run_id or pose_run_id, proposal_set,
          r.check_reason, r.switch_first_frame, r.switch_last_frame, r.switch_slot,
          r.unsettled_previous_slot, r.placement_set_id) for r in rows])
    conn.commit()
    return proposal_set


def load_proposals(conn: sqlite3.Connection, detection_run_id: str, proposal_set: str | None = None) -> list[Proposal]:
    """The newest proposal set of the run, or the given one."""
    if proposal_set is None:
        row = conn.execute("SELECT proposal_set FROM dot_assignment_proposals WHERE detection_run_id=?"
                           " ORDER BY created_at DESC LIMIT 1", (detection_run_id,)).fetchone()
        if row is None:
            return []
        proposal_set = row[0]
    return [Proposal(*r) for r in conn.execute(
        "SELECT camera_instance_id, tracklet_id, first_frame, last_frame, slot_name, cost_px, margin_px,"
        " support, confidence, check_reason, switch_first_frame, switch_last_frame, switch_slot,"
        " unsettled_previous_slot, placement_set_id, subject_id, pose_run_id"
        " FROM dot_assignment_proposals WHERE proposal_set=?", (proposal_set,))]


def add_edit(conn: sqlite3.Connection, trial_id: str, detection_run_id: str, edit: Edit) -> str:
    """Store *edit* and return its id. An edit that has an id or a time keeps it, so that a removed
    edit can be put back as it was."""
    edit_id = edit.id or str(uuid.uuid4())
    conn.execute(
        "INSERT INTO dot_assignment_edits (id, trial_id, detection_run_id, subject_id, camera_instance_id,"
        " tracklet_id, first_frame, last_frame, kind, slot_name, method, carried_from_id, created_at)"
        " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,COALESCE(?, strftime('%Y-%m-%dT%H:%M:%SZ','now')))",
        (edit_id, trial_id, detection_run_id, edit.subject_id, edit.camera_id, edit.tracklet_id,
         edit.first_frame, edit.last_frame, edit.kind, edit.slot, edit.method, edit.carried_from_id,
         edit.created_at or None))
    conn.commit()
    return edit_id


def remove_edit(conn: sqlite3.Connection, edit_id: str) -> None:
    conn.execute("DELETE FROM dot_assignment_edits WHERE id=?", (edit_id,))
    conn.commit()


def load_edits(conn: sqlite3.Connection, trial_id: str, detection_run_id: str) -> list[Edit]:
    """All edits of the trial for the run, oldest first."""
    return [Edit(*r) for r in conn.execute(
        "SELECT camera_instance_id, tracklet_id, kind, slot_name, first_frame, last_frame, created_at, id,"
        " method, subject_id, carried_from_id"
        " FROM dot_assignment_edits WHERE trial_id=? AND detection_run_id=? ORDER BY created_at, rowid",
        (trial_id, detection_run_id))]


@dataclass(frozen=True)
class FlagDismissal:
    """A person's statement that a flag on a decision is no cause for concern. The decision stays."""

    camera_id: str
    tracklet_id: int
    first_frame: int               # of the decided stretch the flag was on
    slot: str                      # the decided slot
    about: tuple                   # posetrak.markers.fit.Flag.about of the flag when dismissed
    created_at: str = ""
    id: str = ""                   # the stored row's id; empty for one not stored yet

    @property
    def flag_id(self) -> tuple:
        return self.camera_id, self.tracklet_id, self.first_frame, self.slot


def add_flag_dismissal(conn: sqlite3.Connection, trial_id: str, detection_run_id: str, d: FlagDismissal) -> str:
    """Store *d* and return its id. One that has an id or a time keeps it, so that a removed
    dismissal can be put back as it was."""
    dismissal_id = d.id or str(uuid.uuid4())
    conn.execute(
        "INSERT INTO dot_flag_dismissals (id, trial_id, detection_run_id, camera_instance_id, tracklet_id,"
        " first_frame, slot_name, reasons_json, created_at)"
        " VALUES (?,?,?,?,?,?,?,?,COALESCE(?, strftime('%Y-%m-%dT%H:%M:%SZ','now')))",
        (dismissal_id, trial_id, detection_run_id, d.camera_id, d.tracklet_id, d.first_frame, d.slot,
         json.dumps(d.about), d.created_at or None))
    conn.commit()
    return dismissal_id


def remove_flag_dismissal(conn: sqlite3.Connection, dismissal_id: str) -> None:
    conn.execute("DELETE FROM dot_flag_dismissals WHERE id=?", (dismissal_id,))
    conn.commit()


def load_flag_dismissals(conn: sqlite3.Connection, trial_id: str, detection_run_id: str) -> list[FlagDismissal]:
    """All flag dismissals of the trial for the run, oldest first."""
    return [FlagDismissal(*r[:4], tuple(map(tuple, json.loads(r[4]))), r[5], r[6]) for r in (
        tuple(row) for row in conn.execute(
            "SELECT camera_instance_id, tracklet_id, first_frame, slot_name, reasons_json, created_at, id"
            " FROM dot_flag_dismissals WHERE trial_id=? AND detection_run_id=? ORDER BY created_at, rowid",
            (trial_id, detection_run_id)))]


def effective_slot(proposal: Proposal | None, edits: list[Edit], frame: int) -> tuple[str | None, str]:
    """(slot, origin) of a tracklet at *frame*; origin is ``edit``, ``proposal`` or ``none``.

    *edits* are those of the tracklet, oldest first.
    """
    covering = [e for e in edits if e.covers(frame)]
    for e in reversed(covering):
        if e.kind == "assign":
            return e.slot, "edit"
        if e.kind == "reject":
            return NOT_A_MARKER, "edit"
        if e.kind == "other":
            return OTHER_SUBJECT, "edit"
    if proposal is not None and not any(e.kind == "forbid" and e.slot == proposal.slot for e in covering):
        return proposal.slot, "proposal"
    return None, "none"


@dataclass(frozen=True)
class Rule:
    """One line of the tracker's tracklet-assignment file, and where it came from."""

    camera_id: str
    tracklet_id: int
    first_frame: int | None            # None with last_frame: the whole tracklet
    last_frame: int | None
    kind: str                          # assign | suggest | forbid | reject | other
    slot: str | None
    origin: str                        # proposal | edit
    proposal_set: str | None = None    # of a rule from a proposal


def tracklet_rules(conn: sqlite3.Connection, trial_id: str | None, detection_run_id: str,
                   proposals: list[tuple[str, Proposal]] = (), subject_id: str | None = None) -> list[Rule]:
    """The rules a tracking run gets from *proposals*, each with its proposal set (see
    :func:`posetrak.markers.ranges.followed_proposals`), and from the human edits of *trial_id*.

    The proposals come first, so that an edit overrides them: a high-confidence proposal as an
    ``assign`` rule (the tracker follows it), any other as a ``suggest`` rule (its slot only gets
    cheaper). A tracklet with one proposal gets a rule for all of it; one with several (parts, or
    passes over two ranges) gets a rule for the frames of each. The edits follow in the order
    they were made.

    With *subject_id*, the one subject the run tracks, a slot of another subject says that the dot
    is not the tracked one's: a high proposal or an assignment of it becomes an ``other`` rule, and
    a doubtful proposal or a refusal of it says nothing.
    """
    rows = Counter((p.camera_id, p.tracklet_id) for _, p in proposals)
    out = []
    for proposal_set, p in proposals:
        if p.slot is None:
            continue
        frames = (p.first_frame, p.last_frame) if rows[p.camera_id, p.tracklet_id] > 1 else (None, None)
        kind, slot = "assign" if p.confidence == "high" else "suggest", p.slot
        if subject_id is not None and p.subject_id not in (None, subject_id):
            if kind != "assign":
                continue
            kind, slot = "other", None
        out.append(Rule(p.camera_id, p.tracklet_id, *frames, kind, slot, "proposal", proposal_set))
    if trial_id is None:
        return out
    owners = None
    for e in load_edits(conn, trial_id, detection_run_id):
        if e.kind == "split":
            continue
        kind, slot, whose = e.kind, e.slot, e.subject_id
        if subject_id is not None and slot is not None:
            if whose is None:
                if owners is None:
                    owners = slot_owners(conn, detection_run_id)
                whose = owners.get(slot)
            if whose not in (None, subject_id):
                if kind != "assign":
                    continue
                kind, slot = "other", None
        out.append(Rule(e.camera_id, e.tracklet_id, e.first_frame, e.last_frame, kind, slot, "edit"))
    return out


def slot_owners(conn: sqlite3.Connection, detection_run_id: str) -> dict[str, str]:
    """slot name -> the one subject of the run's capture whose newest placement set has it; names
    that several subjects have are left out. For decisions that name no subject."""
    found: dict[str, set[str]] = {}
    for subject, name in conn.execute(
            "SELECT s.id, m.marker_name FROM detection_runs d JOIN capture_subjects s ON s.capture_id = d.shot_id"
            " JOIN marker_placement_sets p ON p.subject_id = s.id JOIN marker_placements m ON m.set_id = p.id"
            " WHERE d.id = ? AND s.deleted = 0 AND p.rowid = (SELECT rowid FROM marker_placement_sets"
            "  WHERE subject_id = s.id ORDER BY created_at DESC, rowid DESC LIMIT 1)", (detection_run_id,)):
        found.setdefault(name, set()).add(subject)
    return {name: next(iter(who)) for name, who in found.items() if len(who) == 1}


def write_rules(conn: sqlite3.Connection, rules: list[Rule], path) -> None:
    """Write *rules* as the CSV the tracker reads (``posetrak-tracker track --tracklet-assignments``)."""
    labels = {r[0]: r[1] for r in conn.execute("SELECT id, label FROM camera_instances")}
    with open(path, "w", encoding="utf-8", newline="") as f:
        f.write("camera_label,tracklet_id,first_frame,last_frame,kind,marker_name\n")
        for r in rules:
            values = (labels[r.camera_id], r.tracklet_id, r.first_frame, r.last_frame, r.kind, r.slot)
            f.write(",".join("" if v is None else str(v) for v in values) + "\n")


def parts(first_frame: int, last_frame: int, edits: list[Edit]) -> list[tuple[int, int]]:
    """The (first, last) frames of the parts the split edits cut a tracklet into."""
    starts = sorted({first_frame} | {e.first_frame for e in edits
                                     if e.kind == "split" and first_frame < e.first_frame <= last_frame})
    return list(zip(starts, [s - 1 for s in starts[1:]] + [last_frame]))


def decisions(part: tuple[int, int], edits: list[Edit]) -> list[Edit]:
    """The edits of a tracklet, other than splits, that cover some frame of *part*."""
    return [e for e in edits if e.kind != "split" and
            (e.first_frame is None or (e.first_frame <= part[1] and (e.last_frame or e.first_frame) >= part[0]))]


def is_decided(part: tuple[int, int], edits: list[Edit]) -> bool:
    """Whether a person has said what the part is: an assign, reject or other edit on any of it,
    or a forbid edit on all of it. A forbid edit that only reaches into a part, as one made before
    a split can, leaves the part to be decided."""
    return any(e.kind != "forbid" or e.first_frame is None or
               (e.first_frame <= part[0] and (e.last_frame or e.first_frame) >= part[1])
               for e in decisions(part, edits))


def tracklet_segments(first_frame: int, last_frame: int, proposal: Proposal | None,
                      edits: list[Edit]) -> list[tuple[int, int, str | None, str]]:
    """:func:`segments` of each part in turn, so that two parts with one slot stay apart."""
    return [s for first, last in parts(first_frame, last_frame, edits) for s in segments(first, last, proposal, edits)]


def overlaps(spans: list[tuple[str, float, float]]) -> list[tuple[str, float, float]]:
    """Where two of the (slot, from, to) spans of one camera claim one slot at once: (slot, from, to)."""
    by_slot: dict[str, list[tuple[float, float]]] = {}
    for slot, t0, t1 in spans:
        by_slot.setdefault(slot, []).append((t0, t1))
    out = []
    for slot, found in by_slot.items():
        found.sort()
        for i, (a0, a1) in enumerate(found):
            for b0, b1 in found[i + 1:]:
                if b0 >= a1:
                    break
                out.append((slot, b0, min(a1, b1)))
    return out


def segments(first_frame: int, last_frame: int, proposal: Proposal | None, edits: list[Edit]) -> list[tuple[int, int, str | None, str]]:
    """The tracklet split into runs of frames with one effective slot: (first, last, slot, origin).

    Edits with a frame range can change the slot part way through a tracklet.
    """
    cuts = {first_frame, last_frame + 1}
    for e in edits:
        if e.first_frame is not None:
            cuts.update((max(first_frame, e.first_frame), min(last_frame, e.last_frame or e.first_frame) + 1))
    bounds = sorted(c for c in cuts if first_frame <= c <= last_frame + 1)
    out: list[tuple[int, int, str | None, str]] = []
    for a, b in zip(bounds, bounds[1:]):
        slot, origin = effective_slot(proposal, edits, a)
        if out and out[-1][2:] == (slot, origin):
            out[-1] = (out[-1][0], b - 1, slot, origin)
        else:
            out.append((a, b - 1, slot, origin))
    return out
