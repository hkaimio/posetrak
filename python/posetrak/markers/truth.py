# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""truth.py — frozen dot truth in the session database, and placements refitted from it.

A truth set (``dot_truth_sets``) is an unchangeable copy of the human decisions about the dot
tracklets of a stretch of footage, bound to one detection run because tracklet ids are. It is made
from the decisions of a review inside a range, or read from a truth file as
:func:`posetrak.markers.evaluate.freeze` writes it.

:func:`refit_from_truth` fits a new placement set from truth sets with the fit of the dot review
(:mod:`posetrak.markers.fit`) and records the stretches of tracklets it used, which is what the
independence of a later score is judged by (:mod:`posetrak.markers.scores`).
"""
from __future__ import annotations

import json
import sqlite3
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from posetrak.calibration.session_cameras import frame_range, load_camera_states
from posetrak.db.db import generate_id
from posetrak.markers import fit, placements
from posetrak.markers.bones import BodyPose
from posetrak.markers.calibrate import Cancelled, slots_of
from posetrak.markers.catalog import catalog_dir, load_marker_module
from posetrak.markers.evaluate import FORMAT
from posetrak.markers.ranges import RunClock, load_ranges, shown_proposals
from posetrak.markers.review import (
    NOT_A_MARKER, OTHER_SUBJECT, Edit, Proposal, decisions, is_decided, load_edits, parts, slot_owners,
    tracklet_segments,
)
from posetrak.markers.tracklets import collect_tracklets

SECTION_KINDS = {NOT_A_MARKER: "not_a_marker", OTHER_SUBJECT: "other"}


@dataclass(frozen=True)
class Segment:
    """One row of ``dot_truth_segments``."""

    camera_id: str
    tracklet_id: int
    first_frame: int
    last_frame: int
    label_kind: str                # slot | not_a_marker | other
    subject_id: str | None = None
    slot: str | None = None
    method: str | None = None

    @property
    def label(self) -> str:
        """The label as :mod:`posetrak.markers.evaluate` writes it."""
        if self.label_kind == "slot":
            return self.slot
        return NOT_A_MARKER if self.label_kind == "not_a_marker" else OTHER_SUBJECT


@dataclass(frozen=True)
class TruthSet:
    """The header of a truth set; the fields are the columns of ``dot_truth_sets``."""

    id: str
    trial_id: str
    detection_run_id: str
    range_id: str | None
    name: str
    description: str | None
    time_start_s: float
    time_end_s: float
    proposal_set: str | None
    created_at: str


def load_truth(conn: sqlite3.Connection, truth_id: str) -> tuple[TruthSet, list[Segment]]:
    head = conn.execute("SELECT id, trial_id, detection_run_id, range_id, name, description, time_start_s,"
                        " time_end_s, proposal_set, created_at FROM dot_truth_sets WHERE id=?", (truth_id,)).fetchone()
    if head is None:
        raise ValueError(f"the session has no truth set {truth_id}")
    rows = conn.execute("SELECT camera_instance_id, tracklet_id, first_frame, last_frame, label_kind, subject_id,"
                        " slot_name, method FROM dot_truth_segments WHERE truth_id=?"
                        " ORDER BY camera_instance_id, tracklet_id, first_frame", (truth_id,))
    return TruthSet(*head), [Segment(*r) for r in rows]


def capture_of(conn: sqlite3.Connection, detection_run_id: str) -> str:
    row = conn.execute("SELECT shot_id FROM detection_runs WHERE id=?", (detection_run_id,)).fetchone()
    if row is None:
        raise ValueError(f"the session has no detection run {detection_run_id}")
    return row[0]


def _store(conn, trial_id, detection_run_id, range_id, name, description, t0, t1, proposal_set,
           segments: list[Segment]) -> str:
    name = name.strip()
    if not name:
        raise ValueError("a truth set needs a name")
    if not segments:
        raise ValueError("there is no decision to freeze")
    if conn.execute("SELECT 1 FROM dot_truth_sets WHERE trial_id=? AND detection_run_id=? AND name=?",
                    (trial_id, detection_run_id, name)).fetchone():
        raise ValueError(f"there is already a truth set '{name}'")
    truth_id = generate_id()
    with conn:
        conn.execute("INSERT INTO dot_truth_sets (id, trial_id, detection_run_id, range_id, name, description,"
                     " time_start_s, time_end_s, proposal_set) VALUES (?,?,?,?,?,?,?,?,?)",
                     (truth_id, trial_id, detection_run_id, range_id, name, description, t0, t1, proposal_set))
        conn.executemany(
            "INSERT INTO dot_truth_segments (truth_id, camera_instance_id, tracklet_id, first_frame, last_frame,"
            " label_kind, subject_id, slot_name, method) VALUES (?,?,?,?,?,?,?,?,?)",
            [(truth_id, s.camera_id, s.tracklet_id, s.first_frame, s.last_frame, s.label_kind, s.subject_id,
              s.slot, s.method) for s in segments])
    return truth_id


def _sole_subject(conn: sqlite3.Connection, capture_id: str) -> str | None:
    """The one person or object of the capture that has placements, if there is exactly one."""
    rows = conn.execute("SELECT DISTINCT s.id FROM capture_subjects s JOIN marker_placement_sets p"
                        " ON p.subject_id = s.id WHERE s.capture_id=? AND s.deleted=0", (capture_id,)).fetchall()
    return rows[0][0] if len(rows) == 1 else None


def _by_decision(first: int, last: int, edits: list[Edit]) -> list[tuple[int, int, str | None, str | None]]:
    """(first, last, method, subject) runs of a decided stretch, by the edit that decides each frame."""
    out: list = []
    for f in range(first, last + 1):
        e = next(e for e in reversed(edits) if e.kind in ("assign", "reject", "other") and e.covers(f))
        if out and out[-1][2:] == (e.method, e.subject_id):
            out[-1] = (out[-1][0], f, e.method, e.subject_id)
        else:
            out.append((f, f, e.method, e.subject_id))
    return out


@dataclass(frozen=True)
class RangeDecisions:
    """What freezing a review range would store, and how far it is decided."""

    trial_id: str
    detection_run_id: str
    time_start_s: float
    time_end_s: float
    proposal_set: str | None
    segments: list[Segment]
    counts: list[dict]             # per camera and subject: camera, subject_id (None: none), decided, bulk, undecided
    undecided: list[dict]          # camera_id, camera, tracklet_id, first_frame, last_frame, time_s, duration_s
    #                                and slot (the proposal's, None without one) of each part


def freeze_range(conn: sqlite3.Connection, range_id: str, name: str, *, description: str | None = None,
                 subject_id: str | None = None) -> tuple[str, list[dict]]:
    """Freeze the decisions inside a review range; returns the truth set's id and, per camera, the
    number of tracklet parts in the range that are decided one by one, decided in bulk and
    undecided.

    One truth set holds the decisions about every subject. A slot decision that names no subject is
    of the one subject whose placements have a slot of that name; else of *subject_id*, and without
    that of the only subject of the capture with placements. *conn* must return rows by name.

    Raises
    ------
    ValueError
        For an unknown range, a name in use, no decision in the range, or a slot decision whose
        subject cannot be told.
    """
    found = range_decisions(conn, range_id, subject_id=subject_id)
    truth_id = _store(conn, found.trial_id, found.detection_run_id, range_id, name, description, found.time_start_s,
                      found.time_end_s, found.proposal_set, found.segments)
    per_camera: dict[str, Counter] = defaultdict(Counter)
    for r in found.counts:
        per_camera[r["camera"]].update({k: r[k] for k in ("decided", "bulk", "undecided")})
    return truth_id, [{"camera": cam, **{k: c[k] for k in ("decided", "bulk", "undecided")}}
                      for cam, c in sorted(per_camera.items())]


def range_decisions(conn: sqlite3.Connection, range_id: str, *, subject_id: str | None = None) -> RangeDecisions:
    """The decisions inside a review range as :func:`freeze_range` would store them, with the counts of
    decided, bulk and undecided tracklet parts; nothing is written. An undecided part counts for the
    subject of its proposal. *conn* must return rows by name."""
    row = conn.execute("SELECT trial_id, detection_run_id FROM dot_review_ranges WHERE id=?", (range_id,)).fetchone()
    if row is None:
        raise ValueError(f"the session has no review range {range_id}")
    trial_id, run = row[0], row[1]
    clock = RunClock(conn, run)
    ranges = load_ranges(conn, trial_id, run)
    frozen = next(r for r in ranges if r.id == range_id)
    t0, t1 = frozen.time_start_s, frozen.time_end_s
    subject_id = subject_id or _sole_subject(conn, capture_of(conn, run))
    owners = slot_owners(conn, run)
    edits: dict = defaultdict(list)
    for e in load_edits(conn, trial_id, run):
        edits[e.camera_id, e.tracklet_id].append(e)

    tracklets: dict[tuple[str, int], tuple[int, int]] = {}     # (camera, tracklet) -> frames in the range
    for cam, svid in clock.svid_by_cam.items():
        span = frame_range(clock.sync, svid, t0, t1)
        if span is None:
            continue
        for tid, frames in collect_tracklets(conn, run, svid, *span).items():
            inside = [f for f in frames if t0 <= clock.time_of(cam, f) < t1]
            if inside:
                tracklets[cam, tid] = min(inside), max(inside)

    segments: list[Segment] = []
    proposals = {(p.camera_id, p.tracklet_id): p for p in shown_proposals(conn, run, ranges, clock)}
    listed = {key: p.subject_id for key, p in proposals.items()}
    counts: dict[tuple[str, str | None], Counter] = defaultdict(Counter)
    undecided: list[dict] = []
    for key, (first, last) in sorted(tracklets.items()):
        own = edits.get(key, [])
        if key not in listed and not own:
            continue
        mine = len(segments)
        for a, b, label, origin in tracklet_segments(first, last, None, own):
            if origin != "edit":
                continue
            kind = SECTION_KINDS.get(label, "slot")
            for f0, f1, method, subject in _by_decision(a, b, own):
                if kind == "slot":
                    subject = subject or owners.get(label) or subject_id
                    if subject is None:
                        raise ValueError(f"the decision on tracklet {key[1]} names no subject: give one")
                segments.append(Segment(*key, f0, f1, kind, subject if kind == "slot" else None,
                                        label if kind == "slot" else None, method))
        for part in parts(first, last, own):
            subjects = [s.subject_id for s in segments[mine:]
                        if s.subject_id and s.first_frame <= part[1] and s.last_frame >= part[0]]
            who = subjects[0] if subjects else listed.get(key)
            kind = ("undecided" if not is_decided(part, own)
                    else "bulk" if decisions(part, own)[-1].method == "bulk" else "decided")
            counts[key[0], who][kind] += 1
            if kind == "undecided":
                undecided.append({"camera_id": key[0], "camera": clock.labels.get(key[0], key[0]),
                                  "tracklet_id": key[1], "first_frame": part[0], "last_frame": part[1],
                                  "time_s": clock.time_of(key[0], part[0]),
                                  "duration_s": clock.time_of(key[0], part[1] + 1) - clock.time_of(key[0], part[0]),
                                  "slot": proposals[key].slot if key in proposals else None})
    shown = frozen.shown_proposal_set if frozen.role == "score" else None
    rows = [{"camera": clock.labels.get(cam, cam), "subject_id": who,
             **{k: c[k] for k in ("decided", "bulk", "undecided")}}
            for (cam, who), c in sorted(counts.items(), key=lambda kv: (clock.labels.get(kv[0][0], kv[0][0]),
                                                                        kv[0][1] or ""))]
    return RangeDecisions(trial_id, run, t0, t1, shown, segments, rows, undecided)


def freeze_file(conn: sqlite3.Connection, path: Path, name: str, subject_id: str, *,
                description: str | None = None) -> str:
    """Store a truth file as written by :func:`posetrak.markers.evaluate.freeze` as a truth set of
    the subject. The span is the file's ``range_s``, else that of its segments. *conn* must return
    rows by name.

    Raises
    ------
    ValueError
        For another format, or a trial or detection run the session does not have.
    """
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    if doc.get("format") != FORMAT:
        raise ValueError(f"{path} is not a dot truth file of format {FORMAT}")
    trial, run = doc["trial_id"], doc["detection_run_id"]
    if not conn.execute("SELECT 1 FROM trials WHERE id=?", (trial,)).fetchone():
        raise ValueError(f"the session has no trial {trial}")
    capture_of(conn, run)
    segments = []
    for s in doc["segments"]:
        kind = SECTION_KINDS.get(s["label"], "slot")
        segments.append(Segment(s["camera_id"], s["tracklet_id"], s["first_frame"], s["last_frame"], kind,
                                subject_id if kind == "slot" else None, s["label"] if kind == "slot" else None))
    if not segments:
        raise ValueError(f"{path} has no segments")
    if doc.get("range_s"):
        t0, t1 = doc["range_s"]
    else:
        clock = RunClock(conn, run)
        t0 = min(clock.time_of(s.camera_id, s.first_frame) for s in segments)
        t1 = max(clock.time_of(s.camera_id, s.last_frame + 1) for s in segments)
    return _store(conn, trial, run, None, name, description or doc.get("description"), t0, t1, None, segments)


def _catalog_joints() -> dict[str, str]:
    modules = [load_marker_module(p.read_text(encoding="utf-8"))
               for p in sorted(catalog_dir().glob("*.marker-module.yaml"))]
    return {s.name: s.parent_joint for s in reversed(slots_of(modules))}


def refit_from_truth(conn: sqlite3.Connection, set_id: str, truth_ids: list[str], pose_run_id: str, *,
                     add_slots: bool = True, include_locked: bool = False,
                     name: str | None = None, progress=None, cancelled=None) -> tuple[str, list[dict]]:
    """Fit a new placement set from the slot decisions of truth sets, on top of *set_id*; returns
    its id and a report row per slot. Bulk decisions feed nothing.

    With *add_slots* a slot that only the truth has is added, on the bone the marker catalog gives
    it. Locked slots do not move unless *include_locked*; they stay locked either way. *progress*
    (done, total) is called before each slot is fitted; *cancelled*, asked then and before the set is
    written, ends the refit with :class:`posetrak.markers.calibrate.Cancelled` and nothing stored.

    *conn* must return rows by name.

    Raises
    ------
    ValueError
        For truth sets of several detection runs or of another capture than the set's subject, a
        pose run on other bones than the set's base skeleton, or truth without a decision on a slot
        of the subject.
    """
    head, rows = placements.load_set(conn, set_id)
    loaded = [load_truth(conn, t) for t in truth_ids]
    runs = {t.detection_run_id for t, _ in loaded}
    if len(runs) != 1:
        raise ValueError("a refit takes truth sets of one detection run")
    run = runs.pop()
    capture = capture_of(conn, run)
    if not conn.execute("SELECT 1 FROM capture_subjects WHERE id=? AND capture_id=?",
                        (head.subject_id, capture)).fetchone():
        raise ValueError("the truth is of another capture than the subject of the placement set")
    pose_row = conn.execute("SELECT COALESCE(p.skeleton_id, r.skeleton_id) FROM tracking_runs r"
                            " LEFT JOIN tracking_run_persons p ON p.run_id=r.id AND p.subject_id=? WHERE r.id=?",
                            (head.subject_id, pose_run_id)).fetchone()
    if pose_row is None:
        raise ValueError(f"the session has no tracking run {pose_run_id}")
    if not placements.same_bones(conn, pose_row[0], head.base_skeleton_id):
        raise ValueError("the pose run is on other bones than the set's base skeleton")
    clock = RunClock(conn, run)

    decided: dict[tuple[str, int], list[Segment]] = defaultdict(list)
    for _, segments in loaded:
        for s in segments:
            if s.label_kind == "slot" and s.subject_id == head.subject_id and s.method != "bulk":
                decided[s.camera_id, s.tracklet_id].append(s)
    if not decided:
        raise ValueError("the truth has no decision on a slot of this subject")

    tracklets, edits = {}, {}
    for cam in {c for c, _ in decided}:
        mine = {key: own for key, own in decided.items() if key[0] == cam}
        found = collect_tracklets(conn, run, clock.svid_by_cam[cam],
                                  min(s.first_frame for own in mine.values() for s in own),
                                  max(s.last_frame for own in mine.values() for s in own))
        for key, own in mine.items():
            frames = {f: xy for f, xy in found.get(key[1], {}).items()
                      if any(s.first_frame <= f <= s.last_frame for s in own)}
            if not frames:
                continue
            tracklets[key] = Proposal(*key, min(frames), max(frames), None, 0.0, 0.0, "alone", "none"), frames
            edits[key] = [Edit(*key, "assign", s.slot, s.first_frame, s.last_frame, method=s.method or "one")
                          for s in own]

    slots, saved, locked = fit.read_rows(rows)
    unknown = []
    for slot in sorted({s.slot for own in decided.values() for s in own} - set(slots)):
        joint = _catalog_joints().get(slot)
        if add_slots and joint is not None:
            slots[slot] = joint
        else:
            unknown.append((slot, "no bone known: not in the marker catalog" if add_slots else "not in the parent set"))
    pose = BodyPose(conn, pose_run_id)
    refitter = fit.Refitter(clock, load_camera_states(conn, capture), pose, tracklets, slots, saved,
                            fit.catalog_priors(pose, slots), locked=frozenset() if include_locked else locked)
    def step(done: int, total: int) -> None:
        if cancelled is not None and cancelled():
            raise Cancelled()
        if progress is not None:
            progress(done, total)

    fitted_places, _, _, fitted = refitter.fit(edits, progress=step)
    step(1, 1)
    before = {r.marker_name: r for r in rows}
    new_rows = []
    for row in fit.rows_after(SimpleNamespace(placements=fitted_places), before, refitter.names):
        placed = fitted_places.get(row.marker_name)
        if placed is not None and placed.method in ("median", "rays"):
            local = fitted[row.marker_name][1].local
            old = before.get(row.marker_name)
            row = replace(row, locked=old is not None and old.locked,
                          spread_m=float(np.linalg.norm(local.std(0))) if placed.method == "median" else None,
                          confidence="low" if placed.cameras < 2 else None)       # one camera: unverified
        new_rows.append(row)

    after = {r.marker_name: r for r in new_rows}
    report = []
    for slot in refitter.names:
        placed, old, new = fitted_places.get(slot), before.get(slot), after.get(slot)
        entry = {"slot": slot, "method": None, "samples": None, "cameras": None, "spread_mm": None,
                 "moved_mm": None}
        kept = "keeps the parent row" if old else "missing"
        if slot not in fitted:
            entry["note"] = f"no labelled dots in the truth; {kept}"
        elif placed is None or placed.method == "saved":
            entry["note"] = f"too little data to fit; {kept}"
        elif placed.method == "locked":
            entry.update(method="locked", cameras=placed.cameras,
                         note="locked" if placed.disagreement_m is None else
                         f"locked; the dots would put it {1000 * placed.disagreement_m:.0f} mm away")
        else:
            entry.update(method=placed.method, samples=placed.samples, cameras=placed.cameras,
                         spread_mm=None if new.spread_m is None else round(1000 * new.spread_m, 1),
                         moved_mm=None if old is None else
                         round(1000 * float(np.linalg.norm(np.subtract(new.offset, old.offset))), 1),
                         note=", ".join(filter(None, ["unverified: one camera" if placed.cameras < 2 else "",
                                                      "normal dropped" if placed.normal_dropped else "",
                                                      "new slot" if old is None else ""])))
        report.append(entry)
    report += [{"slot": s, "method": None, "samples": None, "cameras": None, "spread_mm": None, "moved_mm": None,
                "note": why} for s, why in unknown]
    names = ", ".join(t.name for t, _ in loaded)
    new_id = placements.write_set(
        conn, head.subject_id, "refit", head.base_skeleton_id, new_rows, name=name or f"refit from {names}",
        note=f"refit from truth {names}", parent_id=set_id, pose_run_id=pose_run_id, detection_run_id=run,
        fit_inputs=fit.inputs_of(fitted), truth_id=truth_ids[0] if len(truth_ids) == 1 else None)
    return new_id, report
