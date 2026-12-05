# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""scores.py — proposals and tracking runs scored against frozen dot truth, with independence.

A score stores frame counts by what the truth says and what was given (``dot_score_counts``);
precision, recall and confusions follow from them (:func:`figures`). One truth set may hold the
decisions about several subjects; each is scored by itself, and a dot of one proposed as a slot of
another is counted, with both named. Proposal scores count as
:func:`posetrak.markers.evaluate.evaluate` does, except that a labelled tracklet without a proposal
counts as given no slot; tracking scores count as :mod:`posetrak.markers.evaluate_tracker`.

A score is **independent** of its truth only if nothing that produced what is scored has seen the
truth's span. It is ``not_independent`` if the scored placements, or a set they came from, have
fit inputs or a fitted range inside the span, or if the scored tracking run, or a pose run behind
the placements or proposals, was given decisions of a person on tracklets in the part of the span
it tracked. Proposals such a run was given there bring in what predicted them. It is ``unknown``
where the records do not say: a set imported without the footage it was fitted on, proposals that
do not name their placement set, a run with dot slots without a record of the rules it was given.
Truth tracklets with frames outside the span used in such a fit are left out of the score.
Independence from decisions is all this says: videos, detection settings and thresholds are
shared.
"""
from __future__ import annotations

import sqlite3
from collections import Counter, defaultdict

from posetrak.calibration.session_cameras import frame_range
from posetrak.db.db import generate_id
from posetrak.markers import placements
from posetrak.markers.evaluate_tracker import samples
from posetrak.markers.ranges import RunClock
from posetrak.markers.review import Rule
from posetrak.markers.tracklets import collect_tracklets
from posetrak.markers.truth import Segment, TruthSet, capture_of, load_truth


def _seen(conn: sqlite3.Connection, clock: RunClock, run: str, t0: float, t1: float) -> set[tuple[str, int]]:
    """The tracklets of a detection run with a detection in [t0, t1)."""
    out = set()
    for cam, svid in clock.svid_by_cam.items():
        span = frame_range(clock.sync, svid, t0, t1)
        if span is not None:
            out |= {(cam, tid) for tid, frames in collect_tracklets(conn, run, svid, *span).items()
                    if any(t0 <= clock.time_of(cam, f) < t1 for f in frames)}
    return out


def rules_reaching(conn: sqlite3.Connection, clock: RunClock, detection_run_id: str, rules: list,
                   t0: float, t1: float) -> list:
    """Of dot rules (:class:`posetrak.markers.review.Rule`) on a detection run, those that apply to a
    tracklet in [t0, t1): by their frames, or, for a whole tracklet, by its detections."""
    seen = _seen(conn, clock, detection_run_id, t0, t1) if any(r.first_frame is None for r in rules) else set()
    return [r for r in rules
            if ((r.camera_id, r.tracklet_id) in seen if r.first_frame is None else
                r.camera_id in clock.svid_by_cam and clock.time_of(r.camera_id, r.first_frame) < t1
                and clock.time_of(r.camera_id, r.last_frame or r.first_frame) >= t0)]


def run_placement_sets(conn: sqlite3.Connection, run_id: str, person_id: int, skeleton_id: str) -> set[str]:
    """The placement sets behind one subject of a tracking run: the one it was asked for, else every
    set that composed its skeleton."""
    row = conn.execute("SELECT placement_set_id FROM tracking_run_persons WHERE run_id=? AND person_id=?",
                       (run_id, person_id)).fetchone()
    if row is not None and row[0]:
        return {row[0]}
    return {r[0] for r in conn.execute("SELECT id FROM marker_placement_sets WHERE skeleton_id=?", (skeleton_id,))}


def independence(conn: sqlite3.Connection, truth: TruthSet, placement_sets: set[str], pose_runs: set[str],
                 unknown: list[str], tracked_run: str | None = None) -> tuple[str, str | None, set[tuple[str, int]]]:
    """(independence, reason, truth-run tracklets to leave out) of something built from
    *placement_sets* and *pose_runs*, or of the tracking run *tracked_run*; *unknown* are the gaps
    the caller already found. *conn* must return rows by name."""
    capture = capture_of(conn, truth.detection_run_id)
    t0, t1 = truth.time_start_s, truth.time_end_s
    span = f"{t0:g}-{t1:g} s"
    unknown = list(unknown)
    broken: list[str] = []
    inside: set = set()
    outside: set = set()
    clocks: dict[str, RunClock | None] = {}

    def clock(run: str) -> RunClock | None:
        """None for a run of another capture: other footage."""
        if run not in clocks:
            clocks[run] = RunClock(conn, run) if capture_of(conn, run) == capture else None
        return clocks[run]

    sets_todo, runs_todo = sorted(placement_sets), sorted(pose_runs)
    if tracked_run is not None:
        runs_todo.insert(0, tracked_run)
    sets_seen: set[str] = set()
    runs_seen: set[str] = set()

    def fitted(set_id: str) -> None:
        nonlocal inside, outside
        try:
            head, _ = placements.load_set(conn, set_id)
        except ValueError:
            unknown.append(f"an earlier placement set ({set_id[:8]}) is not in the session")
            return
        what = f"placement set '{head.name}'"
        if head.parent_id:
            sets_todo.append(head.parent_id)
        if head.pose_run_id:
            runs_todo.append(head.pose_run_id)
        ranged = head.time_start_s is not None and head.detection_run_id is not None
        if ranged and clock(head.detection_run_id) and head.time_start_s < t1 and head.time_end_s > t0:
            broken.append(f"{what} was fitted on {head.time_start_s:g}-{head.time_end_s:g} s, "
                          f"which reaches into {span}")
        if head.origin in ("import", "calibrate") and ranged and head.detection_run_id == truth.detection_run_id:
            # no rows say which tracklets were used: any seen in that range may have been
            c = clock(head.detection_run_id)
            if c is not None:
                outside |= _seen(conn, c, head.detection_run_id, head.time_start_s, head.time_end_s)
        if head.origin in ("import", "calibrate") and not (ranged and head.pose_run_id):
            unknown.append(f"{what} ({head.origin}) does not record the footage it was fitted on")
        if head.origin in ("refit", "review") and not (head.detection_run_id and head.pose_run_id):
            unknown.append(f"{what} does not record the runs it was fitted from")
        hits = 0
        for run, cam, tid, first, last in conn.execute(
                "SELECT detection_run_id, camera_instance_id, tracklet_id, first_frame, last_frame"
                " FROM marker_fit_inputs WHERE set_id=?", (set_id,)).fetchall():
            c = clock(run)
            if c is None:
                continue
            reaches = c.time_of(cam, first) < t1 and c.time_of(cam, last) >= t0      # as truth frames are taken
            hits += reaches
            if run == truth.detection_run_id:
                (inside if reaches else outside).add((cam, tid))
        if hits:
            broken.append(f"{what} was fitted on {hits} tracklet stretches inside {span}")

    def followed(run: str) -> None:
        what = "the run" if run == tracked_run else f"pose run {run[:8]}"
        row = conn.execute("SELECT skeleton_id FROM tracking_runs WHERE id=?", (run,)).fetchone()
        if row is None:
            unknown.append(f"{what} is not in the session")
            return
        persons = conn.execute(
            "SELECT person_id, skeleton_id, dot_rules_recorded, dot_detection_run_id FROM tracking_run_persons"
            " WHERE run_id=?", (run,)).fetchall() or [(0, row[0], None, None)]
        tracked = conn.execute("SELECT MIN(timestamp_s), MAX(timestamp_s) FROM tracking_results WHERE run_id=?",
                               (run,)).fetchone()
        # the part of the span the run worked on: all of it if its results do not say
        a, b = (t0, t1) if tracked[0] is None else (max(t0, tracked[0]), min(t1, tracked[1]))
        for person_id, skeleton, recorded, detection in persons:
            if not placements.has_dot_slots(conn, skeleton):
                continue
            if not recorded:
                unknown.append(f"{what} has dot slots and does not record the dot rules it was given")
                continue
            sets = run_placement_sets(conn, run, person_id, skeleton)
            if not sets:
                unknown.append(f"{what} has a skeleton composed from no placement set of the session")
            sets_todo.extend(sorted(sets))
            rules = [Rule(*r) for r in conn.execute(
                "SELECT camera_instance_id, tracklet_id, first_frame, last_frame, kind, slot_name, origin,"
                " proposal_set FROM tracking_dot_rules WHERE run_id=? AND person_id=?", (run, person_id))]
            if not rules or a >= b:
                continue
            if detection is None:
                unknown.append(f"the detection run of the dot rules of {what} is not in the session")
                continue
            c = clock(detection)
            if c is None:
                continue
            here = rules_reaching(conn, c, detection, rules, a, b)
            if edits := sum(r.origin == "edit" for r in here):
                broken.append(f"{what} was given {edits} decisions on tracklets inside {span}")
            for r in here:
                if r.origin != "proposal":
                    continue
                made = conn.execute(
                    "SELECT placement_set_id, pose_run_id FROM dot_assignment_proposals WHERE proposal_set=?"
                    " AND detection_run_id=? AND camera_instance_id=? AND tracklet_id=?",
                    (r.proposal_set, detection, r.camera_id, r.tracklet_id)).fetchall()
                if not made or not all(m[0] and m[1] for m in made):
                    unknown.append(f"proposals given to {what} do not record their placement set and pose run")
                sets_todo.extend(m[0] for m in made if m[0])
                runs_todo.extend(m[1] for m in made if m[1])

    while sets_todo or runs_todo:
        if runs_todo:
            run = runs_todo.pop(0)
            if run not in runs_seen:
                runs_seen.add(run)
                followed(run)
        else:
            set_id = sets_todo.pop(0)
            if set_id not in sets_seen:
                sets_seen.add(set_id)
                fitted(set_id)
    left_out = outside - inside
    if broken:
        return "not_independent", broken[0], left_out
    if unknown:
        return "unknown", unknown[0], left_out
    return "independent", None, left_out


def _named(conn: sqlite3.Connection, subject_id: str, slot: str) -> str:
    """A slot of a subject that is not the scored one, as ``<subject>:<marker>``."""
    row = conn.execute("SELECT name FROM capture_subjects WHERE id=?", (subject_id,)).fetchone()
    return f"{row[0] if row else subject_id[:8]}:{slot}"


def _truth_of(conn: sqlite3.Connection, segment: Segment, subject_id: str) -> tuple[str, str]:
    """(truth_kind, truth_slot) of a segment for the scored subject."""
    if segment.label_kind == "slot":
        if segment.subject_id == subject_id:
            return "slot", segment.slot
        return "other", _named(conn, segment.subject_id, segment.slot)
    return segment.label_kind, ""


def _store(conn, truth, subject_id, kind, run_id, proposal_set, placement_sets, verdict, shown,
           counts: Counter) -> str:
    score_id = generate_id()
    with conn:
        conn.execute(
            "INSERT INTO dot_scores (id, truth_id, subject_id, kind, run_id, proposal_set, placement_set_id,"
            " independence, independence_reason, shown_in_review) VALUES (?,?,?,?,?,?,?,?,?,?)",
            (score_id, truth.id, subject_id, kind, run_id, proposal_set,
             next(iter(placement_sets)) if len(placement_sets) == 1 else None, verdict[0], verdict[1], int(shown)))
        conn.executemany(
            "INSERT INTO dot_score_counts (score_id, truth_kind, truth_slot, got_slot, confidence, method, n)"
            " VALUES (?,?,?,?,?,?,?)", [(score_id, *key, n) for key, n in sorted(counts.items())])
    return score_id


def _left_out(verdict, segments: list[Segment]) -> int:
    return len(verdict[2] & {(s.camera_id, s.tracklet_id) for s in segments})


def score_proposals(conn: sqlite3.Connection, truth_id: str, subject_id: str,
                    proposal_set: str) -> tuple[str, int]:
    """Score a proposal set on a truth set for one subject and store the result; returns the score's
    id and the number of truth tracklets left out because a fit used them. *conn* must return rows
    by name.

    Raises
    ------
    ValueError
        For an unknown truth set, or a proposal set without rows of its detection run.
    """
    truth, segments = load_truth(conn, truth_id)
    found: dict = defaultdict(list)
    for r in conn.execute(
            "SELECT camera_instance_id, tracklet_id, first_frame, last_frame, slot_name, confidence, subject_id,"
            " placement_set_id, pose_run_id FROM dot_assignment_proposals WHERE proposal_set=? AND detection_run_id=?",
            (proposal_set, truth.detection_run_id)):
        found[r[0], r[1]].append(tuple(r)[2:])
    if not found:
        raise ValueError(f"the truth's detection run has no proposal set {proposal_set}")
    # what the scored rows say they came from
    used = [row for key in sorted({(s.camera_id, s.tracklet_id) for s in segments}) for row in found.get(key, [])]
    sets = {row[5] for row in used if row[5]}
    unknown = []
    if not used or not all(row[5] for row in used):
        unknown.append("the proposals do not record which placement set predicted them")
    if any(row[6] is None for row in used):
        unknown.append("the proposals do not record their pose run")
    runs = {row[6] for row in used if row[6]}
    # a pass over several subjects: what predicted the others' slots decided which these could take
    influence = set(sets)
    for set_id, run in conn.execute(
            "SELECT placement_set_id, pose_run_id FROM dot_proposal_passes WHERE proposal_set=?"
            " AND detection_run_id=? AND time_start_s < ? AND time_end_s > ?",
            (proposal_set, truth.detection_run_id, truth.time_end_s, truth.time_start_s)):
        influence |= {set_id} - {None}
        runs |= {run} - {None}
    verdict = independence(conn, truth, influence, runs, unknown)
    sets = {s for s in sets if conn.execute("SELECT 1 FROM marker_placement_sets WHERE id=? AND subject_id=?",
                                            (s, subject_id)).fetchone()}
    counts: Counter = Counter()
    for s in segments:
        key = s.camera_id, s.tracklet_id
        if key in verdict[2]:
            continue
        length = s.last_frame - s.first_frame + 1
        rows = found.get(key, [])
        if len(rows) == 1:          # one row stands for the whole tracklet
            pieces = [(length, rows[0])]
        else:                       # parts of a split tracklet, by their frames; the rest has none
            pieces = [(min(s.last_frame, r[1]) - max(s.first_frame, r[0]) + 1, r) for r in rows]
            pieces = [p for p in pieces if p[0] > 0]
            if (rest := length - sum(n for n, _ in pieces)) > 0:
                pieces.append((rest, None))
        for n, row in pieces:
            got, confidence = "", "none"
            if row is not None:
                got = ((row[2] or "") if row[4] in (None, subject_id) or row[2] is None
                       else _named(conn, row[4], row[2]))
                confidence = row[3]
            counts[(*_truth_of(conn, s, subject_id), got, confidence, s.method or "")] += n
    score_id = _store(conn, truth, subject_id, "proposals", None, proposal_set, sets, verdict,
                      proposal_set == truth.proposal_set, counts)
    return score_id, _left_out(verdict, segments)


def score_tracking(conn: sqlite3.Connection, truth_id: str, subject_id: str, run_id: str) -> tuple[str, int]:
    """As :func:`score_proposals`, for the dot assignments of a tracking run."""
    truth, segments = load_truth(conn, truth_id)
    run = conn.execute("SELECT skeleton_id FROM tracking_runs WHERE id=?", (run_id,)).fetchone()
    if run is None:
        raise ValueError(f"the session has no tracking run {run_id}")
    persons = conn.execute("SELECT person_id, subject_id, skeleton_id FROM tracking_run_persons WHERE run_id=?",
                           (run_id,)).fetchall()
    mine = next((p for p in persons if p[1] == subject_id), None)
    if mine is None and persons:
        if len(persons) > 1 or persons[0][1] is not None:
            raise ValueError("the run does not track this subject")
        mine = persons[0]
    person, skeleton = (0, run[0]) if mine is None else (mine[0], mine[2])
    sets = {s for s in run_placement_sets(conn, run_id, person, skeleton) if conn.execute(
        "SELECT 1 FROM marker_placement_sets WHERE id=? AND subject_id=?", (s, subject_id)).fetchone()}
    unknown = [] if sets else ["the run's skeleton was composed from no placement set of the session"]
    verdict = independence(conn, truth, sets, set(), unknown, tracked_run=run_id)
    scored = [s for s in segments if (s.camera_id, s.tracklet_id) not in verdict[2]]
    rows = [(s.camera_id, s.tracklet_id, s.first_frame, s.last_frame, s.label) for s in scored]
    counts: Counter = Counter()
    for i, got in samples(conn, capture_of(conn, truth.detection_run_id), truth.detection_run_id, rows, run_id,
                          person):
        counts[(*_truth_of(conn, scored[i], subject_id), got or "", "", scored[i].method or "")] += 1
    score_id = _store(conn, truth, subject_id, "tracking", run_id, None, sets, verdict, False, counts)
    return score_id, _left_out(verdict, segments)


def figures(conn: sqlite3.Connection, score_id: str) -> dict:
    """The figures of a stored score, without the bulk decisions (``bulk_frames``): the keys of
    :func:`posetrak.markers.evaluate.evaluate`, and ``high_precision`` (of what was given a slot by
    a proposal tagged high), ``unassigned_placed`` (share of the truth frames of placed slots given
    none; None if the placement set is not known), ``unverified`` (slots the truth sees in fewer
    than two cameras) and ``across`` ((given, truth) -> frames of a dot of one subject given a slot
    of another, the other subject's slot as ``<subject>:<marker>``). A ratio without any frame is
    None."""
    head = conn.execute("SELECT truth_id, subject_id, placement_set_id FROM dot_scores WHERE id=?",
                        (score_id,)).fetchone()
    if head is None:
        raise ValueError(f"the session has no score {score_id}")
    truth_id, subject_id, set_id = head
    placed = None if set_id is None else {r.marker_name for r in placements.load_set(conn, set_id)[1] if r.usable}
    by_conf: dict = defaultdict(Counter)
    per_slot: dict = defaultdict(Counter)
    confusions: Counter = Counter()
    across: Counter = Counter()
    bulk = placed_n = unassigned = 0
    for kind, slot, got, confidence, method, n in conn.execute(
            "SELECT truth_kind, truth_slot, got_slot, confidence, method, n FROM dot_score_counts WHERE score_id=?",
            (score_id,)):
        if method == "bulk":
            bulk += n
            continue
        real = kind == "slot"
        if ":" in got:                    # another subject's slot: this one gave the dot nothing
            if real:
                across[got, slot] += n
            got = ""
        elif got and ":" in slot:
            across[got, slot] += n
        outcome = ("correct" if real and got == slot else "wrong_slot" if got and real else
                   "wrong_class" if got else "missed" if real else "correct_none")
        by_conf[confidence][outcome] += n
        by_conf[confidence]["total"] += n
        if got:
            per_slot[got]["proposed"] += n
            per_slot[got]["right"] += n * (real and got == slot)
        if real:
            per_slot[slot]["truth"] += n
            per_slot[slot]["found"] += n * (got == slot)
            if got and got != slot:
                confusions[got, slot] += n
            if placed is not None and slot in placed:
                placed_n += n
                unassigned += n * (not got)

    def ratio(a, b):
        return a / b if b else None

    proposed = sum(s["proposed"] for s in per_slot.values())
    high = by_conf.get("high", Counter())
    cameras: dict = defaultdict(set)
    for slot, cam in conn.execute("SELECT slot_name, camera_instance_id FROM dot_truth_segments"
                                  " WHERE truth_id=? AND subject_id=?", (truth_id, subject_id)):
        cameras[slot].add(cam)
    return {
        "by_confidence": {k: dict(v) for k, v in by_conf.items()},
        "precision": ratio(sum(s["right"] for s in per_slot.values()), proposed),
        "recall": ratio(sum(s["found"] for s in per_slot.values()), sum(s["truth"] for s in per_slot.values())),
        "per_slot": {k: dict(v) for k, v in per_slot.items()},
        "confusions": dict(confusions),
        "across": dict(across),
        "high_precision": ratio(high["correct"], high["correct"] + high["wrong_slot"] + high["wrong_class"]),
        "unassigned_placed": ratio(unassigned, placed_n),
        "bulk_frames": bulk,
        "unverified": sorted(s for s, c in cameras.items() if len(c) < 2),
    }
