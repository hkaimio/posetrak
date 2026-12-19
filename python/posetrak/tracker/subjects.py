# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""The marker inputs of the subjects of a tracking run.

``posetrak track run``, ``posetrak track run-persons`` and Run tracker build a run's subjects through
:func:`subject_spec` and its mask through :func:`pin_segmentation` and :func:`apply_strict_mask`, so that
the same choices give the same run: the same skeleton, mask label, dot rules and recorded placement set
(``tracking_run_persons``, ``tracking_dot_rules``) and the same tracker configuration.
"""

from __future__ import annotations

import sqlite3
from collections import Counter
from dataclasses import dataclass

from posetrak.db.db import resolve_id_prefix
from posetrak.db.manage_subject import label_for_subject_in_run, subject_id_for_sequence
from posetrak.markers.placements import load_set
from posetrak.markers.ranges import RunClock, followed_proposals, load_ranges, resolve_proposal_set
from posetrak.markers.review import tracklet_rules
from posetrak.markers.scores import rules_reaching
from posetrak.tracker.runner import DotInputs, PersonRunSpec


@dataclass(frozen=True)
class DotChoice:
    """What the subjects of a run follow for their dots; ids or unique prefixes."""

    detection_run: str | None = None        # whose dot tracklets the rules name
    edits_trial: str | None = None          # follow the review decisions of this trial
    proposals: bool = False                 # follow the proposals as the review shows them
    proposal_sets: tuple[str, ...] = ()     # follow these proposal sets instead

    def wanted(self) -> bool:
        return self.edits_trial is not None or self.proposals or bool(self.proposal_sets)


@dataclass(frozen=True)
class StrictMask:
    """Use a dot only if its tracklet lies on the subject's own mask; None keeps the configuration's value."""

    min_fraction: float | None = None       # dot_seg_mask_min_tracklet_fraction
    window: int | None = None               # dot_seg_mask_tracklet_window
    tracklet_share: float | None = None     # dot_seg_mask_tracklet_share


def placement_skeleton(conn: sqlite3.Connection, set_id: str, sequence_id: str, person_id: int = 0) -> str:
    """The skeleton composed from a placement set, for a run on a sequence."""
    head, _ = load_set(conn, set_id)
    if head.skeleton_id is None:
        raise ValueError(f"Placement set '{head.name}' has no usable slot, so no skeleton.")
    subject = subject_id_for_sequence(conn, sequence_id, person_id)
    if subject is not None and subject != head.subject_id:
        raise ValueError(f"Placement set '{head.name}' is of another subject than the sequence tracks.")
    return head.skeleton_id


def dot_inputs(conn: sqlite3.Connection, choice: DotChoice, subject_id: str | None = None,
               notes: list[str] | None = None) -> DotInputs:
    """The dot rules *choice* gives the subject *subject_id* (None: the only subject); what they are is
    added to *notes*. *conn* must return rows by name."""
    if not choice.wanted():
        return DotInputs()
    run = None if choice.detection_run is None else resolve_id_prefix(conn, "detection_runs", choice.detection_run)
    sets = []
    for prefix in choice.proposal_sets:
        found, of_run = resolve_proposal_set(conn, prefix)
        if run is not None and of_run != run:
            raise ValueError(f"Proposal set {found} is of detection run {of_run}, not {run}.")
        run = of_run
        sets.append(found)
    if run is None:
        raise ValueError("Following decisions or proposals needs the dot detection run they are about"
                         " (--dot-detection-run).")
    trial = None if choice.edits_trial is None else resolve_id_prefix(conn, "trials", choice.edits_trial)
    followed = []
    if choice.proposals or sets:
        of_trial = trial or conn.execute("SELECT trial_id FROM detection_runs WHERE id=?", (run,)).fetchone()[0]
        followed = followed_proposals(conn, run, of_trial, sets or None)
    rules = tracklet_rules(conn, trial, run, followed, subject_id)
    if notes is not None:
        notes.append(f"Tracklet decisions: {len(rules)} rules of detection run {run}")
        notes += [f"  {n} from proposal set {s}" for s, n in
                  Counter(r.proposal_set for r in rules if r.origin == "proposal").items()]
        if edits := sum(r.origin == "edit" for r in rules):
            notes.append(f"  {edits} from the decisions of trial {trial}")
    return DotInputs(run, trial, tuple(rules))


def independence_warnings(conn: sqlite3.Connection, dot: DotInputs, start_s: float | None = None,
                          end_s: float | None = None) -> list[str]:
    """Why the run's score on a score range or a frozen truth set of its dots will not be independent:
    review decisions it follows reach into that range (within the tracked part [start_s, end_s), where
    known), as :mod:`posetrak.markers.scores` judges it. *conn* must return rows by name."""
    edits = [r for r in dot.rules if r.origin == "edit"]
    if not edits or dot.detection_run_id is None or dot.edits_trial_id is None:
        return []
    run = dot.detection_run_id
    ranges = [(f"score range '{r.name}'", r.time_start_s, r.time_end_s)
              for r in load_ranges(conn, dot.edits_trial_id, run) if r.role == "score"]
    ranges += [(f"truth set '{r['name']}'", r["time_start_s"], r["time_end_s"]) for r in conn.execute(
        "SELECT name, time_start_s, time_end_s FROM dot_truth_sets WHERE detection_run_id = ?"
        " ORDER BY time_start_s, name", (run,))]
    clock = RunClock(conn, run)
    out = []
    for what, t0, t1 in ranges:
        t0, t1 = max(t0, start_s if start_s is not None else t0), min(t1, end_s if end_s is not None else t1)
        if t0 < t1 and (n := len(rules_reaching(conn, clock, run, edits, t0, t1))):
            out.append(f"{n} decisions reach into {what}: the run's score there will not be independent.")
    return out


def subject_spec(conn: sqlite3.Connection, sequence_id: str, skeleton_id: str | None, config_id: str,
                 choice: DotChoice = DotChoice(), *, placement_set: str | None = None, seg_run_id: str | None = None,
                 seg_label: int | None = None, person_id: int = 0, seed: tuple[float, float, float] | None = None,
                 notes: list[str] | None = None) -> PersonRunSpec:
    """One subject of a run: the skeleton (that of *placement_set*, when one is given), its label in the
    masks of *seg_run_id* (*seg_label* if given, 0 for none, else the subject registry's), its dot rules and
    the placement set it records. *conn* must return rows by name.

    Raises ValueError for an unknown id, a set of another subject or rules that cannot be built.
    """
    subject_id = subject_id_for_sequence(conn, sequence_id, person_id)
    set_id = None
    if placement_set is not None:
        set_id = resolve_id_prefix(conn, "marker_placement_sets", placement_set)
        skeleton_id = placement_skeleton(conn, set_id, sequence_id, person_id)
    if skeleton_id is None:
        raise ValueError("Give a skeleton or a placement set.")
    label = seg_label
    if seg_run_id is not None and label is None and subject_id is not None:
        label = label_for_subject_in_run(conn, seg_run_id, subject_id)
    if choice.wanted() and subject_id is None:
        raise ValueError("The sequence names no subject, so its slots cannot be told from the others'.")
    dot = dot_inputs(conn, choice, subject_id, notes)
    return PersonRunSpec(sequence_id, skeleton_id, config_id, person_id, seed, label or None,
                         DotInputs(dot.detection_run_id, dot.edits_trial_id, dot.rules, set_id))


def joint_problem(conn: sqlite3.Connection, subjects: list[tuple[str, PersonRunSpec]],
                  seg_run_id: str | None) -> str | None:
    """Why the named subjects cannot be tracked together with their inputs: no subject has a label in the
    run's segmentation, or the sequences hold a camera's dots from different detection runs (so one dot
    would be two candidates), or not from the run the rules name."""
    if seg_run_id is not None and not any(s.seg_mask_label for _, s in subjects):
        return (f"No subject of the run has a mask label in segmentation {seg_run_id}: map one in the"
                " segmentation panel or give the label (--seg-label).")
    rules_run = next((s.dot.detection_run_id for _, s in subjects if s.dot.rules), None)
    held: dict[str, tuple[str, str]] = {}              # camera -> (detection run, subject)
    for name, s in subjects:
        for camera, run in conn.execute(
                "SELECT DISTINCT o.camera_instance_id, COALESCE(o.detection_run_id, q.detection_run_id)"
                " FROM pose_observations o JOIN pose_observation_sequences q ON q.id = o.sequence_id"
                " WHERE o.sequence_id = ? AND o.source = 'dots'", (s.sequence_id,)):
            other_run, other = held.setdefault(camera, (run, name))
            if other_run != run:
                return (f"{other} and {name} hold dots of camera {camera} from different detection runs"
                        f" ({other_run}, {run}), so one dot would be a candidate twice. Give each subject a"
                        " sequence with the dots of one run (--sequence NAME=ID).")
            if rules_run is not None and run != rules_run:
                return (f"{name} holds the dots of detection run {run}, but the tracklet decisions are of"
                        f" {rules_run}: their tracklet numbers mean other dots.")
    return None


def pin_segmentation(conn: sqlite3.Connection, seg_run_id: str, revision: int | None,
                     sync_config_ids: list[str | None]) -> int:
    """The mask revision a run reads: *revision*, else the newest saved one, fixed at the start so that
    a save made in the segmentation panel meanwhile does not change what the run reads.

    Raises ValueError for a segmentation whose frames are numbered unlike one of the run's timing
    configs, one without a saved revision, or an unsaved *revision*."""
    from posetrak.db.seg_revisions import identity_refusal, newest_closed_revision, timing_identity

    for config_id in sync_config_ids:
        if refusal := identity_refusal(conn, seg_run_id, timing_identity(conn, config_id)):
            raise ValueError(refusal)
    newest = newest_closed_revision(conn, seg_run_id)
    if newest is None:
        raise ValueError(f"Segmentation {seg_run_id} has no saved mask revision.")
    if revision is None:
        return newest
    if not 0 <= revision <= newest:
        # An open revision is above every saved one; reading it would see an unsaved edit.
        raise ValueError(f"Mask revision {revision}: the saved revisions of {seg_run_id} go up to {newest}.")
    return revision


def apply_strict_mask(conn: sqlite3.Connection, config_id: str, strict: StrictMask | None, *,
                      off: bool = False) -> None:
    """Turn the strict mask on with *strict* (its settings given; the others the configuration's, the
    smallest share 0.5 if it has none), or off with *off*; neither keeps the configuration as it is."""
    if strict is None and not off:
        return
    changes: dict[str, float | int] = {"dot_seg_mask_enabled": 0}
    if strict is not None:
        row = conn.execute("SELECT dot_seg_mask_min_tracklet_fraction FROM tracker_configs WHERE id = ?",
                           (config_id,)).fetchone()
        changes = {"dot_seg_mask_enabled": 1,
                   "dot_seg_mask_min_tracklet_fraction": strict.min_fraction if strict.min_fraction is not None
                   else row[0] or 0.5}
        if strict.window is not None:
            changes["dot_seg_mask_tracklet_window"] = strict.window
        if strict.tracklet_share is not None:
            changes["dot_seg_mask_tracklet_share"] = strict.tracklet_share
    with conn:
        conn.execute(f"UPDATE tracker_configs SET {', '.join(f'{c} = ?' for c in changes)} WHERE id = ?",
                     (*changes.values(), config_id))


# --- what Run tracker offers --------------------------------------------------------------

def default_placement_set(conn: sqlite3.Connection, subject_id: str) -> str | None:
    """The placement set a run of the subject starts from: that of the markers calibration the subject
    uses, else the newest set that composed its default skeleton; None if its skeleton has no set."""
    row = conn.execute("SELECT default_skeleton_id, default_calibration_id FROM capture_persons WHERE id = ?"
                       " UNION ALL SELECT default_skeleton_id, default_calibration_id FROM capture_objects WHERE id = ?",
                       (subject_id, subject_id)).fetchone()
    if row is None:
        return None
    if row[1] is not None:
        used = conn.execute("SELECT placement_set_id FROM subject_calibrations WHERE id = ? AND kind = 'markers'",
                            (row[1],)).fetchone()
        if used is not None and used[0] is not None:
            return used[0]
    found = conn.execute("SELECT id FROM marker_placement_sets WHERE subject_id = ? AND skeleton_id = ?"
                         " ORDER BY created_at DESC, rowid DESC LIMIT 1", (subject_id, row[0])).fetchone()
    return found[0] if found else None


def sequence_dot_runs(conn: sqlite3.Connection, sequence_id: str) -> list[str]:
    """The detection runs whose dots the sequence holds, newest first."""
    return [r[0] for r in conn.execute(
        "SELECT d.id FROM detection_runs d WHERE d.id IN (SELECT COALESCE(o.detection_run_id, q.detection_run_id)"
        " FROM pose_observations o JOIN pose_observation_sequences q ON q.id = o.sequence_id"
        " WHERE o.sequence_id = ? AND o.source = 'dots') ORDER BY d.created_at DESC", (sequence_id,))]


def decision_count(conn: sqlite3.Connection, trial_id: str, detection_run_id: str) -> int:
    """How many review decisions the trial has on the dots of the detection run."""
    return conn.execute("SELECT COUNT(*) FROM dot_assignment_edits WHERE trial_id = ? AND detection_run_id = ?",
                        (trial_id, detection_run_id)).fetchone()[0]


def proposal_sets_of(conn: sqlite3.Connection, detection_run_id: str) -> list[str]:
    """The proposal sets on the dots of the detection run, newest first."""
    return [r[0] for r in conn.execute(
        "SELECT proposal_set FROM dot_assignment_proposals WHERE detection_run_id = ?"
        " GROUP BY proposal_set ORDER BY MAX(rowid) DESC", (detection_run_id,))]


def trial_segmentations(conn: sqlite3.Connection, trial_id: str) -> list[sqlite3.Row]:
    """The segmentations of the trial's capture that overlap it, those covering it first, newest first
    within each. *conn* must return rows by name."""
    return conn.execute(
        "SELECT s.id, s.name, s.time_start_s, s.time_end_s, s.created_at,"
        " (s.time_start_s <= t.time_start_s AND s.time_end_s >= t.time_end_s) AS covers"
        " FROM seg_quality_runs s JOIN trials t ON t.capture_id = s.shot_id"
        " WHERE t.id = ? AND s.time_start_s < t.time_end_s AND s.time_end_s > t.time_start_s"
        " ORDER BY covers DESC, s.created_at DESC", (trial_id,)).fetchall()
