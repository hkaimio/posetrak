# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""proposals.py — run the automatic dot-to-slot assignment over a time range and store it.

:func:`propose` computes the proposals; :func:`propose_from_set` is the stored pass of
``posetrak markers propose``, with the slots of a placement set, and records what it was run on
(``dot_proposal_passes``). Without a segmentation, for a tracked object, the tracklets whose path
comes within 120 px of a slot are taken instead of those lying on a mask.

One pass may cover several subjects (:func:`propose_subjects`): a tracklet then gets at most one
slot among the slots of all of them. It is taken if it lies on the mask of any subject that has a
mask label, or near a slot of one that has none; one taken only for the latter gets no slot of a
subject with a label. Distance limits stay each subject's own, and the
pass is recorded with one row per subject.

The review shows each tracklet with the proposal of the newest pass listing it, except inside score
ranges (see ranges.py), and a tracking run that follows proposals takes the same.
"""
from __future__ import annotations

import json
import sqlite3
from collections.abc import Sequence
from dataclasses import dataclass, replace

import numpy as np

from posetrak.calibration.session_cameras import frame_range, load_camera_states, load_run_timing
from posetrak.db.db import generate_id
from posetrak.db.manage_subject import label_for_subject_in_run
from posetrak.db.seg_revisions import identity_refusal, newest_closed_revision, timing_identity
from posetrak.markers import placements as sets
from posetrak.markers.autolabel import (
    PERSON_LIMITS, RIGID_LIMITS, Limits, Predictor, SlotPlacement, assign, check_consistency, find_switches,
    score_tracklets,
)
from posetrak.markers.bones import BodyPose
from posetrak.markers.joint import JointPose, joint_key, slot_keys
from posetrak.markers.review import Proposal, save_proposals
from posetrak.markers.tracklets import SubjectMasks, collect_tracklets, filter_tracklets
from posetrak.markers.truth import capture_of

MASK_GROW_PX = 8.0       # a marker lies on the person: the mask is barely grown
MIN_ON_MASK = 0.5
MAX_COST_PX = 120.0      # a looser limit than autolabel's: the confidence tag, not the limit, separates sure from doubtful
NEAR_OBJECT_PX = 120.0   # without a mask: a tracklet further than this from every slot is not listed at all
NO_MASK_MIN_FRAMES = 5   # without a mask: shorter than a masked person's tracklets, as a swung prop's dots break up


def limits_for(slots: list[SlotPlacement], sure_px: float | None = None) -> Limits:
    """Those of a rigid object when all slots are on one joint, else of a person; *sure_px* overrides."""
    limits = RIGID_LIMITS if len({p.joint for p in slots}) == 1 else PERSON_LIMITS
    return limits if sure_px is None else replace(limits, sure_px=sure_px)


@dataclass(frozen=True)
class Subject:
    """What a pass needs of one of the subjects it covers."""

    subject_id: str | None
    name: str                                  # used in slot keys where marker names collide
    placements: list[SlotPlacement]
    pose_run: str                              # the tracking run whose poses predict its slots
    placement_set_id: str | None = None
    mask_label: int | None = None              # in the segmentation; None: screened by nearness to its slots
    max_cost_px: float = MAX_COST_PX
    sure_px: float | None = None               # None: that of its kind (limits_for)


def propose(conn: sqlite3.Connection, shot_id: str, detection_run: str, seg_run: str | None, pose_run: str,
            placements: list[SlotPlacement], t0: float, t1: float, *, mask_label: int = 1,
            seg_revision: int | None = None, skip_cameras: tuple[str, ...] = (),
            max_cost_px: float = MAX_COST_PX, sure_px: float | None = None) -> list[Proposal]:
    """Assign the dot tracklets of one subject in [t0, t1] and return the proposals (not stored).

    Without *seg_run* the subject's tracklets are those near a slot (see the module docstring).
    Masks are read at *seg_revision*, else the newest saved one."""
    subject = Subject(None, "", placements, pose_run, mask_label=mask_label, max_cost_px=max_cost_px,
                      sure_px=sure_px)
    return propose_subjects(conn, shot_id, detection_run, seg_run, [subject], t0, t1, seg_revision=seg_revision,
                            skip_cameras=skip_cameras)


def propose_subjects(conn: sqlite3.Connection, shot_id: str, detection_run: str, seg_run: str | None,
                     subjects: list[Subject], t0: float, t1: float, *, seg_revision: int | None = None,
                     skip_cameras: tuple[str, ...] = ()) -> list[Proposal]:
    """:func:`propose` over the slots of all *subjects* at once. A row's ``slot`` is the marker name
    and ``subject_id`` whose it is; a row without a slot names the subject of the nearest one in
    ``placement_set_id`` and ``pose_run_id``, which predicted what ``cost_px`` measures. The nearer
    slot of a possible switch is given by its key (:func:`posetrak.markers.joint.slot_keys`)."""
    conn.row_factory = sqlite3.Row
    states = load_camera_states(conn, shot_id)
    sync, svid_by_cam = load_run_timing(conn, detection_run)
    labels = {r["id"]: r["label"] for r in conn.execute("SELECT id, label FROM camera_instances")}
    native = {r["id"]: (r["w"], r["h"]) for r in conn.execute(
        "SELECT cv.id, COALESCE(ic.image_width, cm.width_px) w, COALESCE(ic.image_height, cm.height_px) h"
        " FROM capture_videos cv LEFT JOIN camera_modes cm ON cm.id = cv.camera_mode_id"
        " LEFT JOIN intrinsics_calibrations ic ON ic.id = cv.intrinsics_calibration_id WHERE cv.shot_id = ?", (shot_id,))}
    joint = len(subjects) > 1
    limits = [limits_for(s.placements, s.sure_px) for s in subjects]
    owner = [i for i, s in enumerate(subjects) for _ in s.placements]     # whose each slot is
    markers = [p.name for s in subjects for p in s.placements]
    masked = [] if seg_run is None else [s.mask_label for s in subjects if s.mask_label is not None]
    masks = None if not masked else SubjectMasks(conn, seg_run, tuple(masked), MASK_GROW_PX, native,
                                                 revision=seg_revision)
    near = np.array([i for i, s in enumerate(owner) if seg_run is None or subjects[s].mask_label is None], int)
    poses = {run: BodyPose(conn, run) for run in {s.pose_run for s in subjects}}
    if joint:
        ids = [str(i) for i in range(len(subjects))]
        keys = slot_keys({i: [p.name for p in s.placements] for i, s in zip(ids, subjects)},
                         {i: s.name for i, s in zip(ids, subjects)})
        pose = JointPose({i: poses[s.pose_run] for i, s in zip(ids, subjects)},
                         {i: {p.joint for p in s.placements} for i, s in zip(ids, subjects)})
        placements = [replace(p, name=keys[i, p.name], joint=joint_key(i, p.joint))
                      for i, s in zip(ids, subjects) for p in s.placements]
    else:
        pose, placements = poses[subjects[0].pose_run], subjects[0].placements
    predictor = Predictor(pose, placements, states, t_origin=t0)
    slot_limits = [limits[i] for i in owner]
    sure = np.array([x.sure_px for x in slot_limits])
    cap = np.array([subjects[i].max_cost_px for i in owner])
    # a swung object's dots break up into shorter tracklets than a person's
    rigid = joint and any(len({p.joint for p in s.placements}) == 1 for s in subjects)
    scores = []
    for cam, svid in svid_by_cam.items():
        if cam not in states or any(s in labels[cam] for s in skip_cameras):
            continue
        frames = frame_range(sync, svid, t0, t1)
        if frames is None:
            continue
        found = collect_tracklets(conn, detection_run, svid, *frames)
        taken: set[int] = set()
        on_mask: set[int] = set()
        if masks is not None:
            on_mask = set(filter_tracklets(found, svid, masks, min_on_subject=MIN_ON_MASK,
                                           **({"min_frames": NO_MASK_MIN_FRAMES} if rigid else {}))[0])
            taken |= on_mask
        if len(near):
            long = {i: f for i, f in found.items() if len(f) >= NO_MASK_MIN_FRAMES and i not in taken}
            taken |= {s.tracklet_id for s in score_tracklets(long, cam, svid, predictor, sync)
                      if _best_cost(s.cost[near]) <= NEAR_OBJECT_PX}
        cam_scores = score_tracklets({i: f for i, f in found.items() if i in taken}, cam, svid, predictor, sync)
        if masks is not None:       # taken for being near a slot: not a dot of a subject whose mask it is off
            for s in cam_scores:
                if s.tracklet_id not in on_mask:
                    s.cost[[i for i in range(len(owner)) if i not in near]] = np.inf
        assign(cam_scores, max_cost=cap, sure_px=sure, held=None)
        scores += cam_scores
    find_switches(scores, predictor, svid_by_cam, sync, slot_limits)
    check_consistency(scores, predictor, svid_by_cam, sync, sure_px=sure)
    out = []
    for s in scores:
        i = s.slot if s.slot is not None else int(np.argmin(np.where(np.isfinite(s.cost), s.cost, np.inf)))
        who = subjects[owner[i]]
        out.append(Proposal(
            s.cam_id, s.tracklet_id, s.first_frame, s.last_frame, None if s.slot is None else markers[s.slot],
            float(s.cost[s.slot]) if s.slot is not None else _best_cost(s.cost), float(s.margin), s.support,
            s.confidence, s.check_reason,
            *((None, None, None) if s.switch is None else (*s.switch[:2], predictor.names[s.switch[2]])),
            placement_set_id=who.placement_set_id, pose_run_id=who.pose_run,
            subject_id=None if s.slot is None else who.subject_id))
    return out


def _best_cost(cost: np.ndarray) -> float:
    """The cost of the closest slot, a large number if none is visible."""
    return float(cost[np.isfinite(cost)].min()) if np.isfinite(cost).any() else 1e9


def propose_from_set(conn: sqlite3.Connection, set_id: str, detection_run: str, pose_run: str, t0: float,
                     t1: float, *, seg_run: str | None = None, seg_revision: int | None = None,
                     mask_label: int | None = None, skip_cameras: tuple[str, ...] = (),
                     max_cost_px: float = MAX_COST_PX, sure_px: float | None = None,
                     extend: bool = False) -> tuple[str, list[Proposal]]:
    """:func:`propose_from_sets` for one subject."""
    return propose_from_sets(conn, [set_id], detection_run, [pose_run], t0, t1, seg_run=seg_run,
                             seg_revision=seg_revision, mask_labels=None if mask_label is None else [mask_label],
                             skip_cameras=skip_cameras, max_costs=[max_cost_px], sure_limits=[sure_px], extend=extend)


def _each(values: Sequence, n: int, what: str) -> list:
    """*values* given once for all of *n* subjects, or one per subject."""
    if len(values) not in (1, n):
        raise ValueError(f"give one {what}, or one per subject ({n})")
    return list(values) * (n // len(values))


def propose_from_sets(conn: sqlite3.Connection, set_ids: list[str], detection_run: str, pose_runs: Sequence[str],
                      t0: float, t1: float, *, seg_run: str | None = None, seg_revision: int | None = None,
                      mask_labels: Sequence[int] | None = None, skip_cameras: tuple[str, ...] = (),
                      max_costs: Sequence[float] = (MAX_COST_PX,), sure_limits: Sequence[float | None] = (None,),
                      extend: bool = False) -> tuple[str, list[Proposal]]:
    """Propose the slots of the placement sets, one per subject, store the proposals and the record of
    the pass; returns the proposal set's id and the rows. Rejected slots are not proposed. With
    *extend* the rows join the newest proposal set of the detection run instead of starting one.
    *pose_runs*, *max_costs* and *sure_limits* are one value for all subjects or one per set,
    *mask_labels* one per set; by default each subject's label as registered in the segmentation.

    Raises
    ------
    ValueError
        For two sets of one subject, a set without a usable slot or of another capture's subject, a
        pose run on other bones than a set's base skeleton, or masks that cannot be read: other
        frame numbering, no saved revision, or no label for the only subject or for any of them.
    """
    conn.row_factory = sqlite3.Row
    if not t1 > t0:
        raise ValueError(f"the range must end after it starts ({t0:g} - {t1:g} s)")
    n = len(set_ids)
    pose_runs = _each(pose_runs, n, "pose run")
    max_costs, sure_limits = _each(max_costs, n, "cost limit"), _each(sure_limits, n, "sure limit")
    if mask_labels is not None and len(mask_labels) != n:
        raise ValueError(f"give one mask label per subject ({n}), or none")
    capture = capture_of(conn, detection_run)
    subjects = []
    for i, set_id in enumerate(set_ids):
        head, rows = sets.load_set(conn, set_id)
        slots = [SlotPlacement(r.marker_name, r.parent_joint, np.asarray(r.offset, float),
                               None if r.normal is None else np.asarray(r.normal, float))
                 for r in rows if r.review != "rejected"]
        if not slots:
            raise ValueError(f"placement set '{head.name}' has no slot that is not rejected")
        found = conn.execute("SELECT name FROM capture_subjects WHERE id=? AND capture_id=?",
                             (head.subject_id, capture)).fetchone()
        if found is None:
            raise ValueError("the detection run is of another capture than the subject of the placement set")
        if head.subject_id in (s.subject_id for s in subjects):
            raise ValueError("two placement sets of one subject")
        pose = conn.execute("SELECT COALESCE(p.skeleton_id, r.skeleton_id) FROM tracking_runs r"
                            " LEFT JOIN tracking_run_persons p ON p.run_id=r.id AND p.subject_id=? WHERE r.id=?",
                            (head.subject_id, pose_runs[i])).fetchone()
        if pose is None:
            raise ValueError(f"the session has no tracking run {pose_runs[i]}")
        if not sets.same_bones(conn, pose[0], head.base_skeleton_id):
            raise ValueError(f"the pose run is on other bones than the base skeleton of set '{head.name}'")
        subjects.append(Subject(head.subject_id, found[0], slots, pose_runs[i], set_id, max_cost_px=max_costs[i],
                                sure_px=limits_for(slots, sure_limits[i]).sure_px))
    if seg_run is None:
        if seg_revision is not None or mask_labels is not None:
            raise ValueError("a mask revision or label needs a segmentation")
    else:
        timing = conn.execute("SELECT sync_config_id FROM detection_runs WHERE id=?", (detection_run,)).fetchone()[0]
        if refusal := identity_refusal(conn, seg_run, timing_identity(conn, timing)):
            raise ValueError(refusal)
        newest = newest_closed_revision(conn, seg_run)
        if newest is None:
            raise ValueError(f"segmentation {seg_run} has no saved mask revision")
        if seg_revision is None:
            seg_revision = newest
        elif not 0 <= seg_revision <= newest:
            raise ValueError(f"the saved revisions of segmentation {seg_run} go up to {newest}")
        subjects = [replace(s, mask_label=mask_labels[i] if mask_labels is not None
                            else label_for_subject_in_run(conn, seg_run, s.subject_id))
                    for i, s in enumerate(subjects)]
        if all(s.mask_label is None for s in subjects):
            raise ValueError("the subject has no mask label in the segmentation: give one")
    found = propose_subjects(conn, capture, detection_run, seg_run, subjects, t0, t1, seg_revision=seg_revision,
                             skip_cameras=skip_cameras)
    if not found:
        raise ValueError("no dot tracklet of the subject in the range: nothing stored")
    conn.row_factory = sqlite3.Row
    newest_set = conn.execute("SELECT proposal_set FROM dot_assignment_proposals WHERE detection_run_id=?"
                              " ORDER BY created_at DESC, rowid DESC LIMIT 1",
                              (detection_run,)).fetchone() if extend else None
    labels = [r[0] for r in conn.execute("SELECT label FROM camera_instances ORDER BY label")]
    skipped = json.dumps([c for c in labels if any(s in c for s in skip_cameras)])
    with conn:      # save_proposals commits: the pass records go in the same transaction
        proposal_set = newest_set[0] if newest_set else generate_id()
        conn.executemany(
            "INSERT INTO dot_proposal_passes (id, proposal_set, detection_run_id, subject_id, placement_set_id,"
            " pose_run_id, time_start_s, time_end_s, seg_quality_run_id, seg_revision, mask_label,"
            " skipped_cameras, max_cost_px, sure_limit_px) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            [(generate_id(), proposal_set, detection_run, s.subject_id, s.placement_set_id, s.pose_run, t0, t1,
              seg_run, seg_revision if s.mask_label is not None else None, s.mask_label, skipped, s.max_cost_px,
              s.sure_px) for s in subjects])
        save_proposals(conn, detection_run, None, found, proposal_set=proposal_set)
    return proposal_set, found
