# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""proposals.py — run the automatic dot-to-slot assignment over a time range and store it.

:func:`propose` computes the proposals; :func:`propose_from_set` is the stored pass of
``posetrak markers propose``, with the slots of a placement set, and records what it was run on
(``dot_proposal_passes``). Without a segmentation, for a tracked object, the tracklets whose path
comes within 120 px of a slot are taken instead of those lying on a mask.

The review shows each tracklet with the proposal of the newest pass listing it, except inside score
ranges (see ranges.py), and a tracking run that follows proposals takes the same.
"""
from __future__ import annotations

import json
import sqlite3
from dataclasses import replace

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


def propose(conn: sqlite3.Connection, shot_id: str, detection_run: str, seg_run: str | None, pose_run: str,
            placements: list[SlotPlacement], t0: float, t1: float, *, mask_label: int = 1,
            seg_revision: int | None = None, skip_cameras: tuple[str, ...] = (),
            max_cost_px: float = MAX_COST_PX, sure_px: float | None = None) -> list[Proposal]:
    """Assign the dot tracklets of the subject in [t0, t1] and return the proposals (not stored).

    Without *seg_run* the subject's tracklets are those near a slot (see the module docstring).
    Masks are read at *seg_revision*, else the newest saved one."""
    conn.row_factory = sqlite3.Row
    states = load_camera_states(conn, shot_id)
    sync, svid_by_cam = load_run_timing(conn, detection_run)
    labels = {r["id"]: r["label"] for r in conn.execute("SELECT id, label FROM camera_instances")}
    native = {r["id"]: (r["w"], r["h"]) for r in conn.execute(
        "SELECT cv.id, COALESCE(ic.image_width, cm.width_px) w, COALESCE(ic.image_height, cm.height_px) h"
        " FROM capture_videos cv LEFT JOIN camera_modes cm ON cm.id = cv.camera_mode_id"
        " LEFT JOIN intrinsics_calibrations ic ON ic.id = cv.intrinsics_calibration_id WHERE cv.shot_id = ?", (shot_id,))}
    masks = None if seg_run is None else SubjectMasks(conn, seg_run, mask_label, MASK_GROW_PX, native,
                                                     revision=seg_revision)
    limits = limits_for(placements, sure_px)
    predictor = Predictor(BodyPose(conn, pose_run), placements, states, t_origin=t0)
    scores = []
    for cam, svid in svid_by_cam.items():
        if cam not in states or any(s in labels[cam] for s in skip_cameras):
            continue
        frames = frame_range(sync, svid, t0, t1)
        if frames is None:
            continue
        tracklets = collect_tracklets(conn, detection_run, svid, *frames)
        if masks is None:
            tracklets = {i: f for i, f in tracklets.items() if len(f) >= NO_MASK_MIN_FRAMES}
        else:
            tracklets, _ = filter_tracklets(tracklets, svid, masks, min_on_subject=MIN_ON_MASK)
        cam_scores = score_tracklets(tracklets, cam, svid, predictor, sync)
        if masks is None:
            cam_scores = [s for s in cam_scores if _best_cost(s.cost) <= NEAR_OBJECT_PX]
        assign(cam_scores, max_cost=max_cost_px, sure_px=limits.sure_px)
        scores += cam_scores
    find_switches(scores, predictor, svid_by_cam, sync, limits)
    check_consistency(scores, predictor, svid_by_cam, sync, sure_px=limits.sure_px)
    return [Proposal(s.cam_id, s.tracklet_id, s.first_frame, s.last_frame,
                     None if s.slot is None else predictor.names[s.slot],
                     float(s.cost[s.slot]) if s.slot is not None else _best_cost(s.cost),
                     float(s.margin), s.support, s.confidence, s.check_reason,
                     *((None, None, None) if s.switch is None else (*s.switch[:2], predictor.names[s.switch[2]])))
            for s in scores]


def _best_cost(cost: np.ndarray) -> float:
    """The cost of the closest slot, a large number if none is visible."""
    return float(cost[np.isfinite(cost)].min()) if np.isfinite(cost).any() else 1e9


def propose_from_set(conn: sqlite3.Connection, set_id: str, detection_run: str, pose_run: str, t0: float,
                     t1: float, *, seg_run: str | None = None, seg_revision: int | None = None,
                     mask_label: int | None = None, skip_cameras: tuple[str, ...] = (),
                     max_cost_px: float = MAX_COST_PX, sure_px: float | None = None,
                     extend: bool = False) -> tuple[str, list[Proposal]]:
    """Propose the slots of a placement set, store the proposals and the record of the pass; returns
    the proposal set's id and the rows. Rejected slots are not proposed. With *extend* the rows
    join the newest proposal set of the detection run instead of starting one.

    Raises
    ------
    ValueError
        For a set without a usable slot or of another capture's subject, a pose run on other bones
        than the set's base skeleton, or masks that cannot be read: other frame numbering, no saved
        revision, or no label for the subject.
    """
    conn.row_factory = sqlite3.Row
    if not t1 > t0:
        raise ValueError(f"the range must end after it starts ({t0:g} - {t1:g} s)")
    head, rows = sets.load_set(conn, set_id)
    slots = [SlotPlacement(r.marker_name, r.parent_joint, np.asarray(r.offset, float),
                           None if r.normal is None else np.asarray(r.normal, float))
             for r in rows if r.review != "rejected"]
    if not slots:
        raise ValueError(f"placement set '{head.name}' has no slot that is not rejected")
    capture = capture_of(conn, detection_run)
    if not conn.execute("SELECT 1 FROM capture_subjects WHERE id=? AND capture_id=?",
                        (head.subject_id, capture)).fetchone():
        raise ValueError("the detection run is of another capture than the subject of the placement set")
    pose = conn.execute("SELECT COALESCE(p.skeleton_id, r.skeleton_id) FROM tracking_runs r"
                        " LEFT JOIN tracking_run_persons p ON p.run_id=r.id AND p.subject_id=? WHERE r.id=?",
                        (head.subject_id, pose_run)).fetchone()
    if pose is None:
        raise ValueError(f"the session has no tracking run {pose_run}")
    if not sets.same_bones(conn, pose[0], head.base_skeleton_id):
        raise ValueError("the pose run is on other bones than the set's base skeleton")
    if seg_run is None:
        if seg_revision is not None or mask_label is not None:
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
        if mask_label is None:
            mask_label = label_for_subject_in_run(conn, seg_run, head.subject_id)
            if mask_label is None:
                raise ValueError("the subject has no mask label in the segmentation: give one")
    limits = limits_for(slots, sure_px)
    found = propose(conn, capture, detection_run, seg_run, pose_run, slots, t0, t1, mask_label=mask_label,
                    seg_revision=seg_revision, skip_cameras=skip_cameras, max_cost_px=max_cost_px,
                    sure_px=limits.sure_px)
    if not found:
        raise ValueError("no dot tracklet of the subject in the range: nothing stored")
    found = [replace(r, placement_set_id=set_id) for r in found]
    conn.row_factory = sqlite3.Row
    newest_set = conn.execute("SELECT proposal_set FROM dot_assignment_proposals WHERE detection_run_id=?"
                              " ORDER BY created_at DESC, rowid DESC LIMIT 1",
                              (detection_run,)).fetchone() if extend else None
    labels = [r[0] for r in conn.execute("SELECT label FROM camera_instances ORDER BY label")]
    with conn:      # save_proposals commits: the pass record goes in the same transaction
        proposal_set = newest_set[0] if newest_set else generate_id()
        conn.execute(
            "INSERT INTO dot_proposal_passes (id, proposal_set, detection_run_id, subject_id, placement_set_id,"
            " pose_run_id, time_start_s, time_end_s, seg_quality_run_id, seg_revision, mask_label,"
            " skipped_cameras, max_cost_px, sure_limit_px) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (generate_id(), proposal_set, detection_run, head.subject_id, set_id, pose_run, t0, t1, seg_run,
             seg_revision, mask_label, json.dumps([c for c in labels if any(s in c for s in skip_cameras)]),
             max_cost_px, limits.sure_px))
        save_proposals(conn, detection_run, pose_run, found, head.subject_id, proposal_set)
    return proposal_set, found
