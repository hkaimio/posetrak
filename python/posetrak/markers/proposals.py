# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""proposals.py — run the automatic dot-to-slot assignment over a time range and store it.

    python -m posetrak.markers.proposals SESSION_DB SHOT DETECTION_RUN SEG_RUN POSE_RUN ATTACHMENT.yaml T0 T1
        [--mask-label 1] [--skip-camera SUBSTRING ...] [--max-cost PX] [--sure-limit PX] [--extend]

SEG_RUN ``-`` is for a tracked object without segmentation masks: instead of the tracklets
lying on a mask, those whose path comes within 120 px of a slot are taken. ``--max-cost``
(default 120 px) is how far from its slot a tracklet may be and still be proposed as that slot;
tighten it for an object, whose slots would otherwise attract the dots of the hands holding it.
``--sure-limit`` is how far from its slot a proposal may be and still be tagged ``high``; it and
the limits of the switch test default to those of a rigid object when all slots are on one joint,
else to those of a person (see autolabel.py).

Run ids may be given as unique prefixes. The review shows each tracklet with the proposal of the
newest run listing it, except inside score ranges (see ranges.py); tracking with proposals uses
the newest set only (see review.py).
"""
from __future__ import annotations

import argparse
import sqlite3
import tempfile
from dataclasses import replace
from pathlib import Path

import numpy as np

from posetrak.calibration.session_cameras import frame_range, load_camera_states, load_run_timing
from posetrak.db.db import resolve_id_prefix
from posetrak.markers.autolabel import (
    PERSON_LIMITS, RIGID_LIMITS, Predictor, assign, check_consistency, find_switches, load_placements,
    score_tracklets,
)
from posetrak.markers.bones import BodyPose
from posetrak.markers.placements import export_attachment
from posetrak.markers.review import Proposal, save_proposals
from posetrak.markers.tracklets import SubjectMasks, collect_tracklets, filter_tracklets

MASK_GROW_PX = 8.0       # a marker lies on the person: the mask is barely grown
MIN_ON_MASK = 0.5
MAX_COST_PX = 120.0      # a looser limit than autolabel's: the confidence tag, not the limit, separates sure from doubtful
NEAR_OBJECT_PX = 120.0   # without a mask: a tracklet further than this from every slot is not listed at all
NO_MASK_MIN_FRAMES = 5   # without a mask: shorter than a masked person's tracklets, as a swung prop's dots break up


def _full_id(conn: sqlite3.Connection, table: str, prefix: str) -> str:
    return resolve_id_prefix(conn, table, prefix)


def propose(conn: sqlite3.Connection, shot_id: str, detection_run: str, seg_run: str | None, pose_run: str,
            attachment: str, t0: float, t1: float, *, mask_label: int = 1, skip_cameras: tuple[str, ...] = (),
            max_cost_px: float = MAX_COST_PX, sure_px: float | None = None) -> list[Proposal]:
    """Assign the dot tracklets of the subject in [t0, t1] and return the proposals (not stored).

    Without *seg_run* the subject's tracklets are those near a slot (see the module docstring)."""
    conn.row_factory = sqlite3.Row
    states = load_camera_states(conn, shot_id)
    sync, svid_by_cam = load_run_timing(conn, detection_run)
    labels = {r["id"]: r["label"] for r in conn.execute("SELECT id, label FROM camera_instances")}
    native = {r["id"]: (r["w"], r["h"]) for r in conn.execute(
        "SELECT cv.id, COALESCE(ic.image_width, cm.width_px) w, COALESCE(ic.image_height, cm.height_px) h"
        " FROM capture_videos cv LEFT JOIN camera_modes cm ON cm.id = cv.camera_mode_id"
        " LEFT JOIN intrinsics_calibrations ic ON ic.id = cv.intrinsics_calibration_id WHERE cv.shot_id = ?", (shot_id,))}
    masks = None if seg_run is None else SubjectMasks(conn, seg_run, mask_label, MASK_GROW_PX, native)
    placements = load_placements(attachment)
    limits = RIGID_LIMITS if len({p.joint for p in placements}) == 1 else PERSON_LIMITS
    if sure_px is not None:
        limits = replace(limits, sure_px=sure_px)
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


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("session_db")
    ap.add_argument("shot")
    ap.add_argument("detection_run")
    ap.add_argument("seg_run")
    ap.add_argument("pose_run")
    ap.add_argument("attachment", help="attachment set file, or a placement set of the session, which is then recorded")
    ap.add_argument("t0", type=float)
    ap.add_argument("t1", type=float)
    ap.add_argument("--mask-label", type=int, default=1)
    ap.add_argument("--skip-camera", action="append", default=[])
    ap.add_argument("--max-cost", type=float, default=MAX_COST_PX, help="furthest a tracklet may be from a slot it is proposed as, px")
    ap.add_argument("--sure-limit", type=float, help="furthest a proposal tagged high may be from its slot, px")
    ap.add_argument("--extend", action="store_true", help="add the rows to the newest proposal set of the run (another time range) instead of starting a new set")
    a = ap.parse_args()
    from posetrak.db.db import open_session
    conn = open_session(Path(a.session_db))
    det, pose = _full_id(conn, "detection_runs", a.detection_run), _full_id(conn, "tracking_runs", a.pose_run)
    seg = None if a.seg_run == "-" else _full_id(conn, "seg_quality_runs", a.seg_run)
    shot = _full_id(conn, "captures", a.shot)
    with tempfile.TemporaryDirectory() as tmp:
        attachment, set_id = a.attachment, None
        if not Path(attachment).exists():
            set_id = _full_id(conn, "marker_placement_sets", attachment)
            attachment = str(Path(tmp) / "set.yaml")
            Path(attachment).write_text(export_attachment(conn, set_id), encoding="utf-8")
        rows = propose(conn, shot, det, seg, pose, attachment, a.t0, a.t1,
                       mask_label=a.mask_label, skip_cameras=tuple(a.skip_camera), max_cost_px=a.max_cost,
                       sure_px=a.sure_limit)
    rows = [replace(r, placement_set_id=set_id) for r in rows]
    conn.row_factory = None
    newest = conn.execute("SELECT proposal_set FROM dot_assignment_proposals WHERE detection_run_id=?"
                          " ORDER BY created_at DESC LIMIT 1", (det,)).fetchone() if a.extend else None
    print(f"stored proposal set {save_proposals(conn, det, pose, rows, proposal_set=newest[0] if newest else None)}: {len(rows)} tracklets")


if __name__ == "__main__":
    main()
