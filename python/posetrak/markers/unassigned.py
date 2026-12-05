# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""unassigned.py — sort the dot tracklets that no pass gave a slot.

They can be as many as the rest, so a review does not go through them one by one. Each goes into
the first of these groups that holds:

* ``missed``, possibly a missed marker: within the sure limit of a slot that no other tracklet of
  the camera holds at that time, or one of a cluster that sits near such a slot;
* ``cluster``: one of a cluster that sits near no free slot, so a marker the slot list may lack;
* ``near``: within the furthest distance a pass proposes a slot at, of a slot that is held or not
  within the sure limit. It says too little to be walked and too much to be marked away in bulk;
* ``unseen``: the pose has no state at any of its frames, so nothing can be said;
* ``far``: far from everything.

A *cluster* is a physical marker that no slot accounts for: tracklets of several cameras whose
rays meet (grouping.py) and whose 3D track stays at one place in the frame of a bone while the
subject moves. Clusters at one place of one bone are one cluster.

Slots without a saved or refitted place count at the place the marker catalog expects them.
Whether a group is shown as that of another subject depends on which subjects a review shows, and
is decided there.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from app.setup.extrinsics_solver import _proj_matrix
from posetrak.markers.autolabel import score_tracklets
from posetrak.markers.bones import fit_bones, marker_observations, marker_track, triangulate_many
from posetrak.markers.calibrate import MAX_SPREAD_M
from posetrak.markers.grouping import MAX_SHARED_FRAMES, join_pairs
from posetrak.markers.review import SECTION_SLOTS, Edit, Proposal, is_decided, parts, tracklet_segments

PAIR_MIN_SHARED = 5         # moments two tracklets are seen in to be compared
PAIR_MEDIAN_PX = 3.0        # reprojection error of the point triangulated from the two
PAIR_P90_PX = 6.0
PAIR_MARGIN = 1.5           # a partner this much better than the next in a camera is not ambiguous
MIN_TRACK = 30              # triangulated moments of a cluster's track
MIN_MOTION_M = 0.05         # a track that stays put in the world does not show that it moves with a bone
NEAR_SLOT_M = 0.06          # a cluster this near a slot (median distance) is that slot's missed marker
MAX_UNPLACED_M = 0.30       # ... and one further than this from every slot is not the subject's
SAME_PLACE_M = 0.03         # clusters of one bone this close are one marker


@dataclass(frozen=True)
class Group:
    kind: str                           # missed | cluster | near | unseen | far
    slot: str | None = None             # missed: the slot it may be; cluster, near: the nearest one
    cost_px: float | None = None        # distance from ``slot``; None where the cluster alone says it
    cluster: int | None = None          # index into the clusters


@dataclass(frozen=True)
class Cluster:
    joint: str                          # the bone it moves with
    members: tuple                      # (camera, tracklet id)
    slot: str                           # the nearest slot
    distance_m: float                   # median distance from it


@dataclass
class Groups:
    of: dict                            # (camera, tracklet id) -> Group
    clusters: list


def open_frames(proposal: Proposal, frames: dict, edits: list[Edit]) -> dict:
    """The frames of a tracklet that have no slot and that nobody has decided about."""
    own = [(p, is_decided(p, edits)) for p in parts(proposal.first_frame, proposal.last_frame, edits)]
    segments = tracklet_segments(proposal.first_frame, proposal.last_frame, proposal, edits)
    spans = [(a, b) for a, b, slot, _ in segments
             if slot is None and not any(done and p[0] <= a <= p[1] for p, done in own)]
    return {f: xy for f, xy in frames.items() if any(a <= f <= b for a, b in spans)}


def group(refitter, shown: dict, edits: dict, placements: dict) -> Groups:
    """The groups of the tracklets of *refitter* that have no slot on some undecided frames.

    *shown* are the proposals on screen by (camera, tracklet id), *edits* those of the review,
    *placements* slot -> SlotPlacement. Moves the slots of the refitter's predictions.
    """
    open_, held = {}, defaultdict(list)
    for key, (stored, frames) in refitter.tracklets.items():
        p, own = shown.get(key) or stored, edits.get(key, [])
        for a, b, slot, _ in tracklet_segments(p.first_frame, p.last_frame, p, own):
            if slot is not None and slot not in SECTION_SLOTS:
                held[key[0], slot].append((key[1], a, b))
        found = open_frames(p, frames, own)
        if found:
            open_[key] = found
    if not open_:
        return Groups({}, [])
    table, names = refitter._predictor(), refitter.names
    placed = {**{n: p for n, p in refitter.priors.items() if n in names}, **placements}
    table.place(placed)
    sure = np.broadcast_to(refitter.sure_px, len(names))
    furthest = np.broadcast_to(refitter.max_cost, len(names))

    def free(key, slot) -> bool:
        first, last = min(open_[key]), max(open_[key])
        return not any(tid != key[1] and min(b, last) - max(a, first) + 1 > MAX_SHARED_FRAMES
                       for tid, a, b in held.get((key[0], slot), ()))

    scores = {}
    for cam in sorted({k[0] for k in open_}):
        mine = {k[1]: f for k, f in open_.items() if k[0] == cam}
        for s in score_tracklets(mine, cam, refitter.clock.svid_by_cam[cam], table, refitter.sync):
            for e in edits.get((cam, s.tracklet_id), ()):
                if e.kind == "forbid" and e.slot in names:
                    s.cost[names.index(e.slot)] = np.inf
            scores[cam, s.tracklet_id] = s

    clusters, member = _clusters(refitter, open_, placed)
    out = {}
    for key, s in scores.items():
        order = [int(i) for i in np.argsort(s.cost) if np.isfinite(s.cost[i])]
        sure_free = next((i for i in order if s.cost[i] <= sure[i] and free(key, names[i])), None)
        n = member.get(key)
        if sure_free is not None:
            out[key] = Group("missed", names[sure_free], float(s.cost[sure_free]), n)
        elif n is not None and clusters[n].distance_m <= NEAR_SLOT_M and any(
                free(k, clusters[n].slot) for k in clusters[n].members):
            out[key] = Group("missed", clusters[n].slot, None, n)
        elif n is not None:
            out[key] = Group("cluster", clusters[n].slot, None, n)
        elif order and any(s.cost[i] <= furthest[i] for i in order):
            i = next(i for i in order if s.cost[i] <= furthest[i])
            out[key] = Group("near", names[i], float(s.cost[i]))
        elif _has_pose(refitter, key, open_[key]):
            out[key] = Group("far", names[order[0]] if order else None,
                             float(s.cost[order[0]]) if order else None)
        else:
            out[key] = Group("unseen")
    return Groups(out, clusters)


def _has_pose(refitter, key, frames) -> bool:
    return bool((refitter._predictor().rows(key[0], sorted(frames)) >= 0).any())


def _pair(refitter, a: tuple, b: tuple, frames: dict, projections: dict) -> dict | None:
    """:func:`posetrak.markers.grouping.pairwise_stats` of two open tracklets, remembered."""
    stamp = tuple((k, min(frames[k]), max(frames[k]), len(frames[k])) for k in (a, b))
    if stamp in refitter._rigid_pairs:
        return refitter._rigid_pairs[stamp]
    shared = _same_moments(refitter, a, b, frames)
    found = None
    if len(shared) >= PAIR_MIN_SHARED:
        pa, pb = refitter._points(a), refitter._points(b)
        points = np.array([(pa[f], pb[g]) for f, g in shared])
        P = np.broadcast_to(np.array([projections[a[0]], projections[b[0]]]), (len(shared), 2, 3, 4))
        X = triangulate_many(points, P)
        with np.errstate(divide="ignore", invalid="ignore"):
            q = np.einsum("ncij,nj->nci", P, np.column_stack([X, np.ones(len(X))]))
            error = np.linalg.norm(q[..., :2] / q[..., 2:] - points, axis=2).max(axis=1)
        error = error[np.isfinite(error)]
        if len(error) >= PAIR_MIN_SHARED:
            found = {"n": len(error), "median": float(np.median(error)), "p90": float(np.percentile(error, 90))}
    refitter._rigid_pairs[stamp] = found
    return found


def _same_moments(refitter, a: tuple, b: tuple, frames: dict) -> list:
    """(frame of *a*, frame of *b*) nearest in shared time and within half a frame of *b*. Matched on
    the times of the frames, as a time map's inverse may only be asked by the thread that made it."""
    ta, tb = ({f: t for f in frames[k] if (t := refitter._time(k, f)) is not None} for k in (a, b))
    if not ta or len(tb) < 2:
        return []
    fa, fb = (np.array(sorted(d)) for d in (ta, tb))
    ta, tb = np.array([ta[f] for f in fa]), np.array([tb[f] for f in fb])
    half = 0.5 * np.median(np.diff(tb) / np.diff(fb))
    after = np.clip(np.searchsorted(tb, ta), 1, len(tb) - 1)
    near = np.where(ta - tb[after - 1] <= tb[after] - ta, after - 1, after)
    keep = np.abs(tb[near] - ta) <= half * (1 + 1e-9)
    return list(zip(fa[keep].tolist(), fb[near[keep]].tolist()))


def _clusters(refitter, open_: dict, placed: dict) -> tuple[list, dict]:
    """(clusters, tracklet -> index of its cluster) of the open tracklets."""
    keys = sorted(k for k, f in open_.items() if len(f) >= PAIR_MIN_SHARED)
    times = {k: [t for f in (min(open_[k]), max(open_[k])) if (t := refitter._time(k, f)) is not None] for k in keys}
    keys = [k for k in keys if len(times[k]) == 2]
    keys.sort(key=lambda k: times[k][0])
    projections = {cam: _proj_matrix(s) for cam, s in refitter.states.items()}
    stats = {}
    for i, a in enumerate(keys):
        for b in keys[i + 1:]:
            if times[b][0] > times[a][1]:
                break
            if a[0] != b[0] and (found := _pair(refitter, *sorted((a, b)), open_, projections)) is not None:
                stats[tuple(sorted((a, b)))] = found
    by_cam: dict = defaultdict(dict)
    for k in keys:
        by_cam[k[0]][k[1]] = open_[k]
    svids = refitter.clock.svid_by_cam
    joined = join_pairs(stats, by_cam, refitter.states, refitter.sync, svids, PAIR_MEDIAN_PX, PAIR_P90_PX, PAIR_MARGIN)
    places: list[list] = []                       # [joint, offset, samples, members, nearest slot, distance]
    joints = sorted({p.joint for p in placed.values()})
    for found in joined:
        members = tuple(found["members"])
        stamp = tuple((k, min(open_[k]), max(open_[k]), len(open_[k])) for k in members)
        if stamp not in refitter._tracks:
            refitter._tracks[stamp] = _rigid(refitter, members, by_cam, joints)
        track = refitter._tracks[stamp]
        if track is None:
            continue
        fit, at, points = track
        distance = {}
        for name, p in placed.items():
            apart = [np.linalg.norm(F[p.joint][:3, :3] @ p.offset + F[p.joint][:3, 3] - X)
                     for F, X in zip(at, points) if p.joint in F]
            if apart and np.isfinite(apart).any():
                distance[name] = float(np.nanmedian(apart))
        if not distance:
            continue
        slot = min(distance, key=distance.get)
        if distance[slot] > MAX_UNPLACED_M:
            continue
        for c in places:
            if c[0] == fit.joint and np.linalg.norm(c[1] - fit.offset) <= SAME_PLACE_M:
                c[1] = (c[1] * c[2] + fit.offset * fit.n) / (c[2] + fit.n)
                c[2] += fit.n
                c[3] += members
                if distance[slot] < c[5]:
                    c[4], c[5] = slot, distance[slot]
                break
        else:
            places.append([fit.joint, fit.offset, fit.n, members, slot, distance[slot]])
    places.sort(key=lambda c: -c[2])
    clusters = [Cluster(c[0], tuple(sorted(c[3])), c[4], c[5]) for c in places]
    return clusters, {k: n for n, c in enumerate(clusters) for k in c.members}


def _rigid(refitter, members: tuple, by_cam: dict, joints: list):
    """(best bone fit, joint frames and points of a sample of the track) of a group of tracklets
    that moves with a bone; None otherwise."""
    observations = marker_observations(list(members), by_cam, refitter.sync, refitter.clock.svid_by_cam)
    times, points = marker_track(observations, refitter.states)
    if len(times) < MIN_TRACK or np.linalg.norm(np.ptp(points, axis=0)) < MIN_MOTION_M:
        return None
    fits = fit_bones(times, points, refitter.pose, joints)
    if not fits or not fits[0].spread_m <= MAX_SPREAD_M:
        return None
    sample = [(refitter.pose.joint_frames(float(t)), X) for t, X in zip(times[::10], points[::10])]
    sample = [(F, X) for F, X in sample if F is not None]
    return fits[0], [F for F, _ in sample], [X for _, X in sample]
