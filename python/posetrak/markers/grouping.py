# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""grouping.py — group the dot tracklets of several cameras into physical markers.

A reflective marker seen by two cameras gives each one tracklet. Two tracklets
belong together when, over the frames both have, the rays through their points
meet: the triangulated point reprojects within a few pixels in both cameras. The
test is applied to a tracklet's whole shared lifetime, not to one lucky frame.

Pairs that pass are then disambiguated (a tracklet with several equally good
partners in one other camera is ambiguous and dropped) and joined into groups.

A passing pair is not transitive: two cameras agree on any two rays that happen
to cross, so one wrong link can chain two different markers, or a marker and a
glint, into one group whose triangulated point fits nobody. Pairs are therefore
joined best first, and a join is refused when the joined group would hold two
tracklets of one camera at the same time, or when some member would lie off the
point triangulated from the whole group.
"""
from __future__ import annotations

from collections import defaultdict

import cv2
import numpy as np

from app.setup.extrinsics_solver import _proj_matrix, _undistort_pts
from posetrak.markers.bones import marker_observations, reprojection_error, triangulate_undistorted

# Video frames two tracklets of one camera may share and still be one marker: a tracklet
# handed over to its successor can overlap it for a frame or two.
MAX_SHARED_FRAMES = 2
# A member is judged against the group's point only with this many moments to judge from.
MIN_RESIDUAL_SAMPLES = 5


def count_shared_frames(frames_a: dict, frames_b: dict, sync_table, svid_a: str, svid_b: str) -> int:
    n = 0
    for vf_a in frames_a:
        t = sync_table.frame_to_global_time(vf_a, svid_a)
        if t is None:
            continue
        vf_b = sync_table.lookup(t, svid_b)
        if vf_b is not None and vf_b in frames_b:
            n += 1
    return n


def partner_frames(frames_a, sync_table, svid_a: str, svid_b: str) -> dict[int, int | None]:
    """{frame of camera A: frame of camera B at that time (None if there is none)} for the given frames.
    One tracklet pair needs this for every frame it has; the frames are few and the pairs many."""
    out = {}
    for vf_a in frames_a:
        t = sync_table.frame_to_global_time(vf_a, svid_a)
        out[vf_a] = None if t is None else sync_table.lookup(t, svid_b)
    return out


def _shared_points(frames_a, frames_b, partner: dict[int, int | None], min_shared: int):
    """The points of two tracklets at the times both have one, ([n, 2] of A, [n, 2] of B), or None
    when there are fewer than *min_shared*. *partner* is that of :func:`partner_frames`."""
    if frames_b:
        at = [f for f in map(partner.get, frames_a) if f is not None]
        if len(at) < min_shared or max(at) < min(frames_b) or min(at) > max(frames_b):
            return None                       # most pairs are never alive at one time
    shared_a, shared_b = [], []
    for vf_a, xy in frames_a.items():
        vf_b = partner.get(vf_a)
        if vf_b is None or vf_b not in frames_b:
            continue
        shared_a.append(xy)
        shared_b.append(frames_b[vf_b])
    if len(shared_a) < min_shared:
        return None
    return np.array(shared_a), np.array(shared_b)


def _pair_errors(points_a: np.ndarray, points_b: np.ndarray, state_a, state_b) -> np.ndarray:
    """Per point pair, the larger of the reprojection errors (px) of its triangulated point in the two
    cameras; NaN where the rays do not meet in front of both."""
    pa = _undistort_pts(points_a, state_a)
    pb = _undistort_pts(points_b, state_b)
    P_a, P_b = _proj_matrix(state_a), _proj_matrix(state_b)
    pts4d = cv2.triangulatePoints(P_a, P_b, pa.T, pb.T)
    w = pts4d[3]
    valid = np.abs(w) > 1e-8
    pts3d = np.where(valid, pts4d[:3] / np.where(valid, w, 1), np.nan).T

    def _reproj(P, pts3d_, obs):
        homog = P @ np.hstack([pts3d_, np.ones((len(pts3d_), 1))]).T
        proj = (homog[:2] / homog[2]).T
        return np.linalg.norm(proj - obs, axis=1)

    return np.maximum(_reproj(P_a, pts3d, pa), _reproj(P_b, pts3d, pb))


def _error_stats(err: np.ndarray, min_shared: int) -> dict | None:
    """Count, median and 90th percentile of the finite errors, None for fewer than *min_shared*."""
    err = np.sort(err[np.isfinite(err)])
    n = len(err)
    if n < min_shared:
        return None
    # np.median and np.percentile(err, 90) of the sorted errors, without their overhead per call
    low, part = divmod(9 * (n - 1), 10)
    p90 = err[low] + (err[min(low + 1, n - 1)] - err[low]) * (part / 10)
    return {"n": n, "median": float((err[(n - 1) // 2] + err[n // 2]) / 2), "p90": float(p90)}


def pairwise_stats(
    frames_a: dict[int, tuple[float, float]], frames_b: dict[int, tuple[float, float]],
    sync_table, svid_a: str, svid_b: str, state_a, state_b, min_shared: int,
    partner: dict[int, int | None] | None = None,
) -> dict | None:
    """Reprojection statistics of two tracklets over the frames both have. *partner* maps a
    frame of camera A to the frame of camera B at the same time (:func:`partner_frames`); it
    is worked out from the sync table when not given."""
    if partner is None:
        partner = partner_frames(frames_a, sync_table, svid_a, svid_b)
    shared = _shared_points(frames_a, frames_b, partner, min_shared)
    if shared is None:
        return None
    return _error_stats(_pair_errors(*shared, state_a, state_b), min_shared)


class _GroupCheck:
    """Whether a set of tracklets can be one marker (see the module docstring)."""

    def __init__(self, tracklets_by_cam, states, sync_table, svid_by_cam, max_residual_px: float) -> None:
        self._tracklets, self._states = tracklets_by_cam, states
        self._sync_table, self._svid_by_cam = sync_table, svid_by_cam
        self._max_residual = max_residual_px
        self._projections = {cam: _proj_matrix(states[cam]) for cam in tracklets_by_cam}
        self._points: dict[tuple, dict[int, np.ndarray]] = {}

    def _bucketed(self, node: tuple) -> dict[int, np.ndarray]:
        """{time bucket: undistorted point} of one tracklet."""
        if node not in self._points:
            obs = marker_observations([node], self._tracklets, self._sync_table, self._svid_by_cam)
            pixels = np.array([sightings[0][1] for sightings in obs.values()], float).reshape(-1, 2)
            points = _undistort_pts(pixels, self._states[node[0]]) if len(pixels) else pixels
            self._points[node] = dict(zip(obs, points))
        return self._points[node]

    def __call__(self, members: tuple) -> bool:
        frames: dict[str, set] = defaultdict(set)
        shared = 0
        for cam, tid in members:
            own = self._tracklets[cam][tid].keys()
            shared += len(frames[cam] & own)
            frames[cam] |= own
        if shared > MAX_SHARED_FRAMES:
            return False
        moments: dict[int, dict[str, tuple]] = defaultdict(dict)
        for node in members:
            for bucket, point in self._bucketed(node).items():
                moments[bucket].setdefault(node[0], (node, point))
        errors: dict[tuple, list[float]] = defaultdict(list)
        for seen in moments.values():
            if len(seen) < 3:      # two cameras cannot tell which of them is off
                continue
            projections = [self._projections[cam] for cam in seen]
            X = triangulate_undistorted([point for _, point in seen.values()], projections)
            if X is None:
                continue
            for (node, point), P in zip(seen.values(), projections):
                errors[node].append(reprojection_error(X, point, P))
        return all(np.median(e) <= self._max_residual for e in errors.values() if len(e) >= MIN_RESIDUAL_SAMPLES)


def _join(edges: list[tuple], consistent) -> dict[tuple, tuple]:
    """Join the pairs of *edges*, taken in order, wherever the joined group stays *consistent*.
    Returns {node: its group} for the nodes that ended up in a group."""
    group: dict[tuple, tuple] = {}
    for a, b in edges:
        members_a, members_b = group.get(a, (a,)), group.get(b, (b,))
        if members_a == members_b:
            continue
        joined = members_a + members_b
        if consistent(joined):
            for node in joined:
                group[node] = joined
    return group


class UnionFind:
    def __init__(self, items):
        self.parent = {x: x for x in items}

    def find(self, x):
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[ra] = rb


def build_groups(
    tracklets_by_cam: dict, states: dict, sync_table, svid_by_cam: dict,
    min_shared: int, median_thresh: float, p90_thresh: float, disambiguation_margin: float,
):
    """Returns (groups: list[dict], pair_stats: dict[(key_a,key_b), stats]).

    *median_thresh* bounds both a pair's median reprojection error and, in a group seen by
    three or more cameras, each member's median distance from the group's point (px)."""
    cam_ids = list(tracklets_by_cam)
    pair_stats: dict[tuple, dict] = {}
    for i, cam_a in enumerate(cam_ids):
        for cam_b in cam_ids[i + 1:]:
            partner = partner_frames(
                {f for frames in tracklets_by_cam[cam_a].values() for f in frames}, sync_table,
                svid_by_cam[cam_a], svid_by_cam[cam_b])
            # one triangulation for all the pairs of two cameras: it costs mostly per call
            keys, points_a, points_b = [], [], []
            for tid_a, frames_a in tracklets_by_cam[cam_a].items():
                for tid_b, frames_b in tracklets_by_cam[cam_b].items():
                    shared = _shared_points(frames_a, frames_b, partner, min_shared)
                    if shared is not None:
                        keys.append(tuple(sorted([(cam_a, tid_a), (cam_b, tid_b)])))
                        points_a.append(shared[0])
                        points_b.append(shared[1])
            if not keys:
                continue
            errors = _pair_errors(np.concatenate(points_a), np.concatenate(points_b), states[cam_a], states[cam_b])
            ends = np.cumsum([len(p) for p in points_a])
            for key, lo, hi in zip(keys, ends - [len(p) for p in points_a], ends):
                stats = _error_stats(errors[lo:hi], min_shared)
                if stats is not None:
                    pair_stats[key] = stats
    groups = join_pairs(pair_stats, tracklets_by_cam, states, sync_table, svid_by_cam, median_thresh, p90_thresh,
                        disambiguation_margin)
    return groups, pair_stats


def join_pairs(
    pair_stats: dict, tracklets_by_cam: dict, states: dict, sync_table, svid_by_cam: dict,
    median_thresh: float, p90_thresh: float, disambiguation_margin: float,
) -> list[dict]:
    """The groups of :func:`build_groups` from the pair statistics."""
    accepted = {k: v for k, v in pair_stats.items() if v["median"] <= median_thresh and v["p90"] <= p90_thresh}

    # disambiguate: for each node, per neighboring camera, keep only a clear winner
    by_node: dict[tuple, list[tuple]] = defaultdict(list)
    for (a, b) in accepted:
        by_node[a].append(b)
        by_node[b].append(a)

    final_edges: set[tuple] = set()
    ambiguous_nodes: set[tuple] = set()
    for node, neighbors in by_node.items():
        by_cam: dict[str, list[tuple]] = defaultdict(list)
        for n in neighbors:
            by_cam[n[0]].append(n)
        for cam, cands in by_cam.items():
            if len(cands) == 1:
                edge = tuple(sorted([node, cands[0]]))
                final_edges.add(edge)
                continue
            scored = sorted(cands, key=lambda n: accepted[tuple(sorted([node, n]))]["median"])
            best, runner_up = scored[0], scored[1]
            best_med = accepted[tuple(sorted([node, best]))]["median"]
            runner_med = accepted[tuple(sorted([node, runner_up]))]["median"]
            if runner_med >= disambiguation_margin * best_med:
                final_edges.add(tuple(sorted([node, best])))
            else:
                ambiguous_nodes.add(node)
                for n in cands:
                    ambiguous_nodes.add(n)

    # a long overlap with a small error is the strongest evidence
    best_first = sorted(final_edges, key=lambda e: (-accepted[e]["n"] / (0.5 + accepted[e]["median"]), e))
    joined = _join(best_first, _GroupCheck(tracklets_by_cam, states, sync_table, svid_by_cam, median_thresh))

    groups = []
    for members in sorted(set(joined.values())):
        flagged = False
        for i in range(len(members)):
            for j in range(i + 1, len(members)):
                key = tuple(sorted([members[i], members[j]]))
                if key in pair_stats and key not in accepted:
                    flagged = True
        groups.append({
            "members": sorted(members),
            "flagged_contradiction": flagged,
            "ambiguous": any(m in ambiguous_nodes for m in members),
        })
    return groups
