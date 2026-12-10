# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""Functional joint centres from the dots of a calibration trial: shoulders and, where the trial moves them, hips.

A joint centre is the point of the proximal segment about which the distal segment turns. Its dots, seen
in the proximal segment's frame, stay at a fixed distance from it, so the centre is the common centre of the
spheres they move on. The proximal frame is made from the proximal segment's own dots (at least three per
moment, fitted rigidly to their median layout), so neither the pose detector's keypoints nor the skeleton's
bone lengths enter: this is what tells a joint centre apart from where a keypoint sits near it.

Segments and dots (by catalog slot):

* shoulder: the thorax (``chest_L``, ``chest_R``, ``spine1_back``, ``spine2_back``, ``neck_back``) with the
  clavicles (``clavicle_L``, ``clavicle_R``), and the dots rigid with the humerus: the humeral head
  (``shoulder_X``) and the two epicondyles (``elbow_lat_X``, ``elbow_med_X``, on the
  elbow's flexion axis, so the forearm's bending does not move them). The clavicle dots are not rigid with
  the thorax (they rise with the arm), but the chest dots alone are too few for a frame on most moments; the
  rigid fit's residual limit leaves out the moments where they move most;
* hip: the pelvis (``asis_L``, ``asis_R``, ``sacrum``) and the dots rigid with the femur: the greater trochanter
  (``hip_X``) and the femoral epicondyles (``knee_lat_X``, ``knee_med_X``).

The fit is robust (soft L1 on the distance to the sphere) and repeated on each of the cross-validation folds
left out (:func:`posetrak.subject.markers.fold_ranges`): the spread over those fits is the uncertainty. A centre
is **reliable** when the distal dots sweep a wide enough cone (:data:`MIN_ARC_DEG`) and the folds agree to
within :data:`MAX_FOLD_SPREAD_M`; a centre of a trial without arm movement or with the knees straight is not.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from app.setup.extrinsics_solver import _proj_matrix
from posetrak.markers.bones import TIME_BUCKETS_PER_SECOND, triangulate_many

SEGMENTS = {
    "shoulder": (("chest_L", "chest_R", "clavicle_L", "clavicle_R", "spine1_back", "spine2_back", "neck_back"),
                 {"L": ("shoulder_L", "elbow_lat_L", "elbow_med_L"), "R": ("shoulder_R", "elbow_lat_R", "elbow_med_R")}),
    "hip": (("asis_L", "asis_R", "sacrum"),
            {"L": ("hip_L", "knee_lat_L", "knee_med_L"), "R": ("hip_R", "knee_lat_R", "knee_med_R")}),
}
MIN_MOMENTS = 60              # moments with the proximal frame and a distal dot, per side
MAX_RIGID_RESIDUAL_M = 0.015  # a moment whose proximal dots fit their layout worse than this is left out
MIN_ARC_DEG = 40.0            # cone the distal dots must sweep about the centre for it to be fixed
MAX_FOLD_SPREAD_M = 0.010     # p10-p90 of the width over the folds left out
PROXIMAL_GAP_S = 0.25         # a proximal dot's track is filled in linearly over gaps up to this long


def world_points(refitter, units: list[tuple[tuple[str, int], list[int]]]) -> dict[int, np.ndarray]:
    """Time bucket -> the dot triangulated from the labelled sightings of one slot seen by two cameras or more."""
    moments: dict[int, dict[str, np.ndarray]] = defaultdict(dict)
    for key, frames in units:
        points = refitter._points(key)
        for f in frames:
            t = refitter._time(key, f)
            if t is not None:
                moments[round(t * TIME_BUCKETS_PER_SECOND)].setdefault(key[0], points[f])
    seen = {b: views for b, views in moments.items() if len(views) >= 2}
    projections = {cam: _proj_matrix(s) for cam, s in refitter.states.items()}
    by_count: dict[int, list[int]] = defaultdict(list)
    for b, views in seen.items():
        by_count[len(views)].append(b)
    out = {}
    for buckets in by_count.values():
        X = triangulate_many(np.array([list(seen[b].values()) for b in buckets]),
                             np.array([[projections[c] for c in seen[b]] for b in buckets]))
        out.update({b: x for b, x in zip(buckets, X) if np.isfinite(x).all()})
    return out


def fill_gaps(track: dict[int, np.ndarray], gap_s: float = PROXIMAL_GAP_S) -> dict[int, np.ndarray]:
    """*track* (bucket -> point) with the buckets of its gaps up to *gap_s* filled in linearly.

    The proximal frame needs three of its dots at the same moment, and each is seen only on part of the
    moments; the trunk moves slowly enough for a quarter second to be bridged."""
    out = dict(track)
    buckets = sorted(track)
    for a, b in zip(buckets, buckets[1:]):
        if 1 < b - a <= gap_s * TIME_BUCKETS_PER_SECOND:
            for k in range(a + 1, b):
                w = (k - a) / (b - a)
                out[k] = (1 - w) * track[a] + w * track[b]
    return out


def _kabsch(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """R, t with R @ a + t ~ b, for (n, 3) point sets."""
    ca, cb = a.mean(0), b.mean(0)
    u, _, vt = np.linalg.svd((a - ca).T @ (b - cb))
    d = np.sign(np.linalg.det(vt.T @ u.T))
    R = vt.T @ np.diag([1.0, 1.0, d]) @ u.T
    return R, cb - R @ ca


def segment_frames(points: dict[str, dict[int, np.ndarray]], names: tuple[str, ...]) -> dict[int, tuple]:
    """Bucket -> (R, t) taking the segment's frame (its dots' median layout) to the world."""
    names = [n for n in names if n in points]
    buckets = sorted(set().union(*(points[n] for n in names))) if names else []
    present = {b: [n for n in names if b in points[n]] for b in buckets}
    usable = [b for b in buckets if len(present[b]) >= 3]
    if not usable:
        return {}
    start = max(usable, key=lambda b: len(present[b]))
    layout = {n: points[n][start] - np.mean([points[m][start] for m in present[start]], 0) for n in present[start]}
    frames: dict[int, tuple] = {}
    for _ in range(4):
        frames, local = {}, defaultdict(list)
        for b in usable:
            shared = [n for n in present[b] if n in layout]
            if len(shared) < 3:
                continue
            R, t = _kabsch(np.array([layout[n] for n in shared]), np.array([points[n][b] for n in shared]))
            fitted = np.array([R @ layout[n] + t for n in shared])
            if np.sqrt(np.mean(np.sum((fitted - [points[n][b] for n in shared]) ** 2, 1))) > MAX_RIGID_RESIDUAL_M:
                continue
            frames[b] = R, t
            for n in present[b]:
                local[n].append(R.T @ (points[n][b] - t))
        layout = {n: np.median(v, 0) for n, v in local.items() if len(v) >= 10}
    return frames


def sphere_centre(local: dict[str, np.ndarray]) -> tuple[np.ndarray, dict]:
    """The common centre of the spheres the dots *local* (name -> (n, 3), proximal frame) move on, and the fit's
    quality: median distance from the spheres and the cone (degrees) the dots sweep about the centre."""
    names = [n for n, v in local.items() if len(v)]
    P = np.concatenate([local[n] for n in names])
    which = np.concatenate([np.full(len(local[n]), i) for i, n in enumerate(names)])
    # linear start: |p|^2 = 2 p.c + k_m
    A = np.zeros((len(P), 3 + len(names)))
    A[:, :3] = 2 * P
    A[np.arange(len(P)), 3 + which] = 1.0
    sol = np.linalg.lstsq(A, (P ** 2).sum(1), rcond=None)[0]
    c0 = sol[:3]
    r0 = np.array([np.median(np.linalg.norm(local[n] - c0, axis=1)) for n in names])

    def residual(x):
        return np.linalg.norm(P - x[:3], axis=1) - x[3 + which]

    fit = least_squares(residual, np.concatenate([c0, r0]), loss="soft_l1", f_scale=0.005)
    c = fit.x[:3]
    arcs = []
    for n in names:
        u = local[n] - c
        u /= np.linalg.norm(u, axis=1, keepdims=True)
        mean = np.median(u, 0)
        mean /= np.linalg.norm(mean)
        arcs.append(float(np.degrees(np.percentile(np.arccos(np.clip(u @ mean, -1, 1)), 90))) * 2)
    return c, {"residual_mm": float(np.median(np.abs(residual(fit.x)))) * 1000, "arc_deg": max(arcs),
               "radius_mm": {n: round(float(r) * 1000, 1) for n, r in zip(names, fit.x[3:])},
               "samples": int(len(P))}


@dataclass
class JointCentres:
    joint: str
    width_mm: float | None
    fold_widths_mm: list[float]
    sides: dict                  # side -> quality of its sphere fit, or the reason there is none
    reliable: bool
    why: str                     # what makes it unreliable; '' when reliable


def fit_joint(refitter, labelled_units: dict[str, list], joint: str, folds: list[list] | None = None) -> JointCentres:
    """The centres of *joint* (``shoulder`` or ``hip``) on both sides and the distance between them.

    *labelled_units* is slot -> [(key, frames)] of labelled sightings (what the refit learns from); *folds*
    are the cross-validation folds' score ranges, each left out once to measure the spread.
    """
    proximal, distal = SEGMENTS[joint]
    wanted = set(proximal) | {n for side in distal.values() for n in side}
    points = {n: world_points(refitter, labelled_units[n]) for n in wanted if labelled_units.get(n)}
    points.update({n: fill_gaps(points[n]) for n in proximal if n in points})
    frames = segment_frames(points, proximal)

    def centres(keep) -> tuple[dict, dict]:
        found, quality = {}, {}
        for side, names in distal.items():
            local = {n: np.array([frames[b][0].T @ (x - frames[b][1]) for b, x in points[n].items()
                                  if b in frames and keep(b)]).reshape(-1, 3)
                     for n in names if n in points}
            local = {n: v for n, v in local.items() if len(v)}
            if sum(len(v) for v in local.values()) < MIN_MOMENTS:
                quality[side] = {"why": "too few moments with the proximal frame and a distal dot"}
                continue
            found[side], quality[side] = sphere_centre(local)
        return found, quality

    found, sides = centres(lambda b: True)
    width = float(np.linalg.norm(found["L"] - found["R"])) * 1000 if len(found) == 2 else None
    fold_widths = []
    for blocks in folds or []:
        def outside(b, blocks=blocks):
            t = b / TIME_BUCKETS_PER_SECOND
            return not any(r.time_start_s <= t < r.time_end_s for r in blocks)
        f, _ = centres(outside)
        if len(f) == 2:
            fold_widths.append(round(float(np.linalg.norm(f["L"] - f["R"])) * 1000, 1))
    why = []
    if width is None:
        why.append("no centre on " + " and ".join(s for s in "LR" if s not in found))
    else:
        narrow = [s for s, q in sides.items() if q.get("arc_deg", 0) < MIN_ARC_DEG]
        if narrow:
            why.append(f"the dots sweep less than {MIN_ARC_DEG:.0f} degrees on {', '.join(narrow)}")
        if len(fold_widths) >= 3:
            spread = np.percentile(fold_widths, 90) - np.percentile(fold_widths, 10)
            if spread > MAX_FOLD_SPREAD_M * 1000:
                why.append(f"the folds disagree by {spread:.0f} mm")
        else:
            why.append("too few folds to measure the spread")
    for side, f in found.items():
        sides[side]["centre_mm"] = [round(float(v) * 1000, 1) for v in f]
    return JointCentres(joint, None if width is None else round(width, 1), fold_widths, sides, not why,
                        "; ".join(why))
