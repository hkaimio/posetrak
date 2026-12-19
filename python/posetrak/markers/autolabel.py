# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""autolabel.py — assign the dot tracklets of a person to marker slots without running the tracker.

The tracker assigns dots to slots frame by frame inside the Kalman filter, which makes
every pass cost the filter. The assignment itself is geometry: each slot's place in the
image is the joint frame of a stored pose times the slot's offset, projected into the camera.
This module does it for whole tracklets, from the stored poses of any earlier tracking run:

1. every slot is predicted in the camera at a sample of a tracklet's frames, skipping the
   slots whose normal faces away from the camera;
2. the tracklet's cost for a slot is the median distance in pixels between the tracklet and the
   prediction, over the samples;
3. tracklets are given slots, a slot being taken by at most one tracklet at a time in a
   camera, long tracklets before short ones (:func:`assign`);
4. every assigned tracklet is looked at frame by frame for a stretch that sits on another
   slot (:func:`find_switches`), and checked against other cameras and tagged with how far
   it can be trusted without a person looking at it (:func:`check_consistency`).

The stored poses are only as good as the run they come from. The tag exists to direct review:
``high`` means "probably not worth looking at first", not "verified".
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

import cv2
import numpy as np
import yaml
from scipy.optimize import least_squares

from app.setup.extrinsics_solver import _proj_matrix, _undistort_pts
from posetrak.markers.bones import BodyPose, triangulate_many
from posetrak.markers.gaps import Gap, find_gap_switch
from posetrak.markers.tracklets import Tracklets

MAX_COST_PX = 60.0         # a tracklet further than this from a slot (median) is not that slot
MIN_VISIBLE_FRACTION = 0.5  # the slot must face the camera in this share of the samples
VISIBLE_COSINE = -0.1       # a slot is hidden when the camera is this far behind its normal


@dataclass(frozen=True)
class Limits:
    """Distances in distorted pixels that decide whether a proposal needs a look (4K footage)."""
    sure_px: float              # a tracklet further than this from its slot (median) is not ``high``
    switch_margin_px: float     # another slot nearer than the proposed one by more than this ...
    switch_distance_px: float   # ... and itself within this, for SWITCH_FRAMES frames: may switch


PERSON_LIMITS = Limits(sure_px=30.0, switch_margin_px=10.0, switch_distance_px=15.0)
RIGID_LIMITS = Limits(sure_px=10.0, switch_margin_px=5.0, switch_distance_px=10.0)
SWITCH_FRAMES = 5           # consecutive frames of a tracklet


@dataclass
class SlotPlacement:
    name: str
    joint: str
    offset: np.ndarray
    normal: np.ndarray | None


def load_placements(path: str) -> list[SlotPlacement]:
    """The markers of an attachment set (joint-frame offsets and normals)."""
    doc = yaml.safe_load(open(path, encoding="utf-8"))
    return [
        SlotPlacement(m["name"], m["parent_joint"], np.asarray(m["offset"], float),
                      np.asarray(m["normal"], float) if m.get("normal") else None)
        for m in doc["markers"]
    ]


class Predictor:
    """Where each slot appears in a camera at a time, from a stored pose.

    *corrections* maps (joint, window index) to a 4x4 transform in the joint's own frame
    that adjusts the stored pose in that window (see :func:`refit_bones`); windows are
    *window_s* seconds long from *t_origin*.
    """

    def __init__(self, pose: BodyPose, placements: list[SlotPlacement], states: dict,
                 t_origin: float = 0.0, window_s: float = 4.0) -> None:
        self.pose, self.placements, self.states = pose, placements, states
        self.names = [p.name for p in placements]
        self._joints = [p.joint for p in placements]
        self.t_origin, self.window_s = t_origin, window_s
        self.corrections: dict[tuple[str, int], np.ndarray] = {}

    def window(self, t: float) -> int:
        return int((t - self.t_origin) // self.window_s)

    def joint_frame(self, t: float, joint: str, frames: dict) -> np.ndarray:
        """The joint's world frame at *t* with the window's correction, if any, applied."""
        delta = self.corrections.get((joint, self.window(t)))
        return frames[joint] if delta is None else frames[joint] @ delta

    def pixels(self, t: float, cam_id: str) -> tuple[np.ndarray, np.ndarray] | None:
        """(distorted pixels (N, 2), visible (N,)) of the slots, or None without a pose at *t*."""
        return self.pixels_many([t], cam_id)[0]

    def pixels_many(self, times: list[float], cam_id: str) -> list[tuple[np.ndarray, np.ndarray] | None]:
        """:meth:`pixels` at each of *times*, projected in one call."""
        out: list = [None] * len(times)
        joints = set(self._joints)
        posed, found = [], []
        for i, t in enumerate(times):
            frames = self.pose.joint_frames(t)
            if frames is not None:
                placed = {j: self.joint_frame(t, j, frames) for j in joints}
                found.append([placed[j] for j in self._joints])
                posed.append(i)
        if not posed:
            return out
        F = np.array(found)                                              # (times, slots, 4, 4)
        offsets = np.array([p.offset for p in self.placements])
        points = np.einsum("tnij,nj->tni", F[:, :, :3, :3], offsets) + F[:, :, :3, 3]
        state = self.states[cam_id]
        visible = np.isfinite(points).all(axis=2)       # a subject without a pose at t (see joint.JointPose)
        facing = [i for i, p in enumerate(self.placements) if p.normal is not None]
        if facing:
            n = np.einsum("tnij,nj->tni", F[:, facing, :3, :3], np.array([self.placements[i].normal for i in facing]))
            to_camera = -state.R.T @ state.t.ravel() - points[:, facing]
            visible[:, facing] &= (n * to_camera).sum(2) / (
                np.linalg.norm(n, axis=2) * np.linalg.norm(to_camera, axis=2)) >= VISIBLE_COSINE
        project = cv2.fisheye.projectPoints if state.fisheye else cv2.projectPoints
        px, _ = project(points.reshape(-1, 1, 3), cv2.Rodrigues(state.R)[0], state.t.reshape(3, 1), state.K_orig,
                        state.dist)
        for i, p, v in zip(posed, px.reshape(len(posed), -1, 2), visible):
            out[i] = p, v
        return out

    def tracklet_pixels(self, cam_id: str, svid: str, sync_table, frames: list[int],
                        cache: dict | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """:meth:`pixels` at each of *frames*: (has a pose (F,), pixels (F, N, 2), visible (F, N)).
        Frames without a pose are not visible. *cache* keeps predictions between calls."""
        cache = {} if cache is None else cache
        n = len(self.names)
        ok, px, visible = np.zeros(len(frames), bool), np.zeros((len(frames), n, 2)), np.zeros((len(frames), n), bool)
        new = {}                                    # frame -> time, of the predictions still to be made
        for frame in frames:
            if (cam_id, frame) not in cache:
                t = sync_table.frame_to_global_time(frame, svid)
                if t is None:
                    cache[cam_id, frame] = None
                else:
                    new[frame] = t
        cache.update(zip(((cam_id, f) for f in new), self.pixels_many(list(new.values()), cam_id)))
        for i, frame in enumerate(frames):
            if cache[cam_id, frame] is not None:
                ok[i] = True
                px[i], visible[i] = cache[cam_id, frame]
        return ok, px, visible


@dataclass
class TrackletScore:
    cam_id: str
    tracklet_id: int
    first_frame: int
    last_frame: int
    cost: np.ndarray                     # median pixel distance per slot, inf if not visible / no pose
    slot: int | None = None              # index of the assigned slot
    margin: float = 0.0                  # extra cost of the next best slot
    support: str = "alone"               # see check_consistency
    confidence: str = "none"
    check_reason: str | None = None      # why an assigned tracklet is not ``high``; see check_consistency
    switch: tuple[int, int, int] | None = None   # (first frame, last frame, slot index); see find_switches
    gap: Gap | None = None               # a short gap the dot may have changed at; see find_switches
    frames: dict = field(default_factory=dict, repr=False)

    def switch_columns(self, names: list[str]) -> tuple[int | None, int | None, str | None]:
        """(first frame, last frame, slot name) of the suspect stretch for storing: the stretch sitting on
        another slot, else the gap of a ``gap_switch`` (no slot)."""
        if self.switch is not None:
            return self.switch[0], self.switch[1], names[self.switch[2]]
        return (self.gap.first_missing, self.gap.last_missing, None) if self.gap else (None, None, None)


def score_tracklets(
    tracklets: Tracklets, cam_id: str, svid: str, predictor: Predictor, sync_table, n_samples: int = 12,
) -> list[TrackletScore]:
    """The cost of every slot for every tracklet of one camera."""
    out = []
    n_slots = len(predictor.names)
    for tracklet_id, frames in tracklets.items():
        order = sorted(frames)
        sample = order[:: max(1, len(order) // n_samples)]
        ok, px, visible = predictor.tracklet_pixels(cam_id, svid, sync_table, sample)
        seen = int(ok.sum())
        distance = np.linalg.norm(px - np.array([frames[f] for f in sample])[:, None], axis=2)
        count = visible.sum(axis=0)
        enough = (count > 0) & (count >= MIN_VISIBLE_FRACTION * seen)
        cost = np.full(n_slots, np.inf)
        if enough.any():
            # np.nanmedian of the visible distances per slot, without its per-slot overhead
            ranked = np.sort(np.where(visible, distance, np.nan)[:, enough], axis=0)         # NaN last
            n = (~np.isnan(ranked)).sum(axis=0)
            cols = np.arange(ranked.shape[1])
            cost[enough] = (ranked[(n - 1) // 2, cols] + ranked[n // 2, cols]) / 2
        out.append(TrackletScore(cam_id, tracklet_id, order[0], order[-1], cost, frames=frames))
    return out


def assign(scores: list[TrackletScore], max_cost: float | np.ndarray = MAX_COST_PX,
           sure_px: float | np.ndarray = PERSON_LIMITS.sure_px,
           held: dict[tuple[str, int], list[tuple[int, int]]] | None = None) -> None:
    """Give tracklets slots, a slot being taken by one tracklet at a time in a camera; sets
    ``slot`` and ``margin`` (the next best slot's extra cost).

    Tracklets within *sure_px* of their nearest slot come first, and among equals the longer
    one: a short tracklet holding a slot must not push a long one overlapping it onto a
    second-best slot. All of them are first offered their nearest slot; only then do the ones
    that found it taken fall back to their next best, so that no fallback takes the nearest
    slot of a tracklet still waiting. *held* are (first, last) frame spans in which a
    (camera, slot index) is already taken, by something that is not in *scores*. *max_cost* and
    *sure_px* are one distance for all slots, or one per slot where subjects differ.
    """
    taken: dict[tuple[str, int], list[tuple[int, int]]] = {k: list(v) for k, v in (held or {}).items()}
    def doubtful(s: TrackletScore) -> bool:
        return _best_two(s.cost)[0] > _of_slot(sure_px, int(np.argmin(s.cost)))

    ranked = sorted(scores, key=lambda s: (doubtful(s), s.first_frame - s.last_frame, _best_two(s.cost)[0]))
    for score in ranked:
        score.slot, score.margin = None, 0.0
    for nearest_only in (True, False):
        for score in ranked:
            if score.slot is not None:
                continue
            candidates = np.argsort(score.cost)
            for position, slot in enumerate(candidates[:1] if nearest_only else candidates):
                if not np.isfinite(score.cost[slot]):
                    break
                if score.cost[slot] > _of_slot(max_cost, slot):
                    continue
                spans = taken.setdefault((score.cam_id, int(slot)), [])
                if any(a <= score.last_frame and score.first_frame <= b for a, b in spans):
                    continue
                spans.append((score.first_frame, score.last_frame))
                score.slot = int(slot)
                rest = [c for c in score.cost[candidates[position + 1:]] if np.isfinite(c)]
                score.margin = float(min(rest) - score.cost[slot]) if rest else 99.0
                break


def _of_slot(distance, slot: int) -> float:
    """The distance that holds for *slot*, of one for all slots or one per slot."""
    return float(distance if np.ndim(distance) == 0 else distance[slot])


def find_switches(scores: list[TrackletScore], predictor: Predictor, svid_by_cam: dict, sync_table,
                  limits: Limits | list[Limits] = PERSON_LIMITS) -> None:
    """Set ``switch`` of the assigned tracklets: the longest stretch of at least SWITCH_FRAMES
    consecutive frames in which one other visible slot is clearly nearer than the assigned one.

    The tracklet linker sometimes follows one dot and goes on along its neighbour; the median
    distance over such a tracklet can be a few pixels, so it has to be looked for frame by frame.
    ``gap`` is set to the short gap where the tracklet jumps (:func:`posetrak.markers.gaps.find_gap_switch`),
    the change of dot the slots cannot show when the dots are not near any slot.
    """
    predicted: dict[tuple[str, int], tuple | None] = {}
    for score in scores:
        score.switch, score.gap = None, None
        if score.slot is None:
            continue
        score.gap = find_gap_switch(score.frames)
        order = sorted(score.frames)
        _, px, visible = predictor.tracklet_pixels(
            score.cam_id, svid_by_cam[score.cam_id], sync_table, order, predicted)
        distance = np.where(visible, np.linalg.norm(px - np.array([score.frames[f] for f in order])[:, None], axis=2),
                            np.inf)
        best = distance.argmin(axis=1)
        mine = limits if isinstance(limits, Limits) else limits[score.slot]       # of the assigned slot
        nearest, own = distance[np.arange(len(order)), best], distance[:, score.slot]
        with np.errstate(invalid="ignore"):          # neither the slot nor any other visible: inf - inf
            nearer = np.where((best != score.slot) & (nearest < mine.switch_distance_px)
                              & (own - nearest > mine.switch_margin_px), best, -1)
        longest = 0
        edges = np.flatnonzero(np.diff(nearer)) + 1
        for a, b in zip(np.r_[0, edges], np.r_[edges, len(order)]):
            if nearer[a] >= 0 and b - a >= SWITCH_FRAMES and b - a > longest:
                longest, score.switch = b - a, (order[a], order[b - 1], int(nearer[a]))


def _best_two(cost: np.ndarray) -> tuple[float, float]:
    finite = np.sort(cost[np.isfinite(cost)])
    if len(finite) == 0:
        return float("inf"), float("inf")
    return float(finite[0]), float(finite[1]) if len(finite) > 1 else float("inf")


# --- refitting the bone poses from confident assignments ----------------------------------

ROTATION_PRIOR_RAD = 0.1      # how far a window's correction of a bone's pose is expected to be
TRANSLATION_PRIOR_M = 0.04
MIN_OBSERVATIONS = 12
MIN_TRACKLETS = 2


def _correction(x: np.ndarray) -> np.ndarray:
    delta = np.eye(4)
    delta[:3, :3] = cv2.Rodrigues(x[:3])[0]
    delta[:3, 3] = x[3:]
    return delta


def refit_bones(
    scores: list[TrackletScore], predictor: Predictor, svid_by_cam: dict, sync_table, *,
    max_cost: float = 45.0, min_margin: float = 10.0, per_tracklet: int = 8,
) -> dict:
    """Refit each bone's pose in each window from the tracklets assigned with confidence.

    A bone's correction is a small rigid transform in its own frame, chosen to bring the
    confidently assigned dots of its slots onto their predictions in all cameras (robust
    loss, pulled towards no correction). It replaces ``predictor.corrections`` and its
    summary is returned: per (joint, window), observations, tracklets and the median
    residual in pixels before and after.
    """
    groups: dict[tuple[str, int], list] = defaultdict(list)
    for score in scores:
        if score.slot is None or score.cost[score.slot] > max_cost or score.margin < min_margin:
            continue
        slot = predictor.placements[score.slot]
        order = sorted(score.frames)
        for frame in order[:: max(1, len(order) // per_tracklet)]:
            t = sync_table.frame_to_global_time(frame, svid_by_cam[score.cam_id])
            if t is not None:
                groups[(slot.joint, predictor.window(t))].append(
                    (score.cam_id, score.tracklet_id, t, np.array(score.frames[frame]), slot.offset))
    corrections, summary = {}, {}
    for (joint, window), items in groups.items():
        if len(items) < MIN_OBSERVATIONS or len({(c, t) for c, t, *_ in items}) < MIN_TRACKLETS:
            continue
        frames = [predictor.pose.joint_frames(t) for _, _, t, _, _ in items]
        keep = [i for i, f in enumerate(frames) if f is not None]
        items, frames = [items[i] for i in keep], [frames[i] for i in keep]
        base = [f[joint] for f in frames]
        offsets = np.array([np.append(o, 1.0) for *_, o in items])
        pixels = np.array([px for *_, px, _ in items])
        cams = [c for c, *_ in items]

        def residual(x, apply=True):
            delta = _correction(x) if apply else np.eye(4)
            world = np.array([(b @ delta @ o)[:3] for b, o in zip(base, offsets)])
            out = np.zeros((len(items), 2))
            for cam in set(cams):
                rows = [i for i, c in enumerate(cams) if c == cam]
                state = predictor.states[cam]
                project = cv2.fisheye.projectPoints if state.fisheye else cv2.projectPoints
                px, _ = project(world[rows].reshape(-1, 1, 3), cv2.Rodrigues(state.R)[0], state.t.reshape(3, 1),
                                state.K_orig, state.dist)
                out[rows] = px.reshape(-1, 2) - pixels[rows]
            return out.ravel()

        def objective(x):
            return np.concatenate([residual(x), x[:3] / ROTATION_PRIOR_RAD * 10.0, x[3:] / TRANSLATION_PRIOR_M * 10.0])

        fit = least_squares(objective, np.zeros(6), loss="soft_l1", f_scale=15.0)
        corrections[(joint, window)] = _correction(fit.x)
        before = np.median(np.hypot(*residual(np.zeros(6), False).reshape(-1, 2).T))
        after = np.median(np.hypot(*residual(fit.x).reshape(-1, 2).T))
        summary[(joint, window)] = (len(items), len({(c, t) for c, t, *_ in items}), float(before), float(after))
    predictor.corrections = corrections
    return summary


# --- cross-camera consistency and confidence ----------------------------------------------

AGREE_PX = 8.0             # two cameras' dots of one marker reproject this close to their triangulation
CONFLICT_PX = 25.0         # ... and this far means they are not the same physical dot
MIN_COMMON_SAMPLES = 4
MAX_SKEW_S = 0.012        # frames of two cameras this close in time show the same moment
CONFIDENT_MARGIN_PX = 10.0


def check_consistency(scores: list[TrackletScore], predictor: Predictor, svid_by_cam: dict, sync_table,
                      sure_px: float | np.ndarray = PERSON_LIMITS.sure_px, pair_cache: dict | None = None) -> None:
    """Set ``support`` (``corroborated``, ``conflict`` or ``alone``), ``confidence`` and ``check_reason``
    of the assigned tracklets; call :func:`find_switches` first. *pair_cache* keeps the comparisons
    of tracklet pairs between calls; they do not depend on the placements.

    Tracklets given the same slot in two cameras while overlapping in time are the same
    physical dot: their rays must meet. They are *corroborated* when they do and in
    *conflict* when they do not (one of them is the wrong slot, or clutter). A tracklet with
    no partner is *alone*.

    A tracklet is ``high``, with no ``check_reason``, when none of these holds; the first that
    does is the reason:

    * ``may_switch``: part of it sits on another slot;
    * ``gap_switch``: the dot jumps across a short gap by more than the motion explains;
    * ``conflict``: another camera's tracklet of the slot does not meet it;
    * ``slot_taken``: a nearer slot was held by another tracklet;
    * ``far``: it is more than *sure_px* from its slot. Corroboration does not lift this:
      two cameras given the same wrong slot corroborate each other;
    * ``small_margin``: the next slot is nearly as near and no other camera corroborates,
      or it is nearer than half the margin whatever other cameras say.

    The others are ``review``, except a ``far`` or ``small_margin`` one with at least half the
    margin, which is ``medium``.
    """
    by_slot: dict[int, list[TrackletScore]] = defaultdict(list)
    for score in scores:
        score.support = "alone"
        if score.slot is not None:
            by_slot[score.slot].append(score)
    for members in by_slot.values():
        for i, a in enumerate(members):
            for b in members[i + 1:]:
                if a.cam_id == b.cam_id:
                    continue
                verdict = pair_verdict(pair_error(a, b, predictor, svid_by_cam, sync_table, pair_cache))
                if verdict is None:
                    continue
                for x in (a, b):
                    if verdict == "conflict" or x.support == "alone":
                        x.support = verdict
    for score in scores:
        if score.slot is None:
            score.confidence, score.check_reason = "none", None
            continue
        cost = score.cost[score.slot]
        tight = score.margin < 0.5 * CONFIDENT_MARGIN_PX
        reasons = (("may_switch", score.switch is not None),
                   ("gap_switch", score.gap is not None),
                   ("conflict", score.support == "conflict"),
                   ("slot_taken", cost > _best_two(score.cost)[0]),
                   ("far", cost > _of_slot(sure_px, score.slot)),
                   ("small_margin", tight or (score.margin < CONFIDENT_MARGIN_PX and score.support != "corroborated")))
        score.check_reason = next((name for name, holds in reasons if holds), None)
        if score.check_reason is None:
            score.confidence = "high"
        elif score.check_reason in ("far", "small_margin") and not tight:
            score.confidence = "medium"
        else:
            score.confidence = "review"


def pair_verdict(error: float | None) -> str | None:
    """corroborated / conflict from a :func:`pair_error`, None where it does not tell."""
    if error is None:
        return None
    return "corroborated" if error <= AGREE_PX else "conflict" if error >= CONFLICT_PX else None


def pair_error(a: TrackletScore, b: TrackletScore, predictor: Predictor, svid_by_cam: dict, sync_table,
               cache: dict | None = None) -> float | None:
    """How far two cameras' dots reproject from their triangulation, the median in pixels over the
    moments both tracklets are alive in; None without enough common time."""
    if cache is None:
        return _pair_error(a, b, predictor, svid_by_cam, sync_table)
    key = tuple((x.cam_id, x.tracklet_id, x.first_frame, x.last_frame, len(x.frames)) for x in (a, b))
    if key not in cache:
        cache[key] = _pair_error(a, b, predictor, svid_by_cam, sync_table)
    return cache[key]


def _pair_error(a: TrackletScore, b: TrackletScore, predictor: Predictor, svid_by_cam: dict, sync_table) -> float | None:
    ends = [sync_table.frame_to_global_time(f, svid_by_cam[x.cam_id]) for x in (a, b) for f in (min(x.frames), max(x.frames))]
    if None not in ends and (ends[3] < ends[0] - MAX_SKEW_S or ends[2] > ends[1] + MAX_SKEW_S):
        return None                       # never alive at one moment
    stamped = [(t, f) for f in sorted(a.frames) if (t := sync_table.frame_to_global_time(f, svid_by_cam[a.cam_id])) is not None]
    if not stamped:
        return None
    times_a = np.array([t for t, _ in stamped])
    pairs = []                            # (frame of a, frame of b) of the moments both have
    for frame_b in sorted(b.frames)[::3]:
        t = sync_table.frame_to_global_time(frame_b, svid_by_cam[b.cam_id])
        if t is None:
            continue
        k = int(np.argmin(np.abs(times_a - t)))
        if abs(times_a[k] - t) <= MAX_SKEW_S:
            pairs.append((stamped[k][1], frame_b))
    if len(pairs) < MIN_COMMON_SAMPLES:
        return None
    # as bones.triangulate, all moments at once
    states = [predictor.states[a.cam_id], predictor.states[b.cam_id]]
    if a.cam_id == b.cam_id:
        return None
    dots = [np.array([a.frames[f] for f, _ in pairs]), np.array([b.frames[f] for _, f in pairs])]
    points = np.stack([_undistort_pts(d, s) for d, s in zip(dots, states)], axis=1)
    projections = np.broadcast_to(np.array([_proj_matrix(s) for s in states]), (len(pairs), 2, 3, 4))
    X = triangulate_many(points, projections)
    found = np.isfinite(X).all(axis=1)
    if found.sum() < MIN_COMMON_SAMPLES:
        return None
    errors = np.zeros(int(found.sum()))
    for state, d in zip(states, dots):
        project = cv2.fisheye.projectPoints if state.fisheye else cv2.projectPoints
        px, _ = project(X[found].reshape(-1, 1, 3), cv2.Rodrigues(state.R)[0], state.t.reshape(3, 1),
                        state.K_orig, state.dist)
        errors = np.maximum(errors, np.linalg.norm(px.reshape(-1, 2) - d[found], axis=1))
    return float(np.median(errors))
