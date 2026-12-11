# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""fit.py — marker places refitted from the decisions of a dot review, and what follows from them.

From a saved set of placements and the human decisions made so far, one :meth:`Refitter.run`
gives:

* **placements**: each slot with labelled dots is placed at the median of those dots, triangulated,
  in its bone's frame; with fewer than :data:`MIN_TRIANGULATED` two-camera samples, at the least
  squares offset on the camera rays, held to the earlier place with the weight of a few samples.
  A normal is dropped where more than :data:`MAX_BEHIND` of the labelled sightings lie behind it:
  it would hide the slot from cameras that evidently see it. Slots without labelled dots, locked
  slots and slots with too little data keep the saved row;
* **proposals** for what nobody has decided, assigned and tagged as a proposal pass does
  (autolabel.py), with the slots of the decided dots already taken;
* **groups** of the tracklets without a slot (unassigned.py);
* **flags** on decisions that disagree with the geometry. Nothing is changed by them. A person can
  dismiss one; whether a dismissal still holds for a later flag is :func:`still_dismissed`.

Only decisions made on a tracklet (``one``, ``carried`` or from before the method was recorded)
feed the fit, never bulk acceptances, proposals or anything else a program produced. Frames inside
a score range feed nothing, and a tracklet reaching into one keeps the proposal it is given.
Labels are not copied between cameras: two cameras agreeing in 3D is too weak a test, and the refit
reaches the other cameras through their proposals.

The result follows from the saved set, the decisions and the ranges alone. The pose run is not
recalculated: markers move on a given skeleton motion.

A *clock* is a :class:`posetrak.markers.ranges.RunClock`. This module has no user interface and no
thread; a :class:`Refitter` keeps caches and is to be used by one thread at a time.
"""
from __future__ import annotations

import math
import time
from collections import defaultdict
from dataclasses import dataclass, replace
from types import SimpleNamespace

import cv2
import numpy as np
import yaml

from app.setup.extrinsics_solver import _proj_matrix, _undistort_pts
from posetrak.markers.autolabel import (
    PERSON_LIMITS, RIGID_LIMITS, VISIBLE_COSINE, Limits, Predictor, SlotPlacement, TrackletScore, assign,
    check_consistency, find_switches, pair_error, pair_verdict, score_tracklets,
)
from posetrak.markers.bones import TIME_BUCKETS_PER_SECOND, BodyPose, triangulate_many
from posetrak.markers.calibrate import nominal_placement, slots_of
from posetrak.markers.catalog import catalog_dir, load_marker_module
from posetrak.markers.placements import Row, rows_of_markers
from posetrak.markers.ranges import Range
from posetrak.markers.reference import rest_bones
from posetrak.markers.refit import refit_offset, sample_frames
from posetrak.markers.review import SECTION_SLOTS, Edit, Proposal, tracklet_segments
from posetrak.markers.unassigned import Groups, group

MIN_TRIANGULATED = 30       # two-camera samples for the median; below, the camera rays are fitted
RAY_SAMPLES = 40            # frames of one decided tracklet used in a ray fit
RAY_PRIOR_WEIGHT = 1000.0   # the earlier place counts like about ten ray observations
MAX_BEHIND = 0.10           # share of labelled sightings behind a normal above which it is dropped
MAX_COST_PX = 120.0         # the furthest a tracklet may be from a slot it is proposed as
TWICE_FRAMES = 3            # common frames at which two dots of a camera on one slot are flagged
LOO_SAMPLES = 120           # frames of a decided tracklet measured against its slot without it
FAR_RATIO = 2.5             # a decided dot is flagged when its own slot is this much further than another
FITS_KEPT = 8               # sets of labelled dots per slot whose fit is kept: all of them, and each fold's

Key = tuple[str, int]       # (camera instance id, tracklet id)


@dataclass(frozen=True)
class Placed:
    """One slot of the refitted set."""

    placement: SlotPlacement
    method: str             # saved | median | rays | locked
    samples: int = 0        # triangulated two-camera samples (median) or ray observations kept (rays)
    tracklets: int = 0      # decided tracklets with dots of the slot
    cameras: int = 0
    normal_dropped: bool = False
    disagreement_m: float | None = None     # of a locked slot: how far the dots would put it from its row


@dataclass(frozen=True)
class Flag:
    """A decision that disagrees with the geometry, on one decided stretch of a tracklet."""

    camera_id: str
    tracklet_id: int
    first_frame: int
    last_frame: int
    slot: str
    reasons: tuple[tuple[str, str], ...]     # (twice | rays | far | switch, evidence)
    # What the reasons say, without measured amounts: (twice | rays, "camera#tracklet" of the other
    # dot), (far, the nearer slot), (switch, the nearer slot, first frame, last frame).
    about: tuple[tuple, ...] = ()

    @property
    def id(self) -> tuple:
        """Stays the same as long as the decision does, so that a dismissal holds."""
        return self.camera_id, self.tracklet_id, self.first_frame, self.slot


def still_dismissed(flag: Flag, dismissals) -> bool:
    """Whether *flag* says nothing materially new beyond what was dismissed on its decision.

    *dismissals* are objects with ``flag_id`` and ``about``; those of the flag's decision count
    together. The flag stays dismissed while each thing it says has been said by one of them: the
    same kind of reason naming the same other dot or slot, a switch moreover on overlapping frames.
    Distances, frame counts and the bounds of a switch that moved but still overlaps are not
    material, nor is a reason that went away. A new kind of reason, another dot or another slot is.
    """
    seen = [a for d in dismissals if d.flag_id == flag.id for a in d.about]
    return bool(seen) and all(
        any(tuple(a[:2]) == tuple(b[:2]) and (a[0] != "switch" or (a[2] <= b[3] and b[2] <= a[3])) for b in seen)
        for a in flag.about)


@dataclass
class Result:
    placements: dict[str, Placed]
    proposals: dict[Key, Proposal]           # of the tracklets with undecided frames outside score ranges
    flags: list[Flag]
    inputs: list[tuple[str, int, int, int, str]]     # (camera, tracklet, first, last, slot) the fit used
    seconds: float = 0.0
    groups: Groups | None = None             # of the tracklets without a slot


class _Sync:
    """A sync table remembering its answers: an exact time map costs tens of microseconds a frame, and
    comparing tracklet pairs asks for the same frames thousands of times."""

    def __init__(self, sync) -> None:
        self._sync, self._known = sync, {}

    def frame_to_global_time(self, frame: int, svid: str):
        try:
            return self._known[svid, frame]
        except KeyError:
            t = self._known[svid, frame] = self._sync.frame_to_global_time(frame, svid)
            return t


@dataclass(frozen=True)
class _Unit:
    key: Key
    first: int
    last: int
    slot: str


class _Table(Predictor):
    """The slots' places at every frame of the listed tracklets, computed once; moving a slot
    recomputes its column only."""

    def __init__(self, pose: BodyPose, states: dict, names: list[str], sync, svid_by_cam: dict,
                 frames: dict[str, set[int]]) -> None:
        super().__init__(pose, [SlotPlacement(n, "", np.zeros(3), None) for n in names], states)
        self._rows: dict[str, dict[float, int]] = {}
        self._frame_rows: dict[str, dict[int, int]] = {}
        self._transforms: dict[str, list[dict]] = {}
        self._joint_arrays: dict[tuple[str, str], np.ndarray] = {}
        self._px, self._visible = {}, {}
        self._column: list[tuple | None] = [None] * len(names)
        for cam, used in frames.items():
            rows, at, found = {}, {}, []
            for frame in sorted(used):
                t = sync.frame_to_global_time(frame, svid_by_cam[cam])
                joints = None if t is None else pose.joint_frames(t)
                if joints is not None:
                    rows[t] = at[frame] = len(found)
                    found.append(joints)
            self._rows[cam], self._frame_rows[cam], self._transforms[cam] = rows, at, found
            self._px[cam] = np.zeros((len(found), len(names), 2))
            self._visible[cam] = np.zeros((len(found), len(names)), bool)

    def _joint(self, cam: str, joint: str) -> np.ndarray:
        if (cam, joint) not in self._joint_arrays:
            self._joint_arrays[cam, joint] = np.array([f[joint] for f in self._transforms[cam]]).reshape(-1, 4, 4)
        return self._joint_arrays[cam, joint]

    def project(self, cam: str, points: np.ndarray) -> np.ndarray:
        """Distorted pixels of world points (n, 3)."""
        if not len(points):
            return np.zeros((0, 2))
        s = self.states[cam]
        project = cv2.fisheye.projectPoints if s.fisheye else cv2.projectPoints
        px, _ = project(points.reshape(-1, 1, 3), cv2.Rodrigues(s.R)[0], s.t.reshape(3, 1), s.K_orig, s.dist)
        return px.reshape(-1, 2)

    def column(self, cam: str, placement: SlotPlacement, rows=slice(None)) -> tuple[np.ndarray, np.ndarray]:
        """(pixels, visible) of a slot placed so, at the camera's table *rows*."""
        F = self._joint(cam, placement.joint)[rows]
        points = F[:, :3, :3] @ placement.offset + F[:, :3, 3]
        visible = np.isfinite(points).all(axis=1)
        if placement.normal is not None:
            s = self.states[cam]
            to_camera = -s.R.T @ s.t.ravel() - points
            n = F[:, :3, :3] @ placement.normal
            visible &= (n * to_camera).sum(1) / (np.linalg.norm(n, axis=1) * np.linalg.norm(to_camera, axis=1)
                                                  ) >= VISIBLE_COSINE
        return self.project(cam, points), visible

    def place(self, slots: dict[str, SlotPlacement]) -> None:
        for i, name in enumerate(self.names):
            p = slots.get(name)
            stamp = None if p is None else (p.joint, p.offset.tobytes(), None if p.normal is None else p.normal.tobytes())
            if stamp == self._column[i]:
                continue
            self._column[i] = stamp
            for cam in self._px:
                if p is None or not self._transforms[cam]:
                    self._visible[cam][:, i] = False
                else:
                    self._px[cam][:, i], self._visible[cam][:, i] = self.column(cam, p)

    def pixels(self, t: float, cam_id: str):
        row = self._rows[cam_id].get(t)
        return None if row is None else (self._px[cam_id][row], self._visible[cam_id][row])

    def rows(self, cam: str, frames: list[int]) -> np.ndarray:
        """Table rows of *frames*, -1 where the pose has no state."""
        at = self._frame_rows[cam]
        return np.array([at.get(f, -1) for f in frames], int)

    def tracklet_pixels(self, cam_id, svid, sync_table, frames, cache=None):
        rows = self.rows(cam_id, frames)
        ok = rows >= 0
        n = len(self.names)
        px, visible = np.zeros((len(rows), n, 2)), np.zeros((len(rows), n), bool)
        px[ok], visible[ok] = self._px[cam_id][rows[ok]], self._visible[cam_id][rows[ok]]
        return ok, px, visible


@dataclass
class _Samples:
    """The two-camera moments of one slot's labelled dots, in its bone's frame."""

    local: np.ndarray                          # (n, 3)
    without: dict[Key, np.ndarray]             # the samples that remain without one tracklet
    cameras: int


class Refitter:
    """See the module docstring.

    Parameters
    ----------
    tracklets:
        (camera, tracklet id) -> (the proposal on screen, {frame: (x, y) distorted pixels}).
    slots:
        slot name -> bone, in the order of the slot list.
    saved:
        The saved placements by slot name.
    priors:
        Where to expect slots that are not in *saved*, for those that are known.
    """

    def __init__(self, clock, states: dict, pose: BodyPose, tracklets: dict, slots: dict[str, str],
                 saved: dict[str, SlotPlacement], priors: dict[str, SlotPlacement] | None = None, *,
                 limits: Limits | list[Limits] | None = None, max_cost: float | np.ndarray = MAX_COST_PX,
                 locked: frozenset = frozenset()) -> None:
        self.clock, self.states, self.pose = clock, states, pose
        self.sync = _Sync(clock.sync)
        self.tracklets = {k: (p, {f: xy for f, xy in frames.items() if p.first_frame <= f <= p.last_frame})
                          for k, (p, frames) in tracklets.items() if k[0] in states}
        self.saved, self.priors, self.locked, self.max_cost = saved, priors or {}, frozenset(locked), max_cost
        self.slots = {**slots, **{n: p.joint for n, p in saved.items()}}
        self.names = list(self.slots)
        self.limits = limits or (RIGID_LIMITS if len(set(self.slots.values())) == 1 else PERSON_LIMITS)
        # of one subject, or one per slot of self.names where subjects differ
        self.sure_px = (self.limits.sure_px if isinstance(self.limits, Limits)
                        else np.array([x.sure_px for x in self.limits]))
        self._table: _Table | None = None
        # slot -> {labelled dots: (Placed, samples)}: a slot's fit follows from its labelled dots alone
        self._fits: dict[str, dict[tuple, tuple]] = defaultdict(dict)
        self._loo: dict[tuple, tuple] = {}      # (slot, tracklet, samples) -> (samples, placement without it)
        self._pairs: dict = {}
        self._undistorted: dict[Key, dict[int, np.ndarray]] = {}
        self._arrays: dict[Key, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        # what unassigned.py remembers between passes; none of it depends on the placements
        self._rigid_pairs: dict = {}
        self._tracks: dict = {}

    def _predictor(self) -> _Table:
        if self._table is None:
            used: dict[str, set[int]] = defaultdict(set)
            for (cam, _), (_, frames) in self.tracklets.items():
                used[cam].update(frames)
            self._table = _Table(self.pose, self.states, self.names, self.sync, self.clock.svid_by_cam, used)
        return self._table

    def _frames(self, key: Key) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(frame numbers ascending, their global times (NaN: none), undistorted dots) of a tracklet."""
        if key not in self._arrays:
            frames, svid = self.tracklets[key][1], self.clock.svid_by_cam[key[0]]
            order = sorted(frames)
            times = [self.sync.frame_to_global_time(f, svid) for f in order]
            xy = _undistort_pts(np.array([frames[f] for f in order], float), self.states[key[0]]) if order else \
                np.zeros((0, 2))
            self._arrays[key] = np.array(order, int), np.array(times, float), xy
        return self._arrays[key]

    def _time(self, key: Key, frame: int) -> float | None:
        order, times, _ = self._frames(key)
        i = int(order.searchsorted(frame))
        return float(times[i]) if i < len(order) and order[i] == frame and not np.isnan(times[i]) else None

    def _points(self, key: Key) -> dict[int, np.ndarray]:
        """{frame: undistorted dot} of a tracklet."""
        if key not in self._undistorted:
            order, _, xy = self._frames(key)
            self._undistorted[key] = dict(zip(order.tolist(), xy))
        return self._undistorted[key]

    # --- the fit --------------------------------------------------------------------------

    def _samples(self, units: list[tuple[Key, list[int]]], joint: str) -> _Samples:
        keys = list(dict.fromkeys(key for key, _ in units))
        cams = {cam: i for i, cam in enumerate(self.states)}
        seen = [np.zeros((0, 3), int)]              # (moment, camera, tracklet) of every labelled dot with a time
        dots = [np.zeros((0, 2))]
        for key, frames in units:
            order, times, xy = self._frames(key)
            at = order.searchsorted(frames)
            at = at[~np.isnan(times[at])]
            moment = np.rint(times[at] * TIME_BUCKETS_PER_SECOND).astype(int)
            seen.append(np.column_stack([moment, np.full(len(at), cams[key[0]]), np.full(len(at), keys.index(key))]))
            dots.append(xy[at])
        seen, dots = np.concatenate(seen), np.concatenate(dots)
        # one dot of a camera at a moment, the first one; those of a moment together, cameras as they came
        first = np.sort(np.unique(seen[:, :2], axis=0, return_index=True)[1])
        first = first[np.argsort(seen[first, 0], kind="stable")]
        seen, dots = seen[first], dots[first]
        moments, start, count = np.unique(seen[:, 0], return_index=True, return_counts=True)
        posed, frames_at = np.zeros(len(moments), bool), np.zeros((len(moments), 4, 4))
        for i in np.flatnonzero(count >= 2):
            F = self.pose.joint_frames(moments[i] / TIME_BUCKETS_PER_SECOND)
            if F is not None and joint in F and np.isfinite(F[joint]).all():
                posed[i], frames_at[i] = True, F[joint]
        projections = np.array([_proj_matrix(s) for s in self.states.values()])

        def local(rows: np.ndarray, at: np.ndarray) -> np.ndarray:
            """The points of the dots *rows* (n, cameras) in the bone's frame at moments *at*; NaN: none."""
            X = triangulate_many(dots[rows], projections[seen[rows, 1]])
            return np.einsum("nij,ni->nj", frames_at[at, :3, :3], X - frames_at[at, :3, 3])

        everyone = np.full((len(moments), 3), np.nan)
        left: dict[int, list] = defaultdict(list)       # tracklet -> (moments it is left out of, points)
        for m in np.unique(count[posed]):
            at = np.flatnonzero(posed & (count == m))
            rows = start[at, None] + np.arange(m)
            everyone[at] = local(rows, at)
            if m > 2:
                for i in range(m):
                    points = local(np.delete(rows, i, axis=1), at)
                    holder = seen[rows[:, i], 2]
                    for k in np.unique(holder):
                        left[int(k)].append((at[holder == k], points[holder == k]))
        whole = np.isfinite(everyone).all(axis=1)
        without = {}
        for k, key in enumerate(keys):
            kept = everyone.copy()
            kept[np.searchsorted(moments, seen[seen[:, 2] == k, 0])] = np.nan       # moments it holds a dot of
            for at, points in left.get(k, ()):
                kept[at] = points
            without[key] = kept[whole & np.isfinite(kept).all(axis=1)]
        return _Samples(everyone[whole], without, len({k[0] for k, _ in units}))

    def _observations(self, units: list[tuple[Key, list[int]]]) -> list[tuple[float, str, tuple]]:
        return [(t, key[0], self.tracklets[key][1][f]) for key, frames in units
                for f in sample_frames(frames, RAY_SAMPLES) if (t := self._time(key, f)) is not None]

    def _prior(self, slot: str) -> tuple[SlotPlacement, float]:
        known = self.saved.get(slot) or self.priors.get(slot)
        if known is not None:
            return known, RAY_PRIOR_WEIGHT
        return SlotPlacement(slot, self.slots[slot], np.zeros(3), None), 1.0

    def _offset(self, slot: str, local: np.ndarray, units) -> tuple[np.ndarray, str, int] | None:
        if len(local) >= MIN_TRIANGULATED:
            return np.median(local, axis=0), "median", len(local)
        prior, weight = self._prior(slot)
        found = refit_offset(self._observations(units), self.pose, prior.joint, self.states, prior.offset, weight)
        return None if found is None else (found.offset, "rays", found.n)

    def _behind(self, placement: SlotPlacement, units) -> float:
        centres = {cam: -s.R.T @ s.t.ravel() for cam, s in self.states.items()}
        joints, from_ = [], []
        for t, cam, _ in self._observations(units):
            F = self.pose.joint_frames(t)
            if F is None or not np.isfinite(F[placement.joint]).all():
                continue
            joints.append(F[placement.joint])
            from_.append(centres[cam])
        if not joints:
            return 0.0
        J = np.array(joints)
        n = J[:, :3, :3] @ placement.normal
        to_camera = np.array(from_) - (J[:, :3, :3] @ placement.offset + J[:, :3, 3])
        cosines = (n * to_camera).sum(1) / np.linalg.norm(n, axis=1) / np.linalg.norm(to_camera, axis=1)
        return float(np.mean(cosines < VISIBLE_COSINE))

    def _fit_slot(self, slot: str, units: list[tuple[Key, list[int]]]) -> tuple[Placed | None, _Samples]:
        stamp = tuple((key, np.asarray(frames).tobytes()) for key, frames in units)
        kept = self._fits[slot]
        found = kept.pop(stamp, None)
        if found is None:
            prior, _ = self._prior(slot)
            samples = self._samples(units, prior.joint)
            counts = dict(tracklets=len({k for k, _ in units}), cameras=samples.cameras)
            saved = self.saved.get(slot)
            if slot in self.locked and saved is not None:
                new = self._offset(slot, samples.local, units)
                apart = None if new is None else float(np.linalg.norm(new[0] - saved.offset))
                placed = Placed(saved, "locked", disagreement_m=apart, **counts)
            elif (new := self._offset(slot, samples.local, units)) is None:
                placed = None if saved is None else Placed(saved, "saved", **counts)
            else:
                offset, method, n = new
                placement = SlotPlacement(slot, prior.joint, offset, prior.normal)
                dropped = prior.normal is not None and self._behind(placement, units) > MAX_BEHIND
                if dropped:
                    placement = replace(placement, normal=None)
                placed = Placed(placement, method, n, normal_dropped=dropped, **counts)
            found = placed, samples
            while len(kept) >= FITS_KEPT:
                dropped = kept.pop(next(iter(kept)))[1]
                self._loo = {k: v for k, v in self._loo.items() if v[0] is not dropped}
        kept[stamp] = found                             # newest last
        return found

    def _decided(self, edits: dict[Key, list[Edit]], score: list[Range]):
        """The decided stretches: ({key: [unit]}, {key: frames nobody has decided about},
        slot -> [(key, frames)] that feed its fit)."""
        units: dict[Key, list[_Unit]] = defaultdict(list)
        undecided: dict[Key, list[int]] = {}
        feeding: dict[str, list] = defaultdict(list)
        for key, (proposal, frames) in self.tracklets.items():
            own = edits.get(key, [])
            if not own:
                undecided[key] = sorted(frames)
                continue
            decided = set()
            for first, last, slot, origin in tracklet_segments(proposal.first_frame, proposal.last_frame, None, own):
                if origin != "edit":
                    continue
                inside = sorted(f for f in frames if first <= f <= last)
                decided.update(inside)
                if slot not in self.slots:           # clutter, another subject's marker, or an unknown slot
                    continue
                units[key].append(_Unit(key, first, last, slot))
                latest = next(e for e in reversed(own) if e.kind == "assign" and e.covers(first))
                if latest.method == "bulk":
                    continue
                learn = self._outside(score, key, inside) if score else inside
                if learn:
                    feeding[slot].append((key, learn))
            undecided[key] = sorted(f for f in frames if f not in decided)
        return units, undecided, feeding

    def _in(self, ranges: list[Range], key: Key, frames: list[int]) -> np.ndarray:
        """Whether each of *frames* of a tracklet lies in one of *ranges*."""
        order, times, _ = self._frames(key)
        t = times[order.searchsorted(frames)]
        inside = np.zeros(len(t), bool)
        for r in ranges:
            inside |= (t >= r.time_start_s) & (t < r.time_end_s)
        return inside

    def _outside(self, ranges: list[Range], key: Key, frames: list[int]) -> list[int]:
        return [f for f, held in zip(frames, self._in(ranges, key, frames)) if not held]

    def _frozen(self, ranges: list[Range]) -> set[Key]:
        """The tracklets reaching into a score range."""
        score = [r for r in ranges if r.role == "score"]
        return {key for key, (p, _) in self.tracklets.items()
                if any(r.meets(self.clock.time_of(key[0], p.first_frame), self.clock.time_of(key[0], p.last_frame + 1))
                       for r in score)}

    def fit(self, edits: dict[Key, list[Edit]], ranges: list[Range] = (), progress=None):
        """The placements that follow from the decisions: ({slot: Placed}, decided stretches,
        undecided frames, {slot: (fit inputs, samples)})."""
        score = [r for r in ranges if r.role == "score"]
        units, undecided, feeding = self._decided(edits, score)
        placements = {n: Placed(p, "locked" if n in self.locked else "saved") for n, p in self.saved.items()}
        fitted = {}
        for done, (slot, used) in enumerate(feeding.items()):
            if progress is not None:
                progress(done, len(feeding))
            placed, samples = self._fit_slot(slot, used)
            fitted[slot] = used, samples
            if placed is not None:
                placements[slot] = placed
        return placements, units, undecided, fitted

    def groups(self, edits: dict[Key, list[Edit]], ranges: list[Range] = (),
               shown: dict[Key, Proposal] | None = None) -> Groups:
        """The groups of the tracklets without a slot, among the proposals *shown* (by default
        those the refit started with), leaving the proposals as they are."""
        placements = self.fit(edits, ranges)[0]
        return group(self, shown or {}, edits, {n: p.placement for n, p in placements.items()})

    # --- proposals and flags --------------------------------------------------------------

    def run(self, edits: dict[Key, list[Edit]], ranges: list[Range] = (), *, flags: bool = True,
            shown: dict[Key, Proposal] | None = None) -> Result:
        """Refit from *edits* (those of the review by (camera, tracklet id), oldest first) and
        recompute the proposals of what is undecided. *shown* are the stored proposals as the review
        shows them now, where the ranges have changed which those are."""
        started = time.perf_counter()
        placements, units, undecided, fitted = self.fit(edits, ranges)
        table = self._predictor()
        table.place({n: p.placement for n, p in placements.items()})
        sync, svids = self.sync, self.clock.svid_by_cam
        index = {n: i for i, n in enumerate(self.names)}
        frozen = self._frozen(ranges)
        score = [r for r in ranges if r.role == "score"]

        by_cam: dict[str, dict[int, dict]] = defaultdict(dict)
        for key, frames in undecided.items():
            if frames and key not in frozen:
                by_cam[key[0]][key[1]] = {f: self.tracklets[key][1][f] for f in frames}
        held: dict[tuple[str, int], list] = defaultdict(list)
        decided: list[tuple[_Unit, TrackletScore]] = []
        for key, found in units.items():
            for u in found:
                held[key[0], index[u.slot]].append((u.first, u.last))
                inside = [f for f in self.tracklets[key][1] if u.first <= f <= u.last]
                if score:
                    inside = self._outside(score, key, inside)
                frames = {f: self.tracklets[key][1][f] for f in inside}
                if frames:
                    s = score_tracklets({key[1]: frames}, key[0], svids[key[0]], table, sync)[0]
                    s.slot = index[u.slot]
                    decided.append((u, s))
        for key in frozen:                       # what is shown there stays, and keeps its slot
            p = (shown or {}).get(key) or self.tracklets[key][0]
            if p.slot in index:
                held[key[0], index[p.slot]].append((p.first_frame, p.last_frame))

        scores: list[TrackletScore] = []
        for cam, mine in by_cam.items():
            found = score_tracklets(mine, cam, svids[cam], table, sync)
            nearest = {}
            for s in found:
                forbidden = [index[e.slot] for e in edits.get((cam, s.tracklet_id), ())
                             if e.kind == "forbid" and e.slot in index
                             and (e.first_frame is None or (e.first_frame <= s.last_frame
                                                             and (e.last_frame or e.first_frame) >= s.first_frame))]
                if forbidden:
                    s.cost[forbidden] = np.inf
                nearest[s.tracklet_id] = s
            assign(found, max_cost=self.max_cost, sure_px=self.sure_px, held=held)
            scores += found
        find_switches(scores, table, svids, sync, self.limits)
        if flags:
            find_switches([s for _, s in decided], table, svids, sync, self.limits)
        switched = [s.switch for _, s in decided]
        check_consistency(scores + [s for _, s in decided], table, svids, sync, sure_px=self.sure_px,
                          pair_cache=self._pairs)
        proposals = {}
        for s in scores:
            key = s.cam_id, s.tracklet_id
            p = self.tracklets[key][0]
            finite = s.cost[np.isfinite(s.cost)]
            cost = s.cost[s.slot] if s.slot is not None else finite.min() if len(finite) else 1e9
            proposals[key] = Proposal(
                *key, p.first_frame, p.last_frame, None if s.slot is None else self.names[s.slot], float(cost),
                float(s.margin), s.support, s.confidence, s.check_reason,
                *s.switch_columns(self.names))
        found_flags = self._flags(decided, switched, fitted, table) if flags else []
        groups = group(self, {**(shown or {}), **proposals}, edits, {n: p.placement for n, p in placements.items()})
        return Result(placements, proposals, found_flags, inputs_of(fitted), time.perf_counter() - started, groups)

    def _flags(self, decided, switched, fitted, table: _Table) -> list[Flag]:
        sync, svids = self.sync, self.clock.svid_by_cam
        reasons: dict[int, list[tuple[str, str]]] = defaultdict(list)
        about: dict[int, list[tuple]] = defaultdict(list)
        by_slot: dict[str, list[int]] = defaultdict(list)
        for i, (u, _) in enumerate(decided):
            by_slot[u.slot].append(i)

        def name(i: int) -> str:
            u, s = decided[i]
            t0, t1 = self._time(u.key, s.first_frame), self._time(u.key, s.last_frame)
            return f"{self.clock.labels.get(u.key[0], u.key[0])} #{u.key[1]} ({t0:.2f}-{t1:.2f} s)"

        def ref(i: int) -> str:
            return "{}#{}".format(*decided[i][0].key)

        for slot, members in by_slot.items():
            meets: dict[int, int] = defaultdict(int)
            misses: dict[int, list] = defaultdict(list)
            for n, i in enumerate(members):
                for j in members[n + 1:]:
                    a, b = decided[i][1], decided[j][1]
                    if a.cam_id == b.cam_id:
                        common = len(a.frames.keys() & b.frames.keys())
                        if common >= TWICE_FRAMES:
                            for x, y in ((i, j), (j, i)):
                                reasons[x].append(("twice", f"{name(y)} holds {slot} in this camera at the same "
                                                            f"time ({common} frames)"))
                                about[x].append(("twice", ref(y)))
                        continue
                    error = pair_error(a, b, table, svids, sync, self._pairs)
                    verdict = pair_verdict(error)
                    for x, y in ((i, j), (j, i)):
                        if verdict == "corroborated":
                            meets[x] += 1
                        elif verdict == "conflict":
                            misses[x].append((error, y))
            for i, found in misses.items():
                if len(found) > meets[i]:       # the odd one out, not every partner of it
                    text = ", ".join(f"{name(y)} by {e:.0f} px" for e, y in sorted(found)[:3])
                    reasons[i].append(("rays", f"its rays do not meet those of {slot} in {text}"
                                               f"; they meet {meets[i]} others"))
                    about[i] += [("rays", ref(y)) for _, y in found]
        for i, (u, s) in enumerate(decided):
            far = self._far(u, s, fitted, table)
            if far:
                reasons[i].append(("far", far[0]))
                about[i].append(("far", far[1]))
            if switched[i] is not None:
                first, last, other = switched[i]
                reasons[i].append(("switch", f"clearly nearer {self.names[other]} during "
                                             f"{self._time(u.key, first):.2f}-{self._time(u.key, last):.2f} s "
                                             f"(frames {first}-{last}): may change dots"))
                about[i].append(("switch", self.names[other], int(first), int(last)))
        return sorted((Flag(*decided[i][0].key, decided[i][0].first, decided[i][0].last, decided[i][0].slot,
                            tuple(r), tuple(about[i])) for i, r in reasons.items()),
                      key=lambda f: (-len(f.reasons), f.camera_id, f.first_frame))

    def _far(self, u: _Unit, s: TrackletScore, fitted, table: _Table) -> tuple[str, str] | None:
        """(evidence, the nearer slot) if the dot lies far from its slot placed without it, and clearly
        nearer another."""
        used, samples = fitted.get(u.slot, ([], None))
        rest = [x for x in used if x[0] != u.key]
        cache = u.slot, u.key, id(samples)              # the entry holds the samples, so the id stays theirs
        if cache not in self._loo:
            placement = self.saved.get(u.slot)
            if rest and u.slot not in self.locked:
                local = samples.without[u.key] if samples and u.key in samples.without else \
                    self._samples(rest, self.slots[u.slot]).local
                new = self._offset(u.slot, local, rest)
                if new is not None:
                    placement = SlotPlacement(u.slot, self._prior(u.slot)[0].joint, new[0], None)
            self._loo[cache] = samples, placement
        placement = self._loo[cache][1]
        if placement is None:
            return None
        order = sorted(s.frames)
        order = order[:: max(1, len(order) // LOO_SAMPLES)]
        rows = table.rows(s.cam_id, order)
        order, rows = [f for f, r in zip(order, rows) if r >= 0], rows[rows >= 0]
        if not len(rows):
            return None
        dots = np.array([s.frames[f] for f in order])
        pixels, _ = table.column(s.cam_id, placement, rows)
        own = float(np.median(np.linalg.norm(pixels - dots, axis=1)))
        sure_px = float(self.sure_px if np.ndim(self.sure_px) == 0 else self.sure_px[self.names.index(u.slot)])
        if own <= sure_px:
            return None
        placed = [i for i, stamp in enumerate(table._column) if stamp is not None and self.names[i] != u.slot]
        if not placed:
            return None
        others = np.median(np.linalg.norm(table._px[s.cam_id][rows][:, placed] - dots[:, None], axis=2), axis=0)
        best = int(others.argmin())
        if others[best] >= sure_px or own <= FAR_RATIO * others[best]:
            return None
        other = self.names[placed[best]]
        return f"{own:.0f} px from {u.slot} placed without it, {others[best]:.0f} px from {other}", other


def inputs_of(fitted: dict) -> list[tuple[str, int, int, int, str]]:
    """(camera, tracklet, first, last, slot) of the stretches behind the *fitted* of :meth:`Refitter.fit`."""
    return sorted((key[0], key[1], frames[0], frames[-1], slot)
                  for slot, (used, _) in fitted.items() for key, frames in used)


# --- setting up from files and a session -------------------------------------------------

def read_rows(rows) -> tuple[dict[str, str], dict[str, SlotPlacement], frozenset]:
    """(slot -> bone, placed slots, locked slots) of the rows of a placement set. A rejected row
    only names its slot."""
    slots = {r.marker_name: r.parent_joint for r in rows}
    saved = {r.marker_name: SlotPlacement(r.marker_name, r.parent_joint, np.asarray(r.offset, float),
                                          None if r.normal is None else np.asarray(r.normal, float))
             for r in rows if r.review != "rejected"}
    return slots, saved, frozenset(r.marker_name for r in rows if r.locked)


def read_placements(*paths) -> tuple[dict[str, str], dict[str, SlotPlacement], frozenset]:
    """:func:`read_rows` of attachment sets or slot lists, later files adding to and overriding
    earlier ones. An entry without an offset only names a slot."""
    slots, rows = {}, {}
    for path in paths:
        with open(path, encoding="utf-8") as f:
            for m in yaml.safe_load(f)["markers"]:
                slots[m["name"]] = m["parent_joint"]
                if m.get("offset") is not None:
                    rows[m["name"]] = rows_of_markers([m])[0]
    _, saved, locked = read_rows(rows.values())
    return slots, saved, locked


def rows_after(result: Result, before: dict[str, Row], order) -> list[Row]:
    """The rows of the set that a refit gives, in the slot *order*, starting from the rows *before*.

    A slot the refit did not fit keeps its row. A fitted one is measured anew: it is no longer
    accepted if it moved, and a rejection stays.
    """
    out = []
    for name in order:
        row, placed = before.get(name), result.placements.get(name)
        if placed is None or placed.method in ("saved", "locked"):
            if row is not None:
                if placed is not None and placed.method == "locked":
                    row = replace(row, locked_disagreement_m=placed.disagreement_m)
                out.append(row)
            continue
        p = placed.placement
        offset = tuple(float(v) for v in p.offset)
        review = None if row is None else row.review
        if review == "accepted" and not np.allclose(offset, row.offset, rtol=0, atol=1e-6):
            review = None
        out.append(Row(
            marker_name=name, parent_joint=p.joint, offset=offset,
            normal=None if p.normal is None else tuple(float(v) for v in p.normal),
            marker_type=None if row is None else row.marker_type, source="fitted", fit_method=placed.method,
            review=review, n_samples=placed.samples, n_cameras=placed.cameras))
    return out


def catalog_priors(pose: BodyPose, slots: dict[str, str]) -> dict[str, SlotPlacement]:
    """Where the marker catalog expects those of *slots* it knows, on the skeleton of *pose*."""
    modules = [load_marker_module(p.read_text(encoding="utf-8")) for p in sorted(catalog_dir().glob("*.marker-module.yaml"))]
    known = [s for s in slots_of(modules) if slots.get(s.name) == s.parent_joint]
    if not known or not pose._blobs:             # a rigid object: the catalog knows only a person's markers
        return {}
    bones, frames = rest_bones(pose.layout, pose.layout.decode_state_blob(pose._blobs[0]))
    context = SimpleNamespace(pose=pose, rest_bones=bones, rest_frames=frames)
    out = {}
    for slot in known:
        if slot.name not in out and slot.parent_joint in bones:
            offset, normal = nominal_placement(context, slot)
            out[slot.name] = SlotPlacement(slot.name, slot.parent_joint, offset, normal)
    return out


def max_cost_of(proposals) -> float:
    """The distance limit the passes behind *proposals* evidently assigned slots within."""
    costs = [p.cost_px for p in proposals if p.slot is not None]
    return min(float(math.ceil(max(costs))), MAX_COST_PX) if costs else MAX_COST_PX
