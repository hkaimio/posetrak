# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""calibrate.py — find where a person's markers sit on the skeleton, from a calibration trial.

Per time window the dot tracklets on the person are grouped into physical markers
(grouping.py) and each marker's 3D track is kept. A track is then tested against
the slots of the catalog: it can be slot S if it is rigid in the frame of S's parent
bone (little spread) and its mean position there lies near where S is expected
along the bone (the slot's ``along``). Tests from many windows are clustered into
candidate markers, each a bone and an offset in the bone's frame.

The markerless skeleton is only good to about a centimetre and neighbouring bones
barely move against each other in many poses, so a track alone does not name its
bone; the expected place along the bone is what separates, say, a knee marker from
a thigh one. Slots of one bone that share the same place (knee_lat and knee_med)
are not told apart here: they come out as an unordered set for review.
"""
from __future__ import annotations

import os
import sqlite3
from collections import defaultdict
from dataclasses import dataclass, field, replace
from types import SimpleNamespace
from typing import Callable

import numpy as np

from scipy.optimize import linear_sum_assignment

from app.setup.extrinsics_solver import CamCalibState
from posetrak.calibration.session_cameras import frame_range, load_camera_states, load_run_timing
from posetrak.markers.bones import (
    BodyPose,
    camera_residuals,
    fit_bones,
    marker_observations,
    marker_track_with_cameras,
)
from posetrak.markers.catalog import MarkerModule, Slot
from posetrak.markers.placements import Row
from posetrak.markers.reference import bone_frame, rest_bones
from posetrak.markers.grouping import PairErrors, build_groups
from posetrak.markers.tracklets import SubjectMasks, collect_tracklets, filter_tracklets

MAX_SPREAD_M = 0.03      # a track this loose in a bone's frame is not rigid on that bone
MAX_ANCHOR_DIST_M = 0.12  # nor a slot this far from where it is expected, unless the slot gives its own reach
MAX_NOMINAL_DIST_M = 0.08  # the same when the slot has a full placement on the reference body
MIN_VISIBLE_COSINE = -0.2  # a camera this far behind the way a marker faces cannot have seen it
# Windows overlap by half and look at every sixth frame of every camera: the masks of one window are
# the next one's too, so keep enough (about 130 kB each) for two windows of six cameras.
MASK_CACHE_FRAMES = 1024
MAX_VIOLATIONS = 0.5       # a track seen mostly from behind its normal is not that slot
# A fitted slot is checked against its bone, its mirror slot and the other slots (check_placements). Legitimate
# fits of a person reach 6 cm past the joint at the near end of their bone (a shoulder marker on the acromion
# above the upper arm's joint, knee markers 4 cm above the knee's on the shin), 9 cm from their mirror slot (the
# body stands a few cm off the skeleton's midline, which moves the lateral part of both sides the same way) and
# 5 cm from the nearest other slot on the rest pose; two slots on one marker sit 1-3.5 cm apart, and a misplaced
# slot 10 cm or more from its mirror. The mirror gap is the weakest of these: a skeleton whose pelvis sits 3-4 cm
# beside the dots across the body (as the calibration pose can place it) puts every lower-body pair 6-9 cm
# from its mirror, and a 1 cm real difference on top reaches the limit. So a pair seen well on both sides is
# only listed for review (``mirror_seen``); the less-seen side of any other pair is put back.
BEYOND_BONE_M = 0.08       # past an end of its bone (or of its catalog place) by more than this
MIRROR_M = 0.10            # from its mirror slot, in the bone's frame, by more than this
WELL_SEEN_SAMPLES = 1000   # a slot fitted from this many samples ...
WELL_SEEN_VIEWS = 3        # ... in this many windows (window fit) or cameras (refit) is well seen
NEAR_SLOT_M = 0.04         # two slots this close on the rest pose are on one marker
GUARD_REASONS = {
    "beyond_bone": "lies past an end of its bone",
    "mirror": "far from its mirror slot",
    "mirror_seen": "far from its mirror slot, though both are well seen: check it",
    "on_neighbour": "on another slot's marker: its own was not found",
    "seen_little": "seen too little to be placed: its marker was not found",
}
REVIEW_ONLY = {"mirror_seen"}  # reasons that list a slot for review and keep its fitted place


class Cancelled(Exception):
    """A job was stopped on request; nothing it was making is kept."""


def slots_of(modules: list[MarkerModule]) -> list[Slot]:
    """Every marker of the modules that has a coarse place along its bone."""
    return [slot for module in modules for slot in module.slots if slot.along is not None]


def bone_length(pose: BodyPose, joint: str) -> float:
    """Length of the bone of *joint*: its tip offset, or for a joint without one (the pelvis)
    the offset of its first child."""
    joints = {j.name: j for j in pose.layout.joints}
    info = joints.get(joint)
    if info is not None and info.bone_tip_offset is not None:
        return float(np.linalg.norm(info.bone_tip_offset))
    for child in joints.values():
        if child.parent == joint:
            return float(np.linalg.norm(child.offset))
    raise KeyError(f"no bone length for joint {joint!r}")


def anchor(pose: BodyPose, slot: Slot) -> np.ndarray:
    """Where the slot is expected in its parent bone's frame (a bone runs along local y)."""
    return np.array([0.0, slot.along * bone_length(pose, slot.parent_joint), 0.0])


@dataclass
class GroupTrack:
    """The 3D track of one marker (a group of tracklets) in one window."""

    window: tuple[float, float]
    members: list[tuple[str, int]]
    times: np.ndarray
    points: np.ndarray
    cameras: list | None = None     # the cameras that saw the marker at each sample, if known
    # per member camera, its median distance (px) from the track's points (bones.camera_residuals)
    camera_residual_px: dict[str, float] = field(default_factory=dict)


@dataclass
class CalibrationContext:
    conn: sqlite3.Connection
    shot_id: str
    detection_run_id: str
    states: dict[str, CamCalibState]
    sync_table: object
    svid_by_cam: dict[str, str]
    masks: SubjectMasks | _AnyMask
    pose: BodyPose
    slots: list[Slot]
    rest_bones: dict | None = None      # the skeleton's bones in its rest pose, upright (reference.rest_bones)
    rest_frames: dict | None = None


def open_context(
    conn: sqlite3.Connection, shot_id: str, detection_run_id: str, tracking_run_id: str, seg_run_id: str | None,
    mask_label: int, modules: list[MarkerModule], mask_margin_px: float = 40.0,
) -> CalibrationContext:
    """Everything the per-window steps need, for one capture."""
    states = load_camera_states(conn, shot_id)
    sync_table, svid_by_cam = load_run_timing(conn, detection_run_id)
    native = {
        r["id"]: (r["w"], r["h"]) for r in conn.execute(
            "SELECT cv.id, COALESCE(ic.image_width, cm.width_px) AS w, COALESCE(ic.image_height, cm.height_px) AS h "
            "FROM capture_videos cv LEFT JOIN camera_modes cm ON cm.id = cv.camera_mode_id "
            "LEFT JOIN intrinsics_calibrations ic ON ic.id = cv.intrinsics_calibration_id WHERE cv.shot_id = ?",
            (shot_id,),
        )
    }
    masks = SubjectMasks(conn, seg_run_id, mask_label, mask_margin_px, native, cache_size=MASK_CACHE_FRAMES) if seg_run_id else _AnyMask()
    pose = BodyPose(conn, tracking_run_id)
    bones, frames = rest_bones(pose.layout, pose.layout.decode_state_blob(pose._blobs[0]))
    return CalibrationContext(
        conn, shot_id, detection_run_id, states, sync_table, svid_by_cam, masks, pose, slots_of(modules),
        bones, frames,
    )


_worker_ctx: CalibrationContext | None = None


_worker_steps = None


def _init_worker(path: str, args: tuple, steps=None) -> None:
    from pathlib import Path
    from posetrak.db.db import open_session
    global _worker_ctx, _worker_steps
    _worker_steps = steps
    conn = open_session(Path(path))
    conn.row_factory = sqlite3.Row
    _worker_ctx = open_context(conn, *args)


def _worker_windows(spans: list[tuple[float, float]]) -> list[GroupTrack]:
    def step() -> None:
        with _worker_steps.get_lock():
            _worker_steps.value += 1
    reuse = PairErrors()
    return [track for span in spans
            for track in window_tracks(_worker_ctx, *span, step=step if _worker_steps is not None else None, reuse=reuse)]


def default_workers() -> int:
    """A third of the processors, from 4 to 8: a process takes about 250 MB, more with segmentation masks."""
    return min(8, max(4, (os.cpu_count() or 4) // 3))


WINDOW_STEPS = 3        # calls of the *step* callback of :func:`window_tracks` per window
WINDOW_SHARE = 0.65     # the part of a calibration's time the windows take; the rest is testing the tracks


def window_tracks(ctx: CalibrationContext, t0: float, t1: float, *, min_samples: int = 30,
                  step: Callable[[], None] | None = None, reuse: PairErrors | None = None) -> list[GroupTrack]:
    """Group the person's tracklets of [t0, t1] and triangulate each group.

    *step* is called :data:`WINDOW_STEPS` times: after the tracklets are read, after they are grouped, and
    after the groups are triangulated, so a caller can show progress inside a window. *reuse* carries the
    tracklet pair errors from the window before it, which must overlap this one (see :class:`PairErrors`).
    """
    filtered = {}
    for cam_id, svid in ctx.svid_by_cam.items():
        if cam_id not in ctx.states:
            continue
        frames = frame_range(ctx.sync_table, svid, t0, t1)
        if frames is None:
            continue
        tracklets = collect_tracklets(ctx.conn, ctx.detection_run_id, svid, *frames)
        filtered[cam_id], _ = filter_tracklets(tracklets, svid, ctx.masks)
    if step:
        step()
    groups, _ = build_groups(filtered, ctx.states, ctx.sync_table, ctx.svid_by_cam, 5, 3.0, 6.0, 1.5, reuse)
    if step:
        step()
    out = []
    for group in groups:
        observations = marker_observations(group["members"], filtered, ctx.sync_table, ctx.svid_by_cam)
        times, points, cameras = marker_track_with_cameras(observations, ctx.states)
        if len(times) >= min_samples:
            out.append(GroupTrack((t0, t1), group["members"], times, points, cameras,
                                  camera_residuals(observations, ctx.states)))
    if step:
        step()
    return out


@dataclass
class SlotTest:
    """A track tested against one slot: how rigid it is on the slot's bone and where it sits."""

    slot: str
    joint: str
    spread_m: float
    anchor_dist_m: float
    offset: np.ndarray
    samples: int
    # per member camera of the track, its median distance (px) from the track's points; a camera
    # far off it means the group holds something that is not this marker
    camera_residual_px: dict[str, float] = field(default_factory=dict)

    @property
    def cost(self) -> float:
        return self.spread_m / 0.01 + self.anchor_dist_m / 0.05


def joints_without_pose(pose: BodyPose, joints: set[str], samples: int = 200) -> set[str]:
    """Those of *joints* the pose run has no usable frame for in most of its time."""
    seen = [f for t in pose.times[::max(1, len(pose.times) // samples)] if (f := pose.joint_frames(float(t))) is not None]
    return {j for j in joints if sum(j in f for f in seen) < len(seen) / 2}


def nominal_placement(ctx: CalibrationContext, slot: Slot) -> tuple[np.ndarray, np.ndarray | None]:
    """Where the slot is expected, and the way it faces, in its parent bone's frame.

    From the slot's full placement on the reference body when it has one (along, lateral,
    anterior and normal, see reference.py), otherwise just its place along the bone.
    """
    if slot.lateral is None or ctx.rest_bones is None:
        return anchor(ctx.pose, slot), None
    head, tail = ctx.rest_bones[slot.parent_joint]
    frame = bone_frame(head, tail, np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0]))
    rotation = ctx.rest_frames[slot.parent_joint][:3, :3]
    length = float(np.linalg.norm(tail - head))
    offset = rotation.T @ (frame @ np.array([slot.along * length, slot.lateral, slot.anterior]))
    normal = rotation.T @ (frame @ np.asarray(slot.normal, float)) if slot.normal else None
    return offset, normal


def rest_context(pose: BodyPose) -> SimpleNamespace:
    """What :func:`nominal_placement` and :func:`check_placements` need of a pose run: the pose and its
    skeleton's rest pose (:func:`posetrak.markers.reference.rest_bones`)."""
    bones, frames = rest_bones(pose.layout, pose.layout.decode_state_blob(pose._blobs[0]))
    return SimpleNamespace(pose=pose, rest_bones=bones, rest_frames=frames)


def prior_row(ctx, slot: Slot) -> Row:
    """The slot at its catalog place (:func:`nominal_placement`), as a row that is not measured.

    Args:
        ctx: A :class:`CalibrationContext` or :func:`rest_context`.
        slot: The catalog slot.

    Returns:
        A ``nominal`` row, which the composed skeleton leaves out until it is accepted.
    """
    offset, normal = nominal_placement(ctx, slot)
    return Row(slot.name, slot.parent_joint, tuple(float(v) for v in offset),
               None if normal is None else tuple(round(float(v), 3) for v in normal / np.linalg.norm(normal)),
               marker_type=slot.marker_type, source="nominal")


def well_seen(row: Row) -> bool:
    """Whether a row was fitted from at least :data:`WELL_SEEN_SAMPLES` samples in at least
    :data:`WELL_SEEN_VIEWS` windows or cameras.

    Args:
        row: A row of a placement set.

    Returns:
        True for a well-seen row.
    """
    return (row.n_samples or 0) >= WELL_SEEN_SAMPLES and max(row.n_windows or 0, row.n_cameras or 0) >= WELL_SEEN_VIEWS


def check_placements(ctx, rows: list[Row], slots: dict[str, Slot]) -> dict[str, list[str]]:
    """The fitted slots that cannot be where they were fitted, with the reasons (keys of :data:`GUARD_REASONS`).

    Only rows fitted from dots, not locked and not rejected are judged; other measured rows (imported, manual)
    are references. On the skeleton's rest pose a slot is flagged when

    * ``beyond_bone``: it lies more than :data:`BEYOND_BONE_M` past either end of its bone, the bone being
      taken to reach as far as the slot's catalog place where that lies past an end (a knuckle marker on the
      palm);
    * ``mirror``: it lies more than :data:`MIRROR_M` from its mirror slot (``_R`` / ``_L``) in the bone's
      frame, lateral part reflected. Of the two the side fitted from fewer samples is flagged: the side seen
      more is the reference. When both sides are well seen (:func:`well_seen`) the reason is ``mirror_seen``
      instead, which lists the slot for review but does not put it back (:data:`REVIEW_ONLY`);
    * ``on_neighbour``: it lies within :data:`NEAR_SLOT_M` of another slot, so both hold one marker. The
      one further from its catalog place is flagged, a slot near the place of a different marker having
      taken that marker's dots;
    * ``seen_little``: the window fit gave it ``low`` confidence (few samples, or a close runner-up with
      few), so what it took is as likely a stray cluster as its marker.

    Args:
        ctx: A :class:`CalibrationContext` or :func:`rest_context`.
        rows: The rows of a placement set.
        slots: The catalog slots by name.

    Returns:
        Slot name -> reasons; slots without a reason are left out.
    """
    bones, frames = ctx.rest_bones, ctx.rest_frames
    up, front = np.array([0.0, 0.0, 1.0]), np.array([0.0, 1.0, 0.0])
    known = {r.marker_name: r for r in rows
             if r.review != "rejected" and r.source != "nominal" and r.parent_joint in bones}
    judged = {n for n, r in known.items() if r.source == "fitted" and not r.locked}
    where = {}                          # name -> (along in metres, lateral, anterior), world point, bone length
    for name, r in known.items():
        head, tail = bones[r.parent_joint]
        world = (frames[r.parent_joint] @ np.append(np.asarray(r.offset, float), 1.0))[:3]
        where[name] = (bone_frame(head, tail, front, up).T @ (world - head), world, float(np.linalg.norm(tail - head)))

    def from_catalog(name: str) -> float:
        slot = slots.get(name)
        if slot is None or slot.parent_joint != known[name].parent_joint:
            return np.inf
        return float(np.linalg.norm(np.asarray(known[name].offset, float) - nominal_placement(ctx, slot)[0]))

    out: dict[str, list[str]] = defaultdict(list)
    for name in judged:
        local, _, length = where[name]
        slot = slots.get(name)
        along = slot.along if slot is not None and slot.along is not None else 0.5
        if known[name].confidence == "low":
            out[name].append("seen_little")
        if not min(0.0, along) * length - BEYOND_BONE_M <= local[0] <= max(1.0, along) * length + BEYOND_BONE_M:
            out[name].append("beyond_bone")
        twin = {"_R": name[:-2] + "_L", "_L": name[:-2] + "_R"}.get(name[-2:])
        if twin in where and np.linalg.norm(local - where[twin][0] * [1.0, -1.0, 1.0]) > MIRROR_M and (
                twin not in judged or (known[name].n_samples or 0) <= (known[twin].n_samples or 0)):
            out[name].append("mirror_seen" if well_seen(known[name]) and well_seen(known[twin]) else "mirror")
    names = sorted(where)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            if (a in judged or b in judged) and np.linalg.norm(where[a][1] - where[b][1]) < NEAR_SLOT_M:
                loser = a if b not in judged or (a in judged and from_catalog(a) >= from_catalog(b)) else b
                out[loser].append("on_neighbour")
    return {n: list(dict.fromkeys(v)) for n, v in out.items()}


def keep_at_prior(ctx, rows: list[Row], flagged, slots: dict[str, Slot]) -> list[Row]:
    """Put flagged slots back at their catalog place.

    Args:
        ctx: A :class:`CalibrationContext` or :func:`rest_context`.
        rows: The rows of a placement set.
        flagged: Slot name -> reasons, as :func:`check_placements` returns them. A slot whose reasons are
            all in :data:`REVIEW_ONLY` keeps its row.
        slots: The catalog slots by name.

    Returns:
        *rows*, each flagged one replaced by :func:`prior_row`, or rejected where the catalog does not
        place that slot on that bone.
    """
    out = []
    for r in rows:
        slot = slots.get(r.marker_name)
        if REVIEW_ONLY.issuperset(flagged.get(r.marker_name, ())):
            out.append(r)
        elif slot is not None and slot.parent_joint == r.parent_joint and slot.along is not None:
            out.append(prior_row(ctx, slot))
        else:
            out.append(replace(r, review="rejected"))
    return out


def visibility_violations(ctx: CalibrationContext, track: GroupTrack, joint: str, normal_local: np.ndarray) -> float:
    """Fraction of the sightings of the marker made from a camera behind the way it faces."""
    centres = {cam: -s.R.T @ s.t.ravel() for cam, s in ctx.states.items()}
    sightings = []                          # (joint's rotation, point, camera centre)
    for t, X, cams in zip(track.times, track.points, track.cameras):
        frames = ctx.pose.joint_frames(float(t))
        if frames is None or joint not in frames:
            continue
        sightings += [(frames[joint][:3, :3], X, centres[cam]) for cam in cams]
    if not sightings:
        return 0.0
    R, X, C = (np.array(v) for v in zip(*sightings))
    n, to_camera = R @ normal_local, C - X
    cosine = (n * to_camera).sum(1) / (np.linalg.norm(n, axis=1) * np.linalg.norm(to_camera, axis=1))
    return float(np.mean(cosine < MIN_VISIBLE_COSINE))


def test_track(ctx: CalibrationContext, track: GroupTrack) -> list[SlotTest]:
    """The slots the track could be, best first."""
    joints = list(dict.fromkeys(slot.parent_joint for slot in ctx.slots))
    by_joint = {f.joint: f for f in fit_bones(track.times, track.points, ctx.pose, joints)}
    tests = []
    for slot in ctx.slots:
        fit = by_joint.get(slot.parent_joint)
        if fit is None or fit.spread_m > MAX_SPREAD_M:
            continue
        expected, normal = nominal_placement(ctx, slot)
        dist = float(np.linalg.norm(fit.offset - expected))
        # a full place on the reference body is as exact with a normal as without one (a ball has none)
        full = slot.lateral is not None and ctx.rest_bones is not None
        if dist > (MAX_NOMINAL_DIST_M if full else (slot.reach or MAX_ANCHOR_DIST_M)):
            continue
        violations = 0.0
        if normal is not None and track.cameras:
            violations = visibility_violations(ctx, track, slot.parent_joint, normal)
            if violations > MAX_VIOLATIONS:
                continue
        # being seen now and then from behind the normal costs a little, like a position error
        tests.append(SlotTest(slot.name, slot.parent_joint, fit.spread_m, dist + 0.1 * violations, fit.offset, fit.n,
                              track.camera_residual_px))
    return sorted(tests, key=lambda t: t.cost)


@dataclass
class MarkerCandidate:
    """Votes for one marker: a bone and an offset in its frame, and the slots it could be."""

    joint: str
    offset: np.ndarray
    slots: set[str]
    votes: int = 0
    samples: int = 0
    windows: set = field(default_factory=set)


def cluster_tests(tests: list[tuple[GroupTrack, list[SlotTest]]], offset_tol_m: float = 0.03) -> list[MarkerCandidate]:
    """Cluster the best bone of each track, over many windows, by bone and offset.

    A track whose slot tests name two bones with equal cost (a forearm and hand marker
    near the wrist) votes for the cheaper one. Largest support first.
    """
    clusters: list[MarkerCandidate] = []
    for track, slot_tests in tests:
        if not slot_tests:
            continue
        best = slot_tests[0]
        slots = {t.slot for t in slot_tests if t.joint == best.joint and t.cost <= best.cost * 1.5 + 0.5}
        for cand in clusters:
            if cand.joint == best.joint and np.linalg.norm(cand.offset - best.offset) <= offset_tol_m:
                total = cand.samples + best.samples
                cand.offset = (cand.offset * cand.samples + best.offset * best.samples) / total
                cand.samples = total
                cand.votes += 1
                cand.windows.add(track.window)
                cand.slots &= slots or cand.slots
                break
        else:
            clusters.append(MarkerCandidate(best.joint, best.offset.copy(), slots, 1, best.samples, {track.window}))
    return sorted(clusters, key=lambda c: (-len(c.windows), -c.samples))


@dataclass
class Chain:
    """A marker's 3D track and the windows it comes from."""

    windows: list[tuple[float, float]]
    members: set[tuple[str, int]]
    times: np.ndarray
    points: np.ndarray


@dataclass
class ChainFit:
    chain: Chain
    tests: list[SlotTest]       # the slots the track could be, best first


@dataclass
class Placement:
    """A slot's calibrated place: a bone and an offset, and how sure it is."""

    slot: str
    joint: str
    offset: np.ndarray
    spread_m: float
    samples: int
    chains: int
    runner_up: str | None = None       # the next best slot for the same markers
    runner_up_margin: float = 0.0      # its extra cost; small means the two are hard to tell apart


def fit_tracks(ctx: CalibrationContext, tracks: list[GroupTrack],
               progress: Callable[[int, int], None] | None = None) -> list[ChainFit]:
    """Test every track against the slots; *progress* is called with (tracks done, tracks in all) after each."""
    out = []
    for done, t in enumerate(tracks, 1):
        out.append(ChainFit(Chain([t.window], set(t.members), t.times, t.points), test_track(ctx, t)))
        if progress:
            progress(done, len(tracks))
    return out


def assign_slots(ctx: CalibrationContext, fits: list[ChainFit], offset_tol_m: float = 0.03,
                 unassigned_cost: float = 8.0, extra_cost=None) -> tuple[list[Placement], list[MarkerCandidate]]:
    """Give each slot at most one cluster of chains, and each cluster at most one slot.

    Chains are clustered by the bone and offset of their best slot; the clusters are then
    matched to slots by cost (rigidity on the slot's bone plus distance from its expected
    place), best overall, so that one marker cannot fill two slots and two markers on one
    bone take different slots. Both a cluster's slot costs and the cost of leaving it without a
    slot are weighted by its support (samples), so a well-seen cluster is placed in preference to
    a rarely seen one. *extra_cost*, if given, is called as ``extra_cost(slot, joint,
    offset)`` and added to a cluster's cost for a slot (see naming.direction_penalty). Returns
    the placements and the clusters left without a slot.
    """
    clusters: list[tuple[MarkerCandidate, dict[str, SlotTest], list[float]]] = []
    for cf in fits:
        if not cf.tests:
            continue
        best = cf.tests[0]
        for cand, tests, spreads in clusters:
            if cand.joint == best.joint and np.linalg.norm(cand.offset - best.offset) <= offset_tol_m:
                total = cand.samples + best.samples
                cand.offset = (cand.offset * cand.samples + best.offset * best.samples) / total
                cand.samples = total
                cand.votes += 1
                cand.windows.update(cf.chain.windows)
                spreads.append(best.spread_m)
                for t in cf.tests:
                    if t.slot not in tests or t.cost < tests[t.slot].cost:
                        tests[t.slot] = t
                break
        else:
            clusters.append((MarkerCandidate(best.joint, best.offset.copy(), set(), 1, best.samples,
                                              set(cf.chain.windows)),
                             {t.slot: t for t in cf.tests}, [best.spread_m]))
    slot_names = [s.name for s in ctx.slots]
    n_c, n_s = len(clusters), len(slot_names)
    big = 1e6
    cost = np.full((n_c, n_s + n_c), big)
    for i, (cand, tests, _) in enumerate(clusters):
        support = 1.0 + 0.3 * np.log10(max(cand.samples, 100) / 100.0)
        for j, name in enumerate(slot_names):
            if name in tests:
                t = tests[name]
                extra = extra_cost(ctx.slots[j], t.joint, t.offset) if extra_cost else 0.0
                cost[i, j] = (t.cost + extra) / support
        # Left without a slot. Leaving out a well-seen cluster costs more than leaving out a rarely seen one:
        # with one price for all, a slot takes whichever candidate is a little nearer its catalog place, and a
        # marker seen in most windows loses its slot to a stray cluster of a few windows when the subject wore
        # it a few cm off that place.
        cost[i, n_s + i] = unassigned_cost * support
    rows, cols = linear_sum_assignment(cost)
    placements, leftover = [], []
    for i, j in zip(rows, cols):
        cand, tests, spreads = clusters[i]
        if j >= n_s:
            leftover.append(cand)
            continue
        name = slot_names[j]
        others = sorted((t for t in tests.values() if t.slot != name), key=lambda t: t.cost)
        placements.append(Placement(
            name, tests[name].joint, tests[name].offset, tests[name].spread_m, cand.samples, cand.votes,
            others[0].slot if others else None,
            (others[0].cost - tests[name].cost) if others else 99.0,
        ))
    return sorted(placements, key=lambda p: p.slot), sorted(leftover, key=lambda c: -c.samples)


class _AnyMask:
    """Stands in for a subject mask when the calibration has no segmentation: every dot counts."""

    revision = None

    def contains(self, shot_video_id: str, frame: int, x: float, y: float) -> bool:
        return True


def windows(t0: float, t1: float, length_s: float = 6.0, stride_s: float = 3.0) -> list[tuple[float, float]]:
    """Overlapping windows of the range; one window if the range is shorter than *length_s*."""
    out, t = [], t0
    while t + length_s <= t1 + 1e-9:
        out.append((t, t + length_s))
        t += stride_s
    return out or [(t0, t1)]


def _normal(ctx: CalibrationContext, slot: Slot, joint: str, offset: np.ndarray) -> tuple[float, float, float] | None:
    """The slot's outward normal in its bone's frame: none for a ball, the catalog's, else the direction from
    the bone's axis, if the marker is far enough from it for that to mean anything."""
    if slot.marker_type == "ball":
        return None
    nominal = nominal_placement(ctx, slot)[1] if slot.parent_joint == joint else None
    if nominal is None:
        across = np.array([offset[0], 0.0, offset[2]])      # a bone runs along its local y
        if np.linalg.norm(across) < 0.015:
            return None
        nominal = across
    return tuple(round(float(v), 3) for v in nominal / np.linalg.norm(nominal))


def calibrate_set(conn: sqlite3.Connection, subject_id: str, detection_run: str, pose_run: str, t0: float,
                  t1: float, modules: list[MarkerModule], *, seg_run: str | None = None,
                  mask_label: int | None = None, parent_set: str | None = None, include_locked: bool = False,
                  name: str | None = None, window_s: float = 6.0, stride_s: float = 3.0,
                  progress: Callable[[int, int], None] | None = None,
                  cancelled: Callable[[], bool] | None = None, workers: int | None = None) -> tuple[str, list[dict]]:
    """Find where the subject's markers sit on its skeleton and store the result as a placement set.

    The dot tracklets of each window are grouped into markers, tested against the slots of
    *modules* and matched to them one to one (see :func:`assign_slots`). Rows of *parent_set* that
    are locked are copied; what the dots say about them goes to ``locked_disagreement_m``, and
    moves them only with *include_locked*. Clusters no slot took are stored beside the set.

    A fitted slot that :func:`check_placements` flags is stored at its catalog place, not measured
    (:func:`keep_at_prior`), and its report row's note says why; one flagged only for review keeps its place
    and its note starts with ``check:``.

    Returns the set's id and a report row per slot (``slot``, ``bone``, ``samples``, ``windows``,
    ``spread_mm``, ``confidence``, ``note``) followed by one per unplaced cluster. A slot on a bone
    the pose run has no usable frames for gets a row whose note starts with ``not placed``.

    The windows are independent and take nearly all the time, so with a session file and
    *workers* > 1 they are worked on by that many processes (each with a connection of its own);
    the result does not depend on the number. By default a third of the processors, from 4 to 8;
    a process takes about 250 MB, more with segmentation masks.

    *progress* is called with (done, total) in thousandths of the work, from (0, 1000) to (1000, 1000), as
    the windows are worked on (each in :data:`WINDOW_STEPS` steps) and then as the tracks are tested against the
    slots; the numbers are the share of the work, not a count of windows. *cancelled* is asked about twice a
    second while windows are waited for, before each window of a serial run and before the slots are matched,
    and a true answer raises :class:`Cancelled` before anything is stored.

    Raises
    ------
    ValueError
        For a pose run on other bones than the base skeleton, a missing mask label, or no marker found.
    Cancelled
        When *cancelled* said so.
    """
    from posetrak.markers import placements
    from posetrak.markers.attachment import confidence
    from posetrak.markers.naming import direction_penalty
    from posetrak.markers.truth import capture_of

    if not t1 > t0:
        raise ValueError(f"the range must end after it starts ({t0:g} - {t1:g} s)")
    capture = capture_of(conn, detection_run)
    if not conn.execute("SELECT 1 FROM capture_subjects WHERE id=? AND capture_id=?", (subject_id, capture)).fetchone():
        raise ValueError("the detection run is of another capture than the subject")
    pose_skeleton = conn.execute(
        "SELECT COALESCE(p.skeleton_id, r.skeleton_id) FROM tracking_runs r LEFT JOIN tracking_run_persons p"
        " ON p.run_id=r.id AND p.subject_id=? WHERE r.id=?", (subject_id, pose_run)).fetchone()
    if pose_skeleton is None:
        raise ValueError(f"the session has no tracking run {pose_run}")
    parent_rows: list[placements.Row] = []
    if parent_set is None:
        base = placements.base_of(conn, pose_skeleton[0], subject_id)
    else:
        head, parent_rows = placements.load_set(conn, parent_set)
        if head.subject_id != subject_id:
            raise ValueError("the parent set is of another subject")
        base = head.base_skeleton_id
    if not placements.same_bones(conn, pose_skeleton[0], base):
        raise ValueError("the pose run is on other bones than the base skeleton")
    if seg_run is not None and mask_label is None:
        from posetrak.db.manage_subject import label_for_subject_in_run
        mask_label = label_for_subject_in_run(conn, seg_run, subject_id)
        if mask_label is None:
            raise ValueError("the subject has no mask label in the segmentation: give one")

    ctx = open_context(conn, capture, detection_run, pose_run, seg_run, mask_label or 0, modules)
    spans = windows(t0, t1, window_s, stride_s)
    tracks = []
    path = next((r[2] for r in conn.execute("PRAGMA database_list") if r[1] == "main"), "")
    workers = min(workers or default_workers(), len(spans))
    units = {"last": -1}

    def report(share: float) -> None:
        """Tell *progress* the share done, in thousandths, when it changed."""
        done = int(1000 * min(max(share, 0.0), 1.0))
        if progress and done != units["last"]:
            units["last"] = done
            progress(done, 1000)

    def windows_share(steps: int) -> float:
        return WINDOW_SHARE * steps / (WINDOW_STEPS * len(spans))

    report(0.0)
    if workers > 1 and path:
        from concurrent.futures import ProcessPoolExecutor, TimeoutError as Waiting
        import multiprocessing
        context = multiprocessing.get_context("spawn")
        steps = context.Value("i", 0)
        args = (capture, detection_run, pose_run, seg_run, mask_label or 0, modules)
        with ProcessPoolExecutor(workers, context, initializer=_init_worker, initargs=(path, args, steps)) as pool:
            # consecutive windows overlap and share their pair errors, so each process takes a run of them
            runs = [spans[len(spans) * i // workers:len(spans) * (i + 1) // workers] for i in range(workers)]
            futures = [pool.submit(_worker_windows, run) for run in runs]
            try:
                for future in futures:
                    while True:
                        report(windows_share(steps.value))
                        if cancelled and cancelled():
                            raise Cancelled()
                        try:
                            tracks += future.result(timeout=0.5)
                            break
                        except Waiting:
                            pass
            finally:
                for future in futures:
                    future.cancel()
    else:
        done_steps = 0

        def step() -> None:
            nonlocal done_steps
            done_steps += 1
            report(windows_share(done_steps))

        reuse = PairErrors()
        for t0_, t1_ in spans:
            if cancelled and cancelled():
                raise Cancelled()
            tracks += window_tracks(ctx, t0_, t1_, step=step, reuse=reuse)
    report(WINDOW_SHARE)
    if cancelled and cancelled():
        raise Cancelled()
    found, leftover = assign_slots(
        ctx, fit_tracks(ctx, tracks, lambda done, total: report(WINDOW_SHARE + (1 - WINDOW_SHARE) * done / total)),
        extra_cost=lambda slot, joint, offset: direction_penalty(ctx.pose, slot, joint, offset))
    report(1.0)

    slots = {s.name: s for s in ctx.slots}
    locked = {r.marker_name: r for r in parent_rows if r.locked}
    rows, report = [], []
    for p in found:
        old = locked.get(p.slot)
        offset = tuple(float(v) for v in p.offset)
        if old is not None and not include_locked:
            gap = float(np.linalg.norm(np.asarray(offset) - np.asarray(old.offset)))
            rows.append(replace(old, locked_disagreement_m=gap if old.parent_joint == p.joint else None))
            report.append({"slot": p.slot, "bone": old.parent_joint, "samples": p.samples, "windows": p.chains,
                           "spread_mm": round(1000 * p.spread_m, 1), "confidence": confidence(p),
                           "note": f"locked; fit is {1000 * gap:.0f} mm away"})
            continue
        rows.append(placements.Row(
            marker_name=p.slot, parent_joint=p.joint, offset=offset, normal=_normal(ctx, slots[p.slot], p.joint, p.offset),
            marker_type=slots[p.slot].marker_type, source="fitted", fit_method="window", locked=old is not None, n_samples=p.samples, n_windows=p.chains,
            spread_m=p.spread_m, runner_up=p.runner_up, runner_up_margin=p.runner_up_margin, confidence=confidence(p)))
        report.append({"slot": p.slot, "bone": p.joint, "samples": p.samples, "windows": p.chains,
                       "spread_mm": round(1000 * p.spread_m, 1), "confidence": confidence(p), "note": ""})
    placed = {r.marker_name for r in rows}
    rows += [r for n, r in locked.items() if n not in placed]
    if not rows:
        raise ValueError("no marker found in the range")
    flagged = check_placements(ctx, rows, slots)
    rows = keep_at_prior(ctx, rows, flagged, slots)
    for entry in report:
        if entry["slot"] in flagged:
            kept = REVIEW_ONLY.issuperset(flagged[entry["slot"]])
            entry["note"] = ("check: " if kept else "kept at its catalog place: ") + "; ".join(
                GUARD_REASONS[k] for k in flagged[entry["slot"]])
    set_id = placements.write_set(conn, subject_id, "calibrate", base, rows, name=name or "calibration",
                                  parent_id=parent_set, pose_run_id=pose_run, detection_run_id=detection_run,
                                  time_range=(t0, t1))
    with conn:
        if seg_run is not None:
            conn.execute("UPDATE marker_placement_sets SET seg_quality_run_id=?, seg_revision=? WHERE id=?",
                         (seg_run, ctx.masks.revision, set_id))
        conn.executemany(
            "INSERT INTO marker_unplaced_clusters (set_id, cluster_idx, parent_joint, offset_x, offset_y, offset_z,"
            " n_samples, n_windows) VALUES (?,?,?,?,?,?,?,?)",
            [(set_id, i, c.joint, *map(float, c.offset), c.samples, len(c.windows)) for i, c in enumerate(leftover)])
    broken = joints_without_pose(ctx.pose, {s.parent_joint for s in ctx.slots})
    report += [{"slot": s.name, "bone": s.parent_joint, "samples": 0, "windows": 0, "spread_mm": None,
                "confidence": None, "note": f"not placed: the pose run has no valid {s.parent_joint}"}
               for s in ctx.slots if s.parent_joint in broken and s.name not in placed]
    report += [{"slot": f"cluster:{i}", "bone": c.joint, "samples": c.samples, "windows": len(c.windows),
                "spread_mm": None, "confidence": None, "note": "unplaced"} for i, c in enumerate(leftover)]
    return set_id, report


def result_rows(conn: sqlite3.Connection, set_id: str) -> list[dict]:
    """A plain table of a placement set: one row per slot, with how it was found and, where the set has
    a parent, how far the slot moved against it.

    Keys: ``slot``, ``bone``, ``source``, ``state`` (``locked``, ``rejected``, ``accepted``, ``new`` for a
    fitted row not in the parent, else ``""``), ``samples``, ``windows``, ``cameras``, ``rms_px``
    (None where the row does not record them), ``spread_mm`` (the window calibration's quality measure: RMS
    distance of the marker's track from its mean in the bone's frame; None for rows not fitted that way),
    ``move_mm`` (None without a parent row of that slot on the
    same bone; ``"bone"`` when the slot changed bone) and ``confidence``.
    """
    from posetrak.markers import placements

    head, rows = placements.load_set(conn, set_id)
    parent = {r.marker_name: r for r in placements.load_set(conn, head.parent_id)[1]} if head.parent_id else {}
    out = []
    for r in rows:
        old = parent.get(r.marker_name)
        move = None
        if old is not None:
            move = "bone" if old.parent_joint != r.parent_joint else round(
                1000 * float(np.linalg.norm(np.asarray(r.offset) - np.asarray(old.offset))), 1)
        state = "locked" if r.locked else r.review or ("new" if head.parent_id and old is None else "")
        out.append({"slot": r.marker_name, "bone": r.parent_joint, "source": r.source, "state": state,
                    "samples": r.n_samples, "windows": r.n_windows, "cameras": r.n_cameras, "rms_px": r.rms_px,
                    "spread_mm": None if r.spread_m is None else round(1000 * r.spread_m, 1), "move_mm": move, "confidence": r.confidence})
    return out
