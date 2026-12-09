# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""seg_from_pose.py — a segmentation run seeded at tracked subjects, with no hand clicks.

A tracking run gives each subject's pose. For every camera the poses of one frame are projected
to the image and become positive SAM2 clicks (a person: the middle of each bone; an object: its
markers' axis), SAM2 turns them into a seed mask per subject, and Cutie propagates the seed backward
and forward over the range. The result is stored as any mask run is: one ``seg_quality_runs``
row, one saved revision, native frame ordinals, and the pixel value of a subject is its permanent
registry label (``capture_subjects.label``), so no ``seg_quality_run_subjects`` exception row is
needed and ``resolve_seg_mask_label`` answers for every subject.

The range is cut into windows of a few seconds and each camera is seeded afresh in each: Cutie
propagating from one seed over a long range loses a thin, fast-moving object and lets a person's
mask spread to what it touches, and the next seed corrects that. The seed frame of a camera in a
window is the one of a few evenly spaced candidates with the most subject points inside the image
(the subject with the fewest points counts first), so a subject out of frame at the start of a
window does not decide the seed.

SAM2 and Cutie are reached through ``seed_mask`` and ``propagate``, which tests replace.
"""
from __future__ import annotations

import datetime
import sqlite3
from collections.abc import Callable
from dataclasses import dataclass

import cv2
import numpy as np

from posetrak.calibration.session_cameras import frame_range, load_camera_states
from posetrak.db.db import generate_id
from posetrak.db.seg_revisions import (
    FrameIdentity, NativeMaskFrames, close_revision, discard_revision, native_mask_frames, open_revision,
)
from posetrak.markers.bones import BodyPose

MAX_DIM = 1920            # masks and Cutie work on frames scaled down to this many pixels (long side)
SEED_EVERY_S = 5.0        # the range is cut into windows of about this many seconds, each seeded from its own poses
SEED_CANDIDATES = 12      # candidate seed times per camera and window
SEED_TRIES = 3            # best candidates seeded, the one whose mask has fewest pieces kept
EDGE_PX = 20              # a click must lie this far inside the image
MIN_DEPTH_M = 0.2         # points closer than this to the camera are not in view
HEAD_REACH = 0.6          # a head click lies this fraction of the neck-head bone above the head joint
AXIS_CLICKS = 7           # clicks along an object's axis
AXIS_REACH_M = 0.1        # the axis of an object reaches this far beyond its outermost marker
LIMIT_MARGIN_M = 0.05     # an object's mask is kept within its farthest marker's distance from the axis plus this
SPECK_SHARE = 0.02        # a seed component smaller than this share of its label's largest is dropped
HOLE_PX = 400             # a hole in a seed mask smaller than this many pixels (at MAX_DIM) is filled
SKIP_JOINTS = ("index", "middle", "ring", "pinky", "thumb")   # finger bones are too small to click


@dataclass(frozen=True)
class SeedSubject:
    """A subject of the run: its registry row (``capture_subjects``) and the tracking run that poses it."""

    id: str
    name: str
    kind: str          # 'person' or 'object'
    label: int         # mask pixel value
    pose_run: str


def object_axis(pose: BodyPose, frames: dict[str, np.ndarray]) -> tuple[np.ndarray, float]:
    """Points along the principal axis of an object's markers, and how far from that axis the object reaches (m).

    SAM2 given the markers themselves picks up whatever surrounds a thin object (a bokken's markers sit on
    a stick, a card and a few dots); points along the axis, which the markers define, lie on the stick.
    """
    markers = np.array([frames[m["parent"]][:3, :3] @ m["local_pos"] + frames[m["parent"]][:3, 3]
                        for m in pose.layout.markers if m["parent"] in frames]).reshape(-1, 3)
    if len(markers) < 2:
        return markers, LIMIT_MARGIN_M
    centre = markers.mean(0)
    axis = np.linalg.svd(markers - centre)[2][0]
    along = (markers - centre) @ axis
    reach = np.linalg.norm((markers - centre) - np.outer(along, axis), axis=1).max()
    ends = np.linspace(along.min() - AXIS_REACH_M, along.max() + AXIS_REACH_M, AXIS_CLICKS)
    return centre + np.outer(ends, axis), reach + LIMIT_MARGIN_M


def object_limit(pose: BodyPose, t: float, state, scale: float, size: tuple[int, int]) -> np.ndarray | None:
    """The pixels (h, w) within reach of an object's axis at time *t*: a thick polyline through the axis
    points, or None if the pose or the camera view does not allow one."""
    frames = pose.joint_frames(t)
    if frames is None:
        return None
    points, radius = object_axis(pose, frames)
    R, tvec = np.asarray(state.R, float), np.asarray(state.t, float).reshape(3)
    camera = points @ R.T + tvec
    if len(points) < 2 or (camera[:, 2] <= MIN_DEPTH_M).any():
        return None
    px = cv2.projectPoints(points, cv2.Rodrigues(R)[0], tvec, state.K_orig, state.dist)[0][:, 0] * scale
    thickness = max(1, int(2 * radius * state.K_orig[0, 0] * scale / camera[:, 2].mean()))
    limit = np.zeros((size[1], size[0]), np.uint8)
    cv2.polylines(limit, [px.round().astype(np.int32).reshape(-1, 1, 2)], False, 1, thickness)
    return limit.astype(bool)


def subject_points(pose: BodyPose, kind: str, t: float) -> np.ndarray:
    """World points to click for a subject at time *t*: shape (n, 3), empty if the run has no pose then."""
    frames = pose.joint_frames(t)
    if frames is None:
        return np.zeros((0, 3))
    if kind == "object":
        return object_axis(pose, frames)[0]
    out = []
    for parent, child in pose.layout.bone_pairs:
        if any(s in child for s in SKIP_JOINTS):
            continue
        a, b = frames[parent][:3, 3], frames[child][:3, 3]
        out.append((a + b) / 2)
        if child == "head":
            out.append(b + HEAD_REACH * (b - a))
    return np.array(out).reshape(-1, 3)


def project(points: np.ndarray, state, scale: float, size: tuple[int, int]) -> list[tuple[int, int]]:
    """Pixels (x, y) of *points* in a frame of *size* (w, h) scaled by *scale* from the native one;
    only points in front of the camera and inside the image."""
    if not len(points):
        return []
    R, t = np.asarray(state.R, float), np.asarray(state.t, float).reshape(3)
    depth = (points @ R.T + t)[:, 2]
    px, _ = cv2.projectPoints(points, cv2.Rodrigues(R)[0], t, state.K_orig, state.dist)
    w, h = size
    return [(int(x * scale), int(y * scale)) for (x, y), z in zip(px[:, 0], depth)
            if z > MIN_DEPTH_M and EDGE_PX <= x * scale < w - EDGE_PX and EDGE_PX <= y * scale < h - EDGE_PX]


def seed_times(subjects: list[SeedSubject], poses: dict[str, BodyPose], state, native_size, t0: float, t1: float,
               ) -> list[float]:
    """Candidate seed times in [t0, t1] for one camera, best first: those with most subject points in view
    (the subject with the fewest counts first), the ones nearest the middle of the range among equals.
    Times with no point in view are left out."""
    scale = min(1.0, MAX_DIM / max(native_size))
    size = (int(native_size[0] * scale), int(native_size[1] * scale))
    scored = []
    for t in np.linspace(t0, t1, SEED_CANDIDATES):
        counts = [len(project(subject_points(poses[s.id], s.kind, t), state, scale, size)) for s in subjects]
        if sum(counts):
            scored.append(((min(counts), sum(counts)), -abs(t - (t0 + t1) / 2), float(t)))
    return [t for _, _, t in sorted(scored, reverse=True)]


def clean_seed(mask: np.ndarray) -> np.ndarray:
    """*mask* with, per label, the specks removed (components under SPECK_SHARE of the label's largest)
    and the small holes filled (background islands under HOLE_PX that do not touch the border)."""
    out = np.zeros_like(mask)
    for label in (int(v) for v in np.unique(mask) if v):
        part = (mask == label).astype(np.uint8)
        n, comp, stats, _ = cv2.connectedComponentsWithStats(part, connectivity=8)
        keep = [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= SPECK_SHARE * stats[1:, cv2.CC_STAT_AREA].max()]
        part = np.isin(comp, keep).astype(np.uint8)
        n, comp, stats, _ = cv2.connectedComponentsWithStats(1 - part, connectivity=4)
        border = set(np.unique(np.concatenate([comp[0], comp[-1], comp[:, 0], comp[:, -1]])))
        for i in range(1, n):
            if i not in border and stats[i, cv2.CC_STAT_AREA] < HOLE_PX:
                part[comp == i] = 1
        out[(part > 0) & (out == 0)] = label
    return out


def seed_mask(clicker, image: np.ndarray, clicks: dict[int, list[tuple[int, int]]],
              limits: dict[int, np.ndarray]) -> np.ndarray:
    """The labelled seed mask SAM2 gives for positive *clicks* by label (later labels win overlaps),
    with the pixels of a label outside its entry in *limits* removed."""
    clicker.set_image(image)
    mask = np.zeros(image.shape[:2], np.uint8)
    for label, points in clicks.items():
        for x, y in points:
            mask = clicker.push_point(label, x, y, True)
    mask = mask.copy()
    for label, limit in limits.items():
        mask[(mask == label) & ~limit] = 0
    return clean_seed(mask)


def propagate(video_path: str, ledger, seed_ordinal: int, mask: np.ndarray, names: list[str], first: int, last: int,
              store: Callable[[list], None], model=None):
    """Cutie from the seed to *first* and to *last*, passing each batch of (ordinal, PNG) to *store*;
    returns the loaded model for the next call."""
    from app.pose.cutie_worker import CutieWorker

    for direction in ("backward", "forward"):
        worker = CutieWorker(video_path, seed_ordinal, mask, names, first, last, direction,
                             max_dim=MAX_DIM, model=model, ledger=ledger)
        errors: list[str] = []
        worker.mask_ready.connect(store)
        worker.error.connect(errors.append)
        worker.run()          # in this thread: no event loop is needed
        model = worker.get_loaded_model()
        if errors:
            raise RuntimeError(f"{direction}: {errors[0]}")
    return model


def _window(conn, run_id, revision, native, video, cam, camera_label, path, state, native_size, ordered, poses,
            w0, w1, decoder, clicker, seed, run, report, model_box) -> int:
    """Seed and propagate one camera over one window of time; 1 if masks were written, else 0.

    SAM2 given a click that lands off the subject (a limb behind another, a pose off by a few cm on a thin
    limb) returns a scattered mask. The best candidates are therefore seeded in turn and the seed with the
    fewest connected pieces is propagated; one piece per subject ends the search at once.
    """
    frames = frame_range(native.timing, video, w0, w1)
    best = None
    for t_seed in seed_times(ordered, poses, state, native_size, w0, w1)[:SEED_TRIES] if frames else []:
        ordinal = int(native.timing.lookup(t_seed, video))
        image = decoder.read(ordinal)
        scale = min(1.0, MAX_DIM / max(image.shape[:2]))
        if scale < 1:
            image = cv2.resize(image, (int(image.shape[1] * scale), int(image.shape[0] * scale)))
        size = image.shape[1::-1]
        clicks = {s.label: project(subject_points(poses[s.id], s.kind, t_seed), state, scale, size) for s in ordered}
        limits = {s.label: lim for s in ordered if s.kind == "object"
                  and (lim := object_limit(poses[s.id], t_seed, state, scale, size)) is not None}
        mask = seed(clicker, image, clicks, limits)
        present = {int(v) for v in np.unique(mask)} - {0}
        pieces = sum(cv2.connectedComponents((mask == label).astype(np.uint8))[0] - 1 for label in present)
        if present and (best is None or pieces < best[0]):
            best = (pieces, t_seed, ordinal, mask, clicks, present)
        if present and pieces <= len(present):
            break
    if best is None:
        report(f"{camera_label} {w0:.1f}-{w1:.1f} s: no subject in view, skipped")
        return 0
    pieces, t_seed, ordinal, mask, clicks, present = best
    names = [""] * max(present)
    for s in ordered:
        if s.label in present:
            names[s.label - 1] = s.name
    report(f"{camera_label} {w0:.1f}-{w1:.1f} s: seed at {t_seed:.2f} s frame {ordinal}, clicks "
           + ", ".join(f"{s.name} {len(clicks[s.label])}" for s in ordered)
           + f"; masked " + ", ".join(s.name for s in ordered if s.label in present) + f" in {pieces} pieces")

    def store(batch):
        for frame, blob in batch:
            native.write(conn, run_id, video, frame, revision, blob)
        conn.commit()

    model_box[0] = run(path, native.ledgers[video], ordinal, mask, names, *frames, store, model_box[0])
    return 1


def seg_from_pose(
    conn: sqlite3.Connection, subjects: list[SeedSubject], start: float, end: float, *,
    trial_id: str | None = None, name: str | None = None, skip_cameras: tuple[str, ...] = (),
    seed_every: float = SEED_EVERY_S, clicker=None, seed: Callable = seed_mask, run: Callable = propagate,
    report: Callable[[str], None] = lambda _line: None,
    progress: Callable[[int, int], None] | None = None, cancelled: Callable[[], bool] | None = None,
) -> str:
    """Make a segmentation run over [*start*, *end*] s of the poses of *subjects*; returns its id.

    The range is cut into windows of about *seed_every* seconds (0: one window); each camera is seeded
    and propagated per window, so a mask that drifts is corrected at the next seed.

    Raises ValueError for a capture that is not timed by a policy time map or whose poses differ in
    timing, and for a camera set in which no subject can be seeded.

    *progress* is called with (windows done, windows in all, over all cameras) before each window;
    *cancelled* is asked before each and a true answer raises :class:`posetrak.markers.calibrate.Cancelled`
    after the run's rows are removed.
    """
    from posetrak.markers.calibrate import Cancelled

    from app.setup.review_frame_reader import ReviewDecoder

    poses = {s.id: BodyPose(conn, s.pose_run) for s in subjects}
    configs = {conn.execute("SELECT sync_config_id FROM tracking_runs WHERE id = ?", (s.pose_run,)).fetchone()[0]
               for s in subjects}
    shots = {conn.execute(
        "SELECT dr.shot_id FROM tracking_runs tr JOIN pose_observation_sequences pos ON pos.id = tr.observation_sequence_id"
        " JOIN detection_runs dr ON dr.id = pos.detection_run_id WHERE tr.id = ?", (s.pose_run,)).fetchone()[0]
        for s in subjects}
    if len(configs) != 1 or len(shots) != 1:
        raise ValueError("the pose runs belong to different captures or timings")
    shot_id, sync_id = shots.pop(), configs.pop()
    native: NativeMaskFrames | None = native_mask_frames(conn, sync_id)
    if native is None:
        raise ValueError("the capture is not timed by a policy time map; masks of other timings are not supported")
    states = load_camera_states(conn, shot_id)
    video_of = {v.camera_id: v.video_id for v in native.timing.policy.configuration.videos}
    label_of = {r["id"]: r["label"] for r in conn.execute("SELECT id, label FROM camera_instances")}
    path_of = {r["id"]: r["file_path"] for r in conn.execute("SELECT id, file_path FROM capture_videos")}
    size_of = {r["id"]: (r["w"], r["h"]) for r in conn.execute(
        "SELECT cv.id, COALESCE(ic.image_width, cm.width_px) AS w, COALESCE(ic.image_height, cm.height_px) AS h "
        "FROM capture_videos cv LEFT JOIN camera_modes cm ON cm.id = cv.camera_mode_id "
        "LEFT JOIN intrinsics_calibrations ic ON ic.id = cv.intrinsics_calibration_id WHERE cv.shot_id = ?", (shot_id,))}
    cameras = [(cam, video_of[cam]) for cam in states if cam in video_of
               and not any(s in label_of[cam] for s in skip_cameras)]

    if clicker is None:
        from app.pose.cutie_click_controller import ClickController
        clicker = ClickController()
        if not clicker.available:
            raise RuntimeError("SAM2 is not available in this environment")

    run_id = generate_id()
    conn.execute(
        "INSERT INTO seg_quality_runs (id, shot_id, trial_id, time_start_s, time_end_s, created_at, quality_source, "
        "erosion_px, name, frame_identity) VALUES (?, ?, ?, ?, ?, ?, 'pose-seeded', 5, ?, ?)",
        (run_id, shot_id, trial_id, start, end, datetime.datetime.now(datetime.timezone.utc).isoformat(), name,
         FrameIdentity.NATIVE_ORDINAL))
    conn.commit()
    revision = open_revision(conn, run_id, note="seg from-pose")
    ordered = sorted(subjects, key=lambda s: (s.kind == "object", s.label))     # objects over the person
    seeded = steps = 0
    model_box: list = [None]
    count = max(1, round((end - start) / seed_every)) if seed_every > 0 else 1
    windows = [(start + (end - start) * k / count, start + (end - start) * (k + 1) / count) for k in range(count)]
    try:
        for cam, video in cameras:
            decoder = ReviewDecoder(path_of[video], native.ledgers[video])
            try:
                for w0, w1 in windows:
                    if cancelled and cancelled():
                        raise Cancelled()
                    if progress:
                        progress(steps, len(cameras) * len(windows))
                    steps += 1
                    seeded += _window(conn, run_id, revision, native, video, cam, label_of[cam], path_of[video],
                                      states[cam], size_of[video], ordered, poses, w0, w1, decoder, clicker, seed,
                                      run, report, model_box)
            finally:
                decoder.close()
        if not seeded:
            raise ValueError("no camera shows a subject")
        close_revision(conn, run_id, revision)
    except BaseException:
        discard_revision(conn, run_id, revision)
        conn.execute("DELETE FROM seg_mask_revisions WHERE seg_quality_run_id = ?", (run_id,))
        conn.execute("DELETE FROM seg_quality_runs WHERE id = ?", (run_id,))
        conn.commit()
        raise
    return run_id
