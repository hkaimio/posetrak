# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""Markerless body calibration: body dimensions and a keypoint model from a calibration trial.

Design: ``docs/roadmap/features/subject-calibration/design.md`` (3.2). No tracking run is needed:

1. **Triangulation.** Per grid frame and keypoint, :func:`posetrak.subject.triangulate.robust_triangulate`
   over the cameras whose detection passes the confidence threshold.
2. **Medians.** Per dimension, the median over the trial of a distance between keypoints, and the range
   of the medians of 5 s chunks as its spread. A dimension is a scale of some joint offsets of the base
   skeleton (:data:`DIMENSIONS`); the median keypoint distance is turned into that scale by solving for
   the scale at which the base skeleton's rest pose, with its nominal keypoint offsets, has that distance.
3. **Bundle adjustment** (optional, :func:`bundle_adjust`). On a subsample of frames: per-frame poses
   (every joint a ball joint), the dimension scales and every keypoint's offset in its joint's frame, on
   the 2D keypoints, with a Cauchy loss. Offsets have a prior at the base skeleton's nominal offsets; the
   component along the bone keeps a tight prior unless the trial bends that joint, since without bending
   it cannot be told from the parent bone's length. Starts from the medians.
4. **Keypoint model.** Each keypoint's offset in its joint's frame, and per azimuth bin of the camera
   around the person (8 bins of 45 degrees, bin 0 the person facing the camera) the median offset
   (shift) of that camera's ray from the point the other cameras triangulate, and its spread, in a body
   frame (x to the person's left, y forward, z up: world z when the world frame has a floor, else the
   person's median trunk direction).

Units are metres and undistorted pixels.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass, field

import cv2
import numpy as np
import yaml
from scipy.optimize import brentq, least_squares
from scipy.sparse import coo_matrix
from scipy.spatial.transform import Rotation

from posetrak.db.scale_skeleton import _dump_yaml
from posetrak.subject.triangulate import robust_triangulate

N_BINS = 8


def _rest_rotation(zyx) -> np.ndarray:
    """A joint's rest orientation, ZYX Euler angles [z, y, x], as the skeleton loader reads it (Rx Ry Rz)."""
    z, y, x = zyx or (0.0, 0.0, 0.0)
    return (Rotation.from_euler("x", x) * Rotation.from_euler("y", y) * Rotation.from_euler("z", z)).as_matrix()


@dataclass(frozen=True)
class Dimension:
    """A body dimension: a scale of the offsets of ``joints`` (whole vector, or only y for a spine chain).

    ``keypoints`` are the two ends measured on the trial and ``joint_ends`` the two ends of the length
    reported in joint space; each end is the mean of the points named.
    """

    name: str
    joints: tuple[str, ...]
    mode: str  # "vec" | "y"
    keypoints: tuple[tuple[str, ...], tuple[str, ...]]
    joint_ends: tuple[tuple[str, ...], tuple[str, ...]]


def _limb(name: str, child: str, kp_a: str, kp_b: str, j_a: str) -> Dimension:
    return Dimension(name, (child,), "vec", ((kp_a,), (kp_b,)), ((j_a,), (child,)))


# Solved in this order: a later dimension's rest distance may depend on an earlier one.
DIMENSIONS: tuple[Dimension, ...] = (
    _limb("femur.L", "shin.L", "LeftLeg", "LeftShin", "thigh.L"),
    _limb("femur.R", "shin.R", "RightLeg", "RightShin", "thigh.R"),
    _limb("shin.L", "foot.L", "LeftShin", "LeftFoot", "shin.L"),
    _limb("shin.R", "foot.R", "RightShin", "RightFoot", "shin.R"),
    _limb("upper_arm.L", "forearm.L", "LeftArm", "LeftForeArm", "upper_arm.L"),
    _limb("upper_arm.R", "forearm.R", "RightArm", "RightForeArm", "upper_arm.R"),
    _limb("forearm.L", "hand.L", "LeftForeArm", "LeftHand", "forearm.L"),
    _limb("forearm.R", "hand.R", "RightForeArm", "RightHand", "forearm.R"),
    Dimension("shoulder_width", ("upper_arm.L", "upper_arm.R"), "vec",
              (("LeftArm",), ("RightArm",)), (("upper_arm.L",), ("upper_arm.R",))),
    Dimension("hip_width", ("thigh.L", "thigh.R"), "vec",
              (("LeftLeg",), ("RightLeg",)), (("thigh.L",), ("thigh.R",))),
    Dimension("torso", ("spine1", "spine2", "shoulder.L", "shoulder.R"), "y",
              (("LeftLeg", "RightLeg"), ("LeftShoulder", "RightShoulder")),
              (("thigh.L", "thigh.R"), ("shoulder.L", "shoulder.R"))),
    Dimension("neck_head", ("neck1", "neck2", "head"), "y",
              (("LeftShoulder", "RightShoulder"), ("Head",)), (("shoulder.L", "shoulder.R"), ("head",))),
)

# Left/right keypoint pairs, for injected swaps in robustness tests and for the left/right differences.
LR_PAIRS = (("LeftShoulder", "RightShoulder"), ("LeftArm", "RightArm"), ("LeftForeArm", "RightForeArm"),
            ("LeftHand", "RightHand"), ("LeftHandIndex1", "RightHandIndex1"),
            ("LeftHandPinky1", "RightHandPinky1"), ("LeftLeg", "RightLeg"), ("LeftShin", "RightShin"),
            ("LeftFoot", "RightFoot"), ("LeftToeBase", "RightToeBase"), ("LeftToeEnd", "RightToeEnd"),
            ("LeftEye", "RightEye"))


# ---------------------------------------------------------------------------
# Input: cameras and keypoints
# ---------------------------------------------------------------------------

@dataclass
class Cameras:
    ids: list[str]  # camera_instances.id
    labels: list[str]
    K: np.ndarray  # (C, 3, 3)
    dist: np.ndarray  # (C, 4)
    R: np.ndarray  # (C, 3, 3) world to camera
    t: np.ndarray  # (C, 3)
    P: np.ndarray  # (C, 3, 4) to undistorted pixels

    @property
    def centres(self) -> np.ndarray:
        return -np.einsum("cji,cj->ci", self.R, self.t)

    def subset(self, keep: list[int]) -> "Cameras":
        return Cameras([self.ids[i] for i in keep], [self.labels[i] for i in keep],
                       self.K[keep], self.dist[keep], self.R[keep], self.t[keep], self.P[keep])


def load_cameras(session_db: str, extrinsic_calibration_id: str, session_id: str) -> Cameras:
    from posetrak.db.load_session import load_cameras_from_session

    cams = load_cameras_from_session(session_db, extrinsic_calibration_id, session_id)
    if not cams:
        raise ValueError(f"no cameras in extrinsic calibration {extrinsic_calibration_id}")
    return Cameras([c["camera_instance_id"] for c in cams], [c["label"] for c in cams],
                   np.stack([c["K"] for c in cams]), np.stack([c["dist"] for c in cams]),
                   np.stack([c["R"] for c in cams]), np.stack([np.ravel(c["t"]) for c in cams]),
                   np.stack([c["P"] for c in cams]))


@dataclass
class TrialKeypoints:
    """Keypoints on a time grid: ``xy`` (T, C, K, 2) undistorted pixels (NaN where absent), ``conf`` (T, C, K)."""

    times: np.ndarray
    xy: np.ndarray
    conf: np.ndarray
    names: list[str]  # keypoint name without the model prefix ("LeftLeg")

    def subset(self, frames=slice(None), cameras=slice(None)) -> "TrialKeypoints":
        return TrialKeypoints(self.times[frames], self.xy[frames][:, cameras], self.conf[frames][:, cameras],
                              self.names)


def load_keypoints(conn: sqlite3.Connection, sequence_id: str, person_id: int, cams: Cameras,
                   t0: float, t1: float, fps: float = 120.0) -> TrialKeypoints:
    """Body keypoints of one person of a sequence, with its keypoint edits applied.

    Each camera's detection nearest to a grid time (step 1/fps from t0) within half a step is used.
    """
    names = [r[0].split(":", 1)[-1] for r in conn.execute(
        "SELECT name FROM pose_sequence_keypoints WHERE sequence_id = ? AND obs_source = 'body' "
        "ORDER BY keypoint_idx", (sequence_id,))]
    if not names:
        raise ValueError(f"sequence {sequence_id} has no keypoint manifest")
    undistorted = conn.execute("SELECT pixels_are_undistorted FROM pose_observation_sequences WHERE id = ?",
                               (sequence_id,)).fetchone()[0]
    K = len(names)
    times = np.arange(t0, t1, 1.0 / fps)
    xy = np.full((len(times), len(cams.ids), K, 2), np.nan)
    conf = np.zeros((len(times), len(cams.ids), K))
    for ci, cam_id in enumerate(cams.ids):
        rows = conn.execute(
            "SELECT o.timestamp_s, o.kp_blob, e.kp_blob, e.kp_mask FROM pose_observations o "
            "LEFT JOIN pose_observation_edits e ON e.sequence_id = o.sequence_id "
            "AND e.camera_instance_id = o.camera_instance_id AND e.video_frame = o.video_frame "
            "WHERE o.sequence_id = ? AND o.camera_instance_id = ? AND o.source = 'body' AND o.person_id = ? "
            "AND o.timestamp_s >= ? AND o.timestamp_s < ? ORDER BY o.timestamp_s",
            (sequence_id, cam_id, person_id, t0 - 1.0 / fps, t1 + 1.0 / fps)).fetchall()
        if not rows:
            continue
        ts = np.array([r[0] for r in rows])
        kp = np.stack([np.frombuffer(bytes(r[1]), "<f4").reshape(-1, 3)[:K] for r in rows]).astype(float)
        for i, r in enumerate(rows):
            if r[2] is None:
                continue
            edit = np.frombuffer(bytes(r[2]), "<f4").reshape(-1, 3)
            bits = np.unpackbits(np.frombuffer(bytes(r[3]), np.uint8), bitorder="little")
            for k in np.flatnonzero(bits[: min(K, len(edit))]):
                kp[i, k] = (0.0, 0.0, 0.0) if edit[k, 2] != 0 else (edit[k, 0], edit[k, 1], 1.0)
        idx = np.clip(np.searchsorted(ts, times), 1, max(len(ts) - 1, 1))
        idx = np.where(np.abs(ts[idx - 1] - times) < np.abs(ts[np.minimum(idx, len(ts) - 1)] - times), idx - 1,
                       np.minimum(idx, len(ts) - 1))
        ok = np.abs(ts[idx] - times) <= 0.5 / fps
        pts = kp[idx[ok], :, :2]
        if not undistorted and len(pts):
            pts = cv2.undistortPoints(pts.reshape(-1, 1, 2), cams.K[ci], cams.dist[ci],
                                      P=cams.K[ci]).reshape(pts.shape)
        xy[ok, ci] = pts
        conf[ok, ci] = kp[idx[ok], :, 2]
    return TrialKeypoints(times, xy, conf, names)


# ---------------------------------------------------------------------------
# Triangulation
# ---------------------------------------------------------------------------

def triangulate_keypoints(kp: TrialKeypoints, cams: Cameras, names: list[str], min_conf=None,
                          gate_px: float = 50.0) -> np.ndarray:
    """(T, len(names), 3) triangulated positions of the named keypoints."""
    ki = [kp.names.index(n) for n in names]
    xy = kp.xy[:, :, ki].transpose(0, 2, 1, 3).reshape(-1, len(cams.ids), 2)
    thr = np.array([(min_conf or {}).get(n, 0.1) for n in names])
    use = (kp.conf[:, :, ki] > thr).transpose(0, 2, 1).reshape(-1, len(cams.ids)) & np.isfinite(xy[..., 0])
    X = robust_triangulate(xy, use, cams.P, gate_px)
    return X.reshape(len(kp.times), len(names), 3)


# ---------------------------------------------------------------------------
# Skeleton model: forward kinematics with every joint a ball joint
# ---------------------------------------------------------------------------

class BodyModel:
    """The joints of a skeleton that carry the keypoints of one pose model, and those keypoints."""

    def __init__(self, skeleton: dict, model: str, available: set[str]):
        by_name = {j["name"]: j for j in skeleton["joints"]}
        self.markers = [m for m in skeleton["markers"] if str(m.get("landmark", "")).startswith(model + ":")
                        and m["landmark"].split(":", 1)[1] in available]
        need: list[str] = []

        def visit(name):
            if name and name not in need:
                visit(by_name[name].get("parent"))
                need.append(name)

        for m in self.markers:
            visit(m["parent"])
        for d in DIMENSIONS:
            for end in d.joint_ends:
                for name in end:
                    if name in by_name:
                        visit(name)
        self.joints = need
        self.index = {n: i for i, n in enumerate(need)}
        self.parent = np.array([self.index.get(by_name[n].get("parent"), -1) for n in need])
        self.offset = np.array([by_name[n].get("offset") or [0.0, 0.0, 0.0] for n in need], float)
        self.orient = np.stack([_rest_rotation(by_name[n].get("orientation")) for n in need])
        tips = np.array([by_name[n].get("bone_tip_offset") or [0.0, 1.0, 0.0] for n in need], float)
        self.bone_axis = tips / np.maximum(np.linalg.norm(tips, axis=1, keepdims=True), 1e-9)
        self.names = [m["landmark"].split(":", 1)[1] for m in self.markers]
        self.mparent = np.array([self.index[m["parent"]] for m in self.markers])
        self.moffset = np.array([m["offset"] for m in self.markers], float)
        self.dims = [d for d in DIMENSIONS if all(j in self.index for j in d.joints)
                     and all(n in self.names for end in d.keypoints for n in end)]
        self.min_conf = {m["landmark"].split(":", 1)[1]: m["confidence_threshold"] for m in self.markers
                         if m.get("confidence_threshold") is not None}

    def scaled_offsets(self, scales: np.ndarray) -> np.ndarray:
        off = self.offset.copy()
        for d, s in zip(self.dims, scales):
            for name in d.joints:
                off[self.index[name], :] *= (s, s, s) if d.mode == "vec" else (1.0, s, 1.0)
        return off

    def fk(self, root: np.ndarray, local: np.ndarray, off: np.ndarray):
        """root (T, 3), local rotations (T, J, 3, 3) including the rest orientation -> positions, rotations."""
        T, J = local.shape[:2]
        x = np.empty((T, J, 3))
        R = np.empty((T, J, 3, 3))
        for j, p in enumerate(self.parent):
            if p < 0:
                x[:, j], R[:, j] = root, local[:, j]
            else:
                R[:, j] = R[:, p] @ local[:, j]
                x[:, j] = x[:, p] + R[:, p] @ off[j]
        return x, R

    def marker_positions(self, x, R, moff) -> np.ndarray:
        return x[:, self.mparent] + np.einsum("tmij,mj->tmi", R[:, self.mparent], moff)

    def rest(self, scales: np.ndarray, moff: np.ndarray | None = None):
        x, R = self.fk(np.zeros((1, 3)), self.orient[None], self.scaled_offsets(scales))
        return x[0], self.marker_positions(x, R, self.moffset if moff is None else moff)[0]

    def end(self, points: np.ndarray, names: tuple[str, ...], lookup: dict[str, int]) -> np.ndarray:
        return np.mean([points[..., lookup[n], :] for n in names], axis=0)

    def rest_keypoint_lengths(self, scales: np.ndarray) -> dict[str, float]:
        """Per dimension, the distance between its keypoints in the rest pose."""
        _, m = self.rest(scales)
        lookup = {n: i for i, n in enumerate(self.names)}
        return {d.name: float(np.linalg.norm(self.end(m, d.keypoints[0], lookup) - self.end(m, d.keypoints[1], lookup)))
                for d in self.dims}

    def joint_lengths(self, scales: np.ndarray) -> dict[str, float]:
        x, _ = self.rest(scales)
        return {d.name: float(np.linalg.norm(self.end(x, d.joint_ends[0], self.index)
                                             - self.end(x, d.joint_ends[1], self.index))) for d in self.dims}


# ---------------------------------------------------------------------------
# Medians
# ---------------------------------------------------------------------------

@dataclass
class DimensionStat:
    keypoint_median: float  # m, median keypoint distance over the trial
    chunk_spread: float  # m, max - min of the medians of 5 s chunks
    frames: int


def keypoint_distances(model: BodyModel, X: np.ndarray) -> dict[str, np.ndarray]:
    """Per-frame keypoint distance of every dimension (T,), from triangulated points X (T, M, 3)."""
    lookup = {n: i for i, n in enumerate(model.names)}
    return {d.name: np.linalg.norm(model.end(X, d.keypoints[0], lookup) - model.end(X, d.keypoints[1], lookup),
                                   axis=-1) for d in model.dims}


def median_dimensions(model: BodyModel, X: np.ndarray, times: np.ndarray, chunk_s: float = 5.0):
    out = {}
    for name, dist in keypoint_distances(model, X).items():
        ok = np.isfinite(dist)
        chunks = [np.median(dist[ok & (times >= c) & (times < c + chunk_s)])
                  for c in np.arange(times[0], times[-1] - chunk_s / 2, chunk_s)
                  if (ok & (times >= c) & (times < c + chunk_s)).sum() >= 10]
        out[name] = DimensionStat(float(np.median(dist[ok])) if ok.any() else float("nan"),
                                  float(np.ptp(chunks)) if chunks else float("nan"), int(ok.sum()))
    return out


def scales_from_medians(model: BodyModel, stats: dict[str, DimensionStat]) -> np.ndarray:
    """The scale of each dimension at which the rest pose has the measured median keypoint distance.

    A keypoint offset along its bone makes the distance between two keypoints depend on the pose: the
    nominal arm keypoints sit 4 cm up the upper arm from the shoulder joint, which shortens the keypoint
    shoulder width by 8 cm with the arms out (rest pose) and by about 5 cm with the arms down, so a trial
    spent mostly with the arms down gives a joint shoulder width some 3 cm wider in this conversion than
    the trial's poses would. Converting in the trial's own poses (fitted to the keypoints with the nominal
    offsets) instead was tried on two trials of one person: it moved the joint lengths of the two trials
    up to 46 mm apart (shin 30 mm for a 4 mm difference of the keypoint medians, from knee bends in one
    trial), against at most 23 mm, and mostly under 8, in the rest pose. The rest pose is used because it
    is as repeatable as the keypoint medians; how far a nominal offset holds over poses is the keypoint
    model's open question (design 7, question 1).
    """
    scales = np.ones(len(model.dims))
    for i, d in enumerate(model.dims):
        target = stats[d.name].keypoint_median
        if not np.isfinite(target):
            continue

        def gap(s, i=i, d=d):
            trial = scales.copy()
            trial[i] = s
            return model.rest_keypoint_lengths(trial)[d.name] - target

        lo, hi = 0.5, 1.8
        if gap(lo) * gap(hi) < 0:
            scales[i] = brentq(gap, lo, hi, xtol=1e-6)
        else:
            scales[i] = lo if abs(gap(lo)) < abs(gap(hi)) else hi
    return scales


# ---------------------------------------------------------------------------
# Poses from triangulated keypoints
# ---------------------------------------------------------------------------

def _wahba(a: np.ndarray, b: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Rotations R (T, 3, 3) minimising sum w |R a - b|^2; a, b (T, N, 3), w (T, N)."""
    H = np.einsum("tn,tni,tnj->tij", w, b, a)
    U, _, Vt = np.linalg.svd(H)
    D = np.ones((len(H), 3))
    D[:, 2] = np.sign(np.linalg.det(U @ Vt))
    return np.einsum("tij,tj,tjk->tik", U, D, Vt)


def initial_poses(model: BodyModel, X: np.ndarray, off: np.ndarray, moff: np.ndarray):
    """Per-frame root position and local rotations fitted top-down to the triangulated keypoints.

    Each joint's rotation aligns its own keypoints and those of its child joints (at their rest pose
    relative to it) with their triangulated positions; a small weight on the parent's frame keeps the
    twist of a joint that its keypoints do not fix.
    """
    T, J = len(X), len(model.joints)
    ok = np.isfinite(X).all(-1)
    Xz = np.nan_to_num(X)
    children = [np.flatnonzero(model.parent == j) for j in range(J)]
    x = np.zeros((T, J, 3))
    R = np.zeros((T, J, 3, 3))
    local = np.zeros((T, J, 3, 3))
    reg = 0.05
    for j in range(J):
        p = model.parent[j]
        # Rest positions, in j's frame, of the keypoints of j and of its children.
        pts, idx = [], []
        for m in np.flatnonzero(model.mparent == j):
            pts.append(moff[m])
            idx.append(m)
        for c in children[j]:
            for m in np.flatnonzero(model.mparent == c):
                pts.append(off[c] + model.orient[c] @ moff[m])
                idx.append(m)
        Rp = np.broadcast_to(np.eye(3), (T, 3, 3)) if p < 0 else R[:, p]
        base = Rp @ model.orient[j]
        a = np.array(pts).reshape(-1, 3)
        w = ok[:, idx].astype(float) if idx else np.zeros((T, 0))
        if p < 0:
            cen = (w[..., None] * Xz[:, idx]).sum(1) / np.maximum(w.sum(1, keepdims=True), 1e-9)
            a_mean = (w[..., None] * a[None]).sum(1) / np.maximum(w.sum(1, keepdims=True), 1e-9)
            b = Xz[:, idx] - cen[:, None]
            aa = np.broadcast_to(a, (T,) + a.shape) - a_mean[:, None]
        else:
            x[:, j] = x[:, p] + Rp @ off[j]
            b = Xz[:, idx] - x[:, j, None]
            aa = np.broadcast_to(a, (T,) + a.shape)
        scale = np.sqrt(max((a ** 2).sum(1).mean(), 1e-4)) if len(a) else 0.1
        aa = np.concatenate([aa, np.broadcast_to(np.eye(3) * scale, (T, 3, 3))], 1)
        b = np.concatenate([b, base.transpose(0, 2, 1) * scale], 1)
        w = np.concatenate([w, np.full((T, 3), reg)], 1)
        R[:, j] = _wahba(aa, b, w)
        if p < 0:
            x[:, j] = cen - np.einsum("tij,tj->ti", R[:, j], a_mean)
        local[:, j] = Rp.transpose(0, 2, 1) @ R[:, j]
    return x[:, 0], local


def bend_ranges(model: BodyModel, local: np.ndarray) -> np.ndarray:
    """Per joint, the p5-p95 range (degrees) of the angle between its bone and its parent's bone."""
    out = np.zeros(len(model.joints))
    for j, p in enumerate(model.parent):
        if p < 0:
            continue
        d = np.einsum("tij,j->ti", local[:, j], model.bone_axis[j]) @ model.bone_axis[p]
        ang = np.degrees(np.arccos(np.clip(d, -1, 1)))
        out[j] = np.ptp(np.nanpercentile(ang, [5, 95]))
    return out


# ---------------------------------------------------------------------------
# Bundle adjustment
# ---------------------------------------------------------------------------

@dataclass
class BundleSettings:
    sigma_px: float = 10.0  # keypoint detection noise; the Cauchy loss scale is one sigma
    sigma_offset: float = 0.03  # prior of an offset across its bone, m
    sigma_along_fixed: float = 0.002  # prior of an offset along its bone when the joint is not bent, m
    # Prior of a joint rotation against its initial pose, rad: only bounds a twist no keypoint fixes. A tight
    # prior (0.5 rad) pulls every frame towards the initial pose and biased lengths by 20 mm on exact data.
    sigma_rotation: float = 3.0
    min_bend_deg: float = 30.0  # bend range (p5-p95) above which the along-bone offset is fitted
    # 200 frames spread over the trial; the lengths change by less than 3 mm after 20 evaluations.
    max_frames: int = 200
    max_nfev: int = 25
    loss: str = "cauchy"  # "cauchy" or "linear" (least squares, for comparison only)


@dataclass
class BundleResult:
    scales: np.ndarray
    moffset: np.ndarray
    along_fitted: np.ndarray  # (M,) bool
    frames: int
    observations: int
    nfev: int
    status: int  # scipy.optimize.least_squares status: 0 when it stopped at max_nfev
    cost: float
    keypoints: np.ndarray  # (frames, M, 3) the fitted model's keypoint positions


def bundle_adjust(model: BodyModel, kp: TrialKeypoints, cams: Cameras, X: np.ndarray, scales0: np.ndarray,
                  settings: BundleSettings = BundleSettings()) -> BundleResult:
    off0 = model.scaled_offsets(scales0)
    root0, local0 = initial_poses(model, X, off0, model.moffset)
    bends = bend_ranges(model, local0)
    good = np.flatnonzero(np.isfinite(X).all(-1).mean(1) >= 0.8)
    frames = good[np.unique(np.linspace(0, len(good) - 1, min(settings.max_frames, len(good))).astype(int))]
    T, J, M, D = len(frames), len(model.joints), len(model.markers), len(model.dims)
    ki = [kp.names.index(n) for n in model.names]
    thr = np.array([model.min_conf.get(n, 0.1) for n in model.names])
    xy = kp.xy[frames][:, :, ki]
    ok = (kp.conf[frames][:, :, ki] > thr) & np.isfinite(xy[..., 0])
    ti, ci, mi = np.nonzero(ok)
    uv = xy[ti, ci, mi]
    root_init, local_init = root0[frames], local0[frames]

    # Offset prior frame per keypoint: along its joint's bone, then two directions across it.
    Q = np.zeros((M, 3, 3))
    for m in range(M):
        a = model.bone_axis[model.mparent[m]]
        b = np.cross(a, [1.0, 0, 0] if abs(a[0]) < 0.9 else [0, 1.0, 0])
        b /= np.linalg.norm(b)
        Q[m] = [a, b, np.cross(a, b)]
    along_fitted = bends[model.mparent] >= settings.min_bend_deg
    sig = np.full((M, 3), settings.sigma_offset)
    sig[~along_fitted, 0] = settings.sigma_along_fixed

    nf = 3 + 3 * J
    G = T * nf

    def unpack(p):
        F = p[:G].reshape(T, nf)
        return F[:, :3], F[:, 3:].reshape(T, J, 3), p[G:G + D], p[G + D:].reshape(M, 3)

    def residuals(p):
        root, delta, s, moff = unpack(p)
        local = local_init @ Rotation.from_rotvec(delta.reshape(-1, 3)).as_matrix().reshape(T, J, 3, 3)
        x, R = model.fk(root, local, model.scaled_offsets(s))
        Xm = model.marker_positions(x, R, moff)[ti, mi]
        h = np.einsum("nij,nj->ni", cams.P[ci], np.concatenate([Xm, np.ones((len(Xm), 1))], 1))
        rk = (h[:, :2] / h[:, 2:3] - uv) / settings.sigma_px
        if settings.loss == "cauchy":
            # Cauchy loss on each observation's pixel distance only (the priors stay quadratic): a residual
            # r becomes r sqrt(log(1 + |r|^2)) / |r|, whose square is the Cauchy cost of r.
            n2 = (rk ** 2).sum(1, keepdims=True)
            rk = rk * np.sqrt(np.log1p(n2) / np.maximum(n2, 1e-12))
        rk = rk.ravel()
        ro = (np.einsum("mij,mj->mi", Q, moff - model.moffset) / sig).ravel()
        return np.concatenate([rk, ro, delta.ravel() / settings.sigma_rotation])

    # Sparsity: a keypoint's residual depends on its frame's root, the joints on its chain, the dimensions
    # scaling those joints and its own offset.
    chain_cols, dim_cols = [], []
    for m in range(M):
        chain, j = [], model.mparent[m]
        while j >= 0:
            chain.append(j)
            j = model.parent[j]
        chain_cols.append(np.concatenate([[0, 1, 2]] + [3 + 3 * j + np.arange(3) for j in chain]))
        names = {model.joints[j] for j in chain}
        dim_cols.append(np.array([G + i for i, d in enumerate(model.dims) if names & set(d.joints)], int))
    rows, cols = [], []
    for m in range(M):
        n = np.flatnonzero(mi == m)
        local_c = ti[n, None] * nf + chain_cols[m][None]
        glob = np.concatenate([dim_cols[m], G + D + 3 * m + np.arange(3)])
        c = np.concatenate([local_c, np.broadcast_to(glob, (len(n), len(glob)))], 1)
        for k in (0, 1):
            rows.append(np.repeat(2 * n + k, c.shape[1]))
            cols.append(c.ravel())
    r0 = 2 * len(ti)
    rows += [r0 + np.arange(3 * M).repeat(3)]
    cols += [(G + D + np.arange(3 * M).reshape(M, 3).repeat(3, 0)).ravel()]
    r1 = r0 + 3 * M
    nrot = T * J * 3
    rows.append(r1 + np.arange(nrot))
    cols.append((np.arange(T)[:, None] * nf + 3 + np.arange(J * 3)[None]).ravel())
    n_res = r1 + nrot
    S = coo_matrix((np.ones(sum(len(r) for r in rows), np.int8), (np.concatenate(rows), np.concatenate(cols))),
                   shape=(n_res, G + D + 3 * M)).tocsr()
    S.data[:] = 1

    p0 = np.zeros(G + D + 3 * M)
    p0[:G].reshape(T, nf)[:, :3] = root_init
    p0[G:G + D] = scales0
    p0[G + D:] = model.moffset.ravel()
    res = least_squares(residuals, p0, jac_sparsity=S, method="trf", x_scale="jac", max_nfev=settings.max_nfev,
                        tr_solver="lsmr")
    root, delta, s, moff = unpack(res.x)
    local = local_init @ Rotation.from_rotvec(delta.reshape(-1, 3)).as_matrix().reshape(T, J, 3, 3)
    x, R = model.fk(root, local, model.scaled_offsets(s))
    return BundleResult(s.copy(), moff.copy(), along_fitted, T, len(ti), res.nfev, res.status, float(res.cost),
                        model.marker_positions(x, R, moff))


# ---------------------------------------------------------------------------
# Keypoint model: shift and spread per view azimuth
# ---------------------------------------------------------------------------

@dataclass
class KeypointModel:
    name: str
    parent_joint: str
    offset: np.ndarray  # (3,) m in the parent joint's frame
    shift: np.ndarray  # (8, 3) m, body frame, NaN for a bin with too few samples
    spread: np.ndarray  # (8,) m, median distance from the shift
    count: np.ndarray  # (8,) samples


def person_up(model: BodyModel, X: np.ndarray) -> np.ndarray:
    """World up estimated from the person: the median direction from the hip to the shoulder keypoints.

    For a world frame without a floor. The trunk leans a few degrees on average, which is small against
    the 45 degree view bins it is used for.
    """
    lk = {n: i for i, n in enumerate(model.names)}
    trunk = (X[:, lk["LeftShoulder"]] + X[:, lk["RightShoulder"]] - X[:, lk["LeftLeg"]] - X[:, lk["RightLeg"]]) / 2
    trunk = trunk[np.isfinite(trunk).all(1)]
    up = np.median(trunk / np.linalg.norm(trunk, axis=1, keepdims=True), axis=0)
    return up / np.linalg.norm(up)


def body_frames(model: BodyModel, X: np.ndarray, up: np.ndarray) -> np.ndarray:
    """(T, 3, 3) rows: the person's left, forward and up axes, from the hip keypoints and world up."""
    lk = {n: i for i, n in enumerate(model.names)}
    left = X[:, lk["LeftLeg"]] - X[:, lk["RightLeg"]]
    left -= np.outer(left @ up, up)
    left /= np.linalg.norm(left, axis=1, keepdims=True)
    ups = np.broadcast_to(up, left.shape)
    return np.stack([left, np.cross(left, ups), ups], axis=1)


def view_residuals(model: BodyModel, kp: TrialKeypoints, cams: Cameras, up: np.ndarray, step: int = 4,
                   gate_px: float = 30.0):
    """Leave-one-camera-out offsets of each camera's ray from the other cameras' point.

    Returns per keypoint the offsets (n, 3) in the body frame and the camera azimuths (n,) in degrees
    around the person (0: the person faces the camera, 90: the camera is on the person's left).
    """
    sub = kp.subset(frames=slice(None, None, step))
    ki = [sub.names.index(n) for n in model.names]
    T, C, M = len(sub.times), len(cams.ids), len(model.names)
    X = triangulate_keypoints(sub, cams, model.names, model.min_conf)
    B = body_frames(model, X, up)
    thr = np.array([model.min_conf.get(n, 0.1) for n in model.names])
    xy = sub.xy[:, :, ki]
    seen = (sub.conf[:, :, ki] > thr) & np.isfinite(xy[..., 0])
    Kinv = np.linalg.inv(cams.K)
    offs = [[] for _ in range(M)]
    azs = [[] for _ in range(M)]
    for c in range(C):
        use = seen.copy()
        use[:, c] = False
        flat_xy = xy.transpose(0, 2, 1, 3).reshape(-1, C, 2)
        Xo = robust_triangulate(flat_xy, use.transpose(0, 2, 1).reshape(-1, C), cams.P, gate_px, min_cameras=3)
        Xo = Xo.reshape(T, M, 3)
        okm = seen[:, c] & np.isfinite(Xo[..., 0]) & np.isfinite(B[:, None, 0, 0])
        t_i, m_i = np.nonzero(okm)
        pix = np.concatenate([xy[t_i, c, m_i], np.ones((len(t_i), 1))], 1)
        d = (cams.R[c].T @ (Kinv[c] @ pix.T)).T
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        v = Xo[t_i, m_i] - cams.centres[c]
        off = cams.centres[c] + d * (v * d).sum(1, keepdims=True) - Xo[t_i, m_i]
        ob = np.einsum("nij,nj->ni", B[t_i], off)
        tocam = np.einsum("nij,nj->ni", B[t_i], cams.centres[c] - Xo[t_i, m_i])
        az = np.degrees(np.arctan2(tocam[:, 0], tocam[:, 1]))
        for m in range(M):
            s = m_i == m
            offs[m].append(ob[s])
            azs[m].append(az[s])
    return [np.concatenate(o) for o in offs], [np.concatenate(a) for a in azs]


def keypoint_models(model: BodyModel, moffset: np.ndarray, kp: TrialKeypoints, cams: Cameras, up: np.ndarray,
                    min_count: int = 50) -> list[KeypointModel]:
    offs, azs = view_residuals(model, kp, cams, up)
    out = []
    for m, name in enumerate(model.names):
        b = (((azs[m] + 180.0 / N_BINS) % 360) // (360.0 / N_BINS)).astype(int)
        shift = np.full((N_BINS, 3), np.nan)
        spread = np.full(N_BINS, np.nan)
        count = np.bincount(b, minlength=N_BINS)
        for i in range(N_BINS):
            if count[i] >= min_count:
                shift[i] = np.median(offs[m][b == i], axis=0)
                spread[i] = np.median(np.linalg.norm(offs[m][b == i] - shift[i], axis=1))
        out.append(KeypointModel(name, model.joints[model.mparent[m]], moffset[m].copy(), shift, spread, count))
    return out


# ---------------------------------------------------------------------------
# Result
# ---------------------------------------------------------------------------

def calibrated_skeleton(skeleton: dict, model: BodyModel, scales: np.ndarray, moffset: np.ndarray,
                        name: str) -> str:
    """The base skeleton with the dimensions scaled and the pose model's keypoint offsets replaced."""
    out = yaml.safe_load(yaml.safe_dump(skeleton))
    out["name"] = name
    off = model.scaled_offsets(scales)
    for j in out["joints"]:
        if j["name"] in model.index:
            j["offset"] = [float(v) for v in off[model.index[j["name"]]]]
    by_landmark = {m["landmark"]: i for i, m in enumerate(model.markers)}
    for mk in out["markers"]:
        i = by_landmark.get(mk.get("landmark"))
        if i is not None:
            mk["offset"] = [round(float(v), 5) for v in moffset[i]]
    return _dump_yaml(out)


@dataclass
class BodyCalibration:
    model: BodyModel
    stats: dict[str, DimensionStat]
    median_scales: np.ndarray
    scales: np.ndarray  # the result: median_scales, or the bundle adjustment's
    moffset: np.ndarray
    bundle: BundleResult | None
    keypoints: list[KeypointModel] = field(default_factory=list)
    up: np.ndarray | None = None  # world up used for the body frame of the keypoint model

    def lengths(self, scales: np.ndarray | None = None) -> dict[str, float]:
        return self.model.joint_lengths(self.scales if scales is None else scales)


def calibrate(skeleton: dict, kp: TrialKeypoints, cams: Cameras, model_name: str = "soma77",
              bundle: bool = False, settings: BundleSettings = BundleSettings(),
              with_keypoint_model: bool = True, gate_px: float = 50.0,
              up: np.ndarray | None = None) -> BodyCalibration:
    """``up``: the world's up axis (z when the extrinsic calibration has a floor); None estimates it from
    the person (:func:`person_up`)."""
    model = BodyModel(skeleton, model_name, set(kp.names))
    if not model.dims:
        raise ValueError(f"the skeleton has no {model_name} keypoints for any body dimension")
    X = triangulate_keypoints(kp, cams, model.names, model.min_conf, gate_px)
    stats = median_dimensions(model, X, kp.times)
    s_med = scales_from_medians(model, stats)
    ba = bundle_adjust(model, kp, cams, X, s_med, settings) if bundle else None
    scales = ba.scales if ba else s_med
    moff = ba.moffset if ba else model.moffset
    if up is None:
        up = person_up(model, X)
    kms = keypoint_models(model, moff, kp, cams, up) if with_keypoint_model else []
    return BodyCalibration(model, stats, s_med, scales, moff, ba, kms, up)


def dimension_rows(cal: BodyCalibration, default_lengths: dict[str, float]) -> list[dict]:
    """Per dimension: joint length, its spread, the left/right difference, the default and the change, in mm.

    ``unstable`` is set when the 5 s chunk medians spread over 15 mm or the two sides differ by over 3 %.
    """
    L = cal.lengths()
    rows = []
    for d in cal.model.dims:
        st = cal.stats[d.name]
        other = d.name[:-1] + ("R" if d.name.endswith(".L") else "L") if d.name[-2:] in (".L", ".R") else None
        lr = (L[d.name] - L[other]) if other in L else None
        rows.append({
            "dimension": d.name,
            "length_mm": round(L[d.name] * 1000, 1),
            "keypoint_median_mm": round(st.keypoint_median * 1000, 1),
            "chunk_spread_mm": round(st.chunk_spread * 1000, 1),
            "left_right_mm": None if lr is None else round(lr * 1000, 1),
            "default_mm": round(default_lengths[d.name] * 1000, 1),
            "change_mm": round((L[d.name] - default_lengths[d.name]) * 1000, 1),
            "frames": st.frames,
            "unstable": bool(st.chunk_spread > 0.015 or (lr is not None and abs(lr) > 0.03 * L[d.name])),
        })
    return rows


def keypoint_rows(cal: BodyCalibration) -> list[dict]:
    """Per keypoint: its offset and the change from the base skeleton's (mm), and its worst view bin."""
    rows = []
    for m, k in enumerate(cal.keypoints):
        worst = int(np.nanargmax(k.spread)) if np.isfinite(k.spread).any() else None
        rows.append({
            "keypoint": k.name,
            "parent_joint": k.parent_joint,
            "offset_mm": [round(float(v) * 1000, 1) for v in k.offset],
            "offset_change_mm": round(float(np.linalg.norm(k.offset - cal.model.moffset[m])) * 1000, 1),
            "along_bone_fitted": bool(cal.bundle.along_fitted[m]) if cal.bundle else False,
            "worst_bin": worst,
            "worst_bin_spread_mm": None if worst is None else round(float(k.spread[worst]) * 1000, 1),
            "worst_bin_shift_mm": None if worst is None else [round(float(v) * 1000, 1) for v in k.shift[worst]],
        })
    return rows


# ---------------------------------------------------------------------------
# Storage: subject_calibrations (kind 'body') and subject_keypoint_models
# ---------------------------------------------------------------------------

def store_keypoint_models(conn: sqlite3.Connection, calibration_id: str, models: list[KeypointModel],
                          pose_model: str = "soma77") -> None:
    """One ``subject_keypoint_models`` row per keypoint of a body result."""
    with conn:
        conn.executemany(
            "INSERT INTO subject_keypoint_models (calibration_id, landmark, parent_joint, offset_x, offset_y, "
            "offset_z, view_shift, view_spread) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            [(calibration_id, f"{pose_model}:{k.name}", k.parent_joint, *(float(v) for v in k.offset),
              k.shift.astype("<f4").tobytes(), k.spread.astype("<f4").tobytes()) for k in models])


def load_keypoint_models(conn: sqlite3.Connection, calibration_id: str) -> list[KeypointModel]:
    rows = conn.execute("SELECT landmark, parent_joint, offset_x, offset_y, offset_z, view_shift, view_spread "
                        "FROM subject_keypoint_models WHERE calibration_id = ? ORDER BY rowid",
                        (calibration_id,)).fetchall()
    nan = np.full(N_BINS, np.nan)
    return [KeypointModel(r[0].split(":", 1)[-1], r[1], np.array(r[2:5], float),
                          np.frombuffer(r[5], "<f4").reshape(N_BINS, 3).astype(float) if r[5] else np.full((N_BINS, 3), np.nan),
                          np.frombuffer(r[6], "<f4").astype(float) if r[6] else nan.copy(), np.zeros(N_BINS, int))
            for r in rows]


def body_calibration_of_skeleton(conn: sqlite3.Connection, skeleton_id: str) -> str | None:
    """The newest body result that produced *skeleton_id* (measured or used), or None."""
    row = conn.execute("SELECT id FROM subject_calibrations WHERE kind = 'body' AND skeleton_id = ? "
                       "ORDER BY created_at DESC, rowid DESC LIMIT 1", (skeleton_id,)).fetchone()
    return row[0] if row else None
