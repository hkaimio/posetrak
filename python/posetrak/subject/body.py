# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""Markerless body calibration: body dimensions and a keypoint model from a calibration trial.

Design: ``docs/roadmap/features/subject-calibration/design.md`` (3.2). No tracking run is needed:

1. **Triangulation.** Per grid frame and keypoint, :func:`posetrak.subject.triangulate.robust_triangulate`
   over the cameras whose detection passes the confidence threshold.
2. **Medians.** Per dimension, the median over the trial of a distance between keypoints, the range
   of the medians of 5 s chunks as its spread, and from their standard deviation the uncertainty of the
   trial's median. A dimension is a scale of some joint offsets of the base
   skeleton (:data:`DIMENSIONS`); the median keypoint distance is turned into that scale by solving for
   the scale at which the base skeleton's rest pose, with its nominal keypoint offsets, has that distance.
3. **Keypoint model.** Each keypoint's offset in its joint's frame, and per azimuth bin of the camera
   around the person (8 bins of 45 degrees, bin 0 the person facing the camera) the median offset
   (shift) of that camera's ray from the point the other cameras triangulate, and its spread, in a body
   frame (x to the person's left, y forward, z up: world z when the world frame has a floor, else the
   person's median trunk direction).

The keypoints alone do not determine a joint refinement of dimensions and offsets (each keypoint moves
20-70 mm with the view, so the split between bone length and offset follows the noise), so there is none.

Units are metres and undistorted pixels.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass, field

import numpy as np
import yaml
from scipy.optimize import brentq
from scipy.spatial.transform import Rotation

from posetrak.db.intrinsics import undistort_pixels
from posetrak.db.scale_skeleton import _dump_yaml
from posetrak.subject.shoulder import ShoulderFit, fit_shoulders
from posetrak.subject.triangulate import robust_triangulate

N_BINS = 8
# A dimension whose ratio to the reference skeleton's departs more than this from the other dimensions'
# median ratio is flagged. A person's proportions differ from a default skeleton's by more than one scale:
# with the functional shoulder centre, one person's shoulder width came out 14-19 % and torso 8-16 % under
# the median ratio on two calibration trials (long arms, a narrow girdle against the default's 37.5 cm),
# and 15 % flagged those and the 32 cm upper arms the nominal elbow offset gave. 20 % passes them and
# still catches a dimension off by a fifth.
PROPORTION_LIMIT = 0.20
# Keypoints at the root of a limb. They ride the shoulder girdle more than the upper arm, so a nominal offset
# along the bone, measured with the arms in one direction, points sideways in the rest pose and is added to
# the body's width. The shoulder width takes them as the joint centre, and so does the written skeleton.
# The limb lengths keep the nominal offset, which holds over the arm poses that dominate a trial.
LIMB_ROOTS = ("LeftArm", "RightArm")
# Elbow keypoints. Their offset along the forearm decides both the upper arm and the forearm, so the limb
# lengths and the written skeleton take the same one: the nominal offset of the default skeleton, or the
# chain fit's ("functional", below).
ELBOW_KEYPOINTS = ("LeftForeArm", "RightForeArm")
# Where the shoulder joint centre comes from. "functional" (the default) takes the chain fit of
# :mod:`posetrak.subject.shoulder` for the shoulder width and the offsets of the arm keypoints along the upper
# arm and of the elbow keypoints along the forearm; the upper arms and forearms are converted from their
# straight-elbow medians (STRAIGHT_ELBOW_DEG) with those offsets. "keypoint" takes the arm keypoints as the
# centre (LIMB_ROOTS) and the nominal offsets; it is also used when the trial gives no fit. The nominal offsets put the elbow keypoint 2.3 cm
# proximal of the joint and the arm keypoint 4.1 cm proximal of the shoulder joint, while the fit puts
# both 1-3 cm distal; the nominal upper arms come out 2-3 cm short and the forearms 3 cm short (see the
# shoulder module for the check against balls on the epicondyles and styloids). The width is the fit's
# too, so that the upper arm starts where the skeleton's shoulder joint is. It is 1.5-2.5 cm narrower than
# the keypoint width (the arm keypoints sit on the deltoid, lateral of the joint with the arms down, where
# the keypoint width is widest), and repeated to 0.6 cm on two trials of one person against 1.3 cm for
# the keypoint width.
SHOULDER_CENTRES = ("keypoint", "functional")
# The upper arm and forearm medians are taken over the frames whose elbow keypoint angle (arm, elbow, wrist
# keypoints) is under STRAIGHT_ELBOW_DEG from straight, when the trial has MIN_STRAIGHT_FRAMES of them. The
# elbow keypoint does not stay at one place on the forearm: on a calibration trial both its distance from
# the arm keypoint and from the wrist keypoint fell by 1-2 cm from a straight elbow to one bent past 90
# degrees (the chain fit over bins of the bend puts it 3 cm distal of the joint at 20-45 degrees and 1-1.5 cm
# proximal past 45), and two thirds of the frames bent the elbow more than 20 degrees. Converted in the
# straight rest pose, the whole-trial medians made the straight arm, arm keypoint to wrist keypoint,
# 0.3-0.9 cm shorter than the person's, and with the arm hanging straight the tracker lowered the shoulder by
# 1.5-2.6 cm (the shoulder ball predicted that far below its dots) to reach the wrist. Only a straight arm
# needs the full length: with the elbow bent, the elbow's angle takes up the difference.
STRAIGHT_ELBOW_DEG = 20.0
MIN_STRAIGHT_FRAMES = 240
ARM_LIMBS = {"upper_arm.L": "Left", "forearm.L": "Left", "upper_arm.R": "Right", "forearm.R": "Right"}
# Knee and ankle keypoints, per side. The calibration takes them as the knee and ankle joint centres (only
# their sideways offset kept, see :meth:`BodyModel.place_leg_joints_at_keypoints`), for the femur and shin
# lengths and in the written skeleton. The nominal offsets put the knee keypoint 5.7 cm and the ankle keypoint
# 9-10 cm above their joints. On a trial with balls on both malleoli and both sides of the knee, the ankle
# keypoint sat within 0.5 cm of the malleoli's midpoint along the shin, and standing it was 10 cm above the
# floor against 8.5 cm taped to the outer ankle bone; the knee keypoint stood 52-54 cm high against 52 cm
# taped to the knee joint line. Its distance from the knee keypoint did not change with the ankle's flexion
# (41-43 cm over 50 degrees), which a keypoint 10 cm off the ankle joint on the foot would. With the nominal
# offsets the shin came out 46.5 cm against 42.5 cm, the ankle joint 5-10 cm too low and the femur 6 cm too
# long.
LEG_KEYPOINTS = (("LeftShin", "LeftFoot"), ("RightShin", "RightFoot"))
# Keypoints on the body's midline, and left/right pairs other than the arms and hands. In the rest pose the
# calibration puts the midline keypoints on their joint's sagittal plane and the pairs at mirror-image
# sideways places (:meth:`BodyModel.centre_sideways_offsets`), as the catalog does. Older nominal offsets
# had all of them, both legs alike, 1.4-3.3 cm (mean 2.7) toward the subject's right of their joints. On a
# trial with balls on the sacrum, both ASIS, both sides of each knee and both malleoli, the balls' pair
# midpoints sat 2-4 cm to the subject's right of the posed joints, and the ankle keypoint at the malleoli's
# midpoint to within 1 cm sideways, so the shift was the offsets' and not the body's.
MIDLINE_KEYPOINTS = ("Hips", "Spine1", "Spine2", "Chest", "Neck1", "Neck2", "Head", "HeadEnd", "Jaw")
SIDE_PAIRS = (("LeftEye", "RightEye"), ("LeftLeg", "RightLeg"), ("LeftShin", "RightShin"),
              ("LeftFoot", "RightFoot"), ("LeftToeBase", "RightToeBase"), ("LeftToeEnd", "RightToeEnd"))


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
    K: np.ndarray  # (C, 3, 3) of the undistorted image
    dist: np.ndarray  # (C, n)
    R: np.ndarray  # (C, 3, 3) world to camera
    t: np.ndarray  # (C, 3)
    P: np.ndarray  # (C, 3, 4) to undistorted pixels
    K_orig: np.ndarray  # (C, 3, 3) of the raw image
    fisheye: np.ndarray  # (C,) bool

    @property
    def centres(self) -> np.ndarray:
        return -np.einsum("cji,cj->ci", self.R, self.t)

    def subset(self, keep: list[int]) -> "Cameras":
        return Cameras([self.ids[i] for i in keep], [self.labels[i] for i in keep],
                       self.K[keep], self.dist[keep], self.R[keep], self.t[keep], self.P[keep],
                       self.K_orig[keep], self.fisheye[keep])


def _stack_dist(dists: list[np.ndarray]) -> np.ndarray:
    """Coefficient vectors of different lengths as one array; a missing higher coefficient is zero.

    cv2 accepts 4, 5, 8, 12 or 14 coefficients, and a zero-padded shorter set means the same model.
    """
    n = max(len(d) for d in dists)
    return np.stack([np.pad(d, (0, n - len(d))) for d in dists])


def load_cameras(session_db: str, extrinsic_calibration_id: str, session_id: str) -> Cameras:
    from posetrak.db.load_session import load_cameras_from_session

    cams = load_cameras_from_session(session_db, extrinsic_calibration_id, session_id)
    if not cams:
        raise ValueError(f"no cameras in extrinsic calibration {extrinsic_calibration_id}")
    return Cameras([c["camera_instance_id"] for c in cams], [c["label"] for c in cams],
                   np.stack([c["K"] for c in cams]), _stack_dist([c["dist"] for c in cams]),
                   np.stack([c["R"] for c in cams]), np.stack([np.ravel(c["t"]) for c in cams]),
                   np.stack([c["P"] for c in cams]), np.stack([c["K_orig"] for c in cams]),
                   np.array([c["fisheye"] for c in cams]))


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
                   t0: float, t1: float, fps: float = 120.0, source: str = "body") -> TrialKeypoints:
    """Keypoints of one person and observation source of a sequence; body keypoint edits are applied.

    Each camera's detection nearest to a grid time (step 1/fps from t0) within half a step is used.
    """
    names = [r[0].split(":", 1)[-1] for r in conn.execute(
        "SELECT name FROM pose_sequence_keypoints WHERE sequence_id = ? AND obs_source = ? "
        "ORDER BY keypoint_idx", (sequence_id, source))]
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
            "AND o.source = 'body' "
            "WHERE o.sequence_id = ? AND o.camera_instance_id = ? AND o.source = ? AND o.person_id = ? "
            "AND o.timestamp_s >= ? AND o.timestamp_s < ? ORDER BY o.timestamp_s",
            (sequence_id, cam_id, source, person_id, t0 - 1.0 / fps, t1 + 1.0 / fps)).fetchall()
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
            pts = undistort_pixels(pts, cams.K_orig[ci], cams.dist[ci][:4] if cams.fisheye[ci] else cams.dist[ci],
                                   cams.K[ci], cams.fisheye[ci])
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

    def __init__(self, skeleton: dict, model: str, available: set[str], nominal: dict | None = None):
        """*nominal*: the default skeleton *skeleton* descends from, for the limb-root keypoint offsets that a
        calibrated skeleton no longer holds; None takes *skeleton*'s own."""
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
        # Offsets the limb lengths are converted with, and those of the written skeleton (LIMB_ROOTS).
        nom = {m.get("landmark"): m["offset"] for m in (nominal or {}).get("markers", [])}
        self.conversion_offset = self.moffset.copy()
        self.joint_offset = self.moffset.copy()
        for i, name in enumerate(self.names):
            if name in LIMB_ROOTS or name in ELBOW_KEYPOINTS:
                off = np.array(nom.get(self.markers[i]["landmark"], self.moffset[i]), float)
                axis = self.bone_axis[self.mparent[i]]
                self.conversion_offset[i] = off
                self.joint_offset[i] = off - (off @ axis) * axis if name in LIMB_ROOTS else off
        self.place_leg_joints_at_keypoints()
        self.centre_sideways_offsets()
        self.dims = [d for d in DIMENSIONS if all(j in self.index for j in d.joints)
                     and all(n in self.names for end in d.keypoints for n in end)]
        self.min_conf = {m["landmark"].split(":", 1)[1]: m["confidence_threshold"] for m in self.markers
                         if m.get("confidence_threshold") is not None}

    def place_leg_joints_at_keypoints(self) -> None:
        """Moves the knee and ankle keypoints' offsets so that their joints sit at them (:data:`LEG_KEYPOINTS`).

        In the rest pose each keypoint keeps the part of its offset along the hip axis (thigh.R to thigh.L)
        and loses the rest. The ankle joint moves to the ankle keypoint, so the keypoints on the foot and
        its children move with it and keep their places relative to the ankle keypoint. Sets both
        ``joint_offset`` and ``conversion_offset``; a skeleton written by the calibration is unchanged.
        """
        if "thigh.L" not in self.index or "thigh.R" not in self.index:
            return
        x, R = self.fk(np.zeros((1, 3)), self.orient[None], self.offset)
        x, R = x[0], R[0]
        side = x[self.index["thigh.L"]] - x[self.index["thigh.R"]]
        side /= np.linalg.norm(side)

        def below(j: int, joint: int) -> bool:
            while j >= 0 and j != joint:
                j = self.parent[j]
            return j == joint

        for knee, ankle in LEG_KEYPOINTS:
            for name in (knee, ankle):
                if name not in self.names:
                    continue
                i = self.names.index(name)
                joint = self.mparent[i]
                shift = R[joint] @ self.joint_offset[i]
                shift -= (shift @ side) * side
                moved = [m for m in range(len(self.names))
                         if (below(self.mparent[m], joint) if name == ankle else self.mparent[m] == joint)]
                for m in moved:
                    self.joint_offset[m] = self.joint_offset[m] - R[self.mparent[m]].T @ shift
                    self.conversion_offset[m] = self.joint_offset[m].copy()

    def centre_sideways_offsets(self) -> None:
        """Removes the common sideways part of the trunk, head and leg keypoints' offsets.

        In the rest pose, along the hip axis (thigh.R to thigh.L): a keypoint of :data:`MIDLINE_KEYPOINTS`
        loses its sideways offset, and each pair of :data:`SIDE_PAIRS` loses the mean of its two sideways
        offsets, so the two are mirror images sideways. The rest of each offset is kept. Sets both
        ``joint_offset`` and ``conversion_offset``; the left-right differences, and so the hip width, do
        not change, and an offset already centred stays as it is.
        """
        if "thigh.L" not in self.index or "thigh.R" not in self.index:
            return
        x, R = self.fk(np.zeros((1, 3)), self.orient[None], self.offset)
        x, R = x[0], R[0]
        side = x[self.index["thigh.L"]] - x[self.index["thigh.R"]]
        side /= np.linalg.norm(side)
        lookup = {n: i for i, n in enumerate(self.names)}

        def sideways(i: int) -> float:
            return float(R[self.mparent[i]] @ self.joint_offset[i] @ side)

        def move(i: int, amount: float) -> None:
            self.joint_offset[i] = self.joint_offset[i] - amount * (R[self.mparent[i]].T @ side)
            self.conversion_offset[i] = self.joint_offset[i].copy()

        for name in MIDLINE_KEYPOINTS:
            if name in lookup:
                move(lookup[name], sideways(lookup[name]))
        for left, right in SIDE_PAIRS:
            if left in lookup and right in lookup:
                common = (sideways(lookup[left]) + sideways(lookup[right])) / 2
                move(lookup[left], common)
                move(lookup[right], common)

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
        """Per dimension, the distance between its keypoints in the rest pose (see LIMB_ROOTS)."""
        limbs = self.rest(scales, self.conversion_offset)[1]
        width = self.rest(scales, self.joint_offset)[1]
        lookup = {n: i for i, n in enumerate(self.names)}
        out = {}
        for d in self.dims:
            m = width if d.name == "shoulder_width" else limbs
            out[d.name] = float(np.linalg.norm(self.end(m, d.keypoints[0], lookup)
                                               - self.end(m, d.keypoints[1], lookup)))
        return out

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
    uncertainty: float  # m, 95 % half-width of keypoint_median (see :func:`median_dimensions`)
    frames: int


def keypoint_distances(model: BodyModel, X: np.ndarray) -> dict[str, np.ndarray]:
    """Per-frame keypoint distance of every dimension (T,), from triangulated points X (T, M, 3)."""
    lookup = {n: i for i, n in enumerate(model.names)}
    return {d.name: np.linalg.norm(model.end(X, d.keypoints[0], lookup) - model.end(X, d.keypoints[1], lookup),
                                   axis=-1) for d in model.dims}


def median_dimensions(model: BodyModel, X: np.ndarray, times: np.ndarray, chunk_s: float = 5.0):
    """Per dimension the trial's median keypoint distance and how far it can be trusted.

    The uncertainty is 2 x 1.25 x sd / sqrt(n) over the n chunk medians (1.25: standard error of a median
    against a mean), NaN with fewer than 4 chunks. The range of the chunk medians is no measure of it: the
    extreme of a dozen chunks of ordinary pose and view noise is 10-50 mm on real trials, while the trial
    median is good to a few millimetres. Neither sees an error that is constant over the trial, such as a
    keypoint offset that depends on the poses recorded (trials of one person differ by up to 25 mm).

    The arm limbs take only the straight-elbow frames when the trial has enough (:data:`STRAIGHT_ELBOW_DEG`).

    Args:
        model: The body model.
        X: (T, M, 3) triangulated keypoints, in the order of ``model.names``.
        times: (T,) the trial's time grid, s.
        chunk_s: Length of a chunk, s.

    Returns:
        Per dimension name, its :class:`DimensionStat`.
    """
    out = {}
    lookup = {n: i for i, n in enumerate(model.names)}
    for name, dist in keypoint_distances(model, X).items():
        ok = np.isfinite(dist)
        side = ARM_LIMBS.get(name)
        if side and all(side + k in lookup for k in ("Arm", "ForeArm", "Hand")):
            A, E, W = (X[:, lookup[side + k]] for k in ("Arm", "ForeArm", "Hand"))
            with np.errstate(invalid="ignore"):
                cos = np.sum((E - A) * (W - E), axis=1) / (np.linalg.norm(E - A, axis=1) * np.linalg.norm(W - E, axis=1))
                straight = ok & (cos > np.cos(np.radians(STRAIGHT_ELBOW_DEG)))
            if straight.sum() >= MIN_STRAIGHT_FRAMES:
                ok = straight
        chunks = [np.median(dist[ok & (times >= c) & (times < c + chunk_s)])
                  for c in np.arange(times[0], times[-1] - chunk_s / 2, chunk_s)
                  if (ok & (times >= c) & (times < c + chunk_s)).sum() >= 10]
        n = len(chunks)
        out[name] = DimensionStat(float(np.median(dist[ok])) if ok.any() else float("nan"),
                                  float(np.ptp(chunks)) if chunks else float("nan"),
                                  float(2 * 1.25 * np.std(chunks, ddof=1) / np.sqrt(n)) if n >= 4 else float("nan"),
                                  int(ok.sum()))
    return out


def scales_from_medians(model: BodyModel, stats: dict[str, DimensionStat]) -> np.ndarray:
    """The scale of each dimension at which the rest pose has the measured median keypoint distance.

    A keypoint offset along its bone makes the distance between two keypoints depend on the pose: the
    nominal arm keypoints sit 4 cm up the upper arm from the shoulder joint, which would shorten the rest
    pose's keypoint shoulder width by 8 cm, so the shoulder width drops that component (LIMB_ROOTS).
    Converting in the trial's own poses (fitted to the keypoints with the nominal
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


def keypoint_models(model: BodyModel, kp: TrialKeypoints, cams: Cameras, up: np.ndarray,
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
        out.append(KeypointModel(name, model.joints[model.mparent[m]], model.joint_offset[m].copy(), shift, spread, count))
    return out


# ---------------------------------------------------------------------------
# Result
# ---------------------------------------------------------------------------

def calibrated_skeleton(skeleton: dict, model: BodyModel, scales: np.ndarray, name: str) -> str:
    """The base skeleton with the dimensions scaled and the keypoints at ``model.joint_offset``."""
    out = yaml.safe_load(yaml.safe_dump(skeleton))
    out["name"] = name
    off = model.scaled_offsets(scales)
    roots = {m["landmark"]: model.joint_offset[i] for i, m in enumerate(model.markers)}
    for m in out["markers"]:
        if m.get("landmark") in roots:
            m["offset"] = [float(v) for v in roots[m["landmark"]]]
    for j in out["joints"]:
        if j["name"] in model.index:
            j["offset"] = [float(v) for v in off[model.index[j["name"]]]]
    return _dump_yaml(out)


def apply_shoulder_fit(model: BodyModel, stats: dict[str, DimensionStat], fit: ShoulderFit) -> np.ndarray:
    """The scales of a functional calibration (see :data:`SHOULDER_CENTRES`).

    The arm and elbow keypoints' offsets (``model.joint_offset``, which the written skeleton takes) move
    to the fit's place along their bone, their sideways part kept; they also become the offsets the limb
    lengths are converted with. The upper arms and forearms are converted from *stats*
    (their straight-elbow medians, :data:`STRAIGHT_ELBOW_DEG`), not taken from the fit's upper arm, which
    fits the elbow keypoint over every bend.

    Args:
        model: The body model; its keypoint offsets are changed.
        stats: The trial's keypoint medians.
        fit: The functional shoulder fit.

    Returns:
        The scales from *stats* (:func:`scales_from_medians`), with the shoulder width set to the fit's.
    """
    for i, name in enumerate(model.names):
        if name in LIMB_ROOTS or name in ELBOW_KEYPOINTS:
            axis = model.bone_axis[model.mparent[i]]
            off = model.joint_offset[i]
            along = fit.sides[name[0]]["arm_keypoint" if name in LIMB_ROOTS else "elbow_keypoint"]
            model.joint_offset[i] = off - (off @ axis) * axis + along * axis
            model.conversion_offset[i] = model.joint_offset[i]
    out = scales_from_medians(model, stats)
    targets = {"shoulder_width": fit.width}
    for i, d in enumerate(model.dims):
        if d.name not in targets:
            continue

        def gap(s, i=i, d=d):
            trial = out.copy()
            trial[i] = s
            return model.joint_lengths(trial)[d.name] - targets[d.name]

        out[i] = brentq(gap, 0.3, 3.0, xtol=1e-6)
    return out


@dataclass
class BodyCalibration:
    model: BodyModel
    stats: dict[str, DimensionStat]
    scales: np.ndarray
    keypoints: list[KeypointModel] = field(default_factory=list)
    up: np.ndarray | None = None  # world up used for the body frame of the keypoint model
    shoulder: ShoulderFit | None = None  # the functional shoulder fit, None without its keypoints
    shoulder_centre: str = "functional"  # SHOULDER_CENTRES: which one the scales and written skeleton took

    def lengths(self, scales: np.ndarray | None = None) -> dict[str, float]:
        return self.model.joint_lengths(self.scales if scales is None else scales)


def calibrate(skeleton: dict, kp: TrialKeypoints, cams: Cameras, model_name: str = "soma77",
              with_keypoint_model: bool = True, gate_px: float = 50.0,
              up: np.ndarray | None = None, nominal: dict | None = None,
              shoulder_centre: str = "functional") -> BodyCalibration:
    """Measure the body dimensions and keypoint model of a person on a calibration trial.

    Args:
        skeleton: The base skeleton.
        kp: The trial's keypoints.
        cams: The cameras.
        model_name: The pose model whose keypoints are used.
        with_keypoint_model: Also make the keypoint model.
        gate_px: Reprojection gate of the triangulation.
        up: The world's up axis (z when the extrinsic calibration has a floor); None estimates it from the
            person (:func:`person_up`).
        nominal: See :class:`BodyModel`.
        shoulder_centre: See :data:`SHOULDER_CENTRES`. "functional" on a trial without a fit gives a
            "keypoint" calibration (``BodyCalibration.shoulder_centre`` says which was made).

    Returns:
        The calibration.

    Raises:
        ValueError: An unknown *shoulder_centre*, or no keypoints for any dimension.
    """
    if shoulder_centre not in SHOULDER_CENTRES:
        raise ValueError(f"shoulder centre {shoulder_centre!r} is not one of {', '.join(SHOULDER_CENTRES)}")
    model = BodyModel(skeleton, model_name, set(kp.names), nominal)
    if not model.dims:
        raise ValueError(f"the skeleton has no {model_name} keypoints for any body dimension")
    X = triangulate_keypoints(kp, cams, model.names, model.min_conf, gate_px)
    stats = median_dimensions(model, X, kp.times)
    shoulder = fit_shoulders({n: X[:, i] for i, n in enumerate(model.names)}, kp.times)
    if shoulder is None:
        shoulder_centre = "keypoint"
    if shoulder_centre == "functional":
        scales = apply_shoulder_fit(model, stats, shoulder)
    else:
        scales = scales_from_medians(model, stats)
    if up is None:
        up = person_up(model, X)
    kms = keypoint_models(model, kp, cams, up) if with_keypoint_model else []
    return BodyCalibration(model, stats, scales, kms, up, shoulder, shoulder_centre)


def skeleton_lengths(skeleton: dict, model_name: str = "soma77") -> dict[str, float]:
    """Joint length (m) of every body dimension a skeleton has; empty without keypoint markers."""
    names = {m["landmark"].split(":", 1)[1] for m in skeleton.get("markers", [])
             if str(m.get("landmark", "")).startswith(model_name + ":")}
    model = BodyModel(skeleton, model_name, names)
    return model.joint_lengths(np.ones(len(model.dims)))


def disproportionate(lengths: dict[str, float], reference: dict[str, float]) -> set[str]:
    """The dimensions out of proportion with the rest, against the lengths of a default skeleton."""
    ratio = {n: v / reference[n] for n, v in lengths.items() if reference.get(n)}
    if len(ratio) < 3:
        return set()
    return {n for n, r in ratio.items()
            if abs(r / np.median([v for m, v in ratio.items() if m != n]) - 1) > PROPORTION_LIMIT}


def dimension_rows(cal: BodyCalibration, default_lengths: dict[str, float],
                   reference_lengths: dict[str, float] | None = None) -> list[dict]:
    """Per dimension: joint length, spread and uncertainty, left/right difference, default and change, in mm.

    ``unstable`` is set when the median's uncertainty is over 15 mm or cannot be told (under 20 s of data),
    or the two sides differ by over 3 %. ``disproportionate`` compares with *reference_lengths* (a default
    skeleton's, not a calibrated base's; *default_lengths* when not given), see :func:`disproportionate`.
    """
    L = cal.lengths()
    odd = disproportionate(L, reference_lengths or default_lengths)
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
            "uncertainty_mm": None if np.isnan(st.uncertainty) else round(st.uncertainty * 1000, 1),
            "left_right_mm": None if lr is None else round(lr * 1000, 1),
            "default_mm": round(default_lengths[d.name] * 1000, 1),
            "change_mm": round((L[d.name] - default_lengths[d.name]) * 1000, 1),
            "frames": st.frames,
            "unstable": bool(not st.uncertainty <= 0.015 or (lr is not None and abs(lr) > 0.03 * L[d.name])),
            "disproportionate": d.name in odd,
        })
    return rows


def keypoint_rows(cal: BodyCalibration) -> list[dict]:
    """Per keypoint: its offset (mm) and its worst view bin."""
    rows = []
    for k in cal.keypoints:
        worst = int(np.nanargmax(k.spread)) if np.isfinite(k.spread).any() else None
        rows.append({
            "keypoint": k.name,
            "parent_joint": k.parent_joint,
            "offset_mm": [round(float(v) * 1000, 1) for v in k.offset],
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
