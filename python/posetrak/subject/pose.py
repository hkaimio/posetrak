# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""The calibration pose: a pose per frame of a calibration trial, without a tracking run.

Design: ``docs/roadmap/features/subject-calibration/design.md`` (3.2). Keypoints are triangulated frame
by frame and the calibrated skeleton is fitted to them by inverse kinematics: :func:`_initial_poses`
starts the first frame of a stretch, each later frame starts from the one before and is held near it, and
damped least squares refines, with each joint restricted to its degrees of freedom and softly to its
limits. The tracker's own initialiser does inverse kinematics in C++ but is only reachable through the
tracker binary. Rotations are then smoothed over time.

The result is stored as a ``tracking_runs`` row with its ``tracking_results``, so everything that reads a
tracking run's poses (marker calibration, proposals, masks from pose) reads it unchanged. Frames without
the limb keypoints are stored as ``tracking_lost`` and carry no pose.
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone

import numpy as np
import yaml
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

from posetrak.db.db import generate_id
from posetrak.db.skeleton_layout import SkeletonLayout
from posetrak.subject import body as bc

# What `tracking_runs.posetrak_version` starts with for a calibration pose: no tracker binary made it.
VERSION = "calibration pose"
# A frame has a pose only when all of these are triangulated: with a limb end missing, the limb's pose
# would be the prior's, not the person's.
REQUIRED = tuple(f"{side}{part}" for side in ("Left", "Right")
                 for part in ("Leg", "Shin", "Foot", "Arm", "ForeArm", "Hand"))
SIGMA_M = 0.02  # keypoint noise; beyond 2.5 sigma an observation is down-weighted (Cauchy)
SIGMA_LIMIT_RAD = 0.05
SIGMA_REST_RAD = 2.0  # only holds a twist that no keypoint fixes
# How far a joint turns from the previous frame, per 1/60 s. Without it a twist that the keypoints fix
# only through a few centimetres (hand, a straight leg, foot) flips by up to 180 degrees between frames.
SIGMA_STEP_RAD = 0.15
SMOOTH_S = 0.05  # Gaussian sigma of the smoothing over time


@dataclass
class CalibrationPose:
    times: np.ndarray  # (T,) global seconds
    valid: np.ndarray  # (T,) bool
    states: np.ndarray  # (T, 12 + 2n) storage-indexed state vectors, zero where not valid
    states_raw: np.ndarray  # the same before smoothing
    residual_mm: float  # median distance of the model's keypoints from the triangulated ones
    marker_names: list[str]
    cov_len: int  # length of the error-state covariance diagonal


class _Dofs:
    """The free degrees of freedom of a :class:`body.BodyModel`, from the skeleton layout and limits."""

    def __init__(self, model: bc.BodyModel, layout: SkeletonLayout, skeleton: dict):
        info = {j.name: j for j in layout.joints}
        limits = {j["name"]: j.get("limits") for j in skeleton["joints"]}
        self.joint, self.axis = [], []  # column -> joint index, unit axis in the joint's frame
        self.spherical, self.revolute = [], []  # (joint, active mask, lo, hi); (joint, axis, lo, hi)
        for j, name in enumerate(model.joints):
            if model.parent[j] < 0:
                self._add(j, np.eye(3))
                continue
            ji = info.get(name)
            if ji is None:
                continue
            if ji.joint_type == "spherical":
                lim = limits[name] or {}
                lo, hi = (np.array([lim.get(k, (-np.pi, np.pi))[i] for k in "xyz"], float) for i in (0, 1))
                active = np.array(ji.active_mask)
                self._add(j, np.eye(3)[active])
                self.spherical.append((j, active, lo, hi))
            elif ji.joint_type == "revolute":
                lim = limits[name]
                lo, hi = lim if isinstance(lim, list) else (-np.pi, np.pi)
                axis = ji.axis / np.linalg.norm(ji.axis)
                self._add(j, axis[None])
                self.revolute.append((j, axis, lo, hi))
        self.joint = np.array(self.joint)
        self.axis = np.array(self.axis)

    def _add(self, j: int, axes: np.ndarray) -> None:
        for a in axes:
            self.joint.append(j)
            self.axis.append(a)


def _wahba(a: np.ndarray, b: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Rotations R (T, 3, 3) minimising sum w |R a - b|^2; a, b (T, N, 3), w (T, N)."""
    H = np.einsum("tn,tni,tnj->tij", w, b, a)
    U, _, Vt = np.linalg.svd(H)
    D = np.ones((len(H), 3))
    D[:, 2] = np.sign(np.linalg.det(U @ Vt))
    return np.einsum("tij,tj,tjk->tik", U, D, Vt)


def _initial_poses(model: bc.BodyModel, X: np.ndarray, off: np.ndarray, moff: np.ndarray):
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


def _anim(model: bc.BodyModel, local: np.ndarray, j: int) -> np.ndarray:
    """Rotation vectors (T, 3) of joint *j* from its rest orientation."""
    return Rotation.from_matrix(model.orient[j].T @ local[:, j]).as_rotvec()


def _project(model: bc.BodyModel, dofs: _Dofs, local: np.ndarray) -> None:
    """Move *local* (T, J, 3, 3) onto the joints' degrees of freedom, in place."""
    for j, axis, lo, hi in dofs.revolute:
        angle = np.clip(_anim(model, local, j) @ axis, lo, hi)
        local[:, j] = model.orient[j] @ Rotation.from_rotvec(angle[:, None] * axis).as_matrix()
    for j, active, lo, hi in dofs.spherical:
        if not active.all():
            rv = _anim(model, local, j)
            rv[:, ~active] = lo[~active]
            local[:, j] = model.orient[j] @ Rotation.from_rotvec(rv).as_matrix()


def _fit(model: bc.BodyModel, dofs: _Dofs, X: np.ndarray, root: np.ndarray, local: np.ndarray,
         iterations: int = 15, previous: np.ndarray | None = None, step_sigma: float = SIGMA_STEP_RAD):
    """Damped least squares of every frame's root position and joint rotations on the keypoints X (T, M, 3).

    With *previous* (the joint rotations of the frame before), the rotations are also held near it, and
    the first half of the iterations does not down-weight far keypoints, so a limb that moved fast is
    still followed.
    """
    T, M, D = len(X), len(model.markers), len(dofs.joint)
    ancestors = np.zeros((len(model.joints), len(model.joints)), bool)
    for j, p in enumerate(model.parent):
        if p >= 0:
            ancestors[j] = ancestors[p]
        ancestors[j, j] = True
    moves = ancestors[model.mparent][:, dofs.joint]  # (M, D): does a column move a keypoint
    ok = np.isfinite(X).all(-1)
    Xz = np.nan_to_num(X)
    off = model.offset
    cols = {j: np.flatnonzero(dofs.joint == j) for j in set(dofs.joint)}
    for it in range(iterations):
        x, R = model.fk(root, local, off)
        p = model.marker_positions(x, R, model.moffset)
        r = (p - Xz) / SIGMA_M * ok[..., None]
        w = 1.0 / (1.0 + (r ** 2).sum(-1) / 2.5 ** 2)
        if previous is not None and it < iterations // 2:
            w = np.ones_like(w)
        omega = np.einsum("tdij,dj->tdi", R[:, dofs.joint], dofs.axis)  # (T, D, 3) world rotation axes
        arm = p[:, :, None] - x[:, None, dofs.joint]  # (T, M, D, 3)
        jac = np.cross(omega[:, None], arm) * moves[None, :, :, None]
        jac = np.concatenate([np.broadcast_to(np.eye(3), (T, M, 3, 3)), np.swapaxes(jac, 2, 3)], 3)
        jac = (jac * (np.sqrt(w) * ok / SIGMA_M)[..., None, None]).reshape(T, 3 * M, 3 + D)
        r = (r * np.sqrt(w)[..., None]).reshape(T, 3 * M)
        H = np.swapaxes(jac, 1, 2) @ jac
        g = np.einsum("tri,tr->ti", jac, r)
        # Priors: towards rest, and back into the limits. Their Jacobian is taken as the identity.
        for j, active, lo, hi in dofs.spherical:
            c = 3 + cols[j]
            rv = _anim(model, local, j)[:, active]
            excess = rv - np.clip(rv, lo[active], hi[active])
            weight = 1 / SIGMA_REST_RAD ** 2 + (excess != 0) / SIGMA_LIMIT_RAD ** 2
            H[:, c, c] += weight
            g[:, c] += rv / SIGMA_REST_RAD ** 2 + excess / SIGMA_LIMIT_RAD ** 2
        for j, axis, lo, hi in dofs.revolute:
            c = 3 + cols[j][0]
            angle = _anim(model, local, j) @ axis
            excess = angle - np.clip(angle, lo, hi)
            H[:, c, c] += 1 / SIGMA_REST_RAD ** 2 + (excess != 0) / SIGMA_LIMIT_RAD ** 2
            g[:, c] += angle / SIGMA_REST_RAD ** 2 + excess / SIGMA_LIMIT_RAD ** 2
        if previous is not None:
            turned = Rotation.from_matrix((np.swapaxes(previous, 2, 3) @ local).reshape(-1, 3, 3)).as_rotvec()
            turned = turned.reshape(T, -1, 3)[:, dofs.joint]  # (T, D, 3)
            H[:, np.arange(3, 3 + D), np.arange(3, 3 + D)] += 1 / step_sigma ** 2
            g[:, 3:] += np.einsum("tdi,di->td", turned, dofs.axis) / step_sigma ** 2
        H[:, np.arange(3 + D), np.arange(3 + D)] += 1e-2 * np.einsum("tii->ti", H) + 1e-6
        step = -np.linalg.solve(H, g[..., None])[..., 0]
        root = root + step[:, :3]
        for j, c in cols.items():
            rv = step[:, 3 + c] @ dofs.axis[c]
            local[:, j] = local[:, j] @ Rotation.from_rotvec(rv).as_matrix()
    x, R = model.fk(root, local, off)
    return root, local, model.marker_positions(x, R, model.moffset)


def _smooth(valid: np.ndarray, root: np.ndarray, local: np.ndarray, sigma: float):
    """Gaussian average over each run of valid frames; rotations are averaged as matrices and
    projected back to rotations."""
    root, local = root.copy(), local.copy()
    edges = np.flatnonzero(np.diff(np.concatenate([[False], valid, [False]]).astype(int)))
    for a, b in zip(edges[::2], edges[1::2]):
        root[a:b] = gaussian_filter1d(root[a:b], sigma, axis=0, mode="nearest")
        U, _, Vt = np.linalg.svd(gaussian_filter1d(local[a:b], sigma, axis=0, mode="nearest"))
        U[..., 2] *= np.sign(np.linalg.det(U @ Vt))[..., None]  # the nearest rotation, not a reflection
        local[a:b] = U @ Vt
    return root, local


def _states(model: bc.BodyModel, layout: SkeletonLayout, valid, root, local) -> np.ndarray:
    n = layout.n_dof
    out = np.zeros((len(valid), 12 + 2 * n))
    out[:, :3] = root
    info = {j.name: j for j in layout.joints}
    for j, name in enumerate(model.joints):
        if model.parent[j] < 0:
            out[:, 3:6] = Rotation.from_matrix(local[:, j] @ model.orient[j].T).as_rotvec()
            continue
        ji = info.get(name)
        if ji is None:
            continue
        rv = _anim(model, local, j)
        i = 6 + ji.state_index
        if ji.joint_type == "spherical":
            out[:, i:i + 3] = rv
        elif ji.joint_type == "revolute":
            out[:, i] = rv @ (ji.axis / np.linalg.norm(ji.axis))
    out[~valid] = 0.0
    return out


def fit_pose(skeleton_yaml: str, kp: bc.TrialKeypoints, cams: bc.Cameras, model_name: str = "soma77",
             smooth_s: float = SMOOTH_S) -> CalibrationPose:
    """The pose of every grid time of *kp*. ``kp`` has a uniform grid."""
    skeleton = yaml.safe_load(skeleton_yaml)
    layout = SkeletonLayout(skeleton_yaml)
    model = bc.BodyModel(skeleton, model_name, set(kp.names))
    missing = [n for n in REQUIRED if n not in model.names]
    if missing:
        raise ValueError(f"the skeleton has no {model_name} keypoint {', '.join(missing)}")
    dofs = _Dofs(model, layout, skeleton)
    X = bc.triangulate_keypoints(kp, cams, model.names, model.min_conf)
    valid = np.isfinite(X[:, [model.names.index(n) for n in REQUIRED]]).all((1, 2))
    if not valid.any():
        raise ValueError("no frame of the range has all limb keypoints triangulated")
    index = np.flatnonzero(valid)
    root = np.zeros((len(kp.times), 3))
    local = np.broadcast_to(model.orient, (len(kp.times), len(model.joints), 3, 3)).copy()
    fps = 1.0 / (kp.times[1] - kp.times[0]) if len(kp.times) > 1 else 1.0
    step_sigma = SIGMA_STEP_RAD * np.sqrt(60.0 / fps)
    errors = []
    for i in index:
        f = slice(i, i + 1)
        if i and valid[i - 1]:  # continue from the frame before
            shift = np.nanmean(X[i] - X[i - 1], axis=0)
            root[f], local[f], p = _fit(model, dofs, X[f], root[i - 1:i] + shift, local[i - 1:i].copy(), 4,
                                        local[i - 1:i], step_sigma)
        else:
            r0, l0 = _initial_poses(model, X[f], model.offset, model.moffset)
            _project(model, dofs, l0)
            root[f], local[f], p = _fit(model, dofs, X[f], r0, l0)
        d = np.linalg.norm(p - X[f], axis=-1)
        errors.append(d[np.isfinite(d)])
    sroot, slocal = _smooth(valid, root, local, smooth_s * fps)
    active = sum(sum(j.active_mask) if j.joint_type == "spherical" else 1
                 for j in layout.joints if j.state_index >= 0 and not j.is_scale_follower)
    return CalibrationPose(kp.times, valid, _states(model, layout, valid, sroot, slocal),
                           _states(model, layout, valid, root, local),
                           float(np.median(np.concatenate(errors))) * 1000,
                           [m["name"] for m in layout.markers], 12 + 2 * active)


def store_pose_run(conn: sqlite3.Connection, pose: CalibrationPose, *, sequence_id: str, person_id: int,
                   subject_id: str, skeleton_id: str, trial_id: str, extrinsic_calibration_id: str,
                   camera_labels: list[str], name: str, notes: str) -> str:
    """Store *pose* as a tracking run of one subject and return its id. The skeleton must be in the
    session. ``is_smoothed`` 0 holds the per-frame fit, 1 the smoothed one."""
    run_id = generate_id()
    sync_id = conn.execute("SELECT sync_config_id FROM pose_observation_sequences WHERE id = ?",
                           (sequence_id,)).fetchone()[0]
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    cov = np.zeros(pose.cov_len, "<f8").tobytes()
    with conn:
        conn.execute(
            "INSERT INTO tracking_runs (id, observation_sequence_id, tracker_config_id, skeleton_id, "
            "extrinsic_calibration_id, sync_config_id, ran_at, posetrak_version, active_camera_ids, marker_names, "
            "notes, trial_id, name, status, completed_at) "
            "VALUES (?, ?, '', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'complete', ?)",
            (run_id, sequence_id, skeleton_id, extrinsic_calibration_id, sync_id, now, VERSION,
             json.dumps(sorted(camera_labels)), json.dumps(pose.marker_names), notes, trial_id, name, now))
        conn.execute("INSERT INTO tracking_run_persons (run_id, person_id, skeleton_id, subject_id) "
                     "VALUES (?, ?, ?, ?)", (run_id, person_id, skeleton_id, subject_id))
        conn.executemany(
            "INSERT INTO tracking_results (run_id, person_id, tracker_step, is_smoothed, timestamp_s, "
            "tracking_lost, state, cov_diag) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            ((run_id, person_id, i, smoothed, float(t), int(not ok), states[i].astype("<f8").tobytes(), cov)
             for smoothed, states in ((0, pose.states_raw), (1, pose.states))
             for i, (t, ok) in enumerate(zip(pose.times, pose.valid))))
    return run_id
