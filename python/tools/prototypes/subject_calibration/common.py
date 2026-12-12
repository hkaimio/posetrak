# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""Shared loaders for the subject calibration experiments (prototype).

Reads a session database copy read-only: cameras of an extrinsic calibration, pose keypoints of a
sequence on a common time grid, and vectorised DLT triangulation with an iterative worst-camera drop.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass

import numpy as np
import yaml

from posetrak.db.intrinsics import undistort_pixels
from posetrak.db.load_session import load_cameras_from_session


def connect(path: str) -> sqlite3.Connection:
    conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    return conn


@dataclass
class Cameras:
    labels: list[str]
    ids: list[str]
    K: np.ndarray      # (C, 3, 3)
    dist: list         # per camera, every coefficient
    R: np.ndarray      # (C, 3, 3)
    t: np.ndarray      # (C, 3)
    P: np.ndarray      # (C, 3, 4) undistorted pixels
    K_orig: np.ndarray  # (C, 3, 3) of the raw image
    fisheye: list

    @property
    def centres(self) -> np.ndarray:
        return -np.einsum("cji,cj->ci", self.R, self.t)


def load_cameras(db: str, run_id: str) -> Cameras:
    conn = connect(db)
    run = conn.execute("SELECT extrinsic_calibration_id FROM tracking_runs WHERE id = ?", (run_id,)).fetchone()
    session = conn.execute("SELECT session_id FROM extrinsic_calibrations WHERE id = ?",
                           (run["extrinsic_calibration_id"],)).fetchone()["session_id"]
    cams = load_cameras_from_session(db, run["extrinsic_calibration_id"], session)
    return Cameras([c.get("instance_label") or c["label"] for c in cams], [c["camera_instance_id"] for c in cams],
                   np.stack([c["K"] for c in cams]), [c["dist"] for c in cams],
                   np.stack([c["R"] for c in cams]), np.stack([np.ravel(c["t"]) for c in cams]),
                   np.stack([c["P"] for c in cams]), np.stack([c["K_orig"] for c in cams]),
                   [c["fisheye"] for c in cams])


def keypoint_names(conn, sequence_id: str) -> list[str]:
    return [r["name"].split(":", 1)[1] for r in conn.execute(
        "SELECT name FROM pose_sequence_keypoints WHERE sequence_id = ? AND obs_source = 'body' "
        "ORDER BY keypoint_idx", (sequence_id,))]


def load_keypoints(db: str, sequence_id: str, cams: Cameras, t0: float, t1: float, fps: float = 120.0):
    """Keypoints on a grid of 1/fps from t0: (times (T,), xy (T, C, K, 2) undistorted px, conf (T, C, K)).

    Each camera's detection nearest to a grid time within half a frame is used; NaN elsewhere.
    """
    conn = connect(db)
    times = np.arange(t0, t1, 1.0 / fps)
    xy = conf = None
    for ci, cam_id in enumerate(cams.ids):
        rows = conn.execute(
            "SELECT timestamp_s, kp_blob FROM pose_observations WHERE sequence_id = ? AND camera_instance_id = ? "
            "AND source = 'body' AND person_id = 0 AND timestamp_s >= ? AND timestamp_s < ? ORDER BY timestamp_s",
            (sequence_id, cam_id, t0 - 0.01, t1 + 0.01)).fetchall()
        if not rows:
            continue
        ts = np.array([r["timestamp_s"] for r in rows])
        kp = np.stack([np.frombuffer(bytes(r["kp_blob"]), "<f4").reshape(-1, 3) for r in rows]).astype(float)
        if xy is None:
            xy = np.full((len(times), len(cams.ids), kp.shape[1], 2), np.nan)
            conf = np.zeros((len(times), len(cams.ids), kp.shape[1]))
        idx = np.clip(np.searchsorted(ts, times), 1, len(ts) - 1)
        idx = np.where(np.abs(ts[idx - 1] - times) < np.abs(ts[idx] - times), idx - 1, idx)
        ok = np.abs(ts[idx] - times) <= 0.5 / fps
        pts = kp[idx[ok], :, :2].reshape(-1, 1, 2)
        und = undistort_pixels(pts, cams.K_orig[ci], cams.dist[ci], cams.K[ci],
                               cams.fisheye[ci]).reshape(-1, kp.shape[1], 2)
        xy[ok, ci] = und
        conf[ok, ci] = kp[idx[ok], :, 2]
    return times, xy, conf


def dlt(xy: np.ndarray, use: np.ndarray, P: np.ndarray) -> np.ndarray:
    """Batch DLT. xy (N, C, 2), use (N, C) bool, P (C, 3, 4) -> X (N, 3), NaN with fewer than two cameras."""
    A = np.concatenate([xy[..., 0:1] * P[None, :, 2] - P[None, :, 0],
                        xy[..., 1:2] * P[None, :, 2] - P[None, :, 1]], axis=1)  # (N, 2C, 4)
    w = np.concatenate([use, use], axis=1).astype(float)
    A = np.nan_to_num(A) * w[..., None]
    _, _, Vt = np.linalg.svd(A)
    X = Vt[:, -1]
    X = X[:, :3] / X[:, 3:4]
    X[use.sum(1) < 2] = np.nan
    return X


def reproject(X: np.ndarray, P: np.ndarray) -> np.ndarray:
    """X (N, 3) -> pixels (N, C, 2)."""
    h = np.einsum("cij,nj->nci", P, np.concatenate([X, np.ones((len(X), 1))], 1))
    return h[..., :2] / h[..., 2:3]


def robust_triangulate(xy, use, P, max_err_px: float = 50.0):
    """DLT, then drop the worst camera while some camera reprojects worse than max_err_px and more
    than two remain. Returns X (N, 3) and the final use mask."""
    use = use.copy()
    for _ in range(P.shape[0]):
        X = dlt(xy, use, P)
        err = np.linalg.norm(reproject(np.nan_to_num(X), P) - np.nan_to_num(xy), axis=2)
        err = np.where(use, err, -1.0)
        worst = err.argmax(1)
        bad = (err.max(1) > max_err_px) & (use.sum(1) > 2)
        if not bad.any():
            break
        use[np.flatnonzero(bad), worst[bad]] = False
    X = dlt(xy, use, P)
    err = np.linalg.norm(reproject(np.nan_to_num(X), P) - np.nan_to_num(xy), axis=2)
    X[(np.where(use, err, 0).max(1) > max_err_px)] = np.nan
    return X, use


def skeleton_yaml(db: str, run_id: str) -> dict:
    conn = connect(db)
    return yaml.safe_load(conn.execute(
        "SELECT s.yaml_content FROM skeletons s JOIN tracking_runs r ON r.skeleton_id = s.id WHERE r.id = ?",
        (run_id,)).fetchone()[0])


def run_inliers(db: str, run_id: str, times: np.ndarray, marker_names: list[str], cams: Cameras) -> np.ndarray:
    """(T, C, M) bool: the UKF run used the observation as an inlier at the step nearest each grid time."""
    import json
    conn = connect(db)
    run = conn.execute("SELECT marker_names, active_camera_ids FROM tracking_runs WHERE id = ?", (run_id,)).fetchone()
    names = json.loads(run["marker_names"])
    labels = json.loads(run["active_camera_ids"])
    step_t = dict(conn.execute("SELECT tracker_step, timestamp_s FROM tracking_results WHERE run_id = ? "
                               "AND is_smoothed = 0", (run_id,)).fetchall())
    steps, used = [], []
    for r in conn.execute("SELECT tracker_step, obs_blob FROM tracking_obs_results WHERE run_id = ? AND person_id = 0 "
                          "ORDER BY tracker_step", (run_id,)):
        blob = np.frombuffer(bytes(r["obs_blob"]), "<f4").reshape(len(labels), len(names), 8)
        steps.append(step_t[r["tracker_step"]])
        used.append((blob[..., 5] == 1) & (blob[..., 7] == 0))
    steps = np.array(steps)
    used = np.stack(used)
    idx = np.clip(np.searchsorted(steps, times), 1, len(steps) - 1)
    idx = np.where(np.abs(steps[idx - 1] - times) < np.abs(steps[idx] - times), idx - 1, idx)
    out = np.zeros((len(times), len(cams.labels), len(marker_names)), bool)
    for mi, m in enumerate(marker_names):
        if m not in names:
            continue
        for ci, lab in enumerate(cams.labels):
            if lab in labels:
                out[:, ci, mi] = used[idx, labels.index(lab), names.index(m)]
    out[np.abs(steps[idx] - times) > 0.006] = False
    return out
