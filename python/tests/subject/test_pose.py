# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""The calibration pose on synthetic keypoints of a known skeleton and motion."""

import sqlite3

import numpy as np
import yaml
from scipy.spatial.transform import Rotation
from test_body import _synthetic

from posetrak.db.db import create_session
from posetrak.db.skeleton_layout import SkeletonLayout
from posetrak.markers.bones import BodyPose
from posetrak.subject import body as bc
from posetrak.subject import pose as sp


def _motion(T=60):
    """Skeleton, cameras and keypoints of a smooth motion within the joints' degrees of freedom, and the
    true keypoint positions. Frame 20 has no left hand."""
    skel, model, kp, cams, _ = _synthetic(np.ones(12), T=2)
    text = yaml.safe_dump(skel)
    dofs = sp._Dofs(model, SkeletonLayout(text), skel)
    rng = np.random.default_rng(1)
    J = len(model.joints)
    phase = rng.uniform(0, 6, (J, 3))
    t = np.arange(T) / 30.0
    A = 0.2 * np.sin(2 * t[:, None, None] + phase[None])
    local = model.orient[None] @ Rotation.from_rotvec(A.reshape(-1, 3)).as_matrix().reshape(T, J, 3, 3)
    local[:, 0] = (Rotation.from_euler("z", t[:, None] * 2).as_matrix()
                   @ Rotation.from_euler("x", 90, degrees=True).as_matrix())
    sp._project(model, dofs, local)
    for j, _, lo, hi in dofs.spherical:  # a truth outside the limits could not be fitted
        local[:, j] = model.orient[j] @ Rotation.from_rotvec(np.clip(sp._anim(model, local, j), lo, hi)).as_matrix()
    x, R = model.fk(np.zeros((T, 3)) + [0, 0, 1.0], local, model.offset)
    X = model.marker_positions(x, R, model.moffset)
    h = np.einsum("cij,tmj->tcmi", cams.P, np.concatenate([X, np.ones(X.shape[:2] + (1,))], 2))
    uv = h[..., :2] / h[..., 2:3]
    conf = np.ones(uv.shape[:3])
    conf[20, :, model.names.index("LeftHand")] = 0
    return text, model, bc.TrialKeypoints(t, uv, conf, model.names), cams, X


def test_pose_fits_a_motion_and_is_read_as_a_tracking_run(tmp_path):
    text, model, kp, cams, X = _motion()
    pose = sp.fit_pose(text, kp, cams)
    assert pose.valid.sum() == len(kp.times) - 1 and not pose.valid[20]
    assert pose.residual_mm < 5

    conn = create_session(tmp_path / "s.db")
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = OFF")  # only the rows the readers need
    conn.execute("INSERT INTO skeletons (id, name, yaml_content, created_at) VALUES ('sk', 's', ?, 'now')", (text,))
    conn.execute("INSERT INTO pose_observation_sequences (id, shot_id, sync_config_id, time_start_s, time_end_s) "
                 "VALUES ('q', 'c', 'y', 0, 2)")
    run = sp.store_pose_run(conn, pose, sequence_id="q", person_id=0, subject_id="p", skeleton_id="sk",
                            trial_id=None, extrinsic_calibration_id="e", camera_labels=["b", "a"],
                            name="Calibration pose", notes="")
    reader = BodyPose(conn, run)
    assert reader.joint_frames(float(kp.times[20])) is None  # the neighbours are 33 ms away
    frames = reader.joint_frames(float(kp.times[30]))
    # The stored state reproduces the keypoints through the same FK the readers use.
    for i, marker in enumerate(model.markers):
        F = frames[marker["parent"]]
        assert np.linalg.norm(F[:3, :3] @ model.moffset[i] + F[:3, 3] - X[30, i]) < 0.02
    assert conn.execute("SELECT COUNT(*) FROM tracking_results WHERE tracking_lost = 1 AND run_id = ?",
                        (run,)).fetchone()[0] == 2
