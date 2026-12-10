# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""Body calibration library on synthetic keypoints of a skeleton with known dimensions."""

import importlib.resources

import numpy as np
import pytest
import yaml
from scipy.spatial.transform import Rotation

from posetrak.subject import body as bc
from posetrak.subject.triangulate import robust_triangulate


def _default_skeleton() -> dict:
    return yaml.safe_load(importlib.resources.files("posetrak.data.skeletons").joinpath("default_male.yaml")
                          .read_text(encoding="utf-8"))


def _cameras(n=6, radius=4.0) -> bc.Cameras:
    K = np.array([[1000.0, 0, 960], [0, 1000.0, 540], [0, 0, 1]])
    Rs, ts = [], []
    for a in np.linspace(0, 2 * np.pi, n, endpoint=False):
        c = np.array([radius * np.cos(a), radius * np.sin(a), 1.5])
        z = -c / np.linalg.norm(c)
        x = np.cross(z, [0, 0, 1.0])
        x /= np.linalg.norm(x)
        R = np.stack([x, np.cross(z, x), z])
        Rs.append(R)
        ts.append(-R @ c)
    R, t = np.stack(Rs), np.stack(ts)
    P = np.einsum("ij,cjk->cik", K, np.concatenate([R, t[:, :, None]], 2))
    return bc.Cameras([f"id{i}" for i in range(n)], [f"cam{i}" for i in range(n)], np.repeat(K[None], n, 0),
                      np.zeros((n, 4)), R, t, P)


def _synthetic(true_scales, T=240, bend=0.6, noise_px=0.0, seed=0):
    """Keypoints of the default skeleton, its dimensions scaled, in random poses seen by six cameras."""
    skel = _default_skeleton()
    names = {m["landmark"].split(":")[1] for m in skel["markers"] if str(m.get("landmark", "")).startswith("soma77:")}
    model = bc.BodyModel(skel, "soma77", names)
    rng = np.random.default_rng(seed)
    J = len(model.joints)
    A = Rotation.from_rotvec(rng.normal(0, bend, (T * J, 3))).as_matrix().reshape(T, J, 3, 3)
    A[:, 0] = Rotation.from_euler("z", rng.uniform(0, 2 * np.pi, (T, 1))).as_matrix()  # the person turns
    local = model.orient[None] @ A
    local[:, 0] = A[:, 0] @ Rotation.from_euler("x", 90, degrees=True).as_matrix()  # the spine (y) up (world z)
    x, R = model.fk(np.zeros((T, 3)) + [0, 0, 1.0], local, model.scaled_offsets(true_scales))
    X = model.marker_positions(x, R, model.moffset)
    cams = _cameras()
    h = np.einsum("cij,tmj->tcmi", cams.P, np.concatenate([X, np.ones(X.shape[:2] + (1,))], 2))
    uv = h[..., :2] / h[..., 2:3] + rng.normal(0, noise_px, h[..., :2].shape) if noise_px else h[..., :2] / h[..., 2:3]
    kp = bc.TrialKeypoints(np.arange(T) / 30.0, uv, np.ones(uv.shape[:3]), model.names)
    return skel, model, kp, cams, X


def test_triangulate_drops_a_wrong_camera():
    cams = _cameras()
    X = np.array([[0.1, -0.2, 1.1], [0.0, 0.3, 0.5]])
    h = np.einsum("cij,nj->nci", cams.P, np.concatenate([X, np.ones((2, 1))], 1))
    xy = h[..., :2] / h[..., 2:3]
    xy[0, 2] += 200.0  # a detection 200 px off
    np.testing.assert_allclose(robust_triangulate(xy, np.ones((2, 6), bool), cams.P, 50.0), X, atol=1e-6)
    assert np.isnan(robust_triangulate(xy[:, :2], np.ones((2, 2), bool), cams.P[:2], 50.0, min_cameras=3)).all()


def test_initial_poses_follow_the_keypoints():
    skel, model, kp, cams, X = _synthetic(np.ones(12), T=20, bend=0.3)
    root, local = bc.initial_poses(model, X, model.offset, model.moffset)
    x, R = model.fk(root, local, model.offset)
    err = np.linalg.norm(model.marker_positions(x, R, model.moffset) - X, axis=-1)
    assert np.median(err) < 0.03


def test_medians_recover_limb_lengths_in_near_rest_poses():
    true = np.array([1.05, 0.95, 1.0, 1.1, 0.97, 1.0, 1.04, 1.0, 1.0, 1.0, 1.0, 1.0])
    skel, model, kp, cams, _ = _synthetic(true, bend=0.05)
    cal = bc.calibrate(skel, kp, cams, with_keypoint_model=False)
    got, want = cal.lengths(), model.joint_lengths(true)
    for d in model.dims[:8]:  # the limbs
        assert got[d.name] == pytest.approx(want[d.name], abs=0.004), d.name


@pytest.mark.slow
def test_bundle_adjustment_recovers_dimensions_from_bent_poses():
    true = np.array([1.05, 0.95, 1.0, 1.1, 0.97, 1.0, 1.04, 1.0, 1.08, 0.95, 1.02, 1.0])
    skel, model, kp, cams, _ = _synthetic(true, T=150, bend=0.6, noise_px=0.5)
    cal = bc.calibrate(skel, kp, cams, bundle=True, with_keypoint_model=False,
                       settings=bc.BundleSettings(max_frames=150, max_nfev=25))
    got, want = cal.lengths(), model.joint_lengths(true)
    for d in model.dims:
        assert got[d.name] == pytest.approx(want[d.name], abs=0.005), d.name
    assert np.abs(cal.moffset - model.moffset).max() < 0.01


def test_keypoint_model_bins_by_view_and_writes_skeleton():
    skel, model, kp, cams, _ = _synthetic(np.ones(12), T=240, bend=0.2, noise_px=1.0)
    cal = bc.calibrate(skel, kp, cams)
    assert np.degrees(np.arccos(cal.up[2])) < 10  # up from the person: the synthetic world is z up
    assert len(cal.keypoints) == len(model.names)
    hips = cal.keypoints[model.names.index("LeftLeg")]
    assert hips.parent_joint == "thigh.L"
    assert hips.count.sum() > 0 and np.nanmax(hips.spread) < 0.01  # noise of 1 px is a few mm
    out = yaml.safe_load(bc.calibrated_skeleton(skel, cal.model, cal.scales * 1.1, cal.moffset, "test"))
    by = {j["name"]: j for j in out["joints"]}
    base = {j["name"]: j for j in skel["joints"]}
    assert np.allclose(np.array(by["shin.L"]["offset"]), 1.1 * cal.scales[0] * np.array(base["shin.L"]["offset"]))
    assert out["name"] == "test"
    rows = bc.dimension_rows(cal, cal.model.joint_lengths(np.ones(len(cal.model.dims))))
    assert rows[0]["dimension"] == "femur.L" and abs(rows[0]["change_mm"]) < 5
