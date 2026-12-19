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
                      np.zeros((n, 4)), R, t, P,
                      np.repeat(K[None], n, 0), np.zeros(n, bool))


def leg_keypoints_at_joints(model: bc.BodyModel) -> np.ndarray:
    """The skeleton's own keypoint offsets, with the leg keypoints where the calibration takes them."""
    arms = np.isin(model.names, bc.LIMB_ROOTS + bc.ELBOW_KEYPOINTS)
    return np.where(arms[:, None], model.moffset, model.joint_offset)


def _synthetic(true_scales, T=240, bend=0.6, noise_px=0.0, seed=0, skel=None, joint_bend=None):
    """Keypoints of the default skeleton (or *skel*), its dimensions scaled, in random poses seen by six
    cameras; *joint_bend* gives some joints their own spread of rotations (rad)."""
    skel = skel or _default_skeleton()
    names = {m["landmark"].split(":")[1] for m in skel["markers"] if str(m.get("landmark", "")).startswith("soma77:")}
    model = bc.BodyModel(skel, "soma77", names)
    rng = np.random.default_rng(seed)
    J = len(model.joints)
    spread = np.array([(joint_bend or {}).get(j, bend) for j in model.joints])
    A = Rotation.from_rotvec(rng.normal(0, 1, (T, J, 3)).reshape(-1, 3) * np.tile(spread, T)[:, None]
                             ).as_matrix().reshape(T, J, 3, 3)
    A[:, 0] = Rotation.from_euler("z", rng.uniform(0, 2 * np.pi, (T, 1))).as_matrix()  # the person turns
    local = model.orient[None] @ A
    local[:, 0] = A[:, 0] @ Rotation.from_euler("x", 90, degrees=True).as_matrix()  # the spine (y) up (world z)
    x, R = model.fk(np.zeros((T, 3)) + [0, 0, 1.0], local, model.scaled_offsets(true_scales))
    X = model.marker_positions(x, R, leg_keypoints_at_joints(model))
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


def test_medians_recover_limb_lengths_in_near_rest_poses():
    true = np.array([1.05, 0.95, 1.0, 1.1, 0.97, 1.0, 1.04, 1.0, 1.0, 1.0, 1.0, 1.0])
    skel, model, kp, cams, _ = _synthetic(true, bend=0.05)
    cal = bc.calibrate(skel, kp, cams, with_keypoint_model=False)
    got, want = cal.lengths(), model.joint_lengths(true)
    for d in model.dims[:8]:  # the limbs
        assert got[d.name] == pytest.approx(want[d.name], abs=0.004), d.name


def test_the_default_calibration_recovers_the_upper_arm_with_keypoints_off_their_nominal_place():
    # The arm keypoints 2.5 cm and the elbow keypoints 1.5 cm distal of their joints, where the nominal
    # offsets have them 4.1 and 2.3 cm proximal: the nominal conversion takes cm off the upper arm.
    truth = _default_skeleton()
    for m in truth["markers"]:
        if m.get("landmark") in ("soma77:LeftArm", "soma77:RightArm"):
            m["offset"][1] = 0.025
        if m.get("landmark") in ("soma77:LeftForeArm", "soma77:RightForeArm"):
            m["offset"][1] = 0.015
    true = np.array([1.0, 1.0, 1.0, 1.0, 1.15, 1.12, 1.08, 1.08, 1.0, 1.0, 1.0, 1.0])
    arms = {j: 0.9 for j in ("upper_arm.L", "upper_arm.R", "forearm.L", "forearm.R")}
    skel, model, kp, cams, _ = _synthetic(true, T=2400, bend=0.03, skel=truth, joint_bend=arms, noise_px=1.0)
    want = model.joint_lengths(true)
    default = _default_skeleton()
    cal = bc.calibrate(default, kp, cams, with_keypoint_model=False)
    assert cal.shoulder_centre == "functional"
    got = cal.lengths()
    for name in ("upper_arm.L", "upper_arm.R", "forearm.L", "forearm.R"):
        assert got[name] == pytest.approx(want[name], abs=0.006), name
    assert cal.shoulder.sides["L"]["elbow_keypoint"] == pytest.approx(0.015, abs=0.005)
    old = bc.calibrate(default, kp, cams, with_keypoint_model=False, shoulder_centre="keypoint").lengths()
    assert old["upper_arm.L"] < want["upper_arm.L"] - 0.03


def test_the_knee_and_ankle_joints_sit_at_their_keypoints():
    default = _default_skeleton()
    names = {m["landmark"].split(":")[1] for m in default["markers"]
             if str(m.get("landmark", "")).startswith("soma77:")}
    model = bc.BodyModel(default, "soma77", names)
    joints, nominal = model.rest(np.ones(len(model.dims)))
    placed = model.rest(np.ones(len(model.dims)), model.joint_offset)[1]
    k = {n: i for i, n in enumerate(model.names)}
    for side, knee, ankle in (("L", "LeftShin", "LeftFoot"), ("R", "RightShin", "RightFoot")):
        for name, joint in ((knee, f"shin.{side}"), (ankle, f"foot.{side}")):
            off = placed[k[name]] - joints[model.index[joint]]
            assert abs(off[1]) < 1e-4 and abs(off[2]) < 1e-4, name  # only sideways (the hip axis) is kept
        assert nominal[k[ankle]][1] - joints[model.index[f"foot.{side}"]][1] > 0.08  # the nominal: 9-10 cm up
        for toe in (f"{knee[:-4]}ToeBase", f"{knee[:-4]}ToeEnd"):  # the foot moves with the ankle keypoint
            np.testing.assert_allclose((placed[k[toe]] - placed[k[ankle]])[1:], (nominal[k[toe]] - nominal[k[ankle]])[1:],
                                       atol=1e-4)  # sideways (about x) each is centred on its own
    # The femur loses the knee keypoint's 5.7 cm, the shin both: their keypoint lengths are the joint lengths.
    rest = model.rest_keypoint_lengths(np.ones(len(model.dims)))
    joint = model.joint_lengths(np.ones(len(model.dims)))
    for name in ("shin.L", "shin.R"):
        assert rest[name] == pytest.approx(joint[name], abs=0.002), name
    written = yaml.safe_load(bc.calibrated_skeleton(default, model, np.ones(len(model.dims)), "test"))
    np.testing.assert_allclose(bc.BodyModel(written, "soma77", names, nominal=default).joint_offset,
                               model.joint_offset, atol=1e-9)


def test_a_trial_without_arm_swings_gives_a_keypoint_calibration():
    skel, model, kp, cams, _ = _synthetic(np.ones(12), T=600, bend=0.05)
    cal = bc.calibrate(skel, kp, cams, with_keypoint_model=False)
    assert cal.shoulder is None and cal.shoulder_centre == "keypoint"


def test_keypoint_model_bins_by_view_and_writes_skeleton():
    skel, model, kp, cams, _ = _synthetic(np.ones(12), T=240, bend=0.2, noise_px=1.0)
    cal = bc.calibrate(skel, kp, cams)
    assert np.degrees(np.arccos(cal.up[2])) < 10  # up from the person: the synthetic world is z up
    assert len(cal.keypoints) == len(model.names)
    hips = cal.keypoints[model.names.index("LeftLeg")]
    assert hips.parent_joint == "thigh.L"
    assert hips.count.sum() > 0 and np.nanmax(hips.spread) < 0.01  # noise of 1 px is a few mm
    out = yaml.safe_load(bc.calibrated_skeleton(skel, cal.model, cal.scales * 1.1, "test"))
    by = {j["name"]: j for j in out["joints"]}
    base = {j["name"]: j for j in skel["joints"]}
    assert np.allclose(np.array(by["shin.L"]["offset"]), 1.1 * cal.scales[0] * np.array(base["shin.L"]["offset"]))
    assert out["name"] == "test"
    rows = bc.dimension_rows(cal, cal.model.joint_lengths(np.ones(len(cal.model.dims))))
    assert rows[0]["dimension"] == "femur.L" and abs(rows[0]["change_mm"]) < 5


def test_unstable_follows_the_uncertainty_of_the_median_not_the_chunk_range():
    skel, model, kp, cams, X = _synthetic(np.ones(12), T=1800, bend=0.05)  # 60 s
    cal = bc.calibrate(skel, kp, cams, with_keypoint_model=False)
    lk = {n: i for i, n in enumerate(model.names)}
    t = kp.times
    # One 5 s chunk 40 mm off: a wide range, but the trial's median stays certain.
    off = X.copy()
    c = (t >= 10) & (t < 15)
    off[c, lk["LeftHand"]] += (off[c, lk["LeftHand"]] - off[c, lk["LeftForeArm"]]) * 0.15
    st = bc.median_dimensions(model, off, t)["forearm.L"]
    assert st.chunk_spread > 0.015 and st.uncertainty < 0.015
    # Half the trial 60 mm off: the median could be either value.
    off = X.copy()
    off[t >= 30, lk["LeftHand"]] += (off[t >= 30, lk["LeftHand"]] - off[t >= 30, lk["LeftForeArm"]]) * 0.25
    assert bc.median_dimensions(model, off, t)["forearm.L"].uncertainty > 0.015
    assert not any(r["unstable"] for r in bc.dimension_rows(cal, cal.lengths()))
    short = bc.calibrate(skel, kp.subset(frames=slice(0, 450)), cams, with_keypoint_model=False)  # 15 s
    assert all(r["unstable"] and r["uncertainty_mm"] is None for r in bc.dimension_rows(short, short.lengths()))


def test_a_dimension_out_of_proportion_is_flagged():
    reference = bc.skeleton_lengths(_default_skeleton())
    taller = {n: 1.1 * v for n, v in reference.items()}
    assert bc.disproportionate(taller, reference) == set()  # a uniformly larger person
    taller["shoulder_width"] *= 1.25
    assert bc.disproportionate(taller, reference) == {"shoulder_width"}
    assert bc.disproportionate({"torso": 2.0}, {"torso": 1.0}) == set()  # nothing to compare with

def test_the_shoulder_width_takes_the_arm_keypoints_as_joint_centres():
    default = _default_skeleton()
    names = {m["landmark"].split(":")[1] for m in default["markers"]
             if str(m.get("landmark", "")).startswith("soma77:")}
    model = bc.BodyModel(default, "soma77", names)
    ones = np.ones(len(model.dims))
    i = model.names.index("LeftArm")
    assert model.moffset[i] @ model.bone_axis[model.mparent[i]] < -0.03  # the nominal offset runs along the bone
    assert model.joint_offset[i] @ model.bone_axis[model.mparent[i]] == pytest.approx(0.0, abs=1e-12)
    keypoint = model.rest_keypoint_lengths(ones)
    joint = model.joint_lengths(ones)
    assert keypoint["shoulder_width"] == pytest.approx(joint["shoulder_width"], abs=0.01)

    written = yaml.safe_load(bc.calibrated_skeleton(default, model, ones, "test"))
    offsets = {m.get("landmark"): m["offset"] for m in written["markers"]}
    np.testing.assert_allclose(offsets["soma77:LeftArm"], model.joint_offset[i])
    # Calibrating from the written skeleton converts the limbs as from the default one.
    again = bc.BodyModel(written, "soma77", names, nominal=default)
    assert again.rest_keypoint_lengths(ones) == pytest.approx(keypoint)


def test_midline_keypoints_are_centred_and_leg_pairs_mirrored_sideways():
    shifted = _default_skeleton()
    by = {m.get("landmark"): m for m in shifted["markers"]}
    for name in bc.MIDLINE_KEYPOINTS + tuple(n for pair in bc.SIDE_PAIRS for n in pair):
        by[f"soma77:{name}"]["offset"] = [float(v) + 0.03 for v in by[f"soma77:{name}"]["offset"]]  # off in every axis
    names = {k.split(":")[1] for k in by if str(k).startswith("soma77:")}
    model = bc.BodyModel(shifted, "soma77", names)
    joints, before = model.rest(np.ones(len(model.dims)), model.moffset)
    after = model.rest(np.ones(len(model.dims)), model.joint_offset)[1]
    side = joints[model.index["thigh.L"]] - joints[model.index["thigh.R"]]
    side /= np.linalg.norm(side)
    k = {n: i for i, n in enumerate(model.names)}
    for name in bc.MIDLINE_KEYPOINTS:
        assert (after[k[name]] - joints[model.mparent[k[name]]]) @ side == pytest.approx(0, abs=1e-9), name
    for left, right in bc.SIDE_PAIRS:
        sl, sr = ((after[k[n]] - joints[model.mparent[k[n]]]) @ side for n in (left, right))
        assert sl == pytest.approx(-sr, abs=1e-9), left
    for name in ("Hips", "Jaw", "LeftEye", "RightLeg"):  # only the sideways part moves (knee, ankle: see above)
        moved = after[k[name]] - before[k[name]]
        assert np.linalg.norm(moved - (moved @ side) * side) < 1e-9, name
    # The left-right differences, and so the hip width, are kept; a centred skeleton stays as it is.
    assert model.rest_keypoint_lengths(np.ones(len(model.dims)))["hip_width"] == pytest.approx(
        np.linalg.norm(before[k["LeftLeg"]] - before[k["RightLeg"]]), abs=1e-9)
    written = yaml.safe_load(bc.calibrated_skeleton(shifted, model, np.ones(len(model.dims)), "test"))
    np.testing.assert_allclose(bc.BodyModel(written, "soma77", names, nominal=shifted).joint_offset,
                               model.joint_offset, atol=1e-9)


def test_the_arm_limbs_take_the_straight_elbow_frames():
    skel, model, kp, cams, X = _synthetic(np.ones(12), T=900, bend=0.05)
    lk = {n: i for i, n in enumerate(model.names)}
    t = kp.times
    # Two thirds of the trial bend the left elbow 60 degrees, and then the elbow keypoint sits 2 cm toward
    # the arm and wrist keypoints, which shortens both distances.
    A, E, W = (X[:, lk[n]] for n in ("LeftArm", "LeftForeArm", "LeftHand"))
    axis = np.cross(E - A, [0, 0, 1.0])
    bent = t >= t[len(t) // 3]
    W[bent] = E[bent] + Rotation.from_rotvec(axis[bent] / np.linalg.norm(axis[bent], axis=1, keepdims=True)
                                             * np.radians(60)).apply(W[bent] - E[bent])
    want = np.median(np.linalg.norm(W - E, axis=1)[~bent])
    toward = (A + W) / 2 - E
    E[bent] += 0.02 * toward[bent] / np.linalg.norm(toward[bent], axis=1, keepdims=True)
    st = bc.median_dimensions(model, X, t)["forearm.L"]
    assert st.keypoint_median == pytest.approx(want, abs=1e-9) and st.frames == int((~bent).sum())
    assert bc.median_dimensions(model, X, t)["forearm.R"].frames == len(t)  # the right elbow is straight throughout
    # Too few straight frames: every frame.
    few = slice(int((~bent).sum()) - bc.MIN_STRAIGHT_FRAMES + 1, None)
    assert bc.median_dimensions(model, X[few], t[few])["forearm.L"].frames == len(t[few])
