# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""Functional shoulder centres (posetrak.subject.shoulder) on a synthetic clavicle chain."""

import importlib.resources

import numpy as np
import pytest
import yaml

from posetrak.subject import body as bc
from posetrak.subject.shoulder import ELBOW_KEYPOINT_OFFSET_M, fit_shoulders, still_frames

CLAVICLE, ARM_KEYPOINT, UPPER_ARM, ROOT_X = 0.13, 0.03, 0.30, 0.05


def _unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def _chain(T=3000, noise=0.003, seed=1):
    """Keypoints of a person whose shoulders ride the clavicle: they rise and move forward with the arm."""
    rng = np.random.default_rng(seed)
    pts, truth = {}, {}
    base = np.array([0.0, 0.0, 1.3])
    pts["Chest"] = np.tile(base, (T, 1))
    pts["Spine2"] = np.tile(base - [0, 0, 0.1], (T, 1))
    pts["Neck1"] = np.tile(base + [0, 0, 0.2], (T, 1))
    for side, sign in (("Left", 1.0), ("Right", -1.0)):
        elevation = np.radians(rng.uniform(5, 120, T))
        azimuth = rng.uniform(-0.3, 1.4, T)  # 0 sideways, pi/2 forward
        d = np.column_stack([sign * np.sin(elevation) * np.cos(azimuth), np.sin(elevation) * np.sin(azimuth),
                             -np.cos(elevation)])
        u = _unit(np.array([sign, 0, 0]) + 0.35 * np.clip(-d[:, 2:] + 0.3, 0, None) * [0, 0, 1]
                  + 0.3 * np.clip(d[:, 1:2], 0, None) * [0, 1, 0])
        root = base + [sign * ROOT_X, 0, 0.15]
        S = root + CLAVICLE * u
        f = _unit(np.cross(d, [0, 0, 1]) + rng.normal(0, 0.5, (T, 3)))
        J = S + UPPER_ARM * d
        E = J - ELBOW_KEYPOINT_OFFSET_M * f
        pts[f"{side}Shoulder"] = np.tile(root, (T, 1))
        pts[f"{side}Arm"] = S + ARM_KEYPOINT * d
        pts[f"{side}ForeArm"] = E
        pts[f"{side}Hand"] = E + 0.25 * f
        truth[side] = S
    noisy = {n: p + rng.normal(0, noise, p.shape) for n, p in pts.items()}
    return noisy, pts, truth


def test_the_chain_fit_recovers_the_shoulder_centres_upper_arms_and_arm_keypoints():
    noisy, clean, S = _chain()
    fit = fit_shoulders(noisy, np.arange(len(S["Left"])) / 120.0)
    origin = clean["Chest"]
    still = (still_frames(clean["LeftArm"] - origin, clean["LeftForeArm"] - origin)
             & still_frames(clean["RightArm"] - origin, clean["RightForeArm"] - origin))
    width = np.median(np.linalg.norm(S["Left"][still] - S["Right"][still], axis=1))
    assert fit.width == pytest.approx(width, abs=0.005)
    for side in "LR":
        assert fit.sides[side]["upper_arm"] == pytest.approx(UPPER_ARM, abs=0.005)
        assert fit.sides[side]["arm_keypoint"] == pytest.approx(ARM_KEYPOINT, abs=0.005)
        assert fit.sides[side]["elbow_keypoint"] == pytest.approx(-ELBOW_KEYPOINT_OFFSET_M, abs=0.005)
        assert fit.sides[side]["clavicle"] == pytest.approx(CLAVICLE, abs=0.01)
    # The fixed-centre cross-check sees the shoulders moving and is only near the chain's width.
    assert fit.restricted_width == pytest.approx(width, abs=0.03)
    assert set(fit.metrics()) >= {"width_mm", "sides", "restricted_width_mm", "restricted_window_widths_mm"}
    missing = {n: p for n, p in noisy.items() if n != "Chest"}
    assert fit_shoulders(missing, np.arange(len(S["Left"])) / 120.0) is None


def test_the_shoulder_fit_sets_the_written_dimensions_and_arm_keypoint_offsets():
    default = yaml.safe_load(importlib.resources.files("posetrak.data.skeletons")
                             .joinpath("default_male.yaml").read_text(encoding="utf-8"))
    names = {m["landmark"].split(":")[1] for m in default["markers"]
             if str(m.get("landmark", "")).startswith("soma77:")}
    model = bc.BodyModel(default, "soma77", names)
    noisy, _, _ = _chain()
    fit = fit_shoulders(noisy, np.arange(3000) / 120.0)
    stats = {d: bc.DimensionStat(v, 0.0, 0.0, 1) for d, v in model.rest_keypoint_lengths(np.ones(len(model.dims))).items()}
    scales = bc.apply_shoulder_fit(model, stats, fit)
    lengths = model.joint_lengths(scales)
    assert lengths["shoulder_width"] == pytest.approx(fit.width, abs=1e-5)
    # The limbs are converted from the medians with the fitted keypoint offsets, not taken from the fit.
    rest = model.rest_keypoint_lengths(scales)
    for name in ("upper_arm.L", "upper_arm.R", "forearm.L", "forearm.R"):
        assert rest[name] == pytest.approx(stats[name].keypoint_median, abs=1e-5), name
    i = model.names.index("LeftArm")
    assert model.joint_offset[i] @ model.bone_axis[model.mparent[i]] == pytest.approx(fit.sides["L"]["arm_keypoint"])
    written = yaml.safe_load(bc.calibrated_skeleton(default, model, scales, "test"))
    offsets = {m.get("landmark"): m["offset"] for m in written["markers"]}
    np.testing.assert_allclose(offsets["soma77:LeftArm"], model.joint_offset[i])
    e = model.names.index("LeftForeArm")
    assert model.joint_offset[e] @ model.bone_axis[model.mparent[e]] == pytest.approx(fit.sides["L"]["elbow_keypoint"])
    np.testing.assert_allclose(offsets["soma77:LeftForeArm"], model.joint_offset[e])
