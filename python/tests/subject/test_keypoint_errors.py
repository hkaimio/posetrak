# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""Tests of the keypoint error fit (posetrak.subject.keypoint_errors)."""

from __future__ import annotations

import json

import numpy as np
import yaml

from posetrak.db.skeleton_layout import SkeletonLayout
from posetrak.subject import keypoint_errors as ke

SKELETON = """\
name: tiny
joints:
  - name: root
    type: root
    parent: null
    offset: [0.0, 0.0, 0.0]
  - name: hand
    type: ball
    parent: root
    offset: [0.0, 0.5, 0.0]
  - name: finger1
    type: ball
    parent: hand
    offset: [0.0, 0.05, 0.0]
  - name: finger2
    type: ball
    parent: finger1
    offset: [0.0, 0.03, 0.0]
markers:
  - name: chest
    parent: root
    offset: [0.0, 0.2, 0.1]
    landmark: "soma77:Chest"
  - name: wrist
    parent: hand
    offset: [0.0, 0.0, 0.0]
    landmark: "soma77:LeftHand"
  - name: index1
    parent: finger1
    offset: [0.0, 0.0, 0.0]
    landmark: "hand21:left_index_1"
  - name: index2
    parent: finger2
    offset: [0.0, 0.0, 0.0]
    landmark: "hand21:left_index_2"
groups:
  - name: main
    joints: [root, hand]
  - name: HandL
    joints: [finger1, finger2]
"""


def _reference() -> ke.Reference:
    layout = SkeletonLayout(SKELETON)
    return ke.Reference("run", "seq", 0, SKELETON, layout, np.zeros(1), {})


def test_noise_table_recovers_scale_and_constant_parts_and_the_floor():
    rng = np.random.default_rng(0)
    n = 200_000
    conf = rng.uniform(0.0, 5.0, n)
    scale = rng.uniform(1.0, 10.0, n)
    landmark = np.where(rng.random(n) < 0.5, "soma77:Chest", "soma77:LeftFoot")
    sigma = (3.0 * scale + 5.0) * np.where(landmark == "soma77:Chest", 2.0, 1.0)
    error = rng.normal(size=(n, 2)) * sigma[:, None]
    cm = np.hypot(error[:, 0], error[:, 1]) * 0.1  # 1 px = 1 mm at the keypoint
    wild = conf < 1.0  # below confidence 1 every detection is far off
    error[wild] = 5000.0
    cm[wild] = 500.0

    classes, keypoints, rows = ke.fit_noise_table(np.full(n, "soma77"), conf, scale, error, cm, landmark)

    cls = classes["soma77"]
    assert 1.0 <= cls["min_confidence"] <= 1.5  # the lowest bin edge above the outliers
    top = len(cls["confidence_edges"])
    assert cls["sigma_scale_px"][0] is None  # mostly outliers: not used
    # Pooled over the two keypoints the spread is between 1x and 2x; the per-keypoint factors split it.
    ratio = keypoints["soma77:Chest"]["factor"] / keypoints["soma77:LeftFoot"]["factor"]
    assert 1.8 < ratio < 2.2
    a = cls["sigma_scale_px"][top] * keypoints["soma77:LeftFoot"]["factor"]
    b = cls["sigma_const_px"][top] * keypoints["soma77:LeftFoot"]["factor"]
    assert abs(a - 3.0) < 0.6 and abs(b - 5.0) < 2.5
    assert any(r["sigma px"] == "dropped" for r in rows)


def test_bindings_leave_out_finger_keypoints_beyond_the_first_joint():
    import sqlite3

    conn = sqlite3.connect(":memory:")
    conn.execute("CREATE TABLE pose_sequence_keypoints (sequence_id, obs_source, keypoint_idx, name)")
    conn.executemany("INSERT INTO pose_sequence_keypoints VALUES ('seq', ?, ?, ?)",
                     [("body", 0, "soma77:Chest"), ("body", 1, "soma77:LeftHand"), ("body", 2, "soma77:Nose"),
                      ("hand_l", 5, "hand21:left_index_1"), ("hand_l", 6, "hand21:left_index_2")])
    got = {b.landmark: b.klass for b in ke.bindings(conn, _reference())}
    assert got == {"soma77:Chest": "soma77", "soma77:LeftHand": "soma77 hand",
                   "hand21:left_index_1": "hand21 hand"}


def test_corrected_skeleton_moves_only_the_fitted_markers_and_the_table_carries_its_origin():
    bias = {"soma77:Chest": np.array([0.0, 0.0, -0.045]), "soma77:Nose": np.array([0.01, 0.0, 0.0])}
    text, moved = ke.corrected_skeleton(SKELETON, _reference(), bias, "tiny corrected")
    data = yaml.safe_load(text)
    assert moved == 1
    assert data["name"] == "tiny corrected"
    offsets = {m["name"]: m["offset"] for m in data["markers"]}
    assert np.allclose(offsets["chest"], [0.0, 0.2, 0.055])
    assert offsets["wrist"] == [0.0, 0.0, 0.0]

    fit = ke.Fit(model={"classes": {}, "keypoints": {}})
    table = json.loads(ke.table_json(fit, {"reference_run": "run", "trial": {"id": "t", "name": "calib"}}))
    assert table["fitted_from"]["reference_run"] == "run"


def test_state_layout_falls_back_to_the_main_group_for_a_run_without_hand_states():
    full = SkeletonLayout(SKELETON)
    main_only = ke._state_layout(SKELETON, (12 + 2 * 3) * 8)
    assert ke._state_layout(SKELETON, (12 + 2 * full.n_dof) * 8).n_dof == full.n_dof
    assert main_only.n_dof == 3
    transforms = main_only.compute_joint_transforms(main_only.decode_state_blob(bytes((12 + 2 * 3) * 8)))
    assert {"hand", "finger1", "finger2"} <= set(transforms)
