# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""Finger segment lengths from hand keypoints, on synthetic hands with known lengths."""

import copy

import numpy as np
from scipy.spatial.transform import Rotation
from test_body import _cameras, _default_skeleton

from posetrak.subject import body as bc
from posetrak.subject import hands as hd

LENGTHS = {d: {"segments_m": s} for d, s in (("thumb", [0.040, 0.033, 0.029]), ("index", [0.038, 0.027, 0.024]))}


def _model(skeleton):
    names = {m["landmark"].split(":")[1] for m in skeleton["markers"]
             if str(m.get("landmark", "")).startswith("hand21:left_")}
    return bc.BodyModel(skeleton, "hand21", names)


def _rest_segments(skeleton, digit):
    model = _model(skeleton)
    points = model.rest(np.ones(0))[1]
    chain = np.stack([points[model.names.index(f"left_{digit}_{i}")] for i in range(1, 5)])
    return np.linalg.norm(np.diff(chain, axis=0), axis=1)


def test_scaled_skeleton_has_the_measured_segments_in_its_keypoints():
    skeleton = _default_skeleton()
    before = copy.deepcopy(skeleton)
    hd.scale_hands(skeleton, {"L": LENGTHS})
    for digit, result in LENGTHS.items():
        np.testing.assert_allclose(_rest_segments(skeleton, digit), result["segments_m"], atol=1e-3)
    np.testing.assert_allclose(_rest_segments(skeleton, "ring"), _rest_segments(before, "ring"))


def test_lengths_are_measured_from_straight_digits_only():
    skeleton = _default_skeleton()
    hd.scale_hands(skeleton, {"L": LENGTHS})
    model = _model(skeleton)
    rng = np.random.default_rng(0)
    T, J = 400, len(model.joints)
    bend = rng.normal(0, 0.1, (T * J, 3))
    bend[T * J // 2:] *= 15  # the second half holds curled digits
    local = model.orient[None] @ Rotation.from_rotvec(bend).as_matrix().reshape(T, J, 3, 3)
    x, R = model.fk(np.zeros((T, 3)) + [0, 0, 1.0], local, model.offset)
    X = model.marker_positions(x, R, model.moffset)
    cams = _cameras()
    h = np.einsum("cij,tmj->tcmi", cams.P, np.concatenate([X, np.ones(X.shape[:2] + (1,))], 2))
    uv = h[..., :2] / h[..., 2:3]
    kp = bc.TrialKeypoints(np.arange(T) / 30.0, uv, np.ones(uv.shape[:3]), model.names)

    out = hd.digit_lengths(kp, cams, "left")

    for digit, result in LENGTHS.items():
        np.testing.assert_allclose(out[digit]["segments_m"], result["segments_m"], atol=2e-3)
        assert out[digit]["frames"] < T
