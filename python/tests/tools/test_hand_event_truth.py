# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""hand_event_truth: undistortion as the tracker does it, and the event figures of a synthetic rig
whose tracked hands sit a known distance and rotation off the dots."""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools" / "gt"))
import hand_event_truth as het  # noqa: E402

K = np.array([[1000.0, 0, 960], [0, 1000, 540], [0, 0, 1]])
K_ORIG = np.array([[920.0, 0, 950], [0, 925, 548], [0, 0, 1]])        # differs from K, as on wide lenses
DIST = np.array([-0.21, 0.05, 0.001, -0.0005, -0.004, 0.02, -0.01, 0.003, 0, 0, 0, 0, 0, 0])   # rational model


def rig() -> np.ndarray:
    """Three cameras 3 m from the origin looking at it, as (3, 3, 4) projections of matrix K."""
    P = []
    for yaw in (-0.6, 0.0, 0.7):
        C = 3 * np.array([np.sin(yaw), -np.cos(yaw), 0.0]) + [0, 0, 1.2]
        z = -C / np.linalg.norm(C)
        x = np.cross(z, [0, 0, 1.0]); x /= np.linalg.norm(x)
        R = np.stack([x, np.cross(z, x), z])
        P.append(K @ np.hstack([R, (-R @ C)[:, None]]))
    return np.stack(P)


def project(P: np.ndarray, X: np.ndarray) -> np.ndarray:
    h = P @ np.append(X, 1.0)
    return h[:2] / h[2]


def test_undistortion_inverts_the_original_matrix_and_every_coefficient_into_the_new_matrix():
    rng = np.random.default_rng(1)
    rays = np.c_[rng.uniform(-0.8, 0.8, (50, 2)), np.ones(50)]
    distorted = cv2.projectPoints(rays, np.zeros(3), np.zeros(3), K_ORIG, DIST)[0].reshape(-1, 2)
    expected = (rays @ K.T)[:, :2]
    assert np.abs(het.undistort(distorted, K_ORIG, DIST, K) - expected).max() < 1e-3


def test_event_figures_measure_the_distance_and_rotation_the_tracked_hands_are_off_by():
    P = rig()
    t_event = 130.2
    centre = round(t_event * het.BUCKETS_PER_S)
    dots = {"index_L": np.array([0.03, 0.0, 1.20]), "index_R": np.array([-0.04, 0.0, 1.20]),
            "pinky_R": np.array([-0.04, 0.0, 1.14]), "wrist_uln_R": np.array([-0.05, -0.10, 1.12])}
    # sightings in every camera for 9 buckets; one camera mislabels index_R in one bucket
    sightings = {s: {b: {ci: project(P[ci], X) for ci in range(3)} for b in range(centre - 4, centre + 5)}
                 for s, X in dots.items()}
    sightings["index_R"][centre][2] = project(P[2], dots["pinky_R"])
    observed = het.triangulate_slots(sightings, P)
    assert np.allclose(observed["index_R"][centre], dots["index_R"], atol=1e-6)

    # tracked: the right hand rotated 20 degrees about its centroid and moved 5 cm to the right
    names = ["index_R", "pinky_R", "wrist_uln_R"]
    c = np.mean([dots[n] for n in names], axis=0)
    R = cv2.Rodrigues(np.radians(20) * np.array([0, 1.0, 0]))[0]
    tracked = {n: {centre: R @ (dots[n] - c) + c + [-0.05, 0, 0]} for n in names}
    tracked["index_L"] = {centre: dots["index_L"]}

    ev = het.event_measures(observed, tracked, t_event)
    pair = next(p for p in ev["pairs"] if (p["a"], p["b"]) == ("index_L", "index_R"))
    assert abs(pair["observed_cm"] - 7.0) < 1e-4
    expected = 100 * np.linalg.norm(dots["index_L"] - tracked["index_R"][centre])
    assert abs(pair["tracked_cm"] - expected) < 1e-4
    assert abs(ev["rotation"]["R"]["degrees"] - 20) < 1e-3 and ev["rotation"]["R"]["fit_residual_cm"] < 1e-4
    assert "L" not in ev["rotation"]                                 # one left dot gives no rotation
    assert ev["observed"]["index_R"]["buckets"] == 5


def test_lateral_shift_is_the_median_along_the_left_direction():
    left = np.tile([0.0, 1, 0], (5, 1))
    tracked = np.zeros((5, 3)); tracked[:, 1] = [0.03, 0.04, 0.05, np.nan, 0.5]; tracked[:, 0] = 1.0
    assert abs(het.lateral_shift(tracked, np.zeros((5, 3)), left) - 4.5) < 1e-9
