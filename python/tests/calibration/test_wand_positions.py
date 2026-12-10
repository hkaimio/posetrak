# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Camera positions from a few wand positions and fixed scene markers, on a synthetic room."""

import cv2
import numpy as np
import pytest
import yaml

from app.setup.fiducial_markers import load_marker_body_yaml
from posetrak.calibration.wand_extrinsics import WandCalibrationRefusal, WandCameraInput
from posetrak.calibration.wand_ground_frame import validate_ground_reference
from posetrak.calibration.wand_positions import solve_positions
from posetrak.data.wand import BODY_PATH, TARGET_PATH
from posetrak.analysis.wand_demonstrator import read_target

_K = np.array([[1800.0, 0, 1920], [0, 1800.0, 1080], [0, 0, 1]])
_CENTRES = {"a": (0.0, -4.0, 1.8), "b": (3.5, -2.0, 1.9), "c": (-3.5, -2.0, 1.6)}
_PLACES = ((0.0, 0.0, 0.0), (0.8, 0.5, 0.7), (-0.9, 0.3, -1.2))  # x, y, yaw on the floor


def _look_at(centre):
    forward = np.array([0.0, 0.0, 0.5]) - centre
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0, 0, 1.0])
    right /= np.linalg.norm(right)
    rotation = np.vstack((right, np.cross(forward, right), forward))
    return rotation, -rotation @ centre


def _project(points, label):
    rotation, translation = _look_at(np.array(_CENTRES[label]))
    return cv2.projectPoints(points, cv2.Rodrigues(rotation)[0], translation, _K, None)[0][:, 0]


@pytest.fixture(scope="module")
def room():
    text = BODY_PATH.read_text(encoding="utf-8")
    body = load_marker_body_yaml(text, rig_id="wand").marker_corners
    ground = validate_ground_reference(yaml.safe_load(text)["ground_reference"])
    to_floor = np.array([[1.0, 0, 0], [0, 0, -1], [0, 1, 0]])  # body +Y is up
    low = np.array([0, -ground.join_to_floor_m, 0])
    square = np.array([[-.07, .07, 0], [.07, .07, 0], [.07, -.07, 0], [-.07, -.07, 0]])
    scene = {"60": square + [1.2, 1.5, 0], "61": square + [-1.3, 1.4, 0],
             "62": square[:, [0, 2, 1]] + [0, 2.0, 1.0]}
    samples = {label: [] for label in _CENTRES}
    time_s = 0.0
    for x, y, yaw in _PLACES:
        turn = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]])

        def place(points):
            return (np.asarray(points) - low) @ to_floor.T @ turn.T + [x, y, 0]

        for step in range(20):  # four seconds of rest, then a move
            for label in _CENTRES:
                for marker, corners in body.items():
                    samples[label].append((time_s, str(marker), _project(place(corners), label)))
                for marker, corners in scene.items():
                    samples[label].append((time_s, marker, _project(corners, label)))
            time_s += 0.2
        for step in range(5):
            for label in _CENTRES:
                for marker, corners in body.items():
                    shifted = place(corners) + [0.1 * (step + 1), 0, 0.3]
                    samples[label].append((time_s, str(marker), _project(shifted, label)))
            time_s += 0.2
    cameras = [WandCameraInput(label, f"id-{label}", _K, _K, np.zeros(5), "k") for label in _CENTRES]
    return cameras, body, ground, samples


def test_cameras_and_floor_from_three_positions(room):
    solve = solve_positions(*room)

    assert len(solve.rests) == 3
    assert solve.scene_markers == ("60", "61", "62")
    states = {s.label: s for s in solve.calibration.cameras.values()}
    centres = {label: -s.R.T @ s.t.reshape(3) for label, s in states.items()}
    for first, second in (("a", "b"), ("a", "c")):
        assert np.linalg.norm(centres[first] - centres[second]) == pytest.approx(
            np.linalg.norm(np.subtract(_CENTRES[first], _CENTRES[second])), abs=0.005)
    for label, centre in centres.items():
        assert centre[2] == pytest.approx(_CENTRES[label][2], abs=0.005)  # height above floor
    assert [(tilt < 0.1, abs(height) < 0.002) for _, tilt, height in solve.floor_check] == [
        (True, True)] * 2
    assert max(solve.fit_px.values()) < 0.1


def test_a_camera_that_misses_every_position_is_named(room):
    cameras, body, ground, samples = room
    blind = {**samples, "c": [row for row in samples["c"] if row[1].startswith("6")]}

    with pytest.raises(WandCalibrationRefusal, match="c misses"):
        solve_positions(cameras, body, ground, blind)


def test_the_standard_body_is_the_standard_target(room):
    target, _ = read_target(TARGET_PATH)

    for marker in target["markers"]:
        assert np.allclose(room[1][str(marker["id"])], marker["corners"])
