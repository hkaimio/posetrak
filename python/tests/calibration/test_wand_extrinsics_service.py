# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0

import cv2
import numpy as np
import pytest

from posetrak.calibration.marker_domain import marker_local_corners
from posetrak.calibration.wand_extrinsics import (
    WandCalibrationRefusal,
    WandCameraInput,
    WandPoseInput,
    _anchor_pose,
    _pose_marker_groups,
    solve_wand_observations,
)


def _fixture(n_cameras=4, disconnected=False):
    K = np.array([[900.0, 0.0, 640.0], [0.0, 900.0, 360.0], [0.0, 0.0, 1.0]])
    cameras = []
    positions = []
    locations = [(-2.0, -0.3, -2.0), (2.0, 0.1, -2.0), (-0.5, -2.0, -2.0),
                 (0.7, 2.3, -2.0), (-2.3, -1.7, -2.0), (2.2, 1.8, -2.0)]
    for i in range(n_cameras):
        R, t = np.eye(3), -np.asarray(locations[i], float)
        label = f"cam-{i}"
        cameras.append(WandCameraInput(label, f"instance-{i}", K, K, np.zeros((1, 5)), f"intr-{i}"))
        positions.append((R, t))

    marker_transforms = [
        ("51", np.eye(3), np.array([-0.20, 0.0, 0.0])),
        ("52", cv2.Rodrigues(np.array([0.0, 1.57079632679, 0.0]))[0], np.array([0.20, 0.0, 0.0])),
        ("53", cv2.Rodrigues(np.array([1.57079632679, 0.0, 0.0]))[0], np.array([0.0, 0.20, 0.20])),
        ("56", cv2.Rodrigues(np.array([0.0, 0.0, 1.57079632679]))[0], np.array([0.0, -0.20, -0.20])),
    ]
    body = {mid: corners @ rotation.T + center
            for mid, rotation, center in marker_transforms
            for corners in [marker_local_corners(0.141)]}
    poses = []
    for i in range(12):
        body_R = np.eye(3) if i == 0 else cv2.Rodrigues(np.array([0.06 * np.sin(i), 0.05 * np.cos(i / 2), 0.08 * i]))[0]
        body_t = np.zeros(3) if i == 0 else np.array([0.15 * np.sin(i / 2), 0.12 * np.cos(i / 3), 0.05 * np.sin(i / 3)])
        obs = {}
        for camera_index, (camera, (R, t)) in enumerate(zip(cameras, positions)):
            if disconnected and ((i < 6 and camera_index >= 3) or (i >= 6 and camera_index < 3)):
                continue
            marker_observations = {}
            for mid, corners in body.items():
                xyz = corners @ body_R.T + body_t
                pixels = cv2.projectPoints(xyz, cv2.Rodrigues(R)[0], t, K, np.zeros((1, 5)))[0].reshape(4, 2)
                marker_observations[mid] = pixels
            obs[camera.label] = marker_observations
        poses.append(WandPoseInput(i + 1, i * 0.8, obs,
            {camera: i * 10 + j for j, camera in enumerate(obs)},
            {camera: "observed" for camera in obs}))
    return cameras, body, poses, positions


def test_service_recovers_camera_poses_and_reports_held_out_quality():
    cameras, body, poses, positions = _fixture()
    true_baseline = np.linalg.norm(positions[0][1] - positions[1][1])
    result = solve_wand_observations(cameras, body, poses,
        tape_baselines_m={"cam-0/cam-1": true_baseline})
    assert result.diagnostics["pose_count"] == 12
    assert result.diagnostics["gauge"] == {"kind": "camera-origin", "camera": "cam-0"}
    assert result.diagnostics["support_mix"] == {"observed": 48}
    assert result.diagnostics["tape_comparison"]["cam-0/cam-1"]["difference_m"] == pytest.approx(0.0, abs=0.02)
    primary = result.diagnostics["splits"][0]
    assert len(primary["held_out_pose_ids"]) == 3
    assert all(primary["held_out"]["reprojection_px"][camera.label]["n"] > 0 for camera in cameras)
    assert [row["pose_id"] for row in primary["held_out"]["per_pose"]] == primary["held_out_pose_ids"]
    assert [row["pose_id"] for row in primary["fit_observation_diagnostics"]] == primary["training_pose_ids"]
    assert primary["held_out"]["rigid_shape_rms_m"]["p95"] < 1e-5
    assert result.calibration.cameras["cam-0"].R == pytest.approx(np.eye(3), abs=1e-6)
    assert result.calibration.cameras["cam-0"].t.reshape(3) == pytest.approx(np.zeros(3), abs=1e-6)


def test_service_refuses_disconnected_camera_overlap_graph():
    cameras, body, poses, _ = _fixture(n_cameras=6, disconnected=True)
    with pytest.raises(WandCalibrationRefusal, match="overlap graph is disconnected"):
        solve_wand_observations(cameras, body, poses)


def test_service_refuses_image_space_degenerate_geometry():
    cameras, body, poses, _ = _fixture()
    flat = []
    for pose in poses:
        obs = {camera: {marker: np.tile(np.array([[640.0, 360.0]]), (4, 1))
                        for marker in markers}
               for camera, markers in pose.observations.items()}
        flat.append(WandPoseInput(pose.pose_id, pose.time_s, obs, pose.frame_ordinals, pose.support_kinds))
    with pytest.raises(WandCalibrationRefusal, match="image-space position/orientation variation"):
        solve_wand_observations(cameras, body, flat)


def test_service_refuses_nearly_planar_marker_body_geometry():
    cameras, body, poses, _ = _fixture()
    planar = {marker: corners.copy() for marker, corners in body.items()}
    for corners in planar.values():
        corners[:, 2] = 0.0
    with pytest.raises(WandCalibrationRefusal, match="marker-body geometry is nearly planar"):
        solve_wand_observations(cameras, planar, poses)


def test_anchor_prefers_a_pose_with_nonplanar_known_corners_in_each_camera():
    cameras, body, poses, _ = _fixture()
    planar = poses[0]
    planar_obs = {camera: {"51": markers["51"]}
                  for camera, markers in planar.observations.items()}
    planar = WandPoseInput(planar.pose_id, planar.time_s, planar_obs,
                           planar.frame_ordinals, planar.support_kinds)
    selected, geometry = _anchor_pose([planar, poses[1]], [camera.label for camera in cameras], body)
    assert selected.pose_id == poses[1].pose_id
    assert all(row["marker_count"] > 1 for row in geometry.values())


def test_free_marker_groups_are_unique_per_stop_and_marker():
    _, body, poses, _ = _fixture()
    groups = _pose_marker_groups(poses[:3], body, {}, poses[0])
    expected = (len(poses[:3]) - 1) * len(body)
    assert len(groups) == expected
    assert len({group.marker_id for group in groups}) == expected
    assert all(group.cameras_observing() == set(poses[1].observations) for group in groups)


def test_service_refuses_pose_with_less_than_three_cameras():
    cameras, body, poses, _ = _fixture()
    pose = poses[0]
    with pytest.raises(WandCalibrationRefusal, match="fewer than three contributing cameras"):
        solve_wand_observations(cameras, body, [WandPoseInput(
            pose.pose_id, pose.time_s, dict(list(pose.observations.items())[:2]),
            pose.frame_ordinals, pose.support_kinds,
        ), *poses[1:]])


def test_service_refuses_too_few_stops_before_solving():
    cameras, body, poses, _ = _fixture()
    with pytest.raises(WandCalibrationRefusal, match="need at least 10"):
        solve_wand_observations(cameras, body, poses[:9])



def test_explicit_range_limits_scanner_inputs():
    from types import SimpleNamespace
    from posetrak.calibration.wand_extrinsics import _scan_ranges, _scan_selected_runs

    class Clock:
        videos = {"vid": SimpleNamespace(ledger=SimpleNamespace(frames=range(10)))}

        def address(self, video_id, ordinal):
            return ordinal

        def time_for_frame(self, ordinal):
            return SimpleNamespace(usable=ordinal != 4, time_s=ordinal * 0.5,
                                   support_kind="unqualified" if ordinal >= 7 else "observed")

    rows = {"cam": dict(video_id="vid", first_video_frame=0, last_video_frame=9, actual_fps=2)}
    clock = Clock()
    ranges = _scan_ranges(clock, rows, 1.5, 3.5)
    decoded = []
    def scan(path, detector, first, end, **kwargs):
        decoded.extend(range(first, end))
        return []
    _scan_selected_runs(scan, "video", object(), ranges["cam"], 1, lambda _: None)
    assert decoded == [3, 5, 6]
    with pytest.raises(WandCalibrationRefusal, match="outside the take"):
        _scan_ranges(clock, rows, 0.0, 6.0)
    with pytest.raises(WandCalibrationRefusal, match="no qualified frames for cam"):
        _scan_ranges(clock, rows, 3.5, 4.5)


@pytest.mark.parametrize("start,end", [(1, 1), (2, 1), (None, 1), (0, float("inf"))])
def test_refuse_empty_or_invalid_solve_range(start, end):
    from posetrak.calibration.wand_extrinsics import _validate_solve_range

    with pytest.raises(WandCalibrationRefusal, match="start before end"):
        _validate_solve_range(start, end)


def test_camera_seeing_only_coplanar_markers_is_initialised_from_several_stops():
    cameras, body, poses, positions = _fixture()
    coplanar = []
    for pose in poses:
        obs = dict(pose.observations)
        obs["cam-3"] = {"51": obs["cam-3"]["51"]}
        coplanar.append(WandPoseInput(pose.pose_id, pose.time_s, obs,
                                      pose.frame_ordinals, pose.support_kinds))
    _, geometry = _anchor_pose(coplanar, [camera.label for camera in cameras], body)
    assert not geometry["cam-3"]["conditioned"]

    result = solve_wand_observations(cameras, body, coplanar)
    primary = result.diagnostics["splits"][0]
    assert primary["anchor_geometry_by_camera"]["cam-3"]["initialisation"] == "multi_stop"
    solved = result.calibration.cameras["cam-3"]
    expected_t = positions[3][1] - positions[0][1]
    assert solved.R == pytest.approx(np.eye(3), abs=1e-5)
    assert solved.t.reshape(3) == pytest.approx(expected_t, abs=1e-4)
    assert primary["held_out"]["reprojection_px"]["cam-3"]["p95"] < 0.01


@pytest.mark.parametrize("pixels, shape, good, words", [
    ({"a": 1.0, "b": 5.0, "c": 2.0}, 0.010, True, "Good: largest error 5.0 px (b), wand shape 10.0 mm."),
    ({"a": 1.0, "b": 9.0, "c": 2.0, "d": 1.0}, 0.004, False, "untick b"),
    ({"a": 7.0, "b": 9.0, "c": 2.0}, 0.004, False, "chosen wand"),
    ({"a": 1.0, "b": 2.0, "c": 2.0}, 0.020, False, "chosen wand"),
    ({"a": 1.0, "b": None, "c": 2.0}, 0.004, False, "check b"),
    ({"a": 1.0, "b": 2.0, "c": 2.0}, None, False, "Quality unknown"),
])
def test_quality_text_judges_the_held_out_positions(pixels, shape, good, words):
    from posetrak.calibration.wand_extrinsics import quality_text

    found, text = quality_text({"splits": [{"held_out": {
        "reprojection_px": {k: {"p95": v} for k, v in pixels.items()},
        "rigid_shape_rms_m": {"p95": shape}}}]})
    assert found is good and words in text
    assert quality_text({})[0] is False
