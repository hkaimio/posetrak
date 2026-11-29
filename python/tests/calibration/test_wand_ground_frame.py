# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import numpy as np
import pytest

from posetrak.calibration.wand_ground_frame import (
    GROUND_REFERENCE_SCHEMA,
    GroundFrameRefusal,
    build_ground_stop_proposals,
    camera_ground_diagnostics,
    choose_ground_stop,
    compose_camera_poses,
    compute_ground_from_gauge,
    fit_body_pose,
    validate_ground_reference,
)


def _reference():
    return validate_ground_reference({
        "schema": GROUND_REFERENCE_SCHEMA,
        "join_definition": "synthetic T centerline intersection",
        "join_body_xyz_m": [0.25, -0.1, 0.35],
        "leg_axis_body": [1.0, 0.0, 0.0],
        "hat_axis_body": [0.0, 1.0, 0.0],
        "join_to_floor_m": 0.12,
        "uncertainty_m": 0.003,
        "method": "synthetic-caliper-fixture",
    })


def test_ground_transform_and_camera_composition_recover_synthetic_frame():
    reference = _reference()
    body = np.array([
        [-0.2, -0.1, 0.0], [-0.1, 0.1, 0.0], [0.1, -0.1, 0.0], [0.2, 0.1, 0.0],
        [-0.3, 0.0, 0.2], [-0.3, 0.1, 0.3], [-0.2, 0.0, 0.3], [-0.2, 0.1, 0.2],
        [0.1, 0.0, -0.2], [0.2, 0.1, -0.2], [0.2, 0.0, -0.1], [0.1, 0.1, -0.1],
    ])
    angle = 0.4
    r_gb = np.array([[np.cos(angle), 0, np.sin(angle)], [0, 1, 0],
                     [-np.sin(angle), 0, np.cos(angle)]])
    t_gb = np.array([1.0, -0.7, 2.0])
    gauge_points = body @ r_gb.T + t_gb
    fitted_r, fitted_t, residual_vectors = fit_body_pose(body, gauge_points)
    transform = compute_ground_from_gauge(
        reference, fitted_r, fitted_t,
        fit_residuals_m=np.linalg.norm(residual_vectors, axis=1),
    )
    r_gg = np.asarray(transform["T_ground_from_gauge"]["R"])
    t_gg = np.asarray(transform["T_ground_from_gauge"]["t"])
    r_gb_def = np.asarray(transform["T_ground_from_body"]["R"])
    t_gb_def = np.asarray(transform["T_ground_from_body"]["t"])
    assert body @ (r_gg @ fitted_r).T + (r_gg @ fitted_t + t_gg) == pytest.approx(
        body @ r_gb_def.T + t_gb_def, abs=1e-10
    )
    assert r_gb_def @ reference.join_body_xyz_m + t_gb_def == pytest.approx(
        [0.0, 0.0, reference.join_to_floor_m], abs=1e-10
    )
    assert transform["height_uncertainty_m"] == pytest.approx(0.003)

    r_gauge_ground = r_gg.T
    t_gauge_ground = -r_gauge_ground @ t_gg
    expected_centers = {"cam-a": np.array([1.4, -0.2, 1.7]),
                        "cam-b": np.array([-0.5, 1.2, 2.4]),
                        "cam-c": np.array([0.2, 0.3, 1.1])}
    expected_rotations = {label: np.eye(3) for label in expected_centers}
    expected_rotations["cam-b"] = np.array([
        [np.cos(0.3), 0, np.sin(0.3)], [0, 1, 0],
        [-np.sin(0.3), 0, np.cos(0.3)],
    ])
    gauge_cameras = {}
    for label, center in expected_centers.items():
        wanted_r = expected_rotations[label]
        wanted_t = -wanted_r @ center
        gauge_r = wanted_r @ r_gg
        gauge_t = wanted_t - gauge_r @ t_gauge_ground
        gauge_cameras[label] = SimpleNamespace(R=gauge_r, t=gauge_t.reshape(3, 1))
    calibration = SimpleNamespace(cameras=gauge_cameras)
    original_rotations = {label: camera.R.copy() for label, camera in gauge_cameras.items()}
    grounded = compose_camera_poses(calibration, transform)
    assert calibration.cameras["cam-a"].R == pytest.approx(original_rotations["cam-a"])
    ground_from_camera = grounded.cameras["cam-a"]
    test_points_ground = np.array([[0.1, 0.2, 0.3], [-0.3, 0.1, 0.8]])
    gauge_from_ground = np.linalg.inv(r_gg) @ (test_points_ground - t_gg).T
    camera_from_ground_expected = (
        expected_rotations["cam-a"] @ test_points_ground.T
        - expected_centers["cam-a"][:, None]
    )
    camera_from_ground_actual = grounded.cameras["cam-a"].R @ test_points_ground.T + grounded.cameras["cam-a"].t
    assert camera_from_ground_actual == pytest.approx(camera_from_ground_expected, abs=1e-10)
    diagnostics = camera_ground_diagnostics(grounded)
    for row in diagnostics:
        center = expected_centers[row["camera"]]
        assert row["center_ground_xyz_m"] == pytest.approx(center, abs=1e-10)
        assert row["height_m"] == pytest.approx(center[2], abs=1e-10)
    assert diagnostics[0]["optical_axis_tilt_deg"] == pytest.approx(90.0)
    assert diagnostics[1]["optical_axis_tilt_deg"] == pytest.approx(90.0 - np.degrees(0.3))


def test_ground_reference_requires_a_measured_value_and_method():
    with pytest.raises(GroundFrameRefusal, match="no measured ground-reference"):
        validate_ground_reference(None)
    payload = {
        "schema": GROUND_REFERENCE_SCHEMA,
        "join_definition": "synthetic T junction",
        "join_body_xyz_m": [0, 0, 0], "leg_axis_body": [1, 0, 0],
        "hat_axis_body": [0, 1, 0], "join_to_floor_m": 0.1,
        "uncertainty_m": 0.0, "method": "",
    }
    with pytest.raises(GroundFrameRefusal, match="measurement method"):
        validate_ground_reference(payload)


def test_ground_transform_refuses_non_rigid_reference_stop():
    with pytest.raises(GroundFrameRefusal, match="does not fit the rigid wand model"):
        compute_ground_from_gauge(
            _reference(), np.eye(3), np.zeros(3),
            fit_residuals_m=np.array([0.0, 0.0, 0.04]),
        )


def _intersection(start, end, cameras=("a", "b", "c")):
    frames = tuple(SimpleNamespace(
        camera=camera,
        address=SimpleNamespace(ordinal=int(start * 10) + i),
        support_kind=SimpleNamespace(value="observed"),
    ) for i, camera in enumerate(cameras))
    return SimpleNamespace(
        start_s=start, end_s=end, representative_s=(start + end) / 2,
        cameras=cameras, frames=frames, support_mix=(("observed", len(cameras)),),
        pair_spread_s=0.001,
    )


def test_ground_stop_proposals_list_earliest_first_and_require_explicit_selection():
    selection = SimpleNamespace(
        # The later stop is longer; time still decides the order.
        intersections=(_intersection(10.0, 20.0), _intersection(0.0, 4.0)),
        exclusions=(),
    )
    proposals = build_ground_stop_proposals(selection, {}, minimum_hold_s=3.0)
    assert [(row["index"], row["start_s"]) for row in proposals["proposals"]] == [
        (1, 0.0), (2, 10.0)]
    assert proposals["confirmation_required"] is True
    assert choose_ground_stop(proposals["proposals"], None) is None
    assert choose_ground_stop(proposals["proposals"], "2")["start_s"] == 10.0
    assert choose_ground_stop(proposals["proposals"], "time:11.0")["index"] == 2


def test_ground_stop_proposals_refuse_no_common_hold_and_too_few_cameras():
    from types import SimpleNamespace

    selection = SimpleNamespace(intersections=(), exclusions=())
    too_few = build_ground_stop_proposals(selection, {"a": [object()]})
    assert too_few["refusal_reason"] == "too_few_cameras"
    moving = build_ground_stop_proposals(selection, {"a": [], "b": [], "c": []})
    assert moving["refusal_reason"] == "moving_or_no_stationary_run"
    short = SimpleNamespace(intersections=(), exclusions=(SimpleNamespace(reason="run_too_short_after_guard"),))
    short_binding = SimpleNamespace(run=SimpleNamespace(samples=[1, 2]))
    no_long_hold = build_ground_stop_proposals(short, {
        "a": [short_binding], "b": [short_binding], "c": [short_binding],
    })
    assert no_long_hold["refusal_reason"] == "no_interval_meets_minimum_hold"
