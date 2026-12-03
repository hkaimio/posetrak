# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import cv2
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
    evaluate_floor_selection,
    fit_body_pose,
    floor_kind,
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


def _rotation(axis, angle_deg):
    return cv2.Rodrigues(np.asarray(axis, float) * np.radians(angle_deg))[0]


# The parent frame of the stops, deliberately aligned with nothing on the floor.
PARENT_FROM_FLOOR = (_rotation([0.6, -0.48, 0.64], 112.0), np.array([0.4, -1.3, 3.0]))
CAMERAS_ON_FLOOR = {"cam-a": np.array([3.0, 0.0, 1.9]), "cam-b": np.array([0.0, 4.0, 2.2])}
BODY = np.random.default_rng(7).uniform(-0.4, 0.4, (12, 3))


def _to_parent(points):
    rotation, translation = PARENT_FROM_FLOOR
    return points @ rotation.T + translation


def _stop(x=0.0, y=0.0, heading=0.0, raised=0.0, tilt=0.0):
    """Corners of the wand resting at a floor position, in the parent frame."""
    reference = _reference()
    # With the body's up axis vertical: heading about it, then a tilt about floor X.
    floor_from_body = _rotation([1, 0, 0], tilt) @ _rotation([0, 0, 1], heading)
    join = np.array([x, y, reference.join_to_floor_m + raised])
    return BODY, _to_parent((BODY - reference.join_body_xyz_m) @ floor_from_body.T + join)


def _evaluate(stops, primary=1, secondaries=()):
    return evaluate_floor_selection(
        _reference(), stops, primary, secondaries,
        camera_centres={label: _to_parent(c) for label, c in CAMERAS_ON_FLOOR.items()})


def _floor_frame(result, points):
    transform = result["T_ground_from_parent"]
    return points @ np.asarray(transform["R"]).T + np.asarray(transform["t"])


def test_floor_selection_recovers_the_floor_with_origin_and_x_from_the_primary():
    stops = {1: _stop(1.0, 0.5, heading=30.0), 2: _stop(3.5, 0.0, heading=140.0),
             3: _stop(0.0, 3.0, heading=-80.0)}

    result = _evaluate(stops, secondaries=(2, 3))

    cameras = _floor_frame(result, _to_parent(np.array(list(CAMERAS_ON_FLOOR.values()))))
    assert cameras[:, 2] == pytest.approx([1.9, 2.2], abs=1e-8)
    # The primary's join is above the origin, its leg axis along +X.
    join = _to_parent(np.array([[1.0, 0.5, 0.12]]))
    assert _floor_frame(result, join)[0] == pytest.approx([0.0, 0.0, 0.12], abs=1e-8)
    tip = _to_parent(np.array([1.0, 0.5, 0.12])
                     + _rotation([0, 0, 1], 30.0) @ [1.0, 0.0, 0.0])
    assert _floor_frame(result, tip[None])[0] == pytest.approx([1.0, 0.0, 0.12], abs=1e-8)
    assert np.linalg.det(result["T_ground_from_parent"]["R"]) == pytest.approx(1.0)
    for row in result["stops"]:
        assert row["height_residual_m"] == pytest.approx(0.0, abs=1e-8)
        assert not row["flagged"]
        assert row["leave_one_out"]["largest_camera_height_change_m"] < 1e-7
    assert result["stop_spread_m"] > 2.0
    assert result["warnings"] == []


def test_floor_selection_of_one_stop_is_the_single_stop_transform():
    body, points = _stop(1.0, 0.5, heading=30.0, tilt=1.3)
    points = points + np.random.default_rng(1).normal(0.0, 0.003, points.shape)
    rotation, translation, residuals = fit_body_pose(body, points)
    single = compute_ground_from_gauge(
        _reference(), rotation, translation,
        fit_residuals_m=np.linalg.norm(residuals, axis=1))

    result = _evaluate({1: (body, points)})

    for key, value in result["T_ground_from_parent"].items():
        assert np.asarray(value) == pytest.approx(
            np.asarray(single["T_ground_from_gauge"][key]), abs=1e-9)
    assert result["stops"][0]["leave_one_out"] is None
    assert result["stop_spread_m"] is None
    assert result["warnings"] == ["One stop only: no cross-check."]


def test_distant_stops_correct_the_tilt_of_the_primary():
    # 1.5 degrees of error in the primary puts a floor stop 3 m away 8 cm off its floor.
    stops = {1: _stop(tilt=1.5), 2: _stop(0.0, 3.0), 3: _stop(0.0, -3.0, heading=90.0)}
    alone = {row["period_id"]: row for row in _evaluate(stops)["periods"]}
    assert alone[2]["kind"] == "below this floor" and alone[3]["kind"] == "raised, level"

    result = _evaluate(stops, secondaries=(2, 3))

    up = np.asarray(result["plane"]["n"])
    truth = PARENT_FROM_FLOOR[0][:, 2]
    assert np.degrees(np.arccos(up @ truth)) < 0.2
    assert {row["kind"] for row in result["stops"]} == {"on this floor"}


def test_a_raised_stop_among_floor_stops_is_refused_and_listed_first():
    stops = {1: _stop(), 2: _stop(2.0, 0.0), 3: _stop(0.0, 2.0),
             4: _stop(1.0, 1.0, raised=0.49)}

    with pytest.raises(GroundFrameRefusal, match=r"furthest first: period 4 \+"):
        _evaluate(stops, secondaries=(2, 3, 4))
    # One floor stop and the stool: neither is on the plane between them.
    with pytest.raises(GroundFrameRefusal, match="period 4.*period 1|period 1.*period 4"):
        _evaluate(stops, secondaries=(4,))


@pytest.mark.parametrize("secondaries, match", [
    ((2,), "not on one floor"),                    # held: tilted
    ((3,), "not a usable stationary period: 3"),
    ((1,), "selected once"),
])
def test_floor_selection_refuses(secondaries, match):
    with pytest.raises(GroundFrameRefusal, match=match):
        _evaluate({1: _stop(), 2: _stop(2.0, 0.0, tilt=12.0)}, secondaries=secondaries)


def test_floor_selection_classifies_the_unused_periods_against_the_floor():
    stops = {1: _stop(), 2: _stop(1.0, raised=0.49), 3: _stop(2.0, raised=-0.3),
             4: _stop(3.0, tilt=10.0), 5: _stop(4.0, raised=0.02)}

    rows = {row["period_id"]: row for row in _evaluate(stops)["periods"]}

    assert [rows[x]["kind"] for x in range(1, 6)] == [
        "on this floor", "raised, level", "below this floor", "not flat", "on this floor"]
    assert rows[2]["height_residual_m"] == pytest.approx(0.49, abs=1e-8)
    assert rows[1]["role"] == "primary" and rows[2]["role"] == "unused"
    assert floor_kind(-0.3, 10.0) == "not flat"


def test_floor_selection_flags_a_disagreeing_stop_and_a_narrow_spread():
    stops = {1: _stop(), 2: _stop(0.4, 0.0, tilt=2.6)}

    result = _evaluate(stops, secondaries=(2,))
    far = _evaluate({1: _stop(), 2: _stop(3.0, 0.0, raised=0.08)}, secondaries=(2,))
    step = _evaluate({1: _stop(), 2: _stop(0.4, 0.0, raised=0.08)}, secondaries=(2,))

    assert any("do not check the floor tilt" in text for text in result["warnings"])
    assert result["stop_spread_m"] == pytest.approx(0.4, abs=0.05)
    assert result["stops"][0]["leave_one_out"]["up_change_deg"] > 0.5
    # A tilt of the plane takes up 8 cm over 3 m, but not over 0.4 m.
    assert far["warnings"] == []
    assert [row["flagged"] for row in step["stops"]] == [True, True]
    assert any("Period 2 differs" in text for text in step["warnings"])
