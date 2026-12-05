# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""Marker-to-bone fitting (posetrak.markers.bones) and tracklet filtering on synthetic data."""
from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("cv2")

from app.setup.extrinsics_solver import CamCalibState  # noqa: E402
from posetrak.markers.bones import BodyPose, fit_bones, marker_track, triangulate  # noqa: E402


def _camera(position: np.ndarray, look_at: np.ndarray) -> CamCalibState:
    forward = look_at - position
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    R = np.array([right, down, forward])
    K = np.array([[1000.0, 0, 960.0], [0, 1000.0, 540.0], [0, 0, 1.0]])
    return CamCalibState(
        video_id="c", label="c", R=R, t=(-R @ position).reshape(3, 1), K=K, K_orig=K.copy(),
        dist=np.zeros((1, 4)), fisheye=False, file_path="", first_frame=0, last_frame=0,
    )


def _project(state: CamCalibState, X: np.ndarray) -> tuple[float, float]:
    p = state.K @ (state.R @ X + state.t.ravel())
    return float(p[0] / p[2]), float(p[1] / p[2])


def test_triangulation_recovers_the_point_seen_by_two_cameras():
    states = {
        "a": _camera(np.array([3.0, 0.0, 1.5]), np.array([0.0, 0.0, 1.0])),
        "b": _camera(np.array([0.0, 3.0, 1.5]), np.array([0.0, 0.0, 1.0])),
    }
    X = np.array([0.1, -0.2, 1.1])
    got = triangulate([("a", _project(states["a"], X)), ("b", _project(states["b"], X))], states)
    assert np.allclose(got, X, atol=1e-6)
    assert triangulate([("a", _project(states["a"], X))], states) is None


class _FakePose(BodyPose):
    """Two bones: 'moving' swings about the origin, 'still' stays put."""

    def __init__(self) -> None:  # noqa: D107
        self.times = np.arange(0, 2, 0.05)

    def joint_frames(self, t: float):
        c, s = np.cos(t * 2), np.sin(t * 2)
        moving = np.eye(4)
        moving[:3, :3] = [[c, -s, 0], [s, c, 0], [0, 0, 1]]
        moving[:3, 3] = [0.0, 0.0, 1.0]
        return {"moving": moving, "still": np.eye(4)}


def test_a_marker_on_a_moving_bone_has_no_spread_in_that_bone_frame():
    pose = _FakePose()
    offset = np.array([0.2, 0.05, 0.1])
    times = pose.times
    points = np.array([(pose.joint_frames(t)["moving"] @ np.append(offset, 1.0))[:3] for t in times])
    fits = fit_bones(times, points, pose)
    assert fits[0].joint == "moving" and fits[0].spread_m < 1e-9
    assert np.allclose(fits[0].offset, offset)
    assert fits[1].joint == "still" and fits[1].spread_m > 0.1


def test_marker_track_needs_two_cameras_at_the_same_time():
    states = {
        "a": _camera(np.array([3.0, 0.0, 1.5]), np.array([0.0, 0.0, 1.0])),
        "b": _camera(np.array([0.0, 3.0, 1.5]), np.array([0.0, 0.0, 1.0])),
    }
    X = np.array([0.0, 0.0, 1.0])
    obs = {
        0: [("a", _project(states["a"], X)), ("b", _project(states["b"], X))],
        1: [("a", _project(states["a"], X))],
    }
    times, points = marker_track(obs, states)
    assert len(times) == 1 and np.allclose(points[0], X, atol=1e-6)


def test_votes_of_different_windows_for_the_same_place_are_clustered():
    from posetrak.markers.calibrate import GroupTrack, SlotTest, cluster_tests

    def track(window):
        return GroupTrack(window, [], np.zeros(0), np.zeros((0, 3)))

    def test(slot, joint, offset, spread=0.004):
        return SlotTest(slot, joint, spread, 0.01, np.array(offset), 100)

    clusters = cluster_tests([
        (track((0, 6)), [test("knee_lat_R", "shin.R", [0.0, 0.05, 0.10])]),
        (track((3, 9)), [test("knee_lat_R", "shin.R", [0.005, 0.052, 0.10])]),   # same marker, another window
        (track((3, 9)), [test("knee_med_R", "shin.R", [0.0, -0.05, 0.10])]),     # 10 cm away
        (track((6, 12)), [test("hip_R", "thigh.R", [0.0, 0.05, 0.10])]),         # same offset, other bone
        (track((6, 12)), []),                                                    # fits no slot
    ])
    assert sorted((c.joint, len(c.windows)) for c in clusters) == [("shin.R", 1), ("shin.R", 2), ("thigh.R", 1)]


def test_a_track_must_be_rigid_on_the_bone_and_near_where_the_slot_is_expected():
    from types import SimpleNamespace

    from posetrak.markers.calibrate import CalibrationContext, GroupTrack, test_track
    from posetrak.markers.catalog import Slot

    pose = _FakePose()
    pose.layout = SimpleNamespace(joints=[SimpleNamespace(name="moving", parent="", bone_tip_offset=np.array([0, 0.4, 0]),
                                                           offset=np.zeros(3))])
    knee = Slot("knee", "moving", along=0.0)
    ankle = Slot("ankle", "moving", along=1.0)
    ctx = CalibrationContext(None, "", "", {}, None, {}, None, pose, [knee, ankle])
    times = pose.times
    near_knee = np.array([0.0, 0.03, 0.04])
    points = np.array([(pose.joint_frames(t)["moving"] @ np.append(near_knee, 1.0))[:3] for t in times])
    tests = test_track(ctx, GroupTrack((0, 2), [], times, points))
    assert [t.slot for t in tests] == ["knee"]            # the ankle is 0.4 m further along the bone
    assert tests[0].spread_m < 1e-9


def test_single_camera_fit_recovers_the_offset_when_the_bone_turns():
    from posetrak.markers.bones import fit_offset_from_rays

    state = _camera(np.array([3.0, 0.0, 1.5]), np.array([0.0, 0.0, 1.0]))
    pose = _FakePose()
    offset = np.array([0.2, 0.05, 0.1])
    times = pose.times
    pixels = np.array([_project(state, (pose.joint_frames(t)["moving"] @ np.append(offset, 1.0))[:3]) for t in times])
    fit = fit_offset_from_rays(times, pixels, state, pose, "moving", prior=np.array([0.0, 0.0, 0.0]))
    assert np.linalg.norm(fit.offset - offset) < 0.01 and fit.reproj_rms_px < 0.5


def test_one_marker_fills_one_slot_and_two_markers_on_one_bone_take_different_slots():
    from types import SimpleNamespace

    from posetrak.markers.calibrate import CalibrationContext, Chain, ChainFit, SlotTest, assign_slots
    from posetrak.markers.catalog import Slot

    ctx = CalibrationContext(None, "", "", {}, None, {}, None, None,
                             [Slot("knee_lat_R", "shin.R", along=0.0), Slot("knee_med_R", "shin.R", along=0.0),
                              Slot("hip_R", "thigh.R", along=0.0)])

    def fit(window, tests):
        return ChainFit(Chain([window], set(), np.zeros(0), np.zeros((0, 3))), tests)

    def test(slot, joint, offset, cost_dist):
        return SlotTest(slot, joint, 0.005, cost_dist, np.array(offset), 200)

    a = [test("knee_lat_R", "shin.R", [0.05, 0, 0], 0.02), test("knee_med_R", "shin.R", [0.05, 0, 0], 0.03)]
    b = [test("knee_lat_R", "shin.R", [-0.05, 0, 0], 0.02), test("knee_med_R", "shin.R", [-0.05, 0, 0], 0.025)]
    c = [test("hip_R", "thigh.R", [0.0, 0.05, 0.0], 0.02), test("knee_lat_R", "thigh.R", [0.0, 0.05, 0.0], 0.1)]
    placements, left = assign_slots(ctx, [fit((0, 6), a), fit((3, 9), a), fit((0, 6), b), fit((0, 6), c)])
    got = {p.slot: p.offset[0] for p in placements}
    assert sorted(got) == ["hip_R", "knee_lat_R", "knee_med_R"]     # every slot once
    assert got["knee_lat_R"] != got["knee_med_R"] and not left      # the two markers got different slots


def test_names_ask_for_directions_relative_to_the_limbs_own_side():
    from posetrak.markers.catalog import Slot
    from posetrak.markers.naming import role_direction

    assert role_direction(Slot("knee_lat_R", "shin.R")) == (1.0, 0.0)
    assert role_direction(Slot("knee_lat_L", "shin.L")) == (-1.0, 0.0)     # lateral is away from the midline
    assert role_direction(Slot("knee_med_L", "shin.L")) == (1.0, 0.0)
    assert role_direction(Slot("knee_front_R", "shin.R")) == (0.0, 1.0)
    assert role_direction(Slot("toe_pinky_L", "foot.L")) == (-1.0, 0.0)    # the little toe is lateral
    assert role_direction(Slot("toe_L", "foot.L")) == (1.0, 0.0)
    assert role_direction(Slot("temple_L", "head")) == (-1.0, 0.0)
    assert role_direction(Slot("sacrum", "hips")) == (0.0, -1.0)
    assert role_direction(Slot("wrist_rad_R", "forearm.R")) is None        # depends on how the hand is held


def test_a_disagreeing_direction_costs_and_an_agreeing_one_does_not():
    from types import SimpleNamespace

    from posetrak.markers.catalog import Slot
    from posetrak.markers.naming import direction_penalty

    # a pose where the bone stands upright and the body faces +y (right is +x)
    frames = {"shoulder.R": np.eye(4), "shoulder.L": np.eye(4), "bone": np.eye(4)}
    frames["shoulder.R"][:3, 3] = [0.2, 0, 1.4]
    frames["shoulder.L"][:3, 3] = [-0.2, 0, 1.4]
    up_bone = np.eye(4)
    up_bone[:3, :3] = [[1, 0, 0], [0, 0, -1], [0, 1, 0]]       # local y -> world z (the bone is upright)
    frames["bone"] = up_bone
    pose = SimpleNamespace(times=np.array([0.0]), joint_frames=lambda t: frames)
    lateral = Slot("knee_lat_R", "bone")
    assert direction_penalty(pose, lateral, "bone", np.array([0.05, 0.0, 0.0])) < 1e-6       # to the right: yes
    assert direction_penalty(pose, lateral, "bone", np.array([-0.05, 0.0, 0.0])) > 5.9       # to the left: no
    assert direction_penalty(pose, lateral, "bone", np.array([0.005, 0.0, 0.0])) == 1.5      # hugs the axis
    assert direction_penalty(pose, Slot("wrist_rad_R", "bone"), "bone", np.array([-0.05, 0, 0])) == 0.0


def test_reference_placement_round_trips_and_mirroring_negates_the_lateral_part():
    from posetrak.markers.reference import body_axes, from_reference, to_reference

    right, front, up = body_axes(np.array([0.2, 0, 1.4]), np.array([-0.2, 0, 1.4]), np.array([0, 0.05, 0.6]))
    assert np.allclose(right, [1, 0, 0]) and np.allclose(front @ up, 0, atol=1e-9)
    head_r, tail_r = np.array([0.1, 0, 0.9]), np.array([0.1, 0.0, 0.45])          # right shin, pointing down
    head_l, tail_l = np.array([-0.1, 0, 0.9]), np.array([-0.1, 0.0, 0.45])        # its mirror image
    position = np.array([0.16, 0.03, 0.8])                                         # outside and in front of it
    normal = np.array([1.0, 0.2, 0.0])
    placement = to_reference(head_r, tail_r, front, up, position, normal)
    back, back_normal = from_reference(head_r, tail_r, front, up, placement)
    assert np.allclose(back, position) and np.allclose(back_normal, normal / np.linalg.norm(normal))
    mirrored = to_reference(head_l, tail_l, front, up, position * [-1, 1, 1], normal * [-1, 1, 1])
    assert np.isclose(mirrored["along"], placement["along"]) and np.isclose(mirrored["anterior"], placement["anterior"])
    assert np.isclose(mirrored["lateral"], -placement["lateral"])
    assert np.isclose(mirrored["normal"][1], -placement["normal"][1])


def test_a_bone_pointing_forward_uses_up_as_its_anterior_direction():
    from posetrak.markers.reference import bone_frame

    front, up = np.array([0, 1.0, 0]), np.array([0, 0, 1.0])
    frame = bone_frame(np.zeros(3), np.array([0, 0.15, -0.03]), front, up)          # a foot
    assert frame[:, 2] @ up > 0.9                                                    # anterior is dorsal


def test_placements_are_written_into_a_module_keeping_its_comments_and_other_markers():
    from posetrak.markers.catalog import load_marker_module
    from posetrak.markers.reference import apply_placements

    text = (
        "# a comment\nmodule: m\nmarkers:\n"
        "  - {name: knee_R, parent_joint: shin.R, along: 0.0, mirror: true}   # lateral\n"
        "  - {name: nose, parent_joint: head}\n"
    )
    new, changed = apply_placements(text, {"knee_R": {"along": 0.05, "lateral": 0.06, "anterior": -0.01,
                                                      "normal": [0.0, 1.0, 0.1]}})
    assert changed == ["knee_R"] and "# a comment" in new and "# lateral" in new and "{name: nose, parent_joint: head}" in new
    module = load_marker_module(new)
    knee_r, knee_l = module.slots[0], module.slots[1]
    assert (knee_r.along, knee_r.lateral, knee_r.anterior, knee_r.normal) == (0.05, 0.06, -0.01, (0.0, 1.0, 0.1))
    assert (knee_l.lateral, knee_l.normal) == (-0.06, (0.0, -1.0, 0.1))        # the mirror image


def test_along_is_kept_as_a_distance_when_the_armature_ends_its_bone_elsewhere():
    from posetrak.markers.reference import rescale_along

    placement = {"along": 2.5, "bone_length": 0.024}                 # 6 cm up a pelvis bone the armature made short
    assert abs(rescale_along(placement, 0.12)["along"] - 0.5) < 1e-9  # half of a 12 cm pelvis bone
    assert rescale_along({"along": 0.3}, 0.12)["along"] == 0.3        # nothing to rescale from


def test_a_slot_with_a_full_placement_is_expected_where_the_reference_body_has_it():
    from types import SimpleNamespace

    from posetrak.markers.calibrate import CalibrationContext, nominal_placement
    from posetrak.markers.catalog import Slot

    # a bone from (0,0,1) down to (0,0,0.5); the joint frame is rotated so that its local y runs down
    bones = {"bone": (np.array([0.0, 0, 1.0]), np.array([0.0, 0, 0.5]))}
    frame = np.eye(4)
    frame[:3, :3] = [[1, 0, 0], [0, 0, 1], [0, -1, 0]]   # local y -> world -z, local z -> world +y... (front)
    frame[:3, 3] = [0, 0, 1.0]
    ctx = CalibrationContext(None, "", "", {}, None, {}, None, SimpleNamespace(layout=None), [], bones, {"bone": frame})
    slot = Slot("s", "bone", along=0.5, lateral=0.0, anterior=0.06, normal=(0.0, 0.0, 1.0))
    offset, normal = nominal_placement(ctx, slot)
    # half way down the bone, 6 cm in front of it: in the bone's own frame 0.25 m along y
    assert abs(offset[1] - 0.25) < 1e-9 and abs(np.linalg.norm(offset) - np.hypot(0.25, 0.06)) < 1e-9
    assert abs(np.linalg.norm(normal) - 1.0) < 1e-9


def test_the_attachment_set_keeps_markers_the_calibration_did_not_find_at_their_reference_place():
    import yaml
    from types import SimpleNamespace

    from posetrak.markers.attachment import attachment_document
    from posetrak.markers.calibrate import Placement

    layout = SimpleNamespace(joints=[SimpleNamespace(name="shin.R", parent="thigh.R", bone_tip_offset=np.array([0, 0.4, 0]),
                                                      offset=np.zeros(3))])
    pose = SimpleNamespace(layout=layout)
    found = Placement("knee_lat_R", "shin.R", np.array([0.05, 0.02, 0.0]), 0.004, 800, 5)
    nominal = {"knee_lat_R": ("shin.R", np.array([0.04, 0.0, 0.0]), None),
               "knee_front_R": ("shin.R", np.array([0.0, 0.0, 0.06]), np.array([0.0, 0.0, 1.0]))}
    doc = yaml.safe_load(attachment_document([found], pose, module="m", topology=None, topology_hash=None,
                                             calibration={}, nominal=nominal,
                                             normals={"knee_lat_R": np.array([1.0, 0.0, 0.0])}))
    by_name = {m["name"]: m for m in doc["markers"]}
    assert by_name["knee_lat_R"]["offset"] == [0.05, 0.02, 0.0] and by_name["knee_lat_R"]["confidence"] == "high"
    assert by_name["knee_front_R"]["confidence"] == "nominal" and by_name["knee_front_R"]["normal"] == [0.0, 0.0, 1.0]


def test_a_slot_is_taken_by_one_tracklet_at_a_time_in_a_camera_and_the_loser_takes_its_next_slot():
    from posetrak.markers.autolabel import TrackletScore, assign

    inf = np.inf

    def score(tid, first, last, cost):
        return TrackletScore("cam", tid, first, last, np.array(cost, float))

    a = score(1, 0, 100, [10.0, 30.0, inf])        # slot 0 clearly
    b = score(2, 50, 150, [12.0, 40.0, inf])       # also slot 0, but overlaps a: takes slot 1
    c = score(3, 200, 300, [11.0, 90.0, inf])      # slot 0 again, later: free again
    d = score(4, 0, 50, [inf, inf, 200.0])         # nothing within the gate
    assign([a, b, c, d])
    assert (a.slot, b.slot, c.slot, d.slot) == (0, 1, 0, None)
    assert a.margin == 20.0 and c.margin == 79.0   # distance to the next best slot


def test_a_present_slot_is_left_only_for_one_clearly_nearer():
    from posetrak.markers.autolabel import KEEP_SLOT_PX, TrackletScore, assign, check_consistency

    def score(tid, cost, present, first=0):
        return TrackletScore("cam", tid, first, first + 99, np.array(cost, float), present=present)

    near = score(1, [10.0, 13.0, np.inf], 1)                            # 3 px nearer is not enough
    clear = score(2, [10.0, 10.0 + KEEP_SLOT_PX, np.inf], 1, 200)       # this much is
    none = score(3, [10.0, 13.0, np.inf], None, 400)
    gone = score(4, [10.0, np.inf, np.inf], 1, 600)                     # the present slot is out of view
    assign([near, clear, none, gone])
    assert (near.slot, clear.slot, none.slot, gone.slot) == (1, 0, 0, 0)
    check_consistency([near], None, {}, None)
    assert near.margin == -3.0 and (near.confidence, near.check_reason) == ("review", "small_margin")
    swapped = [score(5, [10.0, 12.0], 1), score(6, [12.0, 10.0], 0)]    # two at once keep each other's
    assign(swapped)
    assert [s.slot for s in swapped] == [1, 0]
    held = score(7, [10.0, 13.0], 1)
    assign([held], held={("cam", 1): [(50, 60)]})                      # a taken slot is not kept
    assert held.slot == 0


def test_refit_pulls_a_wrongly_stored_bone_pose_towards_the_dots_assigned_to_it():
    from posetrak.markers.autolabel import Predictor, SlotPlacement, TrackletScore, refit_bones

    true_pose = _FakePose()
    wrong = _FakePose()
    shift = np.eye(4)
    shift[:3, 3] = [0.04, 0.0, 0.03]                                    # the stored pose is 5 cm off
    wrong.joint_frames = lambda t, p=true_pose: {k: shift @ v for k, v in p.joint_frames(t).items()}
    state = _camera(np.array([3.0, 0.0, 1.5]), np.array([0.0, 0.0, 1.0]))
    placements = [SlotPlacement("a", "moving", np.array([0.2, 0.05, 0.1]), None),
                  SlotPlacement("b", "moving", np.array([-0.1, 0.2, -0.05]), None)]
    predictor = Predictor(wrong, placements, {"c": state}, t_origin=0.0, window_s=4.0)

    class Sync:
        def frame_to_global_time(self, frame, svid):
            return frame / 20.0

    scores = []
    for k, placement in enumerate(placements):
        frames = {f: _project(state, (true_pose.joint_frames(f / 20.0)["moving"] @ np.append(placement.offset, 1.0))[:3])
                  for f in range(0, 39)}
        s = TrackletScore("c", k, 0, 38, np.array([20.0, 25.0]) if k == 0 else np.array([25.0, 20.0]), frames=frames)
        s.slot, s.margin = k, 30.0
        scores.append(s)
    summary = refit_bones(scores, predictor, {"c": "v"}, Sync())
    (n, tracklets, before, after), = summary.values()
    assert tracklets == 2 and after < 0.4 * before
    assert ("moving", 0) in predictor.corrections


def test_confidence_without_partners():
    import numpy as np
    from posetrak.markers.autolabel import TrackletScore, check_consistency
    clear = TrackletScore("a", 1, 0, 9, np.array([20.0, 60.0]), slot=0, margin=40.0)
    close_call = TrackletScore("a", 2, 0, 9, np.array([30.0, 32.0]), slot=0, margin=2.0)
    unassigned = TrackletScore("a", 3, 0, 9, np.array([np.inf, np.inf]))
    check_consistency([clear, close_call, unassigned], None, {}, None)
    assert (clear.confidence, close_call.confidence, unassigned.confidence) == ("high", "review", "none")


def test_a_long_tracklet_is_not_pushed_off_its_slot_by_a_short_one():
    from posetrak.markers.autolabel import TrackletScore, assign
    short = TrackletScore("cam", 1, 100, 119, np.array([3.0, 50.0]))
    long = TrackletScore("cam", 2, 0, 599, np.array([20.0, 70.0]))
    assign([short, long])
    assert (long.slot, short.slot) == (0, 1)
    # a long tracklet that is far from the slot does not displace a short one sitting on it
    far = TrackletScore("cam", 3, 0, 599, np.array([50.0, 55.0]))
    assign([short, far])
    assert (short.slot, far.slot) == (0, 1)


def test_a_fallback_does_not_take_the_nearest_slot_of_a_waiting_tracklet():
    from posetrak.markers.autolabel import TrackletScore, assign
    longest = TrackletScore("cam", 1, 0, 599, np.array([5.0, 40.0, 90.0]))
    middle = TrackletScore("cam", 2, 0, 399, np.array([6.0, 20.0, 50.0]))
    shortest = TrackletScore("cam", 3, 0, 99, np.array([60.0, 4.0, 70.0]))
    assign([longest, middle, shortest])
    assert (longest.slot, middle.slot, shortest.slot) == (0, 2, 1)


def test_confidence_reasons():
    from posetrak.markers.autolabel import TrackletScore, check_consistency

    def score(tid, cost, slot=0, margin=40.0, switch=None):
        return TrackletScore(f"cam{tid}", tid, 0, 9, np.array(cost, float), slot=slot, margin=margin, switch=switch)

    scores = [score(1, [4.0, 60.0], switch=(3, 9, 1)), score(2, [9.0, 4.0], margin=30.0),
              score(3, [31.0, 90.0]), score(4, [12.0, 19.0], margin=7.0)]
    for k, s in enumerate(scores):                 # separate slots' groups: no cross-camera partners
        s.cost = np.concatenate([np.full(2 * k, np.inf), s.cost])
        s.slot += 2 * k
    check_consistency(scores, None, {}, None)
    assert [(s.confidence, s.check_reason) for s in scores] == [
        ("review", "may_switch"), ("review", "slot_taken"), ("medium", "far"), ("medium", "small_margin")]


def test_a_tracklet_that_goes_on_along_another_dot_is_found():
    from posetrak.markers.autolabel import RIGID_LIMITS, Predictor, TrackletScore, find_switches

    class Pred(Predictor):
        def __init__(self):
            self.names = ["own", "next"]

        def pixels(self, t, cam):
            return np.array([[100.0, 100.0], [120.0, 100.0]]), np.array([True, True])

    class Sync:
        def frame_to_global_time(self, frame, svid):
            return frame / 100.0

    def score(last_on_own):
        frames = {f: (100.0, 100.0) if f < last_on_own else (119.0, 100.0) for f in range(30)}
        return TrackletScore("c", 1, 0, 29, np.array([1.0, 19.0]), slot=0, frames=frames)

    switching, brief = score(20), score(26)
    find_switches([switching, brief], Pred(), {"c": "v"}, Sync(), RIGID_LIMITS)
    assert switching.switch == (20, 29, 1) and brief.switch is None     # four frames are not a stretch


def test_effective_slot_edits_override_proposal():
    from posetrak.markers.review import NOT_A_MARKER, OTHER_SUBJECT, Edit, Proposal, effective_slot
    p = Proposal("c", 1, 0, 99, "wrist_rad_L", 10.0, 30.0, "alone", "high")
    assert effective_slot(p, [], 5) == ("wrist_rad_L", "proposal")
    forbid = Edit("c", 1, "forbid", "wrist_rad_L")
    assert effective_slot(p, [forbid], 5) == (None, "none")
    assign = Edit("c", 1, "assign", "wrist_uln_L", 0, 49)
    assert effective_slot(p, [forbid, assign], 5) == ("wrist_uln_L", "edit")
    assert effective_slot(p, [assign], 60) == ("wrist_rad_L", "proposal")      # outside the edit's range
    assert effective_slot(p, [assign, Edit("c", 1, "reject", None)], 5) == (NOT_A_MARKER, "edit")
    assert effective_slot(p, [Edit("c", 1, "other", None)], 5) == (OTHER_SUBJECT, "edit")


def test_segments_split_at_edit_ranges():
    from posetrak.markers.review import Edit, Proposal, segments
    p = Proposal("c", 1, 0, 99, "a", 1.0, 1.0, "alone", "high")
    assert segments(0, 99, p, []) == [(0, 99, "a", "proposal")]
    got = segments(0, 99, p, [Edit("c", 1, "assign", "b", 40, 59)])
    assert got == [(0, 39, "a", "proposal"), (40, 59, "b", "edit"), (60, 99, "a", "proposal")]


def test_edits_round_trip_through_the_session_tables():
    import sqlite3
    from posetrak.db.db import _migrate_session_v61_to_v62, _migrate_session_v85_to_v86, _migrate_session_v86_to_v87, _migrate_session_v88_to_v89
    from posetrak.markers.review import Edit, Proposal, add_edit, load_edits, load_proposals, remove_edit, save_proposals
    conn = sqlite3.connect(":memory:")
    _migrate_session_v61_to_v62(conn)
    _migrate_session_v85_to_v86(conn)
    _migrate_session_v86_to_v87(conn)
    _migrate_session_v88_to_v89(conn)
    conn.execute("ALTER TABLE dot_assignment_proposals ADD COLUMN unsettled_previous_slot TEXT")
    conn.execute("ALTER TABLE dot_assignment_proposals ADD COLUMN placement_set_id TEXT")
    stored = [Proposal("c", 1, 0, 9, None, 99.0, 0.0, "alone", "none"),
              Proposal("c", 2, 0, 9, "a", 5.0, 20.0, "corroborated", "review", "may_switch", 3, 9, "b")]
    save_proposals(conn, "det", None, stored)
    assert sorted(load_proposals(conn, "det"), key=lambda p: p.tracklet_id) == stored
    first = add_edit(conn, "trial", "det", Edit("c", 2, "forbid", "a"))
    add_edit(conn, "trial", "det", Edit("c", 2, "assign", "b", 3, 5))
    assert [e.kind for e in load_edits(conn, "trial", "det")] == ["forbid", "assign"]
    remove_edit(conn, first)
    assert [e.kind for e in load_edits(conn, "trial", "det")] == ["assign"]
    assert load_edits(conn, "other-trial", "det") == []


def test_duplicate_slot_overlap_detected():
    from types import SimpleNamespace
    from posetrak.markers.review import Proposal
    from app.ui.dot_review import ReviewData, Tracklet

    def tracklet(tid, first, last, slot):
        return Tracklet("c", tid, first, last, {}, Proposal("c", tid, first, last, slot, 1.0, 1.0, "alone", "high"))

    fake = SimpleNamespace(
        tracklets={"c": {t.tracklet_id: t for t in (tracklet(1, 0, 9, "a"), tracklet(2, 5, 14, "a"), tracklet(3, 20, 29, "a"), tracklet(4, 0, 9, "b"))}},
        time_of=lambda cam, f: f / 10.0, edits_of=lambda t: [])
    fake.parts_of = lambda t: [(t.first_frame, t.last_frame)]
    fake.segments_of = lambda t: ReviewData.segments_of(fake, t)
    assert ReviewData.duplicates(fake, "c") == [("a", 0.5, 1.0)]


def test_refit_offset_recovers_a_known_offset():
    import cv2
    import numpy as np
    from app.setup.extrinsics_solver import CamCalibState
    from posetrak.markers.refit import refit_offset

    K = np.array([[1000.0, 0, 500], [0, 1000.0, 500], [0, 0, 1]])
    states = {}
    for name, yaw in (("a", 0.0), ("b", 1.0)):
        R = cv2.Rodrigues(np.array([0.0, yaw, 0.0]))[0]
        states[name] = CamCalibState("v", name, K, K, np.zeros(5), False, R=R, t=-R @ np.array([[0.0], [0.0], [-4.0]]) * 0 + np.array([[0.0], [0.0], [4.0]]))
    truth = np.array([0.05, 0.3, 0.02])

    class Pose:
        def joint_frames(self, t):
            F = np.eye(4)
            F[:3, :3] = cv2.Rodrigues(np.array([0.3 * np.sin(t), 0.5 * t, 0.0]))[0]
            F[:3, 3] = [0.1 * t, 0.0, 0.0]
            return {"j": F}

    pose, obs = Pose(), []
    for t in np.linspace(0, 3, 60):
        world = (pose.joint_frames(t)["j"] @ np.append(truth, 1.0))[:3]
        for name, s in states.items():
            px, _ = cv2.projectPoints(world.reshape(1, 1, 3), cv2.Rodrigues(s.R)[0], s.t, K, np.zeros(5))
            obs.append((float(t), name, tuple(px.ravel())))
    fit = refit_offset(obs, pose, "j", states, prior=np.zeros(3))
    assert np.linalg.norm(fit.offset - truth) < 0.005 and fit.rms_px < 1.0


def test_tracklet_rules_write_edits_after_proposals(tmp_path):
    import sqlite3
    from posetrak.db.db import _migrate_session_v61_to_v62, _migrate_session_v85_to_v86, _migrate_session_v86_to_v87, _migrate_session_v88_to_v89
    from posetrak.markers.review import Edit, Proposal, add_edit, load_proposals, save_proposals, tracklet_rules, write_rules

    conn = sqlite3.connect(":memory:")
    _migrate_session_v61_to_v62(conn)
    _migrate_session_v85_to_v86(conn)
    _migrate_session_v86_to_v87(conn)
    _migrate_session_v88_to_v89(conn)
    conn.execute("ALTER TABLE dot_assignment_proposals ADD COLUMN unsettled_previous_slot TEXT")
    conn.execute("ALTER TABLE dot_assignment_proposals ADD COLUMN placement_set_id TEXT")
    conn.execute("CREATE TABLE camera_instances (id TEXT PRIMARY KEY, label TEXT)")
    conn.execute("INSERT INTO camera_instances VALUES ('cam-uuid', 'gopro_1')")
    save_proposals(conn, "det", None, [Proposal("cam-uuid", 1, 0, 9, "wrist", 5.0, 20.0, "alone", "high"),
                                       Proposal("cam-uuid", 2, 0, 9, "knee", 5.0, 3.0, "alone", "review"),
                                       Proposal("cam-uuid", 3, 0, 9, None, 99.0, 0.0, "alone", "none")])
    add_edit(conn, "trial", "det", Edit("cam-uuid", 2, "reject", None, 4, 6))
    path = tmp_path / "rules.csv"
    rules = tracklet_rules(conn, "trial", "det", [("set", p) for p in load_proposals(conn, "det")])
    write_rules(conn, rules, path)
    assert path.read_text().splitlines() == [
        "camera_label,tracklet_id,first_frame,last_frame,kind,marker_name",
        "gopro_1,1,,,assign,wrist", "gopro_1,2,,,suggest,knee", "gopro_1,2,4,6,reject,"]


def test_likely_slots_lists_earlier_corrections_then_nearest():
    from app.ui.dot_review import likely_slots

    positions = {"asis_R": (0.1, 0, 1.0), "asis_L": (-0.1, 0, 1.0), "chest_R": (0.1, 0, 1.4),
                 "hip_R": (0.15, 0, 0.9), "sacrum": (0.0, -0.1, 1.0), "heel_R": (0.1, 0, 0.0)}
    # nearest first, the other side last
    assert likely_slots("asis_R", "asis_R", [], positions) == ["hip_R", "sacrum", "chest_R", "heel_R", "asis_L"]
    # earlier corrections of this proposal lead, those of the other side mirrored; others do not count
    edits = [("asis_L", "heel_L"), ("asis_L", "heel_L"), ("asis_R", "chest_R"), ("hip_R", "asis_R")]
    assert likely_slots("asis_R", "asis_R", edits, positions, n=3) == ["heel_R", "chest_R", "hip_R"]
    # a tracklet without a proposal or slot: what such tracklets were given before
    assert likely_slots(None, None, [(None, "sacrum"), ("asis_R", "hip_R")], positions) == ["sacrum"]
