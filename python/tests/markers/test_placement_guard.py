# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""The checks of fitted placements (posetrak.markers.calibrate.check_placements), the slot assignment's
weighting by support, and the marker type carried from the catalog to the written rows, on a synthetic arm and
shin."""
from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("cv2")

from posetrak.markers import calibrate, fit  # noqa: E402
from posetrak.markers.autolabel import SlotPlacement  # noqa: E402
from posetrak.markers.catalog import Slot, load_marker_module  # noqa: E402
from posetrak.markers.placements import Row  # noqa: E402

# Bones hanging straight down on the rest pose, joint frames without rotation: an offset is a world direction
# (x right, y front, z up) and a bone's lateral axis is +x on both sides.
BONES = {
    "upper_arm.R": (np.array([0.3, 0.0, 1.40]), np.array([0.3, 0.0, 1.14])),
    "forearm.R": (np.array([0.3, 0.0, 1.14]), np.array([0.3, 0.0, 0.90])),
    "shin.R": (np.array([0.1, 0.0, 0.45]), np.array([0.1, 0.0, 0.0])),
    "shin.L": (np.array([-0.1, 0.0, 0.45]), np.array([-0.1, 0.0, 0.0])),
}
FRAMES = {joint: np.block([[np.eye(3), head[:, None]], [np.zeros((1, 3)), np.ones((1, 1))]])
          for joint, (head, _) in BONES.items()}
CTX = SimpleNamespace(pose=None, rest_bones=BONES, rest_frames=FRAMES)
SLOTS = {s.name: s for s in [
    Slot("upper_arm_lat_R", "upper_arm.R", along=0.5, lateral=0.05, anterior=0.0, marker_type="ball"),
    Slot("elbow_lat_R", "forearm.R", along=0.05, lateral=0.04, anterior=0.0, marker_type="ball"),
    Slot("ankle_lat_R", "shin.R", along=0.85, lateral=0.04, anterior=0.0, marker_type="ball"),
    Slot("ankle_lat_L", "shin.L", along=0.85, lateral=-0.04, anterior=0.0, marker_type="ball"),
]}


def at(joint: str, world) -> tuple[float, float, float]:
    """The offset in *joint*'s frame of a world point on the rest pose."""
    return tuple(float(v) for v in np.asarray(world, float) - BONES[joint][0])


def fitted(name: str, joint: str, world, samples: int = 1000) -> Row:
    return Row(name, joint, at(joint, world), marker_type="ball", source="fitted", n_samples=samples)


ELBOW_BALL = [0.34, 0.0, 1.128]             # 1.2 cm down the forearm, 4 cm lateral


def test_a_slot_pulled_onto_its_neighbours_marker_is_flagged_and_kept_at_its_catalog_place():
    rows = [fitted("elbow_lat_R", "forearm.R", ELBOW_BALL),
            fitted("upper_arm_lat_R", "upper_arm.R", np.add(ELBOW_BALL, [0.0, 0.0, 0.02]), samples=5000)]
    flags = calibrate.check_placements(CTX, rows, SLOTS)
    assert flags == {"upper_arm_lat_R": ["on_neighbour"]}     # the one further from its catalog place
    kept = calibrate.keep_at_prior(CTX, rows, flags, SLOTS)
    assert kept[0] == rows[0]
    prior = kept[1]
    assert prior.source == "nominal" and not prior.usable and prior.normal is None and prior.marker_type == "ball"
    assert np.allclose(prior.offset, [0.05, 0.0, -0.13])      # half way down the 26 cm upper arm, 5 cm lateral


def test_a_slot_whose_marker_was_never_seen_does_not_take_the_neighbours_cluster():
    """Only the elbow ball is worn. Its chains also fit the upper-arm slot within the window fit's reach; the
    ball takes one slot and the slot without a marker of its own stays empty, then is written at its prior."""
    tests = [calibrate.SlotTest("elbow_lat_R", "forearm.R", 0.004, 0.01, np.array(at("forearm.R", ELBOW_BALL)), 3000),
             calibrate.SlotTest("upper_arm_lat_R", "upper_arm.R", 0.004, 0.07,
                                np.array(at("upper_arm.R", ELBOW_BALL)), 3000)]
    chain = calibrate.Chain([(0.0, 6.0)], {("a", 1)}, np.zeros(0), np.zeros((0, 3)))
    ctx = SimpleNamespace(slots=list(SLOTS.values()))
    found, left = calibrate.assign_slots(ctx, [calibrate.ChainFit(chain, tests)])
    assert [p.slot for p in found] == ["elbow_lat_R"] and not left
    assert calibrate.prior_row(CTX, SLOTS["upper_arm_lat_R"]).source == "nominal"


def test_a_well_seen_cluster_takes_its_slot_from_a_stray_one_nearer_the_catalog_place():
    def cluster(dist: float, samples: int, offset) -> calibrate.ChainFit:
        test = calibrate.SlotTest("ankle_lat_R", "shin.R", 0.004, dist, np.array(offset), samples)
        return calibrate.ChainFit(calibrate.Chain([(0.0, 6.0)], set(), np.zeros(0), np.zeros((0, 3))), [test])

    ctx = SimpleNamespace(slots=[SLOTS["ankle_lat_R"]])
    worn = cluster(0.07, 30000, [0.05, 0.0, -0.32])             # where the subject wore the ball, 7 cm off
    stray = cluster(0.03, 2000, [0.05, 0.0, -0.40])
    found, left = calibrate.assign_slots(ctx, [stray, worn])
    assert found[0].samples == 30000 and [c.samples for c in left] == [2000]


def test_of_two_mirror_slots_far_apart_the_side_seen_less_is_flagged():
    sane = fitted("ankle_lat_L", "shin.L", [-0.14, 0.0, 0.07], samples=3000)
    low = fitted("ankle_lat_R", "shin.R", [0.14, 0.0, -0.10], samples=500)    # 17 cm lower, under the joint
    assert calibrate.check_placements(CTX, [sane, low], SLOTS) == {"ankle_lat_R": ["beyond_bone", "mirror"]}
    level = fitted("ankle_lat_R", "shin.R", [0.15, 0.01, 0.08], samples=500)
    assert calibrate.check_placements(CTX, [sane, level], SLOTS) == {}


def test_a_mirror_gap_between_two_well_seen_slots_is_listed_for_review_and_both_keep_their_places():
    """A skeleton 6 cm beside the dots puts each ankle ball 6 cm further out on one side and nearer on the
    other: 12 cm from its mirror, with both sides seen in many windows."""
    left = replace(fitted("ankle_lat_L", "shin.L", [-0.08, 0.0, 0.07], samples=21000), n_windows=40)
    right = replace(fitted("ankle_lat_R", "shin.R", [0.20, 0.0, 0.07], samples=18000), n_windows=38)
    flags = calibrate.check_placements(CTX, [left, right], SLOTS)
    assert flags == {"ankle_lat_R": ["mirror_seen"]}
    assert calibrate.keep_at_prior(CTX, [left, right], flags, SLOTS) == [left, right]
    refit = replace(right, n_windows=None, n_cameras=6)                    # a refit row counts cameras
    assert calibrate.check_placements(CTX, [left, refit], SLOTS) == {"ankle_lat_R": ["mirror_seen"]}
    few = replace(right, n_samples=900)                                    # not well seen: put back
    flags = calibrate.check_placements(CTX, [left, few], SLOTS)
    assert flags == {"ankle_lat_R": ["mirror"]}
    assert calibrate.keep_at_prior(CTX, [left, few], flags, SLOTS)[1].source == "nominal"


def test_a_well_seen_slot_down_its_bone_is_still_put_back():
    left = replace(fitted("ankle_lat_L", "shin.L", [-0.14, 0.0, 0.07], samples=30000), n_windows=40)
    down = replace(fitted("ankle_lat_R", "shin.R", [0.14, 0.0, -0.10], samples=20000), n_windows=30)
    flags = calibrate.check_placements(CTX, [left, down], SLOTS)
    assert flags == {"ankle_lat_R": ["beyond_bone", "mirror_seen"]}
    assert calibrate.keep_at_prior(CTX, [left, down], flags, SLOTS)[1].source == "nominal"


def test_locked_imported_and_nominal_rows_are_not_judged():
    rows = [Row("elbow_lat_R", "forearm.R", at("forearm.R", ELBOW_BALL), source="imported"),
            Row("upper_arm_lat_R", "upper_arm.R", at("upper_arm.R", ELBOW_BALL), source="fitted", locked=True)]
    assert calibrate.check_placements(CTX, rows, SLOTS) == {}
    prior = calibrate.prior_row(CTX, SLOTS["upper_arm_lat_R"])
    assert calibrate.check_placements(CTX, [rows[0], prior], SLOTS) == {}


def test_the_marker_type_comes_from_the_catalog_and_a_ball_has_no_normal():
    module = load_marker_module({"module": "arm", "markers": [
        {"name": "elbow_lat_R", "parent_joint": "forearm.R", "along": 0.05, "lateral": 0.04, "anterior": 0.0,
         "normal": [0.0, 1.0, 0.0], "marker_type": "ball", "mirror": True},
        {"name": "index_R", "parent_joint": "hand.R", "along": 1.4, "normal": [0.0, 1.0, 0.0]}]})
    by_name = {s.name: s for s in module.slots}
    assert by_name["elbow_lat_L"].marker_type == "ball" and by_name["elbow_lat_L"].normal is None
    assert by_name["index_R"].marker_type is None and by_name["index_R"].normal is not None
    ctx = SimpleNamespace(rest_bones=None)
    assert calibrate._normal(ctx, by_name["elbow_lat_R"], "forearm.R", np.array([0.05, 0.0, 0.0])) is None


def test_a_refit_keeps_the_marker_type_and_a_balls_missing_normal():
    before = {"elbow_lat_R": Row("elbow_lat_R", "forearm.R", (0.04, 0.012, 0.0), marker_type="ball",
                                 source="fitted", fit_method="window")}
    moved = SlotPlacement("elbow_lat_R", "forearm.R", np.array([0.045, 0.015, 0.0]), None)
    result = fit.Result({"elbow_lat_R": fit.Placed(moved, "median", 200, 3, 4)}, {}, [], [])
    (row,) = fit.rows_after(result, before, ["elbow_lat_R"])
    assert row.marker_type == "ball" and row.normal is None and row.fit_method == "median"


def test_a_slot_the_window_fit_saw_little_is_flagged():
    stray = replace(fitted("upper_arm_lat_R", "upper_arm.R", [0.37, 0.0, 1.22], samples=80), confidence="low")
    assert calibrate.check_placements(CTX, [stray], SLOTS) == {"upper_arm_lat_R": ["seen_little"]}



def test_a_slot_the_window_fit_could_not_place_and_the_refit_saw_in_one_camera_at_a_time_is_not_found(monkeypatch):
    from posetrak.markers.catalog import MarkerModule
    from posetrak.subject import markers

    monkeypatch.setattr(markers, "marker_modules", lambda conn, skeleton: [MarkerModule("m", tuple(SLOTS.values()))])
    monkeypatch.setattr(markers, "rest_context", lambda pose: CTX)
    names = list(SLOTS)
    window = {"upper_arm_lat_R": calibrate.prior_row(CTX, SLOTS["upper_arm_lat_R"]),
              "elbow_lat_R": fitted("elbow_lat_R", "forearm.R", ELBOW_BALL)}
    near_prior = SlotPlacement("upper_arm_lat_R", "upper_arm.R", np.array([0.05, 0.01, -0.12]), None)
    elbow = SlotPlacement("elbow_lat_R", "forearm.R", np.array(at("forearm.R", ELBOW_BALL)), None)
    result = fit.Result({"upper_arm_lat_R": fit.Placed(near_prior, "rays", 100, 6, 4),
                         "elbow_lat_R": fit.Placed(elbow, "median", 900, 40, 6)}, {}, [], [])
    trial = SimpleNamespace(inputs=SimpleNamespace(skeleton_id="s"), rows=window,
                            refitter=SimpleNamespace(names=names, pose=None))
    rows, flagged = markers.guarded_rows(None, trial, result)
    by_name = {r.marker_name: r for r in rows}
    assert flagged == {"upper_arm_lat_R": ["seen_little"]}
    assert by_name["upper_arm_lat_R"].source == "nominal" and by_name["elbow_lat_R"].fit_method == "median"
    assert by_name["elbow_lat_R"].marker_type == "ball"
    assert {"ankle_lat_R", "ankle_lat_L"} <= {n for n, r in by_name.items() if r.source == "nominal"}  # never seen
    rows, flagged = markers.guarded_rows(None, trial, result, frozenset({"upper_arm_lat_R"}))
    assert flagged == {} and {r.marker_name: r for r in rows}["upper_arm_lat_R"].fit_method == "rays"


def test_a_human_decision_keeps_the_fitted_place_of_a_slot_flagged_for_any_reason(monkeypatch):
    """The upper-arm slot refitted onto the elbow ball is put back, unless a decision names it."""
    from posetrak.markers.catalog import MarkerModule
    from posetrak.subject import markers

    monkeypatch.setattr(markers, "marker_modules", lambda conn, skeleton: [MarkerModule("m", tuple(SLOTS.values()))])
    monkeypatch.setattr(markers, "rest_context", lambda pose: CTX)
    window = {"upper_arm_lat_R": fitted("upper_arm_lat_R", "upper_arm.R", [0.35, 0.0, 1.27]),
              "elbow_lat_R": fitted("elbow_lat_R", "forearm.R", ELBOW_BALL)}
    on_ball = SlotPlacement("upper_arm_lat_R", "upper_arm.R", np.array(at("upper_arm.R", np.add(ELBOW_BALL, [0, 0, 0.02]))), None)
    elbow = SlotPlacement("elbow_lat_R", "forearm.R", np.array(at("forearm.R", ELBOW_BALL)), None)
    result = fit.Result({"upper_arm_lat_R": fit.Placed(on_ball, "median", 3000, 30, 6),
                         "elbow_lat_R": fit.Placed(elbow, "median", 900, 40, 6)}, {}, [], [])
    trial = SimpleNamespace(inputs=SimpleNamespace(skeleton_id="s"), rows=window,
                            refitter=SimpleNamespace(names=list(SLOTS), pose=None))
    rows, flagged = markers.guarded_rows(None, trial, result)
    assert flagged == {"upper_arm_lat_R": ["on_neighbour"]}
    assert {r.marker_name: r for r in rows}["upper_arm_lat_R"].source == "nominal"
    rows, flagged = markers.guarded_rows(None, trial, result, frozenset({"upper_arm_lat_R"}))
    assert flagged == {"upper_arm_lat_R": ["on_neighbour"]}                # still listed
    assert {r.marker_name: r for r in rows}["upper_arm_lat_R"].fit_method == "median"
