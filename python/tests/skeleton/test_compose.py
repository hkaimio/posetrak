# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""Composition of a skeleton from its layers."""
from __future__ import annotations

import importlib.resources
from pathlib import Path

import numpy as np
import pytest
import yaml

from posetrak.detection.pose_models import SOMA77_NAMES
from posetrak.skeleton import compose as c

DATA = Path(__file__).parent / "data"


def _load(name: str) -> dict:
    return yaml.safe_load((DATA / name).read_text(encoding="utf-8"))


@pytest.mark.parametrize("sex", c.SEXES)
def test_the_earlier_limits_with_the_coco_sets_reproduce_the_earlier_default(sex):
    """Hierarchy + dimensions + COCO-133 and hand21 markers + the earlier limits = the default skeleton as it
    was. The markers are listed set by set instead of interleaved, so they are compared by name."""
    earlier = _load(f"default_{sex}.legacy.yaml")
    composed = c.compose_skeleton(
        c.bundled_hierarchy(), _load("legacy_joint_limits.yaml")["joints"],
        [c.bundled_marker_set("coco133"), c.bundled_marker_set("hand21")], c.bundled_dimensions(sex),
        landmarks=False)
    assert set(composed) == set(earlier)
    assert composed["joints"] == earlier["joints"]
    assert composed["groups"] == earlier["groups"]
    assert (composed["name"], composed["units"]) == (earlier["name"], earlier["units"])
    by_name = lambda doc: sorted(doc["markers"], key=lambda m: m["name"])  # noqa: E731
    assert by_name(composed) == by_name(earlier)


@pytest.mark.parametrize("sex", c.SEXES)
def test_the_bundled_default_skeleton_is_its_composition(sex):
    bundled = importlib.resources.files("posetrak.data.skeletons").joinpath(f"default_{sex}.yaml")
    assert bundled.read_text(encoding="utf-8") == c.compose_default(sex)


def test_default_skeleton_carries_both_marker_sets_by_landmark():
    doc = yaml.safe_load(c.compose_default("male"))
    by_landmark = {m["landmark"]: m for m in doc["markers"]}
    assert len(by_landmark) == len(doc["markers"])
    soma = [m for m in doc["markers"] if m["landmark"].startswith("soma77:")]
    assert len(soma) == 33
    names = {m["name"] for m in soma}
    assert names >= {"LeftHandIndex1", "LeftHandPinky1", "RightHandIndex1", "RightHandPinky1", "Hips", "RightToeEnd"}
    assert not names & {n for n in SOMA77_NAMES if "Thumb" in n or "Middle" in n or "Ring" in n}
    main = next(g for g in doc["groups"] if g["name"] == "main")
    assert names <= set(main["markers"])
    for hand_group in ("HandL", "HandR"):
        assert not names & set(next(g for g in doc["groups"] if g["name"] == hand_group)["markers"])
    # the COCO markers keep their keypoint index and gain model-qualified landmarks
    assert by_landmark["coco133:left_elbow"]["openpose_keypoint"] == 7
    assert by_landmark["hand21:left_index_1"]["openpose_keypoint"] == 96
    assert by_landmark["hand21:right_pinky_4"]["openpose_keypoint"] == 132


def test_the_soma_finger_set_puts_each_finger_keypoint_where_the_hand21_marker_sits():
    sets = [c.bundled_marker_set(m) for m in ("coco133", "soma77", "soma77-fingers")]
    doc = c.compose_skeleton(c.bundled_hierarchy(), c.bundled_joint_limits(), sets, c.bundled_dimensions("male"))
    by_name = {m["name"]: m for m in doc["markers"]}
    groups = {g["name"]: set(g["markers"]) for g in doc["groups"]}
    default = {m["landmark"]: m for m in yaml.safe_load(c.compose_default("male"))["markers"]}
    for side, prefix, group in (("left", "Left", "HandL"), ("right", "Right", "HandR")):
        pairs = [(f"Thumb{s}", f"thumb_{i}") for i, s in enumerate(("1", "2", "3", "End"), 1)]
        pairs += [(f"{f.capitalize()}{s}", f"{f}_{i}") for f in ("index", "middle", "ring", "pinky")
                  for i, s in enumerate(("2", "3", "4", "End"), 1)]
        for soma, hand in pairs:
            marker, source = by_name[f"{prefix}Hand{soma}"], default[f"hand21:{side}_{hand}"]
            assert marker["landmark"] == f"soma77:{prefix}Hand{soma}"
            assert (marker["parent"], marker["offset"]) == (source["parent"], source["offset"])
            assert marker["name"] in groups[group]
        assert len([n for n in groups[group] if n.startswith(f"{prefix}Hand")]) == 20
    assert "hand21" not in {m["landmark"].split(":")[0] for m in doc["markers"]}
    assert "LeftHandThumb1" not in {m["name"] for m in yaml.safe_load(c.compose_default("male"))["markers"]}
    added, skipped = c.add_pose_model(c.compose_default("male"), "soma77-fingers")
    assert not skipped and len(yaml.safe_load(added)["markers"]) == len(default) + 40


def test_with_soma_fingers_adds_the_finger_markers_where_the_skeletons_hand_markers_are():
    doc = yaml.safe_load(c.compose_default("male"))
    moved = next(m for m in doc["markers"] if m["landmark"] == "hand21:left_index_1")
    moved["offset"] = [0.0, 0.05, 0.0]
    skeleton = yaml.safe_dump(doc)
    added = {m["name"]: m for m in yaml.safe_load(c.with_soma_fingers(skeleton))["markers"]}
    assert len(added) == len(doc["markers"]) + 40
    assert added["LeftHandIndex2"]["offset"] == [0.0, 0.05, 0.0]
    assert added["LeftHandIndex2"]["landmark"] == "soma77:LeftHandIndex2"
    fingered = c.with_soma_fingers(skeleton)
    assert c.with_soma_fingers(fingered) == fingered
    no_soma = c.compose_default("male", ("coco133", "hand21"))
    assert c.with_soma_fingers(no_soma) == no_soma


def test_every_marker_sits_on_an_existing_joint_and_group_lists_name_existing_markers():
    doc = yaml.safe_load(c.compose_default("female"))
    joints = {j["name"] for j in doc["joints"]}
    assert all(m["parent"] in joints for m in doc["markers"])
    markers = {m["name"] for m in doc["markers"]}
    assert all(set(g["markers"]) <= markers for g in doc["groups"])


def test_add_pose_model_adds_the_soma_markers_to_a_skeleton_of_the_users_own():
    earlier = (DATA / "default_male.legacy.yaml").read_text(encoding="utf-8")
    text, skipped = c.add_pose_model(earlier, "soma77")
    doc = yaml.safe_load(text)
    assert skipped == []
    assert sum(m.get("landmark", "").startswith("soma77:") for m in doc["markers"]) == 33
    assert len(doc["markers"]) == len(yaml.safe_load(earlier)["markers"]) + 33
    assert [j["name"] for j in doc["joints"]] == [j["name"] for j in yaml.safe_load(earlier)["joints"]]
    with pytest.raises(c.SkeletonLayerError, match="already"):
        c.add_pose_model(text, "soma77")


def test_add_pose_model_skips_markers_whose_joint_the_skeleton_lacks():
    doc = yaml.safe_load((DATA / "default_male.legacy.yaml").read_text(encoding="utf-8"))
    doc["joints"] = [j for j in doc["joints"] if not j["name"].startswith(("toe.",))]
    doc["markers"] = [m for m in doc["markers"] if not m["parent"].startswith("toe.")]
    for g in doc["groups"]:
        g["joints"] = [j for j in g["joints"] if not j.startswith("toe.")]
    _, skipped = c.add_pose_model(yaml.safe_dump(doc), "soma77")
    assert sorted(skipped) == ["LeftToeEnd", "RightToeEnd"]


def test_compose_rejects_limits_and_dimensions_that_do_not_match_the_hierarchy():
    hierarchy, dims = c.bundled_hierarchy(), c.bundled_dimensions("male")
    with pytest.raises(c.SkeletonLayerError, match="unknown joint"):
        c.compose_skeleton(hierarchy, {"no.such.joint": {}}, [], dims)
    short = {"joints": {k: v for k, v in dims["joints"].items() if k != "head"}}
    with pytest.raises(c.SkeletonLayerError, match="head"):
        c.compose_skeleton(hierarchy, {}, [], short)


def test_soma77_arm_and_hand_offsets_are_mirror_images():
    """The two arms and hands carry the same anatomy: right = left with x negated (the default skeletons are mirror images)."""
    path = c.catalog_pose_models_dir() / "soma77.marker-offsets.yaml"
    offsets = {m["name"]: m["offset"] for m in yaml.safe_load(path.read_text())["markers"]}
    for part in ("Shoulder", "Arm", "ForeArm", "Hand", "HandIndex1", "HandPinky1"):
        left, right = offsets["Left" + part], offsets["Right" + part]
        assert right == pytest.approx([-left[0], left[1], left[2]], abs=1e-4), part


def test_soma77_trunk_head_and_leg_offsets_have_no_common_sideways_part():
    """In the rest pose, midline points sit on their joint's midline and the eye and leg pairs are mirror images."""
    from posetrak.subject import body as bc

    doc = yaml.safe_load(c.compose_default("male"))
    names = {m["landmark"].split(":")[1] for m in doc["markers"] if str(m.get("landmark", "")).startswith("soma77:")}
    model = bc.BodyModel(doc, "soma77", names)
    joints, points = model.rest(np.ones(len(model.dims)), model.moffset)
    k = {n: i for i, n in enumerate(model.names)}

    def rel(name):
        return points[k[name]] - joints[model.mparent[k[name]]]

    for name in bc.MIDLINE_KEYPOINTS:
        assert abs(rel(name)[0]) < 2e-4, name
    for left, right in bc.SIDE_PAIRS:
        assert rel(right) == pytest.approx(rel(left) * [-1, 1, 1], abs=2e-4), left
