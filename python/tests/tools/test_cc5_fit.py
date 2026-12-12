# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""The Character Creator fit script, against a fake character whose bones follow its sliders."""

import ast
import importlib.util
import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "tools" / "cc5" / "posetrak_cc_fit.py"
BONE_MAP = SCRIPT.parents[1] / "reallusion_bone_map.json"

# cm on the default HD Neutral M body, and cm per unit weight including side effects, both
# measured in Character Creator 5.
DIMS = ["femur", "shin", "upper_arm", "forearm", "shoulder_width", "hip_width", "torso", "neck_head"]
BASE = np.array([41.60, 44.89, 27.85, 24.10, 35.89, 19.45, 50.28, 16.14])
EFFECTS = {
    "cc embed morphs/embed_leg4": [20.25, 0.59, 0, 0, 0, 0, 0.20, 0],
    "cc embed morphs/embed_leg5": [0.41, 21.86, 0, 0, 0, 0, 0, 0],
    "cc embed morphs/embed_arm4": [0, 0, 12.86, 0.25, 0.26, 0, 0, 0],
    "cc embed morphs/embed_arm5": [0, 0, 0.62, 11.47, 0, 0, 0, 0],
    "cc embed morphs/embed_arm102": [0, 0, 0.69, 0, 4.68, 0, -0.02, 0.02],
    "2018-09-14-22-09-23_pelvis width": [0, 0, 0, 0, 0, 1.47, -0.04, 0],
    "cc embed morphs/embed_torso112": [0, 0, 0, 0.01, 0.02, 0, 4.30, 0.91],
    "cc embed morphs/embed_torso4": [0.15, 0, 0, 0, 0, 0, 1.42, 0],
}
# Joint distances of the owner's accepted body calibration, cm (torso about 4 % under the default).
CALIBRATION = {"femur": 46.0, "shin": 43.1, "upper_arm": 26.3, "forearm": 23.7,
               "shoulder_width": 44.6, "hip_width": 19.7, "torso": 48.3, "neck_head": 15.0}


class Vec:
    def __init__(self, x, y, z):
        self.x, self.y, self.z = x, y, z


class Node:
    def __init__(self, name, position):
        self.name, self.position = name, position

    def GetName(self):
        return self.name

    def WorldTransform(self):
        return types.SimpleNamespace(T=lambda: Vec(*self.position))


def skeleton_positions(lengths):
    """Joint positions (cm, z up) whose distances are the eight lengths."""
    femur, shin, ua, fa, sw, hw, torso, neck = lengths
    p = {"head": (0, 0, torso + neck)}
    for side, sign in (("L", 1), ("R", -1)):
        p["thigh." + side] = (sign * hw / 2, 0, 0)
        p["shin." + side] = (sign * hw / 2, 0, -femur)
        p["foot." + side] = (sign * hw / 2, 0, -femur - shin)
        p["shoulder." + side] = (sign * 3.0, 0, torso)
        p["upper_arm." + side] = (sign * sw / 2, 0, torso)
        p["forearm." + side] = (sign * (sw / 2 + ua), 0, torso)
        p["hand." + side] = (sign * (sw / 2 + ua + fa), 0, torso)
    return p


class FakeAvatar:
    def __init__(self, weights=None):
        self.weights = dict.fromkeys(EFFECTS, 0.0)
        self.weights.update(weights or {})
        self.names = {k: v for k, v in json.loads(BONE_MAP.read_text("utf-8")).items()
                      if not k.startswith("_")}

    def lengths(self):
        return BASE + sum(w * np.array(EFFECTS[s]) for s, w in self.weights.items())

    def GetName(self):
        return "fake"

    def Update(self):
        pass

    def GetAvatarShapingComponent(self):
        return self

    def GetShapingMorphWeight(self, sid):
        return self.weights[sid]

    def SetShapingMorphWeight(self, sid, weight):
        self.weights[sid] = weight

    def GetSkeletonComponent(self):
        return self

    def GetSkinBones(self):
        return [Node(self.names[j], p) for j, p in skeleton_positions(self.lengths()).items()]


def dimensions_data(targets=CALIBRATION):
    """A subject dimensions file for a skeleton with the given lengths."""
    avatar = FakeAvatar()
    positions = skeleton_positions([targets[d] for d in DIMS])
    joints = [{"name": j, "position": [v / 100 for v in p], "aliases": {"cc": avatar.names[j]}}
              for j, p in positions.items()]
    dims = []
    for side in "LR":
        for name, a, b in (("femur", "thigh", "shin"), ("shin", "shin", "foot"),
                           ("upper_arm", "upper_arm", "forearm"), ("forearm", "forearm", "hand")):
            dims.append({"name": name, "side": side, "ends": [a + "." + side, b + "." + side],
                         "value": targets[name] / 100, "uncertainty": 0.006})
    hips, shoulders = ["thigh.L", "thigh.R"], ["shoulder.L", "shoulder.R"]
    for name, ends, unc in (("shoulder_width", ["upper_arm.L", "upper_arm.R"], 0.008),
                            ("hip_width", ["thigh.L", "thigh.R"], 0.004),
                            ("torso", [hips, shoulders], 0.01),
                            ("neck_head", [shoulders, "head"], None)):
        # the file's value of torso and neck_head need not equal the midpoint distance
        dims.append({"name": name, "side": None, "ends": ends, "value": targets[name] / 100 - 0.01,
                     "uncertainty": unc})
    return {"schema": "posetrak.subject-dimensions/1", "subject": {"label": "Test Person"},
            "joints": joints, "dimensions": dims}


@pytest.fixture
def script(monkeypatch, tmp_path):
    rlpy = types.ModuleType("RLPy")
    rlpy.IS_STUB = True
    rlpy.EObjectModifiedType_Attribute = 1
    rlpy.EObjectModifiedType_Transform = 2
    rlpy.EObjectModifiedType_MorphWeight = 4
    rlpy.RGlobal = types.SimpleNamespace(ObjectModified=lambda obj, kind: None)
    monkeypatch.setitem(sys.modules, "RLPy", rlpy)
    spec = importlib.util.spec_from_file_location("cc5_fit_under_test", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.OUT_DIR = str(tmp_path)
    return module


def run_fit(script, avatar, data=None):
    targets, skipped = script.dimension_targets(data or dimensions_data())
    result = script.fit(avatar, targets, lambda line: None)
    after = dict(zip([t["name"] for t in targets], result[3]))
    return targets, skipped, result, after


def test_targets_are_joint_distances_in_cm(script):
    targets, skipped = script.dimension_targets(dimensions_data())
    assert skipped == []
    assert {t["name"]: round(t["target"], 3) for t in targets} == CALIBRATION
    unknown = [t for t in targets if t["name"] == "neck_head"][0]
    assert unknown["uncertainty"] == script.DOUBTFUL_UNCERTAINTY_CM


def test_fit_reaches_calibration(script):
    avatar = FakeAvatar()
    _, _, result, after = run_fit(script, avatar)
    for name in DIMS[:-1]:
        assert after[name] == pytest.approx(CALIBRATION[name], abs=0.1), name
    assert max(abs(w) for w in avatar.weights.values()) <= script.MAX_WEIGHT
    assert avatar.weights["cc embed morphs/embed_arm102"] > 1.0
    np.testing.assert_allclose(result[2], BASE)
    # no slider of its own: it gets what Chest Height can give without costing the torso
    assert after["neck_head"] < 16.0


def test_neck_is_traded_against_torso(script):
    wanted = dict(CALIBRATION, torso=51.69, neck_head=14.64)
    data = dimensions_data(wanted)
    for dim in data["dimensions"]:
        if dim["name"] in ("torso", "neck_head"):
            dim["uncertainty"] = {"torso": 0.0043, "neck_head": 0.0019}[dim["name"]]
    avatar = FakeAvatar()
    after = run_fit(script, avatar, data)[3]
    # the torso, which places the shoulders, stays close; the neck gets what is cheap: fitting the
    # torso alone would leave it 1.8 cm long, and Hip Length A stays short of its limit
    assert after["torso"] == pytest.approx(wanted["torso"], abs=0.3)
    assert after["neck_head"] - wanted["neck_head"] < 1.5
    assert avatar.weights["cc embed morphs/embed_torso4"] < 0.8 * script.MAX_WEIGHT
    for name in DIMS[:4]:
        assert after[name] == pytest.approx(wanted[name], abs=0.1), name


def test_fit_from_changed_sliders(script):
    avatar = FakeAvatar({"cc embed morphs/embed_leg4": 1.8, "cc embed morphs/embed_arm4": -0.4})
    after = run_fit(script, avatar)[3]
    for name in DIMS[:-1]:
        assert after[name] == pytest.approx(CALIBRATION[name], abs=0.1), name


def test_max_weight_limits_the_fit(script):
    script.MAX_WEIGHT = 1.0
    avatar = FakeAvatar()
    after = run_fit(script, avatar)[3]
    assert avatar.weights["cc embed morphs/embed_arm102"] == pytest.approx(1.0)
    assert max(abs(w) for w in avatar.weights.values()) <= 1.0 + 1e-9
    assert after["shoulder_width"] < CALIBRATION["shoulder_width"] - 3


def test_lengths_mode_leaves_widths(script):
    script.MODE = "lengths"
    avatar = FakeAvatar({"cc embed morphs/embed_arm102": 0.2})
    _, _, result, after = run_fit(script, avatar)
    assert avatar.weights["cc embed morphs/embed_arm102"] == 0.2
    assert avatar.weights["2018-09-14-22-09-23_pelvis width"] == 0.0
    for name in ("femur", "shin", "upper_arm", "forearm", "torso"):
        assert after[name] == pytest.approx(CALIBRATION[name], abs=0.1), name
    assert list(result[1]) == [n not in ("shoulder_width", "hip_width") for n in after]


def test_weights_are_restored_when_measuring_fails(script):
    avatar = FakeAvatar({"cc embed morphs/embed_leg4": 0.3})
    real, calls = avatar.GetSkinBones, []

    def failing():
        calls.append(1)
        if len(calls) == 3:
            raise RuntimeError("stall")
        return real()

    avatar.GetSkinBones = failing
    with pytest.raises(RuntimeError):
        run_fit(script, avatar)
    assert avatar.weights == dict(FakeAvatar().weights, **{"cc embed morphs/embed_leg4": 0.3})


def test_run_writes_report(script, tmp_path):
    path = tmp_path / "subject.json"
    path.write_text(json.dumps(dimensions_data()), encoding="utf-8")
    out_path, lines = script.run(str(path), FakeAvatar())
    assert Path(out_path) == tmp_path / "fit_Test_Person.txt"
    text = Path(out_path).read_text("utf-8")
    assert "reading weight of Thigh Length" in text
    assert any(line.startswith("neck_head") and "not fitted" not in line for line in lines)
    assert any(line.startswith("Shoulder Width A") for line in lines)


def test_script_parses_as_python_38():
    ast.parse(SCRIPT.read_text("utf-8"), feature_version=(3, 8))
