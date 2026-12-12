# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""Fit a Character Creator 5 character's body sliders to a subject's dimensions.

Run in CC5 with Script > Load Python, with one character in the scene. Reads a
``posetrak.subject-dimensions/1`` JSON file, changes only body shaping slider weights and
writes a report to ``Documents/posetrak-cc5-tests/fit_<label>.txt``. Does not save the
character. See README.md next to this file.

Standalone: runs in CC5's embedded Python 3.8 with its bundled numpy, scipy and PySide2.
"""

import json
import os
import re
import traceback

import numpy as np
from scipy.optimize import lsq_linear

import RLPy

DIMENSIONS_FILE = ""     # empty: ask with a file dialog
MODE = "all"             # "all", or "lengths" to leave the two width sliders alone
MAX_WEIGHT = 2.0         # slider weights stay within +-MAX_WEIGHT (the panel shows weight x 100)

OUT_DIR = os.path.join(os.path.expanduser("~"), "Documents", "posetrak-cc5-tests")

# (panel name, slider id, dimension it is for, changes a width)
SLIDERS = [
    ("Thigh Length", "cc embed morphs/embed_leg4", "femur", False),
    ("Lower Leg Length", "cc embed morphs/embed_leg5", "shin", False),
    ("Upper Arm Length", "cc embed morphs/embed_arm4", "upper_arm", False),
    ("Forearm Length", "cc embed morphs/embed_arm5", "forearm", False),
    ("Shoulder Width A", "cc embed morphs/embed_arm102", "shoulder_width", True),
    ("Hip Width A", "2018-09-14-22-09-23_pelvis width", "hip_width", True),
    ("Chest Height", "cc embed morphs/embed_torso112", "torso", False),
    ("Hip Length A", "cc embed morphs/embed_torso4", "torso", False),
]

STEP = 0.5               # weight change used to measure what a slider does
RIDGE = 1e-3             # pull towards the current weights, against residuals in uncertainties
# Hip Length A moves the torso a third as much as Chest Height and reshapes the hips, so it costs more.
SLIDER_RIDGE = {"Hip Length A": 1.0}
# A dimension no slider is for (neck and head) counts this much less: the torso sets where the
# shoulders and so the hands are, the neck only where the head is.
NO_SLIDER_UNCERTAINTY = 3.0
REFINE_ABOVE_CM = 0.2
MOVES_CM = 0.05          # per unit weight: a slider moving a length this much can fit it
MIN_UNCERTAINTY_CM = 0.1
DOUBTFUL_UNCERTAINTY_CM = 1.5   # floor for dimensions that are unstable or have no uncertainty


def dimension_targets(data):
    """Return (targets, skipped) from a subject dimensions file.

    A target is one dimension, left and right together: ``pairs`` holds the CC bone names of
    both ends of each side. Lengths are in cm. The target is the distance between the ends'
    rest positions, which is what is measured on the character; ``value`` is Posetrak's own
    number for the report and can differ (torso and neck are measured along up there).
    """
    joints = {j["name"]: j for j in data["joints"]}
    groups = {}
    skipped = []
    for dim in data["dimensions"]:
        name = re.sub(r"\.[LR]$", "", dim["name"])
        if dim.get("measured") is False:
            skipped.append((name, "not measured"))
            continue
        ends = [[end] if isinstance(end, str) else list(end) for end in dim["ends"]]
        positions, bones = [], []
        for end in ends:
            positions.append(np.mean([joints[j]["position"] for j in end], axis=0))
            bones.append([joints[j].get("aliases", {}).get("cc") for j in end])
        if any(b is None for end in bones for b in end):
            skipped.append((name, "no CC bone for one of its joints"))
            continue
        uncertainty = dim.get("uncertainty")
        uncertainty = 0.0 if uncertainty is None else 100 * uncertainty
        if dim.get("unstable") or not uncertainty:
            uncertainty = max(uncertainty, DOUBTFUL_UNCERTAINTY_CM)
        value = dim.get("value")
        groups.setdefault(name, []).append((
            100 * float(np.linalg.norm(positions[0] - positions[1])),
            None if value is None else 100 * value,
            max(uncertainty, MIN_UNCERTAINTY_CM),
            bones,
        ))
    targets = []
    for name, sides in groups.items():
        values = [s[1] for s in sides if s[1] is not None]
        targets.append({
            "name": name,
            "target": float(np.mean([s[0] for s in sides])),
            "value": float(np.mean(values)) if values else None,
            "uncertainty": float(np.mean([s[2] for s in sides])),
            "pairs": [s[3] for s in sides],
        })
    return targets, skipped


def measure(skeleton, targets):
    """Each target's length on the character in cm, from the skin bone pivots."""
    positions = {}
    for node in skeleton.GetSkinBones():
        transform = node.WorldTransform()   # T() is a view into this; copy while it lives
        t = transform.T()
        positions[node.GetName()] = (t.x, t.y, t.z)

    def end(bones):
        missing = [b for b in bones if b not in positions]
        if missing:
            raise RuntimeError("the character has no skin bone " + ", ".join(missing))
        return np.mean([positions[b] for b in bones], axis=0)

    return np.array([np.mean([np.linalg.norm(end(a) - end(b)) for a, b in t["pairs"]])
                     for t in targets])


def solve(jacobian, current, values, targets, uncertainties, ridges, anchor):
    """Slider weights within +-MAX_WEIGHT that bring ``values`` to ``targets``.

    ``jacobian`` is cm per unit weight, targets x sliders. Residuals count in uncertainties;
    ``ridges`` (per slider) keep sliders that are not needed near their ``anchor`` weight.
    """
    scale = 1.0 / uncertainties
    ridge = np.diag(np.sqrt(ridges))
    a = np.vstack([jacobian * scale[:, None], ridge])
    b = np.concatenate([(targets - values + jacobian @ current) * scale, ridge @ anchor])
    return lsq_linear(a, b, bounds=(-MAX_WEIGHT, MAX_WEIGHT), method="bvls").x


def fit(avatar, targets, log):
    """Set the character's sliders to match ``targets``.

    Returns (sliders, fitted, before, after, weights_before, weights). ``fitted`` marks the
    targets that a slider in use moves; the others are only measured. In "lengths" mode the
    widths are not fitted, although length sliders move them a little.
    """
    if MODE not in ("all", "lengths"):
        raise ValueError('MODE must be "all" or "lengths", not %r' % MODE)
    sliders = [s for s in SLIDERS
               if (MODE == "all" or not s[3]) and any(t["name"] == s[2] for t in targets)]
    if not sliders:
        raise RuntimeError("no slider matches any dimension in the file")
    shaping = avatar.GetAvatarShapingComponent()
    skeleton = avatar.GetSkeletonComponent()
    modified = (RLPy.EObjectModifiedType_Attribute | RLPy.EObjectModifiedType_Transform
                | RLPy.EObjectModifiedType_MorphWeight)

    def apply(weights):
        for (name, sid, _, _), w in zip(sliders, weights):
            log("setting %s to %.3f" % (name, w))
            shaping.SetShapingMorphWeight(sid, float(w))
        RLPy.RGlobal.ObjectModified(avatar, modified)
        avatar.Update()

    start = []
    for name, sid, _, _ in sliders:
        log("reading weight of %s (%s)" % (name, sid))
        start.append(shaping.GetShapingMorphWeight(sid))
    start = np.array(start, dtype=float)
    before = measure(skeleton, targets)

    jacobian = np.zeros((len(targets), len(sliders)))
    try:
        for i, w in enumerate(start):
            step = STEP if w + STEP <= MAX_WEIGHT else -STEP
            moved = start.copy()
            moved[i] += step
            apply(moved)
            jacobian[:, i] = (measure(skeleton, targets) - before) / step
            apply(start)
    except Exception:
        apply(start)
        raise

    left_alone = {s[2] for s in SLIDERS if MODE == "lengths" and s[3]}
    fitted = (np.any(np.abs(jacobian) > MOVES_CM, axis=1)
              & np.array([t["name"] not in left_alone for t in targets]))

    goal = np.array([t["target"] for t in targets])
    has_slider = {s[2] for s in sliders}
    uncertainty = np.array([t["uncertainty"] * (1 if t["name"] in has_slider else NO_SLIDER_UNCERTAINTY)
                            for t in targets])
    ridges = np.array([SLIDER_RIDGE.get(s[0], RIDGE) for s in sliders])

    def step_towards(weights, values):
        weights = solve(jacobian[fitted], weights, values[fitted], goal[fitted], uncertainty[fitted],
                        ridges, start)
        apply(weights)
        return weights, measure(skeleton, targets)

    weights, after = step_towards(start, before)
    if np.any(np.abs(after - goal)[fitted] > REFINE_ABOVE_CM):
        log("refining")
        weights, after = step_towards(weights, after)
    return sliders, fitted, before, after, start, weights


def report_lines(targets, skipped, result):
    """The result table and the panel values, as text lines."""
    sliders, fitted, before, after, start, weights = result
    lines = ["mode: %s" % MODE, "",
             "lengths in cm; residual = after - target",
             "%-15s %7s %7s %7s %8s %6s %9s" % ("dimension", "target", "before", "after",
                                                "residual", "+-", "posetrak")]
    for t, f, b, a in zip(targets, fitted, before, after):
        value = "-" if t["value"] is None else "%.2f" % t["value"]
        lines.append("%-15s %7.2f %7.2f %7.2f %+8.2f %6.2f %9s%s" % (
            t["name"], t["target"], b, a, a - t["target"], t["uncertainty"], value,
            "" if f else "  (not fitted)"))
    for name, why in skipped:
        lines.append("%-15s skipped: %s" % (name, why))
    lines += ["", "slider values as the Morphs panel shows them (weight x 100):",
              "%-18s %7s %7s" % ("slider", "before", "set")]
    for s, w0, w in zip(sliders, start, weights):
        limit = "  (at the limit)" if abs(w) > MAX_WEIGHT - 1e-3 else ""
        lines.append("%-18s %7.0f %7.0f%s" % (s[0], 100 * w0, 100 * w, limit))
    lines += ["", "The character is not saved."]
    return lines


def choose_file():
    if DIMENSIONS_FILE:
        return DIMENSIONS_FILE
    try:
        from PySide2.QtWidgets import QFileDialog
    except ImportError:
        raise RuntimeError("PySide2 is not available: set DIMENSIONS_FILE at the top of the script")
    return QFileDialog.getOpenFileName(None, "Posetrak subject dimensions", "", "JSON (*.json)")[0]


def show(message):
    RLPy.RUi.ShowMessageBox("Posetrak fit", message, RLPy.EMsgButton_Ok)


def run(path, avatar):
    """Fit ``avatar`` to the dimensions file at ``path``. Returns (report path, report lines)."""
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    if not str(data.get("schema", "")).startswith("posetrak.subject-dimensions/1"):
        raise ValueError("not a posetrak.subject-dimensions/1 file: " + path)
    targets, skipped = dimension_targets(data)
    label = re.sub(r"[^\w.-]+", "_", str(data.get("subject", {}).get("label") or "subject"))
    os.makedirs(OUT_DIR, exist_ok=True)
    out_path = os.path.join(OUT_DIR, "fit_%s.txt" % label)
    with open(out_path, "w", encoding="utf-8") as out:
        def log(line):
            out.write(line + "\n")
            out.flush()

        try:
            log("dimensions file: " + path)
            log("avatar: " + avatar.GetName())
            lines = report_lines(targets, skipped, fit(avatar, targets, log))
        except Exception:
            log(traceback.format_exc())
            raise
        log("")
        for line in lines:
            log(line)
    return out_path, lines


def main():
    try:
        path = choose_file()
        if not path:
            return
        avatars = RLPy.RScene.GetAvatars()
        if not avatars:
            raise RuntimeError("there is no character in the scene")
        out_path, lines = run(path, avatars[0])
        show("\n".join(lines) + "\n\nWritten to " + out_path)
    except Exception as e:
        show("%s\n\nSee also the fit_*.txt file in %s" % (e, OUT_DIR))
        raise


# Not tied to __name__, which depends on how the host loads the script; tests stub RLPy.
if not getattr(RLPy, "IS_STUB", False):
    main()
