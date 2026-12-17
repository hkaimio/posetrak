# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""Finger segment lengths of a subject from the hand-crop keypoints of a calibration trial.

A digit's three segments are the distances between its four hand21 keypoints (thumb: CMC, MCP, IP, tip;
fingers: MCP, PIP, DIP, tip), triangulated per frame. The distances are rigid, but the keypoint model places
the joints of a bent or hidden digit badly, so only frames where the digit is nearly straight count: the
distance between its ends is at least :data:`MIN_STRAIGHT` of the sum of its segments. The median over those
frames is written into the skeleton as the joint offsets, with the digit's markers at the joint centres.
The palm (wrist to the digit's base) keeps the skeleton's dimensions.
"""

from __future__ import annotations

import sqlite3

import numpy as np

from posetrak.subject import body as bc

SIDES = {"L": ("hand_l", "left"), "R": ("hand_r", "right")}
# digit -> (joint name stem, hand21 slot of its base keypoint)
DIGITS = {"thumb": ("thumb.0", 1), "index": ("f_index.0", 5), "middle": ("f_middle.0", 9),
          "ring": ("f_ring.0", 13), "pinky": ("f_pinky.0", 17)}
MIN_STRAIGHT = 0.9
MIN_FRAMES = 100          # fewer straight frames than this leave the digit at the skeleton's lengths
MIN_CONFIDENCE = 0.3      # the hand21 markers' confidence threshold
GATE_PX = 20.0            # reprojection gate: hand crops resolve a few pixels, a swapped digit is tens


def digit_lengths(kp: bc.TrialKeypoints, cams: bc.Cameras, side: str) -> dict[str, dict]:
    """{digit: {"segments_m": [3 lengths], "frames": n}} of one hand; digits with too few frames are left out."""
    out = {}
    for digit, (_, base) in DIGITS.items():
        names = [f"{side}_{digit}_{i}" for i in range(1, 5)]
        if not set(names) <= set(kp.names):
            continue
        X = bc.triangulate_keypoints(kp, cams, names, dict.fromkeys(names, MIN_CONFIDENCE), GATE_PX)
        seg = np.linalg.norm(np.diff(X, axis=1), axis=2)  # (T, 3)
        with np.errstate(invalid="ignore", divide="ignore"):
            straight = np.linalg.norm(X[:, 3] - X[:, 0], axis=1) / seg.sum(1) >= MIN_STRAIGHT
        if straight.sum() >= MIN_FRAMES:
            out[digit] = {"segments_m": [float(v) for v in np.median(seg[straight], axis=0)],
                          "frames": int(straight.sum())}
    return out


def measure_hands(conn: sqlite3.Connection, sequence_id: str, person_id: int, cams: bc.Cameras,
                  t0: float, t1: float) -> dict[str, dict]:
    """{"L" | "R": :func:`digit_lengths`} of the sides that have hand keypoints in the sequence."""
    out = {}
    for side, (source, word) in SIDES.items():
        if conn.execute("SELECT 1 FROM pose_observations WHERE sequence_id = ? AND source = ? LIMIT 1",
                        (sequence_id, source)).fetchone() is None:
            continue
        lengths = digit_lengths(bc.load_keypoints(conn, sequence_id, person_id, cams, t0, t1, 30.0, source),
                                cams, word)
        if lengths:
            out[side] = lengths
    return out


def _to_length(vector, length: float) -> list[float]:
    v = np.asarray(vector, float)
    return [float(x) for x in v * (length / np.linalg.norm(v))]


def scale_hands(skeleton: dict, hands: dict[str, dict]) -> None:
    """Give the digits of *skeleton* (a parsed skeleton document, changed in place) the measured lengths."""
    joints = {j["name"]: j for j in skeleton["joints"]}
    for side, digits in hands.items():
        word = SIDES[side][1]
        for digit, result in digits.items():
            stem, _ = DIGITS[digit]
            names = [f"{stem}{i}.{side}" for i in (1, 2, 3)]
            if not all(n in joints for n in names):
                continue
            lengths = result["segments_m"]
            for i, name in enumerate(names):
                if joints[name].get("bone_tip_offset"):
                    joints[name]["bone_tip_offset"] = _to_length(joints[name]["bone_tip_offset"], lengths[i])
                if i < 2:
                    child = joints[names[i + 1]]
                    child["offset"] = _to_length(child["offset"], lengths[i])
            for marker in skeleton.get("markers", []):
                landmark = str(marker.get("landmark", ""))
                if not landmark.startswith(f"hand21:{word}_{digit}_"):
                    continue
                i = int(landmark[-1]) - 1  # 0 base .. 3 tip
                if i == 3 and marker["parent"] == names[2]:
                    marker["offset"] = _to_length(marker["offset"], lengths[2])
                elif i in (1, 2) and marker["parent"] == names[i - 1]:
                    # The keypoint at the far end of a bone is the next joint's centre.
                    marker["offset"] = list(joints[names[i]]["offset"])
