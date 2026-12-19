# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""Experiment (a): bone lengths from per-frame keypoint triangulation against the UKF-filtered method.

Methods, all on the SOMA-77 keypoints of one pose sequence:
  plain   DLT over every camera with a keypoint above its confidence threshold
  robust  plain, then drop the worst camera while any reprojects worse than 50 px (as the skeleton
          scaling dialog does after its filter)
  ukf     only observations a UKF tracking run used as inliers (Mahalanobis gate), then robust; this
          is the skeleton scaling dialog's method
Each prints per bone: frames, median, p25-p75 spread, and the spread of medians over 5 s chunks.

usage: a_bone_lengths.py DB SEQUENCE_ID UKF_RUN_ID T0 T1
"""

import sys
import time

import numpy as np

from common import Cameras, keypoint_names, load_cameras, load_keypoints, robust_triangulate, run_inliers, connect, skeleton_yaml

BONES = {
    "femur": [("LeftLeg", "LeftShin"), ("RightLeg", "RightShin")],
    "shin": [("LeftShin", "LeftFoot"), ("RightShin", "RightFoot")],
    "upper_arm": [("LeftArm", "LeftForeArm"), ("RightArm", "RightForeArm")],
    "forearm": [("LeftForeArm", "LeftHand"), ("RightForeArm", "RightHand")],
    "shoulder_w": [("LeftArm", "RightArm")],
    "hip_w": [("LeftLeg", "RightLeg")],
}
TEMPLATE = {"femur": 0.436, "shin": 0.438, "upper_arm": 0.264, "forearm": 0.250}


def lengths(X: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    out = {}
    for bone, pairs in BONES.items():
        per = [np.linalg.norm(X[a] - X[b], axis=1) for a, b in pairs]
        out[bone] = np.nanmean(np.stack(per), axis=0) if len(per) > 1 else per[0]
        out[bone + "_LR"] = np.stack(per) if len(per) > 1 else None
    return out


def summary(name, L, times, secs):
    print(f"\n== {name}  ({secs:.2f} s)")
    print(f"{'bone':11s} {'frames':>6s} {'median':>7s} {'p25':>6s} {'p75':>6s} {'chunk5s':>8s} {'L-R':>6s}")
    for bone in BONES:
        v = L[bone]
        ok = np.isfinite(v)
        chunks = [np.nanmedian(v[(times >= c) & (times < c + 5)]) for c in np.arange(times[0], times[-1] - 4.9, 5)]
        chunks = [c for c in chunks if np.isfinite(c)]
        lr = ""
        if L[bone + "_LR"] is not None:
            lr = f"{(np.nanmedian(L[bone + '_LR'][0]) - np.nanmedian(L[bone + '_LR'][1])) * 1000:+6.1f}"
        print(f"{bone:11s} {ok.sum():6d} {np.nanmedian(v)*1000:7.1f} {np.nanpercentile(v,25)*1000:6.1f} "
              f"{np.nanpercentile(v,75)*1000:6.1f} {(max(chunks)-min(chunks))*1000:8.1f} {lr}")


def main(db, seq, run, t0, t1):
    t0, t1 = float(t0), float(t1)
    w = time.perf_counter()
    cams = load_cameras(db, run)
    names = keypoint_names(connect(db), seq)
    times, xy, conf = load_keypoints(db, seq, cams, t0, t1)
    load_s = time.perf_counter() - w
    print(f"loaded {len(times)} grid frames, {len(cams.ids)} cameras in {load_s:.1f} s")
    sk = skeleton_yaml(db, run)
    thr = {m["landmark"].split(":", 1)[1]: m.get("confidence_threshold", 0.0) or 0.0
           for m in sk["markers"] if str(m.get("landmark", "")).startswith("soma77:")}
    want = sorted({k for pairs in BONES.values() for p in pairs for k in p})
    inl = run_inliers(db, run, times, want, cams)
    print("confidence thresholds", {k: thr.get(k) for k in want})
    results = {}
    for method in ("plain", "robust", "ukf"):
        w = time.perf_counter()
        X = {}
        for mi, k in enumerate(want):
            ki = names.index(k)
            use = np.isfinite(xy[:, :, ki, 0]) & (conf[:, :, ki] > thr.get(k, 0.0))
            if method == "ukf":
                use &= inl[:, :, mi]
            if method == "plain":
                from common import dlt
                X[k] = dlt(xy[:, :, ki], use, cams.P)
            else:
                X[k], _ = robust_triangulate(xy[:, :, ki], use, cams.P)
        secs = time.perf_counter() - w
        L = lengths(X)
        results[method] = L
        summary(method, L, times, secs)
    print("\ntemplate (Default male):", {k: v * 1000 for k, v in TEMPLATE.items()})
    print("inlier share of keypoints above threshold:",
          f"{inl.mean():.3f}")


if __name__ == "__main__":
    main(*sys.argv[1:])
