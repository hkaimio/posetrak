# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""Experiment (b): does a keypoint move with the camera's view direction and with the pose?

For each keypoint, frame and camera c: triangulate the keypoint from the other cameras (at least
three), and take the offset from that point to camera c's ray through its detection (perpendicular to
the ray). The offset is written in a body frame (x to the person's left, y forward, z up, from the hip
keypoints) and binned by the camera's azimuth around the person (0 front, 90 left, 180 back). A
keypoint that is a fixed point inside the body has the same small offset from every side; a surface
point, or one the detector places by appearance, shifts with the azimuth.

Pose dependence: the length between two keypoints against the angle of the joint between them.

usage: b_keypoint_offsets.py DB SEQUENCE_ID RUN_ID T0 T1
"""

import sys

import numpy as np

from common import connect, keypoint_names, load_cameras, load_keypoints, robust_triangulate

KEYS = ["LeftLeg", "RightLeg", "LeftShin", "RightShin", "LeftArm", "RightArm", "LeftFoot", "LeftForeArm"]
BINS = ["front", "front-left", "left", "back-left", "back", "back-right", "right", "front-right"]


def tri_all(xy, conf, names, cams, keys):
    out = {}
    for k in keys:
        ki = names.index(k)
        use = np.isfinite(xy[:, :, ki, 0]) & (conf[:, :, ki] > 0)
        out[k], _ = robust_triangulate(xy[:, :, ki], use, cams.P)
    return out


def body_frame(X):
    left = X["LeftLeg"] - X["RightLeg"]
    left[:, 2] = 0
    left /= np.linalg.norm(left, axis=1, keepdims=True)
    up = np.broadcast_to([0.0, 0.0, 1.0], left.shape)
    fwd = np.cross(left, up)
    return np.stack([left, fwd, up], axis=1)  # rows: body axes in world


def angle(a, b, c):
    u, v = a - b, c - b
    return np.degrees(np.arccos(np.clip((u * v).sum(1) / np.linalg.norm(u, axis=1) / np.linalg.norm(v, axis=1), -1, 1)))


def main(db, seq, run, t0, t1):
    cams = load_cameras(db, run)
    names = keypoint_names(connect(db), seq)
    times, xy, conf = load_keypoints(db, seq, cams, float(t0), float(t1))
    X = tri_all(xy, conf, names, cams, sorted(set(KEYS) | {"Head", "LeftEye", "RightEye", "LeftShin", "LeftFoot",
                                                            "RightFoot", "LeftHand", "RightForeArm", "RightHand"}))
    B = body_frame(X)
    eyes = (X["LeftEye"] + X["RightEye"]) / 2 - X["Head"]
    print("forward axis agrees with the face direction in",
          f"{np.nanmean(np.einsum('ni,ni->n', eyes, B[:, 1]) > 0):.1%} of frames")
    heading = np.degrees(np.arctan2(B[:, 1, 1], B[:, 1, 0]))
    print(f"heading range: {np.nanpercentile(heading, 5):.0f} .. {np.nanpercentile(heading, 95):.0f} deg; "
          f"histogram (45 deg bins) {np.histogram(heading[np.isfinite(heading)], bins=8, range=(-180, 180))[0]}")
    arm_el = angle(X["LeftForeArm"], X["LeftArm"], X["LeftArm"] - [0, 0, 1])
    knee = angle(X["LeftLeg"], X["LeftShin"], X["LeftFoot"])
    print(f"left arm elevation from hanging p5/p50/p95: {np.nanpercentile(arm_el, [5, 50, 95]).round()}; "
          f"frames with arm above 70 deg (T-pose-like): {np.nanmean(arm_el > 70):.1%}")
    print(f"left knee angle p5/p50/p95: {np.nanpercentile(knee, [5, 50, 95]).round()}")

    C = cams.centres
    Kinv = np.linalg.inv(cams.K)
    print("\noffset of each camera's ray from the other cameras' point, body frame, mm "
          "(mean left, fwd, up | median |offset|), n frames")
    for k in KEYS:
        ki = names.index(k)
        rows = []
        for c in range(len(cams.ids)):
            use = np.isfinite(xy[:, :, ki, 0]) & (conf[:, :, ki] > 0)
            have_c = use[:, c].copy()
            use[:, c] = False
            Xo, u2 = robust_triangulate(xy[:, :, ki], use, cams.P, max_err_px=30.0)
            ok = have_c & (u2.sum(1) >= 3) & np.isfinite(Xo[:, 0]) & np.isfinite(B[:, 0, 0])
            pix = np.concatenate([xy[ok, c, ki], np.ones((ok.sum(), 1))], 1)
            d = (cams.R[c].T @ (Kinv[c] @ pix.T)).T
            d /= np.linalg.norm(d, axis=1, keepdims=True)
            v = Xo[ok] - C[c]
            off = C[c] + d * (v * d).sum(1, keepdims=True) - Xo[ok]
            ob = np.einsum("nij,nj->ni", B[ok], off)
            tocam = np.einsum("nij,nj->ni", B[ok], C[c] - Xo[ok])
            az = np.degrees(np.arctan2(tocam[:, 0], tocam[:, 1]))  # 0 front, +90 left
            rows.append((ob, az))
        ob = np.concatenate([r[0] for r in rows])
        az = np.concatenate([r[1] for r in rows])
        b = (((az + 22.5) % 360) // 45).astype(int)
        # Per camera: a change with the azimuth inside one camera cannot be that camera's calibration.
        cam_lines = []
        for c, (obc, azc) in enumerate(rows):
            bc = (((azc + 22.5) % 360) // 45).astype(int)
            cells = [f"{BINS[i]} {np.median(obc[bc == i], axis=0)[0]*1000:+.0f}/{np.median(obc[bc == i], axis=0)[1]*1000:+.0f}"
                     f" n{(bc == i).sum()}" for i in range(8) if (bc == i).sum() >= 150]
            if len(cells) >= 2:
                cam_lines.append(f"    cam {cams.labels[c]:15s} " + "; ".join(cells))
        print(f"\n{k}: all {len(ob)} median |offset| {np.median(np.linalg.norm(ob, axis=1))*1000:.1f} mm")
        for i, name in enumerate(BINS):
            s = b == i
            if s.sum() < 200:
                continue
            m = np.median(ob[s], axis=0) * 1000
            print(f"  {name:11s} n={s.sum():6d}  median L {m[0]:+6.1f} F {m[1]:+6.1f} U {m[2]:+6.1f}"
                  f" | {np.median(np.linalg.norm(ob[s], axis=1))*1000:5.1f}")
        if cam_lines:
            print("  per camera, median L/F mm by azimuth:")
            print("\n".join(cam_lines))

    print("\npose dependence of keypoint-to-keypoint lengths (median mm per joint angle band)")
    pairs = {"femur L vs knee": (X["LeftLeg"], X["LeftShin"], knee),
             "shin L vs knee": (X["LeftShin"], X["LeftFoot"], knee),
             "upper arm L vs elbow": (X["LeftArm"], X["LeftForeArm"],
                                      angle(X["LeftArm"], X["LeftForeArm"], X["LeftHand"])),
             "forearm L vs elbow": (X["LeftForeArm"], X["LeftHand"],
                                    angle(X["LeftArm"], X["LeftForeArm"], X["LeftHand"])),
             "upper arm L vs elevation": (X["LeftArm"], X["LeftForeArm"], arm_el)}
    for label, (a, bpt, ang) in pairs.items():
        L = np.linalg.norm(a - bpt, axis=1) * 1000
        edges = np.nanpercentile(ang, [0, 20, 40, 60, 80, 100])
        cells = []
        for lo, hi in zip(edges[:-1], edges[1:]):
            s = (ang >= lo) & (ang <= hi)
            cells.append(f"{lo:4.0f}-{hi:4.0f}: {np.nanmedian(L[s]):5.1f}")
        print(f"  {label:24s} " + "  ".join(cells))


if __name__ == "__main__":
    main(*sys.argv[1:])
