# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""Experiment (e): robustness of the body calibration library's medians and bundle adjustment.

Runs ``posetrak.skeleton.body_calibration`` on one pose sequence of a session copy under injected errors
and reduced data, and prints, per condition and method, every joint length and the largest change against
the method's own clean result:

  lr N%     the left and right keypoints of every pair exchanged in N % of the camera frames
  drop CAM  one camera left out
  first Ns  only the first N seconds of the range

Methods: ``median`` (median keypoint distances turned into scales of the base skeleton with its nominal
keypoint offsets) and ``bundle`` (Cauchy bundle adjustment from the medians). Also printed for the
bundle adjustment: the median over its frames of the fitted model's keypoint distances, which is what the
median method measures directly, and the wall time and peak working set of each run.

usage: e_body_library_robustness.py DB SEQUENCE_ID T0 T1 [--quick]
"""

import importlib.resources
import sys
import time

import numpy as np
import psutil
import yaml

from posetrak.skeleton import body_calibration as bc


def connect(db):
    import sqlite3

    return sqlite3.connect(f"file:{db}?mode=ro", uri=True)


def inject_lr(kp: bc.TrialKeypoints, share: float, rng) -> bc.TrialKeypoints:
    xy, conf = kp.xy.copy(), kp.conf.copy()
    pick = rng.random(xy.shape[:2]) < share
    for a, b in bc.LR_PAIRS:
        if a in kp.names and b in kp.names:
            ia, ib = kp.names.index(a), kp.names.index(b)
            for arr in (xy, conf):
                tmp = arr[pick, ia].copy()
                arr[pick, ia] = arr[pick, ib]
                arr[pick, ib] = tmp
    return bc.TrialKeypoints(kp.times, xy, conf, kp.names)


def main(db, seq, t0, t1, *flags):
    conn = connect(db)
    ext, sess = conn.execute(
        "SELECT c.extrinsic_calibration_id, c.session_id FROM pose_observation_sequences s "
        "JOIN captures c ON c.id = s.shot_id WHERE s.id = ?", (seq,)).fetchone()
    person = conn.execute("SELECT MIN(person_id) FROM sequence_persons WHERE sequence_id = ?", (seq,)).fetchone()[0]
    cams = bc.load_cameras(db, ext, sess)
    w = time.perf_counter()
    kp = bc.load_keypoints(conn, seq, person or 0, cams, float(t0), float(t1))
    print(f"loaded {len(kp.times)} grid frames x {len(cams.ids)} cameras in {time.perf_counter() - w:.1f} s")
    skel = yaml.safe_load(importlib.resources.files("posetrak.data.skeletons").joinpath("default_male.yaml")
                          .read_text(encoding="utf-8"))
    rng = np.random.default_rng(11)
    conditions = [("clean", kp, cams)]
    shares = (0.05, 0.15) if "--quick" in flags else (0.05, 0.15, 0.25, 0.35, 0.5)
    conditions += [(f"lr {int(s * 100)}%", inject_lr(kp, s, rng), cams) for s in shares]
    if "--quick" not in flags:
        for c in range(len(cams.ids)):
            keep = [i for i in range(len(cams.ids)) if i != c]
            conditions.append((f"drop {cams.labels[c]}", kp.subset(cameras=keep), cams.subset(keep)))
        for secs in (30, 20, 10):
            n = int(secs * 120)
            if n < len(kp.times):
                conditions.append((f"first {secs}s", kp.subset(frames=slice(0, n)), cams))

    proc = psutil.Process()
    base = {}
    names = None
    for label, k, cs in conditions:
        w = time.perf_counter()
        cal = bc.calibrate(skel, k, cs, bundle=True, with_keypoint_model=False)
        secs = time.perf_counter() - w
        names = [d.name for d in cal.model.dims]
        res = {"median": cal.lengths(cal.median_scales), "bundle": cal.lengths(cal.scales)}
        kpd = {n: float(np.nanmedian(v)) for n, v in bc.keypoint_distances(cal.model, cal.bundle.keypoints).items()}
        if label == "clean":
            base = res
            print("\nclean: keypoint medians (triangulated) and the bundle model's, mm")
            for n in names:
                print(f"  {n:15s} {cal.stats[n].keypoint_median * 1000:6.1f} {kpd[n] * 1000:6.1f}"
                      f"  chunk spread {cal.stats[n].chunk_spread * 1000:5.1f}")
            print(f"\n{'condition':24s} {'method':7s} " + " ".join(f"{n[:9]:>9s}" for n in names)
                  + f" {'max d':>6s} {'s':>5s} {'GiB':>5s}")
        for method in ("median", "bundle"):
            L = res[method]
            d = max(abs(L[n] - base[method][n]) for n in names) * 1000
            extra = f" {secs:5.1f} {proc.memory_info().peak_wset / 2 ** 30:5.2f}" if method == "bundle" else ""
            print(f"{label:24s} {method:7s} " + " ".join(f"{L[n] * 1000:9.1f}" for n in names) + f" {d:6.1f}" + extra)
        print(f"{'':24s} {'b-m':7s} " + " ".join(f"{(res['bundle'][n] - res['median'][n]) * 1000:+9.1f}"
                                                 for n in names)
              + f"   nfev {cal.bundle.nfev} frames {cal.bundle.frames}")
        sys.stdout.flush()


if __name__ == "__main__":
    main(*sys.argv[1:])
