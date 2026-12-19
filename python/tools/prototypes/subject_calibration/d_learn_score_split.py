# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""Experiment (d): how to split labelled dots into learning and scoring data, and how stable the score is.

Marker offsets are learnt with the staged robust fit of experiment (c) (offsets on the markerless
keypoint pose), then scored on the other part by
  * median reprojection error of the scored sightings, and
  * nearest-slot accuracy: each scored tracklet given the slot whose predicted positions lie nearest
    (median over its sightings), as a stand-in for proposal precision.

Splits:
  time      first half of the range learns, second half scores (and the reverse)
  tracklet  a random half of the tracklets learns, the rest scores (20 seeds)
  halves    every tracklet cut at its middle frame; first halves learn, second halves score (and reverse)
  stratified tracklet split with time blocks: the range cut in 1 s blocks, alternate blocks learn/score

usage: d_learn_score_split.py DB SEQUENCE_ID RUN_ID DOT_RUN_ID TRUTH_ID T0 T1 [STEP]
"""

import sys
from collections import defaultdict

import numpy as np

from c_staged_vs_joint import MARKER_SEG, load, project, rays, run_staged


def score(d, R, o, U, test):
    by = defaultdict(list)
    for r in test:
        by[r[0]].append(r)
    errs, right, total = [], 0, 0
    slots = sorted(U)
    for key, rows in by.items():
        truth = rows[0][3]
        fi = np.array([r[1] for r in rows])
        ci = np.array([r[2] for r in rows])
        uv = np.array([[r[4], r[5]] for r in rows])
        med = {}
        for m in slots:
            s = MARKER_SEG[m]
            X = o[s][fi] + np.einsum("nij,j->ni", R[s][fi], U[m])
            e = np.linalg.norm(np.stack([project(d.cams.P[[c]], x[None])[0] for c, x in zip(ci, X)]) - uv, axis=1)
            med[m] = np.median(e)
            if m == truth:
                errs.extend(e)
        if truth in U:
            total += 1
            right += min(med, key=med.get) == truth
    return np.median(errs), right / max(total, 1), total


def fit_and_score(d, learn, test):
    R, o, L, U, _ = run_staged(d, d.kxy, d.kok, learn, True)
    return score(d, R, o, U, test)


def cut_halves(dots):
    by = defaultdict(list)
    for r in dots:
        by[r[0]].append(r)
    first, second = [], []
    for key, rows in by.items():
        rows = sorted(rows, key=lambda r: r[1])
        mid = rows[len(rows) // 2][1]
        for r in rows:
            k2 = (key, "a" if r[1] < mid else "b")
            (first if r[1] < mid else second).append((k2,) + r[1:])
    return first, second


def main(db, seq, run, dot_run, truth_id, t0, t1, step="4"):
    d = load(db, seq, run, dot_run, truth_id, float(t0), float(t1), int(step))
    dots = d.dots
    T = len(d.times)
    print(f"{len(dots)} sightings, {len({r[0] for r in dots})} tracklets, {T} frames")
    print(f"{'split':34s} {'learn':>6s} {'score':>6s} {'px med':>7s} {'slot acc':>8s} {'n trk':>6s}")

    def show(name, learn, test):
        px, acc, n = fit_and_score(d, learn, test)
        print(f"{name:34s} {len(learn):6d} {len(test):6d} {px:7.1f} {acc:8.1%} {n:6d}")
        return px, acc

    show("in-sample (learn = score = all)", dots, dots)
    half = T // 2
    show("time: first half learns", [r for r in dots if r[1] < half], [r for r in dots if r[1] >= half])
    show("time: second half learns", [r for r in dots if r[1] >= half], [r for r in dots if r[1] < half])
    a, b = cut_halves(dots)
    show("halves: first halves learn", a, b)
    show("halves: second halves learn", b, a)
    block = max(1, int(round(1.0 / (d.times[1] - d.times[0]))))
    show("1 s blocks, alternate", [r for r in dots if (r[1] // block) % 2 == 0],
         [r for r in dots if (r[1] // block) % 2 == 1])
    keys = sorted({r[0] for r in dots})
    res = []
    for seed in range(20):
        rng = np.random.default_rng(seed)
        learn_keys = set(k for k in keys if rng.random() < 0.5)
        px, acc, n = fit_and_score(d, [r for r in dots if r[0] in learn_keys], [r for r in dots if r[0] not in learn_keys])
        res.append((px, acc))
    res = np.array(res)
    print(f"{'tracklet random 50/50, 20 seeds':34s} {'':6s} {'':6s} {np.median(res[:, 0]):7.1f} {np.median(res[:, 1]):8.1%}"
          f"   px p10-p90 {np.percentile(res[:, 0], 10):.1f}-{np.percentile(res[:, 0], 90):.1f},"
          f" acc p10-p90 {np.percentile(res[:, 1], 10):.1%}-{np.percentile(res[:, 1], 90):.1%}")
    res = []
    for seed in range(20):
        rng = np.random.default_rng(100 + seed)
        sub = [k for k in keys if rng.random() < 0.5]  # half the data, then split again
        learn_keys = set(k for k in sub if rng.random() < 0.5)
        res.append(fit_and_score(d, [r for r in dots if r[0] in learn_keys],
                                 [r for r in dots if r[0] in set(sub) - learn_keys])[:2])
    res = np.array(res)
    print(f"{'same with half the tracklets':34s} {'':6s} {'':6s} {np.median(res[:, 0]):7.1f} {np.median(res[:, 1]):8.1%}"
          f"   px p10-p90 {np.percentile(res[:, 0], 10):.1f}-{np.percentile(res[:, 0], 90):.1f},"
          f" acc p10-p90 {np.percentile(res[:, 1], 10):.1%}-{np.percentile(res[:, 1], 90):.1%}")


if __name__ == "__main__":
    main(*sys.argv[1:])
