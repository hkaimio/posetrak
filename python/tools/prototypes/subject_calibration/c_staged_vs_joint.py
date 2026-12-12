# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""Experiment (c): staged against joint fit of leg dimensions and marker offsets, with injected errors.

Model (own, not the tracker's): pelvis (6 DoF) with two hip centres; thigh, shin and foot per side,
each a free rotation at its proximal joint; bone lengths femur, shin and foot per side. Keypoints are
taken to sit on the joints (hip, knee, ankle, toe base; the pelvis keypoint at a fitted offset).
Dot markers sit at an offset in their segment's frame.

  staged  1. lengths: median (or mean) of per-frame keypoint distances, hip centres in the pelvis
             frame from the keypoints; segment frames per frame from the triangulated keypoints.
          2. each marker's offset in its segment frame from its labelled rays, on those frames
             (least squares, or iteratively reweighted with outliers dropped).
  joint   bundle adjustment from the staged result: every pose, length, hip centre and marker
          offset at once, on keypoint and dot reprojection (linear or robust loss).

Labelled dots are the frozen truth of a range; a third of the tracklets, chosen at random, are held out
and scored by their reprojection error. Injected errors on the learning data: a share of the dot
tracklets relabelled to another slot of the same leg ("swap"), or shifted by 20 px ("shift"), and a share
of camera frames with the left and right leg keypoints exchanged ("lr").

usage: c_staged_vs_joint.py DB SEQUENCE_ID RUN_ID DOT_RUN_ID TRUTH_ID T0 T1 [STEP]
"""

import sys
import time
from collections import defaultdict

import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from scipy.spatial.transform import Rotation

from posetrak.db.intrinsics import undistort_pixels

from common import connect, keypoint_names, load_cameras, load_keypoints, robust_triangulate

SEGS = ["pelvis", "thigh.L", "shin.L", "foot.L", "thigh.R", "shin.R", "foot.R"]
PARENT = {"thigh.L": "pelvis", "shin.L": "thigh.L", "foot.L": "shin.L",
          "thigh.R": "pelvis", "shin.R": "thigh.R", "foot.R": "shin.R"}
# keypoint -> (segment, which point): origin of the segment, or the tip of the foot
KP = {"Hips": ("pelvis", "hips"), "LeftLeg": ("thigh.L", "o"), "LeftShin": ("shin.L", "o"),
      "LeftFoot": ("foot.L", "o"), "LeftToeBase": ("foot.L", "tip"),
      "RightLeg": ("thigh.R", "o"), "RightShin": ("shin.R", "o"), "RightFoot": ("foot.R", "o"),
      "RightToeBase": ("foot.R", "tip")}
MARKER_SEG = {"asis_L": "pelvis", "asis_R": "pelvis", "extra_asis_R": "pelvis", "sacrum": "pelvis",
              "hip_L": "thigh.L", "hip_R": "thigh.R",
              "knee_med_L": "shin.L", "knee_lat_L": "shin.L", "knee_front_L": "shin.L",
              "knee_med_R": "shin.R", "knee_lat_R": "shin.R", "knee_front_R": "shin.R", "ankle_med_R": "shin.R",
              "toe_L": "foot.L", "toe_pinky_L": "foot.L", "toe_R": "foot.R", "toe_pinky_R": "foot.R",
              "heel_R": "foot.R"}
SIGMA_KP, SIGMA_DOT, SIGMA_ROT = 10.0, 3.0, 0.3
LENGTHS = ["femur.L", "shin.L", "foot.L", "femur.R", "shin.R", "foot.R"]
LEN_OF = {"thigh.L": "femur.L", "shin.L": "shin.L", "foot.L": "foot.L",
          "thigh.R": "femur.R", "shin.R": "shin.R", "foot.R": "foot.R"}


def unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def frame_from(y, xref):
    """Rotation with columns x, y, z: y given, x the reference made orthogonal to y."""
    y = unit(y)
    x = unit(xref - (xref * y).sum(-1, keepdims=True) * y)
    return np.stack([x, y, np.cross(x, y)], axis=-1)


class Data:
    pass


def load(db, seq, run, dot_run, truth_id, t0, t1, step):
    from posetrak.calibration.session_cameras import load_run_timing
    from posetrak.markers.tracklets import collect_tracklets
    from posetrak.markers.truth import load_truth

    d = Data()
    d.cams = load_cameras(db, run)
    names = keypoint_names(connect(db), seq)
    times, xy, conf = load_keypoints(db, seq, d.cams, t0, t1)
    sel = np.arange(0, len(times), step)
    d.times, d.kxy = times[sel], np.stack([xy[sel][:, :, names.index(k)] for k in KP], axis=2)
    d.kok = np.stack([conf[sel][:, :, names.index(k)] > 0 for k in KP], axis=2) & np.isfinite(d.kxy[..., 0])
    conn = connect(db)
    sync, svid = load_run_timing(conn, dot_run)
    _, segs = load_truth(conn, truth_id)
    cam_index = {cid: i for i, cid in enumerate(d.cams.ids)}
    tracks = {}
    dots = []  # (tracklet key, frame index, camera, slot, x, y)
    for s in segs:
        if s.label_kind != "slot" or s.slot not in MARKER_SEG or s.camera_id not in cam_index:
            continue
        cam = s.camera_id
        if cam not in tracks:
            lo = min(x.first_frame for x in segs if x.camera_id == cam)
            hi = max(x.last_frame for x in segs if x.camera_id == cam)
            tracks[cam] = collect_tracklets(conn, dot_run, svid[cam], lo, hi)
        for f, (x, y) in tracks[cam].get(s.tracklet_id, {}).items():
            if not s.first_frame <= f <= s.last_frame:
                continue
            t = sync.frame_to_global_time(f, svid[cam])
            if t is None:
                continue
            i = int(round((t - d.times[0]) / (d.times[1] - d.times[0])))
            if 0 <= i < len(d.times) and abs(d.times[i] - t) < 0.5 / 120:
                ci = cam_index[cam]
                u = undistort_pixels(np.array([x, y]), d.cams.K_orig[ci], d.cams.dist[ci], d.cams.K[ci],
                                     d.cams.fisheye[ci])
                dots.append(((cam, s.tracklet_id, s.first_frame), i, ci, s.slot, u[0], u[1]))
    d.markers = sorted({r[3] for r in dots})
    d.dots = dots
    return d


def triangulate_init(d, kxy, kok):
    X = {}
    for j, k in enumerate(KP):
        X[k], _ = robust_triangulate(kxy[:, :, j], kok[:, :, j], d.cams.P, max_err_px=30.0)
    return X


def fill(a):
    """Fill NaN rows by the nearest valid row (frames where a keypoint failed)."""
    ok = np.isfinite(a).all(-1)
    idx = np.where(ok, np.arange(len(a)), 0)
    np.maximum.accumulate(idx, out=idx)
    first = np.argmax(ok)
    idx[:first] = first
    return a[idx]


def staged_frames(X):
    """Per-frame segment frames (R (T,3,3), origin (T,3)) from triangulated keypoints."""
    X = {k: fill(v) for k, v in X.items()}
    left = X["LeftLeg"] - X["RightLeg"]
    up = np.broadcast_to([0.0, 0.0, 1.0], left.shape)
    Rp = frame_from(up, left)  # pelvis: y up, x to the left
    o = {"pelvis": (X["LeftLeg"] + X["RightLeg"]) / 2}
    R = {"pelvis": Rp}
    for side, s in (("Left", "L"), ("Right", "R")):
        hip, knee, ank, toe = X[f"{side}Leg"], X[f"{side}Shin"], X[f"{side}Foot"], X[f"{side}ToeBase"]
        R[f"thigh.{s}"], o[f"thigh.{s}"] = frame_from(hip - knee, Rp[..., 0]), hip
        R[f"shin.{s}"], o[f"shin.{s}"] = frame_from(knee - ank, Rp[..., 0]), knee
        R[f"foot.{s}"], o[f"foot.{s}"] = frame_from(ank - toe, Rp[..., 0]), ank
    return R, o, X


def stage1_lengths(X, robust):
    f = np.nanmedian if robust else np.nanmean
    L = {}
    for side, s in (("Left", "L"), ("Right", "R")):
        L[f"femur.{s}"] = f(np.linalg.norm(X[f"{side}Leg"] - X[f"{side}Shin"], axis=1))
        L[f"shin.{s}"] = f(np.linalg.norm(X[f"{side}Shin"] - X[f"{side}Foot"], axis=1))
        L[f"foot.{s}"] = f(np.linalg.norm(X[f"{side}Foot"] - X[f"{side}ToeBase"], axis=1))
    return L


def rays(d, rows):
    fi = np.array([r[1] for r in rows])
    ci = np.array([r[2] for r in rows])
    pix = np.stack([np.array([r[4], r[5], 1.0]) for r in rows])
    Kinv = np.linalg.inv(d.cams.K[ci])
    dirs = unit(np.einsum("nji,nj->ni", d.cams.R[ci], np.einsum("nij,nj->ni", Kinv, pix)))
    return fi, ci, d.cams.centres[ci], dirs


def offset_from_rays(Rf, of, C, dv, robust):
    """u minimising sum |(I - d d^T)(o + R u - C)|^2; robust: drop rays farther than 3x the median, 5 rounds."""
    keep = np.ones(len(C), bool)
    for _ in range(5 if robust else 1):
        Pm = np.eye(3)[None] - dv[:, :, None] * dv[:, None, :]
        A = np.einsum("nji,njk,nkl->il", Rf[keep], Pm[keep], Rf[keep])
        b = np.einsum("nji,njk,nk->i", Rf[keep], Pm[keep], (C - of)[keep])
        u = np.linalg.solve(A + 1e-9 * np.eye(3), b)
        p = of + np.einsum("nij,j->ni", Rf, u)
        dist = np.linalg.norm(np.einsum("nij,nj->ni", Pm, p - C), axis=1)
        if robust:
            keep = dist < max(3 * np.median(dist[keep]), 0.01)
    return u


def project(P, X):
    h = np.einsum("nij,nj->ni", P, np.concatenate([X, np.ones((len(X), 1))], 1))
    return h[:, :2] / h[:, 2:3]


class Joint:
    """Bundle adjustment of poses, lengths, hip centres, pelvis keypoint offset and marker offsets."""

    def __init__(self, d, kxy, kok, train, R0, o0, L0, hips0, hipkp0, U0):
        self.d, self.T = d, len(d.times)
        self.R0 = R0
        self.markers = sorted(U0)
        self.nf = 3 + 3 * len(SEGS)  # pelvis translation + one rotation vector per segment
        self.ng = len(LENGTHS) + 6 + 3 + 3 * len(self.markers)
        x0 = np.zeros(self.T * self.nf + self.ng)
        x0[: self.T * self.nf].reshape(self.T, self.nf)[:, :3] = o0["pelvis"]
        g = x0[self.T * self.nf:]
        g[: len(LENGTHS)] = [L0[k] for k in LENGTHS]
        g[6:12] = np.concatenate([hips0["L"], hips0["R"]])
        g[12:15] = hipkp0
        g[15:] = np.concatenate([U0[m] for m in self.markers])
        self.x0 = x0
        ti, ci, ki = np.nonzero(kok)
        self.kp = (ti, ci, ki, kxy[ti, ci, ki])
        self.dot = (np.array([r[1] for r in train]), np.array([r[2] for r in train]),
                    np.array([self.markers.index(r[3]) for r in train]), np.array([[r[4], r[5]] for r in train]))

    def unpack(self, x):
        F = x[: self.T * self.nf].reshape(self.T, self.nf)
        g = x[self.T * self.nf:]
        L = dict(zip(LENGTHS, g[:6]))
        hips = {"L": g[6:9], "R": g[9:12]}
        return F, L, hips, g[12:15], g[15:].reshape(-1, 3)

    def pose(self, x):
        F, L, hips, hipkp, U = self.unpack(x)
        R, o = {}, {}
        for si, s in enumerate(SEGS):
            dR = Rotation.from_rotvec(F[:, 3 + 3 * si: 6 + 3 * si]).as_matrix()
            R[s] = self.R0[s] @ dR
        o["pelvis"] = F[:, :3]
        for s in SEGS[1:]:
            p = PARENT[s]
            if p == "pelvis":
                o[s] = o["pelvis"] + R["pelvis"] @ hips[s[-1]]
            else:
                o[s] = o[p] + R[p] @ np.array([0.0, -L[LEN_OF[p]], 0.0])
        return R, o, L, hipkp, U

    def residuals(self, x):
        R, o, L, hipkp, U = self.pose(x)
        F = self.unpack(x)[0]
        ti, ci, ki, uv = self.kp
        kpX = np.zeros((len(ti), 3))
        for j, (k, (s, what)) in enumerate(KP.items()):
            m = ki == j
            if what == "o":
                kpX[m] = o[s][ti[m]]
            elif what == "hips":
                kpX[m] = o[s][ti[m]] + R[s][ti[m]] @ hipkp
            else:
                kpX[m] = o[s][ti[m]] + R[s][ti[m]] @ np.array([0.0, -L[LEN_OF[s]], 0.0])
        rk = ((project(self.d.cams.P[ci], kpX) - uv) / SIGMA_KP).ravel()
        fi, cj, mi, duv = self.dot
        dX = np.zeros((len(fi), 3))
        for m_i, m in enumerate(self.markers):
            s = MARKER_SEG[m]
            sel = mi == m_i
            dX[sel] = o[s][fi[sel]] + R[s][fi[sel]] @ U[m_i]
        rd = ((project(self.d.cams.P[cj], dX) - duv) / SIGMA_DOT).ravel()
        rr = (F[:, 3:] / SIGMA_ROT).ravel()
        return np.concatenate([rk, rd, rr])

    def sparsity(self):
        ti, ci, ki, _ = self.kp
        fi, cj, mi, _ = self.dot
        n = 2 * len(ti) + 2 * len(fi) + self.T * 3 * len(SEGS)
        S = lil_matrix((n, self.x0.size), dtype=np.int8)
        G = self.T * self.nf
        row = 0
        for t in ti:
            S[row: row + 2, t * self.nf:(t + 1) * self.nf] = 1
            S[row: row + 2, G: G + 15] = 1
            row += 2
        for t, m in zip(fi, mi):
            S[row: row + 2, t * self.nf:(t + 1) * self.nf] = 1
            S[row: row + 2, G: G + 12] = 1
            S[row: row + 2, G + 15 + 3 * m: G + 18 + 3 * m] = 1
            row += 2
        for t in range(self.T):
            for k in range(3 * len(SEGS)):
                S[row, t * self.nf + 3 + k] = 1
                row += 1
        return S

    def solve(self, loss):
        res = least_squares(self.residuals, self.x0, jac_sparsity=self.sparsity(), method="trf", loss=loss,
                            f_scale=1.0, x_scale="jac", max_nfev=40, tr_solver="lsmr")
        return res.x


def inject(d, kxy, kok, train, kind, share, rng):
    kxy, train = kxy.copy(), list(train)
    if kind == "lr":
        pick = rng.random(kxy.shape[:2]) < share
        names = list(KP)
        for a, b in (("LeftLeg", "RightLeg"), ("LeftShin", "RightShin"), ("LeftFoot", "RightFoot"),
                     ("LeftToeBase", "RightToeBase")):
            ia, ib = names.index(a), names.index(b)
            tmp = kxy[pick, ia].copy()
            kxy[pick, ia] = kxy[pick, ib]
            kxy[pick, ib] = tmp
    elif kind in ("swap", "shift"):
        keys = sorted({r[0] for r in train})
        bad = set(k for k in keys if rng.random() < share)
        side_slots = defaultdict(list)
        for m in d.markers:
            side_slots[MARKER_SEG[m][-1] if MARKER_SEG[m] != "pelvis" else "P"].append(m)
        new_slot, shift = {}, {}
        for k in bad:
            slot = next(r[3] for r in train if r[0] == k)
            grp = MARKER_SEG[slot][-1] if MARKER_SEG[slot] != "pelvis" else "P"
            others = [m for m in side_slots[grp] + side_slots["P" if grp != "P" else "R"] if m != slot]
            new_slot[k] = others[rng.integers(len(others))]
            a = rng.random() * 2 * np.pi
            shift[k] = 20.0 * np.array([np.cos(a), np.sin(a)])
        out = []
        for r in train:
            if r[0] in bad:
                if kind == "swap":
                    r = (r[0], r[1], r[2], new_slot[r[0]], r[4], r[5])
                else:
                    r = (r[0], r[1], r[2], r[3], r[4] + shift[r[0]][0], r[5] + shift[r[0]][1])
            out.append(r)
        train = out
    return kxy, kok, train


def heldout_px(d, R, o, U, test):
    fi, ci, C, dv = rays(d, test)
    errs = []
    for r, f, c in zip(test, fi, ci):
        if r[3] not in U:
            continue
        s = MARKER_SEG[r[3]]
        X = o[s][f] + R[s][f] @ U[r[3]]
        errs.append(np.linalg.norm(project(d.cams.P[[c]], X[None])[0] - [r[4], r[5]]))
    return np.array(errs)


def run_staged(d, kxy, kok, train, robust):
    X = triangulate_init(d, kxy, kok)
    R, o, Xf = staged_frames(X)
    L = stage1_lengths(X, robust)
    U = {}
    by = defaultdict(list)
    for r in train:
        by[r[3]].append(r)
    for m, rows in by.items():
        if len({r[2] for r in rows}) < 2 or len(rows) < 20:
            continue
        fi, ci, C, dv = rays(d, rows)
        s = MARKER_SEG[m]
        U[m] = offset_from_rays(R[s][fi], o[s][fi], C, dv, robust)
    return R, o, L, U, Xf


def run_joint(d, kxy, kok, train, loss, gate=False):
    R0, o0, L0, U0, Xf = run_staged(d, kxy, kok, train, robust=(loss != "linear" or gate))
    Rp = R0["pelvis"]
    hips = {s: np.median(np.einsum("nji,nj->ni", Rp, Xf[f"{side}Leg"] - o0["pelvis"]), axis=0)
            for side, s in (("Left", "L"), ("Right", "R"))}
    hipkp = np.median(np.einsum("nji,nj->ni", Rp, Xf["Hips"] - o0["pelvis"]), axis=0)
    train = [r for r in train if r[3] in U0]
    J = Joint(d, kxy, kok, train, R0, o0, L0, hips, hipkp, U0)
    if gate:
        # Drop what the staged result already explains badly, as a Mahalanobis gate would.
        r = J.residuals(J.x0)
        nk, nd = len(J.kp[0]), len(J.dot[0])
        ek = np.hypot(*r[: 2 * nk].reshape(-1, 2).T) * SIGMA_KP
        ed = np.hypot(*r[2 * nk: 2 * nk + 2 * nd].reshape(-1, 2).T) * SIGMA_DOT
        ti, ci, ki, _ = J.kp
        kok = kok.copy()
        kok[ti[ek > 30], ci[ek > 30], ki[ek > 30]] = False
        train = [t for t, e in zip(train, ed) if e <= 15]
        J = Joint(d, kxy, kok, train, R0, o0, L0, hips, hipkp, U0)
    x = J.solve(loss)
    R, o, L, _, Uarr = J.pose(x)
    return R, o, L, dict(zip(J.markers, Uarr))


def main(db, seq, run, dot_run, truth_id, t0, t1, step="4"):
    rng0 = np.random.default_rng(7)
    w = time.perf_counter()
    d = load(db, seq, run, dot_run, truth_id, float(t0), float(t1), int(step))
    print(f"loaded {len(d.times)} frames, {len(d.dots)} labelled dot sightings of {len(d.markers)} slots "
          f"in {time.perf_counter() - w:.1f} s")
    keys = sorted({r[0] for r in d.dots})
    test_keys = set(k for k in keys if rng0.random() < 1 / 3)
    train = [r for r in d.dots if r[0] not in test_keys]
    test = [r for r in d.dots if r[0] in test_keys]
    print(f"tracklets: {len(keys)}; learning {len(keys) - len(test_keys)} ({len(train)} sightings), "
          f"held out {len(test_keys)} ({len(test)} sightings)")
    conditions = [("clean", 0.0), ("swap", 0.05), ("swap", 0.15), ("shift", 0.15), ("lr", 0.05), ("lr", 0.15)]
    methods = [("staged mean/LSQ", "staged", False), ("staged median/IRLS", "staged", True),
               ("joint linear", "joint", "linear"), ("joint gated linear", "gated", "linear"),
               ("joint cauchy", "joint", "cauchy")]
    base = {}
    print(f"\n{'condition':11s} {'method':20s} {'femur L/R':>13s} {'shin L/R':>13s} "
          f"{'dOff med/max mm':>15s} {'dLen max':>8s} {'held-out px med/p90':>19s} {'s':>5s}")
    for kind, share in conditions:
        for label, method, opt in methods:
            rng = np.random.default_rng(11)
            kxy, kok, tr = inject(d, d.kxy, d.kok, train, kind, share, rng)
            w = time.perf_counter()
            if method == "staged":
                R, o, L, U, _ = run_staged(d, kxy, kok, tr, opt)
            else:
                R, o, L, U = run_joint(d, kxy, kok, tr, opt, gate=(method == "gated"))
            secs = time.perf_counter() - w
            err = heldout_px(d, R, o, U, test)
            if kind == "clean":
                base[label] = (L, U)
            bL, bU = base[label]
            common = [m for m in U if m in bU]
            dU = np.array([np.linalg.norm(U[m] - bU[m]) for m in common]) * 1000
            dL = max(abs(L[k] - bL[k]) for k in LENGTHS) * 1000
            print(f"{kind + ' ' + str(int(share * 100)) + '%':11s} {label:20s} "
                  f"{L['femur.L']*1000:6.0f}/{L['femur.R']*1000:4.0f}  {L['shin.L']*1000:6.0f}/{L['shin.R']*1000:4.0f} "
                  f"{np.median(dU) if len(dU) else 0:7.1f}/{dU.max() if len(dU) else 0:5.0f} {dL:8.1f} "
                  f"{np.median(err):9.1f}/{np.percentile(err, 90):6.1f} {secs:5.1f}")


if __name__ == "__main__":
    main(*sys.argv[1:])
