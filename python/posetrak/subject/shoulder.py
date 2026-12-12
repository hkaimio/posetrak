# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""Functional shoulder centres from the keypoints of a calibration trial.

The shoulder is a chain, not a ball fixed to the chest: the clavicle turns about its root on the
sternum, and the shoulder joint at its far end rises and moves forward with the arm. Two fits give the
shoulder joint centre in the thorax frame (origin the ``Chest`` keypoint, axes the person's left,
forward and up, from the ``LeftShoulder``/``RightShoulder`` and ``Spine2``/``Neck1`` keypoints):

* **Chain** (:func:`fit_chain`), over every frame. The clavicle root is fixed in the thorax frame at the
  ``LeftShoulder`` keypoint's median there (the keypoint sits on the clavicle within 4 cm of its root),
  the shoulder joint ``S`` on a sphere of radius ``clavicle`` about it, its direction free per frame.
  The upper arm runs from ``S`` to the elbow joint, which is the ``LeftForeArm`` keypoint moved
  ``ELBOW_KEYPOINT_OFFSET_M`` along the forearm (keypoint toward ``LeftHand``); its length is one value
  per side. The ``LeftArm`` keypoint is ``S`` plus ``arm_keypoint`` along the upper arm. Left free,
  the clavicle root and length trade against the noise of the keypoints (10-15 mm) and run off to an
  unbounded clavicle, so the root is pinned and only the length is fitted.
* **Restricted** (:func:`fit_fixed`), the cross-check: ``S`` fixed in the thorax frame, over the frames
  where the shoulder stays roughly still (:func:`still_frames`: upper arm below shoulder level and not
  far forward), repeated on sub-windows to show whether the centre drifts. The elbow keypoint alone,
  as a sphere about a fixed centre, moves that centre 5-10 cm between sub-windows; the arm keypoint
  on the same line makes it repeat to a few centimetres.

The width is the median distance between the two sides' ``S`` over the still frames. Units are metres.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix

KEYPOINTS = ("Chest", "Spine2", "Neck1", "LeftShoulder", "RightShoulder", "LeftArm", "RightArm",
             "LeftForeArm", "RightForeArm", "LeftHand", "RightHand")
ELBOW_KEYPOINT_OFFSET_M = 0.0229  # elbow keypoint to elbow joint along the forearm (default skeletons)
STILL_MAX_ELEVATION_DEG = 80.0    # upper arm from straight down
STILL_MAX_FORWARD = 0.3           # forward component of the upper arm's unit direction
STEP = 4                          # every STEP-th frame of the trial enters the chain fit
LOSS_SCALE_M = 0.02               # soft L1 scale of the residuals
SUB_WINDOW_S = 15.0


def thorax_frames(P: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """(T, 3) origin and (T, 3, 3) rows: the person's left, forward and up axes."""
    up = P["Neck1"] - P["Spine2"]
    up /= np.linalg.norm(up, axis=1, keepdims=True)
    left = P["LeftShoulder"] - P["RightShoulder"]
    left -= (left * up).sum(1, keepdims=True) * up
    left /= np.linalg.norm(left, axis=1, keepdims=True)
    return P["Chest"], np.stack([left, np.cross(left, up), up], 1)


def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def elbow_joints(E: np.ndarray, W: np.ndarray) -> np.ndarray:
    """The elbow joint from the elbow and wrist keypoints (see the module doc)."""
    return E + ELBOW_KEYPOINT_OFFSET_M * _unit(W - E)


def still_frames(A: np.ndarray, E: np.ndarray) -> np.ndarray:
    """(T,) bool: the upper arm (arm to elbow keypoint, thorax frame) below shoulder level and not far forward."""
    d = _unit(E - A)
    elevation = np.degrees(np.arccos(np.clip(-d[:, 2], -1, 1)))
    return (elevation < STILL_MAX_ELEVATION_DEG) & (d[:, 1] < STILL_MAX_FORWARD)


def fit_chain(A: np.ndarray, J: np.ndarray, root: np.ndarray, side: float, step: int = STEP) -> dict:
    """Chain fit of one side in the thorax frame. *A* arm keypoints, *J* elbow joints (T, 3), *root* the
    clavicle root, *side* +1 left, -1 right. Returns clavicle, arm_keypoint, upper_arm (m), the frames
    used and S (n, 3) at them, and the median residual of the arm keypoint."""
    idx = np.flatnonzero(np.isfinite(A).all(1) & np.isfinite(J).all(1))[::step]
    A, J = A[idx], J[idx]
    n = len(idx)
    u0, fwd, up = np.array([side, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0])

    def shoulder(x):
        ab = x[3:].reshape(n, 2)
        return root + x[0] * _unit(u0 + ab[:, :1] * fwd + ab[:, 1:] * up)

    def residual(x):
        S = shoulder(x)
        v = J - S
        dist = np.linalg.norm(v, axis=1)
        return np.concatenate([(A - S - x[1] * v / dist[:, None]).ravel(), dist - x[2]])

    sparsity = lil_matrix((4 * n, 3 + 2 * n), dtype=int)
    sparsity[:, :3] = 1
    for i in range(n):
        sparsity[3 * i:3 * i + 3, 3 + 2 * i:5 + 2 * i] = 1
        sparsity[3 * n + i, 3 + 2 * i:5 + 2 * i] = 1
    x0 = np.concatenate([[0.12, 0.0, float(np.median(np.linalg.norm(J - A, axis=1)))], np.zeros(2 * n)])
    fit = least_squares(residual, x0, jac_sparsity=sparsity, loss="soft_l1", f_scale=LOSS_SCALE_M,
                        x_scale="jac", max_nfev=100)
    r = residual(fit.x)
    return {"clavicle": float(fit.x[0]), "arm_keypoint": float(fit.x[1]), "upper_arm": float(fit.x[2]),
            "frames": idx, "S": shoulder(fit.x),
            "residual": float(np.median(np.linalg.norm(r[:3 * n].reshape(n, 3), axis=1)))}


def fit_fixed(A: np.ndarray, J: np.ndarray) -> np.ndarray:
    """[S (3), arm_keypoint, upper_arm]: a shoulder centre fixed in the thorax frame, over the frames given."""
    def residual(x):
        v = J - x[:3]
        dist = np.linalg.norm(v, axis=1)
        return np.concatenate([(A - x[:3] - x[3] * v / dist[:, None]).ravel(), dist - x[4]])

    x0 = np.concatenate([np.median(A, 0), [0.0, np.median(np.linalg.norm(J - A, axis=1))]])
    return least_squares(residual, x0, loss="soft_l1", f_scale=LOSS_SCALE_M).x


@dataclass
class ShoulderFit:
    """Both fits. Per side (``L``, ``R``) the chain fit's clavicle (root to shoulder joint), arm keypoint
    offset along the upper arm (positive toward the elbow) and upper arm length, in m."""

    width: float                     # chain fit, median over the still frames
    sides: dict[str, dict]
    still_frames: int
    restricted_width: float          # fixed centre over the still frames
    restricted_sides: dict[str, dict]
    restricted_window_widths: list[float] = field(default_factory=list)  # the same per SUB_WINDOW_S window

    def metrics(self) -> dict:
        """The fit for ``subject_calibrations.metrics_json``, in mm."""
        mm = lambda v: round(float(v) * 1000, 1)  # noqa: E731
        return {"width_mm": mm(self.width), "still_frames": self.still_frames,
                "sides": {s: {k: mm(v) for k, v in d.items()} for s, d in self.sides.items()},
                "restricted_width_mm": mm(self.restricted_width),
                "restricted_sides": {s: {k: mm(v) for k, v in d.items()} for s, d in self.restricted_sides.items()},
                "restricted_window_widths_mm": [mm(w) for w in self.restricted_window_widths]}


def fit_shoulders(points: dict[str, np.ndarray], times: np.ndarray) -> ShoulderFit | None:
    """*points*: keypoint name -> (T, 3) world positions on the trial's grid *times*; None without the
    keypoints of :data:`KEYPOINTS` or without still frames."""
    if any(n not in points for n in KEYPOINTS):
        return None
    origin, B = thorax_frames(points)
    P = {n: np.einsum("tij,tj->ti", B, points[n] - origin) for n in KEYPOINTS}
    arms = {s: (P[f"{side}Arm"], elbow_joints(P[f"{side}ForeArm"], P[f"{side}Hand"]), P[f"{side}Shoulder"])
            for s, side in (("L", "Left"), ("R", "Right"))}
    still = np.ones(len(times), bool)
    for A, J, _ in arms.values():
        with np.errstate(invalid="ignore"):
            still &= still_frames(A, J) & np.isfinite(A).all(1) & np.isfinite(J).all(1)
    if still.sum() < 100:
        return None

    chains = {s: fit_chain(A, J, np.nanmedian(K, 0), 1.0 if s == "L" else -1.0) for s, (A, J, K) in arms.items()}
    common = np.intersect1d(chains["L"]["frames"], chains["R"]["frames"])
    common = common[still[common]]
    S = {s: c["S"][np.searchsorted(c["frames"], common)] for s, c in chains.items()}
    width = float(np.median(np.linalg.norm(S["L"] - S["R"], axis=1)))

    def fixed(keep):
        return {s: fit_fixed(A[keep], J[keep]) for s, (A, J, _) in arms.items()}

    whole = fixed(still)
    windows = []
    for t0 in np.arange(times[0], times[-1] - SUB_WINDOW_S / 2, SUB_WINDOW_S):
        keep = still & (times >= t0) & (times < t0 + SUB_WINDOW_S)
        if keep.sum() >= 150:
            w = fixed(keep)
            windows.append(float(np.linalg.norm(w["L"][:3] - w["R"][:3])))
    return ShoulderFit(
        width, {s: {k: c[k] for k in ("clavicle", "arm_keypoint", "upper_arm", "residual")} for s, c in chains.items()},
        int(still.sum()), float(np.linalg.norm(whole["L"][:3] - whole["R"][:3])),
        {s: {"arm_keypoint": x[3], "upper_arm": x[4]} for s, x in whole.items()}, windows)
