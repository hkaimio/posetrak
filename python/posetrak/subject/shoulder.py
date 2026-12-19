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
  The upper arm runs from ``S`` to the elbow joint; its length is one value per side. The ``LeftArm``
  keypoint is ``S`` plus ``arm_keypoint`` along the upper arm. The elbow joint is the ``LeftForeArm``
  keypoint moved back by ``elbow_keypoint`` along the forearm (keypoint toward ``LeftHand``), also one
  value per side: the distance from ``S`` to the elbow keypoint changes with the elbow's bend unless the
  offset is right, so it is fitted when the trial bends the elbow over ``ELBOW_MIN_BEND_RANGE_DEG``
  (p10 to p90), and is the default skeletons' nominal offset otherwise. Left free, the clavicle root
  and length trade against the noise of the keypoints (10-15 mm) and run off to an unbounded clavicle,
  so the root is pinned and only the length is fitted.
* **Restricted** (:func:`fit_fixed`), the cross-check: ``S`` fixed in the thorax frame, over the frames
  where the shoulder stays roughly still (:func:`still_frames`: upper arm below shoulder level and not
  far forward), repeated on sub-windows to show whether the centre drifts. The elbow keypoint alone,
  as a sphere about a fixed centre, moves that centre 5-10 cm between sub-windows; the arm keypoint
  on the same line makes it repeat to a few centimetres.

The width is the median distance between the two sides' ``S`` over the still frames. Units are metres.

The elbow keypoint's offset decides the upper arm and the forearm. On a trial with balls on both
epicondyles and both styloids, the SOMA-77 elbow keypoint sat 1.3-2.0 cm distal of the epicondyles'
midpoint (the elbow joint centre), the fit put it 0.7-1.4 cm distal, and the default skeletons have it
2.3 cm proximal. The upper arm to the balls' elbow centre was 28-29 cm, against 29 cm from this fit and
31.5 cm with the nominal elbow offset; the forearm between the balls' centres 26.7-28.7 cm, against
27.7 cm with the fitted offset and 24.5 cm with the nominal one.

Without swings of the upper arm (its elevation from straight down over ``MIN_ARM_SWING_DEG``, p10 to
p90), ``S`` slides along the arm against ``arm_keypoint`` and there is no fit.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix

KEYPOINTS = ("Chest", "Spine2", "Neck1", "LeftShoulder", "RightShoulder", "LeftArm", "RightArm",
             "LeftForeArm", "RightForeArm", "LeftHand", "RightHand")
ELBOW_KEYPOINT_OFFSET_M = 0.0229  # elbow keypoint to elbow joint along the forearm (default skeletons)
ELBOW_MIN_BEND_RANGE_DEG = 40.0   # elbow bend p10 to p90 at which the elbow keypoint's offset is fitted
MIN_ARM_SWING_DEG = 45.0          # upper arm elevation p10 to p90 without which there is no fit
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


def elbow_joints(E: np.ndarray, W: np.ndarray, elbow_keypoint: float = -ELBOW_KEYPOINT_OFFSET_M) -> np.ndarray:
    """The elbow joint from the elbow and wrist keypoints.

    Args:
        E: (T, 3) elbow keypoints.
        W: (T, 3) wrist keypoints.
        elbow_keypoint: The elbow keypoint's place along the forearm from the joint, m, positive toward
            the wrist; default the default skeletons' nominal offset.

    Returns:
        (T, 3) elbow joints.
    """
    return E - elbow_keypoint * _unit(W - E)


def _bend_range(A: np.ndarray, E: np.ndarray, W: np.ndarray) -> float:
    """p10 to p90 of the elbow's bend (degrees from straight) over the frames where all three are seen."""
    ok = np.isfinite(A).all(1) & np.isfinite(E).all(1) & np.isfinite(W).all(1)
    bend = np.degrees(np.arccos(np.clip((_unit(E[ok] - A[ok]) * _unit(W[ok] - E[ok])).sum(1), -1, 1)))
    return float(np.ptp(np.percentile(bend, [10, 90]))) if ok.any() else 0.0


def _swing_range(A: np.ndarray, E: np.ndarray) -> float:
    """p10 to p90 of the upper arm's elevation from straight down (degrees), thorax frame."""
    ok = np.isfinite(A).all(1) & np.isfinite(E).all(1)
    elevation = np.degrees(np.arccos(np.clip(-_unit(E[ok] - A[ok])[:, 2], -1, 1)))
    return float(np.ptp(np.percentile(elevation, [10, 90]))) if ok.any() else 0.0


def still_frames(A: np.ndarray, E: np.ndarray) -> np.ndarray:
    """(T,) bool: the upper arm (arm to elbow keypoint, thorax frame) below shoulder level and not far forward."""
    d = _unit(E - A)
    elevation = np.degrees(np.arccos(np.clip(-d[:, 2], -1, 1)))
    return (elevation < STILL_MAX_ELEVATION_DEG) & (d[:, 1] < STILL_MAX_FORWARD)


def fit_chain(A: np.ndarray, E: np.ndarray, W: np.ndarray, root: np.ndarray, side: float, step: int = STEP,
              free_elbow: bool = True) -> dict:
    """Chain fit of one side in the thorax frame (see the module doc).

    Args:
        A: (T, 3) arm keypoints.
        E: (T, 3) elbow keypoints.
        W: (T, 3) wrist keypoints.
        root: The clavicle root.
        side: +1 left, -1 right.
        step: Every step-th usable frame enters the fit.
        free_elbow: Fit the elbow keypoint's offset; else keep the nominal one.

    Returns:
        clavicle, arm_keypoint, elbow_keypoint, upper_arm (m), the frames used and S (n, 3) at them, and
        the median residual of the arm keypoint.
    """
    idx = np.flatnonzero(np.isfinite(A).all(1) & np.isfinite(E).all(1) & np.isfinite(W).all(1))[::step]
    A, E, f = A[idx], E[idx], _unit(W[idx] - E[idx])
    n = len(idx)
    u0, fwd, up = np.array([side, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0])

    def shoulder(x):
        ab = x[4:].reshape(n, 2)
        return root + x[0] * _unit(u0 + ab[:, :1] * fwd + ab[:, 1:] * up)

    def elbow(x):
        return x[3] if free_elbow else -ELBOW_KEYPOINT_OFFSET_M

    def residual(x):
        S = shoulder(x)
        v = E - elbow(x) * f - S
        dist = np.linalg.norm(v, axis=1)
        return np.concatenate([(A - S - x[1] * v / dist[:, None]).ravel(), dist - x[2]])

    sparsity = lil_matrix((4 * n, 4 + 2 * n), dtype=int)
    sparsity[:, :4] = 1
    for i in range(n):
        sparsity[3 * i:3 * i + 3, 4 + 2 * i:6 + 2 * i] = 1
        sparsity[3 * n + i, 4 + 2 * i:6 + 2 * i] = 1
    x0 = np.concatenate([[0.12, 0.0, float(np.median(np.linalg.norm(E - A, axis=1))), -ELBOW_KEYPOINT_OFFSET_M],
                         np.zeros(2 * n)])
    if not free_elbow:
        sparsity[:, 3] = 0
    fit = least_squares(residual, x0, jac_sparsity=sparsity, loss="soft_l1", f_scale=LOSS_SCALE_M,
                        x_scale="jac", max_nfev=100)
    r = residual(fit.x)
    return {"clavicle": float(fit.x[0]), "arm_keypoint": float(fit.x[1]), "elbow_keypoint": float(elbow(fit.x)),
            "upper_arm": float(fit.x[2]), "frames": idx, "S": shoulder(fit.x),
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
    offset along the upper arm (positive toward the elbow), elbow keypoint offset along the forearm from
    the elbow joint (positive toward the wrist) and upper arm length, in m."""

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
    """Both fits over a calibration trial.

    Args:
        points: Keypoint name -> (T, 3) world positions on the trial's grid.
        times: (T,) the grid, s.

    Returns:
        The fit; None without the keypoints of :data:`KEYPOINTS`, without swings of both upper arms
        (:data:`MIN_ARM_SWING_DEG`) or without still frames.
    """
    if any(n not in points for n in KEYPOINTS):
        return None
    origin, B = thorax_frames(points)
    P = {n: np.einsum("tij,tj->ti", B, points[n] - origin) for n in KEYPOINTS}
    sides = {s: (P[f"{side}Arm"], P[f"{side}ForeArm"], P[f"{side}Hand"], P[f"{side}Shoulder"])
             for s, side in (("L", "Left"), ("R", "Right"))}
    with np.errstate(invalid="ignore"):
        if any(_swing_range(A, E) < MIN_ARM_SWING_DEG for A, E, _, _ in sides.values()):
            return None
        chains = {s: fit_chain(A, E, W, np.nanmedian(K, 0), 1.0 if s == "L" else -1.0,
                               free_elbow=_bend_range(A, E, W) >= ELBOW_MIN_BEND_RANGE_DEG)
                  for s, (A, E, W, K) in sides.items()}
    arms = {s: (A, elbow_joints(E, W, chains[s]["elbow_keypoint"])) for s, (A, E, W, _) in sides.items()}
    still = np.ones(len(times), bool)
    for A, J in arms.values():
        with np.errstate(invalid="ignore"):
            still &= still_frames(A, J) & np.isfinite(A).all(1) & np.isfinite(J).all(1)
    if still.sum() < 100:
        return None

    common = np.intersect1d(chains["L"]["frames"], chains["R"]["frames"])
    common = common[still[common]]
    S = {s: c["S"][np.searchsorted(c["frames"], common)] for s, c in chains.items()}
    width = float(np.median(np.linalg.norm(S["L"] - S["R"], axis=1)))

    def fixed(keep):
        return {s: fit_fixed(A[keep], J[keep]) for s, (A, J) in arms.items()}

    whole = fixed(still)
    windows = []
    for t0 in np.arange(times[0], times[-1] - SUB_WINDOW_S / 2, SUB_WINDOW_S):
        keep = still & (times >= t0) & (times < t0 + SUB_WINDOW_S)
        if keep.sum() >= 150:
            w = fixed(keep)
            windows.append(float(np.linalg.norm(w["L"][:3] - w["R"][:3])))
    return ShoulderFit(
        width, {s: {k: c[k] for k in ("clavicle", "arm_keypoint", "elbow_keypoint", "upper_arm", "residual")}
            for s, c in chains.items()},
        int(still.sum()), float(np.linalg.norm(whole["L"][:3] - whole["R"][:3])),
        {s: {"arm_keypoint": x[3], "upper_arm": x[4]} for s, x in whole.items()}, windows)
