# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""Vectorised triangulation of many moments of a keypoint, dropping cameras that disagree."""

from __future__ import annotations

import numpy as np


def dlt(xy: np.ndarray, use: np.ndarray, P: np.ndarray) -> np.ndarray:
    """Linear triangulation of N points: *xy* (N, C, 2) undistorted pixels, *use* (N, C) bool,
    *P* (C, 3, 4). Returns (N, 3), NaN with fewer than two cameras.

    Solved as the eigenvector of the smallest eigenvalue of the 4x4 normal matrix, which gives the
    singular vector of the (N, 2C, 4) system to well under a micrometre for camera rigs of a few metres
    and is five times faster than its SVD.
    """
    A = np.concatenate([xy[..., 0:1] * P[None, :, 2] - P[None, :, 0],
                        xy[..., 1:2] * P[None, :, 2] - P[None, :, 1]], axis=1)  # (N, 2C, 4)
    A = np.nan_to_num(A) * np.concatenate([use, use], axis=1)[..., None]
    X = np.linalg.eigh(np.einsum("nji,njk->nik", A, A))[1][:, :, 0]
    with np.errstate(divide="ignore", invalid="ignore"):
        X = X[:, :3] / X[:, 3:4]
    X[use.sum(1) < 2] = np.nan
    return X


def reprojection_errors(X: np.ndarray, xy: np.ndarray, P: np.ndarray) -> np.ndarray:
    """Pixel distances (N, C) of *xy* from the projections of *X* (N, 3); 0 where either is NaN."""
    h = np.einsum("cij,nj->nci", P, np.concatenate([X, np.ones((len(X), 1))], 1))
    with np.errstate(divide="ignore", invalid="ignore"):
        error = np.linalg.norm(h[..., :2] / h[..., 2:3] - xy, axis=2)
    return np.nan_to_num(error)


def robust_triangulate(xy: np.ndarray, use: np.ndarray, P: np.ndarray, max_error_px: float = 50.0,
                       min_cameras: int = 2) -> np.ndarray:
    """:func:`dlt`, dropping the worst camera while one reprojects worse than *max_error_px* and more
    than two remain; NaN where the remaining cameras still disagree by more, or fewer than
    *min_cameras* remain. Only the points that still fail are solved again in each round."""
    use = use.copy()
    X = dlt(xy, use, P)
    todo = np.arange(len(X))
    for _ in range(P.shape[0]):
        error = np.where(use[todo], reprojection_errors(X[todo], xy[todo], P), -1.0)
        bad = (error.max(1) > max_error_px) & (use[todo].sum(1) > 2)
        if not bad.any():
            break
        todo = todo[bad]
        use[todo, error[bad].argmax(1)] = False
        X[todo] = dlt(xy[todo], use[todo], P)
    X[(np.where(use, reprojection_errors(X, xy, P), 0.0).max(1) > max_error_px) | (use.sum(1) < min_cameras)] = np.nan
    return X
