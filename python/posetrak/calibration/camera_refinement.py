# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""Refining a capture's cameras from what a tracking run observed.

A camera calibration from a few wand stops fits the wand where it was, but can leave each camera a few
pixels off where the subject stands: the stops fill the volume sparsely and reach few image corners. A
tracking run observes the same reflective dots in several cameras at thousands of steps; a bundle
adjustment over those observations takes the per-camera shift out.

The fit moves each camera's rotation, centre and focal length (one scale of fx and fy about the
principal point), with every observed 3-D point free, a robust loss on the reprojection error and a
Gaussian prior on each camera parameter: a camera that sees too little to be fitted stays where it was.
The centre priors also fix the world frame, which the observations alone leave free (any similarity
transform of cameras and points fits them equally well). Wand corners, whose 3-D positions are unknown
too but which carry the wand solve's metric scale, can be added with a larger weight.

The observations are pixels of the undistorted image of each camera's current lens calibration, as the
tracker stores them. A focal scale *s* stored as a lens calibration with fx and fy of both matrices
multiplied by *s* reproduces those pixels up to the distortion terms, so the fit and the stored result
agree (to well under a pixel for the lenses in use).

Per-camera residuals are measured leaving the camera out: each point is triangulated from the other
cameras that saw it and projected into this one. A camera's mean residual is then its shift relative to
the others, which is what the refinement removes.
"""
from __future__ import annotations

import datetime
import fnmatch
import json
import sqlite3
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import coo_matrix
from scipy.spatial.transform import Rotation

from posetrak.db.intrinsics import resolve_intrinsics, undistort_pixels

METHOD = "dot-refinement"
_FIELDS = 8  # obs_blob fields per camera and marker
_MODE_POSITION = 0


@dataclass(frozen=True)
class Camera:
    """A camera as the fit sees it.

    Attributes:
        label: Camera label (camera_instances.label).
        R: World-to-camera rotation (3, 3).
        t: World-to-camera translation in metres (3,).
        K: Matrix of the undistorted image (3, 3).
    """

    label: str
    R: np.ndarray
    t: np.ndarray
    K: np.ndarray

    @property
    def centre(self) -> np.ndarray:
        """Camera centre in world coordinates, metres."""
        return -self.R.T @ np.asarray(self.t, float).reshape(3)


@dataclass(frozen=True)
class PointGroup:
    """One unknown 3-D point and the cameras that saw it.

    Attributes:
        observations: Undistorted pixel (2,) per camera label.
        kind: What was observed, ``'run'`` (a tracking run's markers) or ``'wand'``; residuals are
            reported per kind.
        weight: Multiplies the point's reprojection errors in the fit.
    """

    observations: dict[str, np.ndarray]
    kind: str = "run"
    weight: float = 1.0


@dataclass(frozen=True)
class Priors:
    """Standard deviation of each camera parameter's prior; 0 holds the parameter fixed.

    Attributes:
        rotation_deg: Rotation of each camera, degrees.
        centre_m: Each coordinate of each camera centre, metres.
        focal: Relative change of each camera's focal length.
    """

    rotation_deg: float = 2.0
    centre_m: float = 0.05
    focal: float = 0.02


@dataclass(frozen=True)
class CameraChange:
    """A refined camera and how far it moved.

    Attributes:
        camera: The refined camera, its K with the focal scale applied.
        rotation_deg: Angle of the rotation change, degrees.
        centre_shift_m: Change of the centre in world coordinates, metres (3,).
        focal_scale: New over old focal length.
    """

    camera: Camera
    rotation_deg: float
    centre_shift_m: np.ndarray
    focal_scale: float


@dataclass(frozen=True)
class Residuals:
    """Leave-one-camera-out residuals of one camera and kind of observation, observed minus projected.

    Attributes:
        label: Camera label.
        kind: Kind of observation (see :class:`PointGroup`).
        n: Observations counted (residual below the cut-off).
        mean_px: Mean residual (x, y), pixels.
        rms_px: Root mean square of the residual length, pixels.
    """

    label: str
    kind: str
    n: int
    mean_px: tuple[float, float]
    rms_px: float

    def as_dict(self) -> dict:
        """The residuals as a JSON-ready dict."""
        return {"label": self.label, "kind": self.kind, "n": self.n,
                "mean_px": [round(v, 3) for v in self.mean_px], "rms_px": round(self.rms_px, 3)}


@dataclass
class Refinement:
    """Result of :func:`refine_cameras`.

    Attributes:
        changes: Refined camera per label.
        before: Residuals of the starting cameras on the fitted points (see :func:`_report`).
        after: Residuals of the refined cameras on the fitted points.
        points: Fitted 3-D point of each usable group, metres (n, 3).
        evaluations: Function evaluations the solver used.
        held_out: Residuals (before, after) of each held-out set of points, by its name.
    """

    changes: dict[str, CameraChange]
    before: list[Residuals]
    after: list[Residuals]
    points: np.ndarray
    evaluations: int = 0
    held_out: dict[str, tuple[list[Residuals], list[Residuals]]] = field(default_factory=dict)

    def cameras(self) -> dict[str, Camera]:
        """The refined cameras by label."""
        return {label: change.camera for label, change in self.changes.items()}


def _projection(cam: Camera) -> np.ndarray:
    """Projection matrix (3, 4) of a camera to undistorted pixels."""
    return cam.K @ np.hstack([cam.R, np.asarray(cam.t, float).reshape(3, 1)])


def triangulate(cameras: dict[str, Camera], observations: Sequence[dict[str, np.ndarray]]) -> np.ndarray:
    """Linear (DLT) triangulation of many points at once.

    Args:
        cameras: Cameras by label.
        observations: Undistorted pixel per camera label, one dict per point; a point needs two cameras.

    Returns:
        Points (n, 3); NaN where a point has fewer than two cameras or lies at infinity.
    """
    labels = sorted(cameras)
    index = {label: i for i, label in enumerate(labels)}
    P = np.stack([_projection(cameras[label]) for label in labels])
    A = np.zeros((len(observations), 2 * len(labels), 4))
    count = np.zeros(len(observations), int)
    for n, obs in enumerate(observations):
        for label, (u, v) in obs.items():
            i = index[label]
            A[n, 2 * i] = u * P[i, 2] - P[i, 0]
            A[n, 2 * i + 1] = v * P[i, 2] - P[i, 1]
            count[n] += 1
    out = np.full((len(observations), 3), np.nan)
    if not len(observations):
        return out
    # Rows are normalised so that no camera dominates by the size of its pixel coordinates.
    norm = np.linalg.norm(A, axis=2, keepdims=True)
    A = np.divide(A, norm, out=np.zeros_like(A), where=norm > 0)
    X = np.linalg.svd(A)[2][:, -1]
    ok = (count >= 2) & (np.abs(X[:, 3]) > 1e-12)
    out[ok] = X[ok, :3] / X[ok, 3:4]
    return out


def project(cam: Camera, X: np.ndarray) -> np.ndarray:
    """Undistorted pixels (n, 2) of world points (n, 3); NaN behind the camera."""
    p = cam.K @ (cam.R @ np.asarray(X, float).T + np.asarray(cam.t, float).reshape(3, 1))
    with np.errstate(divide="ignore", invalid="ignore"):
        uv = (p[:2] / p[2]).T
    uv[p[2] <= 0] = np.nan
    return uv


def held_out_residuals(
    cameras: dict[str, Camera], groups: Sequence[PointGroup], *, max_px: float = 30.0, min_others: int = 3
) -> list[Residuals]:
    """Leave-one-camera-out residuals per camera and kind.

    Each camera's observation of a point is compared with the projection of the point triangulated from
    the other cameras that saw it. Residuals longer than *max_px* are left out as mismatches.

    Args:
        cameras: Cameras by label.
        groups: The observed points.
        max_px: Cut-off of the residual length, pixels.
        min_others: Least other cameras a point is triangulated from. A point triangulated from two
            cameras takes much of their own error along the depth axis, which blurs the camera's shift,
            so three is the default for markers; wand corners, mostly seen by two or three cameras, need two.

    Returns:
        One entry per camera label and kind with at least one residual, sorted by kind and label.
    """
    rows = []  # (label, kind, observed uv, others)
    for g in groups:
        obs = {label: uv for label, uv in g.observations.items() if label in cameras}
        if len(obs) < min_others + 1:
            continue
        for label, uv in obs.items():
            rows.append((label, g.kind, uv, {k: v for k, v in obs.items() if k != label}))
    if not rows:
        return []
    X = triangulate(cameras, [r[3] for r in rows])
    by_key: dict[tuple[str, str], list[np.ndarray]] = {}
    labels = np.array([r[0] for r in rows])
    observed = np.array([r[2] for r in rows], float)
    residual = np.full_like(observed, np.nan)
    for label, cam in cameras.items():
        sel = labels == label
        if sel.any():
            residual[sel] = observed[sel] - project(cam, X[sel])
    for (label, kind, _, _), r in zip(rows, residual):
        if np.isfinite(r).all() and np.hypot(*r) < max_px:
            by_key.setdefault((kind, label), []).append(r)
    out = []
    for (kind, label), values in sorted(by_key.items()):
        r = np.asarray(values)
        out.append(Residuals(label, kind, len(r), (float(r[:, 0].mean()), float(r[:, 1].mean())),
                             float(np.sqrt((r ** 2).sum(1).mean()))))
    return out


def refine_cameras(
    cameras: dict[str, Camera],
    groups: Sequence[PointGroup],
    *,
    priors: Priors = Priors(),
    loss_px: float = 3.0,
    max_evaluations: int = 400,
    held_out: dict[str, Sequence[PointGroup]] | None = None,
) -> Refinement:
    """Refine camera rotations, centres and focal lengths from observed points.

    Args:
        cameras: Starting cameras by label.
        groups: Observed points; those seen by fewer than two of the cameras are skipped.
        priors: Prior of each camera parameter; 0 holds it fixed.
        loss_px: Scale of the soft-L1 loss on each observation's reprojection error, pixels. Errors
            much larger count about linearly rather than quadratically.
        max_evaluations: Most function evaluations of the solver.
        held_out: Groups not used in the fit, by name, whose residuals are reported before and after.

    Returns:
        The refined cameras, residuals before and after, and the fitted points.

    Raises:
        ValueError: If no group is seen by two cameras.
    """
    labels = sorted(cameras)
    index = {label: i for i, label in enumerate(labels)}
    groups = [g for g in groups if sum(label in index for label in g.observations) >= 2]
    if not groups:
        raise ValueError("no observed point is seen by two of the cameras")
    sigma = np.array([np.radians(priors.rotation_deg)] * 3 + [priors.centre_m] * 3 + [priors.focal])
    free = sigma > 0
    n_cam, n_free = len(labels), int(free.sum())
    X0 = triangulate(cameras, [{k: v for k, v in g.observations.items() if k in index} for g in groups])
    keep = np.isfinite(X0).all(1)
    groups = [g for g, k in zip(groups, keep) if k]
    X0 = X0[keep]
    if not groups:
        raise ValueError("no observed point could be triangulated")

    cam_i, pt_i, uv, w = [], [], [], []
    for p, g in enumerate(groups):
        for label, obs in g.observations.items():
            if label in index:
                cam_i.append(index[label])
                pt_i.append(p)
                uv.append(obs)
                w.append(g.weight)
    cam_i, pt_i = np.asarray(cam_i), np.asarray(pt_i)
    uv, w = np.asarray(uv, float), np.asarray(w, float)
    R0 = np.stack([cameras[label].R for label in labels])
    C0 = np.stack([cameras[label].centre for label in labels])
    K0 = np.stack([cameras[label].K for label in labels])
    n_obs = len(cam_i)

    def unpack(x):
        full = np.zeros((n_cam, 7))
        full[:, free] = x[:n_cam * n_free].reshape(n_cam, n_free)
        return full, x[n_cam * n_free:].reshape(-1, 3)

    def residuals(x):
        full, X = unpack(x)
        R = Rotation.from_rotvec(full[:, :3]).as_matrix() @ R0
        C = C0 + full[:, 3:6]
        K = K0.copy()
        K[:, 0, 0] *= 1 + full[:, 6]
        K[:, 1, 1] *= 1 + full[:, 6]
        Xc = np.einsum("nij,nj->ni", R[cam_i], X[pt_i] - C[cam_i])
        p = np.einsum("nij,nj->ni", K[cam_i], Xc)
        z = np.where(np.abs(p[:, 2]) < 1e-9, 1e-9, p[:, 2])
        r = (p[:, :2] / z[:, None] - uv) * w[:, None]
        # Soft-L1 on the length of each 2-D error, so that the priors below stay quadratic.
        e2 = (r ** 2).sum(1) / loss_px ** 2
        scale = np.sqrt(2 * (np.sqrt(1 + e2) - 1) / np.maximum(e2, 1e-12))
        return np.concatenate([(r * scale[:, None]).ravel(), (full[:, free] / sigma[free]).ravel()])

    # Jacobian sparsity: each observation depends on its camera's free parameters and its point.
    rows, cols = [], []
    obs_rows = np.arange(2 * n_obs)
    for k in range(n_free):
        rows.append(obs_rows)
        cols.append(np.repeat(cam_i * n_free + k, 2))
    for k in range(3):
        rows.append(obs_rows)
        cols.append(np.repeat(n_cam * n_free + 3 * pt_i + k, 2))
    rows.append(2 * n_obs + np.arange(n_cam * n_free))
    cols.append(np.arange(n_cam * n_free))
    rows, cols = np.concatenate(rows), np.concatenate(cols)
    n_params = n_cam * n_free + 3 * len(groups)
    sparsity = coo_matrix((np.ones(len(rows), int), (rows, cols)),
                          shape=(2 * n_obs + n_cam * n_free, n_params)).tocsr()
    x0 = np.concatenate([np.zeros(n_cam * n_free), X0.ravel()])
    sol = least_squares(residuals, x0, jac_sparsity=sparsity, x_scale="jac", method="trf",
                        max_nfev=max_evaluations)
    full, X = unpack(sol.x)

    changes = {}
    for i, label in enumerate(labels):
        R = Rotation.from_rotvec(full[i, :3]).as_matrix() @ R0[i]
        C = C0[i] + full[i, 3:6]
        K = K0[i].copy()
        K[0, 0] *= 1 + full[i, 6]
        K[1, 1] *= 1 + full[i, 6]
        changes[label] = CameraChange(Camera(label, R, -R @ C, K),
                                      float(np.degrees(np.linalg.norm(full[i, :3]))),
                                      full[i, 3:6].copy(), float(1 + full[i, 6]))
    refined = {label: change.camera for label, change in changes.items()}
    result = Refinement(changes, _report(cameras, groups), _report(refined, groups), X, int(sol.nfev))
    for name, check in (held_out or {}).items():
        result.held_out[name] = (_report(cameras, check), _report(refined, check))
    return result


def _report(cameras: dict[str, Camera], groups: Sequence[PointGroup]) -> list[Residuals]:
    """Held-out residuals of markers from three other cameras and of wand corners from two.

    Args:
        cameras: Cameras by label.
        groups: The observed points.

    Returns:
        Residuals of the markers, then of the wand corners.
    """
    return (held_out_residuals(cameras, [g for g in groups if g.kind != "wand"])
            + held_out_residuals(cameras, [g for g in groups if g.kind == "wand"], min_others=2))


# ---------------------------------------------------------------------------
# Session data
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CaptureCamera:
    """A camera of a capture with the rows its geometry comes from.

    Attributes:
        camera: Extrinsics of the calibration in question and the lens's undistorted matrix.
        camera_instance_id: camera_instances.id.
        intrinsics_id: intrinsics_calibrations.id of the lens calibration the capture uses.
        lens: Row of that lens calibration, for undistortion.
    """

    camera: Camera
    camera_instance_id: str
    intrinsics_id: str
    lens: dict


def calibration_lenses(conn: sqlite3.Connection, calibration_id: str) -> dict[str, str]:
    """The lens calibrations a calibration was made with, where it records them.

    A refined calibration records the lens calibration of each camera in ``extrinsic_refinements``, a wand
    result in its solve record. Other calibrations record none.

    Args:
        conn: Session database.
        calibration_id: extrinsic_calibrations.id.

    Returns:
        intrinsics_calibrations.id per camera label; empty where not recorded.
    """
    row = conn.execute("SELECT cameras_json FROM extrinsic_refinements WHERE extrinsic_calibration_id = ?",
                       (calibration_id,)).fetchone()
    if row is not None:
        return {cam["label"]: cam["lens_id"] for cam in json.loads(row[0])}
    row = conn.execute("SELECT diagnostics_json FROM wand_extrinsic_candidates WHERE extrinsic_calibration_id = ?",
                       (calibration_id,)).fetchone()
    if row is None:
        return {}
    try:
        entries = json.loads(row[0]).get("intrinsics") or []
    except (ValueError, AttributeError):
        return {}
    return {e["camera_label"]: e["intrinsics_id"] for e in entries
            if isinstance(e, dict) and e.get("camera_label") and e.get("intrinsics_id")}


def capture_cameras(
    conn: sqlite3.Connection, capture_id: str, calibration_id: str, lenses: dict[str, str] | None = None
) -> dict[str, CaptureCamera]:
    """The cameras of a capture placed by a calibration, each with the lens calibration that goes with it.

    A tracking run's pixels are undistorted with the lens calibrations the capture used when it ran, which
    the run does not record. They are taken, in this order, from *lenses*, from what the calibration
    records (:func:`calibration_lenses`), and from what the capture uses now.

    Args:
        conn: Session database.
        capture_id: captures.id.
        calibration_id: extrinsic_calibrations.id.
        lenses: intrinsics_calibrations.id per camera label, overriding the others.

    Returns:
        Camera per label; a camera without extrinsics or lens calibration is left out.
    """
    chosen = {**calibration_lenses(conn, calibration_id), **(lenses or {})}
    out = {}
    for label, camera_id, R, t, current in conn.execute(
            "SELECT ci.label, e.camera_instance_id, e.R, e.t,"
            " COALESCE(v.intrinsics_calibration_id, m.default_intrinsics_calibration_id)"
            " FROM extrinsic_entries e JOIN camera_instances ci ON ci.id = e.camera_instance_id"
            " JOIN capture_videos v ON v.camera_instance_id = e.camera_instance_id AND v.shot_id = ?"
            " LEFT JOIN camera_modes m ON m.id = v.camera_mode_id"
            " WHERE e.extrinsic_calibration_id = ? GROUP BY e.camera_instance_id",
            (capture_id, calibration_id)).fetchall():
        lens_id = chosen.get(label, current)
        lens = conn.execute("SELECT * FROM intrinsics_calibrations WHERE id = ?", (lens_id,)).fetchone()
        if lens is None:
            continue
        lens = dict(zip(lens.keys(), lens))
        R = np.frombuffer(bytes(R), "<f8").reshape(3, 3).copy()
        t = np.frombuffer(bytes(t), "<f8").reshape(3).copy()
        out[label] = CaptureCamera(Camera(label, R, t, resolve_intrinsics(lens)["K"]), camera_id, lens_id, lens)
    return out


def run_point_groups(
    conn: sqlite3.Connection,
    run_id: str,
    *,
    every: int = 24,
    min_cameras: int = 3,
    markers: Iterable[str] = (),
    weight: float = 1.0,
) -> list[PointGroup]:
    """The points a tracking run observed in several cameras.

    Only position observations the tracker used in its update (inliers) count.

    Args:
        conn: Session database.
        run_id: tracking_runs.id.
        every: Use every n-th tracker step; neighbouring steps add little but time.
        min_cameras: Least cameras that must have seen a point.
        markers: Shell-style patterns of the marker names to use; empty uses every marker.
        weight: Weight of each point in the fit.

    Returns:
        One group per step, subject and marker.

    Raises:
        ValueError: If the run does not exist.
    """
    row = conn.execute("SELECT active_camera_ids, marker_names FROM tracking_runs WHERE id = ?",
                       (run_id,)).fetchone()
    if row is None:
        raise ValueError(f"no tracking run {run_id!r}")
    labels, names = json.loads(row[0]), json.loads(row[1])
    patterns = list(markers)
    use = np.array([not patterns or any(fnmatch.fnmatchcase(n, p) for p in patterns) for n in names])
    groups = []
    for step, blob in conn.execute(
            "SELECT tracker_step, obs_blob FROM tracking_obs_results WHERE run_id = ? AND tracker_step % ? = 0"
            " ORDER BY person_id, tracker_step", (run_id, every)):
        o = np.frombuffer(bytes(blob), "<f4")
        if o.size != len(labels) * len(names) * _FIELDS:
            continue
        o = o.reshape(len(labels), len(names), _FIELDS)
        ok = (o[:, :, 5] == 1) & (o[:, :, 7] == _MODE_POSITION) & np.isfinite(o[:, :, 0]) & use[None, :]
        for m in np.flatnonzero(ok.sum(0) >= min_cameras):
            groups.append(PointGroup({labels[j]: o[j, m, :2].astype(float) for j in np.flatnonzero(ok[:, m])},
                                     "run", weight))
    return groups


def wand_point_groups(path: str, cameras: dict[str, CaptureCamera], *, weight: float = 3.0) -> list[PointGroup]:
    """Wand corners from a JSON file, undistorted with each camera's lens calibration.

    The file holds ``{"groups": [{"<camera label>": [u, v], ...}, ...]}``: one entry per corner of the
    wand at one position, raw image pixels per camera that saw it.

    Args:
        path: The JSON file.
        cameras: Cameras of the capture by label.
        weight: Weight of each corner in the fit.

    Returns:
        One group per corner seen by two of the cameras.
    """
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    groups = []
    for entry in data["groups"]:
        obs = {}
        for label, px in entry.items():
            if label in cameras:
                intr = resolve_intrinsics(cameras[label].lens)
                obs[label] = undistort_pixels(np.asarray(px, float), intr["K_orig"], intr["dist"],
                                              intr["K"], intr["fisheye"])
        if len(obs) >= 2:
            groups.append(PointGroup(obs, "wand", weight))
    return groups


@dataclass(frozen=True)
class StoredRefinement:
    """Ids written by :func:`store_refinement`.

    Attributes:
        calibration_id: extrinsic_calibrations.id of the refined set.
        lens_ids: New intrinsics_calibrations.id per camera label whose focal length changed.
    """

    calibration_id: str
    lens_ids: dict[str, str]


def store_refinement(
    session: sqlite3.Connection,
    registry: sqlite3.Connection,
    *,
    capture_id: str,
    base_calibration_id: str,
    cameras: dict[str, CaptureCamera],
    result: Refinement,
    inputs: dict,
    method: str = METHOD,
    min_focal_change: float = 1e-5,
) -> StoredRefinement:
    """Store a refinement as a new calibration, without changing any existing row.

    The new calibration gets the refined extrinsics of every camera. A camera whose focal length changed
    gets a new lens calibration in the registry (mirrored into the session): its old row with fx and fy of
    both matrices scaled, and no cached undistortion maps. The calibration is provisional when such a lens
    row was written or the base calibration was provisional, since a refined lens is not verified. The
    inputs, residuals and lens rows are recorded in ``extrinsic_refinements``. The capture is not changed:
    attach the lens rows with ``capture set-intrinsics`` and the calibration with ``extrinsics use``.

    Args:
        session: Session database.
        registry: Registry database.
        capture_id: captures.id the observations came from.
        base_calibration_id: extrinsic_calibrations.id the refinement started from.
        cameras: The capture's cameras under the base calibration, by label.
        result: The refinement.
        inputs: What the fit used (runs, options), recorded as JSON.
        method: Method name of the new calibration.
        min_focal_change: Smallest relative focal change that gets a new lens row.

    Returns:
        The new ids.
    """
    from posetrak.db.calibrations import CalibrationOrigin, CameraPosition, insert_calibration
    from posetrak.db.db import _copy_rows_if_missing, current_id, generate_id

    now = datetime.datetime.now(datetime.timezone.utc).isoformat()
    session_id, base_provisional = session.execute(
        "SELECT session_id, provisional FROM extrinsic_calibrations WHERE id = ?",
        (base_calibration_id,)).fetchone()
    columns = [r[1] for r in registry.execute("PRAGMA table_info(intrinsics_calibrations)")]
    lens_ids, lens_record = {}, {}
    for label, change in result.changes.items():
        cam = cameras[label]
        record = {"label": label, "camera_instance_id": cam.camera_instance_id, "base_lens_id": cam.intrinsics_id,
                  "focal_scale": change.focal_scale, "lens_id": cam.intrinsics_id}
        if abs(change.focal_scale - 1) >= min_focal_change:
            src = registry.execute("SELECT * FROM intrinsics_calibrations WHERE id = ?",
                                   (current_id(registry, "intrinsics_calibrations", cam.intrinsics_id),)).fetchone()
            if src is None:
                raise ValueError(f"lens calibration {cam.intrinsics_id} of {label} is not in the registry")
            row = dict(zip(columns, src))
            s = change.focal_scale
            K_orig = resolve_intrinsics(row)["K_orig"]
            K_orig[0, 0] *= s
            K_orig[1, 1] *= s
            row.update(id=generate_id(), calibrated_at=now, calibration_tool=method,
                       fx=row["fx"] * s, fy=row["fy"] * s, matrix_original=K_orig.astype("<f8").tobytes(),
                       undistort_mapx=None, undistort_mapy=None, rms_error=None,
                       notes=f"{cam.intrinsics_id} with focal length x{s:.5f}, refined from the observations "
                             f"of capture {capture_id}")
            with registry:
                registry.execute(f"INSERT INTO intrinsics_calibrations ({','.join(columns)})"
                                 f" VALUES ({','.join('?' * len(columns))})", [row[c] for c in columns])
            _copy_rows_if_missing(registry, session, "intrinsics_calibrations", [row["id"]])
            lens_ids[label] = row["id"]
            record["lens_id"] = row["id"]
        lens_record[label] = record
    provisional = bool(lens_ids) or bool(base_provisional)
    fit_px = {r.label: r.rms_px for r in result.after if r.kind == "run"}
    with session:
        calibration_id = insert_calibration(
            session, session_id=session_id, method=method, calibrated_at=now,
            positions=[CameraPosition(cameras[label].camera_instance_id,
                                      np.asarray(change.camera.R, "<f8").tobytes(),
                                      np.asarray(change.camera.t, "<f8").reshape(3).tobytes(),
                                      fit_px.get(label))
                       for label, change in result.changes.items()],
            origin=CalibrationOrigin(capture_id=capture_id, provisional=provisional))
        session.execute(
            "INSERT INTO extrinsic_refinements (extrinsic_calibration_id, base_calibration_id, inputs_json,"
            " cameras_json, residuals_json) VALUES (?,?,?,?,?)",
            (calibration_id, base_calibration_id, json.dumps(inputs, sort_keys=True),
             json.dumps([dict(rec, rotation_deg=result.changes[label].rotation_deg,
                              centre_shift_m=result.changes[label].centre_shift_m.tolist())
                         for label, rec in lens_record.items()], sort_keys=True),
             json.dumps(residual_record(result), sort_keys=True)))
    return StoredRefinement(calibration_id, lens_ids)


def residual_record(result: Refinement) -> dict:
    """Residuals of a refinement as a JSON-ready dict: fitted points and each held-out set, before and after."""
    out = {"fit": {"before": [r.as_dict() for r in result.before], "after": [r.as_dict() for r in result.after]}}
    for name, (before, after) in result.held_out.items():
        out[name] = {"before": [r.as_dict() for r in before], "after": [r.as_dict() for r in after]}
    return out
