# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Service for solving and qualifying marker-wand extrinsics candidates."""

from __future__ import annotations

from dataclasses import dataclass
from collections import Counter
import json
import os
from pathlib import Path
import sqlite3
import threading
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
from typing import Mapping, Sequence

from math import isfinite
from types import SimpleNamespace

import cv2
import numpy as np
import yaml

from app.setup.extrinsics_solver import (
    CamCalibState,
    _undistort_pts,
    init_poses_pnp,
    run_calibration,
    triangulate_dlt,
)
from posetrak.calibration.marker_domain import ControlPoint, MarkerGroup, ObsPoint
from posetrak.calibration.wand_ground_frame import (
    DEFAULT_MINIMUM_CAMERAS as DEFAULT_GROUND_MINIMUM_CAMERAS,
    DEFAULT_MINIMUM_HOLD_S as DEFAULT_GROUND_MINIMUM_HOLD_S,
    DEFAULT_MAX_BODY_FIT_RMS_M,
    GROUND_FRAME_SCHEMA,
    GroundFrameRefusal,
    build_ground_stop_proposals,
    camera_ground_diagnostics,
    check_poses_above_floor,
    choose_ground_stop,
    compose_camera_poses,
    compute_ground_from_gauge,
    evaluate_floor_selection,
    fit_body_pose,
    validate_ground_reference,
)

# A resting wand's detected corners repeat within about 2 px at 3840x2160; a wand
# being settled moves them by 10 px and more.
STILL_CORNER_RADIUS_PX = 3.0
STILL_CORNER_MINIMUM_FRAMES = 3

# A stationary period is a placement of the wand that can be chosen as a floor
# stop. Shorter holds are mostly pauses of a hand-held wand. Intervals overlapping
# in time are one placement unless the triangulated wand moves further than this
# between them, which a slow creep does.
PERIOD_MINIMUM_HOLD_S = 2.0
PERIOD_MINIMUM_CAMERAS = 2
PERIOD_MAXIMUM_MOVE_M = 0.03


class WandCalibrationRefusal(ValueError):
    """Raised when observations cannot produce an admissible wand candidate."""

    def __init__(self, message, *, eligible_poses=(), exclusions=None):
        super().__init__(message)
        self.eligible_poses = tuple(eligible_poses)
        self.exclusions = dict(exclusions or {})


class WandAnalysisCancelled(RuntimeError):
    """A cooperative stop request interrupted a video analysis stage."""


@dataclass(frozen=True, slots=True)
class WandCameraInput:
    label: str
    camera_instance_id: str
    K: np.ndarray
    K_orig: np.ndarray
    distortion: np.ndarray
    intrinsics_id: str
    provisional: bool = False
    fisheye: bool = False


@dataclass(frozen=True, slots=True)
class WandPoseInput:
    """One selected stationary instant; observations map marker ID to 4 image corners."""

    pose_id: int
    time_s: float
    observations: Mapping[str, Mapping[str, np.ndarray]]
    frame_ordinals: Mapping[str, int]
    support_kinds: Mapping[str, str]


@dataclass(frozen=True, slots=True)
class WandSolve:
    calibration: object
    diagnostics: dict
    provisional: bool


@dataclass(frozen=True, slots=True)
class WandCaptureAnalysis:
    selected: WandSolve
    one_frame: WandSolve
    averaged: WandSolve
    diagnostics: dict
    cameras: tuple[WandCameraInput, ...]
    camera_instance_ids: dict[str, str]
    marker_body_id: str
    capture_id: str
    sync_config_id: str
    candidate_calibration: object | None = None
    start_s: float | None = None
    end_s: float | None = None


# Limits of a result called good, for the wand positions the solve did not use (95th percentile). They
# separate solves whose cameras agree from those with a camera or wand position that is off; they are
# measures of self-consistency, not of accuracy.
GOOD_HELD_OUT_PX = 5.0
GOOD_WAND_SHAPE_M = 0.010


def quality_text(solver: dict) -> tuple[bool, str]:
    """How well a solve agrees with the wand positions it did not use, and what to do when it does not.

    Args:
        solver: ``WandSolve.diagnostics``.

    Returns:
        Whether it is good, and one line for a person.
    """
    held_out = (solver.get("splits") or [{}])[0].get("held_out", {})
    pixels = {label: m.get("p95") for label, m in held_out.get("reprojection_px", {}).items()}
    shape = held_out.get("rigid_shape_rms_m", {}).get("p95")
    unknown = sorted(label for label, p95 in pixels.items() if p95 is None)
    if not pixels or unknown or shape is None:
        return False, (f"Quality unknown: too few wand positions to check {', '.join(unknown) or 'the cameras'}. "
                       "Record more places where the wand is held still in view of all cameras.")
    worst = max(pixels, key=pixels.get)
    numbers = f"largest error {pixels[worst]:.1f} px ({worst}), wand shape {shape * 1000:.1f} mm"
    bad = sorted(label for label, p95 in pixels.items() if p95 > GOOD_HELD_OUT_PX)
    if not bad and shape <= GOOD_WAND_SHAPE_M:
        return True, f"Good: {numbers}."
    if len(bad) == 1 and len(pixels) > 3:
        what = (f"Exclude the wand positions with the largest error, or untick {worst}; if it stays, check that "
                f"{worst} did not move and has the right lens calibration.")
    else:
        what = ("Check that the chosen wand is the one in the videos, then exclude the wand positions with the "
                "largest error. If that does not help, record again and hold the wand still for two seconds "
                "at each place.")
    return False, f"Not good enough: {numbers}. {what}"


def _matrix(value, shape, name):
    array = np.asarray(value, dtype=np.float64)
    if array.shape != shape or not np.isfinite(array).all():
        raise WandCalibrationRefusal(f"invalid {name} shape or values")
    return array


def _camera_graph(poses: Sequence[WandPoseInput], camera_labels: Sequence[str]):
    adjacency = {camera: set() for camera in camera_labels}
    counts = {camera: 0 for camera in camera_labels}
    for pose in poses:
        visible = [camera for camera in camera_labels if camera in pose.observations]
        if len(visible) >= 3:
            for camera in visible:
                counts[camera] += 1
            for a, b in combinations(visible, 2):
                adjacency[a].add(b)
                adjacency[b].add(a)
    reached = set()
    if camera_labels:
        stack = [camera_labels[0]]
        while stack:
            current = stack.pop()
            if current in reached:
                continue
            reached.add(current)
            stack.extend(adjacency[current] - reached)
    return adjacency, counts, reached


def _split(poses):
    primary = [p for i, p in enumerate(poses) if i % 4 != 3]
    held = [p for i, p in enumerate(poses) if i % 4 == 3]
    alternate_train = [p for i, p in enumerate(poses) if i % 4 != 1]
    alternate_held = [p for i, p in enumerate(poses) if i % 4 == 1]
    half_train = primary[::2]
    return (("primary", primary, held), ("alternate", alternate_train, alternate_held),
            ("half", half_train, held))


def _rigid_fit(points, body):
    """Fit the wand body to measured corner positions.

    Args:
        points: Measured position per ``(marker_id, corner)`` key.
        body: Body-frame corners per marker ID, ``(4, 3)`` each.

    Returns:
        ``(rotation, translation, rms)`` mapping body to measured frame as
        ``rotation @ x + translation``, or ``None`` for fewer than three points.
    """
    keys = sorted(points)
    if len(keys) < 3:
        return None
    source = np.asarray([body[marker][corner] for marker, corner in keys])
    target = np.asarray([points[key] for key in keys])
    a, b = source.mean(axis=0), target.mean(axis=0)
    u, _, vt = np.linalg.svd((source - a).T @ (target - b))
    correction = np.eye(3)
    correction[-1, -1] = np.linalg.det(vt.T @ u.T)
    rotation = vt.T @ correction @ u.T
    residuals = (source - a) @ rotation.T - (target - b)
    rms = float(np.sqrt(np.mean(np.sum(residuals * residuals, axis=1))))
    return rotation, b - rotation @ a, rms


def _rigid_rms(points, body):
    fit = _rigid_fit(points, body)
    return None if fit is None else fit[2]


def _held_out_metrics(poses, states, body):
    by_id = {state.video_id: state for state in states}
    errors = {camera: [] for camera in by_id}
    rigid = []
    per_pose = []
    for pose in poses:
        points = {}
        pose_errors = {camera: [] for camera in by_id}
        worst_by_camera = {camera: [] for camera in by_id}
        for marker_id, corners in body.items():
            for corner in range(4):
                obs = {}
                for camera, markers in pose.observations.items():
                    pixels = markers.get(marker_id)
                    if pixels is None:
                        continue
                    state = by_id[camera]
                    obs[camera] = _undistort_pts(
                        np.asarray(pixels[corner:corner + 1], dtype=np.float32), state
                    )[0]
                if len(obs) < 2:
                    continue
                point = triangulate_dlt(obs, by_id)
                if point is None:
                    continue
                if any((by_id[camera].R @ point + by_id[camera].t.reshape(3))[2] <= 0 for camera in obs):
                    continue
                points[(marker_id, corner)] = point
                for camera in obs:
                    state = by_id[camera]
                    rvec = cv2.Rodrigues(state.R)[0]
                    if state.fisheye:
                        normalized = (state.R @ point.reshape(3) + state.t.reshape(3))
                        normalized = normalized[:2] / normalized[2]
                        projected = cv2.fisheye.distortPoints(
                            normalized.reshape(1, 1, 2), state.K_orig, state.dist
                        ).reshape(2)
                    else:
                        projected = cv2.projectPoints(
                            point.reshape(1, 3), rvec, state.t,
                            state.K_orig, state.dist,
                        )[0].reshape(2)
                    error = float(np.linalg.norm(projected - pose.observations[camera][marker_id][corner]))
                    errors[camera].append(error)
                    pose_errors[camera].append(error)
                    worst_by_camera[camera].append({"marker_id": marker_id, "corner": corner,
                                                    "error_px": error})
        shape_error = _rigid_rms(points, body)
        if shape_error is not None:
            rigid.append(shape_error)
        camera_errors = {}
        for camera, values in pose_errors.items():
            camera_errors[camera] = {
                "n": len(values),
                "rms_px": float(np.sqrt(np.mean(np.square(values)))) if values else None,
                "p95_px": float(np.quantile(values, 0.95)) if values else None,
                "maximum_px": float(max(values)) if values else None,
                "worst_corners": sorted(worst_by_camera[camera], key=lambda row: row["error_px"],
                                         reverse=True)[:4],
            }
        per_pose.append({
            "pose_id": pose.pose_id,
            "support_kinds": dict(pose.support_kinds),
            "marker_counts_by_camera": {
                camera: len(markers) for camera, markers in pose.observations.items()
            },
            "corner_errors_by_camera": camera_errors,
            "rigid_shape_rms_m": shape_error,
        })
    summarize = lambda values: {
        "n": len(values), "median": float(np.median(values)) if values else None,
        "p95": float(np.quantile(values, 0.95)) if values else None,
        "maximum": float(max(values)) if values else None,
    }
    return {"reprojection_px": {camera: summarize(values) for camera, values in errors.items()},
            "rigid_shape_rms_m": summarize(rigid), "per_pose": per_pose}


def _spread(points):
    """Test whether 3-D points are spread enough off a plane for a unique PnP.

    Args:
        points: ``(N, 3)`` positions in metres.

    Returns:
        ``(conditioned, third_axis_ratio)``: the ratio of the smallest to the
        largest singular value of the centred points, and whether the smallest is
        at least 0.01 and the ratio at least 0.02.
    """
    singular = np.linalg.svd(points - points.mean(axis=0), compute_uv=False)
    ratio = float(singular[-1] / singular[0]) if singular[0] > 0 else 0.0
    return bool(singular[-1] >= 0.01 and ratio >= 0.02), ratio


def _anchor_pose(train, camera_labels, body):
    """Choose the fixed stop that gives the most cameras non-planar known corners.

    Args:
        train: Fit stops.
        camera_labels: Cameras of the solve.
        body: Body-frame corners per marker ID.

    Returns:
        ``(pose, geometry)``: the chosen stop and, per camera, its marker count,
        third-axis ratio and whether the stop conditions that camera's PnP
        (``conditioned``). A camera the stop does not condition is initialised
        from several stops by ``_multi_stop_pose``.

    Raises:
        WandCalibrationRefusal: There are no fit stops.
    """
    scored = []
    for pose in train:
        per_camera = {}
        for camera in camera_labels:
            marker_ids = sorted(set(body) & set(pose.observations.get(camera, {})))
            if len(marker_ids) < 2:
                per_camera[camera] = (False, 0.0, len(marker_ids))
                continue
            corners = np.concatenate([body[marker] for marker in marker_ids], axis=0)
            conditioned, ratio = _spread(corners)
            per_camera[camera] = (conditioned, ratio, len(marker_ids))
        conditioned_count = sum(value[0] for value in per_camera.values())
        quality = min((value[1] for value in per_camera.values()), default=0.0)
        detections = sum(value[2] for value in per_camera.values())
        scored.append(((conditioned_count, quality, detections, -pose.pose_id), pose, per_camera))
    if not scored:
        raise WandCalibrationRefusal("no fit pose is available for a fixed geometric anchor")
    _, pose, quality = max(scored, key=lambda row: row[0])
    return pose, {camera: {"marker_count": value[2], "third_axis_ratio": value[1],
                           "conditioned": value[0]}
                  for camera, value in quality.items()}


# A camera initialised from several stops needs at least two marker views' worth
# of corners in the union.
MULTI_STOP_MINIMUM_CORNERS = 8


def _multi_stop_pose(state, train, anchored, body):
    """Initialise a camera's pose from its view of the wand over several stops.

    The anchored cameras triangulate the wand's corners at each fit stop; the
    body fitted to them places the corners this camera sees in the world frame.
    The union over stops is non-planar once the wand has moved, even when the
    camera sees only coplanar markers at every stop, so one PnP on it is unique.

    Args:
        state: The camera to initialise; ``R`` and ``t`` are set on success.
        train: Fit stops.
        anchored: Cameras whose poses are already set (others are ignored).
        body: Body-frame corners per marker ID.

    Returns:
        Diagnostics: stops and corners used, third-axis ratio, PnP inliers.

    Raises:
        WandCalibrationRefusal: The union is too small or still planar, or PnP fails.
    """
    solved = {s.video_id: s for s in anchored if s.R is not None}
    world, image, stops = [], [], 0
    for pose in train:
        seen = {m: px for m, px in pose.observations.get(state.video_id, {}).items() if m in body}
        if not seen:
            continue
        points = {}
        for marker_id in body:
            views = {c: _undistort_pts(np.asarray(pose.observations[c][marker_id], np.float32), solved[c])
                     for c in solved if marker_id in pose.observations.get(c, {})}
            if len(views) < 2:
                continue
            for corner in range(4):
                point = triangulate_dlt({c: u[corner] for c, u in views.items()}, solved)
                if point is not None:
                    points[(marker_id, corner)] = point
        fit = _rigid_fit(points, body) if len(points) >= 4 else None
        if fit is None:
            continue
        rotation, translation, _ = fit
        stops += 1
        for marker_id, pixels in seen.items():
            world.append(body[marker_id] @ rotation.T + translation)
            image.append(_undistort_pts(np.asarray(pixels, np.float32), state))
    corners = sum(len(w) for w in world)
    conditioned, ratio = _spread(np.concatenate(world)) if world else (False, 0.0)
    if corners < MULTI_STOP_MINIMUM_CORNERS or not conditioned:
        raise WandCalibrationRefusal(
            f"camera {state.label} sees no non-planar known marker corners at any fit stop, "
            f"and its view over {stops} triangulated stops ({corners} corners, third-axis "
            f"ratio {ratio:.3f}) is still too small or planar for PnP"
        )
    world_points = np.concatenate(world)
    image_points = np.concatenate(image).astype(np.float64)
    ok, rvec, tvec, inliers = cv2.solvePnPRansac(world_points, image_points, state.K, None,
                                                 iterationsCount=1000, reprojectionError=8.0)
    if not ok or inliers is None or len(inliers) < MULTI_STOP_MINIMUM_CORNERS:
        raise WandCalibrationRefusal(f"multi-stop PnP failed for camera {state.label}")
    state.R = cv2.Rodrigues(rvec)[0]
    state.t = tvec.reshape(3, 1)
    return {"initialisation": "multi_stop", "stops": stops, "corners": corners,
            "union_third_axis_ratio": ratio, "pnp_inliers": int(len(inliers))}


def _pose_marker_groups(train, body, body_dictionaries, anchor):
    """Build independent free-point groups for each physical marker at each stop."""
    groups = []
    for pose in train:
        if pose.pose_id == anchor.pose_id:
            continue
        for marker_id in body:
            group = MarkerGroup(f"pose{pose.pose_id}_{marker_id}", size=None,
                                dictionary=body_dictionaries.get(marker_id, "DICT_4X4_50"))
            for camera, markers in pose.observations.items():
                if marker_id not in markers:
                    continue
                group.obs[camera] = {
                    corner: ObsPoint(pose.frame_ordinals[camera], float(x), float(y))
                    for corner, (x, y) in enumerate(markers[marker_id])
                }
            if group.obs:
                groups.append(group)
    return groups


def _solve_split(name, train, held, cameras, body, body_dictionaries, gauge, cancel_event=None):
    if len(train) < 4 or not held:
        raise WandCalibrationRefusal(f"{name} split needs at least four fit and one held-out pose")
    gauge_camera = gauge["camera"]
    ordered = [cameras[gauge_camera], *(c for label, c in cameras.items() if label != gauge_camera)]
    states = [CamCalibState(c.label, c.label, np.asarray(c.K), np.asarray(c.K_orig),
                            np.asarray(c.distortion), c.fisheye, calib_id=c.intrinsics_id)
              for c in ordered]
    anchor, anchor_geometry = _anchor_pose(train, list(cameras), body)
    unanchored = [camera for camera, row in anchor_geometry.items() if not row["conditioned"]]
    fixed = {}
    # Keep the characterized body above the solver's implicit ground plane. The
    # generic calibration solver has a floor-side preference during PnP/BA;
    # this arbitrary translation is removed when the solution is canonicalized
    # into the selected camera-origin gauge below.
    gauge_translation = np.asarray(gauge.get("world_offset_m", [0.0, 0.0, 10.0]), dtype=np.float64)
    for camera, markers in anchor.observations.items():
        for marker_id, pixels in markers.items():
            for corner, (x, y) in enumerate(pixels):
                key = (marker_id, corner)
                cp = fixed.setdefault(key, ControlPoint(
                    f"wand_anchor_{marker_id}_{corner}",
                    world_xyz=np.asarray(body[marker_id][corner]) + gauge_translation,
                ))
                cp.obs[camera] = ObsPoint(anchor.frame_ordinals[camera], float(x), float(y))
    # MarkerGroup corners become free ControlPoints keyed by name in bundle
    # adjustment. Each stop needs distinct point names: the wand moves between
    # stops, so reusing a marker ID would collapse multiple 3D positions.
    groups = _pose_marker_groups(train, body, body_dictionaries, anchor)
    if unanchored:
        cv2.setRNGSeed(0)
        by_label = {state.label: state for state in states}
        anchored = [by_label[camera] for camera in cameras if camera not in unanchored]
        init_poses_pnp(anchored, list(fixed.values()))
        for camera in unanchored:
            anchor_geometry[camera].update(_multi_stop_pose(by_label[camera], train, anchored, body))
    # Match the deterministic calibration path used by the validated prototype.
    cv2.setRNGSeed(0)
    result = run_calibration(states, control_points=list(fixed.values()), marker_groups=groups,
                             cp_only=True, cancel_event=cancel_event,
                             preinitialised_cameras=set(unanchored))
    if result.unsolved:
        raise WandCalibrationRefusal(f"solver left cameras unsolved: {', '.join(result.unsolved)}")
    if any(state.R is None or state.t is None for state in states):
        raise WandCalibrationRefusal("solver returned a camera without a pose")
    root = states[0]
    root_rotation, root_translation = root.R.copy(), root.t.reshape(3).copy()
    for state in states:
        state.R = state.R @ root_rotation.T
        state.t = (state.t.reshape(3) - state.R @ root_translation).reshape(3, 1)
    camera_centres = {state.label: (-state.R.T @ state.t.reshape(3)).tolist() for state in states}
    baselines = {f"{a}/{b}": float(np.linalg.norm(np.asarray(camera_centres[a]) - camera_centres[b]))
                 for a, b in combinations(cameras, 2)}
    fit_metrics = _held_out_metrics(train, states, body)
    held_metrics = _held_out_metrics(held, states, body)
    return {"name": name, "training_pose_ids": [p.pose_id for p in train],
            "held_out_pose_ids": [p.pose_id for p in held], "anchor_pose_id": anchor.pose_id,
            "anchor_geometry_by_camera": anchor_geometry,
            "fixed_anchor_corners": len(fixed), "free_marker_groups": len(groups),
            "camera_centres": camera_centres, "baselines_m": baselines,
            "fit_observation_diagnostics": fit_metrics["per_pose"],
            "held_out": held_metrics, "calibration": result}


def solve_wand_observations(
    cameras: Sequence[WandCameraInput],
    body_corners: Mapping[str, np.ndarray],
    poses: Sequence[WandPoseInput],
    *,
    gauge: dict | None = None,
    tape_baselines_m: Mapping[str, float] | None = None,
    minimum_poses: int = 10,
    body_dictionaries: Mapping[str, str] | None = None,
    cancel_event=None,
) -> WandSolve:
    """Solve a held-out-checked candidate from exact-identity stationary observations.

    This is the image-independent calibration service boundary. Video scanning,
    time-map selection and native PTS verification belong to the caller and must
    supply the corresponding frame ordinals on every pose.
    """
    if len(cameras) < 3:
        raise WandCalibrationRefusal("at least three cameras are required")
    labels = [camera.label for camera in cameras]
    if len(set(labels)) != len(labels):
        raise WandCalibrationRefusal("camera labels must be unique")
    gauge = dict(gauge or {"kind": "camera-origin", "camera": labels[0]})
    if gauge.get("kind") != "camera-origin" or gauge.get("camera") not in labels:
        raise WandCalibrationRefusal("unsupported gauge; this service currently supports camera-origin")
    body = {str(marker): _matrix(corners, (4, 3), f"body marker {marker}")
            for marker, corners in body_corners.items()}
    if len(body) < 2:
        raise WandCalibrationRefusal("wand body must contain at least two marker squares")
    body_points = np.concatenate(tuple(body.values()), axis=0)
    body_spread = np.linalg.svd(body_points - body_points.mean(axis=0), compute_uv=False)
    if body_spread[-1] < 0.01 or body_spread[-1] / body_spread[0] < 0.02:
        raise WandCalibrationRefusal(
            "marker-body geometry is nearly planar; use markers with shared 3-D spread"
        )
    normalized = []
    for pose in poses:
        obs = {}
        for camera, marker_map in pose.observations.items():
            if camera not in labels:
                raise WandCalibrationRefusal(f"pose {pose.pose_id} names unknown camera {camera!r}")
            selected = {}
            for marker, pixels in marker_map.items():
                if marker in body:
                    selected[str(marker)] = _matrix(pixels, (4, 2), f"pose {pose.pose_id} marker {marker}")
            if selected:
                obs[camera] = selected
        if len(obs) < 3:
            raise WandCalibrationRefusal(f"pose {pose.pose_id} has fewer than three contributing cameras")
        if any(camera not in pose.frame_ordinals or camera not in pose.support_kinds for camera in obs):
            raise WandCalibrationRefusal(f"pose {pose.pose_id} lacks frame/support identity for an observation")
        normalized.append(WandPoseInput(pose.pose_id, pose.time_s, obs, pose.frame_ordinals, pose.support_kinds))
    normalized.sort(key=lambda p: (p.time_s, p.pose_id))
    if len(normalized) < max(minimum_poses, 10):
        raise WandCalibrationRefusal(
            f"only {len(normalized)} usable poses; need at least {max(minimum_poses, 10)} "
            "to keep four fit stops in the half-train check"
        )

    splits = _split(normalized)
    fit_poses = splits[0][1]
    _, fit_counts, connected = _camera_graph(fit_poses, labels)
    if connected != set(labels):
        missing = sorted(set(labels) - connected)
        raise WandCalibrationRefusal(f"camera overlap graph is disconnected: {', '.join(missing)}")
    if any(count < 3 for count in fit_counts.values()):
        raise WandCalibrationRefusal("each camera needs at least three fit poses")

    # Reject weak image-space geometry before bundle adjustment. Each camera must
    # observe at least two target markers with centers spanning both image axes.
    for camera in labels:
        centres = [pixels.mean(axis=0) for pose in fit_poses
                   for marker_map in [pose.observations.get(camera, {})]
                   for pixels in marker_map.values()]
        if len(centres) < 6 or np.ptp(np.asarray(centres), axis=0).min() < 2.0:
            raise WandCalibrationRefusal(f"camera {camera} lacks image-space position/orientation variation")
    for name, train, held in splits:
        if len(train) < 4 or not held:
            raise WandCalibrationRefusal(f"not enough poses for {name} fit/hold-out")

    solves = []
    for name, train, held in splits:
        solves.append(_solve_split(name, train, held, {c.label: c for c in cameras}, body,
                                   body_dictionaries or {}, gauge, cancel_event=cancel_event))
    primary = solves[0]
    baselines = primary["baselines_m"]
    tape = {}
    for requested_pair, value in (tape_baselines_m or {}).items():
        requested_labels = tuple(sorted(requested_pair.split("/")))
        matching_pair = next((pair for pair in baselines
                              if tuple(sorted(pair.split("/"))) == requested_labels), None)
        if matching_pair is not None and value > 0:
            tape[matching_pair] = {
                "estimated_m": baselines[matching_pair], "tape_m": value,
                "difference_m": baselines[matching_pair] - value,
                "difference_percent": 100.0 * (baselines[matching_pair] - value) / value,
            }
    support_mix = {}
    for pose in normalized:
        for support in pose.support_kinds.values():
            support_mix[support] = support_mix.get(support, 0) + 1
    diagnostics = {
        "gauge": gauge,
        "camera_labels": labels,
        "pose_count": len(normalized),
        "camera_pose_counts": fit_counts,
        "support_mix": dict(sorted(support_mix.items())),
        "stops": [{"pose_id": p.pose_id, "time_s": p.time_s,
                   "cameras": sorted(p.observations),
                   "support_mix": dict(sorted((kind, sum(v == kind for v in p.support_kinds.values()))
                                               for kind in set(p.support_kinds.values())))}
                  for p in normalized],
        "splits": [{k: v for k, v in solve.items() if k != "calibration"}
                   for solve in solves],
        "tape_comparison": tape,
        "provisional": any(camera.provisional for camera in cameras),
        "fit_geometry_proxy": "connected shared-camera graph, >=3 fit poses/camera, >=6 target detections/camera spanning both image axes",
    }
    return WandSolve(primary["calibration"], diagnostics, diagnostics["provisional"])


def _validate_solve_range(start_s, end_s):
    if start_s is None and end_s is None:
        return
    if (start_s is None or end_s is None or not isfinite(start_s)
            or not isfinite(end_s) or start_s >= end_s):
        raise WandCalibrationRefusal("wand solve range requires finite shared times with start before end")


def _scan_ranges(clock, rows, start_s, end_s):
    from posetrak.sync.values import SupportKind

    bounds = {}
    spans = {}
    for label, row in rows.items():
        video_id = row["video_id"]
        if video_id not in clock.videos:
            raise WandCalibrationRefusal(f"pinned clock has no native ledger for camera {label}")
        first, end = int(row["first_video_frame"]), int(row["last_video_frame"]) + 1
        if start_s is None:
            spans[label] = [(first, end)]
            continue
        times = []
        selected = []
        qualified = False
        end = min(end, len(clock.videos[video_id].ledger.frames))
        for ordinal in range(first, end):
            estimate = clock.time_for_frame(clock.address(video_id, ordinal))
            if not estimate.usable or estimate.time_s is None:
                continue
            time_s = estimate.time_s
            times.append(time_s)
            if start_s <= time_s < end_s:
                if selected and selected[-1][1] == ordinal:
                    selected[-1] = (selected[-1][0], ordinal + 1)
                else:
                    selected.append((ordinal, ordinal + 1))
                qualified |= estimate.support_kind in (SupportKind.OBSERVED, SupportKind.PREDICTED)
        fps = float(row["actual_fps"] or row["nominal_fps"] or 0)
        if times and fps > 0:
            bounds[label] = (min(times), max(times) + 1 / fps)
        spans[label] = selected if qualified else []
    if start_s is not None:
        if (not bounds or start_s < min(x[0] for x in bounds.values()) - 1e-9
                or end_s > max(x[1] for x in bounds.values()) + 1e-9):
            raise WandCalibrationRefusal("wand solve range is outside the take")
        for label, ranges in spans.items():
            if not ranges:
                raise WandCalibrationRefusal(f"wand solve range has no qualified frames for {label}")
    return spans


def _scan_selected_runs(scan, path, detector, ranges, workers, progress):
    return [
        run
        for lo, hi in ranges
        for run in scan(path, lambda: detector, lo, hi, sample_stride=6,
                        max_centroid_move_px=6.0, min_run_samples=3,
                        progress=progress, workers=max(1, min(4, workers)))
    ]


def analyze_wand_capture(
    session: sqlite3.Connection,
    registry: sqlite3.Connection,
    *,
    capture_id: str,
    sync_config_id: str,
    marker_body_definition_id: str,
    camera_labels: Sequence[str] | None = None,
    tape_baselines_m: Mapping[str, float] | None = None,
    workers: int = 4,
    provisional_guard_s: float = 0.015,
    minimum_poses: int = 10,
    ground_stop: str | None = None,
    ground_minimum_hold_s: float = DEFAULT_GROUND_MINIMUM_HOLD_S,
    ground_minimum_cameras: int = DEFAULT_GROUND_MINIMUM_CAMERAS,
    excluded_stops: Mapping[int, str] | None = None,
    start_s: float | None = None,
    end_s: float | None = None,
    cancel_event=None,
    progress=lambda _message: None,
    scan_cache: dict | None = None,
) -> WandCaptureAnalysis:
    """Select, decode and solve stationary wand stops from a pinned typed clock.

    Video access is read-only. Every selected image is matched by exact native PTS
    to its immutable time-map ledger entry before its marker detections are used.

    *scan_cache* keeps the scan of each video between calls. Reading the videos takes nearly all
    the time, and confirming a floor stop or excluding a stop does not change what is read.
    """
    import av

    _validate_solve_range(start_s, end_s)
    operator_exclusions = {}
    for index, reason in (excluded_stops or {}).items():
        try:
            index = int(index)
        except (TypeError, ValueError) as exc:
            raise ValueError("excluded stop indices must be integers") from exc
        reason = str(reason).strip()
        if index < 1 or not reason:
            raise ValueError("each excluded stop needs a positive index and a reason")
        operator_exclusions[index] = reason

    def report(message):
        progress(message)
        if cancel_event is not None and cancel_event.is_set():
            raise WandAnalysisCancelled("Wand analysis was cancelled.")

    report("Preparing wand analysis")

    from app.setup.box_video import _load_intrinsics, scan_stationary_runs
    from app.setup.fiducial_markers import MarkerRigDetector, load_marker_body_yaml
    from app.setup.wand_extrinsics import (
        CameraRunBinding,
        ClockGuard,
        select_stationary_stop_intersections,
    )
    from posetrak.db.db import check_video_calibration_orientation, resolve_path
    from posetrak.db.sync_repository import SyncConfigRepository
    from posetrak.analysis.native_video import UnsupportedOrientation, frame_rotation, rotate

    policy = SyncConfigRepository(session).load_policy(sync_config_id)
    if policy.capture_id != capture_id:
        raise WandCalibrationRefusal("selected sync configuration belongs to a different capture")
    clock = policy.clock()

    old_factory = session.row_factory
    session.row_factory = sqlite3.Row
    try:
        body_row = session.execute(
            "SELECT yaml_content FROM marker_body_definitions WHERE id=?",
            (marker_body_definition_id,),
        ).fetchone()
        if body_row is None:
            raise WandCalibrationRefusal("unknown marker body definition")
        body_yaml = body_row["yaml_content"]
        body_payload = yaml.safe_load(body_yaml) or {}
        target = load_marker_body_yaml(body_yaml, rig_id=marker_body_definition_id)
        rows = session.execute(
            "SELECT cv.id AS video_id,cv.camera_instance_id,ci.label,cv.file_path,"
            "cv.first_video_frame,cv.last_video_frame,cv.actual_fps,cv.camera_mode_id,"
            "cv.intrinsics_calibration_id,cm.nominal_fps,cm.default_intrinsics_calibration_id "
            "FROM capture_videos cv JOIN camera_instances ci ON ci.id=cv.camera_instance_id "
            "LEFT JOIN camera_modes cm ON cm.id=cv.camera_mode_id "
            "WHERE cv.shot_id=? ORDER BY ci.label", (capture_id,),
        ).fetchall()
    finally:
        session.row_factory = old_factory
    if not rows:
        raise WandCalibrationRefusal("capture has no videos")
    by_label = {}
    for row in rows:
        if row["label"] in by_label:
            raise WandCalibrationRefusal(
                f"capture has multiple video chapters for camera {row['label']!r}; use one chapter per camera"
            )
        by_label[row["label"]] = row
    labels = tuple(camera_labels or sorted(by_label))
    missing = sorted(set(labels) - set(by_label))
    if missing:
        raise WandCalibrationRefusal(f"capture has no requested camera videos: {', '.join(missing)}")
    if len(labels) < 3:
        raise WandCalibrationRefusal("at least three camera videos are required")

    scan_ranges = _scan_ranges(clock, {label: by_label[label] for label in labels}, start_s, end_s)
    cameras = []
    video_paths = {}
    periods = {}
    body_corners = {marker: np.asarray(corners, dtype=np.float64)
                    for marker, corners in target.marker_corners.items()}
    detectors = {}
    for label in labels:
        row = by_label[label]
        video_id = row["video_id"]
        if video_id not in clock.videos:
            raise WandCalibrationRefusal(f"pinned clock has no native ledger for camera {label}")
        intrinsics_id = row["intrinsics_calibration_id"] or row["default_intrinsics_calibration_id"]
        if not intrinsics_id:
            raise WandCalibrationRefusal(f"camera {label} has no intrinsics calibration for this mode")
        intrinsics = _load_intrinsics(session, intrinsics_id)
        if intrinsics["fisheye"]:
            raise WandCalibrationRefusal(
                f"camera {label} uses fisheye intrinsics; wand extrinsics currently requires pinhole distortion"
            )
        camera = WandCameraInput(label, row["camera_instance_id"], intrinsics["K"],
            intrinsics["K_orig"], intrinsics["dist"], intrinsics_id,
            provisional=True, fisheye=False)
        cameras.append(camera)
        path = resolve_path(row["file_path"], registry)
        if not path.is_file():
            raise WandCalibrationRefusal(f"video file is missing for {label}: {path}")
        video_paths[label] = path
        try:
            note = check_video_calibration_orientation(session, video_id, path)
        except UnsupportedOrientation as exc:
            raise WandCalibrationRefusal(f"camera {label}: {exc}") from exc
        if note:
            report(f"{label}: {note}")
        detector = MarkerRigDetector(target, min_marker_perimeter_rate=0.01)
        detectors[label] = detector
        first = int(row["first_video_frame"])
        end = int(row["last_video_frame"]) + 1
        if end <= first:
            raise WandCalibrationRefusal(f"invalid capture frame range for {label}")
        fps = float(row["actual_fps"] or row["nominal_fps"] or 0)
        if fps <= 0:
            raise WandCalibrationRefusal(f"no frame rate is available for {label}")
        periods[label] = 1.0 / fps

    report_lock = threading.Lock()

    def locked_report(message):
        with report_lock:
            report(message)

    def scan_camera(label):
        key = (label, str(video_paths[label]), tuple(scan_ranges[label]), workers, body_yaml)
        if scan_cache is not None and key in scan_cache:
            return scan_cache[key]
        locked_report(f"Scanning stationary wand runs: {label}")
        runs = _scan_selected_runs(scan_stationary_runs, str(video_paths[label]), detectors[label],
                                   scan_ranges[label], workers,
                                   lambda message: locked_report(f"{label}: {message}"))
        if scan_cache is not None:
            scan_cache[key] = runs
        return runs

    # Cameras are independent, and each scan splits its own range into the same chunks
    # however many cameras run at once.
    concurrent = max(1, (os.cpu_count() or 1) // max(1, min(4, workers)))
    with ThreadPoolExecutor(max_workers=min(len(labels), concurrent)) as pool:
        scan_runs = dict(zip(labels, pool.map(scan_camera, labels)))

    selected_runs = {}
    for label in labels:
        video_id = by_label[label]["video_id"]
        ledger_id = clock.videos[video_id].ledger.id
        selected_runs[label] = [CameraRunBinding(label, video_id, ledger_id, run, periods[label])
                                for run in scan_runs[label]]
    guards = {label: ClockGuard(None, "provisional 15 ms engineering guard; independent bound unknown")
              for label in labels}
    selection = select_stationary_stop_intersections(
        selected_runs, clock, guards=guards, provisional_guard_s=provisional_guard_s,
        minimum_run_s=0.10, minimum_cameras=len(labels),
    )
    exclusions = Counter(item.reason for item in selection.exclusions)

    # Ground proposals use the same guarded native-time intersections but require
    # a multi-second common hold, seen by enough cameras to triangulate the wand
    # rather than by every camera. Nothing is selected implicitly; --ground-stop
    # is the operator confirmation.
    ground_selection = select_stationary_stop_intersections(
        selected_runs, clock, guards=guards, provisional_guard_s=provisional_guard_s,
        minimum_run_s=ground_minimum_hold_s, minimum_cameras=ground_minimum_cameras,
    )
    ground_proposal = build_ground_stop_proposals(
        ground_selection, selected_runs, minimum_hold_s=ground_minimum_hold_s,
        minimum_cameras=ground_minimum_cameras,
    )
    for proposal in ground_proposal["proposals"]:
        for label, frame in proposal["per_camera"].items():
            video_id = by_label[label]["video_id"]
            frame["native_pts"] = int(clock.videos[video_id].ledger.frames[
                int(frame["frame_ordinal"])
            ].pts)
    ground_selection_error = None
    try:
        chosen_ground_stop = choose_ground_stop(ground_proposal["proposals"], ground_stop)
    except GroundFrameRefusal as exc:
        chosen_ground_stop = None
        ground_selection_error = str(exc)

    if not selection.intersections:
        raise WandCalibrationRefusal(
            "no stationary interval is supported across the selected cameras: "
            + ", ".join(selection.refusal_reasons or ("empty_guarded_intersection",)),
            exclusions=exclusions,
        )

    # Decode selected native PTS exactly, rather than trusting frame-number seeks.
    wanted = {label: set() for label in labels}
    included_intersections = [
        (index, stop) for index, stop in enumerate(selection.intersections, 1)
        if index not in operator_exclusions
    ]
    for _, stop in included_intersections:
        for frame in stop.frames:
            wanted[frame.camera].add(frame.address.ordinal)
    kept = {} if scan_cache is None else scan_cache
    exact = {label: kept.setdefault((label, str(video_paths[label]), body_yaml), {}) for label in labels}
    for label in labels:
        wanted[label] -= exact[label].keys()
        row = by_label[label]
        video_id = row["video_id"]
        ledger = clock.videos[video_id].ledger.frames
        path = video_paths[label]
        stream = None
        report(f"Decoding exact wand frames: {label} ({len(wanted[label])})")
        with av.open(str(path)) as container:
            stream = container.streams.video[0]
            stream.thread_type = "NONE"
            for ordinal in sorted(wanted[label]):
                if cancel_event is not None and cancel_event.is_set():
                    raise WandAnalysisCancelled("Wand analysis was cancelled.")
                if ordinal < 0 or ordinal >= len(ledger):
                    raise WandCalibrationRefusal(f"selected frame {ordinal} is outside {label}'s native ledger")
                expected_pts = int(ledger[ordinal].pts)
                container.seek(expected_pts, stream=stream, backward=True, any_frame=False)
                match = None
                for frame in container.decode(stream):
                    if frame.pts == expected_pts:
                        match = frame
                        break
                    if frame.pts is not None and frame.pts > expected_pts:
                        break
                if match is None:
                    raise WandCalibrationRefusal(f"could not decode exact PTS for {label} frame {ordinal}")
                image = match.to_ndarray(format="bgr24")
                image = rotate(image, frame_rotation(container, stream, match, path))
                detected = detectors[label].detect(image, video_id=video_id, frame_idx=ordinal)
                markers = {}
                for detection in detected:
                    if detection.marker_id in markers:
                        raise WandCalibrationRefusal(
                            f"duplicate wand marker {detection.marker_id} in {label} frame {ordinal}"
                        )
                    markers[detection.marker_id] = np.asarray(
                        [[corner.px, corner.py] for corner in detection.corners], dtype=np.float64)
                exact[label][ordinal] = markers
                del image, match

    one_frame_poses = []
    averaged_poses = []
    stop_records = []
    used = 0
    for stop_index, stop in enumerate(selection.intersections, 1):
        if stop_index in operator_exclusions:
            stop_records.append({
                "stop_index": stop_index, "interval_s": [stop.start_s, stop.end_s],
                "representative_s": stop.representative_s, "cameras": list(stop.cameras),
                "support_mix": dict(stop.support_mix), "used": False,
                "excluded_reason": operator_exclusions[stop_index], "operator_excluded": True,
                "missing_cameras": [], "average_frame_counts": {},
            })
            exclusions["operator_excluded_stop"] += 1
            continue
        frame_by_camera = {frame.camera: frame for frame in stop.frames}
        single_obs, average_obs, ordinals, supports, average_frame_counts = {}, {}, {}, {}, {}
        camera_missing = []
        for label in labels:
            frame = frame_by_camera[label]
            frame_obs = exact[label][frame.address.ordinal]
            if not frame_obs:
                camera_missing.append(label)
                continue
            single_obs[label] = frame_obs
            ordinals[label] = frame.address.ordinal
            supports[label] = frame.support_kind.value
            run = next((run for run in scan_runs[label]
                        if run.first_frame <= frame.address.ordinal <= run.last_frame), None)
            samples_by_marker = _interval_corners(
                () if run is None else run.samples, clock, frame.address.video_id,
                stop.start_s, stop.end_s, body_corners)
            averaged_markers = {}
            frame_counts = {}
            for marker, frame_corners in samples_by_marker.items():
                if len(frame_corners) >= 2:
                    averaged_markers[marker] = np.mean(frame_corners, axis=0)
                    frame_counts[marker] = len(frame_corners)
                elif marker in frame_obs:
                    averaged_markers[marker] = frame_obs[marker]
                    frame_counts[marker] = 1
            if averaged_markers:
                average_obs[label] = averaged_markers
            average_frame_counts[label] = frame_counts
        record = {"stop_index": stop_index, "interval_s": [stop.start_s, stop.end_s],
            "representative_s": stop.representative_s, "cameras": list(stop.cameras),
            "support_mix": dict(stop.support_mix), "used": not camera_missing,
            "excluded_reason": "selected_frame_missing_target_marker" if camera_missing else None,
            "missing_cameras": camera_missing, "average_frame_counts": average_frame_counts}
        stop_records.append(record)
        if camera_missing:
            exclusions["selected_frame_missing_target_marker"] += 1
            continue
        used += 1
        one_frame_poses.append(WandPoseInput(stop_index, stop.representative_s, single_obs, ordinals, supports))
        averaged_poses.append(WandPoseInput(stop_index, stop.representative_s, average_obs, ordinals, supports))

    body_dictionaries = dict(target.marker_dictionaries)
    common_args = dict(body_dictionaries=body_dictionaries, tape_baselines_m=tape_baselines_m,
                       minimum_poses=minimum_poses,
                       gauge={"kind": "camera-origin", "camera": labels[0]},
                       cancel_event=cancel_event)
    eligible = [{"stop_index": record["stop_index"], "interval_s": record["interval_s"],
                 "support_mix": record["support_mix"]} for record in stop_records if record["used"]]
    try:
        one_frame = solve_wand_observations(cameras, body_corners, one_frame_poses, **common_args)
        averaged = solve_wand_observations(cameras, body_corners, averaged_poses, **common_args)
    except WandCalibrationRefusal as exc:
        raise WandCalibrationRefusal(str(exc), eligible_poses=eligible,
                                     exclusions={**exclusions, **exc.exclusions}) from exc
    single_p95 = one_frame.diagnostics["splits"][0]["held_out"]["rigid_shape_rms_m"]["p95"]
    average_p95 = averaged.diagnostics["splits"][0]["held_out"]["rigid_shape_rms_m"]["p95"]
    chosen = averaged if average_p95 is not None and (single_p95 is None or average_p95 <= single_p95) else one_frame

    aggregate = Counter()
    for stop in selection.intersections:
        aggregate.update(dict(stop.support_mix))
    diagnostics = {
        "capture_id": capture_id,
        "sync_config_id": sync_config_id,
        "marker_body_definition_id": marker_body_definition_id,
        "provisional_guard_s": provisional_guard_s,
        "guard_source": "provisional engineering value; no independent physical timing bound",
        "selected_camera_labels": list(labels),
        "selected_stop_count": len(selection.intersections),
        "used_stop_count": used,
        "operator_exclusions": {str(index): reason for index, reason in sorted(operator_exclusions.items())},
        "stop_exclusion_counts": dict(sorted(exclusions.items())),
        "camera_run_exclusions": [
            {"camera": item.camera, "frame_range": list(item.frame_range), "reason": item.reason}
            for item in selection.exclusions
        ],
        "stop_records": stop_records,
        "exclusion_counts": dict(sorted(exclusions.items())),
        "support_mix": dict(sorted(aggregate.items())),
        "support_mix_by_subset": selection.support_mix_by_subset,
        "averaging_comparison": {"single_frame_rigid_p95_m": single_p95,
                                 "averaged_rigid_p95_m": average_p95,
                                 "selected": "averaged" if chosen is averaged else "single-frame"},
        "intrinsics": [{"camera_label": camera.label, "intrinsics_id": camera.intrinsics_id,
                        "provisional": camera.provisional} for camera in cameras],
        "source_videos": [{"camera_label": label, "path": str(video_paths[label]),
                           "frame_range": [int(by_label[label]["first_video_frame"]),
                                           int(by_label[label]["last_video_frame"])],
                           "index_space_id": clock.videos[by_label[label]["video_id"]].ledger.id}
                          for label in labels],
    }
    period_selection = select_stationary_stop_intersections(
        selected_runs, clock, guards=guards, provisional_guard_s=provisional_guard_s,
        minimum_run_s=PERIOD_MINIMUM_HOLD_S, minimum_cameras=PERIOD_MINIMUM_CAMERAS,
    )
    diagnostics["floor_observations"] = {"periods": _stationary_periods(
        period_selection.intersections, scan_runs, clock,
        {label: by_label[label]["video_id"] for label in labels},
        body_corners, chosen.calibration,
    )}
    diagnostics["ground_stop_proposal"] = ground_proposal
    diagnostics["coordinate_frame"] = "camera-origin"
    diagnostics["ground_frame"] = {"status": "not-produced", "reason": "no-ground-stop-confirmed"}
    candidate_calibration = chosen.calibration

    if ground_stop is None:
        diagnostics["ground_frame"] = {
            "status": "not-produced", "reason": "no-ground-stop-confirmed",
            "message": "Pass --ground-stop with a proposal index or time to confirm the wand was flat on the floor.",
        }
    elif chosen_ground_stop is None:
        diagnostics["ground_frame"] = {
            "status": "refused",
            "reason": "invalid_confirmation" if ground_selection_error else (ground_proposal["refusal_reason"] or "no-proposal"),
            "message": ground_selection_error or "No qualifying multi-camera stationary floor-reference interval was proposed.",
        }
    else:
        try:
            measured_reference = validate_ground_reference(body_payload.get("ground_reference"))
        except GroundFrameRefusal as exc:
            diagnostics["ground_frame"] = {
                "status": "refused", "reason": "missing_or_invalid_measured_floor_offset",
                "message": str(exc), "body_revision_id": marker_body_definition_id,
                "reference_stop": chosen_ground_stop,
            }
        else:
            video_ids = {label: by_label[label]["video_id"] for label in labels}

            def floor_pose(proposal):
                return _still_wand_pose(proposal, scan_runs, clock, video_ids, body_corners)

            # The floor pose only places the solved cameras in the ground frame. It
            # stays out of the solve, so confirming a floor stop cannot move the
            # cameras relative to each other, and it needs fewer cameras than a
            # solve pose does.
            ground_pose, unsteady = floor_pose(chosen_ground_stop)
            stop_name = (f"Proposal {chosen_ground_stop['index']} "
                         f"({chosen_ground_stop['start_s']:.2f}-{chosen_ground_stop['end_s']:.2f} s)")
            if len(ground_pose.observations) < ground_minimum_cameras:
                diagnostics["ground_frame"] = {
                    "status": "refused", "reason": "too_few_reference_corners",
                    "message": f"{stop_name}: too few cameras see the wand still{unsteady}",
                    "reference_stop": chosen_ground_stop,
                }
            else:
                try:
                    body_points, gauge_points, point_marker_ids = _triangulated_reference_points(
                        ground_pose, chosen.calibration, body_corners,
                    )
                    r_gb, t_gb, residual_vectors = fit_body_pose(body_points, gauge_points)
                    ground_diagnostics = compute_ground_from_gauge(
                        measured_reference, r_gb, t_gb,
                        fit_residuals_m=np.linalg.norm(residual_vectors, axis=1),
                    )
                except GroundFrameRefusal as exc:
                    diagnostics["ground_frame"] = {
                        "status": "refused", "reason": "reference_pose_quality",
                        "message": f"{stop_name}: {exc}{unsteady}",
                        "reference_stop": chosen_ground_stop,
                    }
                else:
                    ground_diagnostics.update({
                        "status": "ready", "operator_confirmed_flat": True,
                        "reference_stop": chosen_ground_stop,
                        "body_revision_id": marker_body_definition_id,
                        "marker_ids": sorted(set(point_marker_ids)),
                        "per_marker_quality": _reference_marker_quality(
                            body_points, gauge_points, point_marker_ids, r_gb, t_gb,
                        ),
                    })
                    candidate_calibration = compose_camera_poses(chosen.calibration, ground_diagnostics)
                    camera_rows = camera_ground_diagnostics(candidate_calibration)
                    for row in camera_rows:
                        row["height_uncertainty_m"] = ground_diagnostics["height_uncertainty_m"]
                    ground_diagnostics["cameras"] = camera_rows
                    stops = []
                    for proposal in ground_proposal["proposals"]:
                        if proposal["index"] != chosen_ground_stop["index"]:
                            stops.append(({"kind": "proposal", "index": proposal["index"],
                                           "start_s": proposal["start_s"], "end_s": proposal["end_s"],
                                           "time_s": proposal["representative_s"]},
                                          *floor_pose(proposal)))
                    solve_poses = {pose.pose_id: pose for pose in averaged_poses}
                    stops += [({"kind": "solve stop", "index": record["stop_index"],
                                "time_s": record["representative_s"]},
                               solve_poses.get(record["stop_index"]), "")
                              for record in stop_records]
                    judged, not_checked = _floor_check_poses(stops, chosen.calibration, body_corners)
                    ground_diagnostics["floor_check"] = {
                        **check_poses_above_floor(judged, ground_diagnostics),
                        "not_checked": not_checked,
                    }
                    diagnostics["ground_frame"] = ground_diagnostics
                    diagnostics["coordinate_frame"] = "wand-ground"
    return WandCaptureAnalysis(chosen, one_frame, averaged, diagnostics, tuple(cameras),
        {camera.label: camera.camera_instance_id for camera in cameras}, marker_body_definition_id,
        capture_id, sync_config_id, candidate_calibration, start_s, end_s)


def _interval_samples(samples, clock, video_id, start_s, end_s):
    """Shared-clock time and sample of every scanned frame inside an interval."""
    for sample in samples:
        try:
            estimate = clock.time_for_frame(clock.address(video_id, sample.frame_idx))
        except (KeyError, ValueError, IndexError):
            continue
        if estimate.usable and estimate.time_s is not None and start_s <= estimate.time_s <= end_s:
            yield estimate.time_s, sample


def _interval_corners(samples, clock, video_id, start_s, end_s, markers):
    """Per marker, its corners in every scanned frame inside a shared-clock interval."""
    found = {marker: [] for marker in markers}
    for _, sample in _interval_samples(samples, clock, video_id, start_s, end_s):
        for detection in sample.detections:
            if detection.marker_id in found:
                found[detection.marker_id].append(
                    np.asarray([[corner.px, corner.py] for corner in detection.corners], dtype=np.float64))
    return found


def _still_corners(frames):
    """Where each corner of a marker rests, from its positions in several frames.

    A corner is the mean of its positions within STILL_CORNER_RADIUS_PX of their
    median. It is NaN unless there are STILL_CORNER_MINIMUM_FRAMES frames and more
    than half of them lie there, which a wand moving through them does not meet.
    """
    frames = np.asarray(frames, dtype=np.float64)
    near = np.linalg.norm(frames - np.median(frames, axis=0), axis=2) <= STILL_CORNER_RADIUS_PX
    count = near.sum(axis=0)
    still = (count * 2 > len(frames)) & (len(frames) >= STILL_CORNER_MINIMUM_FRAMES)
    mean = (frames * near[..., None]).sum(axis=0) / np.maximum(count, 1)[:, None]
    return np.where(still[:, None], mean, np.nan)


def _still_wand_pose(stop, scan_runs, clock, video_ids, markers):
    """The wand at a floor-stop proposal, from all scanned frames of its interval.

    One frame can miss a marker that the interval shows many times, which leaves
    too few shared markers for a pose. The interval can also begin while the wand
    is still settling, and a detector can place one corner in two ways. Returns
    the pose and a note naming the markers with corners left out as not still.
    """
    observations, unsteady = {}, []
    for label in stop["cameras"]:
        samples = [sample for run in scan_runs[label] for sample in run.samples]
        found = _interval_corners(samples, clock, video_ids[label], stop["start_s"],
                                  stop["end_s"], markers)
        seen = {}
        for marker, frames in found.items():
            if len(frames) < STILL_CORNER_MINIMUM_FRAMES:
                continue
            corners = _still_corners(frames)
            if np.isfinite(corners).any():
                seen[marker] = corners
            if np.isnan(corners).any():
                unsteady.append(f"{label} marker {marker}")
        if seen:
            observations[label] = seen
    note = f" (corners not still: {', '.join(unsteady)})" if unsteady else ""
    return WandPoseInput(0, float(stop["representative_s"]), observations, {}, {}), note


def _stationary_periods(intersections, scan_runs, clock, video_ids, markers, calibration):
    """The wand placements of a take, in time order, as stored for choosing floor stops.

    Corner pixels are the still positions over the whole span of the period, per
    marker and per camera that is in one of the period's intervals, which is the
    rule for the pose of a single floor stop; a corner without a still position
    is null. ``samples`` counts the scanned frames that show the marker and
    ``frames`` names, per camera, the scanned frame nearest the middle of the
    period. A period is usable when its corners give a pose of the wand body.
    """
    def still_pose(cameras, start_s, end_s):
        interval = {"cameras": cameras, "start_s": start_s, "end_s": end_s,
                    "representative_s": (start_s + end_s) / 2}
        return _still_wand_pose(interval, scan_runs, clock, video_ids, markers)

    groups = []
    for row in sorted(intersections, key=lambda item: (item.start_s, item.end_s, item.cameras)):
        pose, _ = still_pose(row.cameras, row.start_s, row.end_s)
        points = _triangulated_corners(pose, calibration, markers)
        for group in reversed(groups):
            shared = points.keys() & group["points"].keys()
            moved = shared and np.mean([np.linalg.norm(points[key] - group["points"][key])
                                        for key in shared]) > PERIOD_MAXIMUM_MOVE_M
            if row.start_s <= group["end_s"] and not moved:
                group["end_s"] = max(group["end_s"], row.end_s)
                group["points"] = group["points"] or points
                group["cameras"].update(row.cameras)
                break
        else:
            groups.append({"start_s": row.start_s, "end_s": row.end_s, "points": points,
                           "cameras": set(row.cameras)})

    periods = []
    for number, group in enumerate(sorted(groups, key=lambda item: item["start_s"]), 1):
        start_s, end_s = group["start_s"], group["end_s"]
        pose, note = still_pose(sorted(group["cameras"]), start_s, end_s)
        frames, corners, counts = {}, {}, {}
        for label, seen in pose.observations.items():
            samples = [sample for run in scan_runs[label] for sample in run.samples]
            video_id = video_ids[label]
            _, nearest = min(_interval_samples(samples, clock, video_id, start_s, end_s),
                             key=lambda item: abs(item[0] - pose.time_s))
            frames[label] = {
                "ordinal": int(nearest.frame_idx),
                "pts": int(clock.videos[video_id].ledger.frames[nearest.frame_idx].pts)}
            found = _interval_corners(samples, clock, video_id, start_s, end_s, markers)
            counts[label] = {marker: len(found[marker]) for marker in seen}
            corners[label] = {
                marker: [None if np.isnan(corner).any() else corner.tolist() for corner in value]
                for marker, value in seen.items()}
        try:
            _wand_body_points(pose, calibration, markers)
            reason = None
        except GroundFrameRefusal as exc:
            reason = f"{exc}{note}"
        periods.append({"id": number, "start_s": float(start_s), "end_s": float(end_s),
                        "frames": frames, "corners": corners, "samples": counts,
                        "usable": reason is None, "reason": reason})
    return periods


def _triangulated_reference_points(pose, calibration, body_corners):
    """Reconstruct rigid-body corners at a confirmed stop in the solved gauge."""
    points = _triangulated_corners(pose, calibration, body_corners)
    markers = [str(marker_id) for marker_id, _ in points]
    if len(set(markers)) < 2:
        raise GroundFrameRefusal("fewer than two wand markers can be triangulated from two cameras")
    body_points = [np.asarray(body_corners[marker_id][corner], dtype=np.float64)
                   for marker_id, corner in points]
    return np.asarray(body_points), np.asarray(list(points.values())), markers


def _triangulated_corners(pose, calibration, body_corners):
    """{(marker, corner): point} of every corner two cameras place in front of them."""
    states = calibration.cameras
    points = {}
    for marker_id in body_corners:
        for corner_index in range(4):
            observations = {}
            for camera_label, marker_observations in pose.observations.items():
                pixels = marker_observations.get(marker_id)
                if pixels is None or camera_label not in states:
                    continue
                pixel = np.asarray(pixels, dtype=np.float32)[corner_index:corner_index + 1]
                if not np.isfinite(pixel).all():
                    continue
                observations[camera_label] = _undistort_pts(pixel, states[camera_label])[0]
            if len(observations) < 2:
                continue
            point = triangulate_dlt(observations, states)
            if point is None:
                continue
            if any((states[label].R @ point + states[label].t.reshape(3))[2] <= 0
                   for label in observations):
                continue
            points[marker_id, corner_index] = np.asarray(point, dtype=np.float64)
    return points


def _wand_body_points(pose, calibration, body_corners):
    """Body and triangulated corners of a pose that fits the rigid wand body."""
    body_points, points, _ = _triangulated_reference_points(pose, calibration, body_corners)
    residuals = fit_body_pose(body_points, points)[2]
    if np.sqrt(np.mean(np.sum(residuals ** 2, axis=1))) > DEFAULT_MAX_BODY_FIT_RMS_M:
        raise GroundFrameRefusal("the triangulated corners do not fit the wand body")
    return body_points, points


def _floor_check_poses(stops, calibration, body_corners):
    """Split stops into poses the floor check can judge and the reason for every other.

    Each stop is its record, its pose (None if the camera solve did not use it)
    and a note to add to a reason.
    """
    judged, not_checked = [], []
    for stop, pose, note in stops:
        try:
            if pose is None:
                raise GroundFrameRefusal("not used in the camera solve")
            _, gauge_points = _wand_body_points(pose, calibration, body_corners)
        except GroundFrameRefusal as exc:
            not_checked.append({**stop, "reason": f"{exc}{note}"})
            continue
        judged.append((stop["time_s"], gauge_points))
    return judged, not_checked


def _reference_marker_quality(body_points, gauge_points, marker_ids, rotation, translation):
    """Report rigid corner residuals and observed marker-plane normal deviations."""
    body_points = np.asarray(body_points)
    gauge_points = np.asarray(gauge_points)
    rows = {}
    for marker_id in sorted(set(marker_ids)):
        selection = [i for i, value in enumerate(marker_ids) if value == marker_id]
        if not selection:
            continue
        fitted = body_points[selection] @ rotation.T + translation
        residuals = np.linalg.norm(fitted - gauge_points[selection], axis=1)
        rows[marker_id] = {"corner_count": len(selection),
                           "corner_rms_m": float(np.sqrt(np.mean(residuals ** 2))),
                           "corner_max_m": float(np.max(residuals))}
        if len(selection) >= 3:
            observed_centered = gauge_points[selection] - gauge_points[selection].mean(axis=0)
            body_centered = body_points[selection] - body_points[selection].mean(axis=0)
            _, _, observed_vh = np.linalg.svd(observed_centered, full_matrices=False)
            _, _, body_vh = np.linalg.svd(body_centered, full_matrices=False)
            observed_normal = observed_vh[-1]
            expected_normal = rotation @ body_vh[-1]
            cosine = float(np.clip(abs(np.dot(observed_normal, expected_normal)), -1.0, 1.0))
            rows[marker_id]["plane_normal_gauge"] = observed_normal.tolist()
            rows[marker_id]["plane_normal_deviation_deg"] = float(np.degrees(np.arccos(cosine)))
    return rows


def recompose_floor(
    session: sqlite3.Connection,
    candidate_id: str,
    *,
    primary: int | None = None,
    secondaries: Sequence[int] = (),
    marker_body_definition_id: str | None = None,
) -> tuple[dict, dict]:
    """The camera positions of a stored candidate on a floor chosen from its periods.

    No video is read and the cameras do not move relative to each other: the
    stored corners are triangulated with the candidate's camera poses and the
    result is a rigid change of frame. *marker_body_definition_id* names the
    revision that holds the floor offset; it defaults to the one solved with.
    Without *primary* the earliest usable period stands in for it, to show every
    period against one floor.

    Returns the review of the selection and the arguments for
    ``store_wand_candidate``.
    """
    from app.setup.box_video import _load_intrinsics
    from app.setup.fiducial_markers import load_marker_body_yaml

    old_factory = session.row_factory
    session.row_factory = sqlite3.Row
    try:
        parent = session.execute(
            "SELECT w.*,e.session_id FROM wand_extrinsic_candidates w JOIN extrinsic_calibrations e "
            "ON e.id=w.extrinsic_calibration_id WHERE w.extrinsic_calibration_id=?",
            (candidate_id,)).fetchone()
        if parent is None:
            raise GroundFrameRefusal("not a wand extrinsics candidate")
        diagnostics = json.loads(parent["diagnostics_json"])
        if "floor_observations" not in diagnostics:
            raise GroundFrameRefusal(
                "this candidate has no stored stationary periods; run the wand analysis again")
        body_id = marker_body_definition_id or parent["marker_body_definition_id"]
        bodies = {}
        for key in (parent["marker_body_definition_id"], body_id):
            content = session.execute(
                "SELECT yaml_content FROM marker_body_definitions WHERE id=?", (key,)).fetchone()
            if content is None:
                raise GroundFrameRefusal(f"unknown marker body definition {key}")
            bodies[key] = (content[0], load_marker_body_yaml(content[0], rig_id=key).marker_corners)
        entries = session.execute(
            "SELECT i.label,x.camera_instance_id,x.R,x.t FROM extrinsic_entries x "
            "JOIN camera_instances i ON i.id=x.camera_instance_id "
            "WHERE x.extrinsic_calibration_id=? ORDER BY i.label", (candidate_id,)).fetchall()
        intrinsics = {row["camera_label"]: row["intrinsics_id"] for row in diagnostics["intrinsics"]}
        cameras = {}
        for row in entries:
            lens = _load_intrinsics(session, intrinsics[row["label"]])
            cameras[row["label"]] = CamCalibState(
                row["label"], row["label"], lens["K"], lens["K_orig"], lens["dist"],
                lens["fisheye"], R=np.frombuffer(row["R"], "<f8").reshape(3, 3).copy(),
                t=np.frombuffer(row["t"], "<f8").reshape(3, 1).copy())
    finally:
        session.row_factory = old_factory
    calibration = SimpleNamespace(cameras=cameras)
    body_text, corners = bodies[body_id]
    solved = bodies[parent["marker_body_definition_id"]][1]
    if corners.keys() != solved.keys() or not all(
            np.allclose(corners[marker], solved[marker], rtol=0, atol=1e-9) for marker in solved):
        raise GroundFrameRefusal(
            "the floor-offset revision has other corner geometry than the body of this solve")
    record = (yaml.safe_load(body_text) or {}).get("ground_reference")
    reference = validate_ground_reference(record)

    periods = diagnostics["floor_observations"]["periods"]
    stops, times, not_checked = {}, {}, []
    for period in periods:
        pose = WandPoseInput(period["id"], (period["start_s"] + period["end_s"]) / 2, {
            label: {marker: np.array([[np.nan] * 2 if xy is None else xy for xy in value])
                    for marker, value in seen.items()}
            for label, seen in period["corners"].items()}, {}, {})
        if period["usable"]:
            stops[period["id"]] = _wand_body_points(pose, calibration, corners)
            times[period["id"]] = pose.time_s
        else:
            not_checked.append({"kind": "period", "index": period["id"],
                                "start_s": period["start_s"], "end_s": period["end_s"],
                                "reason": period["reason"]})
    if not stops:
        raise GroundFrameRefusal("no stored stationary period is usable as a floor stop")
    review = evaluate_floor_selection(
        reference, stops, min(stops) if primary is None else primary, secondaries,
        camera_centres={label: -c.R.T @ c.t.reshape(3) for label, c in cameras.items()})
    transform = {"T_ground_from_gauge": review["T_ground_from_parent"]}
    floor_check = {
        **check_poses_above_floor([(times[x], stops[x][1]) for x in stops], transform),
        "not_checked": not_checked,
        "scope": "Only the stored stationary periods are checked; shorter stationary moments, "
                 "such as the solve stops, are not.",
    }
    review["warnings"] += [
        f"Period {row['period_id']} is {-row['height_residual_m'] * 100:.0f} cm below this floor, "
        "so the selection is probably raised. Consider it as the primary."
        for row in review["periods"] if row["kind"] == "below this floor"]
    if "warning" in floor_check:
        review["warnings"].append(floor_check["warning"])
    composed = compose_camera_poses(calibration, transform)
    ground = {
        "schema": GROUND_FRAME_SCHEMA, "status": "ready", "operator_confirmed_flat": True,
        "derived_from": candidate_id,
        "primary_period": review["stops"][0]["period_id"] if primary is None else primary,
        "secondary_periods": list(secondaries),
        "floor_reference": {**record, "body_revision_id": body_id},
        **{key: review[key] for key in
           ("plane", "T_ground_from_parent", "stops", "stop_spread_m", "warnings")},
        "floor_check": floor_check,
        "cameras": camera_ground_diagnostics(composed),
    }
    review.update(floor_check=floor_check, cameras=ground["cameras"], observations=periods)
    return review, {
        "session_id": parent["session_id"], "capture_id": parent["capture_id"],
        "sync_config_id": parent["sync_config_id"],
        "marker_body_definition_id": parent["marker_body_definition_id"],
        "calibration": composed,
        "camera_instance_ids": {row["label"]: row["camera_instance_id"] for row in entries},
        "diagnostics": {**diagnostics, "coordinate_frame": "wand-ground", "ground_frame": ground},
        "provisional": bool(parent["provisional"]),
        "start_s": parent["start_s"], "end_s": parent["end_s"],
    }
