# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Ground-reference metadata, stop proposals, floor checks and gauge-frame composition."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Mapping, Sequence

import numpy as np
import yaml


GROUND_REFERENCE_SCHEMA = "posetrak.wand-ground-reference.v1"
DEFAULT_MINIMUM_HOLD_S = 3.0
DEFAULT_MINIMUM_CAMERAS = 2  # triangulating the floor pose needs two views
DEFAULT_MAX_BODY_FIT_RMS_M = 0.015
# No corner of a wand resting on the floor, or held above it, is under the floor.
# The margin absorbs triangulation and tilt errors of the solve (a tilt of 0.5
# degrees is 4 cm at 5 m). A chosen stop raised by less than this plus the height
# of the lowest corner of a floor-lying wand therefore goes unnoticed.
FLOOR_BELOW_MARGIN_M = 0.05


class GroundFrameRefusal(ValueError):
    """The selected wand stop cannot define a ground frame."""


@dataclass(frozen=True, slots=True)
class GroundReference:
    join_definition: str
    join_body_xyz_m: np.ndarray
    leg_axis_body: np.ndarray
    hat_axis_body: np.ndarray
    join_to_floor_m: float
    uncertainty_m: float
    method: str


def validate_ground_reference(raw: object) -> GroundReference:
    """Parse and validate the measured ground reference stored in body YAML."""
    if not isinstance(raw, dict) or raw.get("schema") != GROUND_REFERENCE_SCHEMA:
        raise GroundFrameRefusal("marker body has no measured ground-reference record")
    try:
        join = np.asarray(raw["join_body_xyz_m"], dtype=np.float64)
        leg = np.asarray(raw["leg_axis_body"], dtype=np.float64)
        hat = np.asarray(raw["hat_axis_body"], dtype=np.float64)
        height = float(raw["join_to_floor_m"])
        uncertainty = float(raw["uncertainty_m"])
        method = str(raw["method"]).strip()
        join_definition = str(raw["join_definition"]).strip()
    except (KeyError, TypeError, ValueError) as exc:
        raise GroundFrameRefusal("measured ground-reference record is incomplete") from exc
    if (join.shape != (3,) or leg.shape != (3,) or hat.shape != (3,)
            or not np.isfinite(join).all() or not np.isfinite(leg).all()
            or not np.isfinite(hat).all()):
        raise GroundFrameRefusal("ground-reference join and axes must be finite 3-vectors")
    if not math.isfinite(height) or height < 0:
        raise GroundFrameRefusal("join-to-floor distance must be finite and non-negative")
    if not math.isfinite(uncertainty) or uncertainty < 0:
        raise GroundFrameRefusal("floor-offset uncertainty must be finite and non-negative")
    if not method:
        raise GroundFrameRefusal("floor-offset measurement method is required")
    if not join_definition:
        raise GroundFrameRefusal("T-junction join definition is required")
    if np.linalg.norm(leg) < 1e-8 or np.linalg.norm(hat) < 1e-8:
        raise GroundFrameRefusal("ground-reference axes must be non-zero")
    leg = leg / np.linalg.norm(leg)
    hat = hat / np.linalg.norm(hat)
    if np.linalg.norm(np.cross(leg, hat)) < 0.1:
        raise GroundFrameRefusal("T leg and hat axes are too close to parallel")
    return GroundReference(join_definition, join, leg, hat, height, uncertainty, method)


def ground_axes_from_body(reference: GroundReference) -> np.ndarray:
    """Return R_ground_from_body using +X leg, +Y hat, +Z = X cross Y."""
    x_axis = reference.leg_axis_body / np.linalg.norm(reference.leg_axis_body)
    hat = reference.hat_axis_body / np.linalg.norm(reference.hat_axis_body)
    y_axis = hat - np.dot(hat, x_axis) * x_axis
    norm = np.linalg.norm(y_axis)
    if norm < 1e-8:
        raise GroundFrameRefusal("ground-reference axes are degenerate")
    y_axis /= norm
    z_axis = np.cross(x_axis, y_axis)
    z_axis /= np.linalg.norm(z_axis)
    y_axis = np.cross(z_axis, x_axis)
    return np.vstack((x_axis, y_axis, z_axis))


def fit_body_pose(body_points: np.ndarray, gauge_points: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Kabsch-fit the measured body corners into the camera-origin gauge."""
    source = np.asarray(body_points, dtype=np.float64)
    target = np.asarray(gauge_points, dtype=np.float64)
    if source.ndim != 2 or source.shape[1] != 3 or source.shape != target.shape or len(source) < 6:
        raise GroundFrameRefusal("ground stop needs at least six triangulated target corners")
    if not np.isfinite(source).all() or not np.isfinite(target).all():
        raise GroundFrameRefusal("ground-stop corner geometry contains non-finite values")
    source_center, target_center = source.mean(axis=0), target.mean(axis=0)
    u, _, vt = np.linalg.svd((source - source_center).T @ (target - target_center))
    correction = np.eye(3)
    correction[-1, -1] = np.linalg.det(vt.T @ u.T)
    rotation = vt.T @ correction @ u.T
    translation = target_center - rotation @ source_center
    residuals = (source @ rotation.T + translation) - target
    return rotation, translation, residuals


def compute_ground_from_gauge(
    reference: GroundReference,
    gauge_from_body_rotation: np.ndarray,
    gauge_from_body_translation: np.ndarray,
    *,
    fit_residuals_m: np.ndarray,
    max_body_fit_rms_m: float = DEFAULT_MAX_BODY_FIT_RMS_M,
) -> dict:
    """Compose the measured floor reference with a solved reference-stop pose.

    The stop is only used after the camera solve; it is not an observation of the
    solve.
    """
    r_gb = np.asarray(gauge_from_body_rotation, dtype=np.float64)
    t_gb = np.asarray(gauge_from_body_translation, dtype=np.float64).reshape(3)
    residuals = np.asarray(fit_residuals_m, dtype=np.float64).reshape(-1)
    if r_gb.shape != (3, 3) or not np.isfinite(r_gb).all() or not np.isfinite(t_gb).all():
        raise GroundFrameRefusal("reference-stop body pose is invalid")
    if not len(residuals) or not np.isfinite(residuals).all():
        raise GroundFrameRefusal("reference-stop body fit has no valid residuals")
    rms = float(np.sqrt(np.mean(residuals ** 2)))
    if rms > max_body_fit_rms_m:
        raise GroundFrameRefusal(
            f"reference stop does not fit the rigid wand model (RMS {rms * 1000:.1f} mm "
            f"> {max_body_fit_rms_m * 1000:.1f} mm)"
        )
    r_ground_body = ground_axes_from_body(reference)
    t_ground_body = np.array([0.0, 0.0, reference.join_to_floor_m]) - (
        r_ground_body @ reference.join_body_xyz_m
    )
    r_body_gauge = r_gb.T
    t_body_gauge = -r_body_gauge @ t_gb
    r_ground_gauge = r_ground_body @ r_body_gauge
    t_ground_gauge = r_ground_body @ t_body_gauge + t_ground_body
    return {
        "schema": GROUND_REFERENCE_SCHEMA,
        "T_ground_from_gauge": {"R": r_ground_gauge.tolist(), "t": t_ground_gauge.tolist()},
        "T_ground_from_body": {"R": r_ground_body.tolist(), "t": t_ground_body.tolist()},
        "join_body_xyz_m": reference.join_body_xyz_m.tolist(),
        "join_definition": reference.join_definition,
        "join_to_floor_m": reference.join_to_floor_m,
        "offset_uncertainty_m": reference.uncertainty_m,
        "measurement_method": reference.method,
        "body_fit_rms_m": rms,
        "height_uncertainty_m": float(np.hypot(reference.uncertainty_m, rms)),
        "height_uncertainty_scope": "floor-offset measurement and reference-stop rigid-fit RMS only; camera solve, intrinsics, and body-survey uncertainties are excluded",
        "max_body_fit_rms_m": max_body_fit_rms_m,
    }


def compose_camera_poses(calibration, ground_from_gauge: Mapping[str, object]):
    """Copy a solved calibration and express every camera pose in the ground frame."""
    import copy

    result = copy.deepcopy(calibration)
    transform = ground_from_gauge["T_ground_from_gauge"]
    r_gg = np.asarray(transform["R"], dtype=np.float64)
    t_gg = np.asarray(transform["t"], dtype=np.float64).reshape(3)
    r_gauge_ground = r_gg.T
    t_gauge_ground = -r_gauge_ground @ t_gg
    for camera in result.cameras.values():
        r_cg = np.asarray(camera.R, dtype=np.float64)
        t_cg = np.asarray(camera.t, dtype=np.float64).reshape(3)
        camera.R = r_cg @ r_gauge_ground
        camera.t = (r_cg @ t_gauge_ground + t_cg).reshape(3, 1)
    return result


def check_poses_above_floor(
    poses: Sequence[tuple[float, np.ndarray]],
    ground_from_gauge: Mapping[str, object],
    *,
    margin_m: float = FLOOR_BELOW_MARGIN_M,
) -> dict:
    """Find observed wand poses that reach below the floor of a chosen floor stop.

    Each pose is its shared-clock time and its triangulated corners in the gauge
    frame. A pose under the floor shows that the chosen stop was raised.
    """
    transform = ground_from_gauge["T_ground_from_gauge"]
    r_gg = np.asarray(transform["R"], dtype=np.float64)
    t_gg = np.asarray(transform["t"], dtype=np.float64).reshape(3)
    below = []
    for time_s, points in poses:
        lowest = float((np.asarray(points) @ r_gg.T + t_gg)[:, 2].min())
        if lowest < -margin_m:
            below.append({"time_s": float(time_s), "below_floor_m": -lowest})
    below.sort(key=lambda row: row["time_s"])
    result = {"margin_m": margin_m, "poses_checked": len(poses), "below": below}
    if below:
        worst = max(below, key=lambda row: row["below_floor_m"])
        result["warning"] = (
            f"The chosen stop is probably not on the floor: {len(below)} observed wand "
            f"pose(s) reach more than {margin_m * 100:.0f} cm below it, the lowest "
            f"{worst['below_floor_m'] * 100:.0f} cm below at {worst['time_s']:.2f} s."
        )
    return result


def floor_check_coverage(floor_check: Mapping[str, object]) -> str:
    """How many stops the floor check judged, and why it could not judge each other."""
    text = f"Floor check judged {floor_check['poses_checked']} stop(s)"
    reasons: dict[str, list] = {}
    for row in floor_check.get("not_checked", ()):
        reasons.setdefault(row["reason"], []).append(row)
    if not reasons:
        return f"{text}."
    parts = []
    for reason, rows in reasons.items():
        names = [f"proposal {row['index']} ({row['start_s']:.2f}-{row['end_s']:.2f} s)"
                 for row in rows if row["kind"] == "proposal"]
        solve = [str(row["index"]) for row in rows if row["kind"] == "solve stop"]
        if solve:
            names.append(f"solve stop{'s' if len(solve) > 1 else ''} {', '.join(solve)}")
        parts.append(f"{' and '.join(names)}: {reason}")
    return f"{text}. Not judged: {'; '.join(parts)}."


def camera_ground_diagnostics(calibration) -> list[dict]:
    """Return camera center heights and optical-axis tilt above the ground plane."""
    rows = []
    for label, camera in sorted(calibration.cameras.items()):
        rotation = np.asarray(camera.R, dtype=np.float64)
        translation = np.asarray(camera.t, dtype=np.float64).reshape(3)
        center = -rotation.T @ translation
        optical_axis = rotation.T @ np.array([0.0, 0.0, 1.0])
        horizontal = float(np.linalg.norm(optical_axis[:2]))
        rows.append({
            "camera": label,
            "center_ground_xyz_m": center.tolist(),
            "height_m": float(center[2]),
            "height_uncertainty_m": None,
            "optical_axis_tilt_deg": float(np.degrees(np.arctan2(optical_axis[2], horizontal))),
        })
    return rows


def choose_ground_stop(proposals: Sequence[Mapping[str, object]], selection: str | None) -> Mapping[str, object] | None:
    """Resolve an explicit one-based proposal index or time inside one proposal."""
    if selection is None:
        return None
    token = selection.strip()
    if not token:
        raise GroundFrameRefusal("--ground-stop must be a proposal index or time in seconds")
    if token.isdigit():
        index = int(token)
        match = next((p for p in proposals if p.get("index") == index), None)
    else:
        time_token = token.removeprefix("time:")
        try:
            time_s = float(time_token)
        except ValueError as exc:
            raise GroundFrameRefusal("--ground-stop must be a proposal index or time in seconds") from exc
        match = next((p for p in proposals if float(p["start_s"]) <= time_s <= float(p["end_s"])), None)
    if match is None:
        raise GroundFrameRefusal(f"--ground-stop {selection!r} does not select a proposed stationary interval")
    return match


def build_ground_stop_proposals(
    selection,
    camera_runs: Mapping[str, Sequence],
    *,
    minimum_hold_s: float = DEFAULT_MINIMUM_HOLD_S,
    minimum_cameras: int = DEFAULT_MINIMUM_CAMERAS,
) -> dict:
    """Collapse camera-subset intersections into physical-stop proposals, earliest first."""
    if minimum_hold_s <= 0 or minimum_cameras < 2:
        raise ValueError("invalid ground-stop proposal limits")
    rows = [row for row in selection.intersections
            if row.end_s - row.start_s >= minimum_hold_s and len(row.cameras) >= minimum_cameras]
    clusters: list[list] = []
    for row in sorted(rows, key=lambda item: (item.start_s, item.end_s, item.cameras)):
        overlap = next((group for group in clusters
                        if max(row.start_s, min(item.start_s for item in group))
                        <= min(row.end_s, max(item.end_s for item in group))), None)
        if overlap is None:
            clusters.append([row])
        else:
            overlap.append(row)
    representatives = []
    for group in clusters:
        row = max(group, key=lambda item: (len(item.cameras), item.end_s - item.start_s,
                                           -item.pair_spread_s))
        per_camera = {}
        for frame in row.frames:
            bindings = camera_runs.get(frame.camera, ())
            binding = next((item for item in bindings
                            if item.run.first_frame <= frame.address.ordinal <= item.run.last_frame), None)
            sample = None if binding is None else min(
                binding.run.samples, key=lambda item: abs(item.frame_idx - frame.address.ordinal))
            dets = () if sample is None else sample.detections
            per_camera[frame.camera] = {
                "frame_ordinal": frame.address.ordinal,
                "support": frame.support_kind.value,
                "sample_count": 0 if binding is None else len(binding.run.samples),
                "nearest_sample_frame": None if sample is None else sample.frame_idx,
                "marker_ids": sorted({str(detection.marker_id) for detection in dets}),
            }
        representatives.append({
            "start_s": row.start_s,
            "end_s": row.end_s,
            "representative_s": row.representative_s,
            "duration_s": row.end_s - row.start_s,
            "cameras": list(row.cameras),
            "support_mix": dict(row.support_mix),
            "pair_spread_ms": row.pair_spread_s * 1000.0,
            "per_camera": per_camera,
        })
    representatives.sort(key=lambda item: item["start_s"])
    for index, item in enumerate(representatives, 1):
        item["index"] = index
    refusal = None
    if not representatives:
        available = len(camera_runs)
        if available < minimum_cameras:
            refusal = "too_few_cameras"
        else:
            any_long_camera_run = any(
                len(binding.run.samples) >= 2
                for bindings in camera_runs.values() for binding in bindings
            )
            if not any_long_camera_run:
                refusal = "moving_or_no_stationary_run"
            elif any(item.reason == "run_too_short_after_guard" for item in selection.exclusions):
                refusal = "no_interval_meets_minimum_hold"
            else:
                refusal = "no_common_stationary_interval"
    return {
        "minimum_hold_s": minimum_hold_s,
        "minimum_cameras": minimum_cameras,
        "proposals": representatives,
        "refusal_reason": refusal,
        "confirmation_required": bool(representatives),
    }
