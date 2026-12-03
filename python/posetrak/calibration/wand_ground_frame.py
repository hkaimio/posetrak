# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Ground-reference metadata, stop proposals, floor checks and gauge-frame composition."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Mapping, Sequence

import numpy as np
import yaml
from scipy.optimize import least_squares


GROUND_REFERENCE_SCHEMA = "posetrak.wand-ground-reference.v1"
GROUND_FRAME_SCHEMA = "posetrak.wand-ground-frame.v2"
DEFAULT_MINIMUM_HOLD_S = 3.0
DEFAULT_MINIMUM_CAMERAS = 2  # triangulating the floor pose needs two views
DEFAULT_MAX_BODY_FIT_RMS_M = 0.015
# No corner of a wand resting on the floor, or held above it, is under the floor.
# The margin absorbs triangulation and tilt errors of the solve (a tilt of 0.5
# degrees is 4 cm at 5 m). A chosen stop raised by less than this plus the height
# of the lowest corner of a floor-lying wand therefore goes unnoticed.
FLOOR_BELOW_MARGIN_M = 0.05
# Weights of the floor plane fit: how well one stop is expected to agree with the
# plane in height and in up direction. Chosen from the spread between stops of one
# take (a few millimetres, a few tenths of a degree).
FLOOR_HEIGHT_SIGMA_M = 0.010
FLOOR_DIRECTION_SIGMA_DEG = 0.5
# A stop within both limits of a floor is on it. Only such stops can be selected.
ON_FLOOR_HEIGHT_M = 0.05
ON_FLOOR_TILT_DEG = 3.0
# A selected stop beyond either limit is flagged in the report.
FLAG_HEIGHT_M = 0.030
FLAG_DIRECTION_DEG = 2.0
# Stops closer to each other than this say little about the tilt of the floor.
MINIMUM_STOP_SPREAD_M = 1.0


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
    scope = floor_check.get("scope")
    tail = f" {scope}" if scope else ""
    if not reasons:
        return f"{text}.{tail}"
    parts = []
    for reason, rows in reasons.items():
        names = [f"{row['kind']} {row['index']} ({row['start_s']:.2f}-{row['end_s']:.2f} s)"
                 for row in rows if row["kind"] != "solve stop"]
        solve = [str(row["index"]) for row in rows if row["kind"] == "solve stop"]
        if solve:
            names.append(f"solve stop{'s' if len(solve) > 1 else ''} {', '.join(solve)}")
        parts.append(f"{' and '.join(names)}: {reason}")
    return f"{text}. Not judged: {'; '.join(parts)}.{tail}"


def floor_kind(height_m: float, tilt_deg: float) -> str:
    """What a stop is relative to a floor, from its height above it and its tilt."""
    if tilt_deg > ON_FLOOR_TILT_DEG:
        return "not flat"
    if height_m > ON_FLOOR_HEIGHT_M:
        return "raised, level"
    if height_m < -ON_FLOOR_HEIGHT_M:
        return "below this floor"
    return "on this floor"


def _angle_deg(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.degrees(np.arctan2(np.linalg.norm(np.cross(a, b)), np.dot(a, b))))


def fit_floor_plane(
    centroids: np.ndarray,
    heights: np.ndarray,
    normals: np.ndarray,
    *,
    height_sigma_m: float = FLOOR_HEIGHT_SIGMA_M,
    direction_sigma_deg: float = FLOOR_DIRECTION_SIGMA_DEG,
) -> tuple[np.ndarray, float]:
    """The floor plane ``n . x = d`` that best agrees with a set of stops.

    Each stop gives a point at a known height above the floor and its own up
    direction. The fit minimises both disagreements in units of their sigmas.
    With one stop it returns that stop's direction and height.
    """
    centroids, heights = np.asarray(centroids, float), np.asarray(heights, float)
    normals = np.asarray(normals, float)
    start = normals.sum(axis=0)
    start /= np.linalg.norm(start)
    tangents = np.linalg.svd(start[None])[2][1:]
    sigma_rad = math.radians(direction_sigma_deg)

    def up(tilt):
        n = start + tilt @ tangents
        return n / np.linalg.norm(n)

    def residuals(tilt):
        n = up(tilt)
        offsets = centroids @ n - heights
        # Rotation from n to each stop's up direction, as a vector of that length.
        across = normals - np.outer(normals @ n, n)
        sine = np.linalg.norm(across, axis=1)
        angle = np.arctan2(sine, normals @ n)
        scale = np.divide(angle, sine, out=np.ones_like(sine), where=sine > 1e-12)
        return np.concatenate(((offsets - offsets.mean()) / height_sigma_m,
                               (across * scale[:, None]).ravel() / sigma_rad))

    n = up(least_squares(residuals, np.zeros(2), method="lm", xtol=1e-12).x)
    return n, float(np.mean(centroids @ n - heights))


def evaluate_floor_selection(
    reference: GroundReference,
    stops: Mapping[int, tuple[np.ndarray, np.ndarray]],
    primary: int,
    secondaries: Sequence[int] = (),
    *,
    camera_centres: Mapping[str, np.ndarray],
    height_sigma_m: float = FLOOR_HEIGHT_SIGMA_M,
    direction_sigma_deg: float = FLOOR_DIRECTION_SIGMA_DEG,
) -> dict:
    """Fit the floor to the selected stops and say how every stop relates to it.

    *stops* holds, per period id, the body corners seen and their triangulated
    positions; camera centres are in the same frame. The primary stop sets the
    origin and the X direction, all selected stops the up direction and the floor
    height. A selection with a stop that is not on the fitted floor is refused.

    The reported numbers say how well the stops agree with each other and with the
    camera solve. They are not accuracy figures: an error common to all stops
    (floor offset, body geometry, calibration, a floor that is not level) does not
    show.
    """
    selected = [primary, *secondaries]
    if len(set(selected)) != len(selected):
        raise GroundFrameRefusal("each floor stop can be selected once")
    unknown = [number for number in selected if number not in stops]
    if unknown:
        raise GroundFrameRefusal(
            f"not a usable stationary period: {', '.join(map(str, unknown))}")
    up_body = ground_axes_from_body(reference)[2]
    poses = {}
    for number, (body_points, points) in stops.items():
        rotation, translation, residuals = fit_body_pose(body_points, points)
        poses[number] = {
            "rotation": rotation, "translation": translation,
            "normal": rotation @ up_body,
            # The observed corners and their own mean height, so that a tilt error
            # of the stop's pose is not extrapolated out to the join.
            "centroid": np.mean(points, axis=0),
            "height": reference.join_to_floor_m + float(
                up_body @ (np.mean(body_points, axis=0) - reference.join_body_xyz_m)),
            "rms": float(np.sqrt(np.mean(np.sum(residuals ** 2, axis=1)))),
        }

    def fit(numbers):
        return fit_floor_plane(
            *([poses[number][key] for number in numbers]
              for key in ("centroid", "height", "normal")),
            height_sigma_m=height_sigma_m, direction_sigma_deg=direction_sigma_deg)

    n, d = fit(selected)
    periods = []
    for number, pose in sorted(poses.items()):
        height = float(n @ pose["centroid"]) - d - pose["height"]
        tilt = _angle_deg(n, pose["normal"])
        role = "primary" if number == primary else "floor" if number in secondaries else "unused"
        periods.append({"period_id": number, "role": role, "kind": floor_kind(height, tilt),
                        "height_residual_m": height, "direction_difference_deg": tilt,
                        "rigid_fit_rms_m": pose["rms"]})
    chosen = [row for row in periods if row["role"] != "unused"]
    if any(row["kind"] != "on this floor" for row in chosen):
        # Furthest from the fit first, in the units the fit weighs them with.
        chosen.sort(key=lambda row: -math.hypot(
            row["height_residual_m"] / height_sigma_m,
            row["direction_difference_deg"] / direction_sigma_deg))
        listed = "; ".join(
            f"period {row['period_id']} {row['height_residual_m'] * 100:+.1f} cm, "
            f"{row['direction_difference_deg']:.1f} deg" for row in chosen)
        raise GroundFrameRefusal(
            f"The selected stops are not on one floor. A stop must be within "
            f"{ON_FLOOR_HEIGHT_M * 100:.0f} cm and {ON_FLOOR_TILT_DEG:.0f} deg of the floor "
            f"fitted to all of them; height above it and tilt, furthest first: {listed}. "
            "Leave out the odd stop. Selecting one stop alone shows every other against it.")

    def camera_heights(plane_n, plane_d):
        return np.array([plane_n @ centre - plane_d for centre in camera_centres.values()])

    for row in chosen:
        row["flagged"] = (abs(row["height_residual_m"]) > FLAG_HEIGHT_M
                          or row["direction_difference_deg"] > FLAG_DIRECTION_DEG)
        row["leave_one_out"] = None
        if len(selected) > 1:
            other_n, other_d = fit([x for x in selected if x != row["period_id"]])
            row["leave_one_out"] = {
                "up_change_deg": _angle_deg(n, other_n),
                "largest_camera_height_change_m": float(np.max(np.abs(
                    camera_heights(other_n, other_d) - camera_heights(n, d)))),
            }

    spread = None
    warnings = []
    if len(selected) == 1:
        warnings.append("One stop only: no cross-check.")
    else:
        flat = [poses[x]["centroid"] - (n @ poses[x]["centroid"]) * n for x in selected]
        spread = float(max(np.linalg.norm(a - b) for a in flat for b in flat))
        if spread < MINIMUM_STOP_SPREAD_M:
            warnings.append(f"The stops are within {spread:.2f} m of each other: "
                            "they do not check the floor tilt.")
    for row in chosen:
        if row["flagged"]:
            warnings.append(
                f"Period {row['period_id']} differs from the fitted floor by "
                f"{row['height_residual_m'] * 1000:+.0f} mm and "
                f"{row['direction_difference_deg']:.2f} deg.")

    start = poses[primary]
    join = start["rotation"] @ reference.join_body_xyz_m + start["translation"]
    origin = join - (n @ join - d) * n
    leg = start["rotation"] @ ground_axes_from_body(reference)[0]
    x_axis = leg - (leg @ n) * n
    x_axis /= np.linalg.norm(x_axis)
    rotation = np.vstack((x_axis, np.cross(n, x_axis), n))
    return {
        "plane": {"n": n.tolist(), "d": d, "height_sigma_m": height_sigma_m,
                  "direction_sigma_deg": direction_sigma_deg},
        "T_ground_from_parent": {"R": rotation.tolist(), "t": (-rotation @ origin).tolist()},
        "stops": chosen,
        "periods": periods,
        "stop_spread_m": spread,
        "warnings": warnings,
    }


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
