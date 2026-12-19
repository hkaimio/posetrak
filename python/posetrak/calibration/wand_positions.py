# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Camera positions from a few resting positions of the wand and the scene's fixed markers.

The wand solve of ``wand_extrinsics`` holds out wand positions to check itself and needs
ten or more. With only a few, the scene's own markers carry the cameras' overlap instead:
one wand position, lying on the floor, is the world frame and the scale, and the corners of
the other positions and of every marker that never moves are free points of the ordinary
bundle adjustment. The remaining wand positions are not used to define the floor, so their
tilt and height above it are an independent check that the first one lay flat.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np

from app.setup.extrinsics_solver import (
    CamCalibState, CalibResult, _undistort_pts, run_calibration, triangulate_dlt)
from posetrak.calibration.marker_domain import ControlPoint, MarkerGroup, ObsPoint
from posetrak.calibration.wand_extrinsics import WandAnalysisCancelled, WandCalibrationRefusal
from posetrak.calibration.wand_ground_frame import (
    GroundReference, fit_body_pose, ground_axes_from_body)

SAMPLE_STEP_S = 0.2
# A resting wand's corners repeat within about 2 px at 3840x2160.
STILL_PX = 3.0
MINIMUM_REST_S = 2.0
_SETTLE_S = 0.5  # trimmed from both ends of a rest
_MINIMUM_SAMPLES = 5


@dataclass(frozen=True)
class Rest:
    """One resting position of the wand."""

    start_s: float
    end_s: float
    corners: Mapping[tuple[str, str], np.ndarray]  # (camera, marker) -> 4x2 pixels

    @property
    def cameras(self):
        return sorted({camera for camera, _ in self.corners})


@dataclass(frozen=True)
class PositionsSolve:
    calibration: CalibResult
    rests: tuple[Rest, ...]
    anchor: int                     # index into rests of the position that sets the floor
    scene_markers: tuple[str, ...]  # marker ids used as fixed points of the room
    fit_px: dict[str, float]        # camera label -> mean reprojection error
    floor_check: tuple[tuple[int, float, float], ...]  # (rest index, tilt deg, height m)


def _median(rows):
    if len(rows) < _MINIMUM_SAMPLES:
        return None
    values = np.array(rows)
    if values.std(axis=0).max() >= STILL_PX:
        return None
    return np.median(values, axis=0)


def find_rests(samples, wand_ids) -> list[Rest]:
    """Intervals of at least ``MINIMUM_REST_S`` in which the wand does not move.

    *samples* maps a camera to ``(time_s, marker_id, 4x2 corners)`` rows.
    """
    motion: dict[int, list[float]] = {}
    for rows in samples.values():
        last = {}
        for time_s, marker, corners in sorted(rows, key=lambda r: r[0]):
            if marker not in wand_ids:
                continue
            before = last.get(marker)
            last[marker] = (time_s, corners)
            if before is not None and time_s - before[0] < 1.5 * SAMPLE_STEP_S:
                moved = np.linalg.norm(corners - before[1], axis=1).max()
                motion.setdefault(round(time_s / SAMPLE_STEP_S), []).append(moved)
    still = sorted(k for k, moved in motion.items() if np.median(moved) < STILL_PX)
    runs: list[list[int]] = []
    for k in still:
        if runs and k - runs[-1][1] <= 2:  # one noisy sample does not end a rest
            runs[-1][1] = k
        else:
            runs.append([k, k])
    rests = []
    for first, last_bin in runs:
        start, end = first * SAMPLE_STEP_S, (last_bin + 1) * SAMPLE_STEP_S
        if end - start < MINIMUM_REST_S:
            continue
        corners = {}
        for camera, rows in samples.items():
            for marker in wand_ids:
                value = _median([c for t, m, c in rows
                                 if m == marker and start + _SETTLE_S <= t < end - _SETTLE_S])
                if value is not None:
                    corners[camera, marker] = value
        if corners:
            rests.append(Rest(start, end, corners))
    return rests


def fixed_markers(samples, wand_ids) -> dict[tuple[str, str], np.ndarray]:
    """Corners of the markers other than the wand's that a camera sees in one place."""
    frames = max((len({t for t, _, _ in rows}) for rows in samples.values()), default=0)
    found = {}
    for camera, rows in samples.items():
        for marker in {m for _, m, _ in rows} - set(wand_ids):
            seen = [c for _, m, c in rows if m == marker]
            if len(seen) >= max(_MINIMUM_SAMPLES, frames // 10) and (value := _median(seen)) is not None:
                found[camera, marker] = value
    return found


def _points(corners):
    return {i: ObsPoint(0, float(x), float(y)) for i, (x, y) in enumerate(corners)}


def solve_positions(cameras, body_corners, ground: GroundReference, samples,
                    cancel_event=None) -> PositionsSolve:
    """Place *cameras* (``WandCameraInput``) from marker corners sampled over one interval."""
    body = {str(m): np.asarray(c, dtype=float) for m, c in body_corners.items()}
    labels = [c.label for c in cameras]
    rests = find_rests(samples, set(body))
    if not rests:
        raise WandCalibrationRefusal(
            f"the wand does not rest for {MINIMUM_REST_S:g} s anywhere in this range")
    # The position that sets the world frame must give every camera a first pose.
    complete = [i for i, rest in enumerate(rests) if rest.cameras == sorted(labels)]
    if not complete:
        best = max(rests, key=lambda rest: len(rest.cameras))
        raise WandCalibrationRefusal(
            "no resting position of the wand is seen by every camera; "
            f"{', '.join(sorted(set(labels) - set(best.cameras)))} misses the best one "
            f"({best.start_s:.1f}-{best.end_s:.1f} s). Untick that camera or widen the range.")
    anchor = max(complete, key=lambda i: len(rests[i].corners))
    rotation = ground_axes_from_body(ground)

    def world(points):
        return (points - ground.join_body_xyz_m) @ rotation.T + [0, 0, ground.join_to_floor_m]

    fixed: dict[tuple[str, int], ControlPoint] = {}
    groups: dict[tuple[int, str], MarkerGroup] = {}
    for index, rest in enumerate(rests):
        for (camera, marker), corners in rest.corners.items():
            if index != anchor:
                groups.setdefault((index, marker), MarkerGroup(f"rest{index}_{marker}")
                                  ).obs[camera] = _points(corners)
                continue
            for corner, (x, y) in enumerate(corners):
                point = fixed.setdefault((marker, corner), ControlPoint(
                    f"wand_{marker}_{corner}", world_xyz=world(body[marker][corner])))
                point.obs[camera] = ObsPoint(0, float(x), float(y))
    scene = fixed_markers(samples, set(body))
    shared = {m for _, m in scene if sum((c, m) in scene for c in labels) >= 2}
    for (camera, marker), corners in scene.items():
        if marker in shared:
            groups.setdefault((-1, marker), MarkerGroup(f"scene_{marker}")
                              ).obs[camera] = _points(corners)

    states = [CamCalibState(c.label, c.label, np.asarray(c.K), np.asarray(c.K_orig),
                            np.asarray(c.distortion), c.fisheye, calib_id=c.intrinsics_id)
              for c in cameras]
    result = run_calibration(states, control_points=list(fixed.values()),
                             marker_groups=list(groups.values()), cp_only=True,
                             cancel_event=cancel_event)
    if result.unsolved or any(s.R is None for s in states):
        missing = result.unsolved or [s.label for s in states if s.R is None]
        raise WandCalibrationRefusal(f"solver left cameras unplaced: {', '.join(missing)}")
    by_label = {s.label: s for s in states}
    fit = {s.label: float((result.cp_reprojection_errors.get(s.video_id) or {})["mean"])
           for s in states}

    check = []
    up_body = rotation[2]
    for index, rest in enumerate(rests):
        if index == anchor:
            continue
        measured, source = [], []
        for marker, corners in body.items():
            for corner in range(4):
                seen = {camera: _undistort_pts(
                    np.asarray(c[corner:corner + 1], dtype=np.float32), by_label[camera])[0]
                    for (camera, m), c in rest.corners.items() if m == marker}
                if len(seen) < 2:
                    continue
                point = triangulate_dlt(seen, by_label)
                if point is not None:
                    measured.append(point)
                    source.append(corners[corner])
        if len(source) < 6:
            continue
        r, t, _ = fit_body_pose(np.array(source), np.array(measured))
        up = r @ up_body
        floor_point = r @ (ground.join_body_xyz_m - ground.join_to_floor_m * up_body) + t
        check.append((index, float(np.degrees(np.arccos(np.clip(up[2], -1, 1)))),
                      float(floor_point[2])))
    return PositionsSolve(result, tuple(rests), anchor,
                          tuple(sorted(shared, key=int)), fit, tuple(check))


def sample_markers(path, ledger_frames, times, dictionary, video_id, cancel_event=None):
    """``(time_s, marker_id, corners)`` rows of the frames in *times* ({ordinal: time_s})."""
    import av

    from posetrak.analysis.native_video import frame_rotation, rotate
    from posetrak.calibration.fiducial_markers import ArucoDetector

    detector = ArucoDetector(dictionary)
    wanted = {int(ledger_frames[o].pts): (o, t) for o, t in times.items()}
    rows = []
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        container.seek(min(wanted), stream=stream, backward=True, any_frame=False)
        last = max(wanted)
        for frame in container.decode(stream):
            if cancel_event is not None and cancel_event.is_set():
                raise WandAnalysisCancelled("Wand analysis was cancelled.")
            if frame.pts in wanted:
                ordinal, time_s = wanted.pop(frame.pts)
                image = rotate(frame.to_ndarray(format="bgr24"),
                               frame_rotation(container, stream, frame, path))
                for found in detector.detect(image, video_id, ordinal):
                    corners = sorted(found.corners, key=lambda c: c.corner_index)
                    rows.append((time_s, str(found.marker_id),
                                 np.array([[c.px, c.py] for c in corners], dtype=float)))
            if frame.pts is not None and frame.pts >= last:
                break
    return rows


def analyze_wand_positions(session, registry, *, capture_id, sync_config_id, body_yaml,
                           start_s, end_s, camera_labels: Sequence[str] | None = None,
                           cancel_event=None, progress=lambda message: None):
    """``(PositionsSolve, {camera label: camera_instances.id})`` for ``[start_s, end_s)``."""
    import yaml

    from app.setup.box_video import _load_intrinsics
    from app.setup.fiducial_markers import load_marker_body_yaml
    from posetrak.calibration.wand_extrinsics import WandCameraInput, _validate_solve_range
    from posetrak.calibration.wand_ground_frame import validate_ground_reference
    from posetrak.db.db import check_video_calibration_orientation, resolve_path
    from posetrak.db.sync_repository import SyncConfigRepository

    if start_s is None or end_s is None:
        raise WandCalibrationRefusal("give the range of shared time that holds the wand positions")
    _validate_solve_range(start_s, end_s)
    ground = validate_ground_reference((yaml.safe_load(body_yaml) or {}).get("ground_reference"))
    target = load_marker_body_yaml(body_yaml, rig_id="wand")
    dictionary = (yaml.safe_load(body_yaml)["markers"][0])["dictionary"]
    clock = SyncConfigRepository(session).load_policy(sync_config_id).clock()
    rows = session.execute(
        "SELECT cv.id,ci.id,ci.label,cv.file_path,"
        "coalesce(cv.intrinsics_calibration_id,cm.default_intrinsics_calibration_id) "
        "FROM capture_videos cv JOIN camera_instances ci ON ci.id=cv.camera_instance_id "
        "LEFT JOIN camera_modes cm ON cm.id=cv.camera_mode_id WHERE cv.shot_id=?",
        (capture_id,)).fetchall()
    by_label = {r[2]: r for r in rows}
    labels = sorted(camera_labels or by_label)
    if len(labels) < 3:
        raise WandCalibrationRefusal("at least three cameras are required")

    cameras, jobs = [], []
    for label in labels:
        video_id, instance_id, _, file_path, intrinsics_id = by_label[label]
        if not intrinsics_id:
            raise WandCalibrationRefusal(f"camera {label} has no intrinsics calibration")
        k = _load_intrinsics(session, intrinsics_id)
        cameras.append(WandCameraInput(label, instance_id, k["K"], k["K_orig"], k["dist"],
                                       intrinsics_id, provisional=True, fisheye=k["fisheye"]))
        path = resolve_path(file_path, registry)
        if not path.is_file():
            raise WandCalibrationRefusal(f"video file is missing for {label}: {path}")
        check_video_calibration_orientation(session, video_id, path)
        times, previous = {}, None
        for frame in clock.videos[video_id].ledger.frames:
            estimate = clock.time_for_frame(clock.address(video_id, frame.ordinal))
            if (estimate.usable and start_s <= estimate.time_s < end_s
                    and (previous is None or estimate.time_s - previous >= SAMPLE_STEP_S - 1e-3)):
                times[frame.ordinal] = previous = estimate.time_s
        if not times:
            raise WandCalibrationRefusal(f"camera {label} has no timed frames in this range")
        jobs.append((label, path, clock.videos[video_id].ledger.frames, times, video_id))

    def scan(job):
        label, path, frames, times, video_id = job
        progress(f"Reading {label} ({len(times)} frames)")
        return label, sample_markers(path, frames, times, dictionary, video_id, cancel_event)

    with ThreadPoolExecutor(max_workers=min(3, len(jobs))) as pool:
        samples = dict(pool.map(scan, jobs))
    progress("Solving the camera positions")
    solve = solve_positions(cameras, target.marker_corners, ground, samples, cancel_event)
    return solve, {c.label: c.camera_instance_id for c in cameras}
