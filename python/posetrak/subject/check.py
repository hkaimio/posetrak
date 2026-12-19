# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""Does a calibration trial contain what the calibration fits need?

The person's pose keypoints are triangulated frame by frame and the joint angles read from the
points, with no skeleton and no tracking run. The world frame's z axis is taken as vertical. A part
that is missing is reported in words; nothing is refused. Optional parts never fail.
"""

from __future__ import annotations

import sqlite3
import time
from dataclasses import asdict, dataclass

import numpy as np

from app.setup.extrinsics_solver import _proj_matrix, _undistort_pts
from posetrak.calibration.session_cameras import load_camera_states
from posetrak.db.observation_merge import apply_edit
from posetrak.subject.calibrations import add_result
from posetrak.subject.triangulate import reprojection_errors, robust_triangulate

RATE_HZ = 30.0          # moments per second the keypoints are sampled at
GATE_PX = 50.0          # reprojection gate of the triangulation, undistorted pixels
MAX_GAP_S = 0.2         # a held pose may drop out for this long
KEYPOINT_CAMERAS = 3    # cameras a keypoint should be seen by
HANDS_SHARE = 0.5       # share of frames with both hands seen for the hands to count as found
# a camera is flagged when its median reprojection error is over this many times the median of the others
CAMERA_ERROR_RATIO = 2.0

# joint: name in the SOMA-77 and in the COCO-133 manifest
JOINTS = {
    "l_shoulder": ("LeftArm", "left_shoulder"), "r_shoulder": ("RightArm", "right_shoulder"),
    "l_elbow": ("LeftForeArm", "left_elbow"), "r_elbow": ("RightForeArm", "right_elbow"),
    "l_wrist": ("LeftHand", "left_wrist"), "r_wrist": ("RightHand", "right_wrist"),
    "l_hip": ("LeftLeg", "left_hip"), "r_hip": ("RightLeg", "right_hip"),
    "l_knee": ("LeftShin", "left_knee"), "r_knee": ("RightShin", "right_knee"),
    "l_ankle": ("LeftFoot", "left_ankle"), "r_ankle": ("RightFoot", "right_ankle"),
    "l_eye": ("LeftEye", "left_eye"), "r_eye": ("RightEye", "right_eye"),
    "l_finger": ("LeftHandIndex3", "left_index_3"), "r_finger": ("RightHandIndex3", "right_index_3"),
}
BODY = tuple(j for j in JOINTS if not j.endswith(("eye", "finger")))
UP = np.array([0.0, 0.0, 1.0])


@dataclass
class Part:
    name: str
    required: bool
    ok: bool            # an optional part that is ok was found
    value: str          # what was measured, with the threshold
    missing: str = ""   # for a required part that fails: what is missing, in words


@dataclass
class Check:
    trial_id: str
    subject_id: str
    parts: list[Part]
    cameras: dict[str, float]    # camera label -> share of frames with the whole person detected
    keypoints: dict[str, float]  # joint -> share of frames seen by KEYPOINT_CAMERAS or more
    frames: int
    seconds: float               # wall time of the check
    reprojection_px: dict[str, float]  # camera label -> median error of its limb keypoints
    warnings: list[str]          # things to look at, in words; they fail nothing
    id: str | None = None        # subject_calibrations.id once stored

    @property
    def failed(self) -> list[str]:
        return [p.name for p in self.parts if p.required and not p.ok]


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def pose_sequence(conn: sqlite3.Connection, trial: sqlite3.Row, subject_id: str) -> sqlite3.Row:
    """The person's pose sequence for the trial: one detected for the trial itself, else one of the
    capture that covers its range; the newest of those."""
    row = conn.execute(
        "SELECT s.id, s.time_start_s, s.time_end_s, s.pixels_are_undistorted, s.detection_run_id, "
        "       sp.person_id, d.pose_conf_threshold "
        "FROM pose_observation_sequences s "
        "JOIN sequence_persons sp ON sp.sequence_id = s.id AND ? IN (sp.subject_id, sp.capture_person_id) "
        "LEFT JOIN detection_runs d ON d.id = s.detection_run_id "
        "WHERE s.shot_id = ? AND (d.trial_id = ? OR (s.time_start_s <= ? AND s.time_end_s >= ?)) "
        "ORDER BY d.trial_id IS ? DESC, d.created_at DESC, s.rowid DESC LIMIT 1",
        (subject_id, trial["capture_id"], trial["id"], trial["time_start_s"], trial["time_end_s"],
         trial["id"])).fetchone()
    if row is None:
        raise ValueError("no pose detection of this person covers the trial; run pose detection on it first")
    return row


def _load_pixels(conn, sequence, names: dict[str, int], camera_ids: list[str], states, times: np.ndarray):
    """(xy (T, C, J, 2) undistorted pixels, confidence (T, C, J)) at *times*, NaN / 0 where not seen."""
    xy = np.full((len(times), len(camera_ids), len(JOINTS), 2), np.nan)
    conf = np.zeros(xy.shape[:3])
    cols = [(j, names[n]) for j, n in enumerate(JOINTS) if n in names]
    key = (sequence["id"], sequence["person_id"], float(times[0]) - 1.0, float(times[-1]) + 1.0)
    for c, camera in enumerate(camera_ids):
        rows = conn.execute(
            "SELECT video_frame, timestamp_s, kp_blob FROM pose_observations WHERE sequence_id = ? "
            "AND person_id = ? AND timestamp_s >= ? AND timestamp_s <= ? AND camera_instance_id = ? "
            "AND source = 'body' ORDER BY timestamp_s", (*key, camera)).fetchall()
        if not rows:
            continue
        edits = {r["video_frame"]: r for r in conn.execute(
            "SELECT video_frame, kp_blob, kp_mask FROM pose_observation_edits "
            "WHERE sequence_id = ? AND camera_instance_id = ?", (sequence["id"], camera))}
        ts = np.array([r["timestamp_s"] for r in rows])
        index = np.searchsorted(ts, times).clip(max=len(ts) - 1)
        previous = (index - 1).clip(min=0)
        index = np.where(np.abs(ts[previous] - times) < np.abs(ts[index] - times), previous, index)
        for t in np.flatnonzero(np.abs(ts[index] - times) <= 0.5 / RATE_HZ):
            row = rows[index[t]]
            kp = np.frombuffer(row["kp_blob"], "<f4").reshape(-1, 3).astype(float)
            if edit := edits.get(row["video_frame"]):
                kp = apply_edit(kp, np.frombuffer(edit["kp_blob"], "<f4").reshape(-1, 3), edit["kp_mask"])
            for j, k in cols:
                xy[t, c, j] = kp[k, :2]
                conf[t, c, j] = kp[k, 2]
        if not sequence["pixels_are_undistorted"]:
            seen = np.isfinite(xy[:, c, :, 0])
            if seen.any():
                xy[:, c][seen] = _undistort_pts(xy[:, c][seen], states[camera])
    return xy, conf


def _joint_names(conn, sequence_id: str) -> dict[str, int]:
    """{joint: keypoint index in the body blob} from the sequence's manifest."""
    rows = conn.execute("SELECT keypoint_idx, name FROM pose_sequence_keypoints "
                        "WHERE sequence_id = ? AND obs_source = 'body'", (sequence_id,)).fetchall()
    by_name = {r["name"].split(":", 1)[-1]: r["keypoint_idx"] for r in rows}
    found = {j: by_name[n] for j, names in JOINTS.items() for n in names if n in by_name}
    if not set(BODY) <= set(found):
        raise ValueError("the pose sequence does not name the limb joints; detect it again with a current "
                         "pose model")
    return found


# ---------------------------------------------------------------------------
# Angles and parts
# ---------------------------------------------------------------------------

def _unit(v: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        return v / np.linalg.norm(v, axis=-1, keepdims=True)


def _angle(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.degrees(np.arccos(np.clip(np.sum(_unit(a) * _unit(b), -1), -1.0, 1.0)))


def _yaw(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Signed angle in degrees about the vertical from direction *a* to direction *b*."""
    cross = a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]
    return np.degrees(np.arctan2(cross, a[..., 0] * b[..., 0] + a[..., 1] * b[..., 1]))


def _smooth(x: np.ndarray, width: int = 5) -> np.ndarray:
    """Running median over the first axis that ignores NaN; NaN where the whole window is."""
    padded = np.pad(x, [(width // 2, width // 2)] + [(0, 0)] * (x.ndim - 1), constant_values=np.nan)
    windows = np.sort(np.lib.stride_tricks.sliding_window_view(padded, width, axis=0), axis=-1)  # NaN last
    count = np.isfinite(windows).sum(-1)
    low = np.take_along_axis(windows, np.maximum(count - 1, 0)[..., None] // 2, -1)[..., 0]
    high = np.take_along_axis(windows, (count // 2)[..., None], -1)[..., 0]
    return (low + high) / 2


def _spread(x: np.ndarray) -> float:
    """Range of an angle, without its most extreme 1 % at each end; 0 without values."""
    x = x[np.isfinite(x)]
    return float(np.percentile(x, 99) - np.percentile(x, 1)) if len(x) else 0.0


def _high(x: np.ndarray) -> float:
    x = x[np.isfinite(x)]
    return float(np.percentile(x, 99)) if len(x) else 0.0


def _longest_s(mask: np.ndarray) -> float:
    """Longest stretch of true values in seconds, gaps up to MAX_GAP_S bridged."""
    index = np.flatnonzero(mask)
    if not len(index):
        return 0.0
    breaks = np.flatnonzero(np.diff(index) > 1 + MAX_GAP_S * RATE_HZ) + 1
    return max((run[-1] - run[0] + 1) / RATE_HZ for run in np.split(index, breaks))


def _episodes(angle: np.ndarray, below: float, margin: float = 10.0) -> int:
    """Times *angle* goes below *below*, counted again only after it rose *margin* above it."""
    count, inside = 0, False
    for value in angle[np.isfinite(angle)]:
        if not inside and value < below:
            count, inside = count + 1, True
        elif inside and value > below + margin:
            inside = False
    return count


def measure_parts(points: dict[str, np.ndarray], hands_share: float | None = None) -> list[Part]:
    """The trial's parts from triangulated joint positions {joint: (T, 3) metres, z up} at RATE_HZ."""
    p = points
    sides = ("l", "r")
    down = -UP
    pelvis, chest = (p["l_hip"] + p["r_hip"]) / 2, (p["l_shoulder"] + p["r_shoulder"]) / 2
    trunk = chest - pelvis
    hip_line, shoulder_line = p["l_hip"] - p["r_hip"], p["l_shoulder"] - p["r_shoulder"]
    left = _unit(hip_line * [1, 1, 0])
    forward = np.cross(left, UP)

    arm = {s: _angle(p[f"{s}_elbow"] - p[f"{s}_shoulder"], down) for s in sides}
    elbow = {s: _angle(p[f"{s}_shoulder"] - p[f"{s}_elbow"], p[f"{s}_wrist"] - p[f"{s}_elbow"]) for s in sides}
    knee = {s: _angle(p[f"{s}_hip"] - p[f"{s}_knee"], p[f"{s}_ankle"] - p[f"{s}_knee"]) for s in sides}
    flexion = _angle(trunk, UP)

    parts = []

    def part(name, required, ok, value, missing=""):
        parts.append(Part(name, required, bool(ok), value, "" if ok or not required else missing))

    held = _longest_s((arm["l"] > 70) & (arm["r"] > 70))
    part("t-pose", True, held >= 2.0, f"both arms above 70° from hanging for {held:.1f} s (2 s needed)",
         "no T-pose: hold both arms out for 3 s")

    heading = np.degrees(np.arctan2(forward[:, 1], forward[:, 0]))
    seconds = np.histogram(heading[np.isfinite(heading)], bins=8, range=(-180, 180))[0] / RATE_HZ
    covered = int((seconds >= 0.5).sum())
    share = seconds.max() / seconds.sum() if seconds.sum() else 0.0
    part("turn", True, covered == 8,
         f"{covered} of 8 heading sectors for 0.5 s or more (8 needed); {share:.0%} of the time in one",
         f"no turn: the person faced one way for {share:.0%} of the trial; turn slowly through a full circle")

    both = np.maximum(knee["l"], knee["r"])  # NaN unless both knees are known
    bends = _episodes(both, 120.0)
    lowest = float(np.nanmin(both)) if np.isfinite(both).any() else 180.0
    part("knee bend", True, bends >= 2,
         f"{bends} bends of both knees below 120° (2 needed); lowest {lowest:.0f}°",
         "no knee bends: bend both knees slowly three times, below 120°")

    elbows = min(_spread(elbow[s]) for s in sides)
    shoulders = min(_spread(arm[s]) for s in sides)
    part("arm movement", True, elbows > 60 and shoulders > 90,
         f"elbow range {elbows:.0f}° (over 60°), shoulder elevation range {shoulders:.0f}° (over 90°), "
         "the smaller of the two arms",
         "too little arm movement: circle both arms and bend both elbows")

    part("trunk bend", True, _high(flexion) > 30, f"trunk {_high(flexion):.0f}° from upright (over 30°)",
         "no trunk bend: bend and twist the trunk")

    if hands_share is not None:
        part("hands", False, hands_share >= HANDS_SHARE,
             f"both hands seen by {KEYPOINT_CAMERAS} cameras in {hands_share:.0%} of the frames")

    straight = (knee["l"] > 150) & (knee["r"] > 150)
    rolled = _longest_s((flexion > 70) & straight)
    part("roll-down", False, rolled >= 0.3, f"trunk over 70° with straight knees for {rolled:.1f} s")

    def turned(angle):  # how far the angle goes to each side
        angle = angle[np.isfinite(angle)]
        return (float(np.percentile(angle, 99)), float(-np.percentile(angle, 1))) if len(angle) else (0.0, 0.0)

    trunk_turn = turned(_yaw(hip_line, shoulder_line))
    neck = turned(_yaw(shoulder_line, p["l_eye"] - p["r_eye"]))
    part("head and trunk turns", False, min(neck) > 60 and min(trunk_turn) > 30,
         f"neck {neck[0]:.0f}° / {neck[1]:.0f}° (over 60°), trunk against pelvis "
         f"{trunk_turn[0]:.0f}° / {trunk_turn[1]:.0f}° (over 30°)")

    kicks = []
    for s, outward in (("l", left), ("r", -left)):
        thigh = p[f"{s}_knee"] - p[f"{s}_hip"]
        ahead, aside = np.sum(thigh * forward, 1), np.sum(thigh * outward, 1)
        below = -thigh[:, 2]
        other = "r" if s == "l" else "l"
        standing = knee[other] > 140  # a squat flexes both hips and is no kick
        kicks.append([_high(np.where(standing, np.degrees(np.arctan2(ahead, below)), np.nan)),
                      _high(np.degrees(np.arctan2(-ahead, below))),
                      _high(np.degrees(np.arctan2(aside, below)))])
    flex, extend, abduct = (min(k[i] for k in kicks) for i in range(3))
    part("kicks", False, flex > 60 and extend > 15 and abduct > 30,
         f"hip flexion {flex:.0f}° (over 60°), extension {extend:.0f}° (over 15°), abduction {abduct:.0f}° "
         "(over 30°), the smaller of the two legs")
    return parts


def camera_warnings(errors: dict[str, float]) -> list[str]:
    """Cameras whose median reprojection error stands out from the others': a wrong camera calibration."""
    found = []
    for camera, error in errors.items():
        others = [e for other, e in errors.items() if other != camera]
        if len(others) >= 2 and error > CAMERA_ERROR_RATIO * np.median(others):
            found.append(f"{camera}: keypoints reproject at {error:.0f} px, the other cameras at "
                         f"{np.median(others):.0f} px (median); check this camera's calibration")
    return found


# ---------------------------------------------------------------------------
# The check
# ---------------------------------------------------------------------------

def check_trial(conn: sqlite3.Connection, trial_id: str, subject_id: str, *, store: bool = True) -> Check:
    """Check the trial for one person and, with *store*, add it as a 'check' result."""
    started = time.perf_counter()
    trial = conn.execute("SELECT * FROM trials WHERE id = ?", (trial_id,)).fetchone()
    if trial is None:
        raise ValueError(f"trial not found: {trial_id!r}")
    sequence = pose_sequence(conn, trial, subject_id)
    t0 = trial["time_start_s"] if trial["time_start_s"] is not None else sequence["time_start_s"]
    t1 = trial["time_end_s"] if trial["time_end_s"] is not None else sequence["time_end_s"]
    times = np.arange(t0, t1, 1.0 / RATE_HZ)
    if len(times) < 2:
        raise ValueError("the trial has no length")
    states = load_camera_states(conn, trial["capture_id"])
    camera_ids = sorted(states)
    names = _joint_names(conn, sequence["id"])
    xy, conf = _load_pixels(conn, sequence, names, camera_ids, states, times)
    threshold = sequence["pose_conf_threshold"] if sequence["pose_conf_threshold"] is not None else 0.3
    seen = np.isfinite(xy[..., 0]) & (conf >= threshold)
    if not seen.any():
        raise ValueError("the pose detection has no keypoints of this person in the trial's range")

    P = np.stack([_proj_matrix(states[c]) for c in camera_ids])
    joints = list(JOINTS)
    raw = {name: robust_triangulate(xy[:, :, j], seen[:, :, j], P, GATE_PX) for j, name in enumerate(joints)}
    points = {name: _smooth(x) for name, x in raw.items()}

    body = [joints.index(j) for j in BODY]
    labels = dict(conn.execute("SELECT id, label FROM camera_instances").fetchall())
    # (T x joints, C): each camera's distance from the point, also where the triangulation dropped it
    error = np.concatenate([np.where(seen[:, :, j] & np.isfinite(raw[joints[j]][:, :1]),
                                     reprojection_errors(raw[joints[j]], xy[:, :, j], P), np.nan) for j in body])
    reprojection = {labels.get(c, c): float(np.median(e[np.isfinite(e)]))
                    for c, e in zip(camera_ids, error.T) if np.isfinite(e).any()}
    cameras = {labels.get(c, c): float(seen[:, i, body].all(1).mean()) for i, c in enumerate(camera_ids)}
    keypoints = {j: float((seen[:, :, joints.index(j)].sum(1) >= KEYPOINT_CAMERAS).mean())
                 for j in JOINTS if j in names}
    hands = None
    if {"l_finger", "r_finger"} <= set(names):
        counts = seen[:, :, [joints.index("l_finger"), joints.index("r_finger")]].sum(1)
        hands = float((counts >= KEYPOINT_CAMERAS).all(1).mean())

    result = Check(trial_id, subject_id, measure_parts(points, hands), cameras, keypoints, len(times),
                   time.perf_counter() - started, reprojection, camera_warnings(reprojection))
    if store:
        method = {"sequence_id": sequence["id"], "rate_hz": RATE_HZ, "gate_px": GATE_PX,
                  "confidence_threshold": threshold, "start_s": float(t0), "end_s": float(t1)}
        metrics = {"parts": [asdict(p) for p in result.parts], "cameras": cameras, "keypoints": keypoints,
                   "frames": result.frames, "seconds": result.seconds,
                   "reprojection_px": reprojection, "warnings": result.warnings}
        result.id = add_result(conn, subject_id, trial_id, "check", method=method,
                               metrics=metrics,
                               pose_detection_run_id=sequence["detection_run_id"])
    return result
