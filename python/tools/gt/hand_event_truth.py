# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""hand_event_truth.py — a tracking run's hands against the dot truth at hand events.

Measures whether a change to the tracker or the skeleton brings the hands closer to where the
reflective dots say they are in claps and other contacts. Given a session, a tracking run, a dot
truth set (labelled wrist and knuckle dot tracklets around the hand events) and the dot placement
set on the run's skeleton:

1. Undistorts the labelled dot detections as ``Camera::undistort`` does: normalise with the
   distorted-image matrix (``matrix_original``), remove every distortion coefficient iteratively,
   apply the undistorted-image matrix.
2. Triangulates each labelled slot per 120 Hz time bucket from every camera that has it, dropping a
   camera that reprojects more than ``DOT_GATE_PX`` off while more than two remain.
3. Places each slot on the run's skeleton: the joint frame of its bone from the run's smoothed states
   (forward kinematics), times the placement offset.
4. At each event: the observed and tracked distance of every left-to-right dot pair, how far each
   tracked dot is from its observed one, and the rotation that takes a side's tracked dots onto the
   observed ones (three or more dots of that side). An observed dot is the median of the five
   buckets centred on the event, because single triangulations are noisy; a tracked dot is the
   run's smoothed state at the event's own step. Over the whole run: how far the tracked body sits toward the person's left of the triangulated body
   keypoints (midpoints of left/right keypoint pairs; the person's left is the horizontal direction
   from the right to the left hip joint, world z up).

Distances between dots are the firmer measure: a derived wrist joint moves several centimetres when
one wrist dot is mistaken for the other.

The truth is a truth set of the session (id, unique id prefix or name) or a truth file in the format
of :mod:`posetrak.markers.evaluate` (``posetrak markers freeze`` stores one). Prints a table and,
with ``--json``, writes the figures.

Usage:
    python python/tools/gt/hand_event_truth.py /path/to/session.db --run 2158e3c4 \\
        --truth "hand events" --placements eb81acd2 --json /path/to/out.json
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from posetrak.markers.tracklets import collect_tracklets  # noqa: E402
from posetrak.subject.triangulate import robust_triangulate  # noqa: E402

BUCKETS_PER_S = 120                 # the tracker's step; cameras are bucketed to the nearest step
MEDIAN_BUCKETS = 5                  # buckets per event median
DOT_GATE_PX = 10.0                  # a labelled dot further than this from the others' point is dropped
KEYPOINT_GATE_PX = 30.0             # body keypoints: noise is 30-55 px, a mis-detection is far more
KEYPOINT_MIN_CONF = 0.3
SHIFT_PAIRS = (("LeftLeg", "RightLeg"), ("LeftShoulder", "RightShoulder"), ("LeftArm", "RightArm"),
               ("LeftForeArm", "RightForeArm"), ("LeftHand", "RightHand"))
UNDISTORT_CRITERIA = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 50, 1e-12)


# --- pure parts ------------------------------------------------------------------------------------

def undistort(points: np.ndarray, K_orig: np.ndarray, dist: np.ndarray, K: np.ndarray,
              fisheye: bool = False) -> np.ndarray:
    """Distorted pixels (N, 2) to undistorted pixels of matrix *K*, as ``Camera::undistort``."""
    p = np.asarray(points, float).reshape(-1, 1, 2)
    if len(p) == 0:
        return p.reshape(0, 2)
    if fisheye:
        return cv2.fisheye.undistortPoints(p, K_orig, dist, None, K, criteria=UNDISTORT_CRITERIA).reshape(-1, 2)
    return cv2.undistortPointsIter(p, K_orig, np.asarray(dist, float), None, K, UNDISTORT_CRITERIA).reshape(-1, 2)


def triangulate_slots(sightings: dict[str, dict[int, dict[int, np.ndarray]]], P: np.ndarray,
                      gate_px: float = DOT_GATE_PX) -> dict[str, dict[int, np.ndarray]]:
    """{slot: {bucket: {camera index: undistorted xy}}} to {slot: {bucket: world point}}, for the
    buckets two cameras agree on."""
    out = {}
    for slot, by_bucket in sightings.items():
        buckets = sorted(by_bucket)
        xy = np.full((len(buckets), len(P), 2), np.nan)
        for i, b in enumerate(buckets):
            for ci, uv in by_bucket[b].items():
                xy[i, ci] = uv
        use = np.isfinite(xy[..., 0])
        X = robust_triangulate(np.nan_to_num(xy), use, P, gate_px)
        out[slot] = {b: X[i] for i, b in enumerate(buckets) if np.isfinite(X[i, 0])}
    return out


def side(slot: str) -> str | None:
    return slot[-1] if slot[-2:] in ("_L", "_R") else None


def median_point(track: dict[int, np.ndarray], buckets: range) -> np.ndarray | None:
    found = [track[b] for b in buckets if b in track]
    return np.median(found, axis=0) if found else None


def event_measures(observed: dict[str, dict[int, np.ndarray]], tracked: dict[str, dict[int, np.ndarray]],
                   t_event: float) -> dict:
    """Figures of one event from observed and tracked slot tracks ({slot: {bucket: point}}): observed
    dots are the median of :data:`MEDIAN_BUCKETS` buckets centred on *t_event*, tracked ones the
    bucket of *t_event*. Lengths in cm."""
    centre = round(t_event * BUCKETS_PER_S)
    window = range(centre - MEDIAN_BUCKETS // 2, centre + MEDIAN_BUCKETS // 2 + 1)
    obs = {s: p for s in observed if (p := median_point(observed[s], window)) is not None}
    trk = {s: tracked[s][centre] for s in obs if centre in tracked.get(s, {})}
    pairs = []
    for a in sorted(s for s in obs if side(s) == "L"):
        for b in sorted(s for s in obs if side(s) == "R"):
            row = {"a": a, "b": b, "observed_cm": 100 * float(np.linalg.norm(obs[a] - obs[b]))}
            if a in trk and b in trk:
                row["tracked_cm"] = 100 * float(np.linalg.norm(trk[a] - trk[b]))
                row["error_cm"] = row["tracked_cm"] - row["observed_cm"]
            pairs.append(row)
    rotation = {}
    for sd in "LR":
        names = [s for s in trk if side(s) == sd]
        if len(names) >= 3:
            A = np.array([trk[s] for s in names]); B = np.array([obs[s] for s in names])
            A0, B0 = A - A.mean(0), B - B.mean(0)
            U, _, Vt = np.linalg.svd(A0.T @ B0)
            D = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))])
            R = Vt.T @ D @ U.T                                     # tracked -> observed
            residual = np.sqrt(np.mean(np.sum((A0 @ R.T - B0) ** 2, axis=1)))
            angle = np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)))
            rotation[sd] = {"dots": names, "degrees": float(angle), "fit_residual_cm": 100 * float(residual)}
    return {"t": t_event, "window_s": [window[0] / BUCKETS_PER_S, window[-1] / BUCKETS_PER_S],
            "observed": {s: {"xyz_m": p.round(4).tolist(),
                             "buckets": sum(b in observed[s] for b in window)} for s, p in obs.items()},
            "pairs": pairs,
            "dot_error_cm": {s: 100 * float(np.linalg.norm(trk[s] - obs[s])) for s in trk},
            "rotation": rotation}


def lateral_shift(tracked_mid: np.ndarray, observed_mid: np.ndarray, left: np.ndarray) -> float:
    """Median over time of (tracked minus observed midpoint) along the person's left, cm; NaN rows ignored."""
    return 100 * float(np.nanmedian(np.einsum("ti,ti->t", tracked_mid - observed_mid, left)))


# --- session access --------------------------------------------------------------------------------

def resolve(conn: sqlite3.Connection, table: str, key: str, name_column: str | None = None) -> str:
    """Full id from an exact id, an exact name or a unique id prefix."""
    if conn.execute(f"SELECT 1 FROM {table} WHERE id=?", (key,)).fetchone():
        return key
    if name_column:
        rows = conn.execute(f"SELECT id FROM {table} WHERE {name_column}=?", (key,)).fetchall()
        if len(rows) == 1:
            return rows[0][0]
    rows = conn.execute(f"SELECT id FROM {table} WHERE id LIKE ?", (key + "%",)).fetchall()
    if len(rows) != 1:
        raise SystemExit(f"{table}: {key!r} names {len(rows)} rows")
    return rows[0][0]


def load_truth_segments(conn: sqlite3.Connection, truth: str) -> tuple[str, str, list[tuple]]:
    """(description, detection run id, [(camera id, tracklet id, first frame, last frame, slot)]) of
    the slot labels of a truth set or truth file."""
    path = Path(truth)
    if path.suffix == ".json" and path.exists():
        doc = json.loads(path.read_text(encoding="utf-8"))
        skip = {doc.get("not_a_marker"), doc.get("other_subject")}
        segs = [(s["camera_id"], s["tracklet_id"], s["first_frame"], s["last_frame"], s["label"])
                for s in doc["segments"] if s["label"] not in skip]
        return f"file {path}", doc["detection_run_id"], segs
    truth_id = resolve(conn, "dot_truth_sets", truth, "name")
    name, run = conn.execute("SELECT name, detection_run_id FROM dot_truth_sets WHERE id=?", (truth_id,)).fetchone()
    segs = conn.execute("SELECT camera_instance_id, tracklet_id, first_frame, last_frame, slot_name"
                        " FROM dot_truth_segments WHERE truth_id=? AND label_kind='slot'", (truth_id,)).fetchall()
    return f"truth set {name} ({truth_id})", run, [tuple(s) for s in segs]


def camera_states(conn: sqlite3.Connection, run_id: str, shot: str) -> dict:
    """Camera models of the run's cameras in capture *shot*, with the run's extrinsic calibration."""
    from posetrak.calibration.session_cameras import load_camera_states

    ext, active = conn.execute("SELECT extrinsic_calibration_id, active_camera_ids FROM tracking_runs WHERE id=?",
                               (run_id,)).fetchone()
    states = load_camera_states(conn, shot)
    for cam, R, t in conn.execute("SELECT camera_instance_id, R, t FROM extrinsic_entries"
                                  " WHERE extrinsic_calibration_id=?", (ext,)):
        if cam in states:
            states[cam].R = np.frombuffer(bytes(R), np.float64).reshape(3, 3)
            states[cam].t = np.frombuffer(bytes(t), np.float64).reshape(3, 1)
    labels = dict(conn.execute("SELECT id, label FROM camera_instances"))
    wanted = set(json.loads(active)) if active else None
    return {cam: s for cam, s in states.items() if wanted is None or labels.get(cam) in wanted}


def projection(state) -> np.ndarray:
    return state.K @ np.hstack([state.R, state.t.reshape(3, 1)])


def undistort_state(state, points) -> np.ndarray:
    return undistort(points, state.K_orig, state.dist, state.K, state.fisheye)


def observed_dots(conn, detection_run_id: str, segments: list[tuple], states: dict) -> dict:
    """Step 1 and 2: {slot: {bucket: world point}} from the labelled tracklet frames."""
    from posetrak.markers.ranges import RunClock

    clock = RunClock(conn, detection_run_id)
    cams = sorted(states)
    sightings: dict = defaultdict(lambda: defaultdict(dict))
    by_cam = defaultdict(list)
    for s in segments:
        by_cam[s[0]].append(s)
    for cam, segs in by_cam.items():
        if cam not in states:
            continue
        found = collect_tracklets(conn, detection_run_id, clock.svid_by_cam[cam],
                                  min(s[2] for s in segs), max(s[3] for s in segs))
        ci = cams.index(cam)
        for _, tid, f0, f1, slot in segs:
            frames = [f for f in sorted(found.get(tid, {})) if f0 <= f <= f1]
            if not frames:
                continue
            for f, uv in zip(frames, undistort_state(states[cam], [found[tid][f] for f in frames])):
                sightings[slot][round(clock.time_of(cam, f) * BUCKETS_PER_S)].setdefault(ci, uv)
    return triangulate_slots(sightings, np.stack([projection(states[c]) for c in cams]))


def placement_offsets(conn, set_id: str) -> dict[str, tuple[str, np.ndarray]]:
    return {r[0]: (r[1], np.array(r[2:5], float)) for r in conn.execute(
        "SELECT marker_name, parent_joint, offset_x, offset_y, offset_z FROM marker_placements WHERE set_id=?",
        (set_id,))}


def tracked_track(pose, offsets: dict[str, tuple[str, np.ndarray]], buckets) -> dict[str, dict[int, np.ndarray]]:
    """Step 3: {marker: {bucket: world point}} of markers on the run's bones."""
    out: dict = defaultdict(dict)
    for b in buckets:
        frames = pose.joint_frames(b / BUCKETS_PER_S)
        if frames is None:
            continue
        for name, (joint, offset) in offsets.items():
            if joint in frames:
                out[name][b] = (frames[joint] @ np.append(offset, 1.0))[:3]
    return out


def body_shift(conn, run_id: str, states: dict, pose, step_s: float) -> dict:
    """Step 4, whole run: tracked minus triangulated keypoint midpoints along the person's left, cm."""
    import yaml

    from posetrak.db.observation_merge import apply_edit

    seq, skel_id = conn.execute("SELECT observation_sequence_id, skeleton_id FROM tracking_runs WHERE id=?",
                                (run_id,)).fetchone()
    raw = conn.execute("SELECT pixels_are_undistorted FROM pose_observation_sequences WHERE id=?",
                       (seq,)).fetchone()[0] == 0
    markers = yaml.safe_load(conn.execute("SELECT yaml_content FROM skeletons WHERE id=?",
                                          (skel_id,)).fetchone()[0])["markers"]
    by_landmark = {m["landmark"]: m for m in markers if m.get("landmark")}
    manifest = {r[1]: r[0] for r in conn.execute(
        "SELECT keypoint_idx, name FROM pose_sequence_keypoints WHERE sequence_id=? AND obs_source='body'", (seq,))}
    wanted = {n for pair in SHIFT_PAIRS for n in pair}
    kp_idx, offsets = {}, {}
    for landmark, k in manifest.items():
        short = landmark.split(":", 1)[-1]
        if short in wanted and landmark in by_landmark:
            kp_idx[short] = k
            offsets[short] = (by_landmark[landmark]["parent"], np.array(by_landmark[landmark]["offset"], float))
    times = np.arange(pose.times[0], pose.times[-1], step_s)
    cams = sorted(states)
    names = sorted(kp_idx)
    xy = np.full((len(times), len(cams), len(names), 2), np.nan)
    conf = np.zeros((len(times), len(cams), len(names)))
    for ci, cam in enumerate(cams):
        rows = conn.execute(
            "SELECT o.timestamp_s, o.kp_blob, e.kp_blob, e.kp_mask FROM pose_observations o"
            " LEFT JOIN pose_observation_edits e ON e.sequence_id=o.sequence_id"
            " AND e.camera_instance_id=o.camera_instance_id AND e.video_frame=o.video_frame"
            " WHERE o.sequence_id=? AND o.camera_instance_id=? AND o.source='body' AND o.person_id=0"
            " ORDER BY o.timestamp_s", (seq, cam)).fetchall()
        if not rows:
            continue
        ts = np.array([r[0] for r in rows])
        nearest = np.clip(ts.searchsorted(times), 1, len(ts) - 1)
        nearest -= (times - ts[nearest - 1]) < (ts[nearest] - times)
        for ti, i in enumerate(nearest):
            if abs(ts[i] - times[ti]) > 0.5 / BUCKETS_PER_S:
                continue
            kp = np.frombuffer(bytes(rows[i][1]), "<f4").reshape(-1, 3).astype(float).copy()
            if rows[i][2] is not None:
                kp = apply_edit(kp, np.frombuffer(bytes(rows[i][2]), "<f4").reshape(-1, 3), bytes(rows[i][3]))
            for ki, n in enumerate(names):
                xy[ti, ci, ki], conf[ti, ci, ki] = kp[kp_idx[n], :2], kp[kp_idx[n], 2]
        if raw:
            ok = np.isfinite(xy[:, ci, :, 0])
            xy[:, ci][ok] = undistort_state(states[cam], xy[:, ci][ok])
    P = np.stack([projection(states[c]) for c in cams])
    observed = {}
    for ki, n in enumerate(names):
        use = (conf[:, :, ki] > KEYPOINT_MIN_CONF) & np.isfinite(xy[:, :, ki, 0])
        observed[n] = robust_triangulate(np.nan_to_num(xy[:, :, ki]), use, P, KEYPOINT_GATE_PX)
    buckets = [round(t * BUCKETS_PER_S) for t in times]
    hips = {j: (j, np.zeros(3)) for j in ("thigh.L", "thigh.R")}      # hip joint centres
    tracked = tracked_track(pose, {**offsets, **hips}, buckets)

    def series(name):
        return np.array([tracked[name].get(b, np.full(3, np.nan)) for b in buckets])
    left = series("thigh.L") - series("thigh.R")
    left[:, 2] = 0
    left /= np.linalg.norm(left, axis=1, keepdims=True)
    out = {}
    for a, b in SHIFT_PAIRS:
        if a in observed and b in observed:
            out[f"{a}/{b}"] = lateral_shift((series(a) + series(b)) / 2, (observed[a] + observed[b]) / 2, left)
    return out


# --- report ----------------------------------------------------------------------------------------

def print_report(result: dict) -> None:
    print(f"run {result['run']}  {result['truth']}  placements {result['placements']}")
    for ev in result["events"]:
        print(f"\n{ev['t']:.2f} s (median of buckets {ev['window_s'][0]:.3f}-{ev['window_s'][1]:.3f} s)")
        print(f"  {'pair':32s} {'dots':>7s} {'tracked':>8s} {'error':>7s}   cm")
        for p in ev["pairs"]:
            trk = f"{p['tracked_cm']:8.1f} {p['error_cm']:+7.1f}" if "tracked_cm" in p else f"{'-':>8s} {'-':>7s}"
            print(f"  {p['a'] + ' - ' + p['b']:32s} {p['observed_cm']:7.1f} {trk}")
        print("  tracked dot from observed (cm): " + ", ".join(
            f"{s} {e:.1f}" for s, e in sorted(ev["dot_error_cm"].items())))
        for sd, r in ev["rotation"].items():
            print(f"  {sd} hand rotation tracked to dots: {r['degrees']:.0f} deg ({', '.join(r['dots'])};"
                  f" fit residual {r['fit_residual_cm']:.1f} cm)")
    if result.get("body_shift_cm"):
        print("\nbody shift to the person's left, tracked minus triangulated keypoints (cm): " + ", ".join(
            f"{k} {v:+.1f}" for k, v in result["body_shift_cm"].items()))


def measure(conn, run: str, truth: str, placements: str | None, events: list[float],
            shift_step_s: float | None) -> dict:
    from posetrak.markers.bones import BodyPose

    run = resolve(conn, "tracking_runs", run, "name")
    if placements is None:
        row = conn.execute("SELECT placement_set_id FROM tracking_run_persons WHERE run_id=?"
                           " AND placement_set_id IS NOT NULL", (run,)).fetchone()
        if row is None:
            raise SystemExit("the run records no placement set: give --placements")
        placements = row[0]
    placements = resolve(conn, "marker_placement_sets", placements, "name")
    description, detection_run, segments = load_truth_segments(conn, truth)
    shot = conn.execute("SELECT shot_id FROM detection_runs WHERE id=?", (detection_run,)).fetchone()[0]
    states = camera_states(conn, run, shot)
    observed = observed_dots(conn, detection_run, segments, states)
    pose = BodyPose(conn, run)
    offsets = {s: o for s, o in placement_offsets(conn, placements).items() if s in observed}
    buckets = sorted({b for track in observed.values() for b in track} | {round(t * BUCKETS_PER_S) for t in events})
    tracked = tracked_track(pose, offsets, buckets)
    result = {"run": run, "truth": description, "placements": placements,
              "events": [event_measures(observed, tracked, t) for t in events]}
    if shift_step_s:
        result["body_shift_cm"] = body_shift(conn, run, states, pose, shift_step_s)
    return result


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("session", help="session database (opened read only)")
    ap.add_argument("--run", required=True, help="tracking run: id, unique id prefix or name")
    ap.add_argument("--truth", required=True, help="truth set (id, prefix or name) or a truth file (.json)")
    ap.add_argument("--placements", help="dot placement set on the run's skeleton; default: the run's own")
    ap.add_argument("--events", default="128.9,130.2", help="event times, seconds, comma-separated")
    ap.add_argument("--shift-step", type=float, default=0.1,
                    help="seconds between samples of the body shift; 0 leaves it out")
    ap.add_argument("--json", type=Path, help="write the figures here")
    a = ap.parse_args(argv)
    conn = sqlite3.connect(f"file:{a.session}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    result = measure(conn, a.run, a.truth, a.placements, [float(t) for t in a.events.split(",")], a.shift_step)
    print_report(result)
    if a.json:
        a.json.write_text(json.dumps(result, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
