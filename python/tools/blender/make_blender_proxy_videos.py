# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""make_blender_proxy_videos.py — PROTOTYPE: for one tracking run, write
undistorted, downscaled proxy videos of its cameras and the matching Blender
camera description, so a BVH exported from the run can be viewed over the
footage.

Timing: proxy frame k is the camera's video frame at the time of the run's
tracker step k+1 (``tracking_results.timestamp_s``), looked up through the
run's own timing (``tracking_runs.sync_config_id``, a policy time map; its
``frame_at_time`` gives the file frame number). Nothing assumes a constant
frame offset or frame rate: a source frame is held when a camera runs a
little slower than the tracker and skipped when it runs faster. A BVH exported
with its rest frame has the rest pose at frame 1 and tracker step 1 at frame 2
(``blender_add_video_backgrounds.py`` starts the clips there). The proxies
are 1 frame per tracker step, so their own fps is the tracker's, which
Blender's clip playback ignores anyway (it maps scene frame to clip frame by
index).

Pixels: the stored undistortion maps (``intrinsics_calibrations.undistort_map*``)
take a raw frame to the undistorted pixel space in which the stored
fx/fy/cx/cy hold and in which the tracker's observations live, so the proxy
matches the Blender camera built from ``cameras.json``.

``cameras.json`` (next to the manifest) has per camera the proxy size, the
intrinsics scaled to it, and the camera's 4x4 ``matrix_world`` in Blender's
camera convention (looks along -Z, +Y up) in the tracker's world frame, which
is also the Blender world of a default BVH import (Y-up BVH to Z-up Blender
is the inverse of the exporter's Z-up to Y-up).

Usage
-----
    python make_blender_proxy_videos.py --session SESSION.db --run 8a6913b3 \\
        --target-width 1920 --workers 3 --output-dir OUT
"""

from __future__ import annotations

import sys
import zlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import cv2
import numpy as np
import sqlite3

from posetrak.detection.frame_source import iter_frames


def _load_undistort_maps(
    conn: sqlite3.Connection, calib_id: str, fallback_width: int, fallback_height: int,
) -> tuple[np.ndarray, np.ndarray]:
    row = conn.execute("SELECT * FROM intrinsics_calibrations WHERE id = ?", (calib_id,)).fetchone()
    if row is None:
        raise SystemExit(f"No intrinsics_calibrations row for id={calib_id}")
    if row["undistort_mapx"]:
        w, h = row["image_width"], row["image_height"]
        mapx = np.frombuffer(zlib.decompress(bytes(row["undistort_mapx"])), dtype=np.float32).reshape(h, w)
        mapy = np.frombuffer(zlib.decompress(bytes(row["undistort_mapy"])), dtype=np.float32).reshape(h, w)
        return mapx, mapy

    # No maps stored for this calibration (seen for pixel9) -- compute fresh
    # from fx/fy/cx/cy/dist_coeffs, same as calibrate_intrinsics.py's own
    # K_new/initUndistortRectifyMap step.
    print(f"  (no stored undistort maps for {calib_id}, computing fresh from K/dist)")
    w = row["image_width"] or fallback_width
    h = row["image_height"] or fallback_height
    K = np.array([[row["fx"], 0.0, row["cx"]], [0.0, row["fy"], row["cy"]], [0.0, 0.0, 1.0]])
    if row["dist_coeffs"]:
        n = len(bytes(row["dist_coeffs"])) // 8
        import struct
        dist = np.array(struct.unpack(f"<{n}d", bytes(row["dist_coeffs"]))).reshape(1, -1)
    else:
        dist = np.zeros((1, 4))
    if row["distortion_model"] == "fisheye":
        K_new = K.copy()
        mapx, mapy = cv2.fisheye.initUndistortRectifyMap(K, dist, np.eye(3), K_new, (w, h), cv2.CV_32FC1)
    else:
        K_new, _ = cv2.getOptimalNewCameraMatrix(K, dist, (w, h), 0, (w, h))
        mapx, mapy = cv2.initUndistortRectifyMap(K, dist, None, K_new, (w, h), cv2.CV_32FC1)
    return mapx, mapy


def compute_frame_mapping(clock, video_id: str, times_s: list[float]) -> tuple[list[int], int]:
    """File frame number for each query time through the run's time map.

    A time the map cannot place (outside the video's frames, or no usable
    estimate) holds the previous frame; the number of such times is returned
    so the caller can report it.
    """
    mapping, held, prev = [], 0, None
    for t in times_s:
        est = clock.frame_at_time(video_id, t)
        if est.usable:
            prev = est.frame_address.ordinal
        else:
            held += 1
        mapping.append(prev)
    first = next((m for m in mapping if m is not None), None)
    if first is None:
        raise SystemExit(f"{video_id}: no query time has a usable frame")
    mapping = [first if m is None else m for m in mapping]
    if any(b < a for a, b in zip(mapping, mapping[1:])):
        raise SystemExit(f"{video_id}: frame mapping is not monotonic -- check the timing")
    return mapping, held


def process_camera(
    session: str, label: str, file_path: str, intrinsics_calib_id: str,
    frame_mapping: list[int], tracker_fps: float, target_width: int, out_path: str,
    fallback_width: int = 3840, fallback_height: int = 2160, log_every: int = 600,
) -> str:
    import subprocess
    conn = sqlite3.connect(f"file:{session}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    mapx, mapy = _load_undistort_maps(conn, intrinsics_calib_id, fallback_width, fallback_height)
    conn.close()
    target_height = int(round(target_width * mapx.shape[0] / mapx.shape[1]))
    target_width -= target_width % 2
    target_height -= target_height % 2

    # Raw frames are piped into ffmpeg's libx264 (cv2.VideoWriter's mp4v makes huge files).
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "bgr24",
        "-s", f"{target_width}x{target_height}", "-r", f"{tracker_fps:.6f}",
        "-i", "-",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p",
        "-g", "30", out_path,   # short GOP: scrubbing in Blender is cheap
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)

    needed: dict[int, int] = {}
    for raw_idx in frame_mapping:
        needed[raw_idx] = needed.get(raw_idx, 0) + 1
    raw_start, raw_end = min(needed), max(needed) + 1
    print(f"{label}: {sum(c - 1 for c in needed.values())} held, "
          f"{(raw_end - raw_start) - len(needed)} skipped source frames", flush=True)

    n, total = 0, len(frame_mapping)
    try:
        for frame_idx, img in iter_frames(file_path, raw_start, raw_end):
            count = needed.get(frame_idx)
            if not count:
                continue
            undist = cv2.remap(img, mapx, mapy, interpolation=cv2.INTER_LINEAR)
            small = cv2.resize(undist, (target_width, target_height), interpolation=cv2.INTER_AREA)
            payload = small.tobytes()
            for _ in range(count):
                proc.stdin.write(payload)
                n += 1
            if n % log_every < count:
                print(f"  {label}: {n}/{total}", flush=True)
    finally:
        proc.stdin.close()
        proc.wait()
    if n != total:
        raise SystemExit(f"{label}: wrote {n} of {total} frames (decoder ended early)")
    print(f"{label}: wrote {n} frames -> {out_path}", flush=True)
    return label


def blender_matrix_world(R: np.ndarray, t: np.ndarray) -> list[list[float]]:
    """Camera-to-world matrix in Blender's camera convention from the stored
    world-to-camera (OpenCV: x right, y down, z forward) R, t."""
    M = np.eye(4)
    M[:3, :3] = R.T @ np.diag([1.0, -1.0, -1.0])
    M[:3, 3] = -R.T @ t
    return M.tolist()


def main() -> None:
    import argparse
    import json
    from concurrent.futures import ProcessPoolExecutor

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--session", required=True)
    ap.add_argument("--run", required=True, help="tracking_runs.id (or unique prefix)")
    ap.add_argument("--target-width", type=int, default=1920)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--camera-label", nargs="*", default=None,
                    help="Restrict to these cameras (default: the run's active cameras)")
    ap.add_argument("--workers", type=int, default=1, help="cameras processed in parallel")
    ap.add_argument("--max-steps", type=int, default=None, help="only the first N steps (testing)")
    args = ap.parse_args()

    from posetrak.db.sync_repository import SyncConfigRepository

    conn = sqlite3.connect(f"file:{args.session}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    runs = conn.execute("SELECT * FROM tracking_runs WHERE id LIKE ? || '%'", (args.run,)).fetchall()
    if len(runs) != 1:
        raise SystemExit(f"{len(runs)} tracking runs match {args.run!r}")
    run = runs[0]
    labels = json.loads(run["active_camera_ids"])
    if args.camera_label:
        labels = [x for x in labels if x in args.camera_label]
    shot_id = conn.execute(
        "SELECT shot_id FROM pose_observation_sequences WHERE id = ?", (run["observation_sequence_id"],)
    ).fetchone()[0]

    person = conn.execute(
        "SELECT MIN(person_id) FROM tracking_results WHERE run_id = ?", (run["id"],)).fetchone()[0]
    steps = conn.execute(
        "SELECT tracker_step, timestamp_s FROM tracking_results"
        " WHERE run_id = ? AND person_id = ? AND is_smoothed = 0 ORDER BY tracker_step",
        (run["id"], person)).fetchall()
    if args.max_steps:
        steps = steps[:args.max_steps]
    times = [r["timestamp_s"] for r in steps]
    tracker_fps = conn.execute(
        "SELECT tracker_fps FROM tracker_configs WHERE id = ?", (run["tracker_config_id"],)).fetchone()[0] or 120.0
    print(f"run {run['id']}: {len(steps)} steps, t {times[0]:.4f}-{times[-1]:.4f} s, person {person}")

    clock = SyncConfigRepository(conn).load(run["sync_config_id"]).clock()

    vids = {r["label"]: r for r in conn.execute(
        "SELECT ci.label, cv.id AS video_id, cv.file_path, cv.intrinsics_calibration_id,"
        " cv.camera_instance_id, cm.width_px, cm.height_px"
        " FROM capture_videos cv JOIN camera_instances ci ON ci.id = cv.camera_instance_id"
        " JOIN camera_modes cm ON cm.id = cv.camera_mode_id WHERE cv.shot_id = ?", (shot_id,))}

    cameras, jobs = [], []
    for label in labels:
        v = vids[label]
        ic = conn.execute("SELECT fx, fy, cx, cy, image_width, image_height FROM intrinsics_calibrations"
                          " WHERE id = ?", (v["intrinsics_calibration_id"],)).fetchone()
        ex = conn.execute("SELECT R, t FROM extrinsic_entries WHERE extrinsic_calibration_id = ?"
                          " AND camera_instance_id = ?",
                          (run["extrinsic_calibration_id"], v["camera_instance_id"])).fetchone()
        R = np.frombuffer(ex["R"], dtype="<f8").reshape(3, 3)
        t = np.frombuffer(ex["t"], dtype="<f8")
        w, h = ic["image_width"] or v["width_px"], ic["image_height"] or v["height_px"]
        tw = args.target_width - args.target_width % 2
        th = int(round(tw * h / w)); th -= th % 2
        sc = tw / w
        cameras.append({
            "label": label, "width": tw, "height": th,
            "fx": ic["fx"] * sc, "fy": ic["fy"] * sc, "cx": ic["cx"] * sc, "cy": ic["cy"] * sc,
            "matrix_world": blender_matrix_world(R, t),
        })
        mapping, held = compute_frame_mapping(clock, v["video_id"], times)
        print(f"{label}: source frames {mapping[0]}-{mapping[-1]}, {held} unplaced time(s)")
        out_path = out_dir / f"{label}_proxy.mp4"
        jobs.append((args.session, label, v["file_path"], v["intrinsics_calibration_id"],
                     mapping, tracker_fps, args.target_width, str(out_path), w, h))
    conn.close()

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for f in [pool.submit(process_camera, *j) for j in jobs]:
            f.result()

    (out_dir / "cameras.json").write_text(json.dumps(cameras, indent=1), encoding="utf-8")
    manifest = [{"label": c["label"], "proxy_path": str(out_dir / f"{c['label']}_proxy.mp4"),
                 "source_frame_start": j[4][0], "fps": tracker_fps}
                for c, j in zip(cameras, jobs)]
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Wrote {out_dir / 'cameras.json'} and {manifest_path}")


if __name__ == "__main__":
    main()
