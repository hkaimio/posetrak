# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""compare_detection_runs.py — compare the marker and dot rows of two detection runs, or of
the two frame readers, per video and frame of the file.

A run on manual sync points numbers frames by their time stamp in the file, a run on a time map
by their position in the verified frame list. Both are compared on the former number, so runs of
either kind can be compared with each other. Rows are compared byte for byte; for dot rows the
differences in candidate count, position and tracklet id are also counted. The exit code is 0
only if nothing differs. Session databases are opened read-only.

Usage (from python/):
    # The stored rows of two runs, e.g. before and after a change
    python -m tools.gt.compare_detection_runs rows A.db RUN_A B.db RUN_B

    # Detect a run's cameras and frame ranges again through both readers, with the run's
    # settings. Decodes each video completely, so it takes a heavy video job.
    python -m tools.gt.compare_detection_runs sources SESSION.db RUN

    # Whether both readers number the frames of each timed video alike (no decoding)
    python -m tools.gt.compare_detection_runs numbering SESSION.db
"""
from __future__ import annotations

import argparse
import json
import sqlite3
from fractions import Fraction
from pathlib import Path

import numpy as np

from app.pose.db_cache import decode_dot_candidates
from app.setup.fiducial_markers import load_marker_body_yaml
from posetrak.analysis.native_source import NativeSource
from posetrak.db.sync_repository import PolicyConfig, SyncConfigRepository
from posetrak.detection.frame_source import file_frame_numbers
from posetrak.detection.marker_pipeline import (
    DotDetectionConfig,
    MarkerCameraInfo,
    _build_detector,
    _DetectorSpec,
    file_frames,
    process_camera,
)
from posetrak.detection.policy_markers import native_frames

# Rows of one run: (video id, region, track id, file frame number) -> keypoint blob.
Rows = dict[tuple[str, str, int, int], bytes]


def _open(path: str) -> sqlite3.Connection:
    conn = sqlite3.connect(f"file:{Path(path).resolve().as_posix()}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    return conn


def _run(conn: sqlite3.Connection, run_id: str) -> sqlite3.Row:
    row = conn.execute("SELECT * FROM detection_runs WHERE id=?", (run_id,)).fetchone()
    if row is None:
        raise SystemExit(f"detection run not found: {run_id}")
    return row


def _numbers(frames) -> np.ndarray:
    """The file frame number of each frame of a verified frame list."""
    return file_frame_numbers(np.array([float(f.pts * Fraction(f.time_base)) for f in frames]))


def _time_map_numbers(conn: sqlite3.Connection, config_id: str) -> dict[str, np.ndarray] | None:
    """Per video, ordinal -> file frame number; None for manual sync points."""
    repository = SyncConfigRepository(conn)
    if repository._header(config_id)[1] == "legacy-anchors":
        return None
    config = (repository.load_recording(config_id)
              if repository._header(config_id)[1] == "policy-recording-map-v1" else repository.load(config_id))
    assert isinstance(config, PolicyConfig)
    return {v.video_id: _numbers(v.ledger.frames) for v in config.configuration.videos}


def run_rows(conn: sqlite3.Connection, run_id: str) -> Rows:
    numbers = _time_map_numbers(conn, _run(conn, run_id)["sync_config_id"])
    return {
        (video, region, track, frame if numbers is None else int(numbers[video][frame])): bytes(blob)
        for video, region, track, frame, blob in conn.execute(
            "SELECT shot_video_id,region_type,track_id,video_frame,keypoints FROM detection_keypoints "
            "WHERE detection_run_id=?", (run_id,))
    }


def compare(a: Rows, b: Rows, out=print) -> bool:
    """Report the differences of two sets of rows per video and region; True if there are none."""
    groups = sorted({key[:3] for key in (*a, *b)})
    same = bool(groups)
    for group in groups:
        left = {k[3]: v for k, v in a.items() if k[:3] == group}
        right = {k[3]: v for k, v in b.items() if k[:3] == group}
        common = sorted(left.keys() & right.keys())
        differing = [f for f in common if left[f] != right[f]]
        line = (f"{group[0]} {group[1]} track {group[2]}: {len(common)} frames in both, "
                f"{len(left) - len(common)} only in A, {len(right) - len(common)} only in B, "
                f"{len(differing)} differ")
        if differing and group[1] == "dots":
            counts = positions = tracklets = 0
            worst = 0.0
            for frame in differing:
                x, y = decode_dot_candidates(left[frame]), decode_dot_candidates(right[frame])
                if len(x) != len(y):
                    counts += 1
                    continue
                shift = float(np.abs(x[:, :2] - y[:, :2]).max(initial=0.0))
                positions += shift > 0
                worst = max(worst, shift)
                tracklets += bool((x[:, 8] != y[:, 8]).any())
            line += (f" (candidate count {counts}, position {positions} up to {worst:.3f} px, "
                     f"tracklet id {tracklets})")
        if differing:
            line += f"; first at file frame {differing[0]}"
        out(line)
        same = same and not differing and len(left) == len(right) == len(common)
    if not groups:
        out("no rows")
    return same


def compare_sources(conn: sqlite3.Connection, run_id: str, out=print) -> bool:
    """Detect each camera of a run over its frame range through the file reader and through the
    verified source, with the run's settings, and compare the two."""
    run = _run(conn, run_id)
    settings = json.loads(run["config_json"])
    rows = run_rows(conn, run_id)
    body = settings.get("marker_body_definition_id")
    detector = None
    if settings["marker_ids"]:
        rig = None if body is None else load_marker_body_yaml(conn.execute(
            "SELECT yaml_content FROM marker_body_definitions WHERE id=?", (body,)).fetchone()[0], rig_id=body)
        detector = _build_detector(_DetectorSpec(settings["dictionary"], settings["min_marker_perimeter_rate"], rig))
    dots = dict(settings.get("dot_detection") or {})
    dot_cameras = set(dots.pop("cameras", ()))
    dot_config = DotDetectionConfig(**dots) if dot_cameras else None
    step = settings["frame_step"]

    results = []
    for reader in ("file", "verified"):
        scratch = sqlite3.connect(":memory:")
        # The two tables the detection writers use.
        scratch.execute("CREATE TABLE detection_keypoints (detection_run_id, shot_video_id, video_frame, "
                        "track_id, region_type, keypoints, noise_scale)")
        scratch.execute("CREATE TABLE run_progress (run_id TEXT PRIMARY KEY, updated_at TEXT)")
        found: Rows = {}
        for video in sorted({key[0] for key in rows}):
            camera, path = conn.execute(
                "SELECT camera_instance_id,file_path FROM capture_videos WHERE id=?", (video,)).fetchone()
            wanted = [key[3] for key in rows if key[0] == video]
            first, end = min(wanted), max(wanted) + 1
            info = MarkerCameraInfo(video, camera, path, 0.0, 0, 0.0, camera)
            if reader == "file":
                frames, numbers = file_frames(path, first, end), None
                total = len(range(first, end, step))
                span = end - first
            else:
                source = NativeSource(path, video)
                index = source.scan()
                numbers = _numbers(index.identities)
                ordinals = [int(n) for n in np.flatnonzero((numbers >= first) & (numbers < end))]
                moved = int((numbers != np.arange(len(numbers))).sum())
                out(f"{video}: the readers number {moved} of {len(numbers)} frames differently")
                frames = native_frames(source, index, ordinals, ordinals[0])
                total = len(ordinals[::step])
                span = ordinals[-1] + 1 - ordinals[0]
            process_camera(scratch, detector, "compare", info, settings["marker_ids"], step, lambda: False,
                           camera in dot_cameras, dot_config, frames, span, total, None)
            for region, track, frame, blob in scratch.execute(
                    "SELECT region_type,track_id,video_frame,keypoints FROM detection_keypoints "
                    "WHERE shot_video_id=?", (video,)):
                number = frame if numbers is None else int(numbers[frame])
                found[video, region, track, number] = bytes(blob)
        results.append(found)
    out("A = file reader, B = verified source")
    return compare(*results, out=out)


def check_numbering(conn: sqlite3.Connection, out=print) -> bool:
    """True if both readers number every frame of every video of a time map alike."""
    checked: dict[str, bool] = {}
    for (config_id,) in conn.execute("SELECT id FROM sync_configs ORDER BY rowid"):
        for video, numbers in (_time_map_numbers(conn, config_id) or {}).items():
            if video in checked:
                continue
            moved = np.flatnonzero(numbers != np.arange(len(numbers)))
            checked[video] = not moved.size
            path = conn.execute("SELECT file_path FROM capture_videos WHERE id=?", (video,)).fetchone()[0]
            out(f"{video} {path}: " + ("alike" if not moved.size else
                f"{moved.size} of {len(numbers)} frames differ, first at frame {moved[0]}"))
    if not checked:
        out("no video has a time map")
    return bool(checked) and all(checked.values())


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, arguments in (("rows", ("db_a", "run_a", "db_b", "run_b")),
                            ("sources", ("db", "run")), ("numbering", ("db",))):
        command = commands.add_parser(name)
        for argument in arguments:
            command.add_argument(argument)
    args = parser.parse_args(argv)
    if args.command == "rows":
        same = compare(run_rows(_open(args.db_a), args.run_a), run_rows(_open(args.db_b), args.run_b))
    elif args.command == "sources":
        same = compare_sources(_open(args.db), args.run)
    else:
        same = check_numbering(_open(args.db))
    print("identical" if same else "DIFFERENT")
    return 0 if same else 1


if __name__ == "__main__":
    raise SystemExit(main())
