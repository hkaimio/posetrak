# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Disposable database-only input and comparison utilities for policy transfer tests."""

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import sqlite3
import struct
import subprocess

import pytest

from posetrak.db.db import create_session
from posetrak.db.sync_repository import SyncConfigRepository
from posetrak.db.time_maps import import_time_map, register_observation_space
from posetrak.sync.time_map import make_ledger, validate_translation


POLICY_TABLES = (
    "sync_map_policies",
    "sync_map_videos",
    "sync_frame_ledgers",
    "sync_index_translations",
    "sync_clock_models",
    "sync_time_intervals",
    "sync_observation_spaces",
)
INPUT_TABLES = (
    "camera_models",
    "camera_modes",
    "camera_instances",
    "intrinsics_calibrations",
    "extrinsic_calibrations",
    "extrinsic_entries",
    "skeletons",
    "tracker_configs",
    "tracker_config_stages",
    "mocap_sessions",
    "session_cameras",
    "captures",
    "capture_videos",
    "sync_configs",
    "sync_points",
    "trials",
    "capture_persons",
    "capture_subjects",
    "detection_runs",
    "pose_observation_sequences",
    "sequence_persons",
    "pose_sequence_keypoints",
    "pose_observations",
    "pose_observation_edits",
) + POLICY_TABLES

SKELETON = """name: rigid_target
units: meters
joints:
  - name: root
    type: root
    offset: [0, 0, 0]
markers:
  - name: p0
    parent: root
    offset: [0, 0, 0]
    landmark: test:p0
  - name: p1
    parent: root
    offset: [0.2, 0, 0]
    landmark: test:p1
  - name: p2
    parent: root
    offset: [0, 0.2, 0]
    landmark: test:p2
"""


def insert(conn, table, **values):
    """Insert a test-owned row with explicit columns."""
    conn.execute(
        f"INSERT INTO {table} ({','.join(values)}) VALUES ({','.join('?' for _ in values)})",
        tuple(values.values()),
    )


@dataclass(frozen=True)
class TransferFixture:
    path: Path
    config_id: str
    document: dict
    producer_frames: dict


def make_fixture(path):
    conn = create_session(path)
    insert(conn, "mocap_sessions", id="session", recorded_at="fixture")
    insert(
        conn, "camera_models", id="model", manufacturer="fixture", model_name="pinhole"
    )
    insert(
        conn,
        "camera_modes",
        id="mode",
        camera_model_id="model",
        width_px=1280,
        height_px=720,
        nominal_fps=100,
    )
    insert(
        conn,
        "intrinsics_calibrations",
        id="intrinsics",
        camera_mode_id="mode",
        calibrated_at="fixture",
        fx=600,
        fy=600,
        cx=640,
        cy=360,
        image_width=1280,
        image_height=720,
        distortion_model="radtan",
    )
    insert(
        conn,
        "extrinsic_calibrations",
        id="extrinsics",
        session_id="session",
        calibrated_at="fixture",
    )
    insert(
        conn,
        "captures",
        id="capture",
        session_id="session",
        capture_number=1,
        extrinsic_calibration_id="extrinsics",
    )
    insert(
        conn,
        "skeletons",
        id="skeleton",
        name="rigid",
        yaml_content=SKELETON,
        created_at="fixture",
    )
    insert(
        conn,
        "tracker_configs",
        id="tracker",
        name="manual-rigid",
        created_at="fixture",
        alpha=0.5,
        beta=2,
        kappa=0,
        tracker_fps=100,
        process_noise_std=0.001,
        process_noise_vel_std=0.01,
        measurement_noise_std=1,
        outlier_threshold=100,
        min_cameras_for_init=3,
        ik_max_iterations=100,
        ik_tolerance=1e-8,
        init_position_std=0.01,
        init_orientation_std=0.01,
        init_joint_std=0.01,
        init_velocity_std=0.1,
        kp_candidates_enabled=0,
        use_relative_observations=0,
        edited_kp_noise_std=0.5,
    )
    videos = {}
    frames_by_video = {}
    for i, center in enumerate(((0.0, 0.0, 0.0), (0.8, 0.0, 0.0), (0.0, 0.8, 0.0))):
        camera, video = f"camera{i}", f"video{i}"
        insert(
            conn, "camera_instances", id=camera, camera_model_id="model", label=camera
        )
        insert(
            conn,
            "session_cameras",
            session_id="session",
            camera_instance_id=camera,
            label=camera,
        )
        conn.execute(
            "INSERT INTO extrinsic_entries VALUES (?,?,?,?)",
            (
                "extrinsics",
                camera,
                struct.pack("<9d", 1, 0, 0, 0, 1, 0, 0, 0, 1),
                struct.pack("<3d", *(-v for v in center)),
            ),
        )
        insert(
            conn,
            "capture_videos",
            id=video,
            shot_id="capture",
            camera_instance_id=camera,
            file_path=str(path.parent / "absent-media" / (video + ".mp4")),
            first_video_frame=0,
            last_video_frame=29,
            actual_fps=100,
            camera_mode_id="mode",
            intrinsics_calibration_id="intrinsics",
        )
        ledger = make_ledger(
            f"source-{i}",
            [
                dict(ordinal=n, pts=n, time_base="1/100", pts_segment=0)
                for n in range(30)
            ],
            decoder="fixture-native",
        )
        native_frames = list(range(0, 30, 2)) if i == 1 else list(range(30))
        producer_frames = list(range(len(native_frames)))
        if i == 1:
            translation = validate_translation(
                ledger,
                [
                    dict(ledger["frames"][n], ordinal=j)
                    for j, n in enumerate(native_frames)
                ],
                source_sha256=f"source-{i}",
                decoder="fixture-other",
            )
            ledger["translations"] = [translation]
        videos[video] = dict(
            camera_id=camera,
            mode_id="mode",
            source_sha256=f"source-{i}",
            ledger=ledger,
            models=[
                dict(
                    id="clock",
                    pts_segment=0,
                    rate=1.0,
                    offset_s=0.0,
                    source_kind="manual",
                    reference=dict(
                        id="beacon", kind="beacon_effective", location=[640.0, 360.0]
                    ),
                    uncertainty=dict(covariance=None, systematic_status="unknown"),
                )
            ],
            intervals=[
                dict(
                    first_frame=0,
                    end_frame=10,
                    model_id="clock",
                    support="observed-supported",
                    evidence="manual_anchor",
                ),
                dict(
                    first_frame=10,
                    end_frame=15,
                    support="invalid",
                    reason="clock_reset",
                ),
                dict(
                    first_frame=15,
                    end_frame=30,
                    model_id="clock",
                    support="observed-supported",
                    evidence="manual_anchor",
                ),
            ],
        )
        frames_by_video[video] = tuple(zip(producer_frames, native_frames))
    document = dict(
        schema="posetrak.time-map.v1",
        required_capabilities=[
            "frame-ledger-v1",
            "support-intervals-v1",
            "spatial-reference-v1",
        ],
        policy=dict(
            id="qualified", allow_interpolation=True, allow_extrapolation=False
        ),
        videos=videos,
    )
    config = import_time_map(conn, "capture", document, verify_sources=False)
    insert(
        conn,
        "trials",
        id="trial",
        capture_id="capture",
        name="rigid",
        time_start_s=0.0,
        time_end_s=0.29,
    )
    insert(
        conn,
        "detection_runs",
        id="detection",
        shot_id="capture",
        sync_config_id=config,
        trial_id="trial",
        time_start_s=0.0,
        time_end_s=0.29,
        detector_model="fixture",
        pose_model="test",
        created_at="fixture",
    )
    insert(
        conn,
        "pose_observation_sequences",
        id="seq",
        shot_id="capture",
        sync_config_id=config,
        time_start_s=0.0,
        time_end_s=0.29,
        pixels_are_undistorted=0,
        detection_run_id="detection",
    )
    insert(
        conn,
        "capture_persons",
        id="person",
        capture_id="capture",
        name="rigid",
        created_at="fixture",
        default_skeleton_id="skeleton",
    )
    conn.execute(
        "INSERT INTO sequence_persons VALUES ('seq',0,'rigid','person','person')"
    )
    for source in ("body", "kp_candidates"):
        for j in range(3):
            insert(
                conn,
                "pose_sequence_keypoints",
                sequence_id="seq",
                obs_source=source,
                keypoint_idx=j,
                name=f"test:p{j}",
                source="test",
            )
    for i, center in enumerate(((0.0, 0.0, 0.0), (0.8, 0.0, 0.0), (0.0, 0.8, 0.0))):
        video, camera = f"video{i}", f"camera{i}"
        value = videos[video]
        space = (
            value["ledger"]["translations"][0]["id"]
            if i == 1
            else value["ledger"]["id"]
        )
        register_observation_space(
            conn,
            "seq",
            video,
            space,
            dict(source_sha256=f"source-{i}", validation_method="fixture-native-pts"),
        )
        for producer, native in frames_by_video[video]:
            points = [
                (
                    640 + 600 * (native * 0.001 + x - center[0]) / 4,
                    360 + 600 * (y - center[1]) / 4,
                )
                for x, y in ((0, 0), (0.2, 0), (0, 0.2))
            ]
            body = struct.pack("<9f", *(v for x, y in points for v in (x, y, 1.0)))
            dots = struct.pack(
                "<i27f",
                3,
                *(
                    v
                    for j, (x, y) in enumerate(points)
                    for v in (x, y, 5.0, 1.0, 2.0, 2.0, 0.0, 0.0, j)
                ),
            )
            candidates = struct.pack(
                "<ii18f",
                3,
                6,
                *(v for j, (x, y) in enumerate(points) for v in (j, x, y, 1.0, 0.0, j)),
            )
            for source, blob in (
                ("body", body),
                ("dots", dots),
                ("kp_candidates", candidates),
            ):
                insert(
                    conn,
                    "pose_observations",
                    sequence_id="seq",
                    camera_instance_id=camera,
                    video_frame=producer,
                    person_id=0,
                    source=source,
                    timestamp_s=999.0,
                    kp_blob=blob,
                    detection_run_id="detection",
                    noise_scale=1.0,
                )
            if producer == 2:
                insert(
                    conn,
                    "pose_observation_edits",
                    id=f"edit{i}",
                    sequence_id="seq",
                    camera_instance_id=camera,
                    video_frame=producer,
                    kp_blob=struct.pack(
                        "<9f", *(v for x, y in points for v in (x, y, 0.0))
                    ),
                    kp_mask=bytes([1]),
                )
        # These anchors must never substitute for a policy dependency.
        insert(
            conn,
            "sync_points",
            sync_config_id=config,
            camera_instance_id=camera,
            shot_video_id=video,
            video_frame=0,
            timestamp_s=99.0,
        )
    # A provenance-only run makes the current FULL plan select stored skeleton/config inputs.
    insert(
        conn,
        "tracking_runs",
        id="fixture-run",
        observation_sequence_id="seq",
        tracker_config_id="tracker",
        skeleton_id="skeleton",
        extrinsic_calibration_id="extrinsics",
        sync_config_id=config,
        ran_at="fixture",
        posetrak_version="fixture",
        active_camera_ids='["camera0","camera1","camera2"]',
        marker_names='["p0","p1","p2"]',
        status="complete",
    )
    conn.commit()
    assert not conn.execute("PRAGMA foreign_key_check").fetchall()
    conn.close()
    return TransferFixture(path, config, document, frames_by_video)


def clone_database(source, destination):
    with sqlite3.connect(source) as src, sqlite3.connect(destination) as dst:
        src.backup(dst)


def dependency_inventory(conn):
    """Exact rows for this isolated fixture, not a production transfer planner."""
    return {
        table: tuple(
            sorted((tuple(r) for r in conn.execute(f"SELECT * FROM {table}")), key=repr)
        )
        for table in INPUT_TABLES
    }


def assert_dependencies_equal(source, destination):
    expected, actual = dependency_inventory(source), dependency_inventory(destination)
    for table in INPUT_TABLES:
        assert actual[table] == expected[table], (
            f"missing or conflicting dependency: {table}"
        )


def validate_policy(conn, config):
    value = SyncConfigRepository(conn).load_policy(config)
    from posetrak.db.timed_observations import build_sync_job

    build_sync_job(conn, "seq")
    return value


def native_snapshot(binary, path, config):
    result = subprocess.run(
        [str(binary), str(path), config], capture_output=True, text=True, timeout=60
    )
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


def run_tracker(binary, path, output):
    """Only newly created run IDs count; copied result rows cannot satisfy a rerun."""
    with sqlite3.connect(path) as conn:
        before = {r[0] for r in conn.execute("SELECT id FROM tracking_runs")}
        settings = dict(
            config=[
                tuple(r)
                for r in conn.execute(
                    "SELECT * FROM tracker_configs WHERE id='tracker'"
                )
            ],
            skeleton=conn.execute(
                "SELECT yaml_content FROM skeletons WHERE id='skeleton'"
            ).fetchone()[0],
            seed_position=[0, 0, 4],
            start=0.0,
            end=0.29,
            min_confidence=0.1,
        )
        binary_digest = hashlib.sha256(Path(binary).read_bytes()).hexdigest()
    args = [
        str(binary),
        "track",
        "--session-db",
        str(path),
        "--sequence",
        "seq",
        "--skeleton",
        "skeleton",
        "--tracker-config",
        "tracker",
        "--output-dir",
        str(output),
        "--seed-position",
        "0",
        "0",
        "4",
        "--start-time",
        "0",
        "--end-time",
        "0.29",
        "--quiet",
    ]
    result = subprocess.run(args, capture_output=True, text=True, timeout=90)
    assert result.returncode == 0, (
        f"tracker exit {result.returncode}: {result.stdout}{result.stderr}"
    )
    with sqlite3.connect(path) as conn:
        runs = {r[0] for r in conn.execute("SELECT id FROM tracking_runs")} - before
        assert len(runs) == 1
        run = runs.pop()
        assert (
            conn.execute(
                "SELECT status FROM tracking_runs WHERE id=?", (run,)
            ).fetchone()[0]
            == "complete"
        )
        rows = conn.execute(
            "SELECT person_id,tracker_step,is_smoothed,timestamp_s,tracking_lost,n_inlier_observations,"
            "cov_condition_number,nis_value,nis_dof,state,cov_diag FROM tracking_results WHERE run_id=? "
            "ORDER BY person_id,tracker_step,is_smoothed",
            (run,),
        ).fetchall()
        assert rows, "tracker produced no states"
        normalized = []
        for row in rows:
            # State and covariance vectors are little-endian float64 in ResultWriter.
            normalized.append(
                tuple(row[:9])
                + (
                    tuple(struct.unpack(f"<{len(row[9]) // 8}d", row[9])),
                    tuple(struct.unpack(f"<{len(row[10]) // 8}d", row[10])),
                )
            )
        assert all(math.isfinite(v) for r in normalized for v in r[9])
        metadata = conn.execute(
            "SELECT active_camera_ids,marker_names FROM tracking_runs WHERE id=?",
            (run,),
        ).fetchone()
        projected = [
            (r[0], r[1], tuple(struct.unpack(f"<{len(r[2]) // 4}f", r[2])))
            for r in conn.execute(
                "SELECT person_id,tracker_step,obs_blob FROM tracking_obs_results WHERE run_id=? ORDER BY person_id,tracker_step",
                (run,),
            )
        ]
        assert projected, "tracker produced no projected observations"
    return dict(
        settings_digest=hashlib.sha256(
            json.dumps(settings, sort_keys=True).encode()
        ).hexdigest(),
        binary_digest=binary_digest,
        results=normalized,
        projected=projected,
        metadata=metadata,
    )


def assert_tracker_equal(left, right):
    assert left["settings_digest"] == right["settings_digest"]
    assert left["binary_digest"] == right["binary_digest"]
    assert left["metadata"] == right["metadata"]
    assert len(left["projected"]) == len(right["projected"])
    for a, b in zip(left["projected"], right["projected"]):
        assert a[:2] == b[:2]
        assert len(a[2]) == len(b[2])
        for i, (x, y) in enumerate(zip(a[2], b[2])):
            if i % 8 in (5, 6, 7):
                assert x == y or (math.isnan(x) and math.isnan(y))
            else:
                assert x == pytest.approx(y, rel=1e-9, abs=1e-9, nan_ok=True)
    assert len(left["results"]) == len(right["results"])
    for a, b in zip(left["results"], right["results"]):
        assert a[:3] == b[:3] and a[4:6] == b[4:6] and a[8] == b[8]
        for i in (3, 6, 7):
            if a[i] is None or b[i] is None:
                assert a[i] is b[i]
            else:
                assert a[i] == pytest.approx(b[i], rel=1e-9, abs=1e-9, nan_ok=True)
        for i in (9, 10):
            assert a[i] == pytest.approx(b[i], rel=1e-9, abs=1e-9, nan_ok=True)
