# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Real native marker detection, atomic finalisation and DB-only optimized tracking."""

import json
import math
import os
from pathlib import Path
import sqlite3
import struct
import subprocess

import numpy as np
import pytest

from app.pose.finalise import finalise_object_to_db
from posetrak.detection.marker_pipeline import MarkerDetectionPipeline
from posetrak.db.sync_repository import SyncConfigRepository
from posetrak.db.time_maps import import_time_map
from posetrak.sync.job import ProducerBindingError
from .native_marker_fixture import render_video, seed_session, image, pose


@pytest.fixture(scope="module")
def media(tmp_path_factory):
    root = tmp_path_factory.mktemp("pipeline-media")
    return tuple(render_video(root / f"video{n}.mkv", n) for n in range(3))


@pytest.fixture
def fixture(tmp_path, media):
    return seed_session(tmp_path, media)


def detect(conn, f, *, step=1, parallel=False):
    pipeline = MarkerDetectionPipeline(
        conn,
        "capture",
        f.config_id,
        0,
        2.39,
        marker_ids=["10", "11", "12"],
        dictionary="DICT_4X4_1000",
        capture_object_id=f.object_id,
        marker_body_definition_id="body",
        frame_step=step,
    )
    return pipeline.run_parallel() if parallel else pipeline.run()


def reader(f, sequence):
    binary = os.environ.get("POSETRAK_MARKER_READER")
    assert binary and Path(binary).is_file(), "Built marker-pipeline-reader is required"
    result = subprocess.run(
        [binary, str(f.path), sequence, f.config_id],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    return json.loads(result.stdout)


def tracker(f, sequence, output):
    binary = os.environ.get("POSETRAK_TRACKER")
    assert binary and Path(binary).is_file(), "Built optimized tracker is required"
    with sqlite3.connect(f.path) as conn:
        before = {r[0] for r in conn.execute("SELECT id FROM tracking_runs")}
    command = [
        binary,
        "track",
        "--session-db",
        str(f.path),
        "--sequence",
        sequence,
        "--skeleton",
        "skeleton",
        "--tracker-config",
        "tracker",
        "--output-dir",
        str(output),
        "--seed-position",
        "0",
        "0",
        "2.5",
        "--start-time",
        "0",
        "--end-time",
        "2.39",
        "--quiet",
    ]
    result = subprocess.run(command, capture_output=True, text=True, timeout=90)
    assert result.returncode == 0, result.stdout + result.stderr
    with sqlite3.connect(f.path) as conn:
        new = {r[0] for r in conn.execute("SELECT id FROM tracking_runs")} - before
        assert len(new) == 1
        run = new.pop()
        status = conn.execute(
            "SELECT status FROM tracking_runs WHERE id=?", (run,)
        ).fetchone()[0]
        assert status == "complete"
        rows = conn.execute(
            "SELECT tracker_step,is_smoothed,timestamp_s,n_inlier_observations,state,cov_diag FROM tracking_results WHERE run_id=? ORDER BY tracker_step,is_smoothed",
            (run,),
        ).fetchall()
        assert rows
        states = [
            (
                r[0],
                r[1],
                r[2],
                r[3],
                tuple(struct.unpack(f"<{len(r[4]) // 8}d", r[4])),
                tuple(struct.unpack(f"<{len(r[5]) // 8}d", r[5])),
            )
            for r in rows
        ]
        projected = [
            (r[0], tuple(struct.unpack(f"<{len(r[1]) // 4}f", r[1])))
            for r in conn.execute(
                "SELECT tracker_step,obs_blob FROM tracking_obs_results WHERE run_id=? ORDER BY tracker_step",
                (run,),
            )
        ]
        diagnostics = conn.execute(
            "SELECT tracking_lost,cov_condition_number,nis_value,nis_dof FROM tracking_results WHERE run_id=? ORDER BY tracker_step,is_smoothed",
            (run,),
        ).fetchall()
        metadata = conn.execute(
            "SELECT active_camera_ids,marker_names FROM tracking_runs WHERE id=?",
            (run,),
        ).fetchone()
    return dict(
        states=states, projected=projected, diagnostics=diagnostics, metadata=metadata
    )


def test_actual_marker_pipeline_three_cameras_and_gap(fixture, tmp_path):
    with sqlite3.connect(fixture.path) as conn:
        conn.row_factory = sqlite3.Row
        result = detect(conn, fixture)
        reports = []
        sequence = finalise_object_to_db(
            conn, result.detection_run_id, timing_report=reports.append
        )
        assert result.status == "complete" and result.frames_processed == 186
        assert set(result.cameras_processed) == {"camera0", "camera1", "camera2"}
        assert (
            sum(c.frames for c in reports[0].counts if c.reason == "clock_reset") == 17
        )
        assert {c.video_id for c in reports[0].counts if c.reason == "accepted"} == {
            "video0",
            "video1",
            "video2",
        }
        assert (
            len(
                conn.execute(
                    "SELECT * FROM sync_observation_spaces WHERE sequence_id=?",
                    (sequence,),
                ).fetchall()
            )
            == 3
        )
        observations = conn.execute(
            "SELECT camera_instance_id,video_frame,kp_blob FROM pose_observations WHERE sequence_id=? ORDER BY camera_instance_id,video_frame",
            (sequence,),
        ).fetchall()
        for camera, n, blob in observations:
            v = fixture.videos[int(camera[-1])]
            physical = (v.ticks[n] - v.origin) / 1000
            assert 0 <= physical < 2.39 and not 0.8 <= physical < 1.12
            original = conn.execute(
                "SELECT keypoints FROM detection_keypoints WHERE detection_run_id=? AND shot_video_id=? AND video_frame=?",
                (result.detection_run_id, "video" + camera[-1], n),
            ).fetchone()[0]
            assert bytes(blob) == bytes(original)
            _, corners = image(v.camera, v.samples[n], physical)
            actual = np.frombuffer(blob, dtype=np.float32).reshape(-1, 3)
            expected = np.concatenate([corners[str(mid)] for mid in (10, 11, 12)])
            assert np.all(actual[:, 2] == 1)
            assert np.max(np.linalg.norm(actual[:, :2] - expected, axis=1)) < 2.1
    native = reader(fixture, sequence)
    assert native["input_frames"] == len(observations) == native["kept_frames"]
    assert len(native["observations"]) == len(observations) * 12
    assert len({r["camera"] for r in native["observations"]}) == 3
    assert {(r["camera"], r["frame"]) for r in native["observations"]} == {
        (r[0], r[1]) for r in observations
    }
    assert sum(not r[2]["usable"] for r in native["estimates"]) == 17
    assert all(
        r[2]["uncertainty"]["evaluated_clock_variance_s2"] is None
        for r in native["estimates"]
        if r[2]["usable"]
    )
    tracked = tracker(fixture, sequence, tmp_path / "tracked")
    assert all(math.isfinite(value) for row in tracked["states"] for value in row[4])
    # Pose state starts with root translation. Compare the moving reconstruction to independent render truth.
    assert (
        max(
            np.linalg.norm(np.array(row[4][:3]) - pose(row[2])[1])
            for row in tracked["states"]
        )
        < 0.04
    )
    used = np.zeros(3, dtype=int)
    for step, blob in tracked["projected"]:
        per_camera = np.array(blob).reshape(3, 12, 8)
        used += np.count_nonzero(per_camera[:, :, 5] == 1, axis=1)
    assert np.all(used > 0), used
    assert all(
        (row[3] or 0) == 0 for row in tracked["states"] if 0.88 <= row[2] <= 1.04
    )


def test_generated_fixture_database_independence(fixture, tmp_path):
    with sqlite3.connect(fixture.path) as conn:
        conn.row_factory = sqlite3.Row
        result = detect(conn, fixture)
        seq = finalise_object_to_db(conn, result.detection_run_id)
    baseline = reader(fixture, seq)
    first = tracker(fixture, seq, tmp_path / "present")
    external = tmp_path / "external-analysis-index-cache.json"
    external.write_text(
        json.dumps(dict(indexes=[i.ledger.to_dict() for i in fixture.indexes]))
    )
    hidden = []
    try:
        for path in [v.path for v in fixture.videos] + [external]:
            unavailable = path.with_name(path.name + ".unavailable")
            path.rename(unavailable)
            hidden.append((path, unavailable))
        # Both readers are fresh processes; neither receives a result file, cache or video.
        assert reader(fixture, seq) == baseline
        second = tracker(fixture, seq, tmp_path / "absent")
    finally:
        for original, unavailable in reversed(hidden):
            unavailable.rename(original)
    assert len(first["states"]) == len(second["states"])
    for a, b in zip(first["states"], second["states"]):
        assert a[:4] == b[:4]
        assert a[4] == pytest.approx(b[4], rel=1e-9, abs=1e-9)
        assert a[5] == pytest.approx(b[5], rel=1e-9, abs=1e-9)
    assert first["metadata"] == second["metadata"]
    assert len(first["diagnostics"]) == len(second["diagnostics"])
    for a, b in zip(first["diagnostics"], second["diagnostics"]):
        for x, y in zip(a, b):
            assert (x is None and y is None) or x == pytest.approx(
                y, rel=1e-9, abs=1e-9
            )
    assert len(first["projected"]) == len(second["projected"])
    for a, b in zip(first["projected"], second["projected"]):
        assert a[0] == b[0]
        assert a[1] == pytest.approx(b[1], rel=1e-9, abs=1e-9, nan_ok=True)


def test_selected_stride_and_parallel_entry_use_native_identity(fixture):
    with sqlite3.connect(fixture.path) as conn:
        conn.row_factory = sqlite3.Row
        result = detect(conn, fixture, step=2, parallel=True)
        assert result.frames_processed == 93
        assert {
            r[0]
            for r in conn.execute(
                "SELECT video_frame FROM detection_keypoints WHERE detection_run_id=?",
                (result.detection_run_id,),
            )
        } == set(range(0, 62, 2))
        finalise_object_to_db(conn, result.detection_run_id)


def test_atomic_finalisation_and_existing_sequence_refusal(fixture):
    with sqlite3.connect(fixture.path) as conn:
        conn.row_factory = sqlite3.Row
        result = detect(conn, fixture)
        conn.execute(
            "CREATE TRIGGER fail_finalise BEFORE INSERT ON pose_observations WHEN NEW.video_frame=3 BEGIN SELECT RAISE(ABORT,'injected finalisation failure'); END"
        )
        conn.commit()
        before = tuple(conn.iterdump())
        with pytest.raises(sqlite3.IntegrityError, match="injected"):
            finalise_object_to_db(conn, result.detection_run_id)
        assert tuple(conn.iterdump()) == before
        conn.execute("DROP TRIGGER fail_finalise")
        conn.commit()
        finalise_object_to_db(conn, result.detection_run_id)
        before = tuple(conn.iterdump())
        with pytest.raises(ProducerBindingError, match="new detection attempt"):
            finalise_object_to_db(conn, result.detection_run_id)
        assert tuple(conn.iterdump()) == before


def test_unusable_clock_preserves_local_detections_without_fps_filling(fixture):
    with sqlite3.connect(fixture.path) as conn:
        conn.row_factory = sqlite3.Row
        doc = SyncConfigRepository(conn).load_policy(fixture.config_id).clock().document
        for video in doc["videos"].values():
            video["intervals"] = [
                dict(
                    first_frame=0,
                    end_frame=len(video["ledger"]["frames"]),
                    support="invalid",
                    reason="clock_reset",
                )
            ]
        key = import_time_map(conn, "capture", doc, verify_sources=False)
        from dataclasses import replace

        f = replace(fixture, config_id=key)
        result = detect(conn, f)
        reports = []
        seq = finalise_object_to_db(
            conn, result.detection_run_id, timing_report=reports.append
        )
        assert (
            conn.execute(
                "SELECT count(*) FROM detection_keypoints WHERE detection_run_id=?",
                (result.detection_run_id,),
            ).fetchone()[0]
            == 186
        )
        assert (
            conn.execute(
                "SELECT count(*) FROM pose_observations WHERE sequence_id=?", (seq,)
            ).fetchone()[0]
            == 0
        )
        assert {c.reason for c in reports[0].counts} == {"clock_reset"}
        assert sum(c.frames for c in reports[0].counts) == 186


def test_incompatible_optional_cache_paths_are_refused(fixture):
    with sqlite3.connect(fixture.path) as conn:
        conn.row_factory = sqlite3.Row
        with pytest.raises(ValueError, match="dot/mask/cache"):
            MarkerDetectionPipeline(
                conn,
                "capture",
                fixture.config_id,
                0,
                2.39,
                marker_ids=["10"],
                detect_dots_for_cameras={"camera0"},
            )
        result = detect(conn, fixture)
        with pytest.raises(ValueError, match="ordinal-only masks"):
            finalise_object_to_db(
                conn, result.detection_run_id, dot_mask_seg_run_id="old-mask"
            )
        assert (
            conn.execute("SELECT count(*) FROM pose_observation_sequences").fetchone()[
                0
            ]
            == 0
        )


def test_cancelled_marker_attempt_is_failed_and_retry_is_new(fixture):
    from threading import Event

    with sqlite3.connect(fixture.path) as conn:
        conn.row_factory = sqlite3.Row
        stop = Event()
        pipeline = MarkerDetectionPipeline(
            conn,
            "capture",
            fixture.config_id,
            0,
            2.39,
            marker_ids=["10", "11", "12"],
            dictionary="DICT_4X4_1000",
            capture_object_id=fixture.object_id,
            marker_body_definition_id="body",
            stop_event=stop,
        )

        def cancel(done, total, camera):
            if done == 3:
                stop.set()

        result = pipeline.run(on_progress=cancel)
        assert result.status == "failed"
        assert (
            conn.execute(
                "SELECT status FROM detection_runs WHERE id=?",
                (result.detection_run_id,),
            ).fetchone()[0]
            == "failed"
        )
        with pytest.raises(ProducerBindingError, match="completed"):
            finalise_object_to_db(conn, result.detection_run_id)
        retry = detect(conn, fixture)
        assert (
            retry.status == "complete"
            and retry.detection_run_id != result.detection_run_id
        )


def test_replaced_media_refuses_before_creating_run(fixture):
    with sqlite3.connect(fixture.path) as conn:
        conn.row_factory = sqlite3.Row
        conn.execute(
            "UPDATE capture_videos SET file_path=? WHERE id=?",
            (str(fixture.videos[1].path), "video0"),
        )
        conn.commit()
        with pytest.raises(ProducerBindingError, match="complete policy ledger"):
            detect(conn, fixture)
        assert conn.execute("SELECT count(*) FROM detection_runs").fetchone()[0] == 0


@pytest.mark.parametrize("allow", [False, True])
def test_interpolation_is_explicit_and_not_observed_support(fixture, allow):
    from dataclasses import replace

    with sqlite3.connect(fixture.path) as conn:
        conn.row_factory = sqlite3.Row
        doc = SyncConfigRepository(conn).load_policy(fixture.config_id).clock().document
        doc["policy"]["allow_interpolation"] = allow
        for video in doc["videos"].values():
            gap = video["intervals"][1]
            gap.update(
                support="interpolated",
                model_id="clock",
                evidence="none",
                qualification=dict(
                    id="synthetic-gap", status="qualified", max_gap_s=0.5
                ),
            )
            gap.pop("reason", None)
        key = import_time_map(conn, "capture", doc, verify_sources=False)
        f = replace(fixture, config_id=key)
        result = detect(conn, f)
        reports = []
        seq = finalise_object_to_db(
            conn, result.detection_run_id, timing_report=reports.append
        )
        count = conn.execute(
            "SELECT count(*) FROM pose_observations WHERE sequence_id=?", (seq,)
        ).fetchone()[0]
        assert count == (154 if allow else 137)
        if not allow:
            assert (
                sum(
                    c.frames
                    for c in reports[0].counts
                    if c.reason != "accepted" and c.reason != "outside_window"
                )
                == 17
            )
        else:
            clock = SyncConfigRepository(conn).load_policy(key).clock()
            assert all(
                clock.time_for_frame(
                    clock.address(v.video_id, v.intervals[1].first_frame)
                ).support
                == "interpolated"
                for v in clock.snapshot.videos
            )


def test_public_marker_cli_produces_and_finalises_policy_run(fixture):
    from click.testing import CliRunner
    from posetrak.cli.main import main

    runner = CliRunner()
    result = runner.invoke(
        main,
        [
            "--session",
            str(fixture.path),
            "detect",
            "run",
            "--type",
            "aruco",
            "--capture",
            "capture",
            "--sync",
            fixture.config_id,
            "--start",
            "0",
            "--end",
            "2.39",
            "--object",
            fixture.object_id,
        ],
    )
    assert result.exit_code == 0, result.output
    with sqlite3.connect(fixture.path) as conn:
        run = conn.execute("SELECT id FROM detection_runs").fetchone()[0]
    result = runner.invoke(
        main,
        [
            "--session",
            str(fixture.path),
            "sequence",
            "finalise-object",
            "--detection-run",
            run,
        ],
    )
    assert result.exit_code == 0, result.output
    assert "clock_reset=7 frames" in result.output and "sequence_id:" in result.output
