# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Reflective-dot detection on a time map: the same rows as on manual sync points."""

import json
import sqlite3

import cv2
import numpy as np
import pytest

from app.pose.finalise import finalise_object_to_db
from posetrak.db.sequence_dots import add_dots_to_sequence
from posetrak.db.timed_observations import build_sync_job
from posetrak.detection.marker_pipeline import MarkerDetectionPipeline
from posetrak.detection.frame_source import file_frame_numbers
from posetrak.sync.job import ProducerBindingError
from tools.gt.compare_detection_runs import check_numbering, compare, compare_sources, run_rows

from . import native_marker_fixture as marker_fixture
from .transfer_fixture import insert

# Frames 10 to 39 of the 25 fps videos.
START_S, END_S = 0.4, 1.6


@pytest.fixture(scope="module")
def media(tmp_path_factory):
    """Videos whose frame numbers are the same for both readers: evenly spaced from zero. A dot
    moves over each, a second one stays in place."""
    render = marker_fixture.image

    def with_dots(camera, sample, seconds):
        pixels, projected = render(camera, sample, seconds)
        pixels = pixels // 4
        cv2.circle(pixels, (60 + 9 * sample, 650), 6, (255, 255, 255), -1)
        cv2.circle(pixels, (880, 60), 6, (255, 255, 255), -1)
        return pixels, projected

    root = tmp_path_factory.mktemp("dot-media")
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(marker_fixture, "image", with_dots)
        return tuple(marker_fixture.render_video(root / f"video{n}.mkv", n, origin=0, vfr=False, omit=())
                     for n in range(3))


@pytest.fixture
def session(tmp_path, media):
    """The wand-timed capture with an equivalent manual-sync configuration beside it."""
    fixture = marker_fixture.seed_session(tmp_path, media)
    conn = sqlite3.connect(fixture.path)
    conn.row_factory = sqlite3.Row
    insert(conn, "sync_configs", id="manual", shot_id="capture")
    for n in range(3):
        for frame in (0, 50):
            insert(conn, "sync_points", sync_config_id="manual", camera_instance_id=f"camera{n}",
                   shot_video_id=f"video{n}", video_frame=frame, timestamp_s=frame / 25)
    conn.commit()
    yield conn, fixture
    conn.close()


def _rows(conn, config_id, **settings):
    result = MarkerDetectionPipeline(conn, "capture", config_id, START_S, END_S,
                                     detect_dots_for_cameras={"camera0", "camera1"}, **settings).run()
    assert result.status == "complete"
    rows = conn.execute(
        "SELECT shot_video_id,video_frame,region_type,keypoints,noise_scale FROM detection_keypoints "
        "WHERE detection_run_id=? ORDER BY 1,3,2", (result.detection_run_id,)).fetchall()
    return result.detection_run_id, [tuple(r) for r in rows]


@pytest.mark.parametrize("mode", [
    dict(dot_background_mode="blacklist"),
    dict(dot_bg_subtract=True, dot_threshold=40),
    dict(dot_threshold_by_camera={"camera1": 200}),
])
@pytest.mark.parametrize("step", [1, 3])
def test_a_time_map_run_stores_the_rows_of_a_manual_sync_run(session, mode, step):
    conn, fixture = session
    settings = dict(marker_ids=["10", "11", "12"], dictionary="DICT_4X4_1000", frame_step=step, **mode)
    _, manual = _rows(conn, "manual", **settings)
    run, mapped = _rows(conn, fixture.config_id, **settings)

    assert mapped == manual
    dots = {(r[0], r[1]) for r in mapped if r[2] == "dots"}
    assert dots == {(f"video{n}", frame) for n in (0, 1) for frame in range(10, 40, step)}
    # At least the moving dot is found in every frame.
    assert all(len(r[3]) > 4 for r in mapped if r[2] == "dots")
    stored = json.loads(conn.execute("SELECT config_json FROM detection_runs WHERE id=?", (run,)).fetchone()[0])
    assert stored["dot_detection"]["cameras"] == ["camera0", "camera1"]
    assert stored["dot_detection"]["bg_sample_count"] == 40
    assert "native_decoder" in stored
    assert {r[0] for r in conn.execute(
        "SELECT shot_video_id FROM detection_video_spaces WHERE detection_run_id=?", (run,))
    } == {"video0", "video1", "video2"}


def test_a_dots_only_run_decodes_only_the_dot_cameras(session):
    conn, fixture = session
    run, rows = _rows(conn, fixture.config_id, detect_coded=False, dot_background_mode="blacklist")

    assert {(r[0], r[2]) for r in rows} == {("video0", "dots"), ("video1", "dots")}
    assert {r[0] for r in conn.execute(
        "SELECT shot_video_id FROM detection_video_spaces WHERE detection_run_id=?", (run,))
    } == {"video0", "video1", "video2"}


def _sequence_rows(conn, sequence):
    return [tuple(r) for r in conn.execute(
        "SELECT camera_instance_id,video_frame,source,person_id,kp_blob,noise_scale FROM pose_observations "
        "WHERE sequence_id=? ORDER BY 1,3,2", (sequence,))]


def _times(conn, sequence):
    return [r[0] for r in conn.execute(
        "SELECT timestamp_s FROM pose_observations WHERE sequence_id=? "
        "ORDER BY camera_instance_id,source,video_frame", (sequence,))]


@pytest.mark.parametrize("coded", [True, False])
def test_finalisation_copies_the_dot_rows_as_a_manual_sync_run_does(session, coded):
    conn, fixture = session
    settings = dict(capture_object_id=fixture.object_id, marker_body_definition_id="body",
                    dot_background_mode="blacklist", dictionary="DICT_4X4_1000")
    settings.update(marker_ids=["10", "11", "12"] if coded else None, detect_coded=coded)
    manual_run, _ = _rows(conn, "manual", **settings)
    mapped_run, detected = _rows(conn, fixture.config_id, **settings)
    reports = []

    manual = finalise_object_to_db(conn, manual_run)
    mapped = finalise_object_to_db(conn, mapped_run, timing_report=reports.append)

    rows = _sequence_rows(conn, mapped)
    assert rows == _sequence_rows(conn, manual)
    assert sum(r[2] == "dots" for r in rows) == sum(r[2] == "dots" for r in detected) == 60
    assert sum(r[2] == "markers" for r in rows) == (90 if coded else 0)
    assert _times(conn, mapped) == pytest.approx(_times(conn, manual), abs=1e-9)
    # A frame counts once, whatever rows it has.
    assert sum(c.frames for c in reports[0].counts) == (90 if coded else 60)
    assert {c.reason for c in reports[0].counts} == {"accepted"}
    # Every camera of the timing configuration is bound, so readers can admit the sequence.
    assert len(build_sync_job(conn, mapped).producers) == 3


def test_finalisation_refuses_a_run_with_neither_marker_ids_nor_dots(session):
    conn, fixture = session
    run, _ = _rows(conn, fixture.config_id, capture_object_id=fixture.object_id,
                   marker_body_definition_id="body", detect_coded=False)
    conn.execute("DELETE FROM detection_keypoints WHERE detection_run_id=?", (run,))
    conn.commit()

    with pytest.raises(ProducerBindingError, match="slot order"):
        finalise_object_to_db(conn, run)
    assert conn.execute("SELECT count(*) FROM pose_observation_sequences").fetchone()[0] == 0


def test_a_range_without_frames_creates_no_run(session):
    conn, fixture = session
    pipeline = MarkerDetectionPipeline(conn, "capture", fixture.config_id, 100.0, 101.0, detect_coded=False,
                                       detect_dots_for_cameras={"camera0"})
    with pytest.raises(ValueError, match="No video frames"):
        pipeline.run()
    assert conn.execute("SELECT count(*) FROM detection_runs").fetchone()[0] == 0


def test_the_comparison_tool_finds_the_readers_and_runs_alike(session):
    conn, fixture = session
    settings = dict(marker_ids=["10", "11", "12"], dictionary="DICT_4X4_1000", dot_background_mode="blacklist")
    manual_run, _ = _rows(conn, "manual", **settings)
    mapped_run, _ = _rows(conn, fixture.config_id, **settings)
    said = []

    assert compare(run_rows(conn, manual_run), run_rows(conn, mapped_run), out=said.append)
    assert compare_sources(conn, mapped_run, out=said.append)
    assert compare_sources(conn, manual_run, out=said.append)
    assert check_numbering(conn, out=said.append)
    assert sum("number 0 of 64 frames differently" in line for line in said) == 6


def test_the_comparison_tool_reports_a_moved_dot_and_a_missing_frame(session):
    conn, fixture = session
    run, _ = _rows(conn, fixture.config_id, detect_coded=False, dot_background_mode="blacklist")
    before = run_rows(conn, run)
    after = dict(before)
    first, second = sorted(after)[:2]
    moved = np.frombuffer(after[first], dtype=np.float32).copy()
    moved[1] += 0.5  # x of the first candidate, after the candidate count
    after[first] = moved.tobytes()
    del after[second]
    said = []

    assert not compare(before, after, out=said.append)
    assert "1 only in A, 0 only in B, 1 differ" in said[0]
    assert "position 1 up to 0.500 px, tracklet id 0" in said[0]


def test_file_frame_numbers_differ_for_a_late_start():
    times = np.arange(5) / 25

    assert file_frame_numbers(times).tolist() == [0, 1, 2, 3, 4]
    assert file_frame_numbers(times + 0.4).tolist() == [10, 11, 12, 13, 14]


def _coded_sequence_and_dots_run(conn, config_id):
    """An object sequence without dots, and a separate dots run of the same configuration."""
    settings = dict(capture_object_id="", marker_body_definition_id="body", dictionary="DICT_4X4_1000")
    settings["capture_object_id"] = conn.execute("SELECT id FROM capture_objects").fetchone()[0]
    coded = MarkerDetectionPipeline(conn, "capture", config_id, START_S, END_S,
                                    marker_ids=["10", "11", "12"], **settings).run().detection_run_id
    dots, _ = _rows(conn, config_id, detect_coded=False, dot_background_mode="blacklist", **settings)
    return finalise_object_to_db(conn, coded), dots


def test_added_dots_equal_those_of_a_manual_sync_sequence(session):
    conn, fixture = session
    manual, manual_dots = _coded_sequence_and_dots_run(conn, "manual")
    mapped, mapped_dots = _coded_sequence_and_dots_run(conn, fixture.config_id)

    assert add_dots_to_sequence(conn, manual_dots, manual) == add_dots_to_sequence(conn, mapped_dots, mapped)

    rows = _sequence_rows(conn, mapped)
    assert rows == _sequence_rows(conn, manual)
    assert sum(r[2] == "dots" for r in rows) == 60
    assert _times(conn, mapped) == pytest.approx(_times(conn, manual), abs=1e-9)
    with pytest.raises(RuntimeError, match="already has"):
        add_dots_to_sequence(conn, mapped_dots, mapped)
    assert add_dots_to_sequence(conn, mapped_dots, mapped, replace=True).inserted == 60


def test_dots_of_a_camera_the_sequence_has_no_frame_numbering_for_are_refused(session):
    conn, fixture = session
    mapped, dots = _coded_sequence_and_dots_run(conn, fixture.config_id)
    # A sequence of the same run that records the first camera only, as a pose sequence
    # records only the cameras it has observations from.
    insert_copy = ("INSERT INTO pose_observation_sequences(id,shot_id,sync_config_id,time_start_s,time_end_s,"
                   "pose_model,pixels_are_undistorted) SELECT 'one-camera',shot_id,sync_config_id,time_start_s,"
                   "time_end_s,pose_model,pixels_are_undistorted FROM pose_observation_sequences WHERE id=?")
    conn.execute(insert_copy, (mapped,))
    conn.execute("INSERT INTO sync_observation_spaces SELECT 'one-camera',shot_video_id,ledger_id,index_space_id,"
                 "verification_json FROM sync_observation_spaces WHERE sequence_id=? AND shot_video_id='video0'",
                 (mapped,))
    conn.commit()

    with pytest.raises(ValueError, match="camera camera1: the sequence records no verified frame numbering"):
        add_dots_to_sequence(conn, dots, "one-camera")
    assert conn.execute("SELECT count(*) FROM pose_observations WHERE sequence_id='one-camera'").fetchone()[0] == 0
    assert add_dots_to_sequence(conn, dots, "one-camera", cameras={"camera0"}).inserted == 30
