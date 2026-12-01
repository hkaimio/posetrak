# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Actual native DB camera/observation input, not a standalone lookup mock."""
import json
import os
from pathlib import Path
import struct
import subprocess
from copy import deepcopy

import pytest
from posetrak.db.time_maps import import_time_map, register_observation_space
from posetrak.db.timed_observations import build_sync_job, read_labelled_observations
from posetrak.sync.job import ObservationQuery
from posetrak.sync.time_map import validate_translation
from .test_time_maps import document


@pytest.mark.parametrize("mode", ["strict", "approximate", "calibrated", "foreign-decoder", "all-invalid", "retimed"])
def test_native_database_consumer_filters_policy(session_db, tmp_path, mode):
    binary = os.environ.get("POSETRAK_TIME_MAP_CONSUMER")
    if not binary:
        pytest.skip("Set POSETRAK_TIME_MAP_CONSUMER to the built time-map-consumer executable")
    conn = session_db
    conn.execute("INSERT INTO mocap_sessions(id,recorded_at) VALUES ('session','test')")
    conn.execute("INSERT INTO captures(id,session_id,capture_number) VALUES ('capture','session',1)")
    conn.execute("INSERT INTO camera_models(id,manufacturer,model_name) VALUES ('model','test','test')")
    conn.execute("INSERT INTO camera_instances(id,camera_model_id,label) VALUES ('camera','model','test')")
    conn.execute("INSERT INTO camera_modes(id,camera_model_id,width_px,height_px,nominal_fps) VALUES ('mode','model',100,100,999)")
    conn.execute("INSERT INTO intrinsics_calibrations(id,camera_mode_id,calibrated_at,fx,fy,cx,cy,image_width,image_height) "
                 "VALUES ('intrinsics','mode','test',100,100,50,50,100,100)")
    conn.execute("INSERT INTO extrinsic_calibrations(id,session_id,calibrated_at) VALUES ('extrinsics','session','test')")
    conn.execute("UPDATE captures SET extrinsic_calibration_id='extrinsics' WHERE id='capture'")
    conn.execute("INSERT INTO extrinsic_entries(extrinsic_calibration_id,camera_instance_id,R,t) VALUES ('extrinsics','camera',?,?)",
                 (struct.pack('<9d',1,0,0,0,1,0,0,0,1),struct.pack('<3d',0,0,0)))
    conn.execute("INSERT INTO capture_videos(id,shot_id,camera_instance_id,file_path,first_video_frame,last_video_frame,actual_fps,camera_mode_id,intrinsics_calibration_id) "
                 "VALUES ('video','capture','camera','missing.mp4',0,99,999,'mode','intrinsics')")
    doc = document()
    doc["policy"]["allow_reference_approximation"] = mode == "approximate"
    ledger = doc["videos"]["video"]["ledger"]
    index_space = ledger["id"]
    frames = [10,30,50,70,90]
    if mode == "foreign-decoder":
        rows = [dict(ledger["frames"][i], ordinal=j) for j, i in enumerate(frames)]
        translation = validate_translation(ledger, rows, source_sha256="source", decoder="other")
        ledger["translations"] = [translation]
        index_space = translation["id"]
        frames = list(range(5))
    if mode == "calibrated":
        doc["videos"]["video"]["models"][0]["temporal_calibration"] = {
            "id": "readout", "status": "calibrated", "mode_id": "mode", "transform_id": "native-v1",
            "row_s_per_pixel": 1e-5, "column_s_per_pixel": 0.}
    if mode == "all-invalid":
        doc["videos"]["video"]["intervals"] = []
    config = import_time_map(conn, "capture", doc, verify_sources=False)
    run_config = config
    if mode == "retimed":
        doc = deepcopy(doc)
        doc["videos"]["video"]["models"][0]["offset_s"] += 0.03
        run_config = import_time_map(conn, "capture", doc, verify_sources=False)
    conn.execute("INSERT INTO pose_observation_sequences(id,shot_id,sync_config_id,time_start_s,time_end_s,pixels_are_undistorted) "
                 "VALUES ('seq','capture',?,-2,0,0)", (config,))
    conn.execute("INSERT INTO capture_persons(id,capture_id,name,created_at) VALUES ('person','capture','actor','fixture')")
    conn.execute("INSERT INTO sequence_persons VALUES ('seq',0,'actor','person','person')")
    blob = struct.pack('<i18f',2,10,20,3,1,2,2,0,0,1,10,80,3,1,2,2,0,0,2)
    for frame in frames:
        conn.execute("INSERT INTO pose_observations(sequence_id,camera_instance_id,video_frame,person_id,source,timestamp_s,kp_blob) "
                     "VALUES ('seq','camera',?,0,'dots',12345,?)", (frame, blob))
    for frame in frames:
        for source, blob in [
            ("body", struct.pack("<6f", 10, 20, 1, 10, 80, 1)),
            ("kp_candidates", struct.pack("<ii12f", 2, 6, 0, 10, 20, 1, 0, 1, 1, 10, 80, 1, 0, 2)),
        ]:
            conn.execute("INSERT INTO pose_observations(sequence_id,camera_instance_id,video_frame,person_id,source,timestamp_s,kp_blob) "
                         "VALUES ('seq','camera',?,0,?,12345,?)", (frame, source, blob))
    for index, name in enumerate(["parent", "child"]):
        conn.execute("INSERT INTO pose_sequence_keypoints(sequence_id,obs_source,keypoint_idx,name,source) "
                     "VALUES ('seq','kp_candidates',?,?, 'test')", (index, name))
    conn.commit()
    openpose_path = tmp_path / "openpose.json"
    openpose_path.write_text(json.dumps({"frame_index_space_id": index_space, "frame_ordinal": frames[0], "unsupported_frame_ordinal": frames[2],
        "people": [{"pose_keypoints_2d": [10, 20, 1, 10, 80, 1]}]}), encoding="utf-8")
    map_path = tmp_path/"map.json"
    map_path.write_text(json.dumps(doc), encoding="utf-8")
    db_path = conn.execute("PRAGMA database_list").fetchone()[2]
    def run():
        return subprocess.run([binary, db_path, str(map_path), run_config, str(openpose_path)], text=True, capture_output=True)
    missing = run()
    assert missing.returncode != 0 and "unverified_frame_index_space" in missing.stderr
    register_observation_space(conn, "seq", "video", index_space,
                               {"source_sha256": "source", "validation_method": "decoded-native-pts"})
    conn.commit()
    process = run()
    if mode == "all-invalid":
        assert process.returncode != 0
        report = json.loads(process.stdout)
        assert report["counts"] == {"unsupported_interval": 5}
        assert report["kept_frames"] == 0
        return
    assert process.returncode == 0, process.stderr
    assert "consumer=openpose camera=test video=video reason=unsupported_interval input_frames=1" in process.stderr
    assert "consumer=labelled" not in process.stderr
    actual = json.loads(process.stdout)
    if mode == "retimed":
        python_job = build_sync_job(conn, "seq", sync_config_id=run_config)
        python_result = read_labelled_observations(
            conn, ObservationQuery("seq", person_id=0), python_job
        )
        python_times = {frame.producer_ordinal: frame.estimate.time_s
                        for frame in python_result.frames}
        cpp_times = {row["frame"]: row["time_s"] for row in actual["labelled"]}
        assert cpp_times == pytest.approx(python_times)
    for name, report in actual["reports"].items():
        assert report["input_frames"] == 5
        if mode == "retimed" and name == "windowed_dots":
            assert report["kept_frames"] == 0
            assert report["outside_window_frames"] == 4
        else:
            assert report["kept_frames"] == (1 if name == "windowed_dots" else 4)
            assert report["outside_window_frames"] == (3 if name == "windowed_dots" else 0)
        assert report["counts"] == {"unsupported_interval": 1}
        assert report["sample_count"] == (1 if name == "labelled" else 0)
        assert report["samples_truncated"] is (name != "labelled")
        assert report["support_counts"] == {
            "observed": 1, "predicted": 2, "unqualified": 1
        }
    assert actual["support"][2:] == [
        [40, 60, False, "unsupported_interval"],
        [60, 80, True, "ok"],
        [80, 100, True, "outside_tested_envelope"],
    ]
    assert actual["selected_canonical"] == 1
    assert actual["selected_producer"] == (None if mode == "foreign-decoder" else 1)
    expected_frames = (
        [0, 0, 1, 1, 3, 3, 4, 4]
        if mode == "foreign-decoder"
        else [10, 10, 30, 30, 70, 70, 90, 90]
    )
    expected_times = [
        -1.975, -1.975, -1.925, -1.925,
        -1.825, -1.825, -1.775, -1.775,
    ]
    if mode == "retimed":
        expected_times = [time + 0.03 for time in expected_times]
    for key in ["dots", "labelled", "keypoints"]:
        assert [v["frame"] for v in actual[key]] == expected_frames
        assert [v["time_s"] for v in actual[key]] == pytest.approx(expected_times)
    expected_support = (
        {0: "observed", 1: "predicted", 3: "predicted", 4: "unqualified"}
        if mode == "foreign-decoder"
        else {10: "observed", 30: "predicted", 70: "predicted", 90: "unqualified"}
    )
    for key in ["dots", "labelled", "keypoints"]:
        assert {v["frame"]: v["support_kind"] for v in actual[key]} == expected_support
    assert [v["frame"] for v in actual["choice_frames"]] == expected_frames[::2]
    assert [v["time_s"] for v in actual["choice_frames"]] == pytest.approx(expected_times[::2])
    assert [v["frame"] for v in actual["pairs"]] == expected_frames[::2]
    assert [v["time_s"] for v in actual["pairs"]] == pytest.approx(expected_times[::2])
    expected_window_frames = [] if mode == "retimed" else expected_frames[2:4]
    expected_window_times = [] if mode == "retimed" else expected_times[2:4]
    assert [v["frame"] for v in actual["windowed_dots"]] == expected_window_frames
    assert [v["time_s"] for v in actual["windowed_dots"]] == pytest.approx(expected_window_times)
    assert [v["frame"] for v in actual["windowed_keypoints"]] == expected_window_frames
    assert [v["time_s"] for v in actual["windowed_keypoints"]] == pytest.approx(expected_window_times)
    assert [v["time_s"] for v in actual["openpose"]] == pytest.approx(expected_times[:2])
    if mode == "strict":
        assert [row["frame"] for row in actual["filter_step_before"]] == [30, 30, 30]
        assert actual["filter_step_after"] == []
    if mode == "retimed":
        assert actual["filter_step_before"] == []
        assert [row["frame"] for row in actual["filter_step_after"]] == [30, 30, 30]
        assert actual["windowed_labelled"] == []
        assert [v["frame"] for v in actual["retimed_boundary"]] == [30, 30]
        assert [v["time_s"] for v in actual["retimed_boundary"]] == pytest.approx([-1.895, -1.895])
    else:
        assert [v["frame"] for v in actual["windowed_labelled"]] == expected_frames[2:4]
        assert [v["time_s"] for v in actual["windowed_labelled"]] == pytest.approx(expected_times[2:4])
    if mode == "strict":
        # A keypoint excluded by an edit on one frame is gone from that frame only, with the
        # pairs it was part of; the edit is addressed by the frame's native ordinal.
        conn.execute("INSERT INTO pose_observation_edits(id,sequence_id,camera_instance_id,video_frame,kp_blob,kp_mask) "
                     "VALUES ('edit','seq','camera',30,?,?)", (struct.pack("<6f", 0, 0, 0, 10, 80, 1), b""))
        conn.commit()
        process = run()
        assert process.returncode == 0, process.stderr
        edited = json.loads(process.stdout)
        expected = list(actual["labelled"])
        expected.remove(next(row for row in expected if row["frame"] == 30))
        assert edited["labelled"] == expected
        assert edited["pairs"] == [row for row in actual["pairs"] if row["frame"] != 30]
        assert edited["dots"] == actual["dots"] and edited["keypoints"] == actual["keypoints"]
    if mode in ("strict", "foreign-decoder"):
        assert actual["point_query"]["reason"] == "temporal_calibration_required"
        assert actual["point_query"]["uncertainty"]["evaluated_clock_variance_s2"] is None
    elif mode == "calibrated":
        assert actual["point_query"]["time_s"] == pytest.approx(-1.975 - .0008)
