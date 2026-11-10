# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Actual native DB camera/observation input, not a standalone lookup mock."""
import json
import os
from pathlib import Path
import struct
import subprocess

import pytest
from posetrak.db.time_maps import import_time_map, register_observation_space
from posetrak.sync.time_map import validate_translation
from .test_time_maps import document


@pytest.mark.parametrize("mode", ["strict", "approximate", "calibrated", "foreign-decoder", "all-invalid"])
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
    conn.execute("INSERT INTO extrinsic_entries VALUES ('extrinsics','camera',?,?)",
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
        doc["videos"]["video"]["intervals"] = [
            {"first_frame": 0, "end_frame": 100, "support": "invalid", "reason": "clock_reset"}]
    config = import_time_map(conn, "capture", doc, verify_sources=False)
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
        return subprocess.run([binary, db_path, str(map_path), config, str(openpose_path)], text=True, capture_output=True)
    missing = run()
    assert missing.returncode != 0 and "unverified_frame_index_space" in missing.stderr
    register_observation_space(conn, "seq", "video", index_space,
                               {"source_sha256": "source", "validation_method": "decoded-native-pts"})
    conn.commit()
    process = run()
    if mode == "all-invalid":
        assert process.returncode != 0
        report = json.loads(process.stdout)
        assert report["counts"] == {"clock_reset": 5}
        assert report["kept_frames"] == 0
        return
    assert process.returncode == 0, process.stderr
    assert "consumer=openpose camera=test video=video reason=clock_reset input_frames=1" in process.stderr
    assert "consumer=labelled" not in process.stderr
    actual = json.loads(process.stdout)
    for name, report in actual["reports"].items():
        assert report["input_frames"] == 5
        assert report["kept_frames"] == (1 if name == "windowed_dots" else 2)
        assert report["outside_window_frames"] == (1 if name == "windowed_dots" else 0)
        assert report["counts"] == {
            "clock_reset": 1,
            "unqualified_extrapolation": 1,
            "contradictory_evidence": 1,
        }
        assert report["sample_count"] == (1 if name == "labelled" else 0)
        assert report["samples_truncated"] is True
    assert actual["support"][2:] == [
        [40, 60, False, "clock_reset"],
        [60, 80, False, "unqualified_extrapolation"],
        [80, 100, False, "contradictory_evidence"],
    ]
    assert actual["selected_canonical"] == 1
    assert actual["selected_producer"] == (None if mode == "foreign-decoder" else 1)
    expected_frames = [0, 0, 1, 1] if mode == "foreign-decoder" else [10, 10, 30, 30]
    expected_times = [-1.975, -1.975, -1.925, -1.925]
    for key in ["dots", "labelled", "keypoints"]:
        assert [v["frame"] for v in actual[key]] == expected_frames
        assert [v["time_s"] for v in actual[key]] == pytest.approx(expected_times)
    assert [v["frame"] for v in actual["choice_frames"]] == expected_frames[::2]
    assert [v["time_s"] for v in actual["choice_frames"]] == pytest.approx(expected_times[::2])
    assert [v["frame"] for v in actual["pairs"]] == expected_frames[::2]
    assert [v["time_s"] for v in actual["pairs"]] == pytest.approx(expected_times[::2])
    assert [v["frame"] for v in actual["windowed_dots"]] == expected_frames[2:]
    assert [v["time_s"] for v in actual["windowed_dots"]] == pytest.approx(expected_times[2:])
    assert [v["frame"] for v in actual["windowed_keypoints"]] == expected_frames[2:]
    assert [v["time_s"] for v in actual["windowed_keypoints"]] == pytest.approx(expected_times[2:])
    assert [v["time_s"] for v in actual["openpose"]] == pytest.approx(expected_times[:2])
    assert [v["frame"] for v in actual["windowed_labelled"]] == expected_frames[2:]
    assert [v["time_s"] for v in actual["windowed_labelled"]] == pytest.approx(expected_times[2:])
    if mode in ("strict", "foreign-decoder"):
        assert actual["point_query"]["reason"] == "temporal_calibration_required"
        assert actual["point_query"]["uncertainty"]["evaluated_clock_variance_s2"] is None
    elif mode == "calibrated":
        assert actual["point_query"]["time_s"] == pytest.approx(-1.975 - .0008)
