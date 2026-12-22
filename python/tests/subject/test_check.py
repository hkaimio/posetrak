# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""The calibration trial check, from joint angles and from a session database."""

from __future__ import annotations

import json

import numpy as np
import pytest
import yaml
from click.testing import CliRunner

from posetrak.cli.main import main
from posetrak.db.db import create_session, generate_id, open_session
from posetrak.db.manage_person import create_person, set_default_skeleton
from posetrak.db.manage_skeleton import import_skeleton_str
from posetrak.subject import calibrations, keypoint_errors
from posetrak.subject.check import JOINTS, RATE_HZ, check_trial, measure_parts
from tests.db.deletion_session import row

SECOND = int(RATE_HZ)


def _body(frames: int, heading: np.ndarray, arm: np.ndarray, knee: np.ndarray) -> dict[str, np.ndarray]:
    """Joint positions of a stick figure: *heading* (rad) about z, *arm* elevation from hanging and
    *knee* bend (rad, 0 straight), per frame."""
    points = {name: np.zeros((frames, 3)) for name in JOINTS}
    for t in range(frames):
        yaw = np.array([[np.cos(heading[t]), -np.sin(heading[t]), 0], [np.sin(heading[t]), np.cos(heading[t]), 0],
                        [0, 0, 1]])
        drop = 0.45 * (1 - np.cos(knee[t]))
        for side, x in (("l", -1.0), ("r", 1.0)):  # facing +y, the left is -x
            hip = np.array([0.1 * x, 0, 1.0 - drop])
            kneep = hip + [0, 0.45 * np.sin(knee[t] / 2), -0.45 * np.cos(knee[t] / 2)]
            ankle = kneep + [0, -0.45 * np.sin(knee[t] / 2), -0.45 * np.cos(knee[t] / 2)]
            shoulder = np.array([0.2 * x, 0, 1.5 - drop])
            out = np.array([x * np.sin(arm[t]), 0, -np.cos(arm[t])])
            elbow = shoulder + 0.3 * out
            bend = (1.5 if t % 40 < 20 else 0.1)
            wrist = elbow + 0.25 * (out * np.cos(bend) + np.array([0, np.sin(bend), 0]))
            for name, value in (("hip", hip), ("knee", kneep), ("ankle", ankle), ("shoulder", shoulder),
                                ("elbow", elbow), ("wrist", wrist), ("eye", [0.03 * x, 0.1, 1.7 - drop]),
                                ("finger", wrist)):
                points[f"{side}_{name}"][t] = yaw @ np.asarray(value, float)
    return points


def _routine(turn: bool, bends: bool) -> dict[str, np.ndarray]:
    frames = 20 * SECOND
    t = np.arange(frames) / SECOND
    arm = np.where(t < 3, np.pi / 2, np.pi / 2 * (1 + np.sin(2 * t)))
    knee = np.where((t > 12) & (t < 18), (1 - np.cos(2 * np.pi * (t - 12) / 2)) * 0.75, 0.0) * bends
    heading = np.where((t > 3) & (t < 12), 2 * np.pi * (t - 3) / 9, 0.0) * turn
    return _body(frames, heading, arm, knee)


def _verdicts(points) -> dict[str, bool]:
    return {p.name: p.ok for p in measure_parts(points)}


def test_a_full_routine_has_the_required_parts():
    verdicts = _verdicts(_routine(turn=True, bends=True))
    assert verdicts["t-pose"] and verdicts["turn"] and verdicts["knee bend"] and verdicts["arm movement"]


def test_a_missing_turn_and_knee_bend_are_named():
    parts = {p.name: p for p in measure_parts(_routine(turn=False, bends=False))}
    assert not parts["turn"].ok and "no turn" in parts["turn"].missing
    assert not parts["knee bend"].ok and "no knee bends" in parts["knee bend"].missing
    assert parts["t-pose"].ok
    assert not any(p.missing for p in parts.values() if not p.required)


def _session(path):
    """A session with one capture, four cameras, one pose sequence per person of a standing T-pose."""
    conn = create_session(path / "session.db")
    insert = lambda table, **values: row(conn, table, **values)
    f8 = lambda a: np.asarray(a, "<f8").tobytes()
    conn.execute("PRAGMA foreign_keys = OFF")
    insert("mocap_sessions", id="session", recorded_at="2026-01-01")
    insert("extrinsic_calibrations", id="extrinsic", session_id="session")
    insert("captures", id="capture", session_id="session", capture_number=1, extrinsic_calibration_id="extrinsic")
    insert("camera_models", id="model", manufacturer="m", model_name="n")
    insert("intrinsics_calibrations", id="intr", camera_mode_id="mode", fx=1000.0, fy=1000.0, cx=960.0, cy=540.0,
           dist_coeffs=f8(np.zeros(4)), calibrated_at="2026-01-01")
    projections = []
    for i, azimuth in enumerate(np.radians([0, 90, 180, 270])):
        camera = f"cam{i}"
        centre = np.array([4 * np.sin(azimuth), 4 * np.cos(azimuth), 1.2])
        ahead = np.array([0, 0, 1.2]) - centre
        ahead /= np.linalg.norm(ahead)
        right = np.cross(ahead, [0, 0, 1.0])
        R = np.stack([right, np.cross(ahead, right), ahead])
        t = -R @ centre
        insert("camera_instances", id=camera, camera_model_id="model", label=camera)
        insert("extrinsic_entries", extrinsic_calibration_id="extrinsic", camera_instance_id=camera, R=f8(R), t=f8(t))
        insert("capture_videos", id=f"video{i}", shot_id="capture", camera_instance_id=camera, file_path="x.mp4",
               first_video_frame=0, last_video_frame=1000, actual_fps=30.0, intrinsics_calibration_id="intr")
        projections.append(np.array([[1000, 0, 960], [0, 1000, 540], [0, 0, 1.0]]) @ np.column_stack([R, t]))
    insert("trials", id="trial", capture_id="capture", name="calib", time_start_s=0.0, time_end_s=3.0,
           role="calibration")
    return conn, insert, projections


def _add_person(conn, insert, projections, name):
    person = create_person(conn, "capture", name)
    sequence = generate_id()
    insert("pose_observation_sequences", id=sequence, shot_id="capture", sync_config_id="sync", time_start_s=0.0,
           time_end_s=3.0)
    insert("sequence_persons", sequence_id=sequence, person_id=0, person_name=name, capture_person_id=person,
           subject_id=person)
    names = [n for n, _ in JOINTS.values()]
    for k, landmark in enumerate(names):
        insert("pose_sequence_keypoints", sequence_id=sequence, obs_source="body", keypoint_idx=k,
               name=f"soma77:{landmark}", source="soma77")
    frames = 3 * SECOND
    flat = np.zeros(frames)
    points = _body(frames, flat, flat + np.pi / 2, flat)
    for c, P in enumerate(projections):
        for frame in range(frames):
            h = np.array([P @ np.append(points[joint][frame], 1) for joint in JOINTS])
            kp = np.column_stack([h[:, :2] / h[:, 2:], np.ones(len(h))])
            insert("pose_observations", sequence_id=sequence, camera_instance_id=f"cam{c}", video_frame=frame,
                   timestamp_s=frame / RATE_HZ, person_id=0, kp_blob=kp.astype("<f4").tobytes())
    return person


def test_check_stores_a_row_per_person(tmp_path):
    conn, insert, projections = _session(tmp_path)
    first = _add_person(conn, insert, projections, "A")
    second = _add_person(conn, insert, projections, "B")
    results = [check_trial(conn, "trial", person) for person in (first, second)]
    assert results[0].failed == ["turn", "knee bend", "arm movement", "trunk bend"]
    assert set(results[0].cameras.values()) == {1.0}
    for person, result in zip((first, second), results):
        stored = calibrations.latest_results(conn, "trial", person)["check"]
        assert stored["id"] == result.id and stored["accepted_at"] is None and stored["skeleton_id"] is None
        parts = {p["name"]: p["ok"] for p in json.loads(stored["metrics_json"])["parts"]}
        assert parts["t-pose"] and not parts["turn"]


def test_a_camera_that_disagrees_is_named_and_fails_nothing(tmp_path):
    conn, insert, projections = _session(tmp_path)
    shifted = list(projections)
    shifted[1] = np.array([[1.0, 0, 0], [0, 1, 80], [0, 0, 1]]) @ shifted[1]  # its keypoints 80 px lower
    person = _add_person(conn, insert, shifted, "A")
    result = check_trial(conn, "trial", person)
    assert len(result.warnings) == 1 and "check this camera's calibration" in result.warnings[0]
    assert result.warnings[0].startswith(max(result.reprojection_px, key=result.reprojection_px.get) + ":")
    metrics = json.loads(calibrations.latest_results(conn, "trial", person)["check"]["metrics_json"])
    assert metrics["warnings"] == result.warnings and metrics["reprojection_px"] == result.reprojection_px
    assert result.failed == ["turn", "knee bend", "arm movement", "trunk bend"]


def test_a_person_without_pose_detection_is_refused(tmp_path):
    conn, insert, projections = _session(tmp_path)
    nobody = create_person(conn, "capture", "C")
    with pytest.raises(ValueError, match="pose detection"):
        check_trial(conn, "trial", nobody)


def test_the_accepted_calibration_follows_the_person_across_captures(tmp_path):
    conn, insert, _ = _session(tmp_path)
    insert("captures", id="capture2", session_id="session", capture_number=2)
    here = create_person(conn, "capture", "A")
    there = create_person(conn, "capture2", "A")
    assert calibrations.accepted_calibration(conn, there) is None
    result = calibrations.add_result(conn, here, "trial", "body", method={}, metrics={}, skeleton_id="skel",
                                     accepted_at="2026-01-02")
    assert calibrations.accepted_calibration(conn, there)["id"] == result
    assert [t["id"] for t in calibrations.calibration_trials(conn, "capture")] == ["trial"]
    calibrations.set_trial_role(conn, "trial", None)
    assert calibrations.accepted_calibration(conn, there) is None

    conn.execute("UPDATE capture_persons SET default_calibration_id = ? WHERE id = ?", (result, here))
    set_default_skeleton(conn, here, "other")
    assert conn.execute("SELECT default_calibration_id FROM capture_persons WHERE id = ?", (here,)).fetchone()[0] is None


def test_a_version_100_session_is_upgraded(tmp_path):
    path = tmp_path / "old.db"
    conn = create_session(path)
    conn.executescript(
        "DROP TABLE subject_keypoint_models; DROP TABLE subject_calibrations;"
        "ALTER TABLE trials DROP COLUMN role; ALTER TABLE capture_persons DROP COLUMN default_calibration_id;"
        "ALTER TABLE capture_objects DROP COLUMN default_calibration_id; PRAGMA user_version = 100;")
    conn.close()
    conn = open_session(path)
    columns = {r["name"] for r in conn.execute("PRAGMA table_info(trials)")}
    assert "role" in columns and conn.execute("SELECT count(*) FROM subject_calibrations").fetchone()[0] == 0


def test_the_command_prints_the_missing_parts_and_stores_the_check(tmp_path):
    conn, insert, projections = _session(tmp_path)
    person = _add_person(conn, insert, projections, "A")
    conn.commit()
    result = CliRunner().invoke(main, ["--session", str(tmp_path / "session.db"), "subject", "check-trial", "calib"])
    assert result.exit_code == 0, result.output
    assert "no turn" in result.output
    stored = calibrations.latest_results(conn, "trial", person)["check"]
    assert f"stored as {stored['id']}" in result.output


def test_fit_keypoints_writes_a_skeleton_moved_by_the_bias_of_the_detections(tmp_path, monkeypatch):
    conn, insert, projections = _session(tmp_path)
    _add_person(conn, insert, projections, "A")
    monkeypatch.setattr(keypoint_errors, "MIN_SAMPLES", 20)
    flat = np.zeros(1)
    still = {j: p[0] for j, p in _body(1, flat, flat + np.pi / 2, flat).items()}
    offsets = {JOINTS[j][0]: still[j].copy() for j in ("l_shoulder", "r_shoulder", "l_hip", "r_hip")}
    offsets["LeftArm"][0] += 0.02  # the marker is 2 cm beside where the keypoint is seen
    skeleton = import_skeleton_str(conn, yaml.safe_dump({
        "name": "statue", "joints": [{"name": "root", "type": "root", "parent": None, "offset": [0, 0, 0]}],
        "markers": [{"name": n, "parent": "root", "offset": [float(v) for v in o], "landmark": f"soma77:{n}"}
                    for n, o in offsets.items()]}), name="statue")
    sequence = conn.execute("SELECT id FROM pose_observation_sequences").fetchone()[0]
    conn.execute("UPDATE pose_observation_sequences SET pixels_are_undistorted = 1")
    insert("tracking_runs", id="dots-only", observation_sequence_id=sequence, skeleton_id=skeleton,
           extrinsic_calibration_id="extrinsic")
    for step in range(3 * SECOND):
        insert("tracking_results", run_id="dots-only", person_id=0, tracker_step=step, timestamp_s=step / RATE_HZ,
               state=np.zeros(12).tobytes(), is_smoothed=0)
    conn.commit()
    result = CliRunner().invoke(main, ["--session", str(tmp_path / "session.db"), "subject", "fit-keypoints",
                                       "--reference", "dots-only", "--skip", "0", "--name", "fitted"])
    assert result.exit_code == 0, result.output
    content = conn.execute("SELECT yaml_content FROM skeletons WHERE name = 'statue (fitted)' AND parent_id = ?",
                           (skeleton,)).fetchone()[0]
    moved = {m["name"]: m["offset"] for m in yaml.safe_load(content)["markers"]}
    assert np.allclose(moved["LeftArm"], still["l_shoulder"], atol=1e-3)
    assert np.allclose(moved["RightLeg"], still["r_hip"], atol=1e-3)
