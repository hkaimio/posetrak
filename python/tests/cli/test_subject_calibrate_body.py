# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""``posetrak subject calibrate-body`` on a session of synthetic keypoints."""

import json
import sqlite3
import sys
from pathlib import Path

import numpy as np
import yaml

from posetrak.cli.main import main
from posetrak.db.db import create_session, generate_id, open_registry
from posetrak.db.manage_skeleton import seed_default_skeletons

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "subject"))
from test_body import _synthetic  # noqa: E402


def _session(path: Path, kp, cams) -> str:
    conn = create_session(path)
    sid, cap, ext, sync, seq, person, trial = (generate_id() for _ in range(7))
    conn.execute("INSERT INTO mocap_sessions (id, recorded_at) VALUES (?, '2026-01-01')", (sid,))
    conn.execute("INSERT INTO extrinsic_calibrations (id, session_id, calibrated_at) VALUES (?, ?, 'now')", (ext, sid))
    conn.execute("INSERT INTO captures (id, session_id, extrinsic_calibration_id, capture_number) VALUES (?, ?, ?, 1)",
                 (cap, sid, ext))
    conn.execute("INSERT INTO sync_configs (id, shot_id, created_by) VALUES (?, ?, 'test')", (sync, cap))
    conn.execute("INSERT INTO camera_models (id, manufacturer, model_name) VALUES ('m', 'T', 'T')")
    conn.execute("INSERT INTO camera_modes (id, camera_model_id) VALUES ('mode', 'm')")
    for c, cam_id in enumerate(cams.ids):
        K = cams.K[c]
        conn.execute("INSERT INTO camera_instances (id, camera_model_id, label) VALUES (?, 'm', ?)", (cam_id, cams.labels[c]))
        conn.execute("INSERT INTO session_cameras (session_id, camera_instance_id, label) VALUES (?, ?, ?)",
                     (sid, cam_id, cams.labels[c]))
        conn.execute("INSERT INTO intrinsics_calibrations (id, camera_mode_id, calibrated_at, fx, fy, cx, cy, dist_coeffs) "
                     "VALUES (?, 'mode', 'now', ?, ?, ?, ?, ?)",
                     (f"i{c}", K[0, 0], K[1, 1], K[0, 2], K[1, 2], np.zeros(5).tobytes()))
        conn.execute("INSERT INTO capture_videos (id, shot_id, camera_instance_id, file_path, first_video_frame, "
                     "last_video_frame, actual_fps, intrinsics_calibration_id) VALUES (?, ?, ?, 'v.mp4', 0, 999, 30, ?)",
                     (generate_id(), cap, cam_id, f"i{c}"))
        conn.execute("INSERT INTO extrinsic_entries (extrinsic_calibration_id, camera_instance_id, R, t) VALUES (?, ?, ?, ?)",
                     (ext, cam_id, cams.R[c].astype("<f8").tobytes(), cams.t[c].astype("<f8").tobytes()))
    conn.execute("INSERT INTO capture_persons (id, capture_id, name, created_at) VALUES (?, ?, 'Ann', 'now')", (person, cap))
    conn.execute("INSERT INTO trials (id, capture_id, name, time_start_s, time_end_s) VALUES (?, ?, 'calib', 0, ?)",
                 (trial, cap, float(kp.times[-1]) + 0.01))
    conn.execute("INSERT INTO pose_observation_sequences (id, shot_id, sync_config_id, time_start_s, time_end_s, "
                 "pose_model, pixels_are_undistorted) VALUES (?, ?, ?, 0, ?, 'soma77-vitpose-h', 1)",
                 (seq, cap, sync, float(kp.times[-1]) + 0.01))
    conn.execute("INSERT INTO sequence_persons (sequence_id, person_id, person_name, capture_person_id) "
                 "VALUES (?, 0, 'Ann', ?)", (seq, person))
    for k, name in enumerate(kp.names):
        conn.execute("INSERT INTO pose_sequence_keypoints (sequence_id, obs_source, keypoint_idx, name, source) "
                     "VALUES (?, 'body', ?, ?, 'soma77')", (seq, k, f"soma77:{name}"))
    for c, cam_id in enumerate(cams.ids):
        for f, t in enumerate(kp.times):
            blob = np.concatenate([kp.xy[f, c], kp.conf[f, c, :, None]], 1).astype("<f4").tobytes()
            conn.execute("INSERT INTO pose_observations (sequence_id, camera_instance_id, video_frame, timestamp_s, "
                         "person_id, source, kp_blob) VALUES (?, ?, ?, ?, 0, 'body', ?)", (seq, cam_id, f, float(t), blob))
    conn.commit()
    conn.close()
    return trial


def test_calibrate_body_stores_a_skeleton_of_the_subject(tmp_path, cli_runner, registry_db_path):
    true = np.array([1.05, 0.95, 1.0, 1.1, 0.97, 1.0, 1.04, 1.0, 1.0, 1.0, 1.0, 1.0])
    _, model, kp, cams, _ = _synthetic(true, T=90, bend=0.05)
    session = tmp_path / "s.db"
    _session(session, kp, cams)
    reg = open_registry(registry_db_path)
    seed_default_skeletons(reg)
    reg.commit()
    reg.close()
    args = ["--session", str(session), "--registry", str(registry_db_path), "--json", "subject", "calibrate-body", "calib"]
    res = cli_runner.invoke(main, args)
    assert res.exit_code == 0, res.output
    out = json.loads(res.output.strip().splitlines()[-1])
    femur = next(d for d in out["dimensions"] if d["dimension"] == "femur.L")
    assert abs(femur["length_mm"] - model.joint_lengths(true)["femur.L"] * 1000) < 4
    reg = sqlite3.connect(registry_db_path)
    label, src, content = reg.execute("SELECT person_label, source, yaml_content FROM skeletons WHERE id = ?",
                                      (out["skeleton_id"],)).fetchone()
    assert (label, src) == ("Ann", "subject calibration")
    assert yaml.safe_load(content)["name"] == "Ann body calib"
    assert sqlite3.connect(session).execute("SELECT 1 FROM skeletons WHERE id = ?", (out["skeleton_id"],)).fetchone()

    db = sqlite3.connect(session)
    kind, skel_id, accepted = db.execute("SELECT kind, skeleton_id, accepted_at FROM subject_calibrations WHERE id = ?",
                                         (out["calibration_id"],)).fetchone()
    assert (kind, skel_id, accepted) == ("body", out["skeleton_id"], None)
    stored = db.execute("SELECT landmark, parent_joint, offset_x, offset_y, offset_z, view_shift, view_spread "
                        "FROM subject_keypoint_models WHERE calibration_id = ? ORDER BY landmark",
                        (out["calibration_id"],)).fetchall()
    assert len(stored) == len(model.names) and ("soma77:LeftLeg", "thigh.L") in {r[:2] for r in stored}
    assert len(stored[0][5]) == 8 * 3 * 4 and len(stored[0][6]) == 8 * 4
    method = json.loads(db.execute("SELECT method_json FROM subject_calibrations WHERE id = ?",
                                   (out["calibration_id"],)).fetchone()[0])
    assert method["shoulder_centre"] == "keypoint"
    # Arms held out to the side the whole trial: no still shoulder poses, so no functional fit.
    res = cli_runner.invoke(main, [*args, "--dry-run", "--shoulder-centre", "functional"])
    assert res.exit_code != 0 and "no functional shoulder fit" in res.output

    # The dimensions file: only an accepted body result, and its values are the skeleton's joint distances.
    export = ["--session", str(session), "--registry", str(registry_db_path), "subject", "export-dimensions"]
    target = tmp_path / "ann.json"
    res = cli_runner.invoke(main, [*export, out["calibration_id"][:8], "-o", str(target)])
    assert res.exit_code == 1 and "not accepted" in res.output
    res = cli_runner.invoke(main, [*export, "Ann", "-o", str(target)])
    assert res.exit_code == 1 and "accepted body calibration" in res.output
    db.execute("UPDATE subject_calibrations SET accepted_at = 'now' WHERE id = ?", (out["calibration_id"],))
    db.commit()
    res = cli_runner.invoke(main, [*export, "Ann", "-o", str(target)])
    assert res.exit_code == 0, res.output
    data = json.loads(target.read_text(encoding="utf-8"))
    assert (data["schema"], data["units"], data["subject"]["label"]) == ("posetrak.subject-dimensions/1", "m", "Ann")
    assert data["subject"]["calibration_id"] == out["calibration_id"] and data["subject"]["trial_s"][0] == 0
    assert data["skeleton"]["topology"] == "reallusion-no-waist"
    joints = {j["name"]: j for j in data["joints"]}
    assert joints["thigh.L"]["aliases"] == {"cc": "CC_Base_L_Thigh"} and joints["shin.L"]["parent"] == "thigh.L"
    assert len(data["dimensions"]) == len(out["dimensions"]) == 12
    lengths = {d["dimension"]: d for d in out["dimensions"]}
    for d in data["dimensions"]:
        ends = [np.mean([joints[n]["position"] for n in ([e] if isinstance(e, str) else e)], axis=0)
                for e in d["ends"]]
        assert abs(np.linalg.norm(ends[0] - ends[1]) - d["value"]) < 1e-5
        row = lengths[d["name"] + (f".{d['side']}" if d["side"] else "")]
        assert abs(d["value"] * 1000 - row["length_mm"]) < 0.11, row
    res = cli_runner.invoke(main, [*export, "Bob", "-o", str(target)])
    assert res.exit_code == 1 and "neither" in res.output
    db.execute("UPDATE subject_calibrations SET kind = 'markers' WHERE id = ?", (out["calibration_id"],))
    db.commit()
    res = cli_runner.invoke(main, [*export, out["calibration_id"], "-o", str(target)])
    assert res.exit_code == 1 and "not a body calibration" in res.output
    db.execute("UPDATE subject_calibrations SET kind = 'body' WHERE id = ?", (out["calibration_id"],))
    db.commit()

    # Another session of the same person uses the skeleton: the keypoint model is copied unchanged.
    other = tmp_path / "other.db"
    _session(other, kp, cams)
    res = cli_runner.invoke(main, ["--session", str(other), "--registry", str(registry_db_path), "--json", "subject",
                                   "calibrate-body", "calib", "--use", out["skeleton_id"], "--use-session", str(session),
                                   "--accept"])
    assert res.exit_code == 0, res.output
    rows = [json.loads(line) for line in res.output.strip().splitlines() if line.startswith("{")]
    assert max(abs(r["difference_mm"]) for r in rows if r["dimension"].startswith(("femur", "shin"))) < 4
    odb = sqlite3.connect(other)
    cid, source, accepted = odb.execute("SELECT id, source_calibration_id, accepted_at FROM subject_calibrations "
                                        "WHERE kind = 'body'").fetchone()
    assert source == out["calibration_id"] and accepted is not None
    copied = odb.execute("SELECT landmark, parent_joint, offset_x, offset_y, offset_z, view_shift, view_spread "
                         "FROM subject_keypoint_models WHERE calibration_id = ? ORDER BY landmark", (cid,)).fetchall()
    assert copied == stored

    # The calibration pose uses the accepted body calibration and is stored as a tracking run.
    odb.execute("UPDATE trials SET role = 'calibration'")
    odb.commit()
    res = cli_runner.invoke(main, ["--session", str(other), "--registry", str(registry_db_path), "--json", "subject",
                                   "calibration-pose", "calib", "--fps", "30"])
    assert res.exit_code == 0, res.output
    posed = json.loads(res.output.strip().splitlines()[-1])
    assert posed["posed_frames"] == posed["frames"] == 90
    run = odb.execute("SELECT skeleton_id, posetrak_version, tracker_config_id, name FROM tracking_runs WHERE id = ?",
                      (posed["run_id"],)).fetchone()
    assert run == (out["skeleton_id"], "calibration pose", "", "Calibration pose Ann calib")
