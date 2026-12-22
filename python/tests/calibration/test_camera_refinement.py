# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0
"""Refining cameras from observed points: recovery of a known perturbation, priors, storing."""

import json

import numpy as np
import pytest
from click.testing import CliRunner
from scipy.spatial.transform import Rotation

from posetrak.calibration.camera_refinement import (
    Camera, PointGroup, Priors, capture_cameras, held_out_residuals, project, refine_cameras,
    run_point_groups, store_refinement,
)
from posetrak.cli.main import main
from posetrak.db.db import create_registry, create_session

K = np.array([[1400.0, 0, 960], [0, 1400.0, 540], [0, 0, 1]])


def _look_at(label, centre, target=(0, 0, 1.0)):
    z = np.asarray(target, float) - centre
    z /= np.linalg.norm(z)
    x = np.cross(z, [0, 0, 1.0])
    x /= np.linalg.norm(x)
    R = np.stack([x, np.cross(z, x), z])
    return Camera(label, R, -R @ centre, K.copy())


def _rig(n=6, radius=4.0):
    return {f"c{i}": _look_at(f"c{i}", np.array([radius * np.cos(a), radius * np.sin(a), 1.8 + 0.3 * (i % 2)]))
            for i, a in enumerate(np.linspace(0, 2 * np.pi, n, endpoint=False))}


def _perturb(cam, rot_deg, shift, focal):
    dR = Rotation.from_rotvec(np.radians(rot_deg) * np.array([0.3, -0.8, 0.5]) / np.linalg.norm([0.3, -0.8, 0.5]))
    R = dR.as_matrix() @ cam.R
    Kp = cam.K.copy()
    Kp[0, 0] *= focal
    Kp[1, 1] *= focal
    return Camera(cam.label, R, -R @ (cam.centre + shift), Kp)


def _groups(cams, points, rng, noise=0.5):
    out = []
    for X in points:
        obs = {}
        for label, cam in cams.items():
            uv = project(cam, X[None])[0]
            if np.isfinite(uv).all() and 0 <= uv[0] < 1920 and 0 <= uv[1] < 1080:
                obs[label] = uv + rng.normal(0, noise, 2)
        if len(obs) >= 3:
            out.append(PointGroup(obs))
    return out


def _points(rng, n=1500):
    return rng.uniform([-0.8, -0.8, 0.1], [0.8, 0.8, 1.9], (n, 3))


def _aligned(fitted, truth):
    """Fitted cameras moved by the similarity transform that best maps their centres onto the truth's.

    The observations fix the cameras only up to such a transform; the priors hold it loosely, so a
    perturbed camera is compared with the truth after it is taken out.
    """
    labels = sorted(truth)
    A = np.stack([fitted[k].centre for k in labels])
    B = np.stack([truth[k].centre for k in labels])
    a, b = A - A.mean(0), B - B.mean(0)
    U, S, Vt = np.linalg.svd(b.T @ a)
    D = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
    Q = U @ D @ Vt  # fitted to true world
    scale = (S * np.diag(D)).sum() / (a ** 2).sum()
    out = {}
    for k in labels:
        R = fitted[k].R @ Q.T
        C = scale * Q @ (fitted[k].centre - A.mean(0)) + B.mean(0)
        out[k] = Camera(k, R, -R @ C, fitted[k].K)
    return out


def test_known_perturbation_is_recovered():
    rng = np.random.default_rng(1)
    truth = _rig()
    groups = _groups(truth, _points(rng), rng)
    start = dict(truth)
    start["c1"] = _perturb(truth["c1"], 0.4, np.array([0.03, -0.02, 0.01]), 0.985)
    start["c4"] = _perturb(truth["c4"], 0.3, np.array([-0.02, 0.0, 0.02]), 1.012)

    before = {r.label: r for r in held_out_residuals(start, groups)}
    assert np.hypot(*before["c1"].mean_px) > 3  # the perturbation is visible before
    result = refine_cameras(start, groups)
    after = {r.label: r for r in result.after}
    for label in truth:
        assert np.hypot(*after[label].mean_px) < 0.3
        assert after[label].rms_px < 1.5
    aligned = _aligned(result.cameras(), truth)
    for label in truth:
        assert aligned[label].K[0, 0] == pytest.approx(truth[label].K[0, 0], rel=0.002)
        angle = Rotation.from_matrix(aligned[label].R @ truth[label].R.T).magnitude()
        assert np.degrees(angle) < 0.03
        assert np.linalg.norm(aligned[label].centre - truth[label].centre) < 0.01


def test_priors_hold_a_camera_with_few_observations():
    rng = np.random.default_rng(2)
    truth = _rig()
    groups = _groups(truth, _points(rng), rng)
    # c5 keeps only two of its observations: far too few for seven parameters.
    kept = 0
    thinned = []
    for g in groups:
        obs = dict(g.observations)
        if "c5" in obs:
            if kept >= 2:
                del obs["c5"]
            kept += 1
        if len(obs) >= 2:
            thinned.append(PointGroup(obs))
    result = refine_cameras(truth, thinned)
    change = result.changes["c5"]
    # Two points leave three of c5's seven parameters to its priors: it moves by a small part of them
    # and still predicts what it saw before thinning.
    assert change.rotation_deg < 0.5
    assert np.linalg.norm(change.centre_shift_m) < 0.025
    assert abs(change.focal_scale - 1) < 0.005
    full = {r.label: r for r in held_out_residuals(result.cameras(), groups)}
    assert np.hypot(*full["c5"].mean_px) < 2


def test_zero_prior_holds_parameters_fixed():
    rng = np.random.default_rng(3)
    truth = _rig()
    start = dict(truth)
    start["c2"] = _perturb(truth["c2"], 0.3, np.array([0.02, 0.0, 0.0]), 0.99)
    result = refine_cameras(start, _groups(truth, _points(rng, 600), rng), priors=Priors(centre_m=0, focal=0))
    for change in result.changes.values():
        assert np.allclose(change.centre_shift_m, 0)
        assert change.focal_scale == 1.0
    assert result.changes["c2"].rotation_deg > 0.05


@pytest.fixture
def dbs(tmp_path):
    """A session of one capture with four cameras placed by calibration 'base', and its registry."""
    session = create_session(tmp_path / "session.db")
    registry = create_registry(tmp_path / "registry.db")
    cams = _rig(4)
    for conn in (session, registry):
        conn.execute("INSERT INTO camera_models (id, manufacturer, model_name) VALUES ('m', 'x', 'y')")
        conn.execute("INSERT INTO camera_modes (id, camera_model_id, width_px, height_px, nominal_fps)"
                     " VALUES ('mode', 'm', 1920, 1080, 60)")
        for i in range(4):
            conn.execute("INSERT INTO camera_instances (id, camera_model_id, label) VALUES (?, 'm', ?)",
                         (f"cam{i}", f"c{i}"))
            conn.execute("INSERT INTO intrinsics_calibrations (id, camera_mode_id, calibrated_at, fx, fy, cx, cy,"
                         " matrix_original) VALUES (?, 'mode', 'x', 1400, 1400, 960, 540, ?)",
                         (f"lens{i}", K.astype("<f8").tobytes()))
        conn.commit()
    session.execute("INSERT INTO mocap_sessions (id, recorded_at) VALUES ('s', 'x')")
    session.execute("INSERT INTO extrinsic_calibrations (id, session_id, calibrated_at, method, provisional)"
                    " VALUES ('base', 's', 'x', 'wand-video-candidate', 0)")
    session.execute("INSERT INTO captures (id, session_id, capture_number, extrinsic_calibration_id)"
                    " VALUES ('cap', 's', 1, 'base')")
    for i in range(4):
        cam = cams[f"c{i}"]
        session.execute("INSERT INTO capture_videos (id, shot_id, camera_instance_id, file_path, first_video_frame,"
                        " last_video_frame, actual_fps, camera_mode_id, intrinsics_calibration_id)"
                        " VALUES (?, 'cap', ?, 'v.mp4', 0, 9, 60, 'mode', ?)", (f"v{i}", f"cam{i}", f"lens{i}"))
        session.execute("INSERT INTO extrinsic_entries (extrinsic_calibration_id, camera_instance_id, R, t)"
                        " VALUES ('base', ?, ?, ?)", (f"cam{i}", cam.R.astype("<f8").tobytes(),
                                                     cam.t.astype("<f8").tobytes()))
    session.commit()
    yield session, registry, cams
    session.close()
    registry.close()


def test_run_point_groups_keep_used_position_observations(dbs):
    session, _, _ = dbs
    blob = np.full((3, 2, 8), np.nan, np.float32)
    blob[:, 0, :2] = [[1, 2], [3, 4], [5, 6]]
    blob[:, 0, 5] = 1
    blob[:, 0, 7] = 0
    blob[:, 1] = blob[:, 0]
    blob[2, 1, 5] = 0  # an outlier: marker 1 is then seen by two cameras only
    session.execute("PRAGMA foreign_keys = OFF")
    session.execute("INSERT INTO tracking_runs (id, observation_sequence_id, tracker_config_id, skeleton_id,"
                    " extrinsic_calibration_id, sync_config_id, ran_at, posetrak_version, active_camera_ids,"
                    " marker_names) VALUES ('run', 'q', 'cfg', 'sk', 'base', 'sync', 'x', 'v', ?, ?)",
                    (json.dumps(["c0", "c1", "c2"]), json.dumps(["dot1", "nose"])))
    for step in (0, 1, 2):
        session.execute("INSERT INTO tracking_obs_results (run_id, person_id, tracker_step, obs_blob)"
                        " VALUES ('run', 0, ?, ?)", (step, blob.tobytes()))
    groups = run_point_groups(session, "run", every=2, min_cameras=3)
    assert len(groups) == 2  # steps 0 and 2, marker dot1 only
    assert groups[0].observations["c1"].tolist() == [3, 4]
    assert len(run_point_groups(session, "run", every=1, min_cameras=2, markers=["nose"])) == 3


def test_store_writes_new_rows_and_keeps_the_old(dbs):
    session, registry, truth = dbs
    cameras = capture_cameras(session, "cap", "base")
    assert sorted(cameras) == ["c0", "c1", "c2", "c3"]
    rng = np.random.default_rng(4)
    start = {k: c.camera for k, c in cameras.items()}
    shrunk = dict(truth)
    shrunk["c1"] = _perturb(truth["c1"], 0.0, np.zeros(3), 0.98)  # c1's true focal is 2 % shorter
    result = refine_cameras(start, _groups(shrunk, _points(rng, 400), rng), priors=Priors(focal=0.05))
    stored = store_refinement(session, registry, capture_id="cap", base_calibration_id="base", cameras=cameras,
                              result=result, inputs={"runs": ["run"]})

    assert session.execute("SELECT COUNT(*) FROM extrinsic_entries WHERE extrinsic_calibration_id = 'base'"
                           ).fetchone()[0] == 4
    assert np.frombuffer(session.execute("SELECT R FROM extrinsic_entries WHERE extrinsic_calibration_id = 'base'"
                                         " AND camera_instance_id = 'cam1'").fetchone()[0]).tolist() == \
        truth["c1"].R.ravel().tolist()
    method, source, provisional = session.execute(
        "SELECT method, source_capture_id, provisional FROM extrinsic_calibrations WHERE id = ?",
        (stored.calibration_id,)).fetchone()
    assert (method, source, provisional) == ("dot-refinement", "cap", 1)
    assert "c1" in stored.lens_ids
    fx, tool = registry.execute("SELECT fx, calibration_tool FROM intrinsics_calibrations WHERE id = ?",
                                (stored.lens_ids["c1"],)).fetchone()
    assert fx == pytest.approx(1400 * result.changes["c1"].focal_scale)
    assert result.changes["c1"].focal_scale == pytest.approx(0.98, abs=0.005)
    assert tool == "dot-refinement"
    assert session.execute("SELECT fx FROM intrinsics_calibrations WHERE id = 'lens1'").fetchone()[0] == 1400
    assert session.execute("SELECT 1 FROM intrinsics_calibrations WHERE id = ?",
                           (stored.lens_ids["c1"],)).fetchone()  # mirrored into the session
    base, cams_json, residuals = session.execute(
        "SELECT base_calibration_id, cameras_json, residuals_json FROM extrinsic_refinements"
        " WHERE extrinsic_calibration_id = ?", (stored.calibration_id,)).fetchone()
    assert base == "base"
    assert {c["label"]: c["lens_id"] for c in json.loads(cams_json)}["c1"] == stored.lens_ids["c1"]
    assert {r["label"] for r in json.loads(residuals)["fit"]["after"]} == {"c0", "c1", "c2", "c3"}
    # The refined calibration brings its own lens calibrations, whatever the capture uses.
    assert capture_cameras(session, "cap", stored.calibration_id)["c1"].intrinsics_id == stored.lens_ids["c1"]
    assert capture_cameras(session, "cap", "base", {"c1": "lens0"})["c1"].intrinsics_id == "lens0"


def test_the_command_refines_from_a_run_and_makes_the_capture_use_it(dbs, tmp_path):
    session, registry, truth = dbs
    seen = {**truth, "c1": _perturb(truth["c1"], 0.0, np.zeros(3), 0.98)}  # c1's focal is 2 % shorter than stored
    points = _points(np.random.default_rng(4), 400).reshape(20, 20, 3)
    session.execute("PRAGMA foreign_keys = OFF")
    session.execute("INSERT INTO tracking_runs (id, observation_sequence_id, tracker_config_id, skeleton_id,"
                    " extrinsic_calibration_id, sync_config_id, ran_at, posetrak_version, active_camera_ids,"
                    " marker_names) VALUES ('run', 'q', 'cfg', 'sk', 'base', 'sync', 'x', 'v', ?, ?)",
                    (json.dumps(list(seen)), json.dumps([f"dot{i}" for i in range(20)])))
    for step, X in enumerate(points):
        blob = np.zeros((4, 20, 8), np.float32)
        for c, cam in enumerate(seen.values()):
            blob[c, :, :2] = project(cam, X)
        blob[..., 5] = 1
        session.execute("INSERT INTO tracking_obs_results (run_id, person_id, tracker_step, obs_blob)"
                        " VALUES ('run', 0, ?, ?)", (step, blob.tobytes()))
    session.commit()
    args = ["--session", str(tmp_path / "session.db"), "--registry", str(tmp_path / "registry.db"), "extrinsics",
            "refine", "--capture", "1", "--run", "run", "--every", "1", "--focal-prior", "0.05"]
    used = "SELECT extrinsic_calibration_id FROM captures"

    dry = CliRunner().invoke(main, [*args, "--dry-run"])
    assert dry.exit_code == 0 and "Refining base on 4 cameras" in dry.output, dry.output
    assert session.execute("SELECT count(*) FROM extrinsic_calibrations").fetchone()[0] == 1

    done = CliRunner().invoke(main, [*args, "--use", "--replace", "--allow-provisional"])
    assert done.exit_code == 0, done.output
    new = session.execute(used).fetchone()[0]
    assert new != "base" and f"Stored calibration {new}" in done.output
    fx = session.execute("SELECT i.fx FROM capture_videos v JOIN intrinsics_calibrations i"
                         " ON i.id = v.intrinsics_calibration_id WHERE v.id = 'v1'").fetchone()[0]
    assert fx == pytest.approx(1400 * 0.98, rel=0.003)
