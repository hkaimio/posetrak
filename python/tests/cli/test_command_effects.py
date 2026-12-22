# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""Small commands run on a synthetic session or registry, each checked by what it stored or printed."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from posetrak.cli.main import main
from posetrak.db.db import open_registry, open_session
from posetrak.db.manage_skeleton import import_skeleton_str
from tests.db.deletion_session import row


@pytest.fixture()
def run(cli_runner, registry_db_path, seeded_session_db_path):
    """Run a command on the seeded session and the registry; returns its output, after exit code 0."""
    def invoke(*args, session=True):
        given = ["--session", str(seeded_session_db_path)] if session else []
        result = cli_runner.invoke(main, ["--registry", str(registry_db_path), *given, *map(str, args)],
                                   env={"POSETRAK_SESSION_DB": None})
        assert result.exit_code == 0, result.output
        return result.output
    return invoke


@pytest.fixture()
def session(seeded_session_db_path):
    conn = open_session(seeded_session_db_path)
    conn.execute("PRAGMA foreign_keys = OFF")  # the rows name only what the commands read
    yield conn
    conn.close()


def test_camera_add_registers_a_unit(run, registry_db_path, camera_model_id):
    out = run("camera", "add", "--model-id", camera_model_id[:8], "--label", "cam7", "--serial", "S1", session=False)
    conn = open_registry(registry_db_path)
    stored = conn.execute("SELECT id, camera_model_id, label, serial_number FROM camera_instances").fetchall()
    conn.close()
    assert [tuple(r)[1:] for r in stored] == [(camera_model_id, "cam7", "S1")] and stored[0][0] in out


def test_calib_import_stores_the_lenses_of_a_toml_file_and_list_shows_them(run, tmp_path, camera_mode_id):
    calib = tmp_path / "calib.toml"
    calib.write_text('[cam1]\nname = "cam1"\nsize = [1920.0, 1080.0]\n'
                     "matrix = [[1500.0, 0.0, 960.0], [0.0, 1500.0, 540.0], [0.0, 0.0, 1.0]]\n"
                     "distortions = [0.0, 0.0, 0.0, 0.0]\nrotation = [0.0, 0.0, 0.0]\n"
                     "translation = [0.0, 0.0, 0.0]\nfisheye = false\n", encoding="utf-8")
    assert "1 camera(s)" in run("calib", "import", "--calib", calib, "--camera-mode", camera_mode_id, session=False)
    listed = json.loads(run("--json", "calib", "list", session=False))
    assert (listed["camera_key"], listed["fx"]) == ("cam1", "1500.0")


def test_calib_import_h5_stores_the_lens_under_the_mode(run, tmp_path, registry_db_path, camera_mode_id):
    pytest.importorskip("h5py")
    from tests.db.test_import_calib_h5 import _make_h5

    out = run("calib", "import-h5", _make_h5(tmp_path / "calib.h5"), "--camera-mode", camera_mode_id[:8], session=False)
    conn = open_registry(registry_db_path)
    stored = conn.execute("SELECT id, camera_mode_id FROM intrinsics_calibrations").fetchall()
    conn.close()
    assert [r[1] for r in stored] == [camera_mode_id] and f"intrinsics_id: {stored[0][0]}" in out


def test_capture_reassign_camera_moves_the_video_and_its_sync_points(run, session):
    session.execute("INSERT INTO camera_instances (id, camera_model_id, label) SELECT 'other', camera_model_id, 'cam2'"
                    " FROM camera_instances")
    session.commit()
    video = session.execute("SELECT id FROM capture_videos").fetchone()[0]
    assert "Reassigned 1 video(s)." in run("capture", "reassign-camera", "--capture", 1, "--assign", f"{video}=cam2")
    assert session.execute("SELECT camera_instance_id FROM capture_videos").fetchone()[0] == "other"
    assert session.execute("SELECT camera_instance_id, shot_video_id FROM sync_points").fetchall()[0][:] == (
        "other", video)


def test_video_proxy_info_counts_the_frames_and_clear_deletes_them(run, seeded_session_db_path, tmp_path):
    av = pytest.importorskip("av")
    from posetrak.detection.proxy_cache import ProxyCache, sidecar_path

    path = tmp_path / "v.mp4"
    with av.open(str(path), "w") as out:
        stream = out.add_stream("libx264", rate=30)
        stream.width, stream.height, stream.pix_fmt = 64, 48, "yuv420p"
        for _ in range(9):
            out.mux(stream.encode(av.VideoFrame.from_ndarray(np.zeros((48, 64, 3), np.uint8), format="bgr24")))
        out.mux(stream.encode())
    assert "(empty)" in run("video", "proxy", "info")
    cache = ProxyCache(sidecar_path(seeded_session_db_path))
    cache.build("video-1-of-the-capture", str(path), start=0, end=8, step=4, width=32)
    cache.close()
    assert "video-1-  3 frames" in run("video", "proxy", "info")
    assert "cleared" in run("video", "proxy", "clear")
    assert "(empty)" in run("video", "proxy", "info")


@pytest.mark.parametrize("group, table, given", [
    ("detect", "detection_runs", "run-one"), ("track", "tracking_runs", "run-one"), ("sync", "sync_configs", "Dots 1")])
def test_rename_gives_and_clears_a_name(run, session, group, table, given):
    row(session, table, id="run-one-of-the-session", name="Dots 1")
    session.commit()
    name = f"SELECT name FROM {table} WHERE id = 'run-one-of-the-session'"
    run(group, "rename", given, "Second try")
    assert session.execute(name).fetchone()[0] == "Second try"
    run(group, "rename", "run-one", "")
    assert not session.execute(name).fetchone()[0]


def test_trial_create_stores_a_trial_that_show_describes_with_its_runs(run, session, capture_id):
    created = run("trial", "create", "--capture", 1, "--name", "Sprint", "--start", 1.5, "--end", 4)
    trial = created.split()[-1]
    assert tuple(session.execute("SELECT capture_id, name, time_start_s, time_end_s FROM trials WHERE id = ?",
                                 (trial,)).fetchone()) == (capture_id, "Sprint", 1.5, 4.0)
    row(session, "detection_runs", id="dots", trial_id=trial)
    row(session, "tracking_runs", id="pose", trial_id=trial)
    session.commit()
    shown = json.loads(run("--json", "trial", "show", trial[:8]))
    assert (shown["name"], shown["capture_label"], shown["time_end_s"]) == ("Sprint", "test-capture", 4.0)
    assert [r["id"] for r in shown["detection_runs"] + shown["tracking_runs"]] == ["dots", "pose"]


def test_runs_list_names_the_runs_that_are_not_complete(run, session):
    row(session, "tracking_runs", id="done", status="complete")
    row(session, "tracking_runs", id="broken", status="failed")
    row(session, "detection_runs", id="lost", status="failed")
    session.commit()
    listed = [json.loads(line) for line in run("--json", "runs", "list").splitlines()]
    assert [(r["kind"], r["id"], r["status"]) for r in listed] == [
        ("tracking", "broken", "failed"), ("detection", "lost", "failed")]


def test_skeleton_show_prints_the_metadata(run, session):
    skeleton = import_skeleton_str(session, "name: stick\njoints:\n  - {name: root, type: root, parent: null, "
                                            "offset: [0, 0, 0]}\n", name="stick", person_label="Ann", notes="worn")
    session.commit()
    shown = json.loads(run("--json", "skeleton", "show", skeleton[:10]))
    assert (shown["id"], shown["name"], shown["person_label"], shown["notes"]) == (skeleton, "stick", "Ann", "worn")


def test_config_create_stores_a_toml_file_that_list_shows(run, session, tmp_path):
    toml = tmp_path / "tracker.toml"
    toml.write_text("[tracking.ukf]\nalpha = 0.7\n", encoding="utf-8")
    created = run("config", "create", "--name", "mine", "--from-toml", toml).split()[-1]
    assert session.execute("SELECT name, alpha FROM tracker_configs WHERE id = ?", (created,)).fetchone()[:] == (
        "mine", 0.7)
    listed = [json.loads(line) for line in run("--json", "config", "list", "--name", "mine").splitlines()]
    assert [r["id"] for r in listed] == [created]
