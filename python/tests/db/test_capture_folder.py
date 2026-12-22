# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""Registering a camera daemon's capture folder (manifest, sidecars) into a session."""

import hashlib
import json

import cv2
import numpy as np
import pytest
from click.testing import CliRunner

from app.setup.db_context import DBContext
from posetrak.cli.main import main
from posetrak.db.capture_folder import FolderProblem, plan_videos, read_manifest, register_videos
from posetrak.db.db import create_session

from .transfer_fixture import insert


def _video(path, size=(64, 48), fps=30.0, frames=5):
    path.parent.mkdir(parents=True, exist_ok=True)
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    for i in range(frames):
        out.write(np.full((size[1], size[0], 3), i * 40, np.uint8))
    out.release()
    return path


def _sidecar(path, *, w=64, h=48, fps="30", sha=None):
    data = path.read_bytes()
    path.with_name(path.name + ".json").write_text(json.dumps({
        "size": len(data), "sha256": sha or hashlib.sha256(data).hexdigest(),
        "camera_info": {"w": str(w), "h": str(h), "fps": fps, "fps_denom": "1"}}))


@pytest.fixture
def folder(tmp_path, monkeypatch):
    """capture-007 with cameras cam_a (mode recorded) and cam_b (mode null), and a loose file."""
    monkeypatch.setenv("POSETRAK_VERIFIED_FILES", str(tmp_path / "verified.db"))
    root = tmp_path / "capture-007"
    for cam in ("cam_a", "cam_b"):
        _sidecar(_video(root / cam / "100CAM" / "V1.MP4"))
    _video(root / "other" / "loose.mp4")
    (root / "manifest.json").write_text(json.dumps({"cameras": {
        "cam_a": {"camera_instance_id": "inst-a", "mode_id": "mode-30", "files": ["100CAM/V1.MP4"]},
        "cam_b": {"camera_instance_id": "inst-b", "mode_id": None, "files": ["100CAM/V1.MP4"]}}}))
    return root


@pytest.fixture
def session(tmp_path):
    """A session whose camera model has a 30 fps and a 60 fps mode, with cameras inst-a, inst-b, inst-c."""
    path = tmp_path / "session.db"
    conn = create_session(path)
    insert(conn, "mocap_sessions", id="s", recorded_at="2026-01-01")
    insert(conn, "camera_models", id="m", manufacturer="x", model_name="y")
    for fps in (30, 60):
        insert(conn, "camera_modes", id=f"mode-{fps}", camera_model_id="m", width_px=64, height_px=48,
               nominal_fps=fps)
        insert(conn, "intrinsics_calibrations", id=f"lens-{fps}", camera_mode_id=f"mode-{fps}",
               calibrated_at="2026-01-01", fx=50, fy=50, cx=32, cy=24, dist_coeffs="[]")
        conn.execute("UPDATE camera_modes SET default_intrinsics_calibration_id = ? WHERE id = ?",
                     (f"lens-{fps}", f"mode-{fps}"))
    for c in "abc":
        insert(conn, "camera_instances", id=f"inst-{c}", camera_model_id="m", label=f"cam_{c}")
    conn.commit()
    yield conn, path
    conn.close()


def _plan(session, folder, extra=(), modes=None):
    conn, _ = session
    videos, unlisted, _ = read_manifest(folder, extra)
    return plan_videos(DBContext(conn, "s"), conn, None, videos, modes), unlisted


def test_a_null_mode_is_the_one_matching_the_sidecar(session, folder):
    planned, unlisted = _plan(session, folder)
    assert {p.camera_label: (p.mode_id, p.intrinsics_id, p.frame_count) for p in planned} == {
        "cam_a": ("mode-30", "lens-30", 5), "cam_b": ("mode-30", "lens-30", 5)}
    assert [p.name for p in unlisted] == ["loose.mp4"]


def test_several_matching_modes_are_refused_with_the_candidates(session, folder):
    conn, _ = session
    conn.execute("INSERT INTO camera_modes (id, camera_model_id, width_px, height_px, nominal_fps) "
                 "VALUES ('mode-30b', 'm', 64, 48, 30)")
    with pytest.raises(FolderProblem, match=r"cam_b: 2 modes match.*mode-30.*mode-30b.*--mode cam_b="):
        _plan(session, folder)
    planned, _ = _plan(session, folder, modes={"cam_b": "mode-30b"})
    assert [p.mode_id for p in planned] == ["mode-30", "mode-30b"]


def test_an_unknown_camera_says_how_to_add_it(session, folder):
    conn, _ = session
    conn.execute("UPDATE camera_instances SET id = 'other-b' WHERE id = 'inst-b'")
    with pytest.raises(FolderProblem) as refused:
        _plan(session, folder)
    text = str(refused.value)
    assert "cam_b: camera instance inst-b is in neither the session nor the registry" in text
    assert "session add-camera --from OTHER.db --camera inst-b" in text
    assert "another id (other-b)" in text
    assert "cam_a" not in text


def test_a_hash_mismatch_refuses_the_folder(session, folder):
    _sidecar(folder / "cam_b" / "100CAM" / "V1.MP4", sha="0" * 64)
    with pytest.raises(FolderProblem, match="cam_b: .* its sidecar says 0000"):
        _plan(session, folder)


def test_an_extra_file_is_added_with_its_camera(session, folder):
    planned, unlisted = _plan(session, folder, extra=[("cam_c", "other/loose.mp4")])
    extra = planned[-1]
    assert (extra.camera_label, extra.instance_id, extra.mode_id) == ("cam_c", "inst-c", "mode-30")
    assert extra.sha256 == hashlib.sha256((folder / "other" / "loose.mp4").read_bytes()).hexdigest()
    assert unlisted == []
    with pytest.raises(FolderProblem, match="no_such: no camera with this label"):
        _plan(session, folder, extra=[("no_such", "other/loose.mp4")])


def test_registration_writes_the_wizard_rows(session, folder):
    conn, _ = session
    planned, _ = _plan(session, folder)
    capture_id, _ = register_videos(DBContext(conn, "s"), planned, label="take",
                                            capture_number=7)
    assert tuple(conn.execute("SELECT capture_number, label, extrinsic_calibration_id FROM captures "
                              "WHERE id = ?", (capture_id,)).fetchone()) == (7, "take", None)
    rows = conn.execute("SELECT camera_instance_id, last_video_frame, camera_mode_id, "
                        "intrinsics_calibration_id, sha256 FROM capture_videos ORDER BY 1").fetchall()
    assert [tuple(r)[:4] for r in rows] == [("inst-a", 4, "mode-30", "lens-30"), ("inst-b", 4, "mode-30", "lens-30")]
    assert all(len(r[4]) == 64 for r in rows)
    with pytest.raises(FolderProblem, match="already a video of this session"):
        _plan(session, folder)


def test_capture_import_command(session, folder, tmp_path):
    conn, path = session
    conn.close()
    runner = CliRunner()
    args = ["--session", str(path), "--registry", str(tmp_path / "no-registry.db"), "capture", "import",
            str(folder)]
    result = runner.invoke(main, args)
    assert result.exit_code == 0, result.output
    assert "loose.mp4 is not in the manifest" in result.output
    result = runner.invoke(main, ["--session", str(path), "--registry", str(tmp_path / "no-registry.db"),
                                  "capture", "list"])
    assert "capture-007" in result.output and " 7 " in result.output


# --- capture create and add-video: the New capture wizard on the command line ---------------------


def _capture(session, *args):
    result = CliRunner().invoke(main, ["--session", str(session[1]), "capture", *map(str, args)])
    return result.exit_code, result.output


def _rows(session, columns="camera_instance_id, camera_mode_id, intrinsics_calibration_id, sha256"):
    return [tuple(r) for r in session[0].execute(
        f"SELECT {columns} FROM capture_videos ORDER BY file_path")]  # noqa: S608


def test_create_writes_what_the_wizard_writes(session, tmp_path, monkeypatch):
    from app.setup import video_probe

    conn = session[0]
    insert(conn, "skeletons", id="skel", name="Ann's", yaml_content="joints: []", created_at="2026-01-01")
    insert(conn, "marker_body_definitions", id="body", name="bokken", yaml_content="x", created_at="2026-01-01")
    conn.execute("UPDATE camera_instances SET serial_number = 'S2' WHERE id = 'inst-b'")
    conn.commit()
    one, two = _video(tmp_path / "v" / "1.mp4"), _video(tmp_path / "v" / "2.mp4", fps=60.0)

    def state_serial(path, result):
        result.serial_number = "S2" if path.name == "2.mp4" else None

    monkeypatch.setattr(video_probe, "_try_enrich_with_exiftool", state_serial)

    code, output = _capture(session, "create", "--label", "walk", "--notes", "wet floor", "--number", 4,
                            "--video", f"cam_a={one}", "--video", two, "--person", "Ann=Ann's", "--person", "Bo",
                            "--object", "sword=bokken")

    assert code == 0, output
    capture, number, label, notes = conn.execute(
        "SELECT id, capture_number, label, notes FROM captures").fetchone()
    assert (number, label, notes) == (4, "walk", "wet floor") and f"capture_id: {capture}" in output
    assert _rows(session) == [("inst-a", "mode-30", "lens-30", hashlib.sha256(one.read_bytes()).hexdigest()),
                              ("inst-b", "mode-60", "lens-60", hashlib.sha256(two.read_bytes()).hexdigest())]
    assert _rows(session, "file_path, first_video_frame, last_video_frame") == [
        (one.as_posix(), 0, 4), (two.as_posix(), 0, 4)]
    assert [tuple(r) for r in conn.execute(
        "SELECT name, default_skeleton_id FROM capture_persons ORDER BY name")] == [("Ann", "skel"), ("Bo", None)]
    assert [tuple(r) for r in conn.execute("SELECT name, marker_body_definition_id FROM capture_objects")] == [
        ("sword", "body")]


def test_create_takes_a_chosen_mode_and_else_the_wizards(session, tmp_path):
    video = _video(tmp_path / "v.mp4", size=(32, 32))
    code, output = _capture(session, "create", "--video", f"cam_a={video}")
    assert code == 1 and "no mode of the camera's model matches" in output, output
    code, output = _capture(session, "create", "--video", f"cam_a={video}", "--mode", "cam_a=mode-60")
    assert code == 0, output
    # A model with one mode gets it whatever the file looks like, as in the wizard.
    conn = session[0]
    insert(conn, "camera_models", id="m1", manufacturer="x", model_name="one mode")
    insert(conn, "camera_modes", id="only", camera_model_id="m1", width_px=1920, height_px=1080, nominal_fps=120)
    insert(conn, "camera_instances", id="inst-d", camera_model_id="m1", label="cam_d")
    conn.commit()
    code, output = _capture(session, "create", "--video", f"cam_d={video}")
    assert code == 0 and "has no default lens calibration" in output, output
    assert sorted(_rows(session)[i][1:3] for i in (0, 1)) == [("mode-60", "lens-60"), ("only", None)]


@pytest.mark.parametrize(("options", "reason"), [
    (["--video", "cam_a={dir}/none.mp4"], "not found"),
    (["--video", "nobody={dir}/v.mp4"], "no camera with this label or id"),
    (["--video", "{dir}/v.mp4"], "name its camera with --video CAMERA=v.mp4"),
    (["--video", "cam_a={dir}/broken.mp4"], "cannot be read as a video"),
    (["--video", "cam_a={dir}/v.mp4", "--video", "cam_b={dir}/v.mp4"], "given twice"),
    (["--video", "cam_a={dir}/v.mp4", "--person", "Ann", "--object", "Ann=body"], "different, non-empty names"),
    (["--number", "1"], "has a capture number 1 already"),
])
def test_create_writes_nothing_when_anything_is_wrong(session, tmp_path, options, reason):
    conn = session[0]
    insert(conn, "marker_body_definitions", id="body", name="b", yaml_content="x", created_at="2026-01-01")
    insert(conn, "captures", id="old", session_id="s", capture_number=1)
    conn.commit()
    _video(tmp_path / "v.mp4")
    (tmp_path / "broken.mp4").write_bytes(b"no video")

    code, output = _capture(session, "create", *(o.format(dir=tmp_path) for o in options))

    assert code != 0 and reason in output, output
    assert [r[0] for r in conn.execute("SELECT id FROM captures")] == ["old"]
    assert _rows(session) == [] and conn.execute("SELECT COUNT(*) FROM capture_persons").fetchone()[0] == 0


def test_add_video_adds_a_file_once_to_a_capture(session, tmp_path):
    one, two = _video(tmp_path / "1.mp4"), _video(tmp_path / "2.mp4", frames=6)
    assert _capture(session, "create", "--video", f"cam_a={one}")[0] == 0
    assert _capture(session, "create")[0] == 0  # without videos, as in the wizard

    code, output = _capture(session, "add-video", "--capture", 1, "--video", f"cam_b={two}")
    assert code == 0, output
    code, output = _capture(session, "add-video", "--capture", 1, "--video", f"cam_c={two}")
    assert code == 1 and "already a video of this capture" in output
    assert _capture(session, "add-video", "--capture", 2, "--video", f"cam_b={two}")[0] == 0
    assert _capture(session, "add-video", "--capture", 2)[0] == 2

    assert [tuple(r) for r in session[0].execute(
        "SELECT c.capture_number, v.camera_instance_id FROM capture_videos v JOIN captures c ON c.id = v.shot_id "
        "ORDER BY 1, 2")] == [(1, "inst-a"), (1, "inst-b"), (2, "inst-b")]
