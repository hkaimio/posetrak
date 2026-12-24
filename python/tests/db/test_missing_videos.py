# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""Cameras of a capture without a video: their state, skipping them, and finding and adding the videos."""

import datetime
import errno
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import pytest
from click.testing import CliRunner

from posetrak.cli.main import main
from posetrak.db import missing_videos as mv
from posetrak.db.capture_json import SCHEMA_ID
from posetrak.db.db import create_session, open_session, video_id_for
from posetrak.db.video_origin import VideoOrigin

from .transfer_fixture import insert

START = 1_790_000_000.0  # when the take started, seconds since the epoch


def _iso(at):
    return f"{np.datetime64(int(at * 1000), 'ms')}+00:00"


def _video(path, seconds=20.0, shade=0, size=(64, 48)):
    path.parent.mkdir(parents=True, exist_ok=True)
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, size)
    for i in range(round(seconds * 30)):
        out.write(np.full((size[1], size[0], 3), (i + shade) % 250, np.uint8))
    out.release()
    return path


class Capture:
    """Capture 7, a take of 20 s with cam_a (has its video), cam_b (its copy failed) and cam_c (never copied).

    The serial numbers of cam_a and cam_b are SA and SB; cam_c's is not known.
    """

    def __init__(self, tmp_path, monkeypatch):
        self.tmp, self.path = tmp_path, tmp_path / "session.db"
        self.folder, self.card = tmp_path / "capture-007", tmp_path / "card"
        self.origins = {}  # file name -> VideoOrigin
        monkeypatch.setattr(mv, "read_origin", lambda path: self.origins.get(Path(path).name, VideoOrigin()))
        monkeypatch.setenv("POSETRAK_VERIFIED_FILES", str(tmp_path / "verified.db"))
        monkeypatch.setenv("POSETRAK_REGISTRY", str(tmp_path / "none.db"))
        self.conn = create_session(self.path)
        insert(self.conn, "mocap_sessions", id="s", recorded_at="2026-01-01")
        insert(self.conn, "camera_models", id="m", manufacturer="x", model_name="y")
        insert(self.conn, "camera_modes", id="mode-30", camera_model_id="m", width_px=64, height_px=48, nominal_fps=30)
        insert(self.conn, "intrinsics_calibrations", id="lens-30", camera_mode_id="mode-30",
               calibrated_at="2026-01-01", fx=50, fy=50, cx=32, cy=24, dist_coeffs="[]")
        self.conn.execute("UPDATE camera_modes SET default_intrinsics_calibration_id = 'lens-30'")
        for c, serial in (("a", "SA"), ("b", "SB"), ("c", None), ("d", None)):
            insert(self.conn, "camera_instances", id=f"inst-{c}", camera_model_id="m", label=f"cam_{c}",
                   serial_number=serial)
        insert(self.conn, "captures", id="cap", session_id="s", capture_number=7)
        for c in "abc":
            insert(self.conn, "capture_events", capture_id="cap", camera_instance_id=f"inst-{c}", confidence="confirmed",
                   status="ok", start_cmd_ts=_iso(START), start_confirm_ts=_iso(START + 1),
                   stop_cmd_ts=_iso(START + 20), stop_confirm_ts=_iso(START + 21), camera_mode_id="mode-30")
        video = _video(self.folder / "cam_a" / "100CAM" / "A1.MP4")
        insert(self.conn, "capture_videos", id=video_id_for("cap", video), shot_id="cap", camera_instance_id="inst-a",
               file_path=video.as_posix(), first_video_frame=0, last_video_frame=599, actual_fps=30.0,
               camera_mode_id="mode-30", intrinsics_calibration_id="lens-30", source_path="100CAM/A1.MP4",
               sha256=hashlib.sha256(video.read_bytes()).hexdigest(), verify_status="ok")
        self.conn.commit()
        self.lost = self.on_card("B1.MP4", serial="SB", shade=3)
        (self.folder / "manifest.json").write_text(json.dumps({"cameras": {
            "cam_a": {"camera_instance_id": "inst-a", "mode_id": "mode-30", "files": ["100CAM/A1.MP4"]},
            "cam_b": {"camera_instance_id": "inst-b", "mode_id": "mode-30", "files": ["100CAM/B1.MP4"],
                      "sizes": {"100CAM/B1.MP4": self.lost.stat().st_size}}}}))

    def on_card(self, name, *, serial=None, seconds=20.0, at=START, shade=0, size=(64, 48)):
        self.origins[name] = VideoOrigin(serial, datetime.datetime.fromtimestamp(at, datetime.timezone.utc))
        return _video(self.card / "DCIM" / name, seconds, shade, size)

    def cameras(self):
        return {c.label: c for c in mv.capture_cameras(self.conn, "cap")}

    def states(self):
        return {label: str(c.state) for label, c in self.cameras().items()}

    def run(self, *args):
        result = CliRunner().invoke(main, ["--session", str(self.path), "--registry", str(self.tmp / "none.db"),
                                           "capture", *map(str, args)])
        return result.exit_code, result.output

    def add(self, camera, file, *args):
        return self.run("add-video", "--capture", 7, "--camera", camera, "--file", file, *args)

    def videos(self, columns="camera_instance_id, file_path"):
        return [tuple(r) for r in self.conn.execute(f"SELECT {columns} FROM capture_videos ORDER BY camera_instance_id")]

    def files(self):
        return sorted(p.relative_to(self.folder).as_posix() for p in self.folder.rglob("*") if p.is_file())


@pytest.fixture
def cap(tmp_path, monkeypatch):
    capture = Capture(tmp_path, monkeypatch)
    yield capture
    capture.conn.close()


# --- state and skipping -----------------------------------------------------------------------------------


def test_each_camera_has_a_state_and_a_reason(cap):
    cameras = cap.cameras()
    assert cap.states() == {"cam_a": "video", "cam_b": "copy_failed", "cam_c": "missing"}
    assert "B1.MP4" in cameras["cam_b"].reason and "is listed, but is not in the capture folder" in cameras["cam_b"].reason
    assert cameras["cam_c"].reason == "no video of it was copied"
    assert mv.summary(list(cameras.values())) == "1 of 3 cameras"
    part = cap.folder / "cam_b" / "100CAM" / "B1.MP4.part"
    part.parent.mkdir(parents=True)
    part.write_bytes(b"x" * 1_000_000)
    assert "stopped at 1.0 MB of" in cap.cameras()["cam_b"].reason
    part.rename(part.with_suffix(""))
    assert cap.states()["cam_b"] == "missing" and "not added to the capture" in cap.cameras()["cam_b"].reason

    code, output = cap.run("missing")
    assert code == 0 and "Capture 7: videos of 1 of 3 cameras" in output and "cam_c: missing, recorded" in output
    [record] = json.loads(CliRunner().invoke(main, ["--session", str(cap.path), "--json", "capture", "missing"]).stdout)
    assert [c["state"] for c in record["cameras"]] == ["video", "missing", "missing"]


def test_a_capture_without_the_daemon_only_misses_files_that_are_gone(cap):
    insert(cap.conn, "captures", id="own", session_id="s", capture_number=8)
    video = _video(cap.tmp / "own.mp4", 1)
    insert(cap.conn, "capture_videos", id="v", shot_id="own", camera_instance_id="inst-d", file_path=video.as_posix(),
           first_video_frame=0, last_video_frame=29, actual_fps=30.0)
    cap.conn.commit()
    assert [str(c.state) for c in mv.capture_cameras(cap.conn, "own")] == ["video"]
    video.unlink()
    [camera] = mv.capture_cameras(cap.conn, "own")
    assert camera.is_missing and camera.reason == "own.mp4 is not there"


def test_a_skipped_camera_is_not_missing_until_undone_or_a_video_comes(cap):
    code, output = cap.run("skip-camera", "--capture", 7, "--camera", "cam_c")
    assert code == 0 and "1 of 3 cameras, 1 skipped" in output, output
    assert cap.states()["cam_c"] == "skipped"
    assert "cam_c" not in cap.run("missing")[1].split("Look for")[0].replace("cam_c: skipped", "")
    assert cap.run("skip-camera", "--capture", 7, "--camera", "cam_c", "--undo")[0] == 0
    assert cap.states()["cam_c"] == "missing"
    for camera, reason in (("cam_a", "nothing to skip"), ("cam_d", "not one of the cameras")):
        code, output = cap.run("skip-camera", "--capture", 7, "--camera", camera)
        assert code == 1 and reason in output

    cap.run("skip-camera", "--capture", 7, "--camera", "cam_c")
    code, output = cap.add("cam_c", cap.on_card("C1.MP4", shade=9))
    assert code == 0, output
    assert cap.states()["cam_c"] == "video"
    assert cap.conn.execute("SELECT COUNT(skipped_at) FROM capture_events").fetchone()[0] == 0


def test_an_older_session_gains_the_skip(tmp_path):
    path = tmp_path / "s.db"
    conn = create_session(path)
    conn.execute("DROP TRIGGER trg_capture_videos_unskip")
    conn.execute("ALTER TABLE capture_events DROP COLUMN skipped_at")
    conn.execute("PRAGMA user_version = 110")
    conn.commit()
    conn.close()
    conn = open_session(path)
    assert "skipped_at" in {r[1] for r in conn.execute("PRAGMA table_info(capture_events)")}
    assert conn.execute("SELECT 1 FROM sqlite_master WHERE name = 'trg_capture_videos_unskip'").fetchone()
    conn.close()


# --- finding ----------------------------------------------------------------------------------------------


def _found(cap):
    matches, others = mv.find_videos(cap.conn, "cap", cap.card)
    return {m.camera.label: (m.file.path.name, m.certain, m.reason) for m in matches}, {
        path.name: reason for path, reason in others}


def test_the_file_the_camera_listed_is_found_by_name_and_size(cap):
    cap.origins["B1.MP4"] = VideoOrigin()  # neither a serial number nor a time
    matches, _ = _found(cap)
    assert matches["cam_b"] == ("B1.MP4", True, "it is the file the camera listed")


def test_a_serial_number_needs_the_length_of_the_take(cap):
    cap.lost.rename(cap.card / "DCIM" / "renamed.MP4")
    cap.origins["renamed.MP4"] = cap.origins["B1.MP4"]
    cap.on_card("other-take.MP4", serial="SB", seconds=8, at=START + 600)
    cap.on_card("of-cam-a.MP4", serial="SA", shade=5)
    matches, others = _found(cap)
    assert matches["cam_b"] == ("renamed.MP4", True, "serial number and length match")
    assert "8 s long, but the take was 21 s" in others["other-take.MP4"]
    assert "of-cam-a.MP4" in others and "cam_c" not in matches


def test_two_takes_of_the_same_length_are_not_certain(cap):
    cap.lost.unlink()
    cap.on_card("later.MP4", serial="SB", at=START + 1500, shade=1)
    cap.on_card("right.MP4", serial="SB", at=START + 5, shade=2)
    matches, others = _found(cap)
    assert matches["cam_b"][:2] == ("right.MP4", False) and "nearest in time" in matches["cam_b"][2]
    assert list(others) == ["later.MP4"]


@pytest.mark.parametrize(("hours", "minutes", "reason"), [
    (0, 1, "length and time of day match"), (2, 2, "length and time of day match"), (0, 20, "only the length matches")])
def test_length_and_time_alone_leave_it_to_the_user(cap, hours, minutes, reason):
    cap.on_card("unknown.mp4", at=START + 3600 * hours + 60 * minutes, shade=4)
    assert _found(cap)[0]["cam_c"] == ("unknown.mp4", False, reason)


def test_a_half_copied_file_is_named_but_not_proposed(cap):
    cap.lost.write_bytes(cap.lost.read_bytes()[:5000])
    matches, others = _found(cap)
    assert not matches and "copy may be incomplete" in others["B1.MP4"]


def test_the_search_command_adds_nothing(cap):
    before = cap.files(), cap.videos()
    code, output = cap.run("find-videos", "--capture", 7, cap.card)
    assert code == 0 and "yes cam_b" in output and "add-video --capture 7 --camera cam_b --file" in output, output
    assert (cap.files(), cap.videos()) == before


# --- adding -----------------------------------------------------------------------------------------------


def test_a_video_is_copied_checked_and_added(cap):
    original = cap.lost.read_bytes()
    code, output = cap.add("cam_b", cap.lost)
    assert code == 0 and "sync analyze --capture 7" in output, output
    copy = cap.folder / "cam_b" / "100CAM" / "B1.MP4"
    assert copy.read_bytes() == original == cap.lost.read_bytes()
    assert cap.files() == ["cam_a/100CAM/A1.MP4", "cam_b/100CAM/B1.MP4", "cam_b/100CAM/B1.MP4.json", "manifest.json"]
    assert cap.videos("id, file_path, last_video_frame, actual_fps, camera_mode_id, intrinsics_calibration_id, "
                      "source_path, verify_status, sha256")[1] == (
        video_id_for("cap", copy), copy.as_posix(), 599, 30.0, "mode-30", "lens-30", "100CAM/B1.MP4", "ok",
        hashlib.sha256(original).hexdigest())
    assert cap.states()["cam_b"] == "video" and not cap.cameras()["cam_b"].files
    code, output = cap.add("cam_b", cap.lost)
    assert code == 1 and "already" in output and len(cap.videos()) == 2


@pytest.mark.parametrize("capture, same", [("cap", True), ("other", True), ("cap", False)])
def test_a_video_that_the_folder_lists_gets_the_folders_id(cap, capture, same):
    sha256 = hashlib.sha256(cap.lost.read_bytes()).hexdigest() if same else "0" * 64
    (cap.folder / "capture.json").write_text(json.dumps({
        "schema": SCHEMA_ID, "capture": {"id": capture}, "videos": {"cam_b": [
            {"id": "of-the-folder", "camera_instance_id": "inst-b", "file": "100CAM/B1.MP4", "sha256": sha256}]}}))
    code, output = cap.add("cam_b", cap.lost, *(() if capture == "cap" else ("--in-place",)))
    assert code == 0, output
    expected = "of-the-folder" if capture == "cap" and same else video_id_for("cap", cap.lost)
    assert cap.videos("id")[1] == (expected,)


def test_a_camera_that_was_never_armed_and_is_found_by_its_serial_number(cap):
    cap.conn.execute("UPDATE camera_instances SET serial_number = 'SD' WHERE id = 'inst-d'")
    cap.conn.commit()
    code, output = cap.run("add-video", "--capture", 7, "--video", cap.on_card("D1.MP4", serial="SD", shade=7))
    assert code == 0, output
    assert cap.videos()[1] == ("inst-d", (cap.folder / "cam_d" / "D1.MP4").as_posix())
    assert json.loads((cap.folder / "manifest.json").read_text())["cameras"]["cam_d"]["files"] == ["D1.MP4"]


def test_an_existing_file_is_never_replaced(cap):
    there = cap.folder / "cam_b" / "100CAM" / "B1.MP4"
    there.parent.mkdir(parents=True)
    there.write_bytes(b"something else")
    assert cap.add("cam_b", cap.lost)[0] == 0
    assert there.read_bytes() == b"something else"
    assert cap.videos()[1][1] == there.with_name("B1-2.MP4").as_posix()
    assert cap.states()["cam_b"] == "video" and not cap.cameras()["cam_b"].files


def test_in_place_uses_the_path_only(cap):
    before = cap.files()
    code, output = cap.add("cam_b", cap.lost, "--in-place")
    assert code == 0 and "does not come along" in output, output
    assert cap.videos()[1] == ("inst-b", cap.lost.as_posix()) and cap.files() == before
    assert cap.states()["cam_b"] == "video"


def test_a_file_in_another_capture_folder_is_copied_but_not_used_there(cap):
    (cap.card / "manifest.json").write_text('{"cameras": {}}')
    code, output = cap.add("cam_b", cap.lost, "--in-place")
    assert code == 1 and "in another capture folder" in output and len(cap.videos()) == 1, output
    assert cap.add("cam_b", cap.lost)[0] == 0 and (cap.folder / "cam_b" / "100CAM" / "B1.MP4").is_file()


def _other_camera(cap):
    return cap.on_card("x.MP4", serial="SA", shade=5)


def _other_take(cap):
    return cap.on_card("x.MP4", serial="SB", seconds=5)


def _half(cap):
    path = cap.on_card("half/B1.MP4", seconds=18, shade=8)
    return path


@pytest.mark.parametrize(("make", "reason"), [
    (_other_camera, "recorded by cam_a (serial number SA), not by cam_b"),
    (_other_take, "it is from another take"), (_half, "the copy is incomplete")])
def test_a_file_that_does_not_fit_is_refused_unless_forced(cap, make, reason):
    file, before = make(cap), cap.files()
    code, output = cap.add("cam_b", file)
    assert code == 1 and reason in " ".join(output.split()) and "--force" in output, output
    assert cap.files() == before and len(cap.videos()) == 1
    code, output = cap.add("cam_b", file, "--force")
    assert code == 0 and len(cap.videos()) == 2, output


def test_a_file_that_is_no_video_is_refused_also_with_force(cap):
    cap.lost.write_bytes(b"no video")
    code, output = cap.add("cam_b", cap.lost, "--force")
    assert code == 1 and "cannot be read as a video" in output and len(cap.videos()) == 1


def test_an_unknown_kind_of_file_can_be_given_a_mode(cap):
    file = cap.on_card("strange.mov", size=(32, 32), shade=6)
    insert(cap.conn, "camera_modes", id="mode-60", camera_model_id="m", width_px=128, height_px=96, nominal_fps=60)
    cap.conn.commit()
    code, output = cap.add("cam_d", file)
    assert code == 1 and "no mode of the camera's model matches" in output, output
    code, output = cap.add("cam_d", file, "--mode", "mode-60")
    assert code == 0, output
    assert cap.videos("camera_mode_id, verify_status")[1] == ("mode-60", "mode_mismatch")


def test_the_file_of_a_video_the_capture_has_comes_back_without_a_new_one(cap):
    video = Path(cap.videos()[0][1])
    away = video.rename(cap.card / "saved.MP4")
    row = cap.videos("*")
    assert cap.states()["cam_a"] == "missing"
    assert _found(cap)[0]["cam_a"][:2] == ("saved.MP4", True)
    # Damaged in the middle: the ends, from which the id is calculated, are the same in a large file.
    cap.conn.execute("UPDATE capture_videos SET sha256 = ?", ("0" * 64,))
    cap.conn.commit()
    code, output = cap.add("cam_a", away)
    assert code == 1 and "recorded was 0000" in output and not video.exists()
    cap.conn.execute("UPDATE capture_videos SET sha256 = ?", (hashlib.sha256(away.read_bytes()).hexdigest(),))
    cap.conn.commit()
    code, output = cap.add("cam_a", away)
    assert code == 0 and video.read_bytes() == away.read_bytes(), output
    assert cap.states()["cam_a"] == "video"
    assert [r[0] for r in cap.videos("id")] == [row[0][0]]


# --- failures while copying -------------------------------------------------------------------------------


def _plan(cap):
    from app.setup.db_context import DBContext

    ctx = DBContext(cap.conn, "s", None)
    return ctx, mv.plan_addition(ctx, cap.conn, None, "cap", "cam_b", cap.lost)


@pytest.mark.parametrize("failure", ["interrupted", "full", "differs", "database"])
def test_a_failed_copy_leaves_nothing_behind(cap, monkeypatch, failure):
    before, options = cap.files(), {}
    ctx, plan = _plan(cap)
    if failure == "interrupted":
        options["cancelled"] = lambda: True
    elif failure == "full":
        monkeypatch.setattr(mv.os, "fsync", lambda _: (_ for _ in ()).throw(OSError(errno.ENOSPC, "disk full")))
    elif failure == "differs":
        monkeypatch.setattr(mv, "hash_file", lambda *a, **k: type("F", (), {"sha256": "0"})())
    else:
        monkeypatch.setattr(mv, "register_videos", lambda *a, **k: (_ for _ in ()).throw(ValueError("no")))
    with pytest.raises((OSError, ValueError)):
        mv.add_video(ctx, cap.conn, plan, **options)
    monkeypatch.undo()
    assert cap.files() == before and len(cap.videos()) == 1 and cap.lost.is_file()


def test_a_copy_list_that_cannot_be_written_does_not_undo_the_video(cap, monkeypatch):
    def refuse(*args):
        raise PermissionError(errno.EACCES, "write-protected")

    monkeypatch.setattr(mv.offload_manifest, "record", refuse)
    code, output = cap.add("cam_b", cap.lost)
    assert code == 0 and "was not added" not in output, output
    assert "NOTE: cam_b: the video was added, but the copy list of" in output and "write-protected" in output
    assert cap.states()["cam_b"] == "video" and Path(cap.videos()[1][1]).is_file()


def test_too_little_space_is_said_before_copying(cap, monkeypatch):
    monkeypatch.setattr(mv.shutil, "disk_usage", lambda _: type("U", (), {"free": 10})())
    code, output = cap.add("cam_b", cap.lost)
    assert code == 1 and "are free in" in output and len(cap.videos()) == 1
