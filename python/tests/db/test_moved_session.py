# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""Sessions that are opened from another directory than they were in."""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import os
import shutil
import sqlite3
import threading
from pathlib import Path

import pytest
from click.testing import CliRunner

from posetrak.analysis import video_index
from posetrak.analysis.native_source import NativeSource
from posetrak.cli.main import main
from posetrak.db import moved_session
from posetrak.db.camera_timings import read_cameras
from posetrak.db.capture_db import capture_db_id
from posetrak.db.db import add_capture_video, create_session, open_session, video_id_for
from posetrak.db.folder_writer import find_folder, write_folder
from posetrak.db.moved_session import find_moved
from posetrak.db.trial_export import open_source_readonly
from posetrak.db.wand_analysis import list_wand_videos, load_wand_analysis, wand_qualification
from tests.analysis.test_video_index import forbid_decoding, scan_with_provider, write_video

from .test_camera_timings import rig  # noqa: F401
from .transfer_fixture import insert


@pytest.fixture(autouse=True)
def _nothing_told(monkeypatch):
    monkeypatch.setattr(moved_session, "_told", set())


def make(home: Path, *names: str, known=True) -> Path:
    """A session in *home* with one capture and small stand-ins for its videos, given relative to it or in full.

    With *known* False the session has only the SHA-256 of a video, and nothing quicker that tells it.
    """
    conn = create_session(home / "session.db")
    insert(conn, "mocap_sessions", id="session", recorded_at="now")
    insert(conn, "captures", id="capture", session_id="session", capture_number=1)
    insert(conn, "camera_models", id="model")
    insert(conn, "camera_instances", id="camera", camera_model_id="model", label="camera")
    conn.commit()
    for name in names:
        path = home / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(f"film {path}".encode())
        insert(conn, "capture_videos", id=video_id_for("capture", path) if known else name, shot_id="capture",
               camera_instance_id="camera", file_path=path.as_posix(), first_video_frame=0, last_video_frame=9,
               actual_fps=30, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    conn.commit()
    conn.close()
    return home


def opened(home: Path) -> tuple[list[str], list[str]]:
    """Open the session of a directory; its stored video paths and what the user is told."""
    said = []
    with contextlib.closing(open_session(home / "session.db", on_move=said.append)) as conn:
        return paths(conn), said


def paths(conn) -> list[str]:
    return [r[0] for r in conn.execute("SELECT file_path FROM capture_videos ORDER BY file_path")]


def execute(home: Path, sql: str, *values) -> None:
    with contextlib.closing(sqlite3.connect(home / "session.db")) as conn, conn:
        conn.execute(sql, values)


def inside(home: Path, *names: str) -> list[str]:
    return sorted((home / name).as_posix() for name in names)


def move(old: Path, new: Path) -> Path:
    return Path(shutil.move(old, new))


def test_a_moved_session_finds_its_videos(tmp_path):
    old = make(tmp_path / "day1", "videos/a.mp4", "videos/b.mp4")
    assert opened(old) == (inside(old, "videos/a.mp4", "videos/b.mp4"), [])
    new = move(old, tmp_path / "elsewhere")
    assert opened(new) == (inside(new, "videos/a.mp4", "videos/b.mp4"),
                           ["This session was moved: 2 videos found here."])
    assert opened(new)[1] == []


def test_a_copy_keeps_the_paths_that_work_until_the_original_is_gone(tmp_path):
    old = make(tmp_path / "day1", "videos/a.mp4")
    new = Path(shutil.copytree(old, tmp_path / "copy"))
    assert opened(new) == opened(old) == (inside(old, "videos/a.mp4"), [])
    shutil.rmtree(old)
    assert opened(new)[0] == inside(new, "videos/a.mp4")


def test_videos_that_arrive_after_the_database(tmp_path):
    old, new = make(tmp_path / "day1", "videos/a.mp4", "videos/b.mp4"), tmp_path / "new"
    new.mkdir()
    shutil.copy(old / "session.db", new)
    away = move(old, tmp_path / "away")
    assert opened(new) == (inside(old, "videos/a.mp4", "videos/b.mp4"), [])
    (new / "videos").mkdir()
    shutil.copy(away / "videos/a.mp4", new / "videos")
    (new / "videos/b.mp4").write_bytes(b"film")  # still being copied
    found, said = opened(new)
    assert found == sorted(inside(new, "videos/a.mp4") + inside(old, "videos/b.mp4"))
    assert said[0].startswith("This session was moved: 1 video found here, 1 not found.")
    newer = move(new, tmp_path / "newer")  # moved again before everything was there
    shutil.copy(away / "videos/b.mp4", newer / "videos")
    assert opened(newer)[0] == inside(newer, "videos/a.mp4", "videos/b.mp4")


def test_a_video_outside_the_directory_stays_where_it_is(tmp_path):
    outside = tmp_path / "archive" / "videos" / "a.mp4"
    new = move(make(tmp_path / "day1", str(outside)), tmp_path / "new")
    assert opened(new) == ([outside.as_posix()], [])


@pytest.mark.parametrize("sidecar", [True, False])
def test_the_same_name_of_another_day_is_another_video(tmp_path, sidecar):
    name = "videos/GX010001.MP4"
    one, two = make(tmp_path / "day1", name), make(tmp_path / "day2", name)  # of the same size
    if sidecar:
        (two / f"{name}.json").write_text(json.dumps({"sha256": "f" * 64}), encoding="utf-8")
    else:  # an equal size does not make it the same video
        execute(one, "INSERT INTO video_source_assets SELECT 'asset', sha256, ?, 'now' FROM capture_videos",
                (two / name).stat().st_size)
    shutil.copy(one / "session.db", two)
    shutil.rmtree(one)
    assert opened(two)[0] == inside(one, name)


def test_the_longest_end_of_the_path_wins_and_a_wrong_file_does_not_hide_a_right_one(tmp_path):
    old = make(tmp_path / "day1", "x/cam/a.mp4")
    new = tmp_path / "new"
    for place in ("x/cam", "cam"):
        (new / place).mkdir(parents=True)
        shutil.copy(old / "x/cam/a.mp4", new / place)
    shutil.copy(old / "session.db", new)
    shutil.rmtree(old)
    (new / "x/cam/a.mp4").write_bytes(b"another take")
    assert opened(new)[0] == inside(new, "cam/a.mp4")


def test_what_tells_a_video_whose_id_does_not(tmp_path):
    old = make(tmp_path / "day1", "sidecar.mp4", "short.mp4", "indexed.mp4", "other.mp4", known=False)
    hashes = {name: hashlib.sha256((old / name).read_bytes()).hexdigest() for name in
              ("sidecar.mp4", "short.mp4", "indexed.mp4", "other.mp4")}
    for name in ("sidecar.mp4", "short.mp4"):
        (old / f"{name}.json").write_text(
            json.dumps({"sha256": hashes[name], "size": (old / name).stat().st_size}), encoding="utf-8")
    for name in ("indexed.mp4", "other.mp4"):
        execute(old, "INSERT INTO video_source_assets VALUES (?, ?, ?, 'now')", name, hashes[name],
                (old / name).stat().st_size)
    new = move(old, tmp_path / "new")
    (new / "short.mp4").write_bytes(b"fi")
    (new / "other.mp4").write_bytes(b"of another size")
    found, said = opened(new)
    assert found == sorted(inside(new, "sidecar.mp4", "indexed.mp4") + inside(old, "short.mp4", "other.mp4"))
    assert said == ["This session was moved: 2 videos found here, 2 not found."]


def test_with_nothing_quick_to_check_by_only_the_command_reads_the_file(tmp_path, monkeypatch):
    new = move(make(tmp_path / "day1", "a.mp4", "b.mp4", known=False), tmp_path / "new")
    (new / "b.mp4").write_bytes(b"another take")
    with monkeypatch.context() as patch:
        patch.setattr("posetrak.db.video_hashes.hash_file", lambda *a, **k: pytest.fail("read in full"))
        found, said = opened(new)
    assert found == inside(tmp_path / "day1", "a.mp4", "b.mp4")
    assert said == ["This session was moved: 0 videos found here, 2 not found. To check 2 more by reading the whole "
                    "file: posetrak video relocate --by-hash"]

    def relocate(*options):
        return CliRunner().invoke(main, ["-s", str(new / "session.db"), "video", "relocate", *options])

    assert "Would update 1 video path(s); 1 not found." in relocate("--by-hash", "--dry-run").output
    assert opened(new)[0] == found
    assert "Updated 1 video path(s); 1 not found." in relocate("--by-hash").output
    assert opened(new)[0] == sorted(inside(new, "a.mp4") + inside(tmp_path / "day1", "b.mp4"))
    for wrong in ([], ["--from", "x"], ["--by-hash", "--from", "x", "--to", "y"], ["--by-hash", "--capture", "1"]):
        assert relocate(*wrong).exit_code == 2


@pytest.mark.parametrize("stored", [
    "Q:\\caps\\day1\\videos\\a.mp4", "q:/caps/day1/videos/a.mp4", "\\\\no-such\\share\\day1\\videos\\a.mp4",
    "/mnt/no-such/day1/videos/a.mp4"])
def test_paths_of_either_system_and_with_either_slash(tmp_path, stored):
    assert moved_session._ends(stored, tmp_path)[-2:] == [tmp_path / "videos" / "a.mp4", tmp_path / "a.mp4"]
    if "no-such" in stored and not stored.startswith("/"):
        return  # asking the network for a server takes long
    home = make(tmp_path / "day1", "videos/a.mp4")
    execute(home, "UPDATE capture_videos SET file_path = ?", stored)
    found, = opened(home)[0]
    assert Path(found) == home / "videos" / "a.mp4" and ("\\" in found) == ("\\" in stored and os.name == "nt")


@pytest.mark.parametrize("stored", ["videos/a.mp4", "/mnt/no-such/../videos/a.mp4", ""])
def test_paths_that_are_not_looked_for(tmp_path, stored):
    home = make(tmp_path / "day1", "videos/a.mp4")
    execute(home, "UPDATE capture_videos SET file_path = ?", stored)
    assert opened(home) == ([stored], [])


def test_two_computers_with_different_paths_each_get_working_ones(tmp_path):
    """The same directory seen as another path by each: whoever opens it finds the videos."""
    here, there = make(tmp_path / "here", "a.mp4"), tmp_path / "there"
    for _ in range(2):
        move(here, there)
        assert opened(there)[0] == inside(there, "a.mp4")
        move(there, here)
        assert opened(here)[0] == inside(here, "a.mp4")


def test_a_read_only_session_is_mapped_and_not_written(tmp_path):
    new = move(make(tmp_path / "day1", "a.mp4"), tmp_path / "new")
    with contextlib.closing(open_source_readonly(new / "session.db")) as conn:
        assert list(find_moved(conn, new / "session.db").videos.values()) == inside(new, "a.mp4")
        assert paths(conn) == inside(tmp_path / "day1", "a.mp4")


def test_programs_that_open_a_moved_session_at_once(tmp_path):
    names = [f"{n}.mp4" for n in range(20)]
    new = move(make(tmp_path / "day1", *names), tmp_path / "new")
    results, start = [], threading.Barrier(4)

    def program():
        start.wait()
        results.append(opened(new)[0])

    threads = [threading.Thread(target=program) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert results == [inside(new, *names)] * 4


def test_a_locked_session_opens_and_is_updated_the_next_time(tmp_path, monkeypatch):
    new = move(make(tmp_path / "day1", "a.mp4"), tmp_path / "new")
    monkeypatch.setattr("posetrak.db.db.BUSY_TIMEOUT_S", 0.1)
    with contextlib.closing(sqlite3.connect(new / "session.db")) as other:
        other.execute("BEGIN IMMEDIATE")
        found, said = opened(new)
        assert found == inside(tmp_path / "day1", "a.mp4") and "locked" in said[0]
    assert opened(new)[0] == inside(new, "a.mp4")


def test_the_backup_before_an_upgrade_has_the_paths_as_they_were(tmp_path):
    old = make(tmp_path / "day1", "a.mp4")
    execute(old, "PRAGMA user_version = 112")
    new = move(old, tmp_path / "new")
    assert opened(new)[0] == inside(new, "a.mp4")
    backup, = new.glob("*backup.db")
    with contextlib.closing(sqlite3.connect(backup)) as conn:
        assert paths(conn) == inside(old, "a.mp4")


def test_a_command_says_it_once_and_its_output_stays_json(tmp_path, caplog):
    new = move(make(tmp_path / "day1", "a.mp4"), tmp_path / "new")
    with caplog.at_level(logging.WARNING):
        result = CliRunner().invoke(main, ["-s", str(new / "session.db"), "--json", "video", "list"])
    assert result.exit_code == 0, result.output
    assert [json.loads(line)["file_path"] for line in result.stdout.splitlines()] == inside(new, "a.mp4")
    assert [r.getMessage() for r in caplog.records] == ["This session was moved: 1 video found here."]


def test_a_moved_session_knows_its_capture_folder_and_can_export_into_it(tmp_path):
    old = make(tmp_path / "day1", "capture-001/a.mp4")
    folder = old / "capture-001"
    with contextlib.closing(open_session(old / "session.db")) as conn:
        (folder / "manifest.json").write_text('{"cameras": {}}', encoding="utf-8")
        write_folder(conn, "capture", folder)
    new = move(old, tmp_path / "new")
    (new / "capture-001/a.mp4").unlink()  # then only the noted folder tells
    with contextlib.closing(open_session(new / "session.db")) as conn:
        assert find_folder(conn, "capture") == new / "capture-001"
        before = capture_db_id(new / "capture-001")
        write_folder(conn, "capture", new / "capture-001")
        assert capture_db_id(new / "capture-001") != before


def test_a_timing_is_used_from_the_new_place_and_nothing_is_read_again(tmp_path, rig):  # noqa: F811
    rig.make(3)
    timing = rig.run("v0 v1")["sync_config_id"]
    before = rig.clocks(timing)
    rig.conn.close()
    home = tmp_path / "copy"
    home.mkdir()
    for name in ("media", "runs", "session.db"):
        move(tmp_path / name, home / name)
    # The stand-ins of the videos have made-up ids: their sidecars tell them.
    for path in (home / "media").glob("*.bin"):
        path.with_name(path.name + ".json").write_text(
            json.dumps({"sha256": hashlib.sha256(path.read_bytes()).hexdigest()}), encoding="utf-8")
    rig.conn = open_session(home / "session.db")
    assert {Path(v.path).parent for v in list_wand_videos(rig.conn, "capture")} == {home / "media"}
    load_wand_analysis(rig.conn, timing)  # its record is intact
    assert Path(wand_qualification(rig.conn, timing).bundle).is_relative_to(home / "runs")
    for key, bundle in rig.conn.execute("SELECT id, bundle FROM camera_timings").fetchall():
        assert Path(bundle).is_relative_to(home) and key in [c.id for c in read_cameras(bundle)]
    assert rig.selected() == timing and rig.clocks(timing) == before
    rig.calls.clear()
    assert rig.run("v0 v1")["sync_config_id"] == timing and rig.calls == []
    rig.run("v0 v1 v2")
    assert rig.calls == ["v2"]


def test_a_damaged_timing_record_does_not_become_intact(tmp_path, rig):  # noqa: F811
    timing = rig.make(2).run("v0 v1")["sync_config_id"]
    rig.conn.execute("UPDATE sync_wand_analyses SET manifest_sha256 = 'x'")
    rig.conn.commit()
    rig.conn.close()
    home = tmp_path / "copy"
    home.mkdir()
    for name in ("runs", "session.db"):
        move(tmp_path / name, home / name)
    rig.conn = open_session(home / "session.db")
    with pytest.raises(ValueError, match="identity mismatch"):
        load_wand_analysis(rig.conn, timing)


def test_round_trip_with_a_real_video(tmp_path, monkeypatch):
    home = tmp_path / "day1"
    make(home)
    conn = open_session(home / "session.db")
    (home / "videos").mkdir()
    path = write_video(home / "videos" / "a.mp4")
    add_capture_video(conn, "capture", "camera", str(path), 0, 9, 30.0)
    conn.execute("UPDATE capture_videos SET id = 'video0'")  # the name the scan helper uses; the index has the size
    conn.commit()
    frames, _ = scan_with_provider(conn, path)
    assert frames
    conn.execute("UPDATE capture_videos SET sha256 = (SELECT sha256 FROM video_source_assets)")
    conn.commit()
    conn.close()

    new = Path(shutil.copytree(home, tmp_path / "copy"))
    shutil.rmtree(home)
    conn = open_session(new / "session.db")
    here, = paths(conn)
    assert Path(here) == new / "videos" / "a.mp4"
    assert NativeSource(here, "video0").scan() == frames  # the pictures decode from the new place
    forbid_decoding(monkeypatch)
    again, said = scan_with_provider(conn, here)
    assert again == frames and said[-1] == "using stored frame list"
    assert video_index.verified_index(conn, "video0").status == video_index.IndexStatus.VERIFIED
    conn.close()
