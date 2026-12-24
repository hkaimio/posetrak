# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""``capture import --copy``: the capture folder comes into the session's directory."""

from __future__ import annotations

import os
import shutil
from collections import namedtuple
from pathlib import Path

from click.testing import CliRunner

from posetrak.cli.main import main
from posetrak.db import copy_capture, missing_videos

from .test_capture_db import Host, _own_hash_store, folder as db_folder, laptop, pc  # noqa: F401
from .test_capture_folder import _sidecar, _video, folder, session  # noqa: F401


def _import(tmp_path, database, *args):
    result = CliRunner().invoke(main, ["--session", str(database), "--registry", str(tmp_path / "none.db"),
                                       "capture", "import", *map(str, args)])
    return result.exit_code, result.output


def _paths(conn):
    return sorted(Path(p) for p, in conn.execute("SELECT file_path FROM capture_videos"))


def _contents(root):
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in root.rglob("*") if p.is_file()}


def test_new_and_repeated_and_late_video(session, folder, tmp_path):
    conn, database = session
    before = _contents(folder)
    code, output = _import(tmp_path, database, "--copy", folder)
    target = tmp_path / "videos" / "capture-007"
    assert code == 0, output
    assert _contents(folder) == before and _contents(target) == before
    assert _paths(conn) == [target / cam / "100CAM" / "V1.MP4" for cam in ("cam_a", "cam_b")]

    code, output = _import(tmp_path, database, "--copy", folder)
    assert code == 0 and "Copying" not in output, output
    assert len(_paths(conn)) == 2

    _sidecar(_video(folder / "cam_a" / "100CAM" / "V2.MP4", frames=7))
    manifest = folder / "manifest.json"
    manifest.write_text(manifest.read_text().replace('["100CAM/V1.MP4"]', '["100CAM/V1.MP4", "100CAM/V2.MP4"]', 1))
    code, output = _import(tmp_path, database, "--copy", folder)
    assert code == 0, output
    assert len(_paths(conn)) == 3 and target / "cam_a" / "100CAM" / "V2.MP4" in _paths(conn)


def test_videos_of_a_capture_that_is_here_are_brought_in(session, folder, tmp_path):
    conn, database = session
    assert _import(tmp_path, database, folder)[0] == 0
    assert all(p.is_relative_to(folder) for p in _paths(conn))
    code, output = _import(tmp_path, database, "--copy", folder)
    assert code == 0, output
    assert all(p.is_relative_to(tmp_path / "videos") for p in _paths(conn)) and len(_paths(conn)) == 2
    assert conn.execute("SELECT COUNT(*) FROM captures").fetchone()[0] == 1


def test_interrupted_and_full_disk_register_nothing_and_can_be_repeated(session, folder, tmp_path, monkeypatch):
    conn, database = session
    usage = namedtuple("usage", "total used free")
    with monkeypatch.context() as m:
        m.setattr(copy_capture.shutil, "disk_usage", lambda p: usage(1, 1, 10))
        code, output = _import(tmp_path, database, "--copy", folder)
    assert code == 1 and "are free in" in output and not (tmp_path / "videos").exists()

    real, calls = missing_videos.hash_file, []

    def fails_the_third_time(*args, **kwargs):
        calls.append(args)
        if len(calls) == 3:
            raise OSError(28, "No space left on device")
        return real(*args, **kwargs)

    with monkeypatch.context() as m:
        m.setattr(missing_videos, "hash_file", fails_the_third_time)
        code, output = _import(tmp_path, database, "--copy", folder)
    assert code == 1 and "the disk is full" in output, output
    assert not list((tmp_path / "videos").rglob("*.partial"))
    assert conn.execute("SELECT COUNT(*) FROM captures").fetchone()[0] == 0

    code, output = _import(tmp_path, database, "--copy", folder)
    assert code == 0, output
    assert _contents(tmp_path / "videos" / "capture-007") == _contents(folder)


def test_a_folder_of_another_capture_is_not_overwritten(session, folder, tmp_path):
    conn, database = session
    other = _video(tmp_path / "videos" / "capture-007" / "cam_a" / "100CAM" / "V1.MP4", frames=6)
    data = other.read_bytes()
    code, output = _import(tmp_path, database, "--copy", folder)
    assert code == 1 and "holds another capture" in output, output
    assert other.read_bytes() == data and not _paths(conn)
    code, output = _import(tmp_path, database, "--copy", "--number", "8", folder)
    assert code == 0 and all(p.is_relative_to(tmp_path / "videos" / "capture-008") for p in _paths(conn)), output


def test_a_damaged_video_is_not_registered(session, folder, tmp_path):
    conn, database = session
    video = folder / "cam_b" / "100CAM" / "V1.MP4"
    video.write_bytes(video.read_bytes()[:-1] + b"x")
    code, output = _import(tmp_path, database, "--copy", folder)
    assert code == 1 and "was not copied" in output, output
    assert not _paths(conn) and not (tmp_path / "videos" / "capture-007" / "cam_b" / "100CAM" / "V1.MP4").exists()


def test_a_changed_video_does_not_replace_the_copy_that_is_here(session, folder, tmp_path):
    conn, database = session
    assert _import(tmp_path, database, "--copy", folder)[0] == 0
    video = folder / "cam_b" / "100CAM" / "V1.MP4"
    copy = tmp_path / "videos" / "capture-007" / "cam_b" / "100CAM" / "V1.MP4"
    good = copy.read_bytes()
    video.write_bytes(good[: len(good) // 2])
    os.utime(video, (copy.stat().st_mtime + 60,) * 2)
    code, output = _import(tmp_path, database, "--copy", folder)
    assert code == 1 and "different files" in output, output
    assert copy.read_bytes() == good


def test_several_folders_and_one_that_fails(session, folder, tmp_path):
    conn, database = session
    many = tmp_path / "many"
    shutil.copytree(folder, many / "capture-001")
    (many / "capture-002").mkdir()
    (many / "capture-002" / "manifest.json").write_text("not json")
    code, output = _import(tmp_path, database, "--copy", many)
    assert code == 1 and "Not imported:" in output and "capture-002" in output, output
    assert [r[0] for r in conn.execute("SELECT capture_number FROM captures")] == [1]
    code, output = _import(tmp_path, database, "--number", "3", many)
    assert code == 2 and "one capture folder only" in output


def test_a_capture_db_folder(db_folder, pc, tmp_path):  # noqa: F811
    for _ in range(2):
        code, output = _import(tmp_path, pc.path, "--copy", db_folder)
        assert code == 0, output
    target = pc.path.parent / "videos" / "capture-001"
    assert pc.sql("SELECT file_path FROM capture_videos WHERE id = 'video0'") == [((target / "camera0" / "a.mp4").as_posix(),)]
