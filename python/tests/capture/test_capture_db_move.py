# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""A capture folder of the daemon with a ``capture.db`` in it, moved between two computers."""

from __future__ import annotations

import json
import shutil
import sqlite3
from pathlib import Path

import pytest
from click.testing import CliRunner

from posetrak.cli.main import main
from posetrak.db.capture_db import FILE_NAME
from posetrak.db.db import SESSION_SCHEMA_VERSION, video_id_for
from posetrak.db.wand_analysis import load_wand_analysis, stored_timings
from tests.capture.test_capture_json import _import, _laptop_capture, _workstation, rig  # noqa: F401
from tests.capture.test_timing_move import _laptop, _lens, cleanup  # noqa: F401


def _write(session: Path, registry: Path) -> None:
    result = CliRunner().invoke(main, ["--session", str(session), "--registry", str(registry), "capture",
                                       "write-folder", "--capture", "1"])
    assert result.exit_code == 0, result.output


def _path(conn: sqlite3.Connection) -> Path:
    return Path(conn.execute("PRAGMA database_list").fetchone()[2])


def _rows(path: Path, sql: str) -> list:
    conn = sqlite3.connect(path)
    try:
        with conn:
            return conn.execute(sql).fetchall()
    finally:
        conn.close()


IDS = {table: f"SELECT id FROM {table} ORDER BY id" for table in (
    "captures", "capture_videos", "trials", "camera_instances", "camera_modes", "camera_models",
    "intrinsics_calibrations", "sync_configs")}


def test_ids_stay_the_same_on_a_computer_with_its_own_registry(rig, tmp_path) -> None:  # noqa: F811
    folder = _laptop_capture(rig)
    laptop = _path(rig.session)
    for capture, vid, path in _rows(laptop, "SELECT shot_id, id, file_path FROM capture_videos"):
        assert vid == video_id_for(capture, path)
    _rows(laptop, "INSERT INTO trials (id, capture_id, name) SELECT 'trial', id, 'Ikkyo' FROM captures")
    _write(laptop, rig.registry_path)
    pc, registry = _workstation(tmp_path)
    moved = tmp_path / "usb" / folder.name
    shutil.copytree(folder, moved)
    result = _import(pc, registry, moved)
    assert result.exit_code == 0, result.output
    for table, sql in IDS.items():
        used = _rows(laptop, sql)
        assert _rows(pc, sql) == used or (table.startswith("camera_") and set(_rows(pc, sql)) <= set(used)), table
    assert all(Path(p).is_file() and Path(p).is_relative_to(moved) for p, in _rows(pc, "SELECT file_path FROM capture_videos"))
    assert "s3cret" not in (moved / FILE_NAME).read_bytes().decode("latin-1")
    assert "rig-wlan" not in (moved / FILE_NAME).read_bytes().decode("latin-1")


def test_a_newer_capture_db_leaves_what_capture_json_has(rig, tmp_path) -> None:  # noqa: F811
    folder = _laptop_capture(rig)
    laptop = _path(rig.session)
    _rows(laptop, "INSERT INTO trials (id, capture_id, name) SELECT 'trial', id, 'Ikkyo' FROM captures")
    _rows(laptop, "INSERT INTO capture_bookmarks (id, capture_id, source, pressed_utc, note, created_at, updated_at) "
                  "SELECT 'mark', id, 'daemon', '2026-01-01T00:00:00Z', 'good one', 'a', 'a' FROM captures")
    _write(laptop, rig.registry_path)
    _rows(folder / FILE_NAME, f"PRAGMA user_version = {SESSION_SCHEMA_VERSION + 1}")
    pc, registry = _workstation(tmp_path)
    result = _import(pc, registry, folder)
    assert result.exit_code == 0, result.output
    assert "Update Posetrak to get the trials and calibrations" in result.output
    assert _rows(pc, IDS["capture_videos"]) == _rows(laptop, IDS["capture_videos"])
    assert _rows(pc, "SELECT note FROM capture_bookmarks") == [("good one",)] and not _rows(pc, IDS["trials"])
    # After the update the same folder brings the rest.
    _rows(folder / FILE_NAME, f"PRAGMA user_version = {SESSION_SCHEMA_VERSION}")
    result = _import(pc, registry, folder)
    assert result.exit_code == 0, result.output
    assert _rows(pc, IDS["trials"]) == [("trial",)]


def test_what_was_added_after_the_capture_db_comes_from_capture_json(rig, tmp_path) -> None:  # noqa: F811
    folder = _laptop_capture(rig)
    laptop = _path(rig.session)
    _write(laptop, rig.registry_path)
    doc = json.loads((folder / "capture.json").read_text(encoding="utf-8"))
    doc["bookmarks"].append({"id": "late", "source": "daemon", "pressed_utc": "2026-01-01T00:00:00Z",
                             "pressed_ago_ms": 0, "note": "later", "created_by": None, "created_at": "b",
                             "updated_at": "b", "deleted": 0, "plan_id": None, "topic_id": None})
    (folder / "capture.json").write_text(json.dumps(doc), encoding="utf-8")
    pc, registry = _workstation(tmp_path)
    assert _import(pc, registry, folder).exit_code == 0
    assert _rows(pc, "SELECT note FROM capture_bookmarks") == [("later",)]
    # A video deleted here does not come back from the manifest.
    [(gone,), *_] = _rows(pc, "SELECT id FROM capture_videos ORDER BY id")
    _rows(pc, f"DELETE FROM capture_videos WHERE id = '{gone}'")
    result = _import(pc, registry, folder)
    assert result.exit_code == 0, result.output
    assert (gone,) not in _rows(pc, "SELECT id FROM capture_videos")


def _selection(path: Path) -> list:
    return _rows(path, "SELECT sync_config_id, selected_by FROM capture_sync_selections")


@pytest.mark.parametrize("lacking", ["capture.json", "capture.db"])
def test_a_video_that_one_of_the_two_files_does_not_list_is_imported_once(rig, tmp_path, lacking) -> None:  # noqa: F811
    folder = _laptop_capture(rig)
    _write(_path(rig.session), rig.registry_path)
    videos = _rows(_path(rig.session), IDS["capture_videos"])
    assert len(videos) == 2
    if lacking == "capture.json":
        path = folder / "capture.json"
        doc = json.loads(path.read_text(encoding="utf-8"))
        del doc["videos"]["cam1"]
        path.write_text(json.dumps(doc), encoding="utf-8")
    else:
        _rows(folder / FILE_NAME, "DELETE FROM capture_videos WHERE file_path LIKE 'cam1/%'")
        assert len(_rows(folder / FILE_NAME, IDS["capture_videos"])) == 1
    pc, registry = _workstation(tmp_path)
    copy = shutil.copytree(folder, tmp_path / "usb" / folder.name)
    for source in (folder, folder, copy):  # the last one while the videos here are those of the first
        result = _import(pc, registry, source)
        assert result.exit_code == 0, result.output
        assert _rows(pc, IDS["capture_videos"]) == videos


def test_a_folder_without_capture_db_can_be_imported_again_with_an_unlisted_video(rig, tmp_path) -> None:  # noqa: F811
    folder = _laptop_capture(rig)
    (folder / FILE_NAME).unlink(missing_ok=True)
    path = folder / "capture.json"
    doc = json.loads(path.read_text(encoding="utf-8"))
    del doc["videos"]["cam1"]
    path.write_text(json.dumps(doc), encoding="utf-8")
    pc, registry = _workstation(tmp_path)
    for _ in range(2):
        result = _import(pc, registry, folder)
        assert result.exit_code == 0, result.output
        assert len(_rows(pc, IDS["capture_videos"])) == 2


def test_a_timing_moves_there_and_back_and_stays_usable(tmp_path, monkeypatch, cleanup) -> None:  # noqa: F811
    host, folder = _laptop(tmp_path, monkeypatch)
    cleanup(host)
    laptop = _path(host.session)
    _write(laptop, host.registry_path)
    pc, registry = _workstation(tmp_path)
    result = _import(pc, registry, folder)
    assert result.exit_code == 0 and "differences" not in result.output, result.output
    [(config, _)] = _selection(laptop)
    assert _selection(pc) == [(config, "import")]
    conn = sqlite3.connect(pc)
    capture = conn.execute("SELECT id FROM captures").fetchone()[0]
    manifest = load_wand_analysis(conn, config)["manifest"]
    assert "offline_admission" not in manifest and Path(manifest["carried"]["path"]).is_dir()
    [timing] = stored_timings(conn, capture)
    assert (timing.status, timing.selected, timing.carried) == ("ready", True, True)
    conn.close()

    # A lens chosen on the laptop comes along, and the timing here is bound to it.
    _lens(host.session, "lens-b", host.mode_id, fx=101.0)
    host.session.execute("UPDATE capture_videos SET intrinsics_calibration_id = 'lens-b'")
    host.session.commit()
    _rows(laptop, "UPDATE capture_sync_selections SET selected_by = 'manual'")
    _write(laptop, host.registry_path)
    result = _import(pc, registry, folder)
    assert result.exit_code == 0 and "differences" not in result.output, result.output
    conn = sqlite3.connect(pc)
    assert conn.execute("SELECT DISTINCT intrinsics_calibration_id FROM capture_videos").fetchall() == [("lens-b",)]
    assert len(load_wand_analysis(conn, config)["manifest"]["carried"]["lens_notes"]) == 3
    conn.close()

    # Cleared on the PC: it stays cleared there, and an import back changes nothing of the laptop's analysis.
    before = _rows(laptop, "SELECT * FROM sync_wand_analyses")
    _rows(pc, "DELETE FROM capture_sync_selections")
    assert _import(pc, registry, folder).exit_code == 0
    assert _selection(pc) == []
    _write(pc, registry)
    result = _import(laptop, host.registry_path, folder)
    assert result.exit_code == 0, result.output
    assert _rows(laptop, "SELECT * FROM sync_wand_analyses") == before
    assert _selection(laptop) == [(config, "manual")]


def test_a_persons_choice_of_timing_comes_along(tmp_path, monkeypatch, cleanup) -> None:  # noqa: F811
    host, folder = _laptop(tmp_path, monkeypatch)
    cleanup(host)
    laptop = _path(host.session)
    _rows(laptop, "UPDATE capture_sync_selections SET selected_by = 'manual'")
    _write(laptop, host.registry_path)
    pc, registry = _workstation(tmp_path)
    assert _import(pc, registry, folder).exit_code == 0
    assert _selection(pc) == _selection(laptop) and _selection(pc)[0][1] == "manual"
