# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""The export of a capture into its folder: what it says, what it survives, and what it never replaces."""

from __future__ import annotations

import json
import os
import shutil
import signal
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest
from click.testing import CliRunner

from posetrak.cli.main import main
from posetrak.db import capture_db, capture_json, folder_writer
from posetrak.db.capture_db import FILE_NAME, capture_db_id, open_capture_db
from posetrak.db.db import open_session
from posetrak.db.folder_writer import export_capture, folder_state

from .test_capture_db import Host, _own_hash_store, laptop, pc  # noqa: F401


def _cli(host, *arguments, code=0) -> str:
    result = CliRunner().invoke(main, ["--session", str(host.path), "--registry", str(host.path.parent / "none.db"),
                                       *map(str, arguments)])
    assert result.exit_code == code, result.output
    return result.output


def _export(host, *options, code=0) -> str:
    return _cli(host, "capture", "write-folder", "--capture", 1, *options, code=code)


@pytest.fixture
def written(laptop):  # noqa: F811
    """The laptop's capture folder, exported."""
    folder = laptop.path.parent / "capture-001"
    assert _state(laptop).text == "No capture folder"
    (folder / "manifest.json").write_text('{"cameras": {}}', encoding="utf-8")
    assert _state(laptop).text == "Not exported yet"
    _export(laptop)
    return folder


def _state(host):
    conn = open_session(host.path)
    try:
        return folder_state(conn, "capture")
    finally:
        conn.close()


def _names(folder) -> list:
    with open_capture_db(folder) as conn:
        return [r[0] for r in conn.execute("SELECT name FROM trials")]


def test_an_export_has_the_present_state_and_its_time_is_told(laptop, written):  # noqa: F811
    first = capture_db_id(written)
    laptop.sql("UPDATE trials SET name = 'Ikkyo'")
    assert _names(written) == ["rigid"]  # nothing follows by itself
    _export(laptop)
    assert _names(written) == ["Ikkyo"] and capture_db_id(written) != first
    assert capture_json.read(written)["capture"]["id"] == "capture"
    at = _state(laptop).exported_at
    assert f"Last exported {at:%H:%M}" in _cli(laptop, "capture", "show", 1)
    os.utime(written / FILE_NAME, (0, 0))
    assert _state(laptop).text.startswith("Last exported 19")
    view = json.loads(_cli(laptop, "--json", "capture", "show", 1))["folder"]
    assert (view["problem"], Path(view["folder"])) == ("", written)


def test_a_killed_export_leaves_the_old_file_and_the_next_one_cleans_up(laptop, written):  # noqa: F811
    laptop.sql("UPDATE trials SET name = 'Ikkyo'")
    before = (written / FILE_NAME).read_bytes()
    code = ("import os, sys, time; from posetrak.db import capture_db; from posetrak.cli.main import main\n"
            "capture_db.copy_tables = lambda *a: (print(os.getpid(), flush=True), time.sleep(60)); main()")
    program = subprocess.Popen(
        [sys.executable, "-c", code, "--session", str(laptop.path), "capture", "write-folder", "--capture", "1"],
        stdout=subprocess.PIPE, text=True, env={**os.environ, "PYTHONPATH": os.pathsep.join(p for p in sys.path if p)})
    # Not program.kill(): in a virtual environment on Windows that is only the launcher of the interpreter.
    os.kill(int(program.stdout.readline()), signal.SIGTERM)
    program.communicate()
    assert (written / FILE_NAME).read_bytes() == before and list(written.glob("*.partial"))
    (written / f"{FILE_NAME}.partial").write_bytes(b"left by an earlier version")
    _export(laptop)
    assert _names(written) == ["Ikkyo"] and not list(written.glob("*.partial*"))


def test_an_export_killed_after_the_swap_leaves_a_file_that_is_known(laptop, written, monkeypatch):  # noqa: F811
    laptop.sql("UPDATE trials SET name = 'Ikkyo'")
    monkeypatch.setattr(capture_json, "write", lambda *a: (_ for _ in ()).throw(KeyboardInterrupt))
    conn = open_session(laptop.path)
    with pytest.raises(KeyboardInterrupt):
        folder_writer.write_folder(conn, "capture", written)
    conn.close()
    monkeypatch.undo()
    assert _names(written) == ["Ikkyo"] and not _state(laptop).problem
    _export(laptop)


def test_a_full_disk_is_told(laptop, written, monkeypatch):  # noqa: F811
    before = (written / FILE_NAME).read_bytes()
    monkeypatch.setattr(capture_db, "copy_tables", lambda *a: (_ for _ in ()).throw(
        sqlite3.OperationalError("database or disk is full")))
    assert "The capture was not exported: the disk is full" in _export(laptop, code=1)
    assert (written / FILE_NAME).read_bytes() == before and not list(written.glob("*.partial*"))


@pytest.mark.skipif(os.name != "nt", reason="only Windows refuses to replace an open file")
def test_an_open_old_file_stays(laptop, written):  # noqa: F811
    with (written / FILE_NAME).open("rb"):
        assert "another program has a file of the folder open" in _export(laptop, code=1)
    _export(laptop)


def test_work_from_another_computer_is_not_replaced_and_not_imported(laptop, written, pc):  # noqa: F811
    moved = pc.path.parent / "capture-001"
    shutil.copytree(written, moved)
    pc.take(moved)
    _export(pc)  # the PC has all of it

    laptop.sql("UPDATE trials SET name = 'Laptop'")
    _export(laptop)
    shutil.copy2(written / FILE_NAME, moved / FILE_NAME)
    assert "work that is not in this session" in _state(pc).problem
    assert "capture import" in _export(pc, code=1)
    assert "work that is not in this session" in export_capture(pc.path, None, "capture")  # as the programs do it
    assert _names(moved) == ["Laptop"] and pc.sql("SELECT name FROM trials") == [("rigid",)]

    pc.take(moved)
    assert export_capture(pc.path, None, "capture") == ""
    assert pc.sql("SELECT name FROM trials") == [("Laptop",)] and _names(moved) == ["Laptop"]


def test_a_copy_elsewhere_is_an_export_of_its_own(laptop, written, pc, tmp_path):  # noqa: F811
    stick = tmp_path / "stick" / "capture-001"
    _export(laptop, "--folder", stick)
    laptop.sql("UPDATE trials SET name = 'Ikkyo'")
    _export(laptop, "--folder", stick)
    assert _names(stick) == ["Ikkyo"] and _names(written) == ["rigid"]
    _export(laptop)  # its own folder is still its own
    pc.take(written)
    pc.sql("UPDATE trials SET name = 'PC'")
    _export(pc, "--folder", tmp_path / "pc-copy")
    shutil.copy2(tmp_path / "pc-copy" / FILE_NAME, stick / FILE_NAME)
    assert "choose another folder" in _export(laptop, "--folder", stick, code=1)
    assert _names(stick) == ["PC"]


def test_a_copied_session_file_does_not_replace_a_later_export_of_the_other(laptop, written):  # noqa: F811
    copy = Host(Path(shutil.copy(laptop.path, laptop.path.with_name("copy.db"))), empty=False)
    laptop.sql("UPDATE trials SET name = 'Ikkyo'")
    _export(laptop)
    assert "work that is not in this session" in _export(copy, code=1)
    assert _names(written) == ["Ikkyo"]


def test_a_file_of_an_unknown_session_is_not_replaced(laptop, written):  # noqa: F811
    laptop.sql("DELETE FROM capture_folder_writes")
    _export(laptop, code=1)
    laptop.take(written)
    _export(laptop)


def test_what_capture_json_got_after_the_export_arrives(laptop, written, pc):  # noqa: F811
    """The capture daemon goes on writing capture.json; an older capture.db beside it hides nothing of it."""
    moved = pc.path.parent / "capture-001"
    laptop.sql("UPDATE captures SET label = 'Walk', notes = 'first'")
    laptop.sql("INSERT INTO capture_events (capture_id, camera_instance_id, confidence, status) "
               "SELECT 'capture', id, 'commanded', 'failed' FROM camera_instances LIMIT 1")
    _export(laptop)
    shutil.copytree(written, moved)
    pc.take(moved)
    assert pc.sql("SELECT label, notes FROM captures") == [("Walk", "first")]
    pc.sql("UPDATE captures SET notes = 'on the PC'")

    doc = capture_json.read(moved)
    doc["capture"]["label"] = "Walk 2"
    doc["events"][0] |= {"status": "ok", "stop_ack_ts": "later"}
    capture_json.write(moved, doc)
    assert pc.take(moved).differences  # changed on both sides
    assert pc.sql("SELECT label, notes FROM captures") == [("Walk", "on the PC")]
    assert pc.sql("SELECT status, stop_ack_ts FROM capture_events") == [("ok", "later")]
    pc.sql("UPDATE captures SET notes = 'first'")
    doc["capture"] |= {"label": "Walk 3", "notes": ""}
    capture_json.write(moved, doc)
    pc.take(moved, use_folder=("all",))
    assert pc.sql("SELECT label, notes FROM captures") == [("Walk 3", None)]
    assert not pc.take(moved).differences


def test_a_session_whose_folder_an_earlier_version_kept_up_to_date_is_exported(laptop, written):  # noqa: F811
    laptop.sql("UPDATE capture_folder_writes SET kept_by = 'D:/elsewhere/session.db', kept_on = 'studio', "
               "content_sha256 = 'x', written_at = '2026-01-01T00:00:00+00:00', duration_s = 51, error = 'old'")
    assert _state(laptop).text.startswith("Last exported ")
    laptop.sql("UPDATE trials SET name = 'Ikkyo'")
    _export(laptop)
    assert _names(written) == ["Ikkyo"]


def test_a_folder_imported_from_elsewhere_is_not_written_to(laptop, written, pc, tmp_path):  # noqa: F811
    own, stick = pc.path.parent / "capture-001", tmp_path / "stick" / "capture-001"
    shutil.copytree(written, own)
    pc.take(own)
    laptop.sql("UPDATE trials SET name = 'Laptop'")
    _export(laptop)
    shutil.copytree(written, stick)
    before = capture_db_id(stick)
    pc.take(stick)
    _export(pc)
    assert _names(own) == ["Laptop"] and capture_db_id(stick) == before


def test_a_capture_without_videos_is_found_by_its_noted_folder(laptop, tmp_path):  # noqa: F811
    laptop.sql("INSERT INTO captures (id, session_id, capture_number) VALUES ('take', 'session', 2)")
    (tmp_path / "capture-002").mkdir()
    conn = open_session(laptop.path)
    assert capture_db.note_folder(conn, "take", tmp_path / "capture-002")
    conn.commit()
    conn.close()
    _cli(laptop, "capture", "write-folder", "--capture", 2)
    assert (tmp_path / "capture-002" / FILE_NAME).is_file()
