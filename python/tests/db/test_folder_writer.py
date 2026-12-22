# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""Capture folders kept up to date by programs: when they are written, by whom, and what is never replaced."""

from __future__ import annotations

import json
import os
import shutil
import signal
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

import pytest
from click.testing import CliRunner

from posetrak.cli.main import main
from posetrak.db import capture_db, capture_json, folder_writer
from posetrak.db.capture_db import FILE_NAME, capture_db_id, open_capture_db
from posetrak.db.db import open_session
from posetrak.db.folder_writer import folder_state, write_changed

from .test_capture_db import Host, _own_hash_store, laptop, pc  # noqa: F401
from .transfer_fixture import insert


@pytest.fixture
def written(laptop):  # noqa: F811
    """The laptop's capture folder, up to date and kept so by its session."""
    folder = laptop.path.parent / "capture-001"
    assert write_changed(laptop.path) == {}  # not a capture folder yet
    (folder / "manifest.json").write_text('{"cameras": {}}', encoding="utf-8")
    assert write_changed(laptop.path, capture_id="capture", take=True)["capture"]["state"] == "current"
    return folder


def _full_state(host):
    conn = open_session(host.path)
    try:
        return folder_state(conn, "capture")
    finally:
        conn.close()


def _state(host) -> str:
    return _full_state(host).state


def _names(folder) -> list:
    with open_capture_db(folder) as conn:
        return [r[0] for r in conn.execute("SELECT name FROM trials")]


def test_a_change_is_written_once(laptop, written):  # noqa: F811
    first = capture_db_id(written)
    assert _full_state(laptop).text.startswith("Folder up to date · ")
    assert write_changed(laptop.path)["capture"]["state"] == "current"
    assert capture_db_id(written) == first  # nothing changed, nothing written
    laptop.sql("UPDATE trials SET name = 'Ikkyo'")
    assert _full_state(laptop).text == "Folder: changes not written yet"
    write_changed(laptop.path)
    assert _state(laptop) == "current" and _names(written) == ["Ikkyo"]
    assert capture_json.read(written)["capture"]["id"] == "capture"


@pytest.mark.parametrize("change", [
    "UPDATE captures SET notes = 'x'", "UPDATE scene_marker_bodies SET t = x'00'", "DELETE FROM trials",
    "INSERT INTO capture_persons (id, capture_id, name, created_at) VALUES ('p2', 'capture', 'Uke', 'now')",
    "INSERT INTO pose_sequence_keypoints (sequence_id, obs_source, keypoint_idx, name, source) "
    "SELECT id, 'new', 0, 'x', 'y' FROM pose_observation_sequences",
])
def test_every_kind_of_change_counts(laptop, change):  # noqa: F811
    conn = open_session(laptop.path)
    conn.execute("PRAGMA foreign_keys = OFF")
    insert(conn, "scene_marker_bodies", id="marker", session_id="session", label="1", R=b"1", t=b"1",
           source_extrinsic_calibration_id="extrinsics", updated_at="now")
    conn.execute("UPDATE extrinsic_calibrations SET source_capture_id = 'capture'")
    before = folder_writer.capture_state_sha256(conn, "capture")
    assert conn.execute(change).rowcount > 0
    assert folder_writer.capture_state_sha256(conn, "capture") != before
    conn.close()


def test_other_captures_and_running_jobs_change_nothing(laptop, written):  # noqa: F811
    laptop.sql("INSERT INTO captures (id, session_id, capture_number) VALUES ('other', 'session', 9)")
    laptop.sql("INSERT INTO trials (id, capture_id, name) VALUES ('t9', 'other', 'x')")
    laptop.sql("INSERT INTO detection_runs (id, shot_id, status, sync_config_id, detector_model, pose_model, created_at, "
               "time_start_s, time_end_s) SELECT 'run', 'capture', 'running', id, 'm', 'p', 'now', 0, 1 "
               "FROM sync_configs LIMIT 1")
    assert _state(laptop) == "current"
    laptop.sql("UPDATE detection_runs SET status = 'complete' WHERE id = 'run'")
    assert _state(laptop) == "pending"
    assert set(write_changed(laptop.path)) == {"capture"}  # the other one has no folder


def test_a_large_capture_is_written_only_when_asked(laptop, written):  # noqa: F811
    laptop.sql("UPDATE capture_folder_writes SET duration_s = 51")
    laptop.sql("UPDATE trials SET name = 'Ikkyo'")
    state = write_changed(laptop.path)["capture"]
    assert state["text"] == "Folder: changes not written yet (takes about 51 s, so it is done on closing)"
    assert write_changed(laptop.path, large=True)["capture"]["state"] == "current"
    assert not _full_state(laptop).large


def test_nothing_is_written_while_recording(laptop, written, monkeypatch):  # noqa: F811
    laptop.sql("UPDATE trials SET name = 'Ikkyo'")
    before = capture_db_id(written)
    lock = folder_writer.recording_lock(laptop.path)
    assert lock.acquire()
    assert write_changed(laptop.path, large=True)["capture"]["state"] == "pending"
    result = CliRunner().invoke(main, ["--session", str(laptop.path), "capture", "write-folder", "--capture", "1"])
    assert result.exit_code == 1 and "A take is being recorded" in result.output
    lock.release()

    # A take that starts during a write stops it.
    copy_tables = capture_db.copy_tables

    def slow(*args):
        lock.acquire()
        time.sleep(0.6)
        return copy_tables(*args)

    monkeypatch.setattr(capture_db, "copy_tables", slow)
    assert write_changed(laptop.path)["capture"]["state"] == "pending"
    lock.release()
    assert capture_db_id(written) == before and not (written / f"{FILE_NAME}.partial").exists()
    monkeypatch.undo()
    assert write_changed(laptop.path)["capture"]["state"] == "current"


def _program(host, code: str = "") -> subprocess.Popen:
    """The writer as a program; *code* runs in it first."""
    run = f"import sys, time; from posetrak.db import capture_db, folder_writer; {code}\nfolder_writer.main()"
    return subprocess.Popen([sys.executable, "-c", run, str(host.path), "--large"], stdout=subprocess.PIPE, text=True,
                            env={**os.environ, "PYTHONPATH": os.pathsep.join(p for p in sys.path if p)})


def test_two_programs_write_one_after_the_other(laptop, written):  # noqa: F811
    laptop.sql("UPDATE trials SET name = 'Ikkyo'")
    slow = "copy = capture_db.copy_tables; capture_db.copy_tables = lambda *a: (time.sleep(1), copy(*a))[1]; "
    note = "write = folder_writer.write_folder\ndef noted(*a):\n    print('wrote'); return write(*a)\n" \
           "folder_writer.write_folder = noted"
    programs = [_program(laptop, slow + "\n" + note) for _ in range(2)]
    outputs = [p.communicate(timeout=60)[0].splitlines() for p in programs]
    assert [p.returncode for p in programs] == [0, 0]
    assert all(json.loads(lines[-1])["capture"]["state"] == "current" for lines in outputs)
    assert sum(lines.count("wrote") for lines in outputs) == 1  # the second one found it done
    assert _names(written) == ["Ikkyo"]


def test_a_killed_writer_is_made_up_for(laptop, written):  # noqa: F811
    laptop.sql("UPDATE trials SET name = 'Ikkyo'")
    before = (written / FILE_NAME).read_bytes()
    program = _program(laptop, "import os; "
                               "capture_db.copy_tables = lambda *a: (print(os.getpid(), flush=True), time.sleep(60))")
    # Not program.kill(): in a virtual environment on Windows that is only the launcher of the interpreter.
    os.kill(int(program.stdout.readline()), signal.SIGTERM)
    program.communicate()
    assert (written / FILE_NAME).read_bytes() == before and (written / f"{FILE_NAME}.partial").exists()
    assert _state(laptop) == "pending"
    assert write_changed(laptop.path)["capture"]["state"] == "current"
    assert _names(written) == ["Ikkyo"] and not (written / f"{FILE_NAME}.partial").exists()


def test_a_writer_killed_after_the_swap_leaves_a_file_that_is_known(laptop, written, monkeypatch):  # noqa: F811
    laptop.sql("UPDATE trials SET name = 'Ikkyo'")
    monkeypatch.setattr(capture_json, "write", lambda *a: (_ for _ in ()).throw(KeyboardInterrupt))
    with pytest.raises(KeyboardInterrupt):
        write_changed(laptop.path)
    monkeypatch.undo()
    assert _names(written) == ["Ikkyo"] and _state(laptop) == "pending"
    assert write_changed(laptop.path)["capture"]["state"] == "current"


def test_a_full_disk_is_told_and_tried_again(laptop, written, monkeypatch):  # noqa: F811
    laptop.sql("UPDATE trials SET name = 'Ikkyo'")
    before = (written / FILE_NAME).read_bytes()
    monkeypatch.setattr(capture_db, "copy_tables", lambda *a: (_ for _ in ()).throw(
        sqlite3.OperationalError("database or disk is full")))
    write_changed(laptop.path)
    assert _full_state(laptop).text == "Folder could not be written: the disk is full"
    assert (written / FILE_NAME).read_bytes() == before
    monkeypatch.undo()
    assert write_changed(laptop.path)["capture"]["state"] == "current"


@pytest.mark.skipif(os.name != "nt", reason="only Windows refuses to replace an open file")
def test_an_open_old_file_is_tried_again(laptop, written):  # noqa: F811
    laptop.sql("UPDATE trials SET name = 'Ikkyo'")
    with (written / FILE_NAME).open("rb"):
        state = write_changed(laptop.path)["capture"]
        assert state["state"] == "failed" and "another program has a file of the folder open" in state["reason"]
    assert write_changed(laptop.path)["capture"]["state"] == "current"


def test_a_folder_copied_during_a_write_holds_a_whole_file(laptop, written, tmp_path):  # noqa: F811
    laptop.sql("UPDATE trials SET name = 'Ikkyo'")
    copies = []

    def copy_it() -> bool:
        copies.append(shutil.copytree(written, tmp_path / f"copy{len(copies)}"))
        return False

    conn = open_session(laptop.path)
    folder_writer.write_folder(conn, "capture", written, cancelled=copy_it)
    conn.close()
    assert copies and {tuple(_names(c)) for c in copies} == {("rigid",)}
    assert _names(written) == ["Ikkyo"]


def test_work_from_another_computer_is_not_replaced_and_not_imported(laptop, written, pc):  # noqa: F811
    moved = pc.path.parent / "capture-001"
    shutil.copytree(written, moved)
    pc.take(moved)
    assert _state(pc) == "pending"  # the PC's own copy comes next
    write_changed(pc.path)
    assert _state(pc) == "current"

    laptop.sql("UPDATE trials SET name = 'Laptop'")
    write_changed(laptop.path)
    shutil.copy2(written / FILE_NAME, moved / FILE_NAME)
    pc.sql("UPDATE captures SET notes = 'PC'")
    state = write_changed(pc.path, large=True)["capture"]
    assert state["state"] == "failed" and "work that is not in this session" in state["reason"]
    result = CliRunner().invoke(main, ["--session", str(pc.path), "capture", "write-folder", "--capture", "1"])
    assert result.exit_code == 1 and "capture import" in result.output
    assert _names(moved) == ["Laptop"] and pc.sql("SELECT name FROM trials") == [("rigid",)]

    pc.take(moved)
    assert write_changed(pc.path)["capture"]["state"] == "current"
    assert pc.sql("SELECT name FROM trials") == [("Laptop",)] and _names(moved) == ["Laptop"]


def test_a_folder_imported_from_elsewhere_is_not_written_to(laptop, written, pc, tmp_path):  # noqa: F811
    own, stick = pc.path.parent / "capture-001", tmp_path / "stick" / "capture-001"
    shutil.copytree(written, own)
    pc.take(own)
    write_changed(pc.path)
    laptop.sql("UPDATE trials SET name = 'Laptop'")
    write_changed(laptop.path)
    shutil.copytree(written, stick)
    before = capture_db_id(stick)
    pc.take(stick)
    assert write_changed(pc.path)["capture"]["state"] == "current"
    assert _names(own) == ["Laptop"] and capture_db_id(stick) == before


def test_a_capture_without_videos_is_found_by_its_noted_folder(laptop, tmp_path):  # noqa: F811
    laptop.sql("INSERT INTO captures (id, session_id, capture_number) VALUES ('take', 'session', 2)")
    (tmp_path / "capture-002").mkdir()
    conn = open_session(laptop.path)
    assert capture_db.take_charge(conn, "take", tmp_path / "capture-002")
    conn.commit()
    conn.close()
    assert write_changed(laptop.path)["take"]["state"] == "current"
    assert (tmp_path / "capture-002" / FILE_NAME).is_file()


def test_capture_show_tells_the_state(laptop, written):  # noqa: F811
    def show(*options):
        result = CliRunner().invoke(main, ["--session", str(laptop.path), *options, "capture", "show", "1"])
        assert result.exit_code == 0, result.output
        return result.output

    assert "Folder up to date" in show()
    laptop.sql("UPDATE trials SET name = 'Ikkyo'")
    assert "Folder: changes not written yet" in show()
    assert json.loads(show("--json"))["folder"]["state"] == "pending"


def _copy(host) -> Host:
    """A copy of a session file, beside it."""
    return Host(Path(shutil.copy(host.path, host.path.with_name("copy.db"))), empty=False)


def test_a_copied_session_file_writes_nothing_by_itself(laptop, written):  # noqa: F811
    copy, before = _copy(laptop), (written / FILE_NAME).read_bytes()
    assert copy.sql("SELECT file_id FROM capture_folder_writes") == [(capture_db_id(written),)]
    copy.sql("UPDATE trials SET name = 'Copy'")
    state = write_changed(copy.path, large=True)["capture"]
    assert (state["state"], state["keeper"]) == ("unkept", laptop.path.resolve().as_posix())
    assert state["text"] == f"Folder is kept up to date by another session file: {state['keeper']}"
    assert (written / FILE_NAME).read_bytes() == before

    laptop.sql("UPDATE trials SET name = 'Ikkyo'")  # the original goes on
    assert write_changed(laptop.path)["capture"]["state"] == "current" and _names(written) == ["Ikkyo"]
    # Asked for in the copy, it still does not replace what the original has written since.
    state = write_changed(copy.path, capture_id="capture", large=True, take=True)["capture"]
    assert state["state"] == "failed" and "work that is not in this session" in state["reason"]
    assert _names(written) == ["Ikkyo"]


@pytest.mark.parametrize("changed", [True, False])
def test_a_person_can_have_a_copy_keep_the_folder(laptop, written, changed):  # noqa: F811
    copy, before = _copy(laptop), capture_db_id(written)
    if changed:
        copy.sql("UPDATE trials SET name = 'Copy'")
    result = CliRunner().invoke(main, ["--session", str(copy.path), "capture", "write-folder", "--capture", "1"])
    assert result.exit_code == 0 and f"{laptop.path.resolve().as_posix()} no longer writes there" in result.output
    assert _state(copy) == "current" and capture_db_id(written) != before
    laptop.sql("UPDATE trials SET name = 'Laptop'")
    assert "work that is not in this session" in write_changed(laptop.path, large=True)["capture"]["reason"]
    assert _names(written) == ["Copy" if changed else "rigid"]


@pytest.mark.parametrize("how", ["earlier version", "moved", "another computer"])
def test_a_session_that_is_not_known_to_keep_the_folder_does_not(laptop, written, how):  # noqa: F811
    host, keeper = laptop, ""
    if how == "earlier version":
        laptop.sql("DELETE FROM capture_folder_writes")
    elif how == "moved":
        host = Host(laptop.path.rename(laptop.path.with_name("moved.db")), empty=False)
    else:
        laptop.sql("UPDATE capture_folder_writes SET kept_on = 'studio'")
        keeper = f"{laptop.path.resolve().as_posix()} on studio"
    host.sql("UPDATE trials SET name = 'Ikkyo'")
    state = write_changed(host.path, large=True)["capture"]
    assert (state["state"], state["keeper"]) == ("unkept", keeper) and _names(written) == ["rigid"]
    shown = CliRunner().invoke(main, ["--session", str(host.path), "capture", "show", "1"]).output
    assert ("by another session file" if keeper else "Folder is not kept up to date by this session") in shown


def test_a_file_of_an_unknown_session_is_not_replaced(laptop, written):  # noqa: F811
    laptop.sql("DELETE FROM capture_folder_writes")
    state = write_changed(laptop.path, capture_id="capture", take=True)["capture"]
    assert state["state"] == "failed" and _names(written) == ["rigid"]
    laptop.take(written)
    assert write_changed(laptop.path)["capture"]["state"] == "current"
