# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""The daemon writes ``capture.db`` by itself, never during a take, and says so to its clients."""

from __future__ import annotations

import asyncio
import shutil
import sqlite3
import time
from contextlib import closing
from pathlib import Path

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from pipeline.capture import folder_writes  # noqa: E402
from pipeline.capture.api import create_app  # noqa: E402
from posetrak.db.capture_db import FILE_NAME, capture_db_id  # noqa: E402
from posetrak.db.folder_writer import is_recording, write_changed  # noqa: E402
from tests.capture.test_capture_db_move import _import, _path  # noqa: E402
from tests.capture.test_capture_json import _workstation, rig  # noqa: E402,F401

TOKEN = "s3cret-token"
B = {"Authorization": f"Bearer {TOKEN}", "X-Client-Id": "phone-b"}


@pytest.fixture(autouse=True)
def _soon(monkeypatch):
    monkeypatch.setattr(folder_writes, "SETTLE_S", 0.1)


def _daemon(rig, session: Path):
    """The web application of a daemon started on an existing session file."""

    def factory():
        from pipeline.capture.service import CameraSlot, CaptureController
        from posetrak.db.db import open_session
        from tests.capture.scripted_driver import ScriptedDriver

        conn = open_session(session)
        return CaptureController([CameraSlot("cam0", "inst", ScriptedDriver("cam0"))], conn,
                                 conn.execute("SELECT id FROM mocap_sessions").fetchone()[0],
                                 offload_dir=rig.videos, registry_path=rig.registry_path)

    return create_app(factory, TOKEN)


def _rows(path: Path, sql: str) -> list:
    with closing(sqlite3.connect(path)) as conn:
        return conn.execute(sql).fetchall()


async def _until(condition, seconds=30.0):
    end = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < end, "waited too long"
        await asyncio.sleep(0.02)


def test_the_daemon_writes_after_stop_and_after_the_copies_but_not_during_the_take(rig) -> None:  # noqa: F811
    session = _path(rig.session)
    rig.ctl._offloader.auto = False
    file = rig.videos / "capture-001" / FILE_NAME

    def state():
        return rig.ctl.snapshot()["folders"].get(rig.ctl.capture_id, {}).get("state")

    async def go():
        await rig.ctl.connect()
        assert (await rig.ctl.arm()).ready
        await rig.ctl.start_capture("Walk")
        assert is_recording(session)
        assert not write_changed(session, large=True) or not file.exists()  # nor does another program
        rig.ctl.add_bookmark(note="good")
        await asyncio.sleep(1.0)
        assert not file.exists() and state() == "pending"
        assert (file.parent / "capture.json").is_file()

        await rig.ctl.stop_capture()
        assert not is_recording(session)
        await _until(lambda: state() == "current")
        stopped = capture_db_id(file.parent)
        assert _rows(file, "SELECT note FROM capture_bookmarks") == [("good",)]
        assert _rows(file, "SELECT COUNT(*) FROM capture_videos") == [(0,)]

        rig.ctl.offload_now()
        await rig.ctl._offloader.wait()
        await _until(lambda: state() == "current" and capture_db_id(file.parent) != stopped)
        assert _rows(file, "SELECT COUNT(*) FROM capture_videos") == [(2,)]
        rig.ctl.set_capture_info("Walk 2", "")
        await rig.ctl.close()  # writes what is left
        assert _rows(file, "SELECT label FROM captures") == [("Walk 2",)]

    asyncio.run(go())


def test_a_daemon_that_was_killed_is_made_up_for(rig) -> None:  # noqa: F811
    async def killed():
        await rig.take()
        await rig.ctl._offloader.wait()
        rig.ctl._folders._task.cancel()

    file = rig.videos / "capture-001" / FILE_NAME
    asyncio.run(killed())
    file.unlink(missing_ok=True)
    assert [s["state"] for s in write_changed(_path(rig.session)).values()] == ["current"]
    assert _rows(file, "SELECT COUNT(*) FROM capture_videos") == [(2,)]


def test_the_state_and_write_now_over_http(rig, monkeypatch) -> None:  # noqa: F811
    asyncio.run(rig.take())
    capture, session = rig.ctl.capture_id, _path(rig.session)
    rig.session.close()

    def folder(client, word):
        end = time.monotonic() + 30
        while (view := client.get("/api/state", headers=B).json()["folders"].get(capture, {})).get("state") != word:
            assert time.monotonic() < end, view
            time.sleep(0.05)
        return view

    with TestClient(_daemon(rig, session)) as client:
        view = folder(client, "current")  # made up for at the start
        assert view["text"].startswith("Folder up to date · ") and view["number"] == 1
        assert client.post(f"/api/folder/{capture}/write").status_code == 401
        assert client.post("/api/folder/unknown/write", headers=B).status_code == 409
        # Changed and found too large by the application; asked for on the phone, without the lease.
        with closing(sqlite3.connect(session)) as conn, conn:
            conn.execute("UPDATE capture_folder_writes SET duration_s = 51")
            conn.execute("UPDATE captures SET label = 'Named'")
        assert client.post(f"/api/folder/{capture}/write", headers=B).status_code == 200
        folder(client, "pending"), folder(client, "current")
        assert _rows(rig.videos / "capture-001" / FILE_NAME, "SELECT label FROM captures") == [("Named",)]
        # A file from elsewhere stays, and the reason is told.
        (rig.videos / "capture-001" / FILE_NAME).write_bytes(b"other")
        client.post(f"/api/folder/{capture}/write", headers=B)
        assert "work that is not in this session" in folder(client, "failed")["text"]


async def _finished_take(rig) -> None:  # noqa: F811
    await rig.take()
    await rig.ctl._offloader.wait()
    await rig.ctl.close()


def test_a_copied_session_file_writes_nothing_until_a_person_asks(rig) -> None:  # noqa: F811
    asyncio.run(_finished_take(rig))
    capture, session, folder = rig.ctl.capture_id, _path(rig.session), rig.videos / "capture-001"
    rig.session.close()
    copy = session.with_name("copy.db")
    shutil.copy(session, copy)
    with closing(sqlite3.connect(copy)) as conn, conn:
        conn.execute("UPDATE captures SET label = 'Copy'")
    before = {p.name: p.read_bytes() for p in folder.iterdir() if p.is_file()}

    def view(client):
        return client.get("/api/state", headers=B).json()["folders"].get(capture, {})

    def until(client, word):
        end = time.monotonic() + 30
        while view(client).get("state") != word:
            assert time.monotonic() < end, view(client)
            time.sleep(0.05)

    app = _daemon(rig, copy)
    with TestClient(app) as client:
        until(client, "unkept")
        assert view(client)["keeper"] == session.resolve().as_posix()
        client.portal.call(app.state.controller._mirror, capture)  # as when a timing of the capture is finished
        time.sleep(1.0)
        assert view(client)["state"] == "unkept"
    assert {p.name: p.read_bytes() for p in folder.iterdir() if p.is_file()} == before  # nor when it stops
    with TestClient(_daemon(rig, copy)) as client:
        until(client, "unkept")
        assert client.post(f"/api/folder/{capture}/write", headers=B).status_code == 200
        until(client, "current")
    assert _rows(folder / FILE_NAME, "SELECT label FROM captures") == [("Copy",)]
    assert "work that is not in this session" in write_changed(session, large=True)[capture]["reason"]


def test_importing_a_folder_without_capture_db_keeps_it_up_to_date(rig, tmp_path) -> None:  # noqa: F811
    asyncio.run(_finished_take(rig))
    folder = tmp_path / "usb" / "capture-001"
    shutil.copytree(rig.videos / "capture-001", folder)
    (folder / FILE_NAME).unlink(missing_ok=True)
    pc, registry = _workstation(tmp_path)
    result = _import(pc, registry, folder)
    assert result.exit_code == 0, result.output
    assert [s["state"] for s in write_changed(pc).values()] == ["current"]
