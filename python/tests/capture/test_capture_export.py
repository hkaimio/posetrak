# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""The daemon keeps ``capture.json`` up to date, and writes ``capture.db`` only when a person asks on the phone."""

from __future__ import annotations

import asyncio
import shutil
import sqlite3
import threading
from contextlib import closing
from pathlib import Path

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from pipeline.capture import service  # noqa: E402
from pipeline.capture.api import create_app  # noqa: E402
from posetrak.db import capture_json  # noqa: E402
from posetrak.db.capture_db import FILE_NAME  # noqa: E402
from posetrak.db.folder_writer import export_capture  # noqa: E402
from tests.capture.test_capture_db_move import _import, _path  # noqa: E402
from tests.capture.test_capture_json import _workstation, rig  # noqa: E402,F401

TOKEN = "s3cret-token"
B = {"Authorization": f"Bearer {TOKEN}", "X-Client-Id": "phone-b"}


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


async def _finished_take(rig) -> None:  # noqa: F811
    await rig.take()
    await rig.ctl._offloader.wait()
    await rig.ctl.close()


def test_a_take_writes_capture_json_and_no_capture_db(rig) -> None:  # noqa: F811
    folder = rig.videos / "capture-001"
    rig.ctl._offloader.auto = False

    async def go():
        await rig.ctl.connect()
        assert (await rig.ctl.arm()).ready
        await rig.ctl.start_capture("Walk")
        assert capture_json.read(folder)["capture"]["label"] == "Walk"
        with pytest.raises(service.CaptureStateError, match="when the recording has ended"):
            await rig.ctl.export_capture(rig.ctl.capture_id)
        await rig.ctl.stop_capture()
        rig.ctl.offload_now()
        await rig.ctl._offloader.wait()
        assert sum(map(len, capture_json.read(folder)["videos"].values())) == 2
        await rig.ctl.close()

    asyncio.run(go())
    assert not list(rig.videos.rglob(f"{FILE_NAME}*"))
    assert not [p.name for p in _path(rig.session).parent.iterdir() if p.name.endswith((".recording", ".folder-writer"))]


def test_export_over_http(rig, monkeypatch) -> None:  # noqa: F811
    asyncio.run(_finished_take(rig))
    capture, session, file = rig.ctl.capture_id, _path(rig.session), rig.videos / "capture-001" / FILE_NAME
    rig.session.close()
    with TestClient(_daemon(rig, session)) as client:
        def view():
            return client.get(f"/api/captures/{capture}", headers=B).json()["export"]

        def export(key=capture, headers=B):
            return client.post(f"/api/captures/{key}/export", headers=headers)

        assert (view()["text"], view()["running"]) == ("Not exported yet", False)
        assert export(headers={}).status_code == 401 and export("unknown").status_code == 404
        assert export().status_code == 200  # without the lease
        assert view()["text"].startswith("Last exported ") and view()["running"] is False
        assert _rows(file, "SELECT COUNT(*) FROM capture_videos") == [(2,)]

        # One at a time; everyone sees that it runs.
        entered, release = threading.Event(), threading.Event()
        monkeypatch.setattr(service, "export_capture", lambda *a: (entered.set(), release.wait(30), "")[2])
        first = threading.Thread(target=export)
        first.start()
        assert entered.wait(30) and view()["running"] is True
        assert "already" in export().json()["detail"]["error"]
        release.set()
        first.join()
        monkeypatch.undo()

        file.write_bytes(b"other")
        answer = export()
        assert answer.status_code == 409 and "work that is not in this session" in answer.json()["detail"]["error"]
        assert "work that is not in this session" in view()["problem"] and file.read_bytes() == b"other"


def test_capture_json_beside_work_from_elsewhere_stays(rig) -> None:  # noqa: F811
    asyncio.run(_finished_take(rig))
    capture, session, folder = rig.ctl.capture_id, _path(rig.session), rig.videos / "capture-001"
    rig.session.close()
    with TestClient(_daemon(rig, session)) as client:
        control = client.app.state.controller
        client.portal.call(control.set_capture_info, "Named", "", capture)
        assert capture_json.read(folder)["capture"]["label"] == "Named"
        (folder / FILE_NAME).write_bytes(b"other")
        client.portal.call(control.set_capture_info, "Again", "", capture)
        assert capture_json.read(folder)["capture"]["label"] == "Named"


@pytest.mark.parametrize("left", ["nothing", "lock files", "an older export"])
def test_folders_of_earlier_versions_are_imported(rig, tmp_path, left) -> None:  # noqa: F811
    """Also a video and a name that came after the export."""
    folder, session = rig.videos / "capture-001", _path(rig.session)

    async def go():
        await rig.take()
        await rig.ctl._offloader.wait()
        if left == "an older export":
            with rig.session:  # the second camera's video came later
                late = rig.session.execute("SELECT * FROM capture_videos ORDER BY id DESC LIMIT 1").fetchone()
                rig.session.execute("DELETE FROM capture_videos WHERE id = ?", (late[0],))
            assert await asyncio.to_thread(export_capture, session, rig.registry_path, rig.ctl.capture_id) == ""
            with rig.session:
                rig.session.execute(f"INSERT INTO capture_videos VALUES ({', '.join('?' * len(late))})", tuple(late))
        rig.ctl.set_capture_info("Late", "later")
        await rig.ctl.close()

    asyncio.run(go())
    if left == "lock files":
        for name in ("session.db.recording", "session.db.folder-writer", f"{FILE_NAME}.partial"):
            (folder / name).write_bytes(b"")
    assert (folder / FILE_NAME).is_file() == (left == "an older export")
    moved = tmp_path / "usb" / "capture-001"
    shutil.copytree(folder, moved)
    pc, registry = _workstation(tmp_path)
    result = _import(pc, registry, moved)
    assert result.exit_code == 0, result.output
    assert _rows(pc, "SELECT label, notes FROM captures") == [("Late", "later")]
    assert _rows(pc, "SELECT COUNT(*) FROM capture_videos") == [(2,)]
    assert export_capture(pc, registry, rig.ctl.capture_id) == ""  # nothing of it is missing here
