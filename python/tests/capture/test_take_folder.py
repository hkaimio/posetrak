# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""A new take gets a folder of its own, also when other sessions copied to the same destination."""

from __future__ import annotations

import asyncio
import sqlite3
import threading
import time
from pathlib import Path

import pytest

from pipeline.capture import offload_manifest, service
from pipeline.capture.devices import LinkState
from pipeline.capture.service import CaptureController
from posetrak.db import capture_json
from posetrak.db.db import create_mocap_session, open_session
from posetrak.db.folder_writer import write_changed
from tests.capture.test_capture_db_move import _path
from tests.capture.test_offload_flow import Rig


@pytest.fixture
def make(tmp_path: Path, monkeypatch):
    """Make rigs with sessions of their own that copy to one destination."""
    rigs = []

    def build() -> Rig:
        sub = tmp_path / f"rig{len(rigs)}"
        sub.mkdir()
        rig = Rig(sub, monkeypatch)
        rig.videos = rig.ctl._offloader.destination = tmp_path / "videos"
        rigs.append(rig)
        return rig

    monkeypatch.setenv("POSETRAK_VERIFIED_FILES", str(tmp_path / "verified.db"))
    yield build
    for rig in rigs:
        rig.session.close()


def _daemon(rig: Rig, conn, session_id: str) -> CaptureController:
    """Another daemon with the cameras of a rig."""
    for i, d in enumerate(rig.drivers):
        d.recorded = {f"100GOPRO/GX02000{i}.MP4": f"later {i}".encode() * 100}
        d.push_status(link=LinkState.DOWN)  # so that connecting is a change, which is reported
    return CaptureController([c.slot for c in rig.ctl._cameras.values()], conn, session_id, planner=rig.ctl._planner,
                             offload_dir=rig.videos, registry_path=rig.registry_path, auto_offload=True)


async def _take(ctl: CaptureController) -> int:
    """Record and copy a take; its number."""
    await ctl.connect()
    assert (await ctl.arm()).ready
    await ctl.start_capture()
    await ctl.stop_capture()
    await ctl._offloader.wait()
    await ctl.close()
    return ctl.capture_info()["number"]


def _files(folder: Path) -> dict[str, bytes]:
    return {p.relative_to(folder).as_posix(): p.read_bytes() for p in folder.rglob("*") if p.is_file()}


def _owner(folder: Path) -> str:
    return capture_json.read(folder)["capture"]["id"]


def test_a_new_session_continues_after_the_folders_that_are_there(make) -> None:
    old, new = make(), make()
    assert asyncio.run(_take(old.ctl)) == 1
    before = _files(old.videos / "capture-001")
    for name in ("capture-007", "capture-x", "capture-012-copy", "notes"):
        (old.videos / name).mkdir()
    assert asyncio.run(_take(new.ctl)) == 8
    assert _files(old.videos / "capture-001") == before
    assert _owner(new.videos / "capture-008") == new.ctl.capture_id
    assert len(list((new.videos / "capture-008").rglob("*.MP4"))) == 2
    assert new.ctl.snapshot()["offload"]["incomplete"] == []


def test_a_copied_session_and_a_second_mocap_session_get_folders_of_their_own(make) -> None:
    rig = make()
    assert asyncio.run(_take(rig.ctl)) == 1
    copy = _path(rig.session).with_name("copy.db")
    with sqlite3.connect(copy) as conn:
        rig.session.backup(conn)
    conn.close()
    session_id = rig.session.execute("SELECT id FROM mocap_sessions").fetchone()[0]
    assert asyncio.run(_take(_daemon(rig, rig.session, session_id))) == 2
    before = _files(rig.videos / "capture-002")

    conn = open_session(copy)
    assert asyncio.run(_take(_daemon(rig, conn, session_id))) == 3
    conn.close()
    second = create_mocap_session(rig.session, location="second")
    assert asyncio.run(_take(_daemon(rig, rig.session, second))) == 4
    assert _files(rig.videos / "capture-002") == before


@pytest.mark.parametrize("how", ["fails", "does not answer"])
@pytest.mark.parametrize("old_folder", ["with capture.json", "videos only"])
def test_a_destination_that_comes_back_with_the_folder_is_not_mixed(make, monkeypatch, how, old_folder) -> None:
    old, new = make(), make()
    asyncio.run(_take(old.ctl))
    folder, away = old.videos / "capture-001", old.videos / "away"
    if old_folder == "videos only":
        (folder / capture_json.FILE_NAME).unlink()
        (folder / "capture.db").unlink()
    before = _files(folder)
    release = threading.Event()

    def unreadable(destination):
        if how == "does not answer":
            release.wait(30)
        raise OSError("the drive is not there")

    monkeypatch.setattr(offload_manifest, "highest_number", unreadable)
    monkeypatch.setattr(service, "SCAN_TIMEOUT_S", 0.2)

    async def go():
        await new.ctl.connect()
        assert (await new.ctl.arm()).ready
        started = time.monotonic()
        await new.ctl.start_capture()
        assert time.monotonic() - started < 5
        release.set()
        assert new.ctl.capture_info()["number"] == 1
        await new.ctl.stop_capture()
        await new.ctl._offloader.wait()
        [alert] = [a for a in new.ctl.alerts if a.kind == "offload_failed"]
        assert "capture-001 holds another capture. The videos are still on the cameras" in alert.message
        assert new.videos_in_session() == [] and new.ctl.snapshot()["offload"]["incomplete"] == []
        state = (await asyncio.to_thread(write_changed, _path(new.session), large=True))[new.ctl.capture_id]
        assert state["state"] == "failed" and "holds another capture" in state["reason"]
        assert _files(folder) == before

        folder.rename(away)
        new.ctl.offload_now()
        await new.ctl._offloader.wait()
        await new.ctl.close()

    asyncio.run(go())
    assert len(new.videos_in_session()) == 2 and _owner(folder) == new.ctl.capture_id and _files(away) == before


def test_a_copy_that_goes_on_later_uses_the_captures_own_folder(make) -> None:
    rig = make()
    asyncio.run(_take(rig.ctl))
    (rig.videos / "capture-009").mkdir()
    with rig.session:
        rig.session.execute("DELETE FROM capture_videos WHERE source_path LIKE '%0.MP4'")
    session_id = rig.session.execute("SELECT id FROM mocap_sessions").fetchone()[0]
    ctl = _daemon(rig, rig.session, session_id)

    async def go():
        await ctl.connect()
        await ctl.resume_offload(rig.ctl.capture_id)
        await ctl._offloader.wait()
        await ctl.close()

    asyncio.run(go())
    assert len(rig.videos_in_session()) == 2
    assert sorted(p.name for p in rig.videos.iterdir()) == ["capture-001", "capture-009"]
