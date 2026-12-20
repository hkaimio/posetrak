# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""Bookmarks: made while recording, stamped on the daemon's clock, mirrored to capture.json and merged on import."""

from __future__ import annotations

import asyncio
import datetime
import json
import sqlite3
from pathlib import Path

import pytest

from pipeline.capture.service import CameraSlot, CaptureController, CaptureStateError
from posetrak.db import capture_json
from posetrak.db.capture_control import list_bookmarks
from posetrak.db.db import create_mocap_session, create_session
from tests.capture.scripted_driver import ScriptedDriver
from tests.capture.test_capture_json import _import, _laptop_capture, _workstation, rig  # noqa: F401

T0 = datetime.datetime(2026, 12, 20, 10, 0, 0, tzinfo=datetime.timezone.utc)


class Clock:
    """The daemon's clock, moved by the test."""

    def __init__(self) -> None:
        self.now = T0

    def __call__(self) -> str:
        return self.now.isoformat(timespec="milliseconds")

    def at(self, seconds: float) -> None:
        self.now = T0 + datetime.timedelta(seconds=seconds)


def at(seconds: float) -> str:
    return (T0 + datetime.timedelta(seconds=seconds)).isoformat(timespec="milliseconds")


@pytest.fixture
def ctl(tmp_path: Path):
    session = create_session(tmp_path / "s.db")
    sid = create_mocap_session(session, location="test")
    clock = Clock()
    drivers = [ScriptedDriver("cam0")]
    controller = CaptureController([CameraSlot("cam0", "inst-cam0", drivers[0])], session, sid, clock=clock)
    controller.test_clock = clock
    yield controller
    session.close()


def test_a_bookmark_is_stamped_on_the_daemon_clock_while_recording(ctl) -> None:
    clock = ctl.test_clock

    async def go():
        await ctl.connect()
        with pytest.raises(CaptureStateError, match="while recording"):
            ctl.add_bookmark()
        assert (await ctl.arm()).ready
        await ctl.start_capture("take")
        assert ctl.capture_info()["started_utc"] == at(0)  # the web client shows bookmark times from it
        clock.at(5)
        now = ctl.add_bookmark(created_by="web:phone")
        queued = ctl.add_bookmark(pressed_ago_ms=1500, note="grip")
        with pytest.raises(CaptureStateError):
            ctl.add_bookmark(pressed_ago_ms=6000)  # before the capture started
        clock.at(10)
        await ctl.stop_capture()
        clock.at(12)
        late = ctl.add_bookmark(pressed_ago_ms=3000)  # queued while recording, arrived after the stop
        with pytest.raises(CaptureStateError):
            ctl.add_bookmark(pressed_ago_ms=1000)  # pressed after the stop
        return now, queued, late

    now, queued, late = asyncio.run(go())
    assert (now["pressed_utc"], now["pressed_ago_ms"], now["created_by"], now["source"]) == (at(5), 0, "web:phone", "daemon")
    assert (queued["pressed_utc"], queued["pressed_ago_ms"], queued["note"]) == (at(3.5), 1500, "grip")
    assert late["pressed_utc"] == at(9)
    assert [b["id"] for b in ctl.bookmarks()] == [queued["id"], now["id"], late["id"]]
    assert [b["id"] for b in ctl.snapshot()["bookmarks"]] == [queued["id"], now["id"], late["id"]]


def test_a_note_is_added_and_an_undo_is_kept_as_a_tombstone(ctl) -> None:
    async def go():
        await ctl.connect()
        assert (await ctl.arm()).ready
        await ctl.start_capture()
        return ctl.add_bookmark()

    mark = asyncio.run(go())
    ctl.test_clock.at(20)
    assert ctl.update_bookmark(mark["id"], note="clap")["note"] == "clap"
    undone = ctl.update_bookmark(mark["id"], delete=True)
    assert (undone["deleted"], undone["note"], undone["updated_at"]) == (1, "clap", at(20))
    assert ctl.update_bookmark(mark["id"], note="")["deleted"] == 1 and ctl.bookmarks()[0]["note"] is None
    with pytest.raises(KeyError):
        ctl.update_bookmark("no-such-bookmark", note="x")


def _bookmark_take(rig, clock: Clock) -> list[dict]:
    """A take of the offload rig with three bookmarks, the second one undone."""
    rig.ctl._clock = clock

    async def go():
        await rig.ctl.connect()
        assert (await rig.ctl.arm()).ready
        await rig.ctl.start_capture("Pair grips", notes="kote-gaeshi")
        marks = []
        for t in (2, 4, 6):
            clock.at(t)
            marks.append(rig.ctl.add_bookmark())
        rig.ctl.update_bookmark(marks[1]["id"], delete=True)
        clock.at(8)
        await rig.ctl.stop_capture()
        await rig.ctl._offloader.wait()
        return marks

    return asyncio.run(go())


def test_bookmarks_are_mirrored_to_capture_json(rig) -> None:  # noqa: F811
    marks = _bookmark_take(rig, Clock())
    doc = json.loads((rig.videos / "capture-001" / capture_json.FILE_NAME).read_text(encoding="utf-8"))
    assert [(b["id"], b["pressed_utc"], b["deleted"]) for b in doc["bookmarks"]] == [
        (marks[0]["id"], at(2), 0), (marks[1]["id"], at(4), 1), (marks[2]["id"], at(6), 0)]
    assert "capture_id" not in doc["bookmarks"][0]


def test_import_merges_bookmarks_by_id_with_tombstones(rig, tmp_path) -> None:  # noqa: F811
    clock = Clock()
    marks = _bookmark_take(rig, clock)
    folder = rig.videos / "capture-001"
    session_path, registry_path = _workstation(tmp_path)
    first = _import(session_path, registry_path, folder)
    assert first.exit_code == 0, first.output
    assert "3 bookmarks added" in first.output
    ws = sqlite3.connect(session_path)
    capture_id = rig.ctl.capture_id
    assert [(b["id"], b["deleted"]) for b in list_bookmarks(ws, capture_id)] == [
        (marks[0]["id"], 0), (marks[1]["id"], 1), (marks[2]["id"], 0)]

    # On the workstation: a note on the first, the third undone.
    with ws:
        ws.execute("UPDATE capture_bookmarks SET note = 'workstation note' WHERE id = ?", (marks[0]["id"],))
        ws.execute("UPDATE capture_bookmarks SET deleted = 1 WHERE id = ?", (marks[2]["id"],))
    # On the laptop afterwards: notes on all three; a press arriving late adds a fourth.
    clock.at(9)
    for m in marks:
        rig.ctl.update_bookmark(m["id"], note="laptop note")
    clock.at(10)
    late = rig.ctl.add_bookmark(pressed_ago_ms=3000)

    again = _import(session_path, registry_path, folder)
    assert again.exit_code == 0, again.output
    assert "1 bookmarks added, 2 bookmarks updated" in again.output
    rows = {b["id"]: (b["note"], b["deleted"]) for b in list_bookmarks(ws, capture_id)}
    assert rows == {
        marks[0]["id"]: ("workstation note", 0),  # a note fills only an empty note
        marks[1]["id"]: ("laptop note", 1),  # undone stays undone
        marks[2]["id"]: ("laptop note", 1),  # undone on the workstation does not come back
        late["id"]: (None, 0),
    }
    assert _import(session_path, registry_path, folder).exit_code == 0
    assert len(list_bookmarks(ws, capture_id)) == 4
    ws.close()
