# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""Capture plans in the daemon: chosen for the next capture only, topic presses, capture.json and import."""

from __future__ import annotations

import asyncio
import json
import sqlite3

import pytest

from posetrak.db import capture_json, capture_plans
from posetrak.db.capture_control import list_bookmarks
from posetrak.db.db import open_registry
from tests.capture.test_bookmarks import ctl  # noqa: F401
from tests.capture.test_capture_json import _import, _workstation, rig  # noqa: F401

PAIRS = """\
name: Aikido pairs
kind: shot_list
topics:
  - {id: katate-dori, label: Katate-dori release, hint: 4 per side}
  - {id: kote-gaeshi, label: Kote-gaeshi}
"""


def _shipped(name: str) -> str:
    return next(p["id"] for p in capture_plans.shipped_plans() if p["name"] == name)


def test_the_next_capture_s_plan_holds_for_one_capture_and_defaults_to_none(ctl) -> None:  # noqa: F811
    beacon = _shipped("Wand extrinsics (beacon)")
    events = []
    ctl.bus.publish = lambda kind, **data: events.append((kind, data))  # type: ignore[method-assign]

    async def go():
        await ctl.connect()
        snap = ctl.snapshot()
        assert snap["next_plan_id"] is None
        assert {p["name"] for p in snap["plans"]} >= {"Person calibration", "Wand extrinsics (beacon)"}
        with pytest.raises(KeyError):
            ctl.set_next_plan("0" * 64)
        ctl.set_next_plan(beacon)
        assert ctl.snapshot()["next_plan_id"] == beacon
        assert (await ctl.arm()).ready
        await ctl.start_capture("wand")
        first = ctl.capture_id
        assert ctl.capture_info()["plan_id"] == beacon
        assert ctl.next_plan_id is None  # the next capture is back to no plan
        origin = ctl.add_bookmark(topic_id="floor-origin")
        again = ctl.add_bookmark(topic_id="floor-origin")
        plain = ctl.add_bookmark()
        with pytest.raises(KeyError):
            ctl.add_bookmark(topic_id="timing-hold")  # the lit T-wand's topic, not this plan's
        await ctl.stop_capture()
        assert (await ctl.arm()).ready
        await ctl.start_capture("next take")
        assert ctl.capture_info()["plan_id"] is None
        with pytest.raises(KeyError):
            ctl.add_bookmark(topic_id="floor-origin")
        await ctl.stop_capture()
        return first, origin, again, plain

    first, origin, again, plain = asyncio.run(go())
    assert (origin["plan_id"], origin["topic_id"], origin["note"]) == (beacon, "floor-origin", None)
    assert again["topic_id"] == "floor-origin" and again["id"] != origin["id"]  # pressed again, any number of times
    assert (plain["plan_id"], plain["topic_id"]) == (None, None)
    assert capture_plans.topics_done(ctl._session, first) == {"floor-origin"}
    assert capture_plans.topics_done(ctl._session, ctl.capture_id) == set()
    assert [d["plan_id"] for k, d in events if k == "next_plan"] == [beacon, None]
    assert capture_plans.get_plan(ctl._session, beacon)["name"] == "Wand extrinsics (beacon)"  # copied into the session


def _plan_take(rig, pid: str) -> list[dict]:
    rig.ctl.set_next_plan(pid)

    async def go():
        await rig.ctl.connect()
        assert (await rig.ctl.arm()).ready
        await rig.ctl.start_capture("Pair grips")
        marks = [rig.ctl.add_bookmark(topic_id="katate-dori"), rig.ctl.add_bookmark()]
        await rig.ctl.stop_capture()
        await rig.ctl._offloader.wait()
        return marks

    return asyncio.run(go())


def test_a_capture_s_plan_travels_in_capture_json_and_is_imported(rig, tmp_path) -> None:  # noqa: F811
    registry = open_registry(rig.registry_path)
    (tmp_path / "pairs.yaml").write_text(PAIRS, encoding="utf-8")
    pid = capture_plans.import_plan_file(registry, tmp_path / "pairs.yaml")
    registry.commit()
    registry.close()
    assert pid in {p["id"] for p in rig.ctl.plans()}  # the daemon offers the registry's plans
    marks = _plan_take(rig, pid)
    folder = rig.videos / "capture-001"
    doc = json.loads((folder / capture_json.FILE_NAME).read_text(encoding="utf-8"))
    assert doc["capture"]["plan_id"] == pid
    assert [(p["id"], p["name"], [t["id"] for t in p["topics"]]) for p in doc["plans"]] == [
        (pid, "Aikido pairs", ["katate-dori", "kote-gaeshi"])]
    assert [(b["plan_id"], b["topic_id"]) for b in doc["bookmarks"]] == [(pid, "katate-dori"), (None, None)]

    session_path, registry_path = _workstation(tmp_path)
    result = _import(session_path, registry_path, folder)
    assert result.exit_code == 0, result.output
    assert f"plan: Aikido pairs ({pid[:12]})" in result.output
    ws = sqlite3.connect(session_path)
    capture_id = rig.ctl.capture_id
    assert capture_plans.capture_plan(ws, capture_id)["topics"][0]["hint"] == "4 per side"
    assert [(b["id"], b["plan_id"], b["topic_id"]) for b in list_bookmarks(ws, capture_id)] == [
        (marks[0]["id"], pid, "katate-dori"), (marks[1]["id"], None, None)]
    assert capture_plans.topics_done(ws, capture_id) == {"katate-dori"}
    ws_registry = sqlite3.connect(registry_path)
    assert capture_plans.get_plan(ws_registry, pid) is None  # the registry gets plans only on request
    ws_registry.close()

    # A plan chosen on the workstation is kept by a re-import.
    person = next(p for p in capture_plans.shipped_plans() if p["name"] == "Person calibration")
    with ws:
        capture_plans.set_capture_plan(ws, capture_id, person)
    again = _import(session_path, registry_path, folder, "--to-registry")
    assert again.exit_code == 0, again.output
    assert "plan: Person calibration" in again.output
    assert capture_plans.capture_plan(ws, capture_id)["id"] == person["id"]
    ws.close()
    ws_registry = sqlite3.connect(registry_path)
    assert capture_plans.get_plan(ws_registry, pid)["name"] == "Aikido pairs"
    ws_registry.close()


def test_a_capture_without_a_plan_imports_as_none(rig, tmp_path) -> None:  # noqa: F811
    async def go():
        await rig.ctl.connect()
        assert (await rig.ctl.arm()).ready
        await rig.ctl.start_capture("plain")
        await rig.ctl.stop_capture()
        await rig.ctl._offloader.wait()

    asyncio.run(go())
    folder = rig.videos / "capture-001"
    doc = json.loads((folder / capture_json.FILE_NAME).read_text(encoding="utf-8"))
    assert doc["capture"]["plan_id"] is None and doc["plans"] == []
    session_path, registry_path = _workstation(tmp_path)
    result = _import(session_path, registry_path, folder)
    assert result.exit_code == 0 and "plan: none" in result.output
