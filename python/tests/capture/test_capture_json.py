# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""capture.json: written by the daemon into the capture folder."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from posetrak.db import capture_json
from posetrak.db.capture_control import ControlCredential, set_control_credential
from posetrak.db.db import open_registry
from tests.capture.test_offload_flow import Rig


def run(coro):
    return asyncio.run(coro)


def _mp4(path: Path, frames: int = 6) -> bytes:
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (64, 48))
    for i in range(frames):
        out.write(np.full((48, 64, 3), i * 30, np.uint8))
    out.release()
    return path.read_bytes()


@pytest.fixture
def rig(tmp_path: Path, monkeypatch) -> Rig:
    monkeypatch.setenv("POSETRAK_VERIFIED_FILES", str(tmp_path / "verified.db"))
    (tmp_path / "laptop").mkdir()
    rig = Rig(tmp_path / "laptop", monkeypatch)
    for i, d in enumerate(rig.drivers):
        d.recorded = {f"100GOPRO/GX01000{i}.MP4": _mp4(tmp_path / f"clip{i}.mp4", frames=6 + i)}
    registry = open_registry(rig.registry_path)
    set_control_credential(registry, ControlCredential(
        rig.ctl._cameras["cam0"].slot.camera_instance_id, "rig-wlan", "10.0.0.5", "gopro", "s3cret", "PEM"))
    registry.close()
    yield rig
    rig.session.close()


def _doc(rig: Rig) -> dict:
    return json.loads((rig.videos / "capture-001" / capture_json.FILE_NAME).read_text(encoding="utf-8"))


def test_the_daemon_writes_capture_json_at_start_and_on_every_change(rig: Rig) -> None:
    rig.ctl._offloader.auto = False

    async def go():
        await rig.ctl.connect()
        assert (await rig.ctl.arm()).ready
        await rig.ctl.start_capture("Walk", notes="two people")
        at_start = _doc(rig)
        rig.ctl.set_capture_info("Walk 2", "one person")
        renamed = _doc(rig)
        await rig.ctl.stop_capture()
        stopped = _doc(rig)
        rig.ctl.offload_now()
        await rig.ctl._offloader.wait()
        return at_start, renamed, stopped, _doc(rig)

    at_start, renamed, stopped, copied = run(go())
    assert at_start["schema"] == capture_json.SCHEMA_ID
    assert at_start["capture"] == {"id": rig.ctl.capture_id, "number": 1, "label": "Walk", "notes": "two people"}
    assert at_start["session"]["location"] == "test"
    assert {e["status"] for e in at_start["events"]} == {"ok"} and at_start["videos"] == {}
    assert (renamed["capture"]["label"], renamed["capture"]["notes"]) == ("Walk 2", "one person")
    assert all(e["stop_confirm_ts"] for e in stopped["events"])
    rows = {r["id"]: r["sha256"] for r in rig.session.execute("SELECT id, sha256 FROM capture_videos")}
    assert {label: [(v["file"], v["id"], v["sha256"]) for v in vs] for label, vs in copied["videos"].items()} == {
        f"cam{i}": [(f"100GOPRO/GX01000{i}.MP4", vid, rows[vid])]
        for i, vid in enumerate(r[0] for r in rig.session.execute("SELECT id FROM capture_videos ORDER BY source_path"))
    }
    cameras = copied["cameras"]
    assert sorted(c["label"] for c in cameras["camera_instances"]) == ["cam0", "cam1"]
    assert [m["id"] for m in cameras["camera_modes"]] == [rig.mode_id]
    assert [m["model_name"] for m in cameras["camera_models"]] == ["Hero13"]
    text = (rig.videos / "capture-001" / capture_json.FILE_NAME).read_text(encoding="utf-8")
    assert "s3cret" not in text and "rig-wlan" not in text
    assert not (rig.videos / "capture-001" / (capture_json.FILE_NAME + ".tmp")).exists()
