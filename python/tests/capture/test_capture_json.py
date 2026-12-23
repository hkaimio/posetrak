# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""capture.json: written by the daemon into the capture folder, read by ``capture import``."""

from __future__ import annotations

import asyncio
import json
import shutil
import sqlite3
from pathlib import Path

import cv2
import numpy as np
import pytest
from click.testing import CliRunner

from posetrak.cli.main import main
from posetrak.db import capture_json
from posetrak.db.capture_control import ControlCredential, set_control_credential
from posetrak.db.db import create_mocap_session, create_registry, create_session, open_registry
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
    assert at_start["capture"] == {"id": rig.ctl.capture_id, "number": 1, "label": "Walk", "notes": "two people",
                                   "plan_id": None}
    assert at_start["session"]["location"] == "test"
    assert {e["status"] for e in at_start["events"]} == {"ok"} and at_start["videos"] == {}
    assert {e["notes"] for e in at_start["events"]} == {None}  # confirmed starts are not pending any more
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


def _laptop_capture(rig: Rig) -> Path:
    async def go():
        await rig.ctl.connect()
        assert (await rig.ctl.arm()).ready
        await rig.ctl.start_capture("Pair grips", notes="kote-gaeshi")
        await rig.ctl.stop_capture()
        await rig.ctl._offloader.wait()

    run(go())
    return rig.videos / "capture-001"


def _workstation(tmp_path: Path) -> tuple[Path, Path]:
    """A fresh session and a registry that knows none of the laptop's cameras."""
    root = tmp_path / "workstation"
    root.mkdir()
    create_registry(root / "registry.db").close()
    conn = create_session(root / "session.db")
    create_mocap_session(conn, location="studio")
    conn.close()
    return root / "session.db", root / "registry.db"


def _import(session: Path, registry: Path, folder: Path, *extra: str):
    return CliRunner().invoke(main, ["--session", str(session), "--registry", str(registry), "capture", "import",
                                     str(folder), *extra])


def test_a_capture_folder_moves_to_another_computer_with_its_ids_name_events_and_cameras(rig: Rig, tmp_path) -> None:
    folder = _laptop_capture(rig)
    session_path, registry_path = _workstation(tmp_path)

    result = _import(session_path, registry_path, folder)
    assert result.exit_code == 0, result.output
    ws = sqlite3.connect(session_path)
    laptop = sqlite3.connect(rig.session.execute("PRAGMA database_list").fetchone()[2])
    assert ws.execute("SELECT id, capture_number, label, notes FROM captures").fetchall() == \
        laptop.execute("SELECT id, capture_number, label, notes FROM captures").fetchall()
    assert ws.execute("SELECT id, sha256 FROM capture_videos ORDER BY id").fetchall() == \
        laptop.execute("SELECT id, sha256 FROM capture_videos ORDER BY id").fetchall()
    events = "SELECT camera_instance_id, start_cmd_ts, stop_confirm_ts, status FROM capture_events ORDER BY 1"
    assert ws.execute(events).fetchall() == laptop.execute(events).fetchall()
    assert sorted(r[0] for r in ws.execute("SELECT label FROM camera_instances")) == ["cam0", "cam1"]
    assert ws.execute("SELECT DISTINCT camera_mode_id FROM capture_videos").fetchall() == [(rig.mode_id,)]
    reg = sqlite3.connect(registry_path)
    assert reg.execute("SELECT COUNT(*) FROM camera_instances").fetchone() == (0,)  # not without --to-registry
    reg.close()

    again = _import(session_path, registry_path, folder)
    assert again.exit_code == 0, again.output
    assert "Already in the session; 0 videos, 0 camera events and 0 bookmarks added" in again.output
    assert ws.execute("SELECT COUNT(*) FROM captures").fetchone() == (1,)
    assert ws.execute("SELECT COUNT(*) FROM capture_videos").fetchone() == (2,)
    ws.close()
    laptop.close()


def test_cameras_go_to_the_registry_only_when_asked(rig: Rig, tmp_path) -> None:
    folder = _laptop_capture(rig)
    session_path, registry_path = _workstation(tmp_path)
    result = _import(session_path, registry_path, folder, "--to-registry")
    assert result.exit_code == 0, result.output
    reg = sqlite3.connect(registry_path)
    assert sorted(r[0] for r in reg.execute("SELECT label FROM camera_instances")) == ["cam0", "cam1"]
    assert reg.execute("SELECT id FROM camera_modes").fetchall() == [(rig.mode_id,)]
    assert reg.execute("SELECT COUNT(*) FROM control_credentials").fetchone() == (0,)
    reg.close()


def test_import_warns_of_a_camera_the_registry_has_under_another_id(rig: Rig, tmp_path) -> None:
    folder = _laptop_capture(rig)
    session_path, registry_path = _workstation(tmp_path)
    reg = sqlite3.connect(registry_path)
    reg.execute("INSERT INTO camera_models (id, model_name) VALUES ('other', 'HERO 13')")
    reg.commit()
    reg.close()
    result = _import(session_path, registry_path, folder)
    assert result.exit_code == 0, result.output
    assert "WARNING: model Hero13" in result.output and "posetrak registry merge --model" in result.output


def test_a_name_given_on_the_workstation_is_kept_on_reimport(rig: Rig, tmp_path) -> None:
    folder = _laptop_capture(rig)
    session_path, registry_path = _workstation(tmp_path)
    assert _import(session_path, registry_path, folder).exit_code == 0
    with sqlite3.connect(session_path) as ws:
        ws.execute("UPDATE captures SET label = 'Renamed here', notes = ''")
    assert _import(session_path, registry_path, folder).exit_code == 0
    ws = sqlite3.connect(session_path)
    assert ws.execute("SELECT label, notes FROM captures").fetchone() == ("Renamed here", "kote-gaeshi")
    ws.close()


def test_a_video_that_differs_from_capture_json_is_refused(rig: Rig, tmp_path) -> None:
    folder = _laptop_capture(rig)
    doc = json.loads((folder / capture_json.FILE_NAME).read_text(encoding="utf-8"))
    doc["videos"]["cam0"][0]["sha256"] = "0" * 64
    capture_json.write(folder, doc)
    session_path, registry_path = _workstation(tmp_path)
    result = _import(session_path, registry_path, folder)
    assert result.exit_code != 0 and "capture.json says 0000" in result.output


def test_a_folder_without_capture_json_imports_as_before(rig: Rig, tmp_path) -> None:
    folder = _laptop_capture(rig)
    (folder / capture_json.FILE_NAME).unlink()
    session_path, registry_path = _workstation(tmp_path)
    result = _import(session_path, registry_path, folder)
    assert result.exit_code != 0 and "is in neither the session nor the registry" in result.output


def test_a_camera_whose_model_the_registry_already_has_comes_with_it(rig: Rig, tmp_path) -> None:
    folder = _laptop_capture(rig)
    session_path, registry_path = _workstation(tmp_path)
    doc = json.loads((folder / capture_json.FILE_NAME).read_text(encoding="utf-8"))
    reg = sqlite3.connect(registry_path)
    with reg:
        for model in doc["cameras"]["camera_models"]:
            reg.execute("INSERT INTO camera_models (id, manufacturer, model_name) VALUES (?, ?, ?)",
                        (model["id"], model["manufacturer"], model["model_name"]))
    reg.close()
    result = _import(session_path, registry_path, folder)
    assert result.exit_code == 0, result.output
    assert "camera_models" not in result.output and "camera_instances" in result.output
    ws = sqlite3.connect(session_path)
    assert ws.execute("SELECT COUNT(*) FROM camera_models").fetchone() == (1,)
    assert ws.execute("PRAGMA foreign_key_check").fetchall() == []
    ws.close()


def test_a_folder_with_a_video_missing_imports_the_rest_and_takes_the_video_later(rig: Rig, tmp_path) -> None:
    folder = _laptop_capture(rig)
    video = next((folder / "cam1").rglob("*.MP4"))
    away = tmp_path / "left-behind.MP4"
    video.rename(away)
    session_path, registry_path = _workstation(tmp_path)

    result = _import(session_path, registry_path, folder)
    assert result.exit_code == 0, result.output
    assert f"WARNING: cam1: {video} is missing and is left out" in result.output
    assert "videos of 1 of 2 cameras; missing: cam1" in result.output
    ws = sqlite3.connect(session_path)
    assert ws.execute("SELECT COUNT(*) FROM capture_videos").fetchone() == (1,)

    away.rename(video)
    result = _import(session_path, registry_path, folder)
    assert result.exit_code == 0, result.output
    assert "1 videos" in result.output and "missing" not in result.output
    assert ws.execute("SELECT COUNT(*) FROM capture_videos").fetchone() == (2,)
    ws.close()


def test_a_camera_that_recorded_without_a_copied_video_is_named(rig: Rig, tmp_path) -> None:
    folder = _laptop_capture(rig)
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    del manifest["cameras"]["cam1"]
    (folder / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    session_path, registry_path = _workstation(tmp_path)
    result = _import(session_path, registry_path, folder)
    assert result.exit_code == 0, result.output
    assert "cam1: missing, recorded" in result.output and "no video of it was copied" in result.output
    assert "videos of 1 of 2 cameras; missing: cam1" in result.output


def _capture(session: Path, registry: Path, *args):
    return CliRunner().invoke(main, ["--session", str(session), "--registry", str(registry), "capture", *map(str, args)])


def _write_folder(rig: Rig) -> None:
    session = Path(rig.session.execute("PRAGMA database_list").fetchone()[2])
    result = _capture(session, rig.registry_path, "write-folder", "--capture", 1)
    assert result.exit_code == 0, result.output


def test_a_failed_copy_is_added_on_the_other_computer_and_survives_the_complete_folder(rig: Rig, tmp_path) -> None:
    rig.drivers[1].fail_download = "the card was ejected"
    folder = _laptop_capture(rig)
    [camera] = [c for c in rig.ctl.snapshot()["offload"]["videos"]["cameras"] if c["state"] != "video"]
    assert (camera["camera"], camera["state"]) == ("cam1", "copy_failed")
    laptop_path = Path(rig.session.execute("PRAGMA database_list").fetchone()[2])
    moved = tmp_path / "workstation" / "capture-001"
    session_path, registry_path = _workstation(tmp_path)
    _write_folder(rig)
    shutil.copytree(folder, moved)

    result = _import(session_path, registry_path, moved)
    assert result.exit_code == 0 and "videos of 1 of 2 cameras; missing: cam1" in result.output, result.output
    card = tmp_path / "card" / "GX010001.MP4"
    card.parent.mkdir()
    card.write_bytes(rig.drivers[1].recorded["100GOPRO/GX010001.MP4"])
    found = _capture(session_path, registry_path, "find-videos", "--capture", 1, card.parent)
    assert "yes cam1" in found.output, found.output
    added = _capture(session_path, registry_path, "add-video", "--capture", 1, "--camera", "cam1", "--file", card)
    assert added.exit_code == 0, added.output
    ws = sqlite3.connect(session_path)
    ids = ws.execute("SELECT id, source_path FROM capture_videos ORDER BY id").fetchall()
    assert len(ids) == 2

    # The laptop copies the video after all, and its complete folder is imported as well.
    rig.drivers[1].fail_download = None

    async def again():
        await rig.ctl.resume_offload(rig.ctl.capture_id)
        await rig.ctl._offloader.wait()

    run(again())
    _write_folder(rig)
    complete = tmp_path / "complete" / "capture-001"
    shutil.copytree(folder, complete)
    result = _import(session_path, registry_path, complete)
    assert result.exit_code == 0 and "missing" not in result.output, result.output
    assert ws.execute("SELECT id, source_path FROM capture_videos ORDER BY id").fetchall() == ids
    laptop = sqlite3.connect(laptop_path)
    assert laptop.execute("SELECT id, source_path FROM capture_videos ORDER BY id").fetchall() == ids
    laptop.close()
    ws.close()


def test_a_skip_travels_with_the_folder_and_ends_with_the_video(rig: Rig, tmp_path) -> None:
    rig.drivers[1].fail_download = "the card was ejected"
    folder = _laptop_capture(rig)
    laptop_path = Path(rig.session.execute("PRAGMA database_list").fetchone()[2])
    session_path, registry_path = _workstation(tmp_path)
    _write_folder(rig)
    assert _import(session_path, registry_path, folder).exit_code == 0
    skip = ("skip-camera", "--capture", 1, "--camera", "cam1")
    assert "1 of 2 cameras, 1 skipped" in _capture(laptop_path, rig.registry_path, *skip).output
    offloader = rig.ctl._offloader
    offloader.refresh_incomplete()
    assert offloader.view()["incomplete"] == [] and offloader.view()["videos"]["summary"] == "1 of 2 cameras, 1 skipped"

    _write_folder(rig)
    result = _import(session_path, registry_path, folder)
    assert result.exit_code == 0 and "1 of 2 cameras, 1 skipped" in result.output, result.output
    assert "missing:" not in result.output

    rig.drivers[1].fail_download = None

    async def copy():
        rig.ctl.offload_now()
        await offloader.wait()

    run(copy())
    assert offloader.view()["videos"]["summary"] == "2 of 2 cameras"
    _write_folder(rig)
    result = _import(session_path, registry_path, folder)
    assert result.exit_code == 0 and "skipped" not in result.output, result.output
    assert "Capture 1: videos of 2 of 2 cameras" in _capture(
        session_path, registry_path, "missing", "--capture", 1).output
