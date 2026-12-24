# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""Timing results travel with the capture folder: daemon session -> timing/ -> ``capture import``."""

from __future__ import annotations

import asyncio
import hashlib
import json
import shutil
import sqlite3
import uuid
from copy import deepcopy
from pathlib import Path

import cv2
import numpy as np
import pytest
from click.testing import CliRunner

from pipeline.capture import wand_ingestion
from pipeline.capture.offload_manifest import find_incomplete
from pipeline.capture.service import CaptureController
from posetrak.cli.main import main
from posetrak.db import capture_json
from posetrak.sync.from_analysis import fingerprint
from posetrak.sync.from_wand_analysis import camera_model, compile_wand_candidate
from tests.capture.test_capture_json import _import, _workstation
from tests.capture.test_offload_flow import Rig
from tests.db.test_wand_analysis import write_bundle
from tests.db.wand_fixture import make_bundle

OLD_DECODER = {"package": "sync_device", "version": "0.1", "algorithm": "rigid-wand-row-clock-v2",
               "sources_sha256": "0" * 64}
#: The fixture's camera: 100x100 pixels at 10 fps.
K = np.array([[100.0, 0, 50], [0, 100.0, 50], [0, 0, 1]])


def _mp4(path: Path, shade: int = 0) -> bytes:
    """100 frames of 100x100 at 10 fps: as many frames as the fixture's time map covers."""
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (100, 100))
    for i in range(100):
        out.write(np.full((100, 100, 3), (i + shade) % 256, np.uint8))
    out.release()
    return path.read_bytes()


def _runner(fixture, decoder):
    """An analysis child that writes the fixture's evidence as a bundle of the capture's videos."""
    _, _, result0, args0 = fixture

    async def run(capture, prepared, folder, cancel, progress):
        request, sources = prepared["request"], prepared["sources"]
        ids = [v["video_id"] for v in request["videos"]]
        old = [v["video_id"] for v in result0["videos"]]
        result = deepcopy(result0)
        result["videos"] = [
            dict(v, video_id=rv["video_id"], camera_id=rv["camera_id"],
                 source_sha256=sources[rv["video_id"]]["sha256"], camera_model=camera_model(rv["camera_model"]))
            for v, rv in zip(result0["videos"], request["videos"])
        ]
        result["request_sha256"] = fingerprint(request)
        result["emission_group_id"] = request["emission_group_id"]
        result["options"].update(request["options"])
        if decoder is not None:
            result["decoder"] = decoder
        args = dict(sources=sources,
                    indexes={n: args0["indexes"][o] for n, o in zip(ids, old)},
                    evidence={n: args0["evidence"][o] for n, o in zip(ids, old)})
        candidate = compile_wand_candidate(request, result, **args, capture_id=capture)
        write_bundle(folder / "bundle", candidate, request, result, args)
        return folder / "bundle"

    return run


def _lens(conn: sqlite3.Connection, lens_id: str, mode_id: str, fx: float = 100.0) -> None:
    k = K.copy()
    k[0, 0] = k[1, 1] = fx
    conn.execute(
        "INSERT INTO intrinsics_calibrations (id, camera_mode_id, calibrated_at, fx, fy, cx, cy, dist_coeffs, "
        "matrix_original, image_width, image_height) VALUES (?, ?, 'fixture', ?, ?, 50, 50, ?, ?, 100, 100)",
        (lens_id, mode_id, fx, fx, np.zeros(5, "<f8").tobytes(), k.astype("<f8").tobytes()),
    )


def _laptop(tmp_path: Path, monkeypatch, *, contradictory: bool = False, decoder=OLD_DECODER,
            selected: bool = True) -> tuple[Rig, Path]:
    """A daemon capture of three cameras whose ingestion stored the fixture's result; its capture folder."""
    monkeypatch.setenv("POSETRAK_VERIFIED_FILES", str(tmp_path / "verified.db"))
    (tmp_path / "laptop").mkdir()
    (tmp_path / "fixture").mkdir()
    fixture = make_bundle(tmp_path / "fixture", contradictory=contradictory)
    rig = Rig(tmp_path / "laptop", monkeypatch, cameras=3)
    for i, d in enumerate(rig.drivers):
        d.recorded = {f"100GOPRO/GX01000{i}.MP4": _mp4(tmp_path / f"clip{i}.mp4", shade=i * 7)}
    target = tmp_path / "target.json"
    target.write_text(json.dumps({"target": fixture[1]["target"]}), encoding="utf-8")
    monkeypatch.setattr(wand_ingestion.demo, "_decoder_required", lambda: None)
    # Clock validation is a decoder step; the fixture's evidence qualifies without it.
    monkeypatch.setattr(wand_ingestion.demo, "_validation", lambda src, dst, cancelled: shutil.copytree(src, dst))

    async def go():
        await rig.ctl.connect()
        assert (await rig.ctl.arm()).ready
        await rig.ctl.start_capture("Wand", notes="timing")
        await rig.ctl.stop_capture()
        await rig.ctl._offloader.wait()
        await rig.ctl._wand.wait()  # no target yet: not analysed
        conn = rig.session
        # The fixture's camera mode and lens, so that its evidence fits the capture's videos.
        conn.execute("UPDATE camera_modes SET width_px = 100, height_px = 100, nominal_fps = 10 WHERE id = ?",
                     (rig.mode_id,))
        _lens(conn, "lens-a", rig.mode_id)
        conn.execute("UPDATE capture_videos SET intrinsics_calibration_id = 'lens-a'")
        conn.commit()
        wand = rig.ctl._wand
        wand.targets.configured, wand._runner, wand.settling_s = target, _runner(fixture, decoder), 0
        rig.ctl.retry_wand(rig.ctl.capture_id)
        await wand.wait()
        return wand.records[rig.ctl.capture_id]

    record = asyncio.run(go())
    assert record["state"] == "stored", record
    if not selected:  # as if made before a ready result was selected by itself
        rig.session.execute("DELETE FROM capture_sync_selections")
        rig.session.commit()
        rig.ctl._mirror(rig.ctl.capture_id)
    return rig, rig.videos / "capture-001"


@pytest.fixture
def cleanup():
    rigs = []
    yield rigs.append
    for rig in rigs:
        rig.session.close()


def _doc(folder: Path) -> dict:
    return json.loads((folder / capture_json.FILE_NAME).read_text(encoding="utf-8"))


def _rows(session_path: Path, sql: str) -> list:
    with sqlite3.connect(session_path) as conn:
        return conn.execute(sql).fetchall()


def test_a_ready_result_moves_with_its_selection_and_reimport_adds_nothing(tmp_path, monkeypatch, cleanup) -> None:
    rig, folder = _laptop(tmp_path, monkeypatch)
    cleanup(rig)
    doc = _doc(folder)
    [entry] = doc["timing"]
    assert (entry["state"], entry["selected"], entry["selected_by"]) == ("ready", True, "daemon")
    assert (folder / entry["bundle"] / "result.json").is_file()
    assert entry["fingerprint"]["decoder"] == OLD_DECODER
    assert {s["intrinsics_calibration_id"] for s in entry["fingerprint"]["sources"].values()} == {"lens-a"}
    assert {v["intrinsics_calibration_id"] for vs in doc["videos"].values() for v in vs} == {"lens-a"}
    # Only the bundle moves: no session copy, attempt folder or sidecar of the daemon's ingestion.
    assert [p.name for p in (folder / capture_json.TIMING_DIR).iterdir()] == [entry["candidate_id"]]
    assert not list(folder.rglob("*.db")) and not list(folder.rglob("worker-result.json"))

    session_path, registry_path = _workstation(tmp_path)
    result = _import(session_path, registry_path, folder)
    assert result.exit_code == 0, result.output
    assert f"timing {entry['candidate_id'][:12]}: Ready (analysed on the capture computer), selected as on the capture computer" \
        in result.output
    laptop = sqlite3.connect(rig.session.execute("PRAGMA database_list").fetchone()[2])
    assert _rows(session_path, "SELECT id FROM captures") == laptop.execute("SELECT id FROM captures").fetchall()
    assert _rows(session_path, "SELECT id, intrinsics_calibration_id FROM capture_videos ORDER BY id") == \
        laptop.execute("SELECT id, intrinsics_calibration_id FROM capture_videos ORDER BY id").fetchall()
    laptop.close()
    [(key, manifest, qualification)] = _rows(
        session_path, "SELECT sync_config_id, manifest_json, qualification_json FROM sync_wand_analyses")
    assert json.loads(qualification)["status"] == "ready"
    carried = json.loads(manifest)["carried"]
    assert (carried["lens_notes"], carried["decoder"], carried["selected"]) == ([], OLD_DECODER, True)
    assert Path(carried["path"]) == (folder / entry["bundle"]).resolve()  # the main app selects from it
    assert _rows(session_path, "SELECT sync_config_id FROM capture_sync_selections") == [(key,)]
    assert _rows(session_path, "SELECT COUNT(*) FROM sync_map_videos WHERE sync_config_id = '%s'" % key) == [(3,)]

    again = _import(session_path, registry_path, folder)
    assert again.exit_code == 0, again.output
    assert "(analysed on the capture computer), selected already" in again.output
    assert _rows(session_path, "SELECT COUNT(*) FROM sync_wand_analyses") == [(1,)]
    assert _rows(session_path, "SELECT COUNT(*) FROM sync_configs") == [(1,)]
    assert _rows(session_path, "SELECT sync_config_id FROM capture_sync_selections") == [(key,)]


def test_import_selects_a_ready_result_the_capture_computer_did_not(tmp_path, monkeypatch, cleanup) -> None:
    rig, folder = _laptop(tmp_path, monkeypatch, selected=False)
    cleanup(rig)
    assert _doc(folder)["timing"][0]["selected"] is False
    session_path, registry_path = _workstation(tmp_path)
    result = _import(session_path, registry_path, folder)
    assert result.exit_code == 0, result.output
    assert "selected: it is Ready and the capture had no selected timing" in result.output
    assert _rows(session_path, "SELECT sync_config_id FROM capture_sync_selections") == \
        _rows(session_path, "SELECT sync_config_id FROM sync_wand_analyses")


@pytest.mark.parametrize("recorded,kept", [("manual", "manual"), ("daemon", "import"), (None, "manual")])
def test_import_keeps_a_persons_choice_apart_from_an_automatic_one(
        tmp_path, monkeypatch, cleanup, recorded, kept) -> None:
    rig, folder = _laptop(tmp_path, monkeypatch)
    cleanup(rig)
    doc = _doc(folder)
    doc["timing"][0]["selected_by"] = recorded
    if recorded is None:  # a folder written before the origin was recorded
        del doc["timing"][0]["selected_by"]
    capture_json.write(folder, doc)
    session_path, registry_path = _workstation(tmp_path)
    assert _import(session_path, registry_path, folder).exit_code == 0
    assert _rows(session_path, "SELECT selected_by FROM capture_sync_selections") == [(kept,)]


def test_import_never_replaces_a_selection(tmp_path, monkeypatch, cleanup) -> None:
    rig, folder = _laptop(tmp_path, monkeypatch)
    cleanup(rig)
    doc = _doc(folder)
    timing = doc.pop("timing")
    capture_json.write(folder, doc)
    session_path, registry_path = _workstation(tmp_path)
    assert _import(session_path, registry_path, folder).exit_code == 0
    with sqlite3.connect(session_path) as conn:
        conn.execute("INSERT INTO sync_configs (id, shot_id) SELECT 'by-hand', id FROM captures")
        conn.execute("INSERT INTO capture_sync_selections (capture_id, sync_config_id) SELECT id, 'by-hand' FROM captures")
    capture_json.write(folder, dict(doc, timing=timing))
    result = _import(session_path, registry_path, folder)
    assert result.exit_code == 0, result.output
    assert "not selected: the capture has another selected timing" in result.output
    assert _rows(session_path, "SELECT sync_config_id FROM capture_sync_selections") == [("by-hand",)]


def test_a_result_that_is_not_ready_comes_without_the_selection(tmp_path, monkeypatch, cleanup) -> None:
    rig, folder = _laptop(tmp_path, monkeypatch, contradictory=True)
    cleanup(rig)
    doc = _doc(folder)
    assert doc["timing"][0]["state"] == "needs-attention"
    doc["timing"][0]["selected"] = True  # as if it had been chosen there
    capture_json.write(folder, doc)
    session_path, registry_path = _workstation(tmp_path)
    result = _import(session_path, registry_path, folder)
    assert result.exit_code == 0, result.output
    assert "Needs a look (analysed on the capture computer), not selected" in result.output
    assert _rows(session_path, "SELECT COUNT(*) FROM sync_wand_analyses") == [(1,)]
    assert _rows(session_path, "SELECT COUNT(*) FROM capture_sync_selections") == [(0,)]


def test_a_result_of_other_videos_is_not_imported_and_says_why(tmp_path, monkeypatch, cleanup) -> None:
    rig, folder = _laptop(tmp_path, monkeypatch)
    cleanup(rig)
    # cam0's file was copied again from another recording: the capture's video differs from the analysed one.
    video = folder / "cam0" / "100GOPRO" / "GX010000.MP4"
    data = _mp4(tmp_path / "other.mp4", shade=99)
    video.write_bytes(data)
    sha = hashlib.sha256(data).hexdigest()
    sidecar = video.with_name(video.name + ".json")
    side = json.loads(sidecar.read_text(encoding="utf-8"))
    sidecar.write_text(json.dumps(dict(side, sha256=sha, size=len(data))), encoding="utf-8")
    doc = _doc(folder)
    doc["videos"]["cam0"][0]["sha256"] = sha
    capture_json.write(folder, doc)
    session_path, registry_path = _workstation(tmp_path)
    result = _import(session_path, registry_path, folder)
    assert result.exit_code == 0, result.output
    assert "not imported: the videos differ from the ones it was analysed from" in result.output
    assert f"cam0: {video.as_posix()} has SHA-256 {sha}" in result.output
    assert "sync analyze --capture" in result.output
    assert _rows(session_path, "SELECT COUNT(*) FROM capture_videos") == [(3,)]
    assert _rows(session_path, "SELECT COUNT(*) FROM sync_wand_analyses") == [(0,)]


def test_a_video_with_another_lens_imports_the_result_with_a_note(tmp_path, monkeypatch, cleanup) -> None:
    rig, folder = _laptop(tmp_path, monkeypatch)
    cleanup(rig)
    doc = _doc(folder)
    lens_a = next(r for r in doc["cameras"]["intrinsics_calibrations"] if r["id"] == "lens-a")
    doc["cameras"]["intrinsics_calibrations"].append(dict(lens_a, id="lens-b", fx=110.0, fy=110.0, matrix_original=None))
    doc["videos"]["cam0"][0]["intrinsics_calibration_id"] = "lens-b"
    capture_json.write(folder, doc)
    session_path, registry_path = _workstation(tmp_path)
    result = _import(session_path, registry_path, folder)
    assert result.exit_code == 0, result.output
    assert "lens: cam0: analysed with lens calibration lens-a, the video uses lens-b" in result.output
    [(key, manifest)] = _rows(session_path, "SELECT sync_config_id, manifest_json FROM sync_wand_analyses")
    assert len(json.loads(manifest)["carried"]["lens_notes"]) == 1
    assert _rows(session_path, "SELECT sync_config_id FROM capture_sync_selections") == [(key,)]
    from posetrak.db.wand_analysis import load_wand_analysis
    with sqlite3.connect(session_path) as conn:
        load_wand_analysis(conn, key)  # still loads: the lens is not part of the carried result's binding


@pytest.mark.parametrize("decoder, words", [
    (OLD_DECODER, "decoder: made by decoder sync_device 0.1 (000000000000)"),
    (None, "decoder: made by a decoder that did not record its identity; imported as it is"),
])
def test_a_result_of_another_decoder_is_imported_as_it_is(tmp_path, monkeypatch, cleanup, decoder, words) -> None:
    rig, folder = _laptop(tmp_path, monkeypatch, decoder=decoder)
    cleanup(rig)
    session_path, registry_path = _workstation(tmp_path)
    result = _import(session_path, registry_path, folder)
    assert result.exit_code == 0, result.output
    assert words in result.output
    [(manifest,)] = _rows(session_path, "SELECT manifest_json FROM sync_wand_analyses")
    assert json.loads(manifest)["carried"]["decoder"] == decoder


def test_a_bundle_altered_after_it_was_listed_is_not_imported(tmp_path, monkeypatch, cleanup) -> None:
    rig, folder = _laptop(tmp_path, monkeypatch)
    cleanup(rig)
    [entry] = _doc(folder)["timing"]
    result_file = folder / entry["bundle"] / "result.json"
    result = json.loads(result_file.read_text(encoding="utf-8"))
    result["decoder"] = dict(OLD_DECODER, version="9.9")
    result_file.write_text(json.dumps(result), encoding="utf-8")
    session_path, registry_path = _workstation(tmp_path)
    out = _import(session_path, registry_path, folder)
    assert out.exit_code == 0, out.output
    assert "not imported: its files differ from the ones capture.json lists" in out.output
    assert _rows(session_path, "SELECT COUNT(*) FROM sync_wand_analyses") == [(0,)]


def test_the_timing_comes_along_once_a_missing_video_was_added_by_hand(tmp_path, monkeypatch, cleanup) -> None:
    with monkeypatch.context() as older:  # captures whose video ids do not follow from the files
        older.setattr("posetrak.db.db.video_id_for", lambda *args: str(uuid.uuid4()))
        rig, folder = _laptop(tmp_path, monkeypatch)
    cleanup(rig)
    video, found = folder / "cam0" / "100GOPRO" / "GX010000.MP4", tmp_path / "found.mp4"
    video.rename(found)
    session_path, registry_path = _workstation(tmp_path)
    result = _import(session_path, registry_path, folder)
    assert "cam0/100GOPRO/GX010000.MP4 is missing" in result.output
    result = CliRunner().invoke(main, [
        "--session", str(session_path), "--registry", str(registry_path), "capture", "add-video", "--capture", "1",
        "--camera", "cam0", "--file", str(found), "--force"])
    assert result.exit_code == 0, result.output
    result = _import(session_path, registry_path, folder)
    assert "selected as on the capture computer" in result.output, result.output
    assert len(_rows(session_path, "SELECT * FROM capture_sync_selections")) == 1


def test_the_phone_shows_the_timing_and_the_videos_of_an_imported_capture(tmp_path, monkeypatch, cleanup) -> None:
    rig, folder = _laptop(tmp_path, monkeypatch)
    cleanup(rig)
    session_path, registry_path = _workstation(tmp_path)
    assert _import(session_path, registry_path, folder).exit_code == 0
    with sqlite3.connect(session_path) as conn:  # a folder without the videos' paths on the cameras
        conn.execute("UPDATE capture_videos SET source_path = NULL, verify_status = NULL")
        session_id, = conn.execute("SELECT session_id FROM captures").fetchone()
        assert find_incomplete(folder.parent, conn, session_id) == []
        conn.row_factory = sqlite3.Row
        ctl = CaptureController([], conn, session_id)
        [capture] = ctl.captures()
    assert (capture["timing"]["word"], capture["timing"]["count"]) == ("Ready", "3 of 3 cameras")
    assert [c["state"] for c in capture["timing"]["cameras"]] == ["timed"] * 3
    assert not capture["timing"]["can_retry"] and not capture["timing"]["attention"]
