# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""Tests of copying a capture's recordings off the cameras and registering them after it stops."""

from __future__ import annotations

import asyncio
import hashlib
from pathlib import Path

import pytest

from pipeline.capture import offload_flow, register
from pipeline.capture.config import SetupConfig
from pipeline.capture.mode_detect import VideoFacts
from pipeline.capture.modes import ModePlanner, PlannedCamera, load_modes, model_keys
from pipeline.capture.service import CameraSlot, CaptureController, CapturePhase, CaptureStateError
from posetrak.db.db import (
    create_camera_instance,
    create_camera_mode,
    create_camera_model,
    create_mocap_session,
    create_registry,
    create_session,
)
from tests.capture.scripted_driver import ScriptedDriver

SERIAL = "C0000000019001"


def run(coro):
    return asyncio.run(coro)


class Rig:
    """Two cameras (or *cameras*) with a card each, a registry with one mode and a session database."""

    def __init__(self, tmp_path: Path, monkeypatch, *, auto=True, lens="Linear", with_offload=True,
                 cameras=2) -> None:
        self.tmp = tmp_path
        self.registry_path = tmp_path / "registry.db"
        registry = create_registry(self.registry_path)
        model = create_camera_model(registry, manufacturer="GoPro", model_name="Hero13")
        self.mode_id = create_camera_mode(
            registry, model, width_px=3840, height_px=2160, nominal_fps=120, name="4K 120 linear",
            capture_settings={"lens": "linear"},
        )
        ids = [create_camera_instance(registry, model, label=f"cam{i}") for i in range(cameras)]
        modes = load_modes(registry, model)
        registry.close()
        self.session = create_session(tmp_path / "session.db")
        session_id = create_mocap_session(self.session, location="test")
        self.drivers = [ScriptedDriver(f"cam{i}") for i in range(cameras)]
        for i, d in enumerate(self.drivers):
            d.supports_offload = True
            d.media = {"100GOPRO/OLD.MP4": b"from an earlier day"}
            d.recorded = {f"100GOPRO/GX01000{i}.MP4": f"clip {i}".encode() * 100}
        planner = ModePlanner(
            [PlannedCamera(d.label, model_keys("GoPro", "Hero13"), "GoPro Hero13", modes, d) for d in self.drivers],
            (SetupConfig("s", {"Hero13": "4K 120 linear"}),),
        )
        slots = [CameraSlot(d.label, ids[i], d) for i, d in enumerate(self.drivers)]
        self.videos = tmp_path / "videos"
        self.ctl = CaptureController(
            slots, self.session, session_id, planner=planner,
            offload_dir=self.videos if with_offload else None, registry_path=self.registry_path, auto_offload=auto,
        )
        monkeypatch.setattr(
            register, "read_video_facts",
            lambda path: VideoFacts(path, 3840, 2160, 119.88, "GoPro", "HERO13 Black", SERIAL, lens, duration_s=1.0),
        )

    async def take(self) -> None:
        await self.ctl.connect()
        assert (await self.ctl.arm()).ready
        await self.ctl.start_capture()
        await self.ctl.stop_capture()

    def videos_in_session(self):
        return self.session.execute(
            "SELECT * FROM capture_videos ORDER BY source_path"
        ).fetchall()


@pytest.fixture
def make(tmp_path: Path, monkeypatch):
    rigs = []

    def build(**kw) -> Rig:
        sub = tmp_path / f"rig{len(rigs)}"
        sub.mkdir()
        rig = Rig(sub, monkeypatch, **kw)
        rigs.append(rig)
        return rig

    yield build
    for r in rigs:
        r.session.close()


def test_the_new_recordings_are_copied_and_registered_after_the_capture_stops(make) -> None:
    rig = make()

    async def go():
        await rig.take()
        assert rig.ctl.snapshot()["offload"]["busy"] or rig.ctl.snapshot()["offload"]["cameras"]
        await rig.ctl._offloader.wait()

    run(go())
    copied = sorted(p.relative_to(rig.videos).as_posix() for p in rig.videos.rglob("*.MP4"))
    assert copied == ["capture-001/cam0/100GOPRO/GX010000.MP4", "capture-001/cam1/100GOPRO/GX010001.MP4"]  # not OLD.MP4
    rows = rig.videos_in_session()
    assert [r["source_path"] for r in rows] == ["100GOPRO/GX010000.MP4", "100GOPRO/GX010001.MP4"]
    assert all(r["camera_mode_id"] == rig.mode_id and r["verify_status"] == "ok" and r["sha256"] for r in rows)
    assert {r["shot_id"] for r in rows} == {rig.ctl.capture_id}
    view = rig.ctl.snapshot()["offload"]
    assert not view["busy"] and all(c["state"] == "done" and c["files_done"] == 1 for c in view["cameras"].values())
    assert rig.ctl.alerts == []


def test_a_file_copied_earlier_is_hashed_when_it_is_registered_again(make) -> None:
    rig = make()

    async def go():
        await rig.take()
        await rig.ctl._offloader.wait()
        with rig.session:
            rig.session.execute("DELETE FROM capture_videos")
        rig.ctl.offload_now()  # the files are there already, so nothing is copied
        await rig.ctl._offloader.wait()

    run(go())
    rows = rig.videos_in_session()
    assert len(rows) == 2
    assert all(r["sha256"] == hashlib.sha256(Path(r["file_path"]).read_bytes()).hexdigest() for r in rows)


def test_a_file_that_changed_since_it_was_copied_is_not_registered_again(make) -> None:
    rig = make()

    async def go():
        await rig.take()
        await rig.ctl._offloader.wait()
        changed = next(rig.videos.rglob("GX010000.MP4"))
        original = changed.read_bytes()
        changed.write_bytes(original[::-1])  # same size, so it counts as copied
        before = [tuple(r) for r in rig.videos_in_session()]
        rig.ctl.offload_now()
        await rig.ctl._offloader.wait()
        return changed, original, before

    changed, original, before = run(go())
    rows = [tuple(r) for r in rig.videos_in_session()]
    assert all(r in rows for r in before)  # nothing overwritten
    assert [r["source_path"] for r in rig.videos_in_session()].count("100GOPRO/GX010000.MP4") == 1
    assert changed.read_bytes() == original[::-1]
    assert hashlib.sha256(original).hexdigest() in changed.with_name(changed.name + ".json").read_text("utf-8")
    [alert] = rig.ctl.alerts
    assert alert.camera == "cam0" and all(
        text in alert.message
        for text in (changed.name, hashlib.sha256(original).hexdigest(), hashlib.sha256(original[::-1]).hexdigest())
    )


def test_nothing_is_copied_unless_asked_to(make) -> None:
    rig = make(auto=False)

    async def go():
        await rig.take()
        assert rig.ctl.snapshot()["offload"]["cameras"] == {} and not list(rig.videos.rglob("*.MP4"))
        rig.ctl.offload_now()
        await rig.ctl._offloader.wait()

    run(go())
    assert len(rig.videos_in_session()) == 2


def test_offloading_is_refused_where_it_does_not_apply(make) -> None:
    rig = make(with_offload=False)

    async def go():
        await rig.ctl.connect()
        with pytest.raises(CaptureStateError, match="offload"):
            rig.ctl.offload_now()  # nothing has stopped yet
        with pytest.raises(CaptureStateError, match="no directory"):
            rig.ctl.set_auto_offload(True)
        await rig.take()
        with pytest.raises(CaptureStateError, match="no directory"):
            rig.ctl.offload_now()

    run(go())
    assert rig.ctl.snapshot()["offload"]["available"] is False


def test_the_cameras_cannot_be_armed_while_videos_are_being_copied_and_a_copy_can_be_cancelled(make) -> None:
    rig = make()
    for d in rig.drivers:
        d.download_delay_s = 5.0

    async def go():
        await rig.take()
        await asyncio.sleep(0.05)
        assert rig.ctl.snapshot()["offload"]["busy"]
        with pytest.raises(CaptureStateError, match="being copied"):
            await rig.ctl.arm()
        rig.ctl.cancel_offload()
        await rig.ctl._offloader.wait()
        view = rig.ctl.snapshot()["offload"]
        assert not view["busy"] and {c["error"] for c in view["cameras"].values()} == {"cancelled"}
        for d in rig.drivers:
            d.download_delay_s = 0.0
        assert (await rig.ctl.arm()).ready  # armed again; the files are copied by the next run

    run(go())
    assert rig.videos_in_session() == []


def test_one_camera_failing_does_not_stop_the_other(make) -> None:
    rig = make()
    rig.drivers[0].fail_download = "the card was ejected"

    async def go():
        await rig.take()
        await rig.ctl._offloader.wait()

    run(go())
    cams = rig.ctl.snapshot()["offload"]["cameras"]
    assert cams["cam0"]["state"] == "failed" and "ejected" in cams["cam0"]["error"] and cams["cam1"]["state"] == "done"
    assert [r["source_path"] for r in rig.videos_in_session()] == ["100GOPRO/GX010001.MP4"]
    assert [(a.camera, a.kind) for a in rig.ctl.alerts] == [("cam0", "offload_failed")]


def test_a_camera_whose_earlier_recordings_were_not_listed_is_skipped(make) -> None:
    rig = make()

    async def go():
        await rig.ctl.connect()
        rig.drivers[0].supports_offload = False  # the list before the capture fails
        assert (await rig.ctl.arm()).ready
        rig.drivers[0].supports_offload = True
        await rig.ctl.start_capture()
        await rig.ctl.stop_capture()
        await rig.ctl._offloader.wait()

    run(go())
    cams = rig.ctl.snapshot()["offload"]["cameras"]
    assert cams["cam0"]["state"] == "skipped" and cams["cam1"]["state"] == "done"
    assert any(a.camera == "cam0" and a.kind == "offload_failed" for a in rig.ctl.alerts)


def test_a_camera_that_does_not_list_its_recordings_in_time_does_not_hold_the_arming_back(make, monkeypatch) -> None:
    rig = make()
    monkeypatch.setattr(offload_flow, "BASELINE_TIMEOUT_S", 0.2)

    async def never() -> list:
        await asyncio.sleep(60)
        return []

    async def go():
        await rig.ctl.connect()
        rig.drivers[0].list_media = never
        started = asyncio.get_running_loop().time()
        result = await rig.ctl.arm()
        return result, asyncio.get_running_loop().time() - started

    result, seconds = run(go())
    assert result.ready and seconds < 5
    assert rig.ctl._offloader._baseline["cam0"] is None and rig.ctl._offloader._baseline["cam1"] is not None


def test_a_video_in_another_mode_than_armed_raises_an_alert(make) -> None:
    rig = make(lens="Super View")

    async def go():
        await rig.take()
        await rig.ctl._offloader.wait()

    run(go())
    rows = rig.videos_in_session()
    assert all(r["verify_status"] == "mode_mismatch" and r["camera_mode_id"] is None for r in rows)
    kinds = {(a.camera, a.kind) for a in rig.ctl.alerts}
    assert kinds == {("cam0", "video_mode"), ("cam1", "video_mode")}
    assert all("armed with 4K 120 linear" in a.message for a in rig.ctl.alerts)


def test_progress_is_published_as_events(make) -> None:
    rig = make()
    seen = []
    rig.ctl.bus.publish = (  # type: ignore[method-assign]
        lambda kind, _orig=rig.ctl.bus.publish, **data: (seen.append((kind, data)), _orig(kind, **data))[1]
    )

    async def go():
        await rig.take()
        await rig.ctl._offloader.wait()

    run(go())
    offload = [d for k, d in seen if k == "offload"]
    assert offload[0]["busy"] and not offload[-1]["busy"]
    assert offload[-1]["cameras"]["cam0"]["state"] == "done" and offload[-1]["cameras"]["cam0"]["videos"][0]["status"] == "ok"
    assert rig.ctl.phase == CapturePhase.STOPPED


def test_a_missing_registry_is_reported_and_does_not_leave_the_copy_running(make) -> None:
    rig = make()
    rig.ctl._offloader._registry_path = rig.tmp / "no-such-registry.db"

    async def go():
        await rig.take()
        await rig.ctl._offloader.wait()

    run(go())
    view = rig.ctl.snapshot()["offload"]
    assert not view["busy"] and {c["state"] for c in view["cameras"].values()} == {"failed"}
    assert [(a.camera, a.kind) for a in rig.ctl.alerts] == [(None, "offload_failed")]


def test_a_camera_waiting_for_its_turn_has_already_listed_its_recordings(make) -> None:
    rig = make()
    rig.ctl._offloader._concurrency = 1
    rig.drivers[0].download_delay_s = 0.3

    async def go():
        await rig.take()
        await asyncio.sleep(0.1)
        cams = rig.ctl.snapshot()["offload"]["cameras"]
        states = {label: (c["state"], c["files"]) for label, c in cams.items()}
        await rig.ctl._offloader.wait()
        return states

    states = run(go())
    assert sorted(states.values()) == [("copying", 1), ("waiting", 1)]


def test_a_capture_with_a_failed_copy_is_incomplete_until_the_missing_video_is_copied(make) -> None:
    rig = make()
    rig.drivers[0].fail_download = "the card was ejected"

    async def go():
        await rig.take()
        await rig.ctl._offloader.wait()
        first = rig.ctl.snapshot()["offload"]["incomplete"]
        rig.drivers[0].fail_download = None
        rig.ctl.resume_offload(rig.ctl.capture_id)
        await rig.ctl._offloader.wait()
        return first, rig.ctl.snapshot()["offload"]

    first, view = run(go())
    assert [(c["number"], sorted(c["cameras"])) for c in first] == [(1, ["cam0"])]
    assert first[0]["cameras"]["cam0"]["files"] == ["100GOPRO/GX010000.MP4"]
    assert view["incomplete"] == [] and view["cameras"]["cam0"]["state"] == "done"
    assert [r["source_path"] for r in rig.videos_in_session()] == ["100GOPRO/GX010000.MP4", "100GOPRO/GX010001.MP4"]
    assert rig.ctl.alerts == []


def test_copying_the_same_capture_again_does_not_register_a_video_twice(make) -> None:
    rig = make()

    async def go():
        await rig.take()
        await rig.ctl._offloader.wait()
        rig.ctl.offload_now()
        await rig.ctl._offloader.wait()
        return rig.ctl.snapshot()["offload"]

    view = run(go())
    assert len(rig.videos_in_session()) == 2
    assert view["cameras"]["cam0"]["videos"][0]["status"] == "ok"


def test_a_partial_file_marks_a_capture_incomplete_even_without_a_manifest(make) -> None:
    rig = make()

    async def go():
        await rig.take()
        await rig.ctl._offloader.wait()

    run(go())
    (rig.videos / "capture-001" / "manifest.json").unlink()
    part = rig.videos / "capture-001" / "cam1" / "100GOPRO" / "GX010009.MP4.part"
    part.parent.mkdir(parents=True, exist_ok=True)
    part.write_bytes(b"x" * 1234)
    rig.ctl._offloader.refresh_incomplete()
    (incomplete,) = rig.ctl.snapshot()["offload"]["incomplete"]
    assert incomplete["cameras"] == {"cam1": {"files": ["100GOPRO/GX010009.MP4"], "partial": {"100GOPRO/GX010009.MP4": 1234}}}


def test_a_missing_file_that_is_gone_from_the_camera_is_reported(make) -> None:
    rig = make()
    rig.drivers[0].fail_download = "the card was ejected"

    async def go():
        await rig.take()
        await rig.ctl._offloader.wait()
        rig.drivers[0].fail_download = None
        rig.drivers[0].media.clear()
        rig.ctl.resume_offload(rig.ctl.capture_id)
        await rig.ctl._offloader.wait()
        return rig.ctl.snapshot()["offload"]

    view = run(go())
    assert view["cameras"]["cam0"]["state"] == "failed" and "no longer on the camera" in view["cameras"]["cam0"]["error"]
    assert [c["capture_id"] for c in view["incomplete"]] == [rig.ctl.capture_id]


def test_nothing_is_resumed_for_a_complete_capture(make) -> None:
    rig = make()

    async def go():
        await rig.take()
        await rig.ctl._offloader.wait()
        with pytest.raises(CaptureStateError, match="not missing"):
            rig.ctl.resume_offload(rig.ctl.capture_id)

    run(go())


def test_a_capture_has_a_name_and_comments_that_can_be_changed(make) -> None:
    rig = make(auto=False)

    async def go():
        await rig.ctl.connect()
        assert rig.ctl.capture_info() is None and rig.ctl.snapshot()["capture"] is None
        with pytest.raises(CaptureStateError, match="no capture"):
            rig.ctl.set_capture_info("too early", "")
        assert (await rig.ctl.arm()).ready
        await rig.ctl.start_capture("  Walk 1 ", notes="two people")
        info = rig.ctl.snapshot()["capture"]
        assert {k: info[k] for k in ("number", "label", "notes")} == {"number": 1, "label": "Walk 1", "notes": "two people"}
        assert info["started_utc"] is not None
        await rig.ctl.stop_capture()
        rig.ctl.set_capture_info("Walk 1, retake", "one person left early")

    run(go())
    row = rig.session.execute("SELECT label, notes FROM captures WHERE capture_number = 1").fetchone()
    assert (row["label"], row["notes"]) == ("Walk 1, retake", "one person left early")


def test_a_video_is_deleted_from_the_camera_only_after_it_has_been_copied_and_registered(make) -> None:
    rig = make()
    rig.ctl.set_delete_after_offload(True)

    async def go():
        await rig.take()
        await rig.ctl._offloader.wait()

    run(go())
    assert [d.deleted for d in rig.drivers] == [["100GOPRO/GX010000.MP4"], ["100GOPRO/GX010001.MP4"]]
    assert all("100GOPRO/OLD.MP4" in d.media for d in rig.drivers)  # earlier recordings stay
    assert len(rig.videos_in_session()) == 2
    sidecar = next((rig.videos / "capture-001" / "cam0").rglob("GX010000.MP4.json"))
    assert "deleted_from_camera_at" in sidecar.read_text(encoding="utf-8")
    view = rig.ctl.snapshot()["offload"]
    assert view["delete_after"] and view["cameras"]["cam0"]["videos"][0]["deleted"] is True


def test_nothing_is_deleted_unless_asked_to(make) -> None:
    rig = make()

    async def go():
        await rig.take()
        await rig.ctl._offloader.wait()

    run(go())
    assert [d.deleted for d in rig.drivers] == [[], []]


def test_a_video_that_failed_to_copy_stays_on_the_camera(make) -> None:
    rig = make()
    rig.ctl.set_delete_after_offload(True)
    rig.drivers[0].fail_download = "the card was ejected"

    async def go():
        await rig.take()
        await rig.ctl._offloader.wait()

    run(go())
    assert rig.drivers[0].deleted == [] and "100GOPRO/GX010000.MP4" in rig.drivers[0].media
    assert rig.drivers[1].deleted == ["100GOPRO/GX010001.MP4"]


def test_a_video_that_cannot_be_read_is_not_deleted(make, monkeypatch) -> None:
    rig = make()
    rig.ctl.set_delete_after_offload(True)

    def unreadable(path):
        raise register.ProbeError("not a video")

    monkeypatch.setattr(register, "read_video_facts", unreadable)

    async def go():
        await rig.take()
        await rig.ctl._offloader.wait()

    run(go())
    view = rig.ctl.snapshot()["offload"]["cameras"]
    assert [d.deleted for d in rig.drivers] == [[], []]
    assert all("kept on the camera" in v["notes"] for c in view.values() for v in c["videos"])


def test_a_failed_delete_keeps_the_copy_and_is_reported_with_the_video(make) -> None:
    rig = make()
    rig.ctl.set_delete_after_offload(True)
    rig.drivers[0].fail_delete = "the camera refused"

    async def go():
        await rig.take()
        await rig.ctl._offloader.wait()

    run(go())
    view = rig.ctl.snapshot()["offload"]["cameras"]["cam0"]
    assert view["state"] == "done" and "kept on the camera: " in view["videos"][0]["notes"] and not view["videos"][0].get("deleted")
    assert len(rig.videos_in_session()) == 2


def test_deleting_is_refused_without_a_directory_to_copy_to(make) -> None:
    rig = make(with_offload=False)
    with pytest.raises(CaptureStateError, match="no directory"):
        rig.ctl.set_delete_after_offload(True)


def test_finalized_hook_runs_after_registration_and_is_nonfatal(make):
    rig=make();calls=[]
    def callback(capture,requested,*,missing,labels,copying):
        calls.append((capture,requested,missing))
        assert rig.session.execute("SELECT count(*) FROM capture_videos WHERE shot_id=?",(capture,)).fetchone()[0]==2-len(copying)
        raise RuntimeError("optional analysis unavailable")
    rig.ctl._offloader._on_finalized=callback
    async def go():
        await rig.take();await rig.ctl._offloader.wait()
        assert all(p["state"]=="done" for p in rig.ctl.snapshot()["offload"]["cameras"].values())
        await rig.ctl.close()
    run(go())
    assert len(calls)==2 and all(len(c[1])==2 and c[2]=={} for c in calls)


def test_finishing_a_copy_reports_the_whole_capture_to_the_finalized_hook(make) -> None:
    rig = make()
    calls = []
    rig.ctl._offloader._on_finalized = lambda capture, requested, *, missing, labels, copying: calls.append(
        (set(requested), {labels[c]: why for c, why in missing.items()}))
    rig.drivers[0].fail_download = "the card was ejected"

    async def go():
        await rig.take()
        await rig.ctl._offloader.wait()
        rig.drivers[0].fail_download = None
        rig.ctl.resume_offload(rig.ctl.capture_id)
        await rig.ctl._offloader.wait()

    run(go())
    cameras = {r["camera_instance_id"] for r in rig.videos_in_session()}
    assert calls == [(cameras, {"cam0": "copying failed: cam0: the card was ejected"}), (cameras, {})]


def test_each_camera_is_handed_to_the_timing_when_its_own_video_is_registered(make) -> None:
    rig = make(cameras=3)
    calls = []
    rig.ctl._offloader._on_finalized = lambda capture, requested, *, missing, labels, copying: calls.append(
        (len(requested), sorted(labels[c] for c in copying), {labels[c]: why for c, why in missing.items()},
         [r["source_path"][-5] for r in rig.videos_in_session()]))
    rig.drivers[1].download_delay_s = 0.2
    rig.drivers[2].download_delay_s = 0.4
    rig.ctl._offloader._concurrency = 3

    async def go():
        await rig.take()
        await rig.ctl._offloader.wait()
        first = list(calls)
        calls.clear()
        rig.drivers[2].download_delay_s = 30.0
        rig.drivers[2].recorded = {"100GOPRO/GX010012.MP4": b"later"}
        await rig.take()
        await asyncio.sleep(0.4)
        rig.ctl.cancel_offload()
        await rig.ctl._offloader.wait()
        return first

    first = run(go())
    assert first == [(3, ["cam1", "cam2"], {}, ["0"]), (3, ["cam2"], {}, ["0", "1"]), (3, [], {}, ["0", "1", "2"])]
    # A copy that is cancelled is reported too: nothing more is on its way.
    assert calls[-1][1:3] == ([], {"cam0": "the camera has no new video", "cam1": "the camera has no new video",
                                   "cam2": "copying failed: cancelled"})


def test_a_camera_whose_videos_cannot_be_copied_raises_no_alert(make) -> None:
    rig = make()
    rig.drivers[1].supports_offload = False

    async def go():
        await rig.take()
        await rig.ctl._offloader.wait()
        return rig.ctl.snapshot()["offload"]["cameras"]

    cameras = run(go())
    assert cameras["cam0"]["state"] == "done"
    assert cameras["cam1"]["state"] == "skipped" and "by hand" in cameras["cam1"]["error"]
    assert rig.ctl.alerts == []
