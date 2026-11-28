# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""Tests of copying recordings off a Hero13 (against the fake camera)."""

from __future__ import annotations

import asyncio
import hashlib
import json
from pathlib import Path

import pytest

pytest.importorskip("httpx")

from click.testing import CliRunner  # noqa: E402

from pipeline.capture import daemon  # noqa: E402
from pipeline.capture.cli import main  # noqa: E402
from pipeline.capture.collect import already_copied, offload_camera, sidecar_path, target_path  # noqa: E402
from pipeline.capture.devices import ManualDriver, OffloadError  # noqa: E402
from pipeline.capture.gopro_cohn import CohnEndpoint, GoProCohnDriver  # noqa: E402
from pipeline.capture.registry_link import find_camera, link_gopro  # noqa: E402
from posetrak.db.db import create_camera_instance, create_camera_model, create_registry, list_camera_models  # noqa: E402
from tests.capture.fake_gopro import FakeGoPro  # noqa: E402
from tests.capture.test_gopro_cohn import driver_for, run  # noqa: E402

CLIP_A = bytes(range(256)) * 4000  # ~1 MB
CLIP_B = b"second clip" * 50_000
INFO_A = {"w": "3840", "h": "2160", "fov": "linear", "cre": "1700000000"}


@pytest.fixture()
def fake():
    with FakeGoPro("1234") as f:
        f.media = {
            "100GOPRO/GX010001.MP4": (CLIP_A, 1_700_000_000, INFO_A),
            "100GOPRO/GX010002.MP4": (CLIP_B, 1_700_000_100, {"w": "1920", "h": "1080"}),
            "100GOPRO/GOPR0003.JPG": (b"jpeg", 1_700_000_200, {}),
        }
        yield f


def test_the_media_list_is_read(fake: FakeGoPro) -> None:
    async def go():
        async with driver_for(fake) as d:
            files = await d.list_media()
            assert d.supports_offload
            by_path = {f.path: f for f in files}
            assert set(by_path) == set(fake.media)
            clip = by_path["100GOPRO/GX010001.MP4"]
            assert (clip.name, clip.size, clip.created) == ("GX010001.MP4", len(CLIP_A), 1_700_000_000)
            assert (await d.media_info(clip)) == INFO_A

    run(go())


@pytest.mark.parametrize("only", ["raw", "encoded"])
def test_the_metadata_is_found_whichever_spelling_of_the_path_the_camera_takes(fake: FakeGoPro, only: str) -> None:
    fake.media_info_only = only

    async def go():
        async with driver_for(fake) as d:
            clip = next(f for f in await d.list_media() if f.name == "GX010001.MP4")
            return await d.media_info(clip)

    assert run(go()) == INFO_A


def test_missing_metadata_is_reported_with_the_reason(fake: FakeGoPro, caplog) -> None:
    async def go():
        async with driver_for(fake) as d:
            from pipeline.capture.devices import MediaFile

            return await d.media_info(MediaFile("100GOPRO/NOPE.MP4"))

    assert run(go()) == {}
    assert "NOPE.MP4 (HTTP 404)" in caplog.text


def test_videos_are_copied_with_a_sidecar_and_not_copied_twice(fake: FakeGoPro, tmp_path: Path) -> None:
    async def go():
        async with driver_for(fake) as d:
            seen = []
            first = await offload_camera(d, tmp_path, progress=lambda f, done, total: seen.append((f.path, done, total)))
            second = await offload_camera(d, tmp_path)
            return first, second, seen

    first, second, seen = run(go())
    assert [r.file.path for r in first] == ["100GOPRO/GX010001.MP4", "100GOPRO/GX010002.MP4"]  # the photo is left
    target = target_path(tmp_path, "cam", first[0].file)
    assert target == tmp_path / "cam" / "100GOPRO" / "GX010001.MP4" and target.read_bytes() == CLIP_A
    side = json.loads(sidecar_path(target).read_text(encoding="utf-8"))
    assert side["sha256"] == hashlib.sha256(CLIP_A).hexdigest() == first[0].sha256
    assert (side["camera"], side["camera_path"], side["created"], side["camera_info"]) == (
        "cam", "100GOPRO/GX010001.MP4", 1_700_000_000, INFO_A,
    )
    assert not list(tmp_path.rglob("*.part"))
    assert seen[-1][1] == seen[-1][2] and {p for p, *_ in seen} == {"100GOPRO/GX010001.MP4", "100GOPRO/GX010002.MP4"}
    assert all(r.skipped for r in second) and len(second) == 2


def test_metadata_missing_from_an_earlier_copy_is_filled_in(fake: FakeGoPro, tmp_path: Path) -> None:
    fake.media_info_only = "none"  # the camera answers 404 to every metadata request

    async def go():
        async with driver_for(fake) as d:
            first = await offload_camera(d, tmp_path)
            side = sidecar_path(first[0].path)
            assert json.loads(side.read_text(encoding="utf-8"))["camera_info"] == {}
            fake.media_info_only = None
            second = await offload_camera(d, tmp_path)
            return side, second

    side, second = run(go())
    assert all(r.skipped for r in second)
    stored = json.loads(side.read_text(encoding="utf-8"))
    assert stored["camera_info"] == INFO_A and stored["sha256"] == hashlib.sha256(CLIP_A).hexdigest()


def test_selecting_recordings(fake: FakeGoPro, tmp_path: Path) -> None:
    async def go():
        async with driver_for(fake) as d:
            newest = await offload_camera(d, tmp_path / "a", last=1)
            everything = await offload_camera(d, tmp_path / "b", include_all=True)
            nothing = await offload_camera(d, tmp_path / "c", last=0)
            return newest, everything, nothing

    newest, everything, nothing = run(go())
    assert [r.file.name for r in newest] == ["GX010002.MP4"]
    assert [r.file.name for r in everything] == ["GX010001.MP4", "GX010002.MP4", "GOPR0003.JPG"]
    assert nothing == []


@pytest.fixture()
def no_pause(monkeypatch):
    monkeypatch.setattr("pipeline.capture.gopro_cohn.TRANSIENT_PAUSE_S", 0.0)
    monkeypatch.setattr("pipeline.capture.gopro_cohn.TRANSIENT_WINDOW_S", 0.5)


def test_an_interrupted_copy_resumes_by_itself(fake: FakeGoPro, tmp_path: Path, no_pause) -> None:
    fake.cut_download_at = 300_000

    async def go():
        async with driver_for(fake) as d:
            return await offload_camera(d, tmp_path)

    first = run(go())[0]
    assert first.path.read_bytes() == CLIP_A and first.sha256 == hashlib.sha256(CLIP_A).hexdigest()


def test_a_copy_that_keeps_failing_gives_up_and_resumes_next_time(fake: FakeGoPro, tmp_path: Path, no_pause) -> None:
    fake.cut_download_at = 300_000

    async def go():
        async with driver_for(fake) as d:
            file = (await d.list_media())[0]
            dest = target_path(tmp_path, "cam", file)
            fake.link_up = False  # nothing gets through for longer than the retry window
            with pytest.raises(OffloadError, match="GX010001.MP4 failed after"):
                await d.download(file, dest)
            fake.link_up = True
            return await d.download(file, dest)

    assert run(go()).path.read_bytes() == CLIP_A


def test_a_dropped_connection_does_not_fail_the_media_list(fake: FakeGoPro, no_pause) -> None:
    async def go():
        async with driver_for(fake) as d:
            fake.drop_requests = 2
            files = await d.list_media()
            fake.link_up = False
            with pytest.raises(OffloadError, match="could not list the media"):
                await d.list_media()
            return files

    assert {f.path for f in run(go())} == set(fake.media)


def test_a_copy_of_the_wrong_size_is_rejected(fake: FakeGoPro, tmp_path: Path) -> None:
    async def go():
        async with driver_for(fake) as d:
            file = (await d.list_media())[0]
            from dataclasses import replace

            with pytest.raises(OffloadError, match="announced"):
                await d.download(replace(file, size=file.size + 1), tmp_path / "x.mp4")
            assert not (tmp_path / "x.mp4").exists()

    run(go())


def test_a_partial_file_is_not_a_copy(fake: FakeGoPro, tmp_path: Path) -> None:
    async def go():
        async with driver_for(fake) as d:
            file = (await d.list_media())[0]
            target = target_path(tmp_path, "cam", file)
            target.parent.mkdir(parents=True)
            target.write_bytes(CLIP_A[:100])
            assert not already_copied(target, file)  # no sidecar
            sidecar_path(target).write_text("{}", encoding="utf-8")
            assert not already_copied(target, file)  # wrong size
            target.write_bytes(CLIP_A)
            assert already_copied(target, file)

    run(go())


def test_cameras_that_cannot_be_offloaded_say_so() -> None:
    async def go():
        driver = ManualDriver("phone")
        assert not driver.supports_offload
        with pytest.raises(OffloadError, match="cannot be offloaded"):
            await driver.list_media()

    run(go())


# -- command --------------------------------------------------------------------------------------


@pytest.fixture()
def cli(tmp_path: Path, fake: FakeGoPro, monkeypatch):
    reg = create_registry(tmp_path / "registry.db")
    create_camera_model(reg, manufacturer="GoPro", model_name="Hero13")
    create_camera_instance(reg, list_camera_models(reg)[0]["id"], label="gopro13_01")
    link_gopro(reg, find_camera(reg, "gopro13_01"), "4609")
    reg.close()
    config = tmp_path / "config.toml"
    config.write_text(f'[daemon]\ntoken = "t"\nregistry_db = "{(tmp_path / "registry.db").as_posix()}"\n', encoding="utf-8")

    def fake_driver(cam, cfg=None, store=None):
        return GoProCohnDriver(cam.label, [CohnEndpoint("home", fake.base_url)], poll_interval_s=0.05, request_timeout_s=1.0)

    monkeypatch.setattr(daemon, "build_driver", fake_driver)

    def invoke(*args: str):
        return CliRunner().invoke(main, ["--config", str(config), *args])

    return invoke


def test_the_offload_command_lists_and_copies(cli, tmp_path: Path) -> None:
    listed = cli("offload", "gopro13_01", "--list")
    assert listed.exit_code == 0, listed.output
    assert "GX010001.MP4" in listed.output and "GOPR0003.JPG" not in listed.output

    dest = tmp_path / "out"
    copied = cli("offload", "gopro13_01", "--dest", str(dest))
    assert copied.exit_code == 0, copied.output
    assert (dest / "gopro13_01" / "100GOPRO" / "GX010001.MP4").read_bytes() == CLIP_A
    assert "GX010001.MP4" in copied.output and "MB" in copied.output

    again = cli("offload", "gopro13_01", "--dest", str(dest))
    assert again.output.count("already copied") == 2


def test_the_offload_command_reports_unknown_cameras(cli) -> None:
    result = cli("offload", "nope")
    assert result.exit_code != 0 and "not in the camera registry" in result.output


def test_the_status_tells_the_address_and_network_in_use(fake: FakeGoPro) -> None:
    async def go():
        async with driver_for(fake) as d:
            return d.status.detail

    detail = run(go())
    assert detail["host"] == "127.0.0.1" and detail["network"]


def test_a_recording_is_deleted_from_the_camera(fake: FakeGoPro) -> None:
    async def go():
        async with driver_for(fake) as d:
            assert d.supports_delete
            file = (await d.list_media())[0]
            await d.delete(file)
            return file, {f.path for f in await d.list_media()}

    file, left = run(go())
    assert file.path not in left and file.path not in fake.media and len(left) == 2


def test_a_refused_delete_fails_and_an_answer_lost_in_transit_does_not(fake: FakeGoPro) -> None:
    async def go():
        async with driver_for(fake) as d:
            first, second = (await d.list_media())[:2]
            fake.refuse_delete = True
            with pytest.raises(OffloadError, match="could not delete"):
                await d.delete(first)
            assert first.path in fake.media
            fake.refuse_delete = False
            await d.delete(second)
            await d.delete(second)  # gone already: an answer lost earlier leaves nothing to do
            assert second.path not in {f.path for f in await d.list_media()}

    run(go())


def test_a_camera_that_has_moved_to_another_address_is_found_again(fake: FakeGoPro, monkeypatch) -> None:
    monkeypatch.setattr("pipeline.capture.gopro_cohn.SEARCH_INTERVAL_S", 0.0)
    monkeypatch.setattr("pipeline.capture.gopro_cohn.SEARCH_TIMEOUT_S", 0.3)
    stale = fake.base_url.replace("127.0.0.1", "127.0.0.9")

    async def go():
        driver = GoProCohnDriver(
            "cam", [CohnEndpoint("home", stale)], poll_interval_s=0.05, request_timeout_s=0.5, failures_before_down=2
        )
        await driver.connect()
        try:
            for _ in range(200):
                await asyncio.sleep(0.1)
                if driver.status.detail.get("host") == "127.0.0.1":
                    break
            return driver.status, await driver.list_media()
        finally:
            await driver.close()

    status, files = run(go())
    assert status.detail["host"] == "127.0.0.1" and status.link == "up" and len(files) == 3
