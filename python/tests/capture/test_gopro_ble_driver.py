# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""Tests of the driver for cameras controlled over Bluetooth."""

from __future__ import annotations

import asyncio
import importlib.util
from pathlib import Path

import pytest
from click.testing import CliRunner

from pipeline.capture import gopro_ble
from pipeline.capture.cli import main
from pipeline.capture.config import CameraConfig, parse_config
from pipeline.capture.daemon import build_driver, resolve_registry_cameras
from pipeline.capture.devices import LinkState, ModeSpec
from pipeline.capture.gopro_ble_driver import GoProBleDriver
from pipeline.capture.registry_link import cameras_by_gopro_serial, find_camera, link_gopro
from posetrak.db.capture_control import get_control_endpoint
from posetrak.db.db import (
    create_camera_instance,
    create_camera_model,
    create_registry,
    list_camera_models,
    open_registry,
)
from tests.capture.fake_ble import FakeCameraState, Fps, Hypersmooth, Lens, Resolution

#: Switching to video mode and the shutter take their command values from open_gopro, which is
#: installed with the capture dependency group only.
needs_open_gopro = pytest.mark.skipif(
    importlib.util.find_spec("open_gopro") is None, reason="open_gopro is not installed (uv sync --group capture)"
)

MODE = ModeSpec("m", "4K 120 linear", 3840, 2160, 119.88, {"lens": "linear"})


def make(camera: FakeCameraState) -> GoProBleDriver:
    return GoProBleDriver(
        "gopro11", "2268", opener=camera.open, poll_interval_s=0.02, keep_alive_s=0.02,
        connect_wait_s=1.0, answer_timeout_s=1.0, confirm_timeout_s=0.3,
    )


def run(camera: FakeCameraState, body):
    async def go():
        driver = make(camera)
        await driver.connect()
        try:
            return await body(driver)
        finally:
            await driver.close()

    return asyncio.run(go())


async def until(condition, timeout: float = 3.0) -> None:
    async def poll() -> None:
        while not condition():
            await asyncio.sleep(0.01)

    await asyncio.wait_for(poll(), timeout)


def test_connecting_reports_the_camera_and_keeps_it_awake() -> None:
    camera = FakeCameraState()

    async def body(driver):
        await until(lambda: camera.keep_alives >= 2)
        return driver.status

    status = run(camera, body)
    assert (status.link, status.battery_pct, status.storage_remaining_s, status.recording) == (LinkState.UP, 90, 20000, False)
    assert status.detail == {"network": "Bluetooth"}


@needs_open_gopro
def test_arming_applies_the_mode_and_switches_to_video() -> None:
    camera = FakeCameraState()
    camera.status["flatmode"] = 13

    async def body(driver):
        return await driver.arm(driver.mode_settings(MODE))

    result = run(camera, body)
    assert result.ok, result
    assert camera.settings == {
        "video_resolution": Resolution.R4K,
        "frames_per_second": Fps.F120,
        "video_lens": Lens.LINEAR,
        "hypersmooth": Hypersmooth.OFF,
    }
    assert camera.status["flatmode"] == 12


def test_arming_reports_a_refused_setting_and_one_that_cannot_be_set() -> None:
    camera = FakeCameraState()
    camera.refused.add("video_lens")

    async def body(driver):
        return await driver.arm(driver.mode_settings(MODE)), await driver.arm({"bit_rate": "high"})

    refused, unsupported = run(camera, body)
    assert not refused.ok and "lens=linear" in refused.problems[0] and "lens" in refused.mismatches
    assert not unsupported.ok and "cannot be set over Bluetooth: bit_rate" in unsupported.problems[0]


@needs_open_gopro
def test_start_and_stop_are_confirmed_by_the_camera() -> None:
    camera = FakeCameraState()

    async def body(driver):
        await driver.arm(driver.mode_settings(MODE))
        started = await driver.start()
        recording = (camera.status["encoding"], driver.status.recording)
        return started, recording, await driver.stop()

    started, recording, stopped = run(camera, body)
    assert started.ok and started.confirm_ts and recording == (True, True)
    assert stopped.ok and stopped.confirm_ts and camera.status["encoding"] is False


def test_start_is_refused_when_the_camera_is_not_as_armed() -> None:
    camera = FakeCameraState()

    async def body(driver):
        await driver.arm(driver.mode_settings(MODE))
        camera.settings["frames_per_second"] = Fps.F60
        changed = await driver.start()
        camera.settings["frames_per_second"] = Fps.F120
        camera.status["encoding"] = True
        return changed, await driver.start()

    changed, already = run(camera, body)
    assert not changed.ok and "fps: wanted 120, is 60" in changed.error
    assert not already.ok and "already recording" in already.error


@needs_open_gopro
def test_a_start_the_camera_does_not_act_on_is_not_confirmed() -> None:
    camera = FakeCameraState()
    camera.ignores_shutter = True

    async def body(driver):
        return await driver.start()

    result = run(camera, body)
    assert not result.ok and "not confirmed" in result.error


def test_a_lost_link_is_reported_and_made_again() -> None:
    camera = FakeCameraState()

    async def body(driver):
        await until(lambda: driver.status.link == LinkState.UP)
        camera.drop()
        await until(lambda: driver.status.link == LinkState.DOWN)
        unreachable = await driver.start()
        camera.reachable = True
        await until(lambda: driver.status.link == LinkState.UP)
        return unreachable

    unreachable = run(camera, body)
    assert not unreachable.ok and "not reachable" in unreachable.error
    assert camera.connections == 2


def test_a_connection_that_fails_after_it_was_made_is_closed() -> None:
    camera = FakeCameraState()
    camera.fails_after_connecting = True

    async def body(driver):
        await until(lambda: camera.attempts >= 3)
        await asyncio.sleep(0.05)

    run(camera, body)
    assert camera.open_connections == 0


def test_the_link_is_opened_by_waking_the_camera_and_closed_by_letting_it_sleep() -> None:
    camera = FakeCameraState()

    async def go():
        driver = make(camera)
        assert driver.link_on_demand
        await driver.wake()
        assert driver.status.link == LinkState.UP and camera.open_connections == 1
        await driver.wake()  # already awake
        assert camera.connections == 1
        await driver.sleep()
        assert camera.open_connections == 0 and driver.status.link == LinkState.DOWN
        keep_alives, attempts = camera.keep_alives, camera.attempts
        await asyncio.sleep(0.2)
        assert camera.keep_alives == keep_alives and camera.attempts == attempts
        await driver.wake()
        assert driver.status.link == LinkState.UP
        await driver.close()

    asyncio.run(go())


def test_waking_a_camera_that_is_away_gives_up_after_the_timeout() -> None:
    camera = FakeCameraState()
    camera.reachable = False

    async def go():
        driver = GoProBleDriver(
            "gopro11", "2268", opener=camera.open, poll_interval_s=0.02, keep_alive_s=0.02,
            connect_wait_s=0.1, wake_timeout_s=0.3,
        )
        await driver.wake()
        link = driver.status.link
        await driver.close()
        return link

    assert asyncio.run(go()) == LinkState.DOWN


def test_connect_returns_although_the_camera_is_away() -> None:
    camera = FakeCameraState()
    camera.reachable = False

    async def body(driver):
        first = driver.status.link
        camera.reachable = True
        await until(lambda: driver.status.link == LinkState.UP)
        return first

    assert run(camera, body) == LinkState.DOWN


# -- registry and command line ------------------------------------------------------------------------


@pytest.fixture
def registry_path(tmp_path: Path) -> Path:
    path = tmp_path / "registry.db"
    reg = create_registry(path)
    create_camera_model(reg, manufacturer="GoPro", model_name="HERO 11 mini")
    create_camera_instance(reg, list_camera_models(reg)[0]["id"], label="gopro11_01")
    reg.close()
    return path


def config_file(tmp_path: Path, registry_path: Path) -> Path:
    path = tmp_path / "config.toml"
    path.write_text(f"[daemon]\nregistry_db = '{registry_path.as_posix()}'\n", encoding="utf-8")
    return path


def test_pairing_links_the_camera_and_the_daemon_builds_its_driver(tmp_path, registry_path, monkeypatch) -> None:
    async def fake_pair(serial: str):
        return "HERO11 Black Mini", "C3491100002268"

    monkeypatch.setattr(gopro_ble, "pair", fake_pair)
    result = CliRunner().invoke(
        main, ["--config", str(config_file(tmp_path, registry_path)), "pair", "gopro11_01", "--serial", "2268"], input="y\n"
    )
    assert result.exit_code == 0, result.output
    assert "controlled over Bluetooth" in result.output

    reg = open_registry(registry_path)
    camera = find_camera(reg, "gopro11_01")
    assert get_control_endpoint(reg, camera.instance_id).method == "gopro_ble"
    assert camera.serial_number == "C3491100002268"
    assert cameras_by_gopro_serial(reg) == {"2268": "gopro11_01"}
    [(resolved, _)] = resolve_registry_cameras(reg, [CameraConfig("gopro11_01")])
    reg.close()
    driver = build_driver(resolved, parse_config({}))
    assert isinstance(driver, GoProBleDriver) and driver.serial == "2268" and not driver.supports_offload


def test_pairing_refuses_a_camera_controlled_another_way(tmp_path, registry_path) -> None:
    reg = open_registry(registry_path)
    link_gopro(reg, find_camera(reg, "gopro11_01"), "2268")  # as a COHN camera
    reg.close()
    result = CliRunner().invoke(main, ["--config", str(config_file(tmp_path, registry_path)), "pair", "gopro11_01"])
    assert result.exit_code != 0 and "controlled by method 'gopro_cohn'" in result.output
