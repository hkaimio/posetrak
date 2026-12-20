# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""The Insta360 remote driver against a fake board and camera."""

from __future__ import annotations

import asyncio

import pytest

from pipeline.capture.config import CameraConfig, ConfigError, parse_config
from pipeline.capture.daemon import build_driver
from pipeline.capture.devices import LinkState
from pipeline.capture.insta360_remote_driver import Insta360RemoteDriver, display_text, mode_mismatches
from tests.capture.fake_remote import FakeRemote, frame

WANTED = {"resolution": "4K", "fps": 120, "lens": "linear"}


def make(remote: FakeRemote, **kwargs) -> Insta360RemoteDriver:
    options = {"silence_s": 0.3, "connect_wait_s": 0.5, "start_timeout_s": 0.5, "stop_timeout_s": 0.5, "retry_s": 0.05}
    return Insta360RemoteDriver("ace", "COM9", opener=lambda port: remote, **(options | kwargs))


def run(remote: FakeRemote, body) -> None:
    async def main() -> None:
        driver = make(remote)
        await driver.connect()
        try:
            await body(driver)
        finally:
            await driver.close()

    asyncio.run(main())


def test_display_text_of_a_recorded_frame() -> None:
    line = '304551 RX 0xce81 hex=feeffe10800c01205e00344b7c3132307c4c text="....... ^.4K|120|L"'
    assert display_text(line) == "4K|120|L"
    assert display_text(frame(".00:00:07")) == ".00:00:07"
    assert display_text("1 RX 0xce81 hex=feeffe02800101 text=\"\"") is None
    assert display_text("1 TX shutter") is None


def test_mode_text_is_compared_with_the_wanted_settings() -> None:
    assert mode_mismatches("4K|120|L", WANTED) == {}
    assert mode_mismatches("4K|60|L", WANTED) == {"fps": (120, "60")}


def test_start_and_stop_are_confirmed_by_the_display() -> None:
    remote = FakeRemote()

    async def body(driver) -> None:
        assert (await driver.arm(WANTED)).ok
        await asyncio.sleep(0.1)
        assert driver.status.storage_remaining_s == 13500
        started = await driver.start()
        assert started.ok and started.confirm_ts and remote.recording
        stopped = await driver.stop()
        assert stopped.ok and stopped.confirm_ts and not remote.recording
        assert remote.presses == 2

    run(remote, body)


def test_arm_reports_a_wrong_mode() -> None:
    async def body(driver) -> None:
        result = await driver.arm(WANTED)
        assert not result.ok and result.mismatches == {"fps": (120, "60")}

    run(FakeRemote(mode="4K|60|L"), body)


def test_stop_does_not_press_the_shutter_of_an_idle_camera() -> None:
    remote = FakeRemote()

    async def body(driver) -> None:
        assert (await driver.stop()).ok
        assert remote.presses == 0

    run(remote, body)


def test_nothing_is_pressed_when_the_camera_is_silent() -> None:
    remote = FakeRemote()

    async def body(driver) -> None:
        remote.connected = False
        await asyncio.sleep(0.8)
        assert driver.status.link == LinkState.DOWN
        assert not (await driver.arm({})).ok
        assert not (await driver.start()).ok
        assert not (await driver.stop()).ok
        assert remote.presses == 0

    run(remote, body)


def test_a_disconnect_takes_the_link_down_and_the_camera_can_return() -> None:
    remote = FakeRemote()

    async def body(driver) -> None:
        remote.connected = False
        remote.line("2000 DISCONNECTED reason=531")
        await asyncio.sleep(0.1)
        assert driver.status.link == LinkState.DOWN
        remote.connected = True
        await asyncio.sleep(0.2)
        assert driver.status.link == LinkState.UP

    run(remote, body)


def test_a_start_the_camera_ignores_is_not_confirmed() -> None:
    async def body(driver) -> None:
        result = await driver.start()
        assert not result.ok and "not confirmed" in (result.error or "")

    run(FakeRemote(obeys=False), body)


def test_a_port_that_fails_is_reopened() -> None:
    remote = FakeRemote()

    async def body(driver) -> None:
        remote.broken = True
        await asyncio.sleep(0.2)
        assert driver.status.link == LinkState.DOWN
        remote.broken = False
        await asyncio.sleep(0.4)
        assert driver.status.link == LinkState.UP

    run(remote, body)


def test_the_daemon_builds_the_driver_from_the_configuration() -> None:
    cfg = parse_config({"camera": [{"label": "ace", "method": "insta360_ble", "serial_port": "COM9"}]})
    driver = build_driver(cfg.cameras[0], cfg)
    assert isinstance(driver, Insta360RemoteDriver) and driver.port == "COM9"
    with pytest.raises(ConfigError, match="serial_port"):
        build_driver(CameraConfig("ace", "insta360_ble"), cfg)
