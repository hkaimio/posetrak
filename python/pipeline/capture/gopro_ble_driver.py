# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""Driver for a GoPro controlled over Bluetooth (Hero11 and other cameras without COHN).

The link is kept by a background task that reconnects when it drops, keeps the
camera awake, and reads its status. Recording is confirmed from the camera's
encoding status.

Two points about the Open GoPro library (0.22) decide how it is used here:

* While connecting it waits for the camera's COHN (WLAN) status. A Hero11 has
  no COHN and answers with something the library does not recognise, so every
  connection times out unless that step is left out.
* Its own state handling holds back every command except "stop" for as long as
  the camera records, so the recording status cannot be asked. It is switched
  off, and this driver keeps the link alive and serialises the requests itself.

Videos are not copied over Bluetooth; they are taken off the camera by hand.
"""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import logging
from collections.abc import Awaitable, Callable
from typing import Any

from pipeline.capture.devices import (
    ArmResult,
    CameraDriver,
    CommandResult,
    DeviceState,
    DeviceStatus,
    LinkState,
    ModeSpec,
    SettingSpec,
)
from pipeline.capture.gopro_profile import (
    FLAT_MODE_VIDEO,
    SUPPORTED,
    ProfileError,
    label as setting_label,
    mode_settings,
    translate,
)
from posetrak.db.capture_control import utc_now_iso

logger = logging.getLogger(__name__)

#: Open GoPro setting id -> attribute of the library's ``ble_setting``. These are the settings
#: a capture mode can name that the library can set over Bluetooth.
BLE_SETTINGS: dict[int, str] = {2: "video_resolution", 3: "frames_per_second", 121: "video_lens", 135: "hypersmooth"}
#: symbolic names of those settings, for settings editors
BLE_SETTING_NAMES: tuple[str, ...] = ("resolution", "fps", "lens", "hypersmooth")

NETWORK_NAME = "Bluetooth"

#: Longest pause between connection attempts to a camera that cannot be reached. Every attempt wakes
#: the camera, so a camera that is away is tried rarely.
RECONNECT_MAX_PAUSE_S = 60.0

#: ``opener(serial)`` returns an unconnected camera object of the library
Opener = Callable[[str], Any]


async def _nothing(*args: Any, **kwargs: Any) -> None:
    return None


def open_sdk_camera(serial: str) -> Any:
    """A camera object of the Open GoPro library for Bluetooth control (see the module notes)."""
    from open_gopro import WirelessGoPro

    from pipeline.capture.gopro_ble import SDK_STATE_DIR, null_wifi_adapter

    logging.getLogger("open_gopro").setLevel(logging.WARNING)
    SDK_STATE_DIR.mkdir(parents=True, exist_ok=True)
    gopro = WirelessGoPro(
        target=serial,
        interfaces={WirelessGoPro.Interface.BLE},
        cohn_db=SDK_STATE_DIR / f"{serial}.json",
        wifi_adapter=null_wifi_adapter(),
        maintain_state=False,
    )
    for name in ("open", "wait_until_ready", "close"):
        setattr(gopro.cohn, name, _nothing)
    return gopro


class CameraRefused(RuntimeError):
    """The camera answered a request with an error."""


class GoProBleDriver(CameraDriver):
    """One GoPro controlled over Bluetooth.

    Parameters
    ----------
    label:
        Camera label, as in the registry.
    serial:
        The digits in the camera's Bluetooth name ``"GoPro <serial>"``.
    opener:
        Makes the library's camera object; tests pass their own.
    poll_interval_s:
        How often status is read.
    keep_alive_s:
        How often the camera is told to stay connected.
    connect_timeout_s:
        Longest one connection attempt may take.
    connect_wait_s:
        How long :meth:`connect` waits for the first attempt before leaving it running.
    answer_timeout_s:
        Longest wait for the answer to one request.
    confirm_timeout_s:
        How long start and stop wait for the camera to confirm.
    wake_timeout_s:
        How long :meth:`wake` waits for the link to come up.
    open_timeout_s:
        How long the library may try to find and connect to the camera in one attempt. The first
        connection to a camera that has just been woken can take over 20 s; an attempt given up
        earlier leaves a half-made link behind, and the next one fails to find the camera's services.
    """

    confidence = "confirmed"
    settings_control = "driver"
    link_on_demand = True

    def __init__(
        self,
        label: str,
        serial: str,
        *,
        opener: Opener = open_sdk_camera,
        poll_interval_s: float = 2.0,
        keep_alive_s: float = 3.0,
        connect_timeout_s: float = 90.0,
        connect_wait_s: float = 8.0,
        answer_timeout_s: float = 5.0,
        confirm_timeout_s: float = 4.0,
        wake_timeout_s: float = 70.0,
        open_timeout_s: int = 45,
    ) -> None:
        super().__init__(label)
        self.serial = serial
        self._opener = opener
        self._poll_interval = poll_interval_s
        self._keep_alive_interval = keep_alive_s
        self._connect_timeout = connect_timeout_s
        self._connect_wait = connect_wait_s
        self._answer_timeout = answer_timeout_s
        self._confirm_timeout = confirm_timeout_s
        self._wake_timeout = wake_timeout_s
        self._open_timeout = open_timeout_s
        self._camera: Any = None
        self._lock = asyncio.Lock()
        self._task: asyncio.Task[None] | None = None
        self._first_attempt = asyncio.Event()
        self._failures = 0
        #: setting id -> option the camera was armed with
        self._expected: dict[int, int] = {}

    def supported_settings(self) -> dict[str, SettingSpec]:
        return {name: SettingSpec(name, SUPPORTED[name]) for name in BLE_SETTING_NAMES}

    def mode_settings(self, mode: ModeSpec) -> dict[str, Any]:
        return mode_settings(mode)

    # -- link ----------------------------------------------------------------

    async def connect(self) -> None:
        self._first_attempt.clear()
        self._task = asyncio.create_task(self._keep_link(), name=f"{self.label}-bluetooth")
        # Connecting can take longer than the caller is willing to wait; it goes on by itself.
        with contextlib.suppress(asyncio.TimeoutError):
            await asyncio.wait_for(self._first_attempt.wait(), self._connect_wait)

    async def wake(self) -> None:
        if self._task is None:
            await self.connect()
        loop = asyncio.get_running_loop()
        deadline = loop.time() + self._wake_timeout
        while self._status.link != LinkState.UP and loop.time() < deadline:
            await asyncio.sleep(0.1)

    async def sleep(self) -> None:
        await self.close()

    async def close(self) -> None:
        if self._task is not None:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task
            self._task = None
        await self._drop()
        self._set_status(DeviceStatus())

    async def _keep_link(self) -> None:
        loop = asyncio.get_running_loop()
        pause = self._poll_interval
        next_poll = loop.time()
        while True:
            try:
                if self._camera is None or not self._camera.is_ble_connected:
                    if self._camera is not None:
                        logger.warning("%s: Bluetooth link lost", self.label)
                        await self._lose_link()
                    try:
                        await self._open()
                        pause = self._poll_interval
                        next_poll = loop.time()
                    finally:
                        self._first_attempt.set()
                await self._request(lambda camera: camera.keep_alive())
                if loop.time() >= next_poll:
                    await self._refresh()
                    next_poll = loop.time() + self._poll_interval
                self._failures = 0
                await asyncio.sleep(min(self._keep_alive_interval, self._poll_interval))
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001  (the task must outlive any one failure)
                self._failures += 1
                logger.info("%s: Bluetooth: %r", self.label, exc)
                # A request that went unanswered can leave the library out of step with the
                # camera, so two failures in a row start the link again.
                if self._camera is None or self._failures >= 2:
                    await self._lose_link()
                    await asyncio.sleep(pause)
                    pause = min(pause * 2, RECONNECT_MAX_PAUSE_S)
                else:
                    await asyncio.sleep(self._poll_interval)

    async def _open(self) -> None:
        camera = self._opener(self.serial)
        try:
            await asyncio.wait_for(camera.open(timeout=self._open_timeout, retries=2), self._connect_timeout)
        except BaseException:
            await self._release(camera)
            raise
        self._camera = camera
        logger.info("%s: connected over Bluetooth", self.label)

    async def _drop(self) -> None:
        camera, self._camera = self._camera, None
        if camera is not None:
            await self._release(camera)

    async def _release(self, camera: Any) -> None:
        """Close a camera object and make sure the Bluetooth connection under it is closed too.

        The library closes the connection only for a link it has finished opening. A connection
        that was made but failed later (pairing, characteristic discovery) is left open, which
        keeps the camera awake and answering to nobody; it is closed here directly.
        """
        try:
            await asyncio.wait_for(camera.close(), self._answer_timeout)
        except Exception as exc:  # noqa: BLE001  (a link that is gone may not close cleanly)
            logger.debug("%s: closing the link failed: %r", self.label, exc)
        client = getattr(camera, "_ble", None)
        try:
            if client is not None and client.is_connected:
                await asyncio.wait_for(client.close(), self._answer_timeout)
        except Exception as exc:  # noqa: BLE001
            logger.debug("%s: closing the half-open connection failed: %r", self.label, exc)

    async def _lose_link(self) -> None:
        await self._drop()
        self._failures = 0
        self._set_status(DeviceStatus(state=DeviceState.OFFLINE, link=LinkState.DOWN))

    async def _request(self, make: Callable[[Any], Awaitable[Any]]) -> Any:
        """Send one request and return the data of the answer."""
        async with self._lock:
            if self._camera is None:
                raise ConnectionError("not connected")
            response = await asyncio.wait_for(make(self._camera), self._answer_timeout)
        if response is True or response is False:  # keep_alive answers with a flag
            if not response:
                raise CameraRefused("keep alive failed")
            return None
        if not response.ok:
            raise CameraRefused(str(response.status))
        return response.data

    async def _status_value(self, name: str) -> Any:
        return await self._request(lambda camera: getattr(camera.ble_status, name).get_value())

    async def _setting_value(self, setting_id: int) -> Any:
        return await self._request(lambda camera: getattr(camera.ble_setting, BLE_SETTINGS[setting_id]).get_value())

    async def _refresh(self) -> DeviceStatus:
        battery = int(await self._status_value("internal_battery_percentage"))
        storage = int(await self._status_value("remaining_video_time"))
        overheating = bool(await self._status_value("overheating"))
        # Read last: a recording started while the other values were being read must not be
        # followed by a status that says the camera is not recording.
        recording = bool(await self._status_value("encoding"))
        status = DeviceStatus(
            state=DeviceState.READY,
            link=LinkState.UP,
            battery_pct=battery,
            storage_remaining_s=storage,
            overheating=overheating,
            recording=recording,
            detail={"network": NETWORK_NAME},
        )
        self._set_status(status)
        return status

    # -- arm -----------------------------------------------------------------

    async def arm(self, settings: dict[str, Any]) -> ArmResult:
        try:
            wanted = translate(settings)
        except ProfileError as exc:
            return ArmResult(False, (str(exc),))
        unsupported = [setting_label(i, o)[0] for i, o in wanted.items() if i not in BLE_SETTINGS]
        if unsupported:
            return ArmResult(False, (f"cannot be set over Bluetooth: {', '.join(unsupported)}",))
        self._expected = wanted
        try:
            if (await self._refresh()).recording:
                return ArmResult(False, ("camera is recording",))
            if await self._status_value("flatmode") != FLAT_MODE_VIDEO and not await self._enter_video_mode():
                return ArmResult(False, ("could not switch the camera to video mode",))
            problems: list[str] = []
            # Which options a setting offers depends on the earlier ones; translate() keeps that order.
            for setting_id, option in wanted.items():
                current = await self._setting_value(setting_id)
                if int(current) == option:
                    continue
                name, value = setting_label(setting_id, option)
                try:
                    await self._request(
                        lambda camera, i=setting_id, v=type(current)(option): getattr(camera.ble_setting, BLE_SETTINGS[i]).set(v)
                    )
                except (CameraRefused, ValueError) as exc:
                    problems.append(f"camera refused {name}={value} ({exc})")
            mismatches = await self._drift()
        except Exception as exc:  # noqa: BLE001
            return ArmResult(False, (self._unreachable(exc),))
        if mismatches:
            problems.append("settings did not take effect")
        return ArmResult(not problems, tuple(problems), mismatches)

    async def _enter_video_mode(self) -> bool:
        from open_gopro.models import proto

        await self._request(
            lambda camera: camera.ble_command.load_preset_group(group=proto.EnumPresetGroup.PRESET_GROUP_ID_VIDEO)
        )
        for _ in range(25):
            if await self._status_value("flatmode") == FLAT_MODE_VIDEO:
                return True
            await asyncio.sleep(0.2)
        return False

    async def _drift(self) -> dict[str, tuple[Any, Any]]:
        """Settings that differ from the ones applied at arm time, as name -> (wanted, actual)."""
        diffs: dict[str, tuple[Any, Any]] = {}
        for setting_id, option in self._expected.items():
            actual = int(await self._setting_value(setting_id))
            if actual != option:
                name, wanted = setting_label(setting_id, option)
                diffs[name] = (wanted, setting_label(setting_id, actual)[1])
        return diffs

    def _unreachable(self, exc: Exception) -> str:
        return f"camera not reachable over Bluetooth ({type(exc).__name__})"

    # -- start and stop --------------------------------------------------------

    async def start(self) -> CommandResult:
        cmd_ts = utc_now_iso()
        try:
            if await self._status_value("encoding"):
                return CommandResult(False, cmd_ts, error="camera is already recording")
            mode = await self._status_value("flatmode")
            if mode != FLAT_MODE_VIDEO:
                return CommandResult(False, cmd_ts, error=f"camera is not in video mode (mode {int(mode)})")
            drift = await self._drift()
        except Exception as exc:  # noqa: BLE001
            return CommandResult(False, cmd_ts, error=self._unreachable(exc))
        if drift:
            changed = ", ".join(f"{k}: wanted {w}, is {a}" for k, (w, a) in drift.items())
            return CommandResult(False, cmd_ts, error=f"settings changed since arming ({changed})")
        return await self._shutter(True)

    async def stop(self) -> CommandResult:
        return await self._shutter(False)

    async def _shutter(self, on: bool) -> CommandResult:
        from open_gopro.models.constants import Toggle

        op = "start" if on else "stop"
        loop = asyncio.get_running_loop()
        deadline = loop.time() + self._confirm_timeout
        cmd_ts = utc_now_iso()
        ack_ts: str | None = None
        try:
            await self._request(
                lambda camera: camera.ble_command.set_shutter(shutter=Toggle.ENABLE if on else Toggle.DISABLE)
            )
            ack_ts = utc_now_iso()
        except CameraRefused as exc:
            return CommandResult(False, cmd_ts, error=f"camera refused {op} ({exc})")
        except Exception as exc:  # noqa: BLE001  (the command may have arrived although the answer did not)
            error = self._unreachable(exc)
        while True:
            try:
                status = bool(await self._status_value("encoding"))
            except Exception as exc:  # noqa: BLE001
                error, status = self._unreachable(exc), None
            if status is on:
                self._set_recording(on)
                return CommandResult(True, cmd_ts, ack_ts, utc_now_iso())
            if loop.time() >= deadline:
                break
            await asyncio.sleep(0.1)
        if ack_ts is None:
            return CommandResult(False, cmd_ts, error=f"{op} not delivered: {error}")
        return CommandResult(False, cmd_ts, ack_ts, error=f"{op} not confirmed within {self._confirm_timeout:g} s")

    def _set_recording(self, recording: bool) -> None:
        """Publish a confirmed recording state without waiting for the next poll."""
        if self._status.link == LinkState.UP:
            self._set_status(dataclasses.replace(self._status, recording=recording))
