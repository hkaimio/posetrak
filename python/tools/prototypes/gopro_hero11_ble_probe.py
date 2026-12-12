# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""gopro_hero11_ble_probe.py — hardware probe for controlling a Hero11 over Bluetooth.

A Hero11 cannot join a WLAN, so starting and stopping it remotely goes through
Bluetooth. The probe answers, on a real camera:

  * Does it pair and connect from this computer, and what does it report about
    itself?  (`info`)
  * Do start and stop work, is recording confirmed by the camera's status, and
    how long does each take?  (`record`)
  * Can the capture mode be read and set, and which values does the camera
    offer?  (`info`, `set`)
  * Does the link stay up while idle, and does it come back after the camera
    was out of reach or switched off?  (`link`)
  * Can a sleeping camera be woken?  (`wake`)

Cameras are addressed by the digits of their Bluetooth name ("GoPro 1234").
A camera that has never been paired with this computer must be in pairing mode
for the first connection. Give several serials to `record` to connect and
record them at the same time.

Connecting sets the camera's clock from this computer. `record` and `wake`
leave short clips on the card; nothing is ever deleted.

Every result is printed and appended to <out>/hero11_probe.jsonl.

  python python/tools/prototypes/gopro_hero11_ble_probe.py scan
  python python/tools/prototypes/gopro_hero11_ble_probe.py info 1234
  python python/tools/prototypes/gopro_hero11_ble_probe.py record 1234 --seconds 5 --repeat 3
  python python/tools/prototypes/gopro_hero11_ble_probe.py stop 1234
  python python/tools/prototypes/gopro_hero11_ble_probe.py set 1234 --resolution NUM_4K --fps NUM_120_0
  python python/tools/prototypes/gopro_hero11_ble_probe.py link 1234 --minutes 20
  python python/tools/prototypes/gopro_hero11_ble_probe.py wake 1234 --after 120
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
import traceback
from collections.abc import Awaitable
from datetime import datetime
from pathlib import Path
from typing import Any

from pipeline.capture.gopro_ble import SDK_STATE_DIR, null_wifi_adapter, scan_cameras

#: statuses read by `info` and `link`
STATUSES = (
    "encoding",
    "busy",
    "ready",
    "internal_battery_percentage",
    "overheating",
    "sd_card_remaining",
    "remaining_video_time",
)
#: settings that make up a capture mode, plus the one that switches the camera off
SETTINGS = ("video_resolution", "frames_per_second", "video_lens", "hypersmooth", "auto_power_down")
#: a command or query that has not answered by then has failed
ANSWER_TIMEOUT_S = 15.0
CONNECT_TIMEOUT_S = 90.0
#: how often an idle link is told to stay open
KEEP_ALIVE_S = 3.0

OUT = Path("gopro_probe")


def report(event: str, **fields: Any) -> None:
    """Print a result and keep it in the output file."""
    print(f"[{datetime.now():%H:%M:%S}] {event} " + " ".join(f"{k}={v}" for k, v in fields.items()), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "hero11_probe.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps({"at": datetime.now().isoformat(timespec="milliseconds"), "event": event, **fields}, default=str) + "\n")


async def answer(call: Awaitable[Any]) -> Any:
    """The data of a camera's answer; raises if it refused or did not answer."""
    response = await asyncio.wait_for(call, ANSWER_TIMEOUT_S)
    if not response.ok:
        raise RuntimeError(f"the camera answered {response.status}")
    return response.data


def show(value: Any) -> Any:
    return getattr(value, "name", value)


async def _nothing(*args: Any, **kwargs: Any) -> None:
    return None


def open_camera(serial: str) -> Any:
    """An SDK camera object for Bluetooth only, without the SDK's own state handling.

    With that handling on, the SDK holds back every command but "stop" for as long as the
    camera is recording, so the recording status cannot be asked. Without it the link has to
    be kept open by the caller.
    """
    from open_gopro import WirelessGoPro

    SDK_STATE_DIR.mkdir(parents=True, exist_ok=True)
    return WirelessGoPro(
        target=serial,
        interfaces={WirelessGoPro.Interface.BLE},
        cohn_db=SDK_STATE_DIR / f"{serial}.json",
        wifi_adapter=null_wifi_adapter(),
        maintain_state=False,
    )


async def keep_alive(gopro: Any) -> None:
    while True:
        await asyncio.sleep(KEEP_ALIVE_S)
        if gopro.is_ble_connected:
            try:
                await asyncio.wait_for(gopro.keep_alive(), ANSWER_TIMEOUT_S)
            except Exception as exc:  # noqa: BLE001  (a lost link shows in the next command)
                report("keep_alive_failed", error=repr(exc))


async def connect(serial: str) -> Any:
    started = time.monotonic()
    gopro = open_camera(serial)
    # The SDK asks every camera for its COHN (WLAN) status while connecting and waits for the
    # answer. A Hero11 has no COHN and replies with something the SDK does not recognise, so
    # that step has to be left out or every connection times out.
    for name in ("open", "wait_until_ready", "close"):
        setattr(gopro.cohn, name, _nothing)
    await asyncio.wait_for(gopro.open(timeout=15, retries=3), CONNECT_TIMEOUT_S)
    gopro.keep_alive_task = asyncio.create_task(keep_alive(gopro))
    report("connected", camera=serial, seconds=round(time.monotonic() - started, 1))
    return gopro


async def disconnect(gopro: Any) -> None:
    gopro.keep_alive_task.cancel()
    try:
        await asyncio.wait_for(gopro.close(), ANSWER_TIMEOUT_S)
    except Exception as exc:  # noqa: BLE001  (a link that is already gone may not close cleanly)
        report("close_failed", error=repr(exc))


async def read_statuses(gopro: Any, serial: str) -> None:
    values = {}
    for name in STATUSES:
        try:
            values[name] = show(await answer(getattr(gopro.ble_status, name).get_value()))
        except Exception as exc:  # noqa: BLE001  (which queries work is part of the answer)
            values[name] = f"failed: {exc!r}"
    report("status", camera=serial, **values)


async def wait_encoding(gopro: Any, wanted: bool, timeout_s: float = 10.0) -> None:
    async def poll() -> None:
        while bool(await answer(gopro.ble_status.encoding.get_value())) is not wanted:
            await asyncio.sleep(0.2)

    await asyncio.wait_for(poll(), timeout_s)


async def set_shutter(gopro: Any, serial: str, on: bool) -> None:
    from open_gopro.models.constants import Toggle

    started = time.monotonic()
    await answer(gopro.ble_command.set_shutter(shutter=Toggle.ENABLE if on else Toggle.DISABLE))
    answered = time.monotonic() - started
    await wait_encoding(gopro, on)
    report(
        "started" if on else "stopped",
        camera=serial,
        answered_s=round(answered, 2),
        confirmed_s=round(time.monotonic() - started, 2),
    )


async def cmd_scan(args: argparse.Namespace) -> None:
    cameras = await scan_cameras(args.seconds)
    for camera in cameras:
        report("found", camera=camera.serial, address=camera.address, rssi=camera.rssi)
    if not cameras:
        report("found_nothing", seconds=args.seconds)


async def cmd_info(args: argparse.Namespace) -> None:
    gopro = await connect(args.serial)
    try:
        hardware = await answer(gopro.ble_command.get_hardware_info())
        report(
            "hardware",
            camera=args.serial,
            model=hardware.model_name,
            firmware=hardware.firmware_version,
            serial_number=hardware.serial_number,
        )
        await read_statuses(gopro, args.serial)
        for name in SETTINGS:
            setting = getattr(gopro.ble_setting, name)
            try:
                value = show(await answer(setting.get_value()))
            except Exception as exc:  # noqa: BLE001
                value = f"failed: {exc!r}"
            try:
                offered = [show(v) for v in await answer(setting.get_capabilities_values())]
            except Exception as exc:  # noqa: BLE001
                offered = f"failed: {exc!r}"
            report("setting", camera=args.serial, name=name, value=value, offered=offered)
    finally:
        await disconnect(gopro)


async def cmd_record(args: argparse.Namespace) -> None:
    cameras = {}
    try:
        for serial in args.serials:  # one at a time: a failure names its camera
            cameras[serial] = await connect(serial)
        for take in range(1, args.repeat + 1):
            report("take", number=take, cameras=len(cameras))
            try:
                await asyncio.gather(*(set_shutter(g, s, True) for s, g in cameras.items()))
                await asyncio.sleep(args.seconds)
            finally:
                await asyncio.gather(*(set_shutter(g, s, False) for s, g in cameras.items()))
            await asyncio.sleep(2)
    finally:
        for gopro in cameras.values():
            await disconnect(gopro)


async def cmd_stop(args: argparse.Namespace) -> None:
    """Stop a camera that was left recording."""
    gopro = await connect(args.serial)
    try:
        await read_statuses(gopro, args.serial)
        await set_shutter(gopro, args.serial, False)
        await read_statuses(gopro, args.serial)
    finally:
        await disconnect(gopro)


async def cmd_set(args: argparse.Namespace) -> None:
    wanted = {"video_resolution": args.resolution, "frames_per_second": args.fps, "video_lens": args.lens}
    gopro = await connect(args.serial)
    try:
        for name, value_name in wanted.items():
            if value_name is None:
                continue
            setting = getattr(gopro.ble_setting, name)
            before = await answer(setting.get_value())
            value = type(before)[value_name]
            started = time.monotonic()
            try:
                await answer(setting.set(value))
            except Exception as exc:  # noqa: BLE001  (a refused combination is part of the answer)
                report("set_failed", camera=args.serial, name=name, value=value_name, error=repr(exc))
                continue
            report(
                "set",
                camera=args.serial,
                name=name,
                before=show(before),
                wanted=value_name,
                after=show(await answer(setting.get_value())),
                seconds=round(time.monotonic() - started, 2),
            )
    finally:
        await disconnect(gopro)


async def cmd_link(args: argparse.Namespace) -> None:
    """Hold the link and reconnect when it drops. Walk away with the camera, or switch it off and on."""
    gopro = await connect(args.serial)
    lost_at: float | None = None
    deadline = time.monotonic() + args.minutes * 60
    try:
        while time.monotonic() < deadline:
            if gopro is not None and gopro.is_ble_connected:
                await read_statuses(gopro, args.serial)
                await asyncio.sleep(args.every)
                continue
            if lost_at is None:
                lost_at = time.monotonic()
                report("link_lost", camera=args.serial)
            if gopro is not None:
                await disconnect(gopro)
                gopro = None
            try:
                gopro = await connect(args.serial)
            except Exception as exc:  # noqa: BLE001  (the camera is still away)
                report("reconnect_failed", camera=args.serial, error=repr(exc))
                await asyncio.sleep(args.every)
                continue
            report("link_back", camera=args.serial, away_s=round(time.monotonic() - lost_at, 1))
            lost_at = None
    finally:
        if gopro is not None:
            await disconnect(gopro)


async def cmd_wake(args: argparse.Namespace) -> None:
    gopro = await connect(args.serial)
    try:
        await answer(gopro.ble_command.sleep())
        report("sleeping", camera=args.serial, wait_s=args.after)
    finally:
        await disconnect(gopro)
    await asyncio.sleep(args.after)
    gopro = await connect(args.serial)
    try:
        await read_statuses(gopro, args.serial)
        try:
            await set_shutter(gopro, args.serial, True)
            await asyncio.sleep(3)
        finally:
            await set_shutter(gopro, args.serial, False)
    finally:
        await disconnect(gopro)


def main() -> None:
    global OUT
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    parser.add_argument("--out", type=Path, default=OUT, help="directory for the results")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("scan", help="cameras advertising nearby")
    p.add_argument("--seconds", type=float, default=8.0)
    p = sub.add_parser("info", help="model, firmware, statuses and capture settings")
    p.add_argument("serial")
    p = sub.add_parser("record", help="start and stop, with confirmation and timing")
    p.add_argument("serials", nargs="+")
    p.add_argument("--seconds", type=float, default=5.0)
    p.add_argument("--repeat", type=int, default=1)
    p = sub.add_parser("stop", help="stop a camera that was left recording")
    p.add_argument("serial")
    p = sub.add_parser("set", help="set the capture mode and read it back")
    p.add_argument("serial")
    p.add_argument("--resolution", help="value name shown by info, e.g. NUM_4K")
    p.add_argument("--fps", help="e.g. NUM_120_0")
    p.add_argument("--lens", help="e.g. LINEAR")
    p = sub.add_parser("link", help="hold the link, report drops and reconnect")
    p.add_argument("serial")
    p.add_argument("--minutes", type=float, default=15.0)
    p.add_argument("--every", type=float, default=15.0, help="seconds between status reads")
    p = sub.add_parser("wake", help="put the camera to sleep, wake it and record")
    p.add_argument("serial")
    p.add_argument("--after", type=float, default=60.0, help="seconds to leave it asleep")

    args = parser.parse_args()
    OUT = args.out
    command = {"scan": cmd_scan, "info": cmd_info, "record": cmd_record, "stop": cmd_stop, "set": cmd_set, "link": cmd_link, "wake": cmd_wake}
    try:
        asyncio.run(command[args.command](args))
    except KeyboardInterrupt:
        report("interrupted")
    except Exception as exc:  # noqa: BLE001  (a failed probe is a result to keep)
        report("failed", command=args.command, error=repr(exc), trace=traceback.format_exc())
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
