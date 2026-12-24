# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""CaptureController: arm, start and stop a group of cameras and log what happened.

One controller owns a set of camera drivers and one session database. A take
goes through the phases ``IDLE -> ARMING -> ARMED -> STARTING -> RECORDING ->
STOPPING -> STOPPED``; every camera has its own :class:`DeviceState` inside
that, so a single failing camera never blocks the others. Commands fan out to
all cameras in parallel with a timeout, and each camera's outcome is written
to ``capture_events`` as soon as it is known.

All methods run on the event loop thread; the session connection is used from
that thread only.
"""

from __future__ import annotations

import asyncio
import contextlib
import datetime
import enum
import json
import logging
import shutil
import sqlite3
from collections.abc import Callable
from pathlib import Path
from dataclasses import dataclass, field
from typing import Any

from pipeline.capture.devices import (
    ArmResult,
    CameraDriver,
    CommandResult,
    DeviceState,
    DeviceStatus,
    LinkState,
    ManualDriver,
    OffloadError,
)
from pipeline.capture.events import EventBus
from pipeline.capture.modes import ModeChoice, ModePlanner
from pipeline.capture.offload_flow import CaptureOffloader, OffloadTarget
from pipeline.capture import offload_manifest
from posetrak.db import capture_json, capture_plans
from posetrak.db.capture_control import (
    CaptureEvent,
    add_bookmark,
    get_bookmark,
    list_bookmarks,
    update_bookmark,
    upsert_capture_event,
    utc_now_iso,
)
from posetrak.db.db import DEFAULT_REGISTRY_PATH, create_capture
from posetrak.db.capture_db import note_folder
from posetrak.db.folder_writer import export_capture, find_folder, folder_state, foreign_work

logger = logging.getLogger(__name__)

BATTERY_LOW_PCT = 15
STORAGE_LOW_S = 300
#: states of a camera's copy in which its video is on its way
COMING = ("waiting", "copying", "registering")
SCAN_TIMEOUT_S = 3.0  # how long arming waits for a destination that does not answer


class CapturePhase(enum.StrEnum):
    IDLE = "idle"
    ARMING = "arming"
    ARMED = "armed"
    STARTING = "starting"
    RECORDING = "recording"
    STOPPING = "stopping"
    STOPPED = "stopped"


#: prefix of the checklist items that ask the operator to set a camera by hand
_MODE_ITEM = "mode:"


def _parse_ts(text: str) -> datetime.datetime:
    """An ISO 8601 time of the daemon's clock as an aware datetime (UTC when it states no zone)."""
    value = datetime.datetime.fromisoformat(text)
    return value if value.tzinfo else value.replace(tzinfo=datetime.timezone.utc)


class CaptureStateError(RuntimeError):
    """A command was issued in a phase that does not allow it."""


@dataclass(frozen=True)
class CameraSlot:
    """A camera taking part in captures."""

    label: str
    camera_instance_id: str
    driver: CameraDriver


@dataclass(frozen=True)
class ChecklistItem:
    """Something the operator must confirm before arming completes."""

    id: str
    label: str
    camera: str | None = None


@dataclass(frozen=True)
class Alert:
    kind: str
    camera: str | None
    message: str
    ts: str


@dataclass(frozen=True)
class CameraOutcome:
    """What a start or stop command did on one camera."""

    label: str
    ok: bool
    confidence: str
    cmd_ts: str | None = None
    ack_ts: str | None = None
    confirm_ts: str | None = None
    error: str | None = None


@dataclass(frozen=True)
class ArmReport:
    ready: bool
    cameras: dict[str, ArmResult]
    problems: dict[str, tuple[str, ...]]
    open_checklist: tuple[str, ...]


@dataclass(frozen=True)
class CaptureReport:
    capture_id: str | None
    outcomes: dict[str, CameraOutcome]

    @property
    def ok(self) -> bool:
        return bool(self.outcomes) and all(o.ok for o in self.outcomes.values())


@dataclass
class _Camera:
    slot: CameraSlot
    state: DeviceState = DeviceState.OFFLINE
    fault: str | None = None
    status: DeviceStatus = field(default_factory=DeviceStatus)
    enabled: bool = True
    in_capture: bool = False
    overridden: bool = False
    #: the mode chosen at the last arm; None before any arm or without a planner
    mode: ModeChoice | None = None
    start: CameraOutcome | None = None
    stop: CameraOutcome | None = None

    @property
    def label(self) -> str:
        return self.slot.label

    @property
    def driver(self) -> CameraDriver:
        return self.slot.driver


class CaptureController:
    """Orchestrates a group of cameras for one session.

    Parameters
    ----------
    slots:
        The cameras. ``camera_instance_id`` is the registry id recorded in
        ``capture_events``.
    session:
        Open session database connection.
    session_id:
        ``mocap_sessions.id`` new captures are created under.
    settings:
        Profile settings handed to every driver at arm time when no mode is chosen for it.
    planner:
        Chooses a capture mode for every camera at arm time; without one every
        camera gets the profile settings.
    offload_dir:
        Where the recordings of a capture are copied to; None disables copying them.
    registry_path:
        Camera registry used to register copied videos; None means the default registry.
    auto_offload:
        Copy the recordings automatically when a capture has stopped.
    delete_after_offload:
        Delete a recording from its camera once the copy has been checked and registered.
    offload_registrar:
        Replaces the registration of copied videos, for simulated cameras.
    checklist:
        Items the operator must tick before the controller reports ready.
    wake_timeout_s:
        How long arming waits for a camera that is connected only when needed to come up.
    command_timeout_s:
        How long a start or stop may take on one camera before it counts as
        unconfirmed.
    """

    def __init__(
        self,
        slots: list[CameraSlot],
        session: sqlite3.Connection,
        session_id: str,
        *,
        settings: dict[str, Any] | None = None,
        planner: ModePlanner | None = None,
        offload_dir: Path | None = None,
        registry_path: Path | None = None,
        auto_offload: bool = False,
        delete_after_offload: bool = False,
        offload_registrar: Callable[..., Any] | None = None,
        wand_request: Path | None = None,
        wand_output_dir: Path | None = None,
        wand_workers: int = 3,
        wand_resource_cap: int | None = None,
        checklist: list[ChecklistItem] | None = None,
        command_timeout_s: float = 10.0,
        arm_timeout_s: float = 30.0,
        wake_timeout_s: float = 75.0,
        bus: EventBus | None = None,
        clock: Callable[[], str] = utc_now_iso,
    ) -> None:
        labels = [s.label for s in slots]
        if len(set(labels)) != len(labels):
            raise ValueError("duplicate camera labels")
        self._cameras = {s.label: _Camera(s) for s in slots}
        self._session = session
        self._session_id = session_id
        self._settings = dict(settings or {})
        self._planner = planner
        #: setup used by the last arm
        self.setup: str | None = None
        self._checklist = {c.id: c for c in checklist or []}
        self._ticked: set[str] = set()
        #: text of the mode checklist items as last shown, to keep a tick across arms
        self._mode_ticks: dict[str, str] = {}
        self._timeout = command_timeout_s
        self._arm_timeout = arm_timeout_s
        self._wake_timeout = wake_timeout_s
        self.bus = bus or EventBus()
        self._clock = clock
        self.phase = CapturePhase.IDLE
        self.capture_id: str | None = None
        self._used_number = 0  # the highest number of a capture folder in the destination
        self._destination_read = False  # whether the destination could be read when the cameras were armed
        self._scan: asyncio.Future[int] | None = None
        #: capture_plans.id the next capture gets; reset to None (no plan) when a capture starts
        self.next_plan_id: str | None = None
        #: (start sent, stop confirmed) of the current capture on the daemon's clock; bookmarks fall inside it
        self._recording_window: tuple[datetime.datetime, datetime.datetime | None] | None = None
        self._busy = False
        self._alerts: dict[tuple[str | None, str], Alert] = {}
        #: registry the capture folder's camera snapshot is read from; None for simulated cameras
        self._snapshot_registry = None if offload_registrar else (registry_path or DEFAULT_REGISTRY_PATH)
        #: registry the plans to choose from are read from; only one named by the caller
        self._plan_registry = None if offload_registrar else registry_path
        from pipeline.capture.wand_ingestion import WandIngestion

        database = next(
            (
                row[2]
                for row in session.execute("PRAGMA database_list")
                if row[1] == "main"
            ),
            None,
        )
        #: the session's file; None for a session in memory
        self._database = Path(database).resolve() if database else None
        self._wand = (
            WandIngestion(
                database,
                self.bus,
                target=wand_request,
                root=wand_output_dir,
                workers=wand_workers,
                resource_cap=wand_resource_cap,
                on_stored=self._mirror,
            )
            if database
            else None
        )
        self._exporting: set[str] = set()  # captures.id of the captures being exported
        self._offloader = CaptureOffloader(
            session,
            session_id,
            self.bus,
            destination=offload_dir,
            registry_path=registry_path,
            auto=auto_offload and offload_dir is not None,
            delete_after=delete_after_offload and offload_dir is not None,
            registrar=offload_registrar,
            on_finalized=self._wand.enqueue if self._wand else None,
            on_copied=self._mirror,
            on_alert=lambda camera, kind, message, active: self._toggle_alert(camera, kind, active, message),
        )
        #: whether copied videos are read with exiftool, which tells their capture mode
        self._reads_modes = offload_dir is not None and offload_registrar is None

    # -- lifecycle ---------------------------------------------------------

    async def connect(self) -> None:
        """Bring all drivers up. A driver that fails to connect leaves its camera faulted."""
        self._toggle_alert(None, "exiftool_missing", self._reads_modes and shutil.which("exiftool") is None,
                           "Captures will not be timed: install exiftool (exiftool.org) on the computer and restart "
                           "posetrak-capture.")
        if self._wand:
            self._wand.start()
        for cam in self._cameras.values():
            cam.driver.on_status(self._on_driver_status)

        async def one(cam: _Camera) -> None:
            if cam.driver.link_on_demand:
                return  # connected when a capture is armed
            try:
                await asyncio.wait_for(cam.driver.connect(), self._arm_timeout)
            except Exception as exc:  # noqa: BLE001
                logger.warning("%s: connect failed: %r", cam.label, exc)
                self._set_state(cam, DeviceState.FAULT, f"connect failed: {exc!r}")

        await asyncio.gather(*(one(c) for c in self._cameras.values()))
        self._offloader.refresh_incomplete()

    async def close(self) -> None:
        self._offloader.cancel()
        await self._offloader.wait()
        if self._wand:
            await self._wand.close()
        await asyncio.gather(
            *(c.driver.close() for c in self._cameras.values()), return_exceptions=True
        )

    # -- operator inputs ---------------------------------------------------

    def tick(self, item_id: str, done: bool = True) -> None:
        if item_id not in self._checklist:
            raise KeyError(item_id)
        (self._ticked.add if done else self._ticked.discard)(item_id)
        self.bus.publish("checklist", item=item_id, done=done)

    async def set_enabled(self, label: str, enabled: bool) -> None:
        """Include or exclude a camera from the next capture.

        A camera that is connected only when needed is disconnected when it is excluded.
        """
        if self.phase in (CapturePhase.STARTING, CapturePhase.RECORDING, CapturePhase.STOPPING):
            raise CaptureStateError("cameras cannot be added or removed during a capture")
        cam = self._cameras[label]
        if not enabled and cam.driver.link_on_demand:
            await self._sleep(cam)
        cam.enabled = enabled
        self.bus.publish("camera", **self._camera_view(self._cameras[label]))

    async def fallback_to_manual(self, label: str) -> None:
        """Replace a camera's driver with a :class:`ManualDriver` (broken-node escape hatch)."""
        cam = self._cameras[label]
        if self.phase in (CapturePhase.STARTING, CapturePhase.STOPPING):
            raise CaptureStateError("operation in progress")
        await asyncio.gather(cam.driver.close(), return_exceptions=True)
        driver = ManualDriver(label)
        driver.on_status(self._on_driver_status)
        cam.slot = CameraSlot(label, cam.slot.camera_instance_id, driver)
        cam.fault = None
        await driver.connect()
        self._set_state(cam, DeviceState.READY)

    def operator_override(self, label: str, recording: bool) -> None:
        """Record that the operator started (or stopped) a camera by hand.

        Used when a start did not confirm but the camera is seen recording, or
        for a camera with no remote control.
        """
        cam = self._cameras[label]
        if self.phase not in (CapturePhase.RECORDING, CapturePhase.STOPPING, CapturePhase.STOPPED):
            raise CaptureStateError("no capture to override")
        if self.capture_id is None or not cam.in_capture:
            raise CaptureStateError(f"{label} is not part of this capture")
        cam.overridden = True
        self._set_state(cam, DeviceState.RECORDING if recording else DeviceState.STOPPED)
        self._write_event(cam, status="operator_override", confidence="manual", notes="operator override")
        self._mirror()
        self._clear_alert(label, "start_failed")

    # -- commands ----------------------------------------------------------

    async def arm(self, setup: str | None = None, modes: dict[str, str] | None = None) -> ArmReport:
        """Pre-flight every enabled camera and report whether the group is ready.

        Parameters
        ----------
        setup:
            Name of the setup that chooses the cameras' capture modes; None takes the
            default one.
        modes:
            Per-camera mode names that override the setup for this capture.

        Raises
        ------
        ModeError
            If the setup or an overriding camera is unknown; nothing has been armed then.
        """
        self._require_phase("arm", CapturePhase.IDLE, CapturePhase.ARMED, CapturePhase.STOPPED)
        self._enter_busy()
        try:
            await self._offloader.give_up_away()
            self._require_no_offload()
            cams = [c for c in self._cameras.values() if c.enabled]
            self._plan_modes(cams, setup, modes)
            self._set_phase(CapturePhase.ARMING)
            self.capture_id = None
            for cam in self._cameras.values():
                cam.in_capture = cam.overridden = False
                cam.start = cam.stop = None
            results, _ = await asyncio.gather(
                asyncio.gather(*(self._arm_one(c) for c in cams)), self._find_used_numbers())
            await self._offloader.take_baseline([self._offload_target(c) for c in cams])
            arm_results = {c.label: r for c, r in zip(cams, results)}
            problems: dict[str, tuple[str, ...]] = {}
            for label, res in arm_results.items():
                issues = list(res.problems) + [
                    f"{k}: wanted {want!r}, camera has {got!r}" for k, (want, got) in res.mismatches.items()
                ]
                issues += self._status_problems(self._cameras[label])
                if not res.ok and not issues:
                    issues.append("arm failed")
                if issues:
                    problems[label] = tuple(issues)
                    self._set_state(self._cameras[label], DeviceState.FAULT, "; ".join(issues))
                else:
                    self._set_state(self._cameras[label], DeviceState.ARMED)
                    for kind in ("start_failed", "stop_failed"):  # of an earlier take
                        self._clear_alert(label, kind)
            open_items = tuple(i for i in self._checklist if i not in self._ticked)
            ready = bool(cams) and not problems and not open_items and all(
                c.state == DeviceState.ARMED for c in cams
            )
            self._set_phase(CapturePhase.ARMED if ready else CapturePhase.IDLE)
            if not ready:
                await asyncio.gather(*(self._sleep(c) for c in cams))
            return ArmReport(ready, arm_results, problems, open_items)
        finally:
            self._busy = False

    async def start_capture(
        self, label: str | None = None, *, force: bool = False, notes: str | None = None
    ) -> CaptureReport:
        """Start recording on every armed camera.

        *label* and *notes* are the name and the comments of the new capture.

        With ``force=False`` the group must be ready (:meth:`arm` returned
        ``ready``). With ``force=True`` cameras that are not armed are left
        out and logged as failed, and the rest start.
        """
        if self.phase != CapturePhase.ARMED:
            if not (force and self.phase == CapturePhase.IDLE):
                raise CaptureStateError(f"cannot start in phase {self.phase}")
        self._enter_busy()
        try:
            enabled = [c for c in self._cameras.values() if c.enabled]
            participants = [c for c in enabled if c.state == DeviceState.ARMED]
            if not participants:
                raise CaptureStateError("no armed camera to start")
            self._set_phase(CapturePhase.STARTING)
            # A camera answers no START while it sends a file, and a copy still running at STOP would keep the
            # new videos from being copied. What is copied stays; the rest is listed as missing.
            self._offloader.cancel()
            await self._offloader.wait()
            own = self._session.execute(
                "SELECT MAX(capture_number) FROM captures WHERE session_id = ?", (self._session_id,)).fetchone()[0]
            self.capture_id = create_capture(
                self._session, self._session_id, capture_number=max(own or 0, self._used_number) + 1, label=(label or "").strip(), notes=(notes or "").strip()
            )
            if self.next_plan_id is not None:
                plan = next((p for p in self.plans() if p["id"] == self.next_plan_id), None)
                if plan is None:  # removed since it was chosen: record without a plan rather than not at all
                    logger.warning("plan %s is gone; capture %s has no plan", self.next_plan_id, self.capture_id)
                else:
                    with self._session:
                        capture_plans.set_capture_plan(self._session, self.capture_id, plan)
                self.next_plan_id = None
                self.bus.publish("next_plan", plan_id=None)
            now = self._clock()
            self._recording_window = (_parse_ts(now), None)
            self.bus.publish("capture_info", **(self.capture_info() or {}))
            for cam in enabled:
                cam.in_capture = cam in participants
                # Pessimistic until the outcome is known: a crash leaves 'failed'.
                self._write_event(
                    cam,
                    status="failed",
                    notes="start pending" if cam.in_capture else "not armed, left out of capture",
                    start_cmd_ts=now if cam.in_capture else None,
                )
            if self._destination_read:  # else only once the cameras record: a missing drive can block for long
                self._open_folder()
            outcomes = dict(
                await asyncio.gather(*(self._command(c, "start") for c in participants))
            )
            for cam in participants:
                out = outcomes[cam.label]
                cam.start = out
                self._write_event(
                    cam,
                    status="ok" if out.ok else "failed",
                    notes=out.error or "",  # the outcome is known: no longer pending
                    start_cmd_ts=out.cmd_ts,
                    start_ack_ts=out.ack_ts,
                    start_confirm_ts=out.confirm_ts,
                )
                if out.ok:
                    self._set_state(cam, DeviceState.RECORDING)
                else:
                    self._set_state(cam, DeviceState.FAULT, out.error)
                    self._raise_alert(cam.label, "start_failed", f"start failed: {out.error}")
            self._open_folder()
            if self._wand:
                self._wand.bind_target(self.capture_id)
            started = any(o.ok for o in outcomes.values())
            self._set_phase(CapturePhase.RECORDING if started else CapturePhase.IDLE)
            return CaptureReport(self.capture_id, outcomes)
        finally:
            self._busy = False

    async def stop_capture(self) -> CaptureReport:
        """Stop every camera that took part in the capture."""
        self._require_phase("stop", CapturePhase.RECORDING)
        self._enter_busy()
        try:
            self._set_phase(CapturePhase.STOPPING)
            participants = [c for c in self._cameras.values() if c.in_capture and not c.overridden]
            outcomes = dict(await asyncio.gather(*(self._command(c, "stop") for c in participants)))
            for cam in participants:
                out = outcomes[cam.label]
                cam.stop = out
                start_ok = cam.start is not None and cam.start.ok
                self._write_event(
                    cam,
                    status="ok" if (out.ok and start_ok) else "failed",
                    notes=out.error,
                    stop_cmd_ts=out.cmd_ts,
                    stop_ack_ts=out.ack_ts,
                    stop_confirm_ts=out.confirm_ts,
                )
                if out.ok:
                    self._set_state(cam, DeviceState.STOPPED)
                else:
                    self._set_state(cam, DeviceState.FAULT, out.error)
                    self._raise_alert(cam.label, "stop_failed", f"stop failed: {out.error}")
            for cam in self._cameras.values():
                if cam.overridden and cam.state == DeviceState.RECORDING:
                    self._set_state(cam, DeviceState.STOPPED)
            if self._recording_window is not None:
                self._recording_window = (self._recording_window[0], _parse_ts(self._clock()))
            self._mirror()
            self._set_phase(CapturePhase.STOPPED)
            # a camera whose stop is not confirmed keeps its link, so that the stop can be repeated
            await asyncio.gather(*(self._sleep(c) for c in participants if c.state == DeviceState.STOPPED))
            if self._offloader.auto:
                self._start_offload()
            return CaptureReport(self.capture_id, outcomes)
        finally:
            self._busy = False

    # -- offload -----------------------------------------------------------

    def offload_now(self) -> None:
        """Copy the recordings of the capture that has just stopped.

        Raises
        ------
        CaptureStateError
            If no capture has stopped, or copying is not possible.
        """
        self._require_phase("offload", CapturePhase.STOPPED)
        self._start_offload()

    def capture_info(self) -> dict[str, Any] | None:
        """Number, name, comments, start and plan of the current capture; None before one has started.

        ``started_utc`` is when START was sent, on the daemon's clock; None when this daemon did not start it.
        """
        if self.capture_id is None:
            return None
        row = self._session.execute(
            "SELECT capture_number, label, notes, plan_id FROM captures WHERE id = ?", (self.capture_id,)
        ).fetchone()
        if row is None:
            return None
        window = self._recording_window
        started = window[0].isoformat(timespec="milliseconds") if window else None
        return {"number": row[0], "label": row[1] or "", "notes": row[2] or "", "started_utc": started,
                "plan_id": row[3]}

    def set_capture_info(self, label: str, notes: str, capture_id: str | None = None) -> None:
        """Change the name and comments of a capture.

        Args:
            label: The name; empty for none.
            notes: The comments; empty for none.
            capture_id: ``captures.id``; None for the current capture.

        Raises:
            CaptureStateError: If no capture is named and none has started since the cameras were armed.
            KeyError: If the session has no such capture.
        """
        capture_id = capture_id or self.capture_id
        if capture_id is None:
            raise CaptureStateError("no capture to name; it is created when recording starts")
        with self._session:
            changed = self._session.execute(
                "UPDATE captures SET label = ?, notes = ? WHERE id = ? AND session_id = ?",
                (label.strip(), notes.strip(), capture_id, self._session_id)).rowcount
        if not changed:
            raise KeyError(f"capture {capture_id}")
        if capture_id == self.capture_id:
            self.bus.publish("capture_info", **(self.capture_info() or {}))
        else:
            self.bus.publish("capture_changed", capture_id=capture_id)
        self._mirror(capture_id)

    def captures(self) -> list[dict[str, Any]]:
        """The captures of the daemon's session, newest first, without looking at any file.

        Returns:
            For each its ``id``, ``number``, ``label``, ``notes``, ``plan_id``, ``started_utc`` (the first START
            sent to a camera, None for a capture this daemon's session did not record), ``cameras`` (how many it
            was recorded with), ``no_video`` (labels of those without a video that no person skipped) and
            ``timing``, the view of a timing made elsewhere, as an imported one; None without one.
        """
        found = {
            row[0]: {"id": row[0], "number": row[1], "label": row[2] or "", "notes": row[3] or "", "plan_id": row[4],
                     "started_utc": None, "cameras": 0, "no_video": []}
            for row in self._session.execute(
                "SELECT id, capture_number, label, notes, plan_id FROM captures WHERE session_id = ? "
                "ORDER BY capture_number DESC", (self._session_id,))
        }
        labels = {c.slot.camera_instance_id: c.label for c in self._cameras.values()}
        for capture_id, camera, name, started, lacking in self._session.execute(
            "SELECT e.capture_id, e.camera_instance_id, i.label, e.start_cmd_ts, e.skipped_at IS NULL AND NOT EXISTS ("
            " SELECT 1 FROM capture_videos v WHERE v.shot_id = e.capture_id AND v.camera_instance_id = e.camera_instance_id) "
            "FROM capture_events e LEFT JOIN camera_instances i ON i.id = e.camera_instance_id ORDER BY i.label"):
            if (row := found.get(capture_id)) is None:
                continue
            row["cameras"] += 1
            if started and (row["started_utc"] is None or started < row["started_utc"]):
                row["started_utc"] = started
            if lacking:
                row["no_video"].append(name or labels.get(camera, camera))
        for capture_id, row in found.items():
            row["timing"] = self._wand and self._wand.stored_view(self._session, capture_id)
        return list(found.values())

    async def capture_details(self, capture_id: str) -> dict[str, Any]:
        """What is known of one capture beyond :meth:`captures`.

        The files are looked for in another thread, as a drive that does not answer must not hold up a recording.

        Returns:
            ``videos``, how each camera stands as :meth:`posetrak.db.missing_videos.CaptureCamera.view` gives it;
            ``folder``, the path of the capture's folder; both are empty when videos are not copied. ``target``, the
            beacon or wand its stored timing was made with, as
            :func:`posetrak.analysis.wand_targets.describe_target` gives it, or None. ``export``, when it was last
            exported, as :meth:`posetrak.db.folder_writer.FolderState.view` gives it, and whether it is ``running``;
            None without a folder.

        Raises:
            KeyError: If the session has no such capture.
        """
        self._require_capture(capture_id)
        labels = {c.slot.camera_instance_id: c.label for c in self._cameras.values()}
        folder = self.capture_folder(capture_id)
        config_id = self._wand.records.get(capture_id, {}).get("config_id") if self._wand else None
        if self._database is None:
            return {"videos": [], "folder": None, "target": None, "export": None}

        def look() -> dict[str, Any]:
            # needs the packages of the application
            from posetrak.analysis.wand_targets import describe_target
            from posetrak.db.missing_videos import capture_cameras
            from posetrak.db.wand_analysis import timing_target

            with contextlib.closing(sqlite3.connect(f"{self._database.as_uri()}?mode=ro", uri=True)) as conn:
                views = [c.view() for c in capture_cameras(conn, capture_id, folder=folder)] if folder else []
                target = timing_target(conn, capture_id, config_id)
                export = folder_state(conn, capture_id)
                return {
                    # A camera without a video or a copy list can be known to the daemon only.
                    "videos": [v | {"camera": labels.get(v["camera_id"], v["camera"])} for v in views],
                    "folder": str(find_folder(conn, capture_id) or folder) if folder else None,
                    "target": describe_target(self._database, target) if target else None,
                    "export": export.view() | {"running": capture_id in self._exporting} if export.folder else None,
                }

        return await asyncio.to_thread(look)

    async def skip_camera(self, capture_id: str, camera_id: str, skipped: bool) -> None:
        """Say that no video of a camera of a capture will come, or take that back.

        Args:
            capture_id: ``captures.id``.
            camera_id: ``camera_instances.id``, as :meth:`capture_details` names it.
            skipped: False to take it back.

        Raises:
            KeyError: If the session has no such capture.
            CaptureStateError: If the camera is not one of the capture's, or its video is there or being copied.
        """
        self._require_capture(capture_id)
        if skipped:  # a copy that waits for this camera would report it as failed later
            await self._offloader.give_up_away()
        label = next((c.label for c in self._cameras.values() if c.slot.camera_instance_id == camera_id), None)
        copy = self._offloader.view()
        copied_last = copy["capture_id"] == capture_id
        if self._database is None or (
                skipped and copied_last and copy["busy"] and copy["cameras"].get(label, {}).get("state") in COMING):
            raise CaptureStateError("its video is being copied")

        def write() -> None:
            from posetrak.db.missing_videos import skip_camera  # needs the packages of the application

            with contextlib.closing(sqlite3.connect(self._database)) as conn, conn:
                conn.execute("PRAGMA foreign_keys = ON")
                skip_camera(conn, capture_id, camera_id, skipped)

        try:
            await asyncio.to_thread(write)
        except ValueError as exc:
            raise CaptureStateError(str(exc)) from exc
        if skipped and copied_last and label:
            self._clear_alert(label, "offload_failed")
        self._offloader.look_again()
        self.bus.publish("capture_changed", capture_id=capture_id)
        self._mirror(capture_id)

    def _require_capture(self, capture_id: str) -> None:
        if not self._session.execute(
                "SELECT 1 FROM captures WHERE id = ? AND session_id = ?", (capture_id, self._session_id)).fetchone():
            raise KeyError(f"capture {capture_id}")

    # -- the beacon or wand --------------------------------------------------

    def timing_targets(self) -> list[dict[str, Any]]:
        """The beacons and wands that captures can be timed with, each with whether it is the ``chosen`` one."""
        return self._wand.targets.choices() if self._wand else []

    def choose_timing_target(self, target_id: str) -> None:
        """Time the captures that start from now on with another beacon or wand; earlier ones keep theirs.

        Raises:
            CaptureStateError: If a capture is being recorded, or the choice cannot be stored.
            KeyError: If it is not one of :meth:`timing_targets`.
        """
        if self.phase in (CapturePhase.STARTING, CapturePhase.RECORDING, CapturePhase.STOPPING):
            raise CaptureStateError("the beacon or wand cannot be changed while recording")
        if self._wand is None:
            raise KeyError(f"beacon or wand {target_id}")
        try:
            self._wand.choose_target(target_id)
        except OSError as exc:
            raise CaptureStateError(f"the choice could not be stored: {exc}") from exc

    # -- plans ---------------------------------------------------------------

    def plans(self) -> list[dict[str, Any]]:
        """The plans an operator can choose for the next capture, by name.

        The plans shipped with Posetrak, those of the registry (read only) and those already in the
        session, each once.
        """
        found = {p["id"]: p for p in capture_plans.shipped_plans()}
        registry = None
        try:
            path = self._plan_registry
            if path is not None and Path(path).is_file():
                registry = sqlite3.connect(f"file:{Path(path).as_posix()}?mode=ro", uri=True)
                found.update((p["id"], p) for p in capture_plans.list_plans(registry))
        except sqlite3.Error:
            logger.exception("could not read the plans of the registry")
        finally:
            if registry is not None:
                registry.close()
        found.update((p["id"], p) for p in capture_plans.list_plans(self._session))
        return sorted(found.values(), key=lambda p: (p["name"].casefold(), p["id"]))

    def _find_plan(self, plan_id: str) -> dict[str, Any]:
        plan = next((p for p in self.plans() if p["id"] == plan_id), None)
        if plan is None:
            raise KeyError(f"plan {plan_id}")
        return plan

    def set_next_plan(self, plan_id: str | None) -> None:
        """Choose the plan of the next capture to start, or None for none.

        The choice holds for one capture: when it starts, the next one is back to no plan.

        Raises:
            KeyError: If there is no such plan.
        """
        if plan_id is not None:
            self._find_plan(plan_id)
        self.next_plan_id = plan_id
        self.bus.publish("next_plan", plan_id=plan_id)

    # -- bookmarks -----------------------------------------------------------

    def add_bookmark(
        self,
        *,
        pressed_ago_ms: int = 0,
        note: str | None = None,
        created_by: str | None = None,
        bookmark_id: str | None = None,
        topic_id: str | None = None,
    ) -> dict[str, Any]:
        """Bookmark the current capture at the moment of a press.

        The press is stamped on the daemon's clock: now minus *pressed_ago_ms*, which a client sets for
        a press it had to queue. No client clock is used. A queued press that arrives after the stop
        still counts when it was pressed while recording.

        A client that makes the id itself can resend a press whose response it lost: a press with an id
        that exists already returns that bookmark unchanged, whatever the phase is now.

        Args:
            pressed_ago_ms: How long before now the press happened, milliseconds.
            note: Free text, or None.
            created_by: Who made it (``web:<client label>``), or None.
            bookmark_id: The id the client made for the press (a UUID), or None for a new one.
            topic_id: The topic of the capture's plan whose button was pressed; None for a plain bookmark.

        Returns:
            The bookmark, as :func:`posetrak.db.capture_control.list_bookmarks` lists it.

        Raises:
            CaptureStateError: If the press did not happen while the current capture was recording.
            ValueError: If *pressed_ago_ms* is negative.
            KeyError: If *topic_id* is not a topic of the capture's plan.
        """
        if pressed_ago_ms < 0:
            raise ValueError("pressed_ago_ms must not be negative")
        if bookmark_id is not None and (existing := get_bookmark(self._session, bookmark_id)) is not None:
            return existing
        now = self._clock()
        pressed = _parse_ts(now) - datetime.timedelta(milliseconds=pressed_ago_ms)
        window = self._recording_window
        recording = window is not None and pressed >= window[0] and (
            self.phase in (CapturePhase.RECORDING, CapturePhase.STOPPING) if window[1] is None else pressed <= window[1]
        )
        if not recording or self.capture_id is None:
            raise CaptureStateError("bookmarks are made while recording")
        plan_id = None
        if topic_id is not None:
            plan = capture_plans.capture_plan(self._session, self.capture_id)
            if plan is None or not any(t["id"] == topic_id for t in plan["topics"]):
                raise KeyError(f"topic {topic_id}")
            plan_id = plan["id"]
        bookmark = add_bookmark(
            self._session, self.capture_id, pressed.isoformat(timespec="milliseconds"),
            pressed_ago_ms=pressed_ago_ms, note=note, created_by=created_by, now=now, bookmark_id=bookmark_id,
            plan_id=plan_id, topic_id=topic_id,
        )
        self.bus.publish("bookmark", **bookmark)
        self._mirror()
        return bookmark

    def update_bookmark(self, bookmark_id: str, *, note: str | None = None, delete: bool = False) -> dict[str, Any]:
        """Change a bookmark's note ("" clears it), or undo it; an undone bookmark stays undone.

        Raises:
            KeyError: If there is no such bookmark.
        """
        bookmark = update_bookmark(self._session, bookmark_id, note=note, delete=delete, now=self._clock())
        self.bus.publish("bookmark", **bookmark)
        self._mirror(str(bookmark["capture_id"]))
        return bookmark

    def bookmarks(self, capture_id: str | None = None) -> list[dict[str, Any]]:
        """The bookmarks of a capture (the current one by default), undone ones included."""
        capture_id = capture_id or self.capture_id
        return list_bookmarks(self._session, capture_id) if capture_id else []

    def capture_folder(self, capture_id: str | None = None) -> Path | None:
        """The folder a capture's videos are copied to; None when copying is not configured.

        Args:
            capture_id: ``captures.id``; None for the current capture.
        """
        capture_id = capture_id or self.capture_id
        destination = self._offloader.destination
        if destination is None or capture_id is None:
            return None
        row = self._session.execute("SELECT capture_number FROM captures WHERE id = ?", (capture_id,)).fetchone()
        return offload_manifest.capture_dir(destination, row[0]) if row else None

    async def _find_used_numbers(self) -> None:
        """Note the highest capture number in the destination, so that a new take gets a folder of its own.

        Done while arming, as a drive that does not answer must not delay the start of a recording. Without an
        answer the next take is numbered by the session, and :func:`~posetrak.db.capture_json.holds_other_capture`
        keeps it out of a folder that turns out to be there.
        """
        self._destination_read = False
        if (destination := self._offloader.destination) is None:
            return
        if self._scan is None or self._scan.done():  # one that still waits for the drive is not started again
            self._scan = asyncio.ensure_future(asyncio.to_thread(offload_manifest.highest_number, destination))
        try:
            self._used_number = max(
                self._used_number, await asyncio.wait_for(asyncio.shield(self._scan), SCAN_TIMEOUT_S))
            self._destination_read = True
        except (OSError, asyncio.TimeoutError) as exc:
            logger.warning("%s cannot be read, takes are numbered by the session only: %r", destination, exc)

    def _open_folder(self) -> None:
        """Note the current capture's folder and put its ``capture.json`` there."""
        if (folder := self.capture_folder()) is not None:
            try:
                with self._session:
                    note_folder(self._session, self.capture_id, folder)
            except sqlite3.Error:  # never a reason not to record
                logger.exception("could not note the folder of capture %s", self.capture_id)
        self._mirror()

    def _mirror(self, capture_id: str | None = None) -> None:
        """Rewrite the ``capture.json`` of a capture's folder from the session.

        Stored timing results of the capture whose bundles are not in the folder yet are copied
        into its ``timing/`` first, so that ``capture.json`` can list them.

        A failure is logged and never stops the capture: the session holds the same data. Nothing is
        written into a folder whose ``capture.db`` has work that is not in this session.

        Args:
            capture_id: ``captures.id``; None for the current capture.
        """
        capture_id = capture_id or self.capture_id
        folder = self.capture_folder(capture_id)
        if folder is None or not (capture_id == self.capture_id or folder.is_dir()):
            return
        registry = None
        try:
            if reason := foreign_work(self._session, capture_id, folder):
                logger.error("nothing of capture %s is put into %s: %s", capture_id, folder, reason)
                return
            path = self._snapshot_registry
            if path is not None and Path(path).is_file():
                registry = sqlite3.connect(f"file:{Path(path).as_posix()}?mode=ro", uri=True)
            try:
                capture_json.copy_timing(self._session, capture_id, folder)
            except (OSError, ValueError):
                logger.exception("could not copy the timing results of capture %s", capture_id)
            capture_json.write(folder, capture_json.build(self._session, capture_id, folder, registry))
        except (OSError, ValueError, sqlite3.Error):
            logger.exception("could not write %s of capture %s", capture_json.FILE_NAME, capture_id)
        finally:
            if registry is not None:
                registry.close()

    async def export_capture(self, capture_id: str) -> None:
        """Write everything about a capture to ``capture.db`` in its folder, and wait until that is done.

        Args:
            capture_id: ``captures.id``.

        Raises:
            CaptureStateError: If a take is being recorded, the capture is being exported already, or it failed.
            KeyError: If the session has no such capture.
        """
        self._require_capture(capture_id)
        if self._database is None:
            raise CaptureStateError("the capture has no folder")
        if self.phase in (CapturePhase.STARTING, CapturePhase.RECORDING, CapturePhase.STOPPING):
            raise CaptureStateError("a capture can be exported when the recording has ended")
        if capture_id in self._exporting:
            raise CaptureStateError("the capture is being exported already")
        self._exporting.add(capture_id)
        self.bus.publish("capture_changed", capture_id=capture_id)
        try:
            problem = await asyncio.to_thread(export_capture, self._database, self._snapshot_registry, capture_id)
        finally:
            self._exporting.discard(capture_id)
            self.bus.publish("capture_changed", capture_id=capture_id)
        if problem:
            raise CaptureStateError(problem)

    async def resume_offload(self, capture_id: str) -> None:
        """Copy the files that an earlier capture is missing.

        Raises
        ------
        CaptureStateError
            If cameras are recording or being armed, the capture is not missing any files that
            the connected cameras can give, or copying is not possible.
        """
        self._require_phase("copy missing videos", CapturePhase.IDLE, CapturePhase.ARMED, CapturePhase.STOPPED)
        await self._offloader.give_up_away()
        try:
            self._offloader.resume(capture_id, [self._offload_target(c) for c in self._cameras.values()])
        except OffloadError as exc:
            raise CaptureStateError(str(exc)) from exc

    def set_auto_offload(self, enabled: bool) -> None:
        try:
            self._offloader.set_auto(enabled)
        except OffloadError as exc:
            raise CaptureStateError(str(exc)) from exc

    def cancel_wand(self, capture_id: str) -> None:
        """Stop the timing analysis of a capture.

        Raises:
            CaptureStateError: If the capture was never handed over for analysis.
        """
        if self._wand:
            try:
                self._wand.cancel(capture_id)
            except ValueError as error:
                raise CaptureStateError(str(error)) from error

    def retry_wand(self, capture_id: str) -> None:
        """Analyse the timing of a capture again; it waits while a take is recording.

        Raises:
            CaptureStateError: If the capture was never handed over for analysis.
        """
        if self._wand:
            try:
                self._wand.retry(capture_id)
            except ValueError as error:
                raise CaptureStateError(str(error)) from error

    def set_delete_after_offload(self, enabled: bool) -> None:
        try:
            self._offloader.set_delete_after(enabled)
        except OffloadError as exc:
            raise CaptureStateError(str(exc)) from exc

    def cancel_offload(self) -> None:
        self._offloader.cancel()

    def _start_offload(self) -> None:
        assert self.capture_id is not None
        targets = [self._offload_target(c) for c in self._cameras.values() if c.in_capture]
        try:
            self._offloader.start(self.capture_id, targets)
        except OffloadError as exc:
            raise CaptureStateError(str(exc)) from exc

    def _offload_target(self, cam: _Camera) -> OffloadTarget:
        return OffloadTarget(cam.label, cam.driver, cam.slot.camera_instance_id, cam.mode.mode_id if cam.mode else None)

    def _require_no_offload(self) -> None:
        if self._offloader.busy:
            raise CaptureStateError("the videos are being copied from the cameras; wait for it to finish or cancel it")

    # -- state -------------------------------------------------------------

    @property
    def alerts(self) -> list[Alert]:
        return list(self._alerts.values())

    def snapshot(self) -> dict[str, Any]:
        """Complete controller state, JSON-serializable."""
        return {
            "seq": self.bus.seq,
            "phase": str(self.phase),
            "capture_id": self.capture_id,
            "capture": self.capture_info(),
            "recording_s": self._recording_s(),
            "bookmarks": self.bookmarks(),
            "plans": self.plans(),
            "next_plan_id": self.next_plan_id,
            "cameras": {c.label: self._camera_view(c) for c in self._cameras.values()},
            "checklist": self._checklist_view(),
            "alerts": [vars(a) for a in self._alerts.values()],
            "modes": {**self.mode_options(), "selected": self.setup},
            "offload": self._offloader.view(),
            "wand_analysis": self._wand.view()
            if self._wand
            else {
                "available": False,
                "reason": "Explicit file-backed session required",
            },
        }

    def _recording_s(self) -> float | None:
        """Seconds since START of the take being recorded; None when none is."""
        if self.phase != CapturePhase.RECORDING or self._recording_window is None:
            return None
        return (_parse_ts(self._clock()) - self._recording_window[0]).total_seconds()

    def mode_options(self) -> dict[str, Any]:
        """The setups and modes an operator can choose from, JSON-serializable."""
        return self._planner.describe() if self._planner else {"setups": [], "default": None, "cameras": {}}

    def camera_state(self, label: str) -> DeviceState:
        return self._cameras[label].state

    # -- internals ---------------------------------------------------------

    def _require_phase(self, what: str, *phases: CapturePhase) -> None:
        if self.phase not in phases:
            raise CaptureStateError(f"cannot {what} in phase {self.phase}")

    def _enter_busy(self) -> None:
        if self._busy:
            raise CaptureStateError("another operation is in progress")
        self._busy = True

    def _set_phase(self, phase: CapturePhase) -> None:
        self.phase = phase
        recording = phase in (CapturePhase.STARTING, CapturePhase.RECORDING, CapturePhase.STOPPING)
        if self._wand:
            self._wand.set_recording(recording)
        self.bus.publish("phase", phase=str(phase), capture_id=self.capture_id)

    def _set_state(self, cam: _Camera, state: DeviceState, fault: str | None = None) -> None:
        if cam.state == state and cam.fault == fault:
            return
        cam.state, cam.fault = state, fault
        self.bus.publish("camera", **self._camera_view(cam))

    def _camera_view(self, cam: _Camera) -> dict[str, Any]:
        st = cam.status
        return {
            "label": cam.label,
            "state": str(cam.state),
            "fault": cam.fault,
            "confidence": cam.driver.confidence,
            "enabled": cam.enabled,
            "in_capture": cam.in_capture,
            "overridden": cam.overridden,
            "link": str(st.link),
            "link_on_demand": cam.driver.link_on_demand,
            "battery_pct": st.battery_pct,
            "storage_remaining_s": st.storage_remaining_s,
            "overheating": st.overheating,
            "recording": st.recording,
            "mode": cam.mode.name if cam.mode else None,
            "settings_control": cam.driver.settings_control,
            "address": st.detail.get("host"),
            "network": st.detail.get("network"),
        }

    def _plan_modes(self, cams: list[_Camera], setup: str | None, modes: dict[str, str] | None) -> None:
        """Choose the modes of the cameras about to be armed, and add the checklist items they need."""
        for item_id in [i for i in self._checklist if i.startswith(_MODE_ITEM)]:
            del self._checklist[item_id]
        if self._planner is None:
            return
        plan = self._planner.plan([c.label for c in cams], setup, modes)
        self.setup = setup or self._planner.default_setup
        for cam in cams:
            cam.mode = plan[cam.label]
            choice = cam.mode
            if cam.driver.settings_control == "manual" and choice.mode_id and not choice.problem:
                steps = "; ".join(cam.driver.describe_settings(choice.settings))
                text = f"{cam.label}: {choice.name}" + (f" ({steps})" if steps else "")
                item_id = _MODE_ITEM + cam.label
                self._checklist[item_id] = ChecklistItem(item_id, text, cam.label)
                if self._mode_ticks.get(item_id) != text:
                    self._ticked.discard(item_id)
                self._mode_ticks[item_id] = text
        for cam in self._cameras.values():
            self.bus.publish("camera", **self._camera_view(cam))
        self.bus.publish("plan", setup=self.setup, checklist=self._checklist_view())

    def _checklist_view(self) -> list[dict[str, Any]]:
        return [
            {"id": i.id, "label": i.label, "camera": i.camera, "done": i.id in self._ticked}
            for i in self._checklist.values()
        ]

    def _camera_settings(self, cam: _Camera) -> dict[str, Any]:
        return cam.mode.settings if cam.mode is not None else self._settings

    async def _sleep(self, cam: _Camera) -> None:
        """Close the link of a camera that is connected only when needed."""
        if not cam.driver.link_on_demand:
            return
        try:
            await asyncio.wait_for(cam.driver.sleep(), self._arm_timeout)
        except Exception as exc:  # noqa: BLE001
            logger.warning("%s: closing the link failed: %r", cam.label, exc)

    async def _arm_one(self, cam: _Camera) -> ArmResult:
        if cam.mode is not None and cam.mode.problem:
            return ArmResult(False, (cam.mode.problem,))
        try:
            if cam.driver.link_on_demand:
                await asyncio.wait_for(cam.driver.wake(), self._wake_timeout)
            return await asyncio.wait_for(cam.driver.arm(self._camera_settings(cam)), self._arm_timeout)
        except Exception as exc:  # noqa: BLE001
            return ArmResult(False, (f"arm failed: {exc!r}",))

    def _status_problems(self, cam: _Camera) -> list[str]:
        st = cam.status
        out = []
        if st.link != LinkState.UP:
            out.append(f"link {st.link}")
        if st.battery_pct is not None and st.battery_pct < BATTERY_LOW_PCT:
            out.append(f"battery {st.battery_pct}%")
        if st.storage_remaining_s is not None and st.storage_remaining_s < STORAGE_LOW_S:
            out.append(f"storage {st.storage_remaining_s}s remaining")
        if st.overheating:
            out.append("overheating")
        return out

    async def _command(self, cam: _Camera, op: str) -> tuple[str, CameraOutcome]:
        """Run start or stop on one camera, always returning an outcome."""
        fn = cam.driver.start if op == "start" else cam.driver.stop
        sent = self._clock()
        conf = cam.driver.confidence
        try:
            res: CommandResult = await asyncio.wait_for(fn(), self._timeout)
        except asyncio.TimeoutError:
            return cam.label, CameraOutcome(cam.label, False, conf, sent, error=f"{op} not confirmed within {self._timeout} s")
        except Exception as exc:  # noqa: BLE001
            logger.exception("%s: %s failed", cam.label, op)
            return cam.label, CameraOutcome(cam.label, False, conf, sent, error=f"{op} raised {exc!r}")
        ok = res.ok and (conf != "confirmed" or res.confirm_ts is not None)
        error = res.error
        if res.ok and not ok:
            error = f"{op} sent but the camera did not confirm"
        return cam.label, CameraOutcome(
            cam.label, ok, conf, res.cmd_ts or sent, res.ack_ts, res.confirm_ts, error
        )

    def _write_event(
        self,
        cam: _Camera,
        *,
        status: str,
        confidence: str | None = None,
        notes: str | None = None,
        **timestamps: str | None,
    ) -> None:
        if self.capture_id is None:
            return
        upsert_capture_event(
            self._session,
            CaptureEvent(
                self.capture_id,
                cam.slot.camera_instance_id,
                confidence or cam.driver.confidence,
                status,
                notes=notes,
                camera_mode_id=cam.mode.mode_id if cam.mode else None,
                settings_json=json.dumps(self._camera_settings(cam), sort_keys=True),
                **timestamps,
            ),
        )

    # driver status -> controller state and alerts

    def _on_driver_status(self, label: str, status: DeviceStatus) -> None:
        cam = self._cameras[label]
        cam.status = status
        if cam.state in (DeviceState.OFFLINE, DeviceState.DISCOVERED, DeviceState.READY):
            self._set_state(cam, DeviceState.READY if status.link == LinkState.UP else DeviceState.OFFLINE)
        elif cam.state == DeviceState.ARMED and status.link != LinkState.UP:
            self._set_state(cam, DeviceState.FAULT, f"link {status.link} while armed")
        else:
            self.bus.publish("camera", **self._camera_view(cam))
        self._check_alerts(cam)

    def _check_alerts(self, cam: _Camera) -> None:
        st = cam.status
        recording = cam.state == DeviceState.RECORDING
        self._toggle_alert(
            cam.label, "link_lost", recording and st.link != LinkState.UP, f"{cam.label}: link {st.link} during capture"
        )
        self._toggle_alert(
            cam.label,
            "stopped_by_itself",
            recording
            and self.phase == CapturePhase.RECORDING
            and cam.driver.confidence == "confirmed"
            and st.recording is False,
            f"{cam.label}: camera stopped recording by itself",
        )
        self._toggle_alert(
            cam.label,
            "battery_low",
            st.battery_pct is not None and st.battery_pct < BATTERY_LOW_PCT and cam.in_capture,
            f"{cam.label}: battery {st.battery_pct}%",
        )
        self._toggle_alert(
            cam.label,
            "storage_low",
            st.storage_remaining_s is not None and st.storage_remaining_s < STORAGE_LOW_S and cam.in_capture,
            f"{cam.label}: {st.storage_remaining_s} s of storage left",
        )
        self._toggle_alert(cam.label, "overheating", st.overheating and cam.in_capture, f"{cam.label}: overheating")

    def _toggle_alert(self, camera: str | None, kind: str, active: bool, message: str) -> None:
        if active:
            self._raise_alert(camera, kind, message)
        else:
            self._clear_alert(camera, kind)

    def _raise_alert(self, camera: str | None, kind: str, message: str) -> None:
        key = (camera, kind)
        if key in self._alerts:
            return
        alert = Alert(kind, camera, message, self._clock())
        self._alerts[key] = alert
        logger.warning("alert: %s", message)
        self.bus.publish("alert", active=True, **vars(alert))

    def _clear_alert(self, camera: str | None, kind: str) -> None:
        alert = self._alerts.pop((camera, kind), None)
        if alert is not None:
            self.bus.publish("alert", active=False, **vars(alert))
