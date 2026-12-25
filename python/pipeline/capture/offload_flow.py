# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""Copying a capture's recordings off the cameras and adding them to the capture.

Which files belong to a capture is told by the cameras' own media lists, not by clocks: a
camera's list is read when the cameras are armed and again after they have stopped, and the
videos that appeared in between are the capture's. The copies go to
``<destination>/capture-<number>/<camera label>/<camera folder>/``, and each one is
registered in the capture with its capture mode (:mod:`pipeline.capture.register`).

Copying runs in the background after the capture stops. While it runs the cameras are busy,
so the controller does not arm them again until it has finished or has been cancelled; a
copy that was cancelled resumes the next time it is run.

**A camera that is off.** A camera whose link is down while it is copied is ``away``. The driver keeps trying,
as a weak link can be down for a while, but nobody waits for it: it is named as missing at once, and arming the next take
ends the attempt. What it recorded is told later from the list made when it was armed, which the capture's
manifest keeps (``before``). The difference is the take's recording only while nothing else has recorded on
the camera, so

- before a take, the new list of a camera first settles which files an earlier take is missing. Those files
  are named in the earlier take's manifest, and count as old ones for the new take;
- a camera that has recorded a later take without that, whose start was not confirmed, that has several new
  recordings, or whose earlier videos are all gone (another card) is refused, and a person adds the video.
"""

from __future__ import annotations

import asyncio
import logging
import sqlite3
import time
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from pipeline.capture import offload_manifest as manifest
from pipeline.capture import register as registration
from pipeline.capture.collect import is_video, mark_deleted, offload_camera, recorded_hash, sidecar_path
from pipeline.capture.devices import CameraDriver, LinkState, MediaFile, OffloadError
from pipeline.capture.events import EventBus
from posetrak.db.capture_json import holds_other_capture
from posetrak.db.db import DEFAULT_REGISTRY_PATH, open_registry
from posetrak.db.video_hashes import hash_file

logger = logging.getLogger(__name__)

#: how often progress of a copy is published at most
PROGRESS_INTERVAL_S = 0.5
#: Longest wait for a camera's list of recordings before a capture. A camera that does not answer in
#: time is left out of the copying of that capture instead of holding the arming back.
BASELINE_TIMEOUT_S = 20.0
#: how often the link of a camera that is being copied is looked at
LINK_CHECK_S = 1.0
AWAY = "the camera is off or out of reach"


def _recordings(paths: list[str]) -> set[str]:
    """The recordings that video files belong to: a GoPro names the chapters of one GX01nnnn, GX02nnnn and so on."""
    return {path.rsplit(".", 1)[0][-4:] for path in paths}


@dataclass(frozen=True)
class OffloadTarget:
    """A camera that took part in the capture being copied."""

    label: str
    driver: CameraDriver
    camera_instance_id: str
    #: registry mode the camera was armed with, if any
    mode_id: str | None


@dataclass
class _Progress:
    state: str = "waiting"  # waiting | copying | registering | done | failed | skipped
    files: int = 0
    files_done: int = 0
    bytes_done: int = 0
    bytes_total: int = 0
    error: str | None = None
    videos: list[dict[str, Any]] = field(default_factory=list)
    away: bool = False  # the link is down; the driver keeps trying

    @property
    def ended(self) -> bool:
        return self.state in ("done", "failed", "skipped")

    @property
    def coming(self) -> bool:
        return not self.ended and not self.away

    def view(self) -> dict[str, Any]:
        return {
            "state": "away" if self.away and not self.ended else self.state,
            "files": self.files,
            "files_done": self.files_done,
            "bytes_done": self.bytes_done,
            "bytes_total": self.bytes_total,
            "error": self.error,
            "videos": list(self.videos),
        }


class CaptureOffloader:
    """Copies and registers the recordings of captures.

    Parameters
    ----------
    session:
        Session database connection; used from the event loop thread only.
    session_id:
        ``mocap_sessions.id`` of the captures.
    bus:
        Receives an ``offload`` event whenever the state changes.
    destination:
        Directory the copies go to; None means offloading is not available.
    registry_path:
        Camera registry used when registering files; None means the default registry.
    auto:
        Copy automatically when a capture has stopped.
    delete_after:
        Delete a recording from its camera once its copy has been checked and registered.
    concurrency:
        Cameras copied at the same time.
    on_alert:
        ``(camera label or None, kind, message, active)`` raises or clears an operator alert.
    registrar:
        Replaces :func:`pipeline.capture.register.register_video`, for simulated cameras.
    on_finalized:
        ``(capture id, camera instance id -> mode id, missing=, labels=, copying=)`` when a camera's
        videos are registered while others are still being copied, and once when the copy has ended,
        also by being cancelled: every camera that recorded the capture, why the video of some did not
        arrive (camera instance id -> reason), the cameras' labels by instance id, and the instance ids
        of the cameras still being copied.
    on_copied:
        Called with the capture id after every copy, whatever its outcome, once its videos are
        registered.
    """

    def __init__(
        self,
        session: sqlite3.Connection,
        session_id: str,
        bus: EventBus,
        *,
        destination: Path | None,
        registry_path: Path | None = None,
        auto: bool = False,
        delete_after: bool = False,
        concurrency: int = 2,
        on_alert: Callable[[str | None, str, str, bool], None] | None = None,
        registrar: Callable[..., Any] | None = None,
        on_finalized: Callable[..., Any] | None = None,
        on_copied: Callable[[str], None] | None = None,
    ) -> None:
        self._session = session
        self._session_id = session_id
        self._bus = bus
        self.destination = destination
        self._registry_path = registry_path
        self.auto = auto
        self.delete_after = delete_after
        self._concurrency = max(1, concurrency)
        self._on_alert = on_alert or (lambda *args: None)
        self._registrar = registrar
        self._on_finalized = on_finalized
        self._on_copied = on_copied
        self._baseline: dict[str, set[str] | None] = {}
        self._progress: dict[str, _Progress] = {}
        self._task: asyncio.Task[None] | None = None
        self._running = False
        self._capture_id: str | None = None
        self._last_publish = 0.0
        self._incomplete: list[manifest.IncompleteCapture] = []
        self._videos: dict[str, Any] | None = None

    # -- state ---------------------------------------------------------------

    @property
    def available(self) -> bool:
        return self.destination is not None

    @property
    def busy(self) -> bool:
        """Whether videos are being copied; not while only cameras that are away are left."""
        return self._running and any(p.coming for p in self._progress.values())

    def view(self) -> dict[str, Any]:
        return {
            "available": self.available,
            "destination": str(self.destination) if self.destination else None,
            "auto": self.auto,
            "delete_after": self.delete_after,
            "busy": self.busy,
            "capture_id": self._capture_id,
            "cameras": {label: p.view() for label, p in self._progress.items()},
            "incomplete": [c.view() for c in self._incomplete],
            #: how the cameras of the capture copied last, else of the session's last one, stand
            "videos": self._videos,
        }

    def _publish(self) -> None:
        self._last_publish = time.monotonic()
        self._bus.publish("offload", **self.view())

    def set_delete_after(self, enabled: bool) -> None:
        if enabled and not self.available:
            raise OffloadError("no directory to copy to is configured (daemon.offload_dir)")
        self.delete_after = enabled
        self._publish()

    def refresh_incomplete(self) -> None:
        """Look for captures that are missing files; they are shown until they have been copied."""
        if self.destination is None:
            self._incomplete = []
            return
        # Imported here: it needs the packages of the application, which a rig without copying does not have.
        from posetrak.db.missing_videos import capture_cameras, summary

        try:
            self._incomplete = manifest.find_incomplete(self.destination, self._session, self._session_id)
            for capture in self._incomplete:
                if self._running and capture.capture_id == self._capture_id:
                    for label in [label for label, p in self._progress.items() if p.coming]:
                        capture.cameras.pop(label, None)
            self._incomplete = [c for c in self._incomplete if c.cameras]
            row = self._session.execute(
                "SELECT id, capture_number FROM captures WHERE session_id = ? "
                "ORDER BY id = ? DESC, capture_number DESC LIMIT 1", (self._session_id, self._capture_id or "")).fetchone()
            cameras = capture_cameras(self._session, row[0], folder=manifest.capture_dir(self.destination, row[1])) if row else []
            self._videos = {"capture_id": row[0], "number": row[1], "summary": summary(cameras),
                            "cameras": [c.view() for c in cameras]} if cameras else None
        except (OSError, sqlite3.Error):
            logger.exception("could not look for incomplete captures")

    def look_again(self) -> None:
        """Look for missing files again after a change made elsewhere, and tell the clients."""
        self.refresh_incomplete()
        self._publish()

    def set_auto(self, enabled: bool) -> None:
        if enabled and not self.available:
            raise OffloadError("no directory to copy to is configured (daemon.offload_dir)")
        self.auto = enabled
        self._publish()

    # -- before the capture --------------------------------------------------

    async def take_baseline(self, targets: list[OffloadTarget]) -> None:
        """Remember what is on the cameras now; what appears later belongs to the next capture."""
        if not self.available:
            return

        async def one(target: OffloadTarget) -> None:
            if not target.driver.supports_offload:
                self._baseline[target.label] = None
                return
            if target.driver.status.link != LinkState.UP:
                logger.warning("%s: not reachable, its recordings are not listed before the capture", target.label)
                self._baseline[target.label] = None
                return
            try:
                listing = await asyncio.wait_for(target.driver.list_media(), BASELINE_TIMEOUT_S)
                self._baseline[target.label] = {f.path for f in listing}
                self._settle_earlier(target, listing)
            except (OffloadError, asyncio.TimeoutError) as exc:
                logger.warning("%s: could not list the recordings before the capture: %r", target.label, exc)
                self._baseline[target.label] = None

        await asyncio.gather(*(one(t) for t in targets))

    def _settle_earlier(self, target: OffloadTarget, listing: list[MediaFile]) -> None:
        """Name the files that an earlier capture is missing, before a new take adds files to the camera."""
        waiting = [c for c in self._incomplete if target.label in c.cameras and c.cameras[target.label].before is not None]
        for capture in waiting:
            root = manifest.capture_dir(self.destination, capture.number)  # type: ignore[arg-type]
            try:
                self._list_late(capture.capture_id, replace(target, mode_id=capture.modes.get(target.label)), root,
                                capture.cameras[target.label].before or (), listing)
            except (OffloadError, OSError, sqlite3.Error) as exc:  # never a reason not to arm
                logger.warning("%s: its video of capture %s stays unknown: %s", target.label, capture.number, exc)
        if waiting:
            self.refresh_incomplete()
            self._publish()

    def _list_late(self, capture_id: str, target: OffloadTarget, root: Path, before: tuple[str, ...],
                   listing: list[MediaFile]) -> list[MediaFile]:
        """The videos of *capture_id* on a camera that could not list them after the take; put into the manifest.

        Raises:
            OffloadError: If the new videos on the camera may be of something else.
        """
        files = self._new_videos(listing, before)
        later = self._session.execute(
            "SELECT c.capture_number FROM capture_events e JOIN captures c ON c.id = e.capture_id "
            "JOIN captures this ON this.id = ? AND this.session_id = c.session_id "
            "WHERE e.camera_instance_id = ? AND e.start_cmd_ts IS NOT NULL AND c.capture_number > this.capture_number",
            (capture_id, target.camera_instance_id)).fetchone()
        started = self._session.execute(
            "SELECT 1 FROM capture_events WHERE capture_id = ? AND camera_instance_id = ? AND start_confirm_ts IS NOT NULL",
            (capture_id, target.camera_instance_id)).fetchone()
        problem = None
        if not started:
            problem = "its start was not confirmed"
        elif later:
            problem = f"it has recorded capture {later[0]} since"
        elif not files:
            problem = "it has no new video"
        elif len(_recordings([f.path for f in files])) > 1:
            problem = f"it has several new recordings ({', '.join(f.name for f in files)})"
        elif before and not {f.path for f in listing} & set(before):
            problem = "its earlier videos are gone, so the card may be another one"
        if problem:
            raise OffloadError(f"which video is of this capture cannot be told: {problem}. Add it on the computer")
        manifest.record(root, target.label, target.camera_instance_id, target.mode_id, [f.path for f in files],
                        {f.path: f.size for f in files if f.size is not None})
        return files

    @staticmethod
    def _new_videos(listing: list[MediaFile], before: Any) -> list[MediaFile]:
        return sorted((f for f in listing if f.path not in before and is_video(f)), key=lambda f: (f.created or 0, f.path))

    # -- after the capture ---------------------------------------------------

    def start(self, capture_id: str, targets: list[OffloadTarget], only: dict[str, list[str]] | None = None) -> None:
        """Copy the recordings of *capture_id* in the background.

        *only* names the camera paths to copy for each camera label, instead of the recordings
        that appeared since the capture was armed.

        Raises
        ------
        OffloadError
            If offloading is not available or a copy is already running.
        """
        if not self.available:
            raise OffloadError("no directory to copy to is configured (daemon.offload_dir)")
        if self._running:
            raise OffloadError("a copy is already running")
        self._capture_id = capture_id
        self._progress = {t.label: _Progress() for t in targets}
        self._on_alert(None, "offload_failed", "", False)
        for t in targets:
            self._on_alert(t.label, "offload_failed", "", False)
            self._on_alert(t.label, "video_mode", "", False)
        self._running = True
        self._task = asyncio.create_task(self._run(capture_id, targets, only))
        self._publish()

    def resume(self, capture_id: str, targets: list[OffloadTarget]) -> None:
        """Copy the files that *capture_id* is missing, from the cameras of *targets*.

        Raises
        ------
        OffloadError
            If the capture is not missing any files that these cameras can give, or copying is
            not possible now.
        """
        self.refresh_incomplete()
        capture = next((c for c in self._incomplete if c.capture_id == capture_id), None)
        if capture is None:
            raise OffloadError("that capture is not missing any files")
        by_label = {t.label: t for t in targets}
        chosen = [replace(by_label[label], mode_id=capture.modes.get(label, by_label[label].mode_id)) for label in capture.cameras if label in by_label]
        if not chosen:
            raise OffloadError("none of the cameras that are missing files is connected")
        self.start(capture_id, chosen, {t.label: capture.cameras[t.label].files for t in chosen})

    def cancel(self) -> None:
        """Stop copying; files already copied stay and the rest resumes next time."""
        if self._running:
            assert self._task is not None
            self._task.cancel()

    async def give_up_away(self) -> None:
        """End a copy that only waits for cameras that are away; their videos stay known as missing."""
        if self._running and not self.busy:
            self.cancel()
            await self.wait()

    async def wait(self) -> None:
        """Wait until the copy that is running, if any, has finished."""
        if self._task is not None:
            await asyncio.gather(self._task, return_exceptions=True)

    async def _run(self, capture_id: str, targets: list[OffloadTarget], only: dict[str, list[str]] | None) -> None:
        number = self._session.execute("SELECT capture_number FROM captures WHERE id = ?", (capture_id,)).fetchone()
        root = manifest.capture_dir(self.destination, number[0] if number else None)  # type: ignore[arg-type]
        gate = asyncio.Semaphore(self._concurrency)
        registry: sqlite3.Connection | None = None
        begun = False
        try:
            if holds_other_capture(self._session, capture_id, root):
                raise OffloadError(f"{root} holds another capture. The videos are still on the cameras: move that "
                                   "folder away, then copy again")
            if self._registrar is None:
                registry = open_registry(self._registry_path or DEFAULT_REGISTRY_PATH)
            opened = registry

            def tell(news: bool) -> None:
                self.refresh_incomplete()
                if news:
                    self._finalized(capture_id, root, targets)
                self._publish()

            def link_changed() -> None:
                tell(any(p.videos for p in self._progress.values()))

            async def one(target: OffloadTarget) -> None:
                await self._one(capture_id, target, root, opened, gate, only, link_changed)
                if not all(p.ended for p in self._progress.values()):
                    tell(bool(self._progress[target.label].videos))

            begun = True
            await asyncio.gather(*(one(t) for t in targets))
        except asyncio.CancelledError:
            for p in self._progress.values():
                if not p.ended:
                    p.state, p.error = "failed", AWAY if p.away else "cancelled"
            raise
        except Exception as exc:  # noqa: BLE001  (nothing awaits this task; report it)
            logger.exception("offload failed")
            for p in self._progress.values():
                if not p.ended:
                    p.state, p.error = "failed", str(exc)
            self._on_alert(None, "offload_failed", f"copying the videos failed: {exc}", True)
        finally:
            if registry is not None:
                registry.close()
            if begun:
                self._finalized(capture_id, root, targets)
            self.refresh_incomplete()
            self._running = False
            if self._on_copied is not None:
                self._on_copied(capture_id)
            self._publish()

    def _finalized(self, capture_id: str, root: Path, targets: list[OffloadTarget]) -> None:
        """Tell the listener which cameras' videos of *capture_id* are here, still on their way or did not arrive.

        A copy that finishes an earlier one covers only some cameras, so the cameras of the
        capture come from its start events and its manifest as well as from *targets*.
        """
        if self._on_finalized is None:
            return
        entries = manifest.load(root)
        requested = {
            r[0]: r[1] for r in self._session.execute(
                "SELECT camera_instance_id, camera_mode_id FROM capture_events "
                "WHERE capture_id = ? AND start_cmd_ts IS NOT NULL", (capture_id,))
        }
        requested.update({e.camera_instance_id: e.mode_id for e in entries.values()})
        requested.update({t.camera_instance_id: t.mode_id for t in targets})
        labels = {e.camera_instance_id: label for label, e in entries.items()}
        labels.update({t.camera_instance_id: t.label for t in targets})
        missing, copying = {}, []
        for t in targets:
            p = self._progress[t.label]
            if not p.ended:
                if p.away:
                    missing[t.camera_instance_id] = AWAY
                else:
                    copying.append(t.camera_instance_id)
                continue
            refused = [v for v in p.videos if v["status"] == "not_registered"]
            if p.error:
                missing[t.camera_instance_id] = p.error if p.state == "skipped" else f"copying failed: {p.error}"
            elif refused:
                missing[t.camera_instance_id] = f"copied, not added: {refused[0]['notes']}"
            elif not p.videos:
                missing[t.camera_instance_id] = "the camera has no new video"
        try:
            self._on_finalized(capture_id, requested, missing=missing, labels=labels, copying=copying)
        except Exception:
            logger.exception("Optional wand ingestion enqueue failed")

    async def _one(
        self,
        capture_id: str,
        target: OffloadTarget,
        root: Path,
        registry: sqlite3.Connection | None,
        gate: asyncio.Semaphore,
        only: dict[str, list[str]] | None = None,
        link_changed: Callable[[], None] = lambda: None,
    ) -> None:
        progress = self._progress[target.label]
        if not target.driver.supports_offload:
            progress.state = "skipped"
            progress.error = "this camera's videos cannot be copied over its link; copy them manually"
            self._publish()
            return
        try:
            absent: list[str] = []
            entry = manifest.load(root).get(target.label)
            before = self._baseline.get(target.label) if only is None else entry.before if entry else None
            if only is None and before is not None and not (entry and entry.files):
                # Kept until the camera has listed what is new, which may be after a restart and further takes.
                manifest.record(root, target.label, target.camera_instance_id, target.mode_id, [], before=sorted(before))
            files: list[MediaFile] | None = None
            if only is not None or before is not None:
                listing = await self._watched(target, target.driver.list_media(), link_changed)
                if only is None:
                    files = self._new_videos(listing, before)
                elif before is not None:
                    files = self._list_late(capture_id, target, root, before, listing)
                else:
                    on_camera = {f.path: f for f in listing}
                    files = [on_camera[p] for p in only[target.label] if p in on_camera]
                    absent = [p for p in only[target.label] if p not in on_camera]
            if files is None:
                progress.state = "skipped"
                progress.error = "the recordings from before the capture were not listed, so the new ones cannot be told"
                self._on_alert(target.label, "offload_failed", f"{target.label}: {progress.error}", True)
                return
            if only is None:
                manifest.record(root, target.label, target.camera_instance_id, target.mode_id, [f.path for f in files],
                                {f.path: f.size for f in files if f.size is not None})
            progress.files = len(files)
            progress.bytes_total = sum(f.size or 0 for f in files)
            self._publish()
            offsets: dict[str, int] = {}
            running = 0
            for f in files:
                offsets[f.path] = running
                running += f.size or 0

            def on_progress(file: MediaFile, done: int, total: int | None) -> None:
                progress.bytes_done = offsets[file.path] + done
                if time.monotonic() - self._last_publish >= PROGRESS_INTERVAL_S:
                    self._publish()

            async with gate:
                progress.state = "copying"
                self._publish()
                results = await self._watched(
                    target, offload_camera(target.driver, root, files=files, progress=on_progress), link_changed)
                progress.state = "registering"
                self._publish()
                for result in results:
                    await self._register(capture_id, target, result, registry, progress)
                    if self.delete_after:
                        await self._watched(target, self._delete_from_camera(target, result, progress), link_changed)
                    progress.files_done += 1
            progress.bytes_done = progress.bytes_total
            if absent:
                progress.state = "failed"
                progress.error = f"no longer on the camera: {', '.join(absent)}"
                self._on_alert(target.label, "offload_failed", f"{target.label}: {progress.error}", True)
            else:
                progress.state = "done"
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001  (one camera's failure must not stop the others)
            logger.exception("%s: offload failed; the camera reports %s", target.label, target.driver.status)
            progress.state, progress.error = "failed", str(exc)
            self._on_alert(target.label, "offload_failed", f"{target.label}: copying the videos failed: {exc}", True)
        finally:
            self._publish()

    async def _watched(self, target: OffloadTarget, work: Any, link_changed: Callable[[], None]) -> Any:
        """The result of the coroutine *work*, noting meanwhile whether the camera is away."""
        progress = self._progress[target.label]
        task = asyncio.ensure_future(work)
        try:
            while not (await asyncio.wait({task}, timeout=LINK_CHECK_S))[0]:
                if (away := target.driver.status.link != LinkState.UP) != progress.away:
                    progress.away = away
                    link_changed()
            progress.away = False
            return task.result()
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    async def _delete_from_camera(self, target: OffloadTarget, result: Any, progress: _Progress) -> None:
        """Delete a copied recording from the camera, if the copy can be relied on.

        Only a recording that has been registered, whose copy is on disk with the size the
        camera announced, and that could be read as a video, is deleted. Anything else stays on
        the camera, and the reason is noted with the video.
        """
        video = progress.videos[-1] if progress.videos else {}
        reason = None
        if not target.driver.supports_delete:
            return
        if video.get("status") in (None, "not_registered", str(registration.VideoStatus.UNREADABLE)):
            reason = "it was not registered as a readable video"
        elif not result.path.is_file() or (result.file.size is not None and result.path.stat().st_size != result.file.size):
            reason = "the copy is not the size the camera announced"
        elif not sidecar_path(result.path).is_file():
            reason = "the copy has no record of its checks"
        if reason is None:
            try:
                await target.driver.delete(result.file)
                mark_deleted(result.path)
                video["deleted"] = True
                return
            except OffloadError as exc:
                reason = str(exc)
        video["notes"] = f"{video.get('notes') or ''} kept on the camera: {reason}".strip()
        logger.warning("%s: %s kept on the camera: %s", target.label, result.file.path, reason)

    def _registered_video(self, capture_id: str, target: OffloadTarget, result: Any) -> dict[str, Any] | None:
        row = self._session.execute(
            "SELECT v.verify_status, v.verify_notes, m.name FROM capture_videos v "
            "LEFT JOIN camera_modes m ON m.id = v.camera_mode_id "
            "WHERE v.shot_id = ? AND v.camera_instance_id = ? AND v.source_path = ?",
            (capture_id, target.camera_instance_id, result.file.path),
        ).fetchone()
        if row is None:
            return None
        return {"file": result.file.name, "status": row[0] or "ok", "mode": row[2], "notes": row[1] or ""}

    async def _register(self, capture_id: str, target: OffloadTarget, result: Any, registry: sqlite3.Connection | None, progress: _Progress) -> None:
        earlier = self._registered_video(capture_id, target, result)
        facts = None
        if self._registrar is None and earlier is None:
            try:
                facts = await asyncio.to_thread(registration.read_video_facts, result.path)
            except registration.ProbeError:
                facts = None
        sha256 = result.sha256
        # A file is read in full for its hash once: by the download that copies it, or here if
        # it was copied earlier. Registration compares that value with the copy sidecar's.
        if sha256 is None:
            try:
                sha256 = (await asyncio.to_thread(hash_file, result.path)).sha256
            except (OSError, ValueError) as exc:
                logger.warning("%s: %s was not hashed: %s", target.label, result.file.name, exc)
        try:
            if earlier is not None:  # copied before; adding the file again would register the video twice
                recorded = recorded_hash(result.path)
                if sha256 is not None and recorded is not None and sha256 != recorded:
                    raise registration.HashMismatchError(result.path, recorded, sha256)
                progress.videos.append(earlier)
                return
            video = (self._registrar or registration.register_video)(
                self._session,
                registry,
                self._session_id,
                capture_id,
                target.camera_instance_id,
                result.path,
                expected_mode_id=target.mode_id,
                facts=facts,
                source_path=result.file.path,
                sha256=sha256,
                label=target.label,
            )
        except registration.RegisterError as exc:
            progress.videos.append({"file": result.file.name, "status": "not_registered", "notes": str(exc)})
            self._on_alert(target.label, "offload_failed", f"{target.label}: {result.file.name} was copied but not registered: {exc}", True)
            return
        progress.videos.append(
            {"file": result.file.name, "status": str(video.status), "mode": video.mode_name, "notes": video.notes}
        )
        if video.status not in (registration.VideoStatus.OK, registration.VideoStatus.MODE_ASSUMED):
            self._on_alert(target.label, "video_mode", f"{target.label}: {result.file.name}: {video.notes}", True)
