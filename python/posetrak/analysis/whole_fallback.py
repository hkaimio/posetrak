# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Reads the whole video of a camera by itself where its quick timing failed or fine timing contradicts it.

The capture daemon and the main application each run a :class:`WholeFallback` for the session they have open.
What there is to read follows from the session, so nothing is lost when the program ends. One video is read at a
time on a computer, at a low priority, and not on battery nor while the capture daemon records or times a
capture. Each camera is tried once per quick timing: a new video or a new survey of the beacon gives another one.
"""
from __future__ import annotations

from contextlib import suppress
from dataclasses import dataclass
import json
import logging
import multiprocessing as mp
import os
from pathlib import Path
import queue
import sqlite3
import threading
import time

import psutil

from posetrak.db import camera_timings, file_lock
from posetrak.db.folder_writer import yield_to_others
from posetrak.db.manual_sync import left_out_cameras
from posetrak.db.wand_analysis import list_wand_videos, select_ready_timing, wand_qualification
from posetrak.sync.qualification_text import whole_helps

from . import wand_demonstrator as demo
from .fine_timing import contradicted
from .quick_wand import decoder_reads_quick
from .wand_capture import pausable
from .wand_first_pass import first_pass_dir

POLL_S = 10.0  # between looks for something to read
HELD_POLL_S = 1.0  # between looks whether a reading has to wait
CANCEL_GRACE_S = 5.0

_log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Waiting:
    """A camera whose whole video should be read."""

    timing_id: str  # camera_timings.id of its quick timing
    video_id: str
    capture_id: str
    camera_id: str
    camera: str  # its label
    bundle: str  # of the quick timing


def daemon_lock():
    """The lock a capture daemon holds while it records or has captures to time."""
    return file_lock.FileLock(file_lock.COMPUTER / "posetrak-capture-busy.lock")


def held():
    """What a reading has to wait for, in words; "" when it can go on."""
    battery = psutil.sensors_battery()
    if battery is not None and battery.power_plugged is False:
        return "waits for mains power"
    return "waits while captures are recorded or timed" if daemon_lock().taken() else ""


def _reading_lock():
    """The lock of the one program of this computer that reads a whole video."""
    return file_lock.FileLock(file_lock.COMPUTER / "posetrak-whole-timing.lock")


def _running_path(session_path):
    return first_pass_dir(session_path).with_name("whole-running.json")


def being_read(session_path, capture_id):
    """``(what is done, percent or None)`` of the whole video of a capture that a program of this computer reads.

    None when none is read. Raises OSError or ValueError while the state is being written.
    """
    if not _running_path(session_path).exists():
        return None
    record = demo.read_json(_running_path(session_path))
    # The file of a program that was killed stays, its lock does not.
    if record["capture_id"] != capture_id or not _reading_lock().taken():
        return None
    return record["doing"], record["percent"]


def _tried_path(session_path):
    return first_pass_dir(session_path).with_name("whole-tried.json")


def _tried(session_path):
    """``{camera_timings.id: error or ""}`` of the quick timings whose videos were read whole."""
    try:
        return demo.read_json(_tried_path(session_path))
    except (OSError, ValueError):
        return {}


def _quick_failed(session, row):
    """Whether the quick timing of a camera failed for a reason that the rest of its video can solve."""
    for key, raw in session.execute(
            "SELECT a.sync_config_id,a.manifest_json FROM sync_wand_analyses a JOIN sync_configs s "
            "ON s.id=a.sync_config_id WHERE s.shot_id=? ORDER BY a.rowid DESC", (row.capture_id,)).fetchall():
        manifest = json.loads(raw)
        if why := manifest.get("offline_admission", {}).get("left_out", {}).get(row.camera_id):
            return not why.endswith(camera_timings.OTHER_TAKE)
        if row.timing_id in manifest.get("camera_timings", ()):
            record = wand_qualification(session, key)
            timed = any(level != "none" for level in (record.camera_levels or {}).values())
            if not whole_helps(record.reasons, row.camera_id, timed):
                return False
            videos = demo.read_json(Path(row.bundle) / "result.json")["videos"]
            return any(r["quality"] > 0 for v in videos if v["video_id"] == row.video_id for r in v["scan"])
    return False


def waiting(session, tried=()):
    """The cameras whose whole videos should be read, those of the newest capture first.

    Args:
        session: The session database.
        tried: ``camera_timings.id`` of quick timings that are not looked at.

    Returns:
        A list of ``Waiting``. A camera is not in it when more pictures cannot help: the beacon was never seen or
        did not stand still, the video is of another capture, or its file, lens or readout is missing.
    """
    found, jumped = [], {}
    for values in session.execute(
            "SELECT t.id,t.video_id,v.shot_id,v.camera_instance_id,c.label,t.bundle FROM camera_timings t "
            "JOIN capture_videos v ON v.id=t.video_id AND v.sha256=t.video_sha256 "
            "JOIN camera_instances c ON c.id=v.camera_instance_id JOIN captures p ON p.id=v.shot_id "
            "WHERE t.mode='quick' AND t.created_at=(SELECT MAX(created_at) FROM camera_timings "
            "WHERE video_id=t.video_id AND mode='quick') AND NOT EXISTS (SELECT 1 FROM camera_timings w "
            "JOIN sync_wand_analyses a ON instr(a.manifest_json,w.id) WHERE w.mode='whole' AND w.video_id=t.video_id "
            "AND w.video_sha256=t.video_sha256 AND w.target_sha256=t.target_sha256) "
            "ORDER BY p.capture_number DESC,c.label").fetchall():
        row = Waiting(*values)
        if row.timing_id in tried:
            continue
        try:
            wrong = _quick_failed(session, row)
            if not wrong and session.execute(
                    "SELECT 1 FROM fine_timing_blocks WHERE camera_timing_id=?", (row.timing_id,)).fetchone():
                if row.capture_id not in jumped:
                    jumped[row.capture_id] = contradicted(session, row.capture_id)
                wrong = row.video_id in jumped[row.capture_id]
            video = next(v for v in list_wand_videos(session, row.capture_id) if v.video_id == row.video_id)
            if wrong and not demo.source_problems(video, static=True):
                found.append(row)
        except (OSError, ValueError, KeyError) as error:  # its files are not on this computer, or damaged
            _log.info("%s is not read whole: %s", row.camera, error)
    return found


def _request(session, row):
    """The request to read a camera whole with the inputs of its quick timing, beside the cameras timed before."""
    quick = next(c for c in camera_timings.read_cameras(row.bundle) if c.id == row.timing_id)
    options = camera_timings.own_options(quick.request.get("options", {}), False)
    options.pop("validation_windows", None)
    videos = [v for v in list_wand_videos(session, row.capture_id) if not demo.source_problems(v, static=True)]
    request, sources = demo.capture_inputs(row.capture_id, videos, quick.request["target"], options)

    def timed(key):
        inputs = (dict(request, options=camera_timings.own_options(options, fast)) for fast in (False, True))
        return any(camera_timings.stored_camera(session, key, camera_timings.camera_input(one, sources[key], key), 0)
                   for one in inputs)

    sources = {k: s for k, s in sources.items() if k == row.video_id or timed(k)}
    return dict(request, videos=[v for v in request["videos"] if v["video_id"] in sources]), sources


def read_whole(session_path, row, *, cancelled=lambda: False, pause=None, progress=lambda event: None):
    """Read the whole video of a camera, store its timing and that of the capture, and select it by the usual rules.

    Args:
        session_path: The session database.
        row: The ``Waiting`` camera.
        cancelled: Whether to stop.
        pause: As for :func:`~posetrak.analysis.wand_demonstrator.analyze`.
        progress: Receives its progress events.

    Raises:
        InterruptedError: If cancelled.
        RuntimeError: If the video could not be read.
    """
    for last in (False, False, True):
        try:
            with demo.connect(session_path) as session:
                request, sources = _request(session, row)
                result = demo.analyze(
                    session, row.capture_id, output=demo.default_output(session_path), request=request, sources=sources,
                    workers=1, resource_cap=max(1, min(24, os.process_cpu_count() or 1) // 2), cancelled=cancelled,
                    progress=progress, first_pass_dir=first_pass_dir(session_path), pause=pause,
                    keep=frozenset(sources) - {row.video_id})
                if row.camera_id in result["failed"]:
                    raise RuntimeError(result["left_out"][row.camera_id])
                key = result["sync_config_id"]
                try:
                    select_ready_timing(session, row.capture_id, key, wand_qualification(session, key).bundle,
                                        selected_by="daemon")
                except (ValueError, OSError) as error:  # the timing is stored all the same
                    _log.warning("The timing of capture %s is not selected: %s", row.capture_id, error)
            return
        except sqlite3.OperationalError:  # another program wrote; the camera's own timing is stored by now
            if last:
                raise
            time.sleep(2)


def readings(session, capture_id, request, sources):
    """How :func:`analyze` will get the timing of each camera, from the stored rows alone.

    Args:
        session: The session database.
        capture_id: ``captures.id``.
        request: The decode request of the capture's videos.
        sources: Their sources.

    Returns:
        Video id -> "timed" or "untimed" for a stored timing that is kept, "quick" or "whole" for a video to read.
    """
    options, plan = request["options"], {}
    quick = "quick" in options
    for key, source in sources.items():
        inputs = [camera_timings.camera_input(dict(request, options=camera_timings.own_options(options, fast)), source, key)
                  for fast in (False, quick)]
        stored = {r[0] for r in session.execute(
            "SELECT status FROM camera_timings WHERE video_id=? AND input_sha256 IN (?,?) "
            "AND json_extract(options_json,'$.validation_windows')>=?",
            (key, *inputs, 0 if quick else options["validation_windows"]))}
        plan[key] = ("timed" if "fine_decoded" in stored else "untimed" if stored else "quick" if quick else "whole")
    if quick and "untimed" in plan.values():
        plan.update((row.video_id, "whole") for row in waiting(session) if row.video_id in plan)
    return plan


def analyze(session, capture_id, *, request, sources, output, progress, **options):
    """:func:`~posetrak.analysis.wand_demonstrator.analyze`, then whole videos where a quick timing failed for want
    of pictures. While another program reads whole videos, that is left to it."""
    options.update(sources=sources, progress=progress)
    if not request["options"].get("quick"):
        return demo.analyze(session, capture_id, request=request, output=output, **options)
    only = _reading_lock()
    alone = only.acquire()  # before the quick timings are stored, which the application's own reader looks for
    try:
        result = demo.analyze(session, capture_id, request=request, output=output, **options)
        again = {row.video_id for row in waiting(session) if row.video_id in sources} if alone else ()
        if not again:
            return result
        for key in again:
            progress(dict(stage="whole_instead", video_id=key, message="read whole: its quick timing failed"))
        whole = dict(request, options=camera_timings.own_options(request["options"], False))
        return demo.analyze(session, capture_id, request=whole, output=output.with_name(output.name + "-whole"),
                            keep=frozenset(sources) - again, **options)
    finally:
        only.release()


def _work(session_path, row, cancel, pause, messages):
    """:func:`read_whole` in a process of its own, which ends with the program that started it."""
    yield_to_others()
    parent = mp.parent_process()
    try:
        read_whole(session_path, row, pause=pause, progress=lambda event: messages.put(("progress", event)),
                   cancelled=pausable(lambda: cancel.is_set() or not parent.is_alive(), pause))
        messages.put(("done", ""))
    except InterruptedError:
        pass
    except Exception as error:
        messages.put(("done", str(error) or type(error).__name__))


class WholeFallback(threading.Thread):
    """Reads what :func:`waiting` finds in a session, one video after the other, until it is closed."""

    def __init__(self, session_path, show, *, target=_work):
        """
        Args:
            session_path: The session database.
            show: Called from this thread with ``(captures.id, line, read)``: the line to show for the capture,
                "" when the reading is over, and whether its timing may have changed.
            target: Replaces the work of the child process (tests).
        """
        super().__init__(name="whole timing", daemon=True)
        self._path, self._show, self._target = Path(session_path), show, target
        self._closing, self._cancel = threading.Event(), threading.Event()
        self._stopped = set()  # by a person: read when the program is started again
        self.capture_id = None  # of the video being read

    def stop(self):
        """Stop the reading in progress; it is taken up when the program is started again."""
        self._cancel.set()

    def close(self):
        """Stop, and wait for the end."""
        self._closing.set()
        if self.is_alive():
            self.join()

    def run(self):
        if not decoder_reads_quick():
            return
        only, seen = _reading_lock(), None
        try:
            with demo.connect(self._path, readonly=True) as session:
                while not self._closing.wait(POLL_S):
                    version = session.execute("PRAGMA data_version").fetchone()[0]
                    if version == seen or held() or not only.acquire():
                        continue
                    try:
                        found = [r for r in waiting(session, self._stopped | _tried(self._path).keys())
                                 if r.camera_id not in left_out_cameras(session, r.capture_id)]
                        if found:
                            self._read(found[0])
                        else:
                            seen = version  # nothing until somebody writes to the session
                    finally:
                        only.release()
        except (OSError, ValueError, sqlite3.Error):
            _log.exception("No whole videos are read for the timing of %s", self._path)

    def _note(self, record):
        """Write *record* down for :func:`being_read`; the reading goes on when that fails."""
        with suppress(OSError):
            _running_path(self._path).parent.mkdir(exist_ok=True)
            demo.replace_json(_running_path(self._path), record)

    def _read(self, row):
        """Read one video in a child process, and hold it while :func:`held` says so."""
        from pipeline.capture.wand_ingestion import Progress

        context = mp.get_context("spawn")
        cancel, pause, messages = context.Event(), context.Event(), context.Queue()
        process = context.Process(target=self._target, args=(str(self._path), row, cancel, pause, messages))
        progress, error, waits, step, percent = Progress([row.video_id]), None, "", "", 0
        shown, looked, deadline = None, time.monotonic(), None
        self._cancel.clear()
        self.capture_id = row.capture_id
        process.start()
        try:
            while process.is_alive() or not messages.empty():
                if self._closing.is_set() or self._cancel.is_set():
                    cancel.set()
                    deadline = deadline or time.monotonic() + CANCEL_GRACE_S
                    if time.monotonic() > deadline:
                        process.terminate()
                        break
                if time.monotonic() - looked >= HELD_POLL_S:
                    looked, waits = time.monotonic(), held()
                    (pause.set if waits else pause.clear)()
                doing = (f"{row.camera}: " + ("reading the whole video" if percent is not None else step)
                         + (f", {waits}" if waits else ""))
                done = None if waits else percent
                line = doing if done is None else f"{doing}, {done} %"
                if line != shown:
                    shown = line
                    self._note(dict(capture_id=row.capture_id, doing=doing, percent=done))
                    self._show(row.capture_id, line, False)
                try:
                    kind, value = messages.get(timeout=0.2)
                except queue.Empty:
                    continue
                if kind == "done":
                    error = value
                elif value.get("video_id") in (None, row.video_id):
                    step, percent = progress.update(value)
            process.join()
            if error is None:  # stopped, or the process was killed: once more when the program is started again
                self._stopped.add(row.timing_id)
            else:
                path = _tried_path(self._path)
                path.parent.mkdir(exist_ok=True)
                demo.write_json(path, {**_tried(self._path), row.timing_id: error})
        finally:
            self.capture_id = None
            self._note(dict(capture_id=None))
            self._show(row.capture_id, "", error is not None)
