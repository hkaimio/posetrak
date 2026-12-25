# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Bounded wand admission after finalized capture offload.

Operational state is a sidecar, not a timing map or selection authority. Only
this daemon's parent publishes to the session; analysis children use scratch DBs.
A stored result that needs no decision becomes the capture's selected timing, unless a person chose one.

The cameras whose videos arrived are analysed, each by itself, so that a camera is read once however
often another one arrives or fails; every other camera of the capture is listed with its reason. The first
camera is analysed while the others are still being copied, at a lower priority than the copying, and those
that arrive meanwhile join the running analysis. While a take is recording nothing starts, and a running
analysis pauses.

When no capture waits, the whole videos of cameras that quick timing could not time are read one by one
(:mod:`posetrak.analysis.whole_fallback`), and the capture is then put together again.
"""

import asyncio
from contextlib import closing, contextmanager
import hashlib
import json
import logging
import multiprocessing as mp
import os
from pathlib import Path
import queue
import sqlite3
import time
import threading

from pipeline.capture.timing_targets import TimingTargets
from posetrak.analysis import wand_demonstrator as demo
from posetrak.analysis.wand_targets import keep_daemon_target
from posetrak.analysis.whole_fallback import WholeFallback, being_read, daemon_lock
from posetrak.db.camera_timings import camera_input, register
from posetrak.db.file_lock import FileLock
from posetrak.db.folder_writer import yield_to_others
from posetrak.db.wand_analysis import (
    _bindings,
    _hash,
    list_wand_videos,
    load_wand_analysis,
    select_ready_timing,
    selected_wand_config_id,
    wand_qualification,
)
from posetrak.sync.from_analysis import fingerprint
from posetrak.sync.qualification_text import MANUAL_WORD, advice, explain, timing_words
from posetrak.sync.wand_qualification import MIN_TIMED_CAMERAS

#: Automatic attempts on one set of inputs; a retry by hand starts the count again.
MAX_ATTEMPTS = 2
#: What a running analysis does, by the stage of its progress events; every other stage reads the videos.
STEPS = {
    "authenticate": "checking the files",
    "clock_validation": "checking the clocks",
    "qualify": "storing the result",
    "store": "storing the result",
    "complete": "storing the result",
}
#: The decoder reads a whole video twice, once to find the LEDs, once to read them; its progress events say so.
DECODE_PASSES = 2
CANCEL_GRACE_S = 2.0
#: Characters the longest path of an analysis may add below the root folder. Windows refuses a path
#: over 259 characters; with the default root a session path of 130 characters still fits.
WORK_PATH_BUDGET = 110

_log = logging.getLogger(__name__)


def default_root(database):
    return Path(str(Path(database).resolve()) + ".wand-ingestion")


def state_path(root, capture_id):
    return Path(root) / (hashlib.sha256(capture_id.encode()).hexdigest() + ".json")


def run_folder(root, capture_id, identity):
    """The folder of a capture's attempts on one set of inputs; its name counts in ``WORK_PATH_BUDGET``."""
    return Path(root) / f"{hashlib.sha256(capture_id.encode()).hexdigest()[:12]}-{identity[:12]}"


def _camera_dir(root):
    """The folder of the cameras' own analyses, shared by the attempts and captures of a daemon."""
    return Path(root) / "cameras"


def read_state(database, capture_id, root=None):
    path = state_path(root or default_root(database), capture_id)
    if not path.exists():
        return dict(
            capture_id=capture_id,
            state="not_analyzed",
            reason="No ingestion analysis recorded",
        )
    return demo.read_json(path)


def _alive_lock(root):
    """The lock a daemon holds as long as it goes on with the captures whose states are in *root*."""
    return FileLock(Path(root) / "daemon.lock")


def running_timing(database, capture_id):
    """``(state, what is done, percent or None)`` of a timing that a program of this computer makes, from two small files.

    None when none is made, also when a daemon that has ended left one unfinished. Raises OSError or ValueError
    while a state is being written.
    """
    record = read_state(database, capture_id)
    if record["state"] in ("queued", "running") and _alive_lock(default_root(database)).taken():
        view = timing_view(record)
        return view["word"], " · ".join(filter(None, (view["count"], view["step"]))), view["percent"]
    whole = being_read(database, capture_id)
    return whole and ("Timing…", *whole)


class NotAnalyzed(ValueError):
    """The capture cannot be analysed as it is.

    Args:
        reason: Why, in words, with the command or action that fixes it.
        cameras: The capture's cameras as :func:`_expected_cameras` lists them; None if not known.
        waiting: Whether it only takes more videos to arrive.
        code: Why, as a code that :func:`~posetrak.sync.qualification_text.advice` knows; None: the cameras' own.
    """

    def __init__(self, reason, cameras=None, waiting=False, code=None):
        super().__init__(reason)
        self.cameras = cameras
        self.waiting = waiting
        self.code = code


def input_identity(prepared):
    """The fingerprint of what an analysis depends on; the cameras left out are not part of it."""
    return fingerprint({k: v for k, v in prepared.items() if k != "cameras"})


def _video_problem(row, video, wanted_mode, static, number):
    """Why a camera's registered video cannot be analysed: ``(code, reason with the fix)``, or None when it can.

    The code is one :func:`~posetrak.sync.qualification_text.advice` knows.

    Args:
        row: The ``capture_videos`` row.
        video: Its ``WandVideo``.
        wanted_mode: ``camera_modes.id`` the camera was armed with; None if not known.
        static: Whether the target is static, which needs the mode's readout.
        number: The capture's number, for the commands named.
    """
    if row["verify_status"] != "ok":
        return "retry", (f"its capture mode is not confirmed ({row['verify_status'] or 'not checked'})"
                         + (f": {row['verify_notes']}" if row["verify_notes"] else ""))
    if wanted_mode and row["camera_mode_id"] != wanted_mode:
        return "other_mode", "it was recorded in another mode than it was armed with"
    if not row["sha256"] or not row["collected_at"] or not row["source_path"]:
        return "retry", "its copy has no hash or no record of where it came from"
    if row["intrinsics_calibration_id"] is None:
        return "no_lens", (
            "no lens calibration, because its camera mode has no default lens. For this capture: posetrak "
            f"--session DB capture set-intrinsics {number} CAMERA CALIBRATION, then retry; for coming "
            "ones: posetrak calib default CALIBRATION")
    problems = demo.source_problems(video, static)
    if not problems:
        return None
    return "no_readout" if demo.no_readout_text(video) in problems else "retry", "; ".join(problems)


def _expected_cameras(conn, capture_id, requested, missing, labels, static):
    """Every camera of the capture, and why it is not analysed.

    Args:
        conn: The session database, with ``sqlite3.Row`` rows.
        capture_id: ``captures.id``.
        requested: Camera instance id -> ``camera_modes.id`` of the cameras that recorded the capture.
        missing: Camera instance id -> why its video did not arrive.
        labels: Camera instance id -> label, for cameras the session does not have.
        static: Whether the target is static.

    Returns:
        ``(cameras, usable)``: per camera ``camera_id``, ``camera`` (its label), ``video`` (whether
        one is registered), ``reason`` (None: it is analysed) and ``code`` (the reason as a code), by
        label; and the ``(row, WandVideo)`` of the cameras to analyse.
    """
    rows = {}
    ordered = conn.execute(
        "SELECT * FROM capture_videos WHERE shot_id=? ORDER BY camera_instance_id,id", (capture_id,))
    for row, video in zip(ordered.fetchall(), list_wand_videos(conn, capture_id)):
        rows.setdefault(row["camera_instance_id"], []).append((row, video))
    names = dict(labels) | {r[0]: r[1] for r in conn.execute("SELECT id,label FROM camera_instances") if r[1]}
    number = conn.execute("SELECT capture_number FROM captures WHERE id=?", (capture_id,)).fetchone()
    cameras, usable = [], []
    for cam in sorted(set(requested) | set(rows)):
        found, code = rows.get(cam, []), "retry"
        if not found:
            code, reason = "no_video", missing.get(cam) or "its video is not on this computer"
        elif len(found) > 1:
            reason = f"it has {len(found)} video files; a recording in several files is not supported"
        else:
            code, reason = _video_problem(*found[0], requested.get(cam), static,
                                          number[0] if number else "CAPTURE") or (None, None)
        if reason is None:
            usable.append(found[0])
        cameras.append(dict(camera_id=cam, camera=names.get(cam, cam), video=bool(found), reason=reason,
                            code=code))
    return sorted(cameras, key=lambda c: c["camera"]), usable


def _left_out_text(cameras):
    """The cameras left out with their reasons, those with the same reason together."""
    by_reason = {}
    for c in cameras:
        if c["reason"]:
            by_reason.setdefault(c["reason"], []).append(c["camera"])
    return "; ".join(f"{', '.join(names)}: {reason}" for reason, names in by_reason.items())


def prepare(database, capture_id, requested, target_path, settling_s=0.25, *, missing=None, labels=None,
            only=None, failed=None):
    """Bind the registered videos of the cameras that can be analysed, reading only.

    Args:
        database: The session database.
        capture_id: ``captures.id``.
        requested: Camera instance id -> ``camera_modes.id`` it was armed with, of every camera that
            recorded the capture.
        target_path: The measured target request.
        settling_s: How long the files must stay unchanged.
        missing: Camera instance id -> why its video did not arrive.
        labels: Camera instance id -> label, for cameras the session does not have.
        failed: Camera instance id -> ``sha256`` of its video and ``reason``, for cameras that are not to be
            tried again with the same video.
        only: Camera instance ids to bind, for checking an analysis again after another camera's
            video may have arrived; None for every camera that can be analysed.

    Returns:
        The request, sources, bindings, file states, target hash and registration of the analysed
        videos, and ``cameras``, every camera of the capture (:func:`_expected_cameras`).

    Raises:
        NotAnalyzed: If the target or a video to analyse is not there.
        StaleInputs: If a file is still changing, or a camera of *only* cannot be analysed any more.
    """
    if target_path is None or not Path(target_path).is_file():
        raise NotAnalyzed(
            "no beacon or wand target. Choose one in the Settings of the capture page, or set wand_request in the "
            "[daemon] section of the capture daemon's configuration to its measured target request and restart the "
            "daemon", code="no_target")
    template = demo.read_json(target_path)
    target = template.get("target", {})
    if (
        not target.get("provenance")
        or not target.get("markers")
        or not target.get("banks")
    ):
        raise NotAnalyzed("Measured target geometry/provenance is missing", code="no_target")
    with closing(
        sqlite3.connect(Path(database).resolve().as_uri() + "?mode=ro", uri=True)
    ) as conn:
        conn.row_factory = sqlite3.Row
        cameras, usable = _expected_cameras(
            conn, capture_id, requested, missing or {}, labels or {}, demo.is_static(target)
        )
        for camera in cameras if only is None else ():
            before = (failed or {}).get(camera["camera_id"])
            if before and any(r["camera_instance_id"] == camera["camera_id"] and r["sha256"] == before["sha256"]
                              for r, _ in usable):
                camera.update(reason=before["reason"], code="failed")
        usable = [(r, v) for r, v in usable
                  if not any(c["camera_id"] == r["camera_instance_id"] and c["reason"] for c in cameras)]
        if only is not None:
            usable = [(r, v) for r, v in usable if r["camera_instance_id"] in only]
            if {r["camera_instance_id"] for r, _ in usable} != set(only):
                raise demo.StaleInputs(
                    "Finalized inputs changed during analysis: "
                    + _left_out_text([c for c in cameras if c["camera_id"] in only])
                )
        elif not usable:
            raise NotAnalyzed(
                f"0 of {len(cameras)} cameras can be timed. " + _left_out_text(cameras),
                cameras,
                waiting=not any(c["video"] for c in cameras),
            )
        stats = {}
        for r, _ in usable:
            s = Path(r["file_path"]).stat()
            stats[str(Path(r["file_path"]))] = [s.st_size, s.st_mtime_ns, s.st_ino]
        request, sources = demo.capture_inputs(
            capture_id, [v for _, v in usable], target, template.get("options", {}), quick=True
        )
        try:
            bindings = _bindings(conn, capture_id, sources)
        except (ValueError, OSError) as error:
            raise demo.StaleInputs(str(error)) from error
        registration = [dict(r) for r, _ in usable]
    time.sleep(settling_s)
    for name, prior in stats.items():
        s = Path(name).stat()
        if [s.st_size, s.st_mtime_ns, s.st_ino] != prior:
            raise demo.StaleInputs("Growing/replaced finalized source: " + name)
    return dict(
        request=request,
        sources=sources,
        bindings=bindings,
        stats=stats,
        target_sha256=_hash(Path(target_path)),
        registration=registration,
        cameras=cameras,
    )


def stored_record(session, capture_id):
    """A record for :func:`timing_view` of a timing the session has but this daemon did not make.

    Args:
        session: The session database.
        capture_id: ``captures.id``.

    Returns:
        The record of its selected timing, else of its newest one; None when it has none.
    """
    row = session.execute(
        "SELECT a.sync_config_id, a.qualification_json FROM sync_wand_analyses a LEFT JOIN capture_sync_selections s "
        "ON s.sync_config_id = a.sync_config_id AND s.capture_id = ?1 "
        "WHERE json_extract(a.manifest_json, '$.capture_id') = ?1 ORDER BY s.capture_id IS NULL, a.rowid DESC",
        (capture_id,)).fetchone()
    if row is None:
        return None
    found = json.loads(row[1])
    cameras = session.execute("SELECT DISTINCT i.id, i.label FROM capture_videos v JOIN camera_instances i "
                              "ON i.id = v.camera_instance_id WHERE v.shot_id = ? ORDER BY i.label", (capture_id,))
    return dict(
        capture_id=capture_id, state="stored", config_id=row[0], outcome=found["status"],
        cameras=[dict(camera_id=key, camera=label, video=True, reason=None) for key, label in cameras],
        summary=dict(cameras={c: dict(v, level=v.get("level", "fine")) for c, v in found["cameras"].items()},
                     qualification=dict(reasons=found.get("reasons", [])), target_note=found.get("target_note")))


def with_manual(session, record):
    """A record with the cameras of its capture that have a manual sync, or that a person left out.

    They are read when the record is shown, because a person sets them after the analysis.

    Args:
        session: The session database.
        record: A record for :func:`timing_view`.

    Returns:
        The record, with ``manual`` (camera ids) and ``unwanted`` (camera id to label) when it has a timing.
    """
    config_id = record.get("config_id")
    if record.get("state") != "stored" or not config_id:
        return record
    found = wand_qualification(session, config_id)
    return dict(record, manual=sorted(found.manual), unwanted=found.unwanted) if found else record


def timing_view(record, paused=False, waits_for=None, whole=None):
    """The timing state of a capture as it is shown, in the same words everywhere.

    Args:
        record: The capture's operational record (:func:`read_state`).
        paused: Whether a take is recording, which holds queued and running analyses.
        waits_for: What a queued analysis waits for, in words; None when not known.
        whole: The line on the camera whose whole video is being read; None when none is.

    Returns:
        ``word`` (the state), ``count`` ("quick · 3 of 5 cameras", what follows it, or None),
        ``percent`` and ``step`` of a running analysis, ``reason`` (why there is no timing, or None),
        ``advice`` (one sentence on what a person can do, None when there is nothing), ``notes`` (what to
        know of a stored one), ``cameras`` (``camera``, ``state`` and ``reason`` of each), ``can_retry``,
        ``attention`` (someone should look at it), ``active`` (it goes on by itself), ``newest_then`` (the
        number of the newest capture when the result came), and ``capture_id`` and ``number``.
    """
    state = record["state"]
    cameras = record.get("cameras") or []
    total = len(cameras) or len(record.get("requested") or {})
    analysing = state in ("queued", "running")
    # Cameras whose video is on its way: nothing is wrong with them, and the timing goes on when one arrives.
    copying = set() if record.get("stopped") else set(record.get("copying") or ())
    active = analysing or bool(copying)
    count = percent = step = reason = todo = None
    names = {c["camera_id"]: c["camera"] for c in cameras}
    # A record written before the cameras had codes tells only whether a video is there.
    left_out = [f"{c['camera_id']}:" + (c.get("code") or ("retry" if c["video"] else "no_video"))
                for c in cameras if c["reason"] and c["camera_id"] not in copying]
    manual, unwanted = record.get("manual") or (), record.get("unwanted") or {}
    notes = []
    rows = [dict(camera=c["camera"], state="", reason=None) if not c["reason"]
            else dict(camera=c["camera"], state="being copied", reason=None) if c["camera_id"] in copying
            else dict(camera=c["camera"], state="left out", reason=c["reason"]) for c in cameras]
    if analysing and paused:
        word, step = "Paused while recording", "continues after STOP"
    elif state == "queued":
        word, step = "Interrupted, continues by itself" if record.get("interrupted") else "Queued", waits_for
    elif state == "running":
        word, percent, step = "Timing…", record.get("percent"), record.get("step")
        count = f"{sum(not c['reason'] for c in cameras)} of {total} cameras"
    elif state == "stored":
        summary = record.get("summary") or {}
        levels = {c: v.get("level") for c, v in (summary.get("cameras") or {}).items()}
        timed = sum(level in ("fine", "coarse") for level in levels.values())
        total = max(total, len(levels))
        reasons = [r for r in [*((summary.get("qualification") or {}).get("reasons") or []), *left_out]
                   if r.split(":")[0] not in {*manual, *unwanted}]  # a person has dealt with these cameras
        notes, todo = explain([r for r in reasons if r not in left_out], names), advice(
            reasons, names, timed=timed > 0,
            quick=[c for c, v in (summary.get("cameras") or {}).items() if v.get("quick")])
        for row, camera in zip(rows, cameras):
            if camera["reason"] is None:
                level = levels.get(camera["camera_id"])
                row["state"] = {"fine": "timed", "coarse": "timed, coarse"}.get(level, "not timed")
            if camera["camera_id"] in manual or camera["camera_id"] in unwanted:
                row.update(state=MANUAL_WORD if camera["camera_id"] in manual else "left out", reason=None)
        if timed < MIN_TIMED_CAMERAS:
            word = f"{timed} of {total} cameras timed"
            if copying:
                word, count = "Waiting for videos", word
        else:
            quick = any(v.get("quick") for v in (summary.get("cameras") or {}).values())
            word, count = timing_words(record.get("outcome"), levels, quick, total, len(manual),
                                       unwanted.values()).split(" · ", 1)
        if summary.get("target_note"):
            notes.append(summary["target_note"])
        selected = summary.get("selected_sync_config_id")
        if summary.get("selection_error"):
            notes.append("Not selected: " + summary["selection_error"])
        elif selected and selected != record.get("config_id") and record.get("outcome") != "needs-attention":
            notes.append("A newer timing is available; the one selected before stays. To use this one: posetrak --session DB sync select "
                         f"--capture {record.get('number') or record['capture_id']} "
                         f"--sync-config {record.get('config_id')}")
    else:
        waiting = record.get("waiting") or copying
        word = "Waiting for videos" if waiting else "Failed" if record.get("code") == "failed" else "Not timed"
        reason = record.get("reason")
        if not waiting:
            todo = advice([record["code"]] if record.get("code") else left_out or ["retry"], names, timed=False)
    if copying and not analysing:
        step, todo = f"{len(copying)} more video{'s are' if len(copying) > 1 else ' is'} being copied", None
    elif whole and not analysing:
        step, todo = whole, None
    return dict(
        capture_id=record["capture_id"], number=record.get("number"), word=word, count=count, percent=percent,
        step=step, reason=reason, advice=todo, notes=notes, cameras=rows, active=active,
        can_retry=state in ("not_analyzed", "stale") or (state == "stored" and bool(record.get("failed_cameras"))),
        attention=not active and (state != "stored" or bool(set(record.get("failed_cameras") or ()) - set(unwanted))
                                  or timed < MIN_TIMED_CAMERAS
                                  or record.get("outcome") == "needs-attention"),
        newest_then=record.get("newest_then"),
    )


def view_line(view):
    """A :func:`timing_view` in one line, for the command line."""
    line = " · ".join(filter(None, [view["word"], view["count"]]))
    if view["percent"] is not None:
        line += f" · {view['percent']} %"
    return line + (f": {view['reason']}" if view["reason"] else "")


@contextmanager
def _analysis_lease(path, cancelled):
    """OS-released lease also bounds overlap with an orphan after daemon death."""
    lock = FileLock(path)
    while not lock.acquire():
        if cancelled():
            raise InterruptedError("Cancelled while waiting for analysis lease")
        time.sleep(0.05)
    try:
        yield
    finally:
        lock.release()


def _child(
    database, capture_id, prepared, folder, workers, resource_cap, cancel, messages, pause=None,
    arrivals=None, coming=0,
):
    from posetrak.analysis.wand_capture import pausable

    parent = mp.parent_process()
    if parent is not None:
        yield_to_others()  # copying the videos of the other cameras goes on meanwhile
    cancelled = pausable(
        lambda: cancel.is_set() or (parent is not None and not parent.is_alive()), pause
    )

    def progress(event):
        try:
            messages.put_nowait(event)
        except queue.Full:
            pass

    try:
        with _analysis_lease(Path(folder).parents[1] / ".analysis.lock", cancelled):
            scratch = Path(folder) / "session.db"
            demo.copy_session(database, scratch)
            taken = prepared
            with demo.connect(scratch) as conn:
                def more():
                    nonlocal taken
                    later = None
                    while arrivals is not None:
                        try:
                            later = arrivals.get_nowait()
                        except queue.Empty:
                            break
                    if later is None:
                        return None
                    # Brings the rows of the new videos. The cameras finished here are in the folder of the cameras.
                    with closing(sqlite3.connect(Path(database).resolve().as_uri() + "?mode=ro", uri=True)) as own:
                        own.backup(conn)
                    taken = later
                    return later["request"], later["sources"]

                result = demo.analyze(
                    conn,
                    capture_id,
                    request=prepared["request"],
                    sources=prepared["sources"],
                    output=Path(folder) / "analysis",
                    workers=workers,
                    resource_cap=resource_cap,
                    cancelled=cancelled,
                    progress=progress,
                    pause=pause,
                    camera_dir=_camera_dir(Path(folder).parents[1]),
                    more=more,
                    coming=coming,
                )
            receipt = demo.read_json(Path(folder) / "analysis/run.json")
            demo.write_json(
                Path(folder) / "worker-result.json",
                dict(bundle=receipt["bundle"], summary=result, videos=sorted(taken["sources"])),
            )
    except BaseException as error:
        demo.write_json(
            Path(folder) / "worker-error.json",
            dict(error=type(error).__name__, message=str(error), cameras=getattr(error, "errors", {})),
        )
        raise


class Progress:
    """How far a running analysis is, from its progress events."""

    def __init__(self, videos):
        """Start at nothing read.

        Args:
            videos: The ids of the videos it reads; others count from their first event.
        """
        self.expected = 0  # videos of the capture that are read or on their way
        self._read = {v: (0, 0) for v in videos}  # video id -> (passes read, percent of the present one)
        self._passes = dict.fromkeys(videos, DECODE_PASSES)

    def update(self, event):
        """Take in an event.

        Returns:
            ``(step, percent)``: what the analysis does, and while it reads the videos, how much of
            all of them it has read (None otherwise).
        """
        video, stage = event.get("video_id"), event.get("stage")
        if video is not None and video not in self._read:  # it has joined
            self._read[video], self._passes[video] = (0, 0), DECODE_PASSES
        if video in self._read and stage == "clock_validation":
            stage = None  # of one camera, while others may still be read
        elif video in self._read:
            passes, before = self._read[video]
            self._passes[video] = event.get("passes", self._passes[video])
            if stage == "finished":
                passes, before = self._passes[video], 0
            elif event.get("percent") is not None:
                if event["percent"] < before:  # the next pass has begun
                    passes += 1
                before = event["percent"]
            self._read[video] = (passes, before)
        if stage in STEPS:
            return STEPS[stage], None
        done = sum(min(1, (p + q / 100) / self._passes[v]) for v, (p, q) in self._read.items())
        return "reading the videos", int(100 * done / max(1, len(self._read), self.expected))


class WandIngestion:
    """Reuse capture asyncio tasks/to_thread/EventBus; one active capture per daemon."""

    def __init__(
        self,
        database,
        bus,
        *,
        target=None,
        root=None,
        workers=3,
        resource_cap=None,
        runner=None,
        settling_s=0.25,
        on_stored=None,
    ):
        """Set up ingestion for one session; nothing runs before :meth:`start`.

        Args:
            database: The session database the results are published to.
            bus: Event bus the operational state is published on.
            target: The measured target request of the configuration; without one, and without one chosen by a
                person (:class:`TimingTargets`), captures are not analysed.
            root: Folder of the operational sidecars; None for ``<session>.wand-ingestion``.
            workers: Camera workers of one analysis.
            resource_cap: CPU budget of one analysis; None for the machine's.
            runner: Replaces the analysis child process (tests).
            settling_s: How long finalized files must stay unchanged before analysis.
            on_stored: Called with the capture id after a result of the capture is stored in the
                session (the daemon copies it into the capture folder); its failure never
                changes the ingestion outcome.
        """
        self.database = Path(database).resolve()
        self.bus = bus
        self.root = Path(root) if root else default_root(database)
        self.targets = TimingTargets(self.database, target, self.root / "targets")
        self.workers = workers
        self.resource_cap = resource_cap
        self._runner = runner or self._process
        self.settling_s = settling_s
        self._on_stored = on_stored
        self.records = {}
        self._queue = asyncio.Queue()
        self._task = None
        self._closing = False
        self._recording = False
        self._current = None  # captures.id of the one being analysed
        self._cancel = {}
        self._publication = asyncio.Lock()
        self._busy, self._alive = daemon_lock(), _alive_lock(self.root)
        self._whole = None  # the WholeFallback while started
        self._whole_line = (None, None)  # captures.id and line of the camera being read whole

    def view(self):
        return dict(
            target_configured=self.targets.current is not None,
            target=self.targets.view(),
            captures={
                k: dict(r, view=self._timing_view(r)) for k, r in self.records.items()
            },
            simultaneous_captures=1,
            camera_workers=self.workers,
            resource_cap=self.resource_cap,
        )

    def stored_view(self, session, capture):
        """The :func:`timing_view` of a timing made elsewhere; None without one, or when the capture has a record."""
        stored = None if capture in self.records else stored_record(session, capture)
        return stored and timing_view(with_manual(session, stored))

    def _record(self, capture, **values):
        record = self.records.setdefault(capture, dict(capture_id=capture, attempts=0))
        before = record.get("state")
        record.update(values)
        ended = before in ("queued", "running") and record["state"] not in ("queued", "running")
        if ended or record.get("number") is None:
            record["number"], newest = self._numbers(capture)
            if ended:
                record["newest_then"] = newest
        self.root.mkdir(parents=True, exist_ok=True)
        demo.replace_json(state_path(self.root, capture), record)
        self._alive.acquire()  # again with the next state if a reader is just looking whether it is taken
        self._claim()
        self._publish(record)

    def _claim(self):
        """Have the reading of whole videos, in any program of this computer, wait for recording and quick timing."""
        if self._recording or any(r.get("state") in ("queued", "running") for r in self.records.values()):
            for _ in range(5):  # who looks whether it is taken holds it for an instant
                if self._busy.acquire():
                    return
                time.sleep(0.001)
        else:
            self._busy.release()

    def _show_whole(self, capture, line, read):
        """Show how far the whole video of a camera is read, and put its capture together again after it."""
        self._whole_line = (capture, line) if line else (None, None)
        record = self.records.get(capture)
        if record is None:
            return  # not recorded by this daemon
        if read and not self._closing:
            running = record["state"] in ("queued", "running")
            self._record(capture, regroup=True, **(dict(rerun=True) if running else dict(state="queued", attempts=0)))
            if not running:
                self._queue.put_nowait(capture)
        else:
            self._publish(record)

    def _publish(self, record):
        self.bus.publish("wand_analysis", **record, view=self._timing_view(record))

    def _timing_view(self, record):
        waits_for = None
        if self._current == record["capture_id"]:
            waits_for = "checking the files"
        elif self._current is not None:
            waits_for = f"waits for the timing of capture {self.records[self._current].get('number') or self._current}"
        whole = self._whole_line[1] if self._whole_line[0] == record["capture_id"] else None
        if record.get("state") == "stored":
            try:
                with closing(sqlite3.connect(self.database.as_uri() + "?mode=ro", uri=True)) as conn:
                    record = with_manual(conn, record)
            except (sqlite3.Error, ValueError):
                pass  # shown as the analysis left it
        return timing_view(record, self._recording, waits_for, whole)

    def _set_current(self, capture):
        """Note which capture is analysed, and show it on the ones that wait for it."""
        self._current = capture
        for record in self.records.values():
            if record.get("state") == "queued":
                self._publish(record)

    def _numbers(self, capture):
        """The capture's number and the highest one in its session; None for both if they cannot be read."""
        try:
            with closing(sqlite3.connect(self.database.as_uri() + "?mode=ro", uri=True)) as conn:
                row = conn.execute(
                    "SELECT capture_number,(SELECT MAX(capture_number) FROM captures WHERE session_id=c.session_id) "
                    "FROM captures c WHERE id=?", (capture,)).fetchone()
            return row or (None, None)
        except sqlite3.Error:
            return None, None

    def set_recording(self, recording):
        """Hold analyses while a take is recording: none starts, and a running one pauses.

        Recording and the copying of the videos need the computer; an analysis can wait. It continues
        where it was when the take has stopped.
        """
        if recording == self._recording:
            return
        self._recording = recording
        self._claim()
        for record in self.records.values():
            if record.get("state") in ("queued", "running"):
                self._publish(record)

    async def _while_recording(self, cancel):
        """Return when no take is recording; raise if the analysis is cancelled first."""
        while self._recording and not (cancel.is_set() or self._closing):
            await asyncio.sleep(0.05)
        if cancel.is_set() or self._closing:
            raise InterruptedError("Cancelled")

    def _stored(self, capture):
        if self._on_stored is None:
            return
        try:
            self._on_stored(capture)
        except Exception:
            # The session holds the result; publishing it to the folder is a copy of it.
            pass

    def start(self):
        if self._task is not None:
            return
        self._closing = False
        self._share_target()
        if self.root.exists():
            for p in self.root.glob("*.json"):
                try:
                    r = demo.read_json(p)
                    capture = r["capture_id"]
                    self.records[capture] = r
                    if r.get("copying"):  # a copy ends with the daemon; a person asks for the rest
                        self._record(capture, copying=[], stopped=False)
                    # A camera that arrived during an analysis is not in its result.
                    if r["state"] in ("queued", "running") or r.get("rerun"):
                        self._record(
                            capture,
                            state="queued",
                            reason=None,
                            rerun=False,
                            interrupted=r["state"] == "running" or r.get("interrupted", False),
                        )
                        self._queue.put_nowait(capture)
                except (OSError, ValueError, KeyError):
                    continue
        self._task = asyncio.create_task(self._run())
        loop = asyncio.get_running_loop()
        self._whole = WholeFallback(self.database, lambda *shown: loop.call_soon_threadsafe(self._show_whole, *shown))
        self._whole.start()

    def _share_target(self):
        """Keep the daemon's target beside the session, where an analysis made by hand finds it."""
        try:
            keep_daemon_target(self.database, self.targets.current)
        except (OSError, ValueError) as error:  # the captures' own state tells of a bad target
            _log.warning("The timing target is not kept beside the session: %s", error)

    def bind_target(self, capture):
        """Have a capture that has started keep the present target; a failure is no reason not to record."""
        try:
            self.targets.bind(capture)
        except OSError:
            _log.exception("The timing target of capture %s could not be noted", capture)

    def choose_target(self, target_id):
        """Use another target for the captures that start from now on; earlier ones keep theirs.

        Raises:
            KeyError: If there is no such target.
            OSError: If the choice cannot be written down.
        """
        self.targets.bind(*self.records)  # also those recorded before captures were bound at START
        self.targets.choose(target_id)
        self._share_target()
        self.bus.publish("timing_target", target=self.targets.view())

    def enqueue(self, capture, requested, *, missing=None, labels=None, copying=None):
        """Analyse the cameras of a capture whose videos have arrived.

        Cameras that have arrived since join an analysis that is reading videos; after that the capture is
        analysed again. One that is waiting for its turn takes them along.

        Args:
            capture: ``captures.id``.
            requested: Camera instance id -> ``camera_modes.id``, of every camera that recorded it.
            missing: Camera instance id -> why its video did not arrive. Earlier reasons are kept.
            labels: Camera instance id -> label.
            copying: Camera instance ids whose videos are still on their way; None: as before.
        """
        try:
            old = self.records.get(capture, {})
            cameras = dict(
                requested={**old.get("requested", {}), **requested},
                missing={**old.get("missing", {}), **(missing or {})},
                labels={**old.get("labels", {}), **(labels or {})},
                copying=sorted(old.get("copying", []) if copying is None else copying),
            )
            if old.get("stopped"):  # by a person, which holds for the rest of this copy
                self._record(capture, **cameras, stopped=bool(cameras["copying"]))
                return
            if old.get("state") in ("queued", "running"):
                # Its videos may have been looked up already, also before it counts as running.
                self._record(capture, **cameras, rerun=self._current == capture)
                return
            self._record(
                capture,
                **cameras,
                state="queued",
                reason=None,
                attempts=0 if old.get("state") == "stored" else old.get("attempts", 0),
            )
            self._queue.put_nowait(capture)
        except Exception:
            # Optional diagnostics must never change the offload outcome.
            self.records[capture] = dict(
                capture_id=capture,
                state="not_analyzed",
                reason="Wand operational state could not be written",
            )

    def cancel(self, capture):
        if capture not in self.records:
            raise ValueError("No recorded wand ingestion for capture")
        event = self._cancel.get(capture)
        if event is None and self._whole and self._whole.capture_id == capture:
            self._whole.stop()
            return
        self.records[capture]["stopped"] = bool(self.records[capture].get("copying"))
        if event:
            self.records[capture]["rerun"] = False
            event.set()
        else:
            self._record(
                capture, state="not_analyzed", reason="Cancelled before analysis"
            )

    def retry(self, capture):
        """Try again, asked for by a person: the limit of automatic attempts starts anew.

        Raises:
            ValueError: If the capture was never handed over for analysis.
        """
        r = self.records.get(capture)
        if r is None:
            raise ValueError("No recorded wand ingestion for capture")
        if r.get("state") in ("queued", "running"):
            return
        r.update(attempts=0, last_error=None, failed_cameras={}, stopped=False)
        self.enqueue(capture, r.get("requested", {}))

    async def close(self):
        self._closing = True
        for event in self._cancel.values():
            event.set()
        self._queue.put_nowait(None)
        if self._task:
            await self._task
        self._task = None
        if self._whole:
            await asyncio.to_thread(self._whole.close)
        self._whole = None
        self._busy.release()
        self._alive.release()

    async def wait(self):
        await self._queue.join()

    async def _process(self, capture, prepared, folder, cancel, progress):
        context = mp.get_context("spawn")
        event = context.Event()
        pause = context.Event()
        paused = False
        messages = context.Queue(128)
        arrivals = context.Queue()
        given = [dict(prepared)]  # what the analysis was told to do, each time with more cameras
        joining = None  # the task that looks up the cameras that have arrived
        record = self.records[capture]
        process = context.Process(
            target=_child,
            args=(
                self.database,
                capture,
                prepared,
                str(folder),
                self.workers,
                self.resource_cap,
                event,
                messages,
                pause,
                arrivals,
                len(self._coming(capture, prepared)),
            ),
        )
        names = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")
        previous = {name: os.environ.get(name) for name in names}
        try:
            for name in names:
                os.environ[name] = "1"
            process.start()
        finally:
            for name, value in previous.items():
                if value is None:
                    os.environ.pop(name, None)
                else:
                    os.environ[name] = value
        deadline = None
        joinable = True
        try:
            while process.is_alive():
                if self._recording != paused:
                    paused = self._recording
                    (pause.set if paused else pause.clear)()
                if cancel.is_set():
                    event.set()
                    if deadline is None:
                        deadline = time.monotonic() + CANCEL_GRACE_S
                    if time.monotonic() >= deadline:
                        process.terminate()
                        await asyncio.to_thread(process.join, CANCEL_GRACE_S)
                        if process.is_alive():
                            process.kill()
                        break
                for _ in range(128):
                    try:
                        progress(messages.get_nowait())
                    except queue.Empty:
                        break
                if joining is not None and joining.done():
                    task, joining = joining, None
                    if (later := task.result()) is None:
                        record["rerun"] = True  # the next analysis finds out why
                        joinable = False
                    else:
                        if later["sources"].keys() != prepared["sources"].keys():
                            given.append(dict(later))
                            record["attempts"] = 1  # on these videos
                            arrivals.put(dict(request=later["request"], sources=later["sources"]))
                        prepared.update(later)
                        self._record(capture, input_sha256=input_identity(prepared), cameras=prepared["cameras"])
                # After a whole video was read the capture is put together anew, which the next analysis does.
                elif (joining is None and joinable and record.get("rerun") and not record.get("regroup")
                        and not self._recording and not cancel.is_set()):
                    record["rerun"] = False
                    joining = asyncio.create_task(self._join(capture, dict(prepared)))
                await asyncio.sleep(0.05)
            await asyncio.to_thread(process.join)
            if cancel.is_set():
                raise InterruptedError("Cancelled")
            if process.exitcode:
                if len(given) > 1:  # it may have failed before it took the ones that joined
                    record["rerun"] = True
                error = folder / "worker-error.json"
                text = (
                    demo.read_json(error)["message"]
                    if error.exists()
                    else f"Analysis process died ({process.exitcode})"
                )
                kind = demo.read_json(error)["error"] if error.exists() else None
                if kind == "StaleInputs":
                    raise demo.StaleInputs(text)
                if kind == "CamerasFailed":
                    raise demo.CamerasFailed(demo.read_json(error)["cameras"])
                raise RuntimeError(text)
            done = demo.read_json(folder / "worker-result.json")
            if done["videos"] != sorted(prepared["sources"]):  # the last ones came after the reading
                prepared.update(next(g for g in given if sorted(g["sources"]) == done["videos"]))
                record["rerun"] = True
            return done["bundle"]
        finally:
            event.set()
            if joining is not None:
                record["rerun"] = not cancel.is_set()
                await asyncio.gather(joining, return_exceptions=True)
            if process.is_alive():
                await asyncio.to_thread(process.join, 2)
                if process.is_alive():
                    process.terminate()
                    await asyncio.to_thread(process.join)
            messages.close()
            arrivals.cancel_join_thread()
            arrivals.close()

    def _coming(self, capture, prepared):
        """The ids of the cameras whose videos are on their way and not in *prepared*."""
        return set(self.records[capture].get("copying") or ()) - {s["camera_id"] for s in prepared["sources"].values()}

    async def _prepare(self, capture):
        """:func:`prepare` for the videos of a capture that have arrived until now."""
        record = self.records[capture]
        return await asyncio.to_thread(
            prepare, self.database, capture, record["requested"], self.targets.of(capture), self.settling_s,
            missing=record.get("missing"), labels=record.get("labels"), failed=record.get("failed_cameras"))

    async def _join(self, capture, prepared):
        """Look up the videos that have arrived since *prepared* was made.

        Returns:
            What :func:`prepare` returns; None when a running analysis of *prepared* cannot go on with it.
        """
        try:
            later = await self._prepare(capture)
        except (ValueError, OSError, sqlite3.Error):
            return None
        same = all(later["sources"].get(k) == v for k, v in prepared["sources"].items())
        return later if same and later["target_sha256"] == prepared["target_sha256"] else None

    async def _run(self):
        while True:
            capture = await self._queue.get()
            try:
                if capture is None:
                    return
                if self._closing or self.records[capture]["state"] != "queued":
                    continue
                self._set_current(capture)
                await self._one(capture)
                if self.records[capture].get("rerun") and not self._closing:
                    # A camera arrived meanwhile; an unchanged set of videos is recognised and reused.
                    self._record(capture, rerun=False, state="queued", reason=None)
                    self._queue.put_nowait(capture)
            except Exception as error:
                try:
                    self._record(capture, state="not_analyzed", reason=str(error))
                except (OSError, ValueError):
                    self.records[capture].update(
                        state="not_analyzed",
                        reason="Operational state unavailable: " + str(error),
                    )
            finally:
                self._set_current(None)
                self._queue.task_done()

    async def _admit(self, capture, prepared, bundle, folder, cancel):
        values, _, _ = await asyncio.to_thread(demo.read_wand_bundle, bundle)
        if not demo.covers(prepared["request"], prepared["sources"], values):
            raise demo.StaleInputs(
                "Worker result differs from finalized target/source request"
            )
        current = await asyncio.to_thread(
            prepare,
            self.database,
            capture,
            self.records[capture]["requested"],
            self.targets.of(capture),
            self.settling_s,
            only={v["camera_id"] for v in prepared["sources"].values()},
        )
        if input_identity(current) != input_identity(prepared):
            raise demo.StaleInputs("Finalized inputs changed during analysis")
        if cancel.is_set() or self._closing:
            raise InterruptedError("Cancelled")
        async with self._publication:

            def publish(name):
                def guard(conn):
                    conn.row_factory = sqlite3.Row
                    current = [
                        dict(r)
                        for r in conn.execute(
                            "SELECT * FROM capture_videos WHERE shot_id=? ORDER BY camera_instance_id,id",
                            (capture,),
                        )
                        if r["id"] in prepared["sources"]
                    ]
                    if (
                        current != prepared["registration"]
                        or _bindings(
                            conn,
                            capture,
                            prepared["sources"],
                            verify_sources=False,
                        )
                        != prepared["bindings"]
                        or _hash(self.targets.of(capture)) != prepared["target_sha256"]
                    ):
                        raise demo.StaleInputs(
                            "Finalized registration/target changed before publication"
                        )

                with demo.connect(self.database) as conn:
                    result = demo.analyze(
                        conn,
                        capture,
                        output=folder / name,
                        bundle=bundle,
                        cancelled=cancel.is_set,
                        input_guard=guard,
                    )
                    # Stored and committed by now: a refused selection leaves the result as it is.
                    key = result["sync_config_id"]
                    try:
                        select_ready_timing(
                            conn, capture, key, wand_qualification(conn, key).bundle,
                            selected_by="daemon",
                        )
                    except (ValueError, OSError, sqlite3.Error) as error:
                        result["selection_error"] = str(error)
                    result["selected_sync_config_id"] = selected_wand_config_id(conn, capture)
                    return result

            # A video registered between the first read and the first write refuses the write at once.
            for name in ("published", "publish-2", "publish-3"):
                try:
                    return await asyncio.to_thread(publish, name)
                except sqlite3.OperationalError as error:
                    if name == "publish-3" or "locked" not in str(error):
                        raise

    def _recover_committed(self, capture, prepared):
        # Only a validated row in the actual session is a commit receipt. A
        # completed child bundle or child scratch row alone never grants reuse.
        with closing(
            sqlite3.connect(self.database.resolve().as_uri() + "?mode=ro", uri=True)
        ) as conn:
            for key, raw in conn.execute(
                "SELECT sync_config_id,manifest_json FROM sync_wand_analyses WHERE json_extract(manifest_json,'$.capture_id')=?",
                (capture,),
            ):
                manifest = json.loads(raw)
                record = manifest.get("offline_admission")
                if not record or record.get("failed"):
                    continue
                path = Path(record["bundle"])
                if not path.resolve().is_relative_to(self.root.resolve()):
                    continue
                try:
                    values, _, _ = demo.read_wand_bundle(path)
                    timed = {s["camera_id"] for s in values["sources"].values()} | set(record.get("left_out", {}))
                    if (
                        demo.covers(prepared["request"], prepared["sources"], values)
                        and timed == {s["camera_id"] for s in prepared["sources"].values()}
                    ):
                        load_wand_analysis(conn, key)
                        return dict(
                            input_sha256=input_identity(prepared), bundle=str(path)
                        )
                except (ValueError, OSError):
                    continue
        return None

    def _finish(self, capture, prepared, result, started, **values):
        """Record a stored result, naming the cameras that are not in it."""
        left_out = result.get("left_out", {})
        failed = result.get("failed", ())
        cameras = [c if c["reason"] or c["camera_id"] not in left_out else dict(
            c, reason=left_out[c["camera_id"]], code="failed" if c["camera_id"] in failed else "left_out")
            for c in prepared["cameras"]]
        self._note_failures(capture, prepared, {c: left_out[c] for c in failed})
        self._record(
            capture,
            state="stored",
            reason=None,
            cameras=cameras,
            config_id=result["sync_config_id"],
            outcome=result["qualification"]["status"],
            summary=result,
            wall_s=time.monotonic() - started,
            **values,
        )
        self._stored(capture)

    def _note_failures(self, capture, prepared, reasons):
        """Remember the cameras that failed twice: they wait for a retry by hand or another video."""
        shas = {s["camera_id"]: s["sha256"] for s in prepared["sources"].values()}
        self.records[capture]["failed_cameras"] = self.records[capture].get("failed_cameras", {}) | {
            c: dict(sha256=shas[c], reason=reason) for c, reason in reasons.items()}

    async def _keep_finished(self, capture, prepared):
        """Store the cameras that a stopped or failed analysis finished, so that they move with the capture."""

        def keep():
            with demo.connect(self.database) as conn:
                for video, source in prepared["sources"].items():
                    digest = camera_input(prepared["request"], source, video)
                    for bundle in _camera_dir(self.root).glob(f"{digest[:16]}-*/validated"):
                        register(conn, capture, bundle)

        try:
            async with self._publication:
                await asyncio.to_thread(keep)
        except (ValueError, OSError, sqlite3.Error):
            return  # they are found in the folder by the next analysis
        self._stored(capture)

    async def _one(self, capture):
        cancel = threading.Event()
        self._cancel[capture] = cancel
        record = self.records[capture]
        started = time.monotonic()
        try:
            await self._while_recording(cancel)
            await asyncio.to_thread(self._share_target)
            record["rerun"] = False  # the cameras that have arrived until now are found here
            prepared = await self._prepare(capture)
            identity = input_identity(prepared)
            if identity != record.get("input_sha256"):
                record.update(attempts=0, last_error=None)
            self._record(capture, input_sha256=identity, cameras=prepared["cameras"], waiting=False, code=None)
            # After a whole video was read, the same inputs give another result.
            regroup = record.pop("regroup", False)
            prior = None if regroup else record.get("last_success")
            if not regroup and (not prior or prior["input_sha256"] != identity):
                prior = await asyncio.to_thread(
                    self._recover_committed, capture, prepared
                )
                if prior:
                    self._record(capture, last_success=prior)
            if prior and prior["input_sha256"] == identity:
                folder = run_folder(self.root, capture, identity) / "reuse"
                folder.mkdir(parents=True, exist_ok=True)
                result = await self._admit(
                    capture, prepared, prior["bundle"], folder, cancel
                )
                self._finish(capture, prepared, result, started)
                return
            try:
                await asyncio.to_thread(demo._decoder_required)
            except RuntimeError as error:
                raise NotAnalyzed(str(error), code="no_decoder") from error
            while record["attempts"] < MAX_ATTEMPTS:
                await self._while_recording(cancel)
                attempt = record["attempts"] + 1
                # A killed attempt never supplies a trusted completion receipt: its folder is not used.
                number = attempt
                while (folder := run_folder(self.root, capture, identity) / f"attempt-{number}").exists():
                    number += 1
                folder.mkdir(parents=True)
                self._record(capture, state="running", attempts=attempt, reason=None, interrupted=False,
                             percent=None, step=None)
                last = [0.0]
                read = Progress(prepared["sources"])

                def progress(event):
                    read.expected = len(prepared["sources"]) + len(self._coming(capture, prepared))
                    step, percent = read.update(event)
                    if time.monotonic() - last[0] >= 0.5:
                        last[0] = time.monotonic()
                        self._record(capture, progress=event, step=step, percent=percent)

                try:
                    bundle = await self._runner(
                        capture, prepared, folder, cancel, progress
                    )
                    await self._while_recording(cancel)
                    result = await self._admit(
                        capture, prepared, bundle, folder, cancel
                    )
                    self._finish(capture, prepared, result, started, last_success=None if result.get("failed")
                                 else dict(input_sha256=input_identity(prepared), bundle=str(bundle)))
                    return
                except demo.CamerasFailed as error:
                    self._note_failures(capture, prepared, {c: f"its timing failed: {e}" for c, e in error.errors.items()})
                    raise NotAnalyzed(f"the analysis failed: {error}", prepared["cameras"], code="failed") from error
                except (demo.StaleInputs, InterruptedError):
                    if not self._closing:
                        await self._keep_finished(capture, prepared)
                    raise
                except Exception as error:
                    await self._keep_finished(capture, prepared)
                    self._record(capture, reason=str(error), last_error=str(error))
            self._record(
                capture,
                state="not_analyzed",
                code="failed",
                reason=(f"the analysis failed {record['attempts']} times: {record['last_error']}"
                        if record.get("last_error")
                        else f"the analysis was interrupted {record['attempts']} times"),
                wall_s=time.monotonic() - started,
            )
        except demo.StaleInputs as error:
            self._record(capture, state="stale", reason=str(error))
        except NotAnalyzed as error:
            self._record(capture, state="not_analyzed", reason=str(error), waiting=error.waiting, code=error.code,
                         cameras=error.cameras or record.get("cameras"))
        except InterruptedError as error:
            if self._closing:
                # The daemon is stopping, which is no failed attempt: the next start goes on.
                self._record(capture, state="queued", reason=None, interrupted=record["state"] == "running",
                             attempts=max(0, record["attempts"] - (record["state"] == "running")))
            else:
                self._record(capture, state="not_analyzed", reason=str(error))
        except (OSError, ValueError) as error:
            self._record(capture, state="not_analyzed", reason=str(error))
        finally:
            self._cancel.pop(capture, None)
