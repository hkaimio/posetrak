# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Bounded wand admission after finalized capture offload.

Operational state is a sidecar, not a timing map or selection authority. Only
this daemon's parent publishes to the session; analysis children use scratch DBs.
A stored result that is ready becomes the selected timing of a capture that has none.
"""

import asyncio
from contextlib import closing, contextmanager
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import queue
import sqlite3
import time
import threading

from posetrak.analysis import wand_demonstrator as demo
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

MAX_ATTEMPTS = 2
CANCEL_GRACE_S = 2.0
#: Characters the longest path of an analysis may add below the root folder. Windows refuses a path
#: over 259 characters; with the default root a session path of 130 characters still fits.
WORK_PATH_BUDGET = 110


def default_root(database):
    return Path(str(Path(database).resolve()) + ".wand-ingestion")


def state_path(root, capture_id):
    return Path(root) / (hashlib.sha256(capture_id.encode()).hexdigest() + ".json")


def run_folder(root, capture_id, identity):
    """The folder of a capture's attempts on one set of inputs; its name counts in ``WORK_PATH_BUDGET``."""
    return Path(root) / f"{hashlib.sha256(capture_id.encode()).hexdigest()[:12]}-{identity[:12]}"


def read_state(database, capture_id, root=None):
    path = state_path(root or default_root(database), capture_id)
    if not path.exists():
        return dict(
            capture_id=capture_id,
            state="not_analyzed",
            reason="No ingestion analysis recorded",
        )
    return demo.read_json(path)


class NotAnalyzed(ValueError):
    pass


def _missing_lens_text(conn, capture_id):
    """Why a capture whose videos lack a lens calibration is not analysed, and the commands that fix it."""
    number = conn.execute("SELECT capture_number FROM captures WHERE id=?", (capture_id,)).fetchone()[0]
    cameras = [r[0] for r in conn.execute(
        "SELECT COALESCE(NULLIF(i.label,''),i.id) FROM capture_videos v "
        "JOIN camera_instances i ON i.id=v.camera_instance_id "
        "WHERE v.shot_id=? AND v.intrinsics_calibration_id IS NULL ORDER BY 1", (capture_id,))]
    if not cameras:
        return "Mode or intrinsics are missing from the session"
    return (f"No lens calibration for {', '.join(cameras)}: their camera mode has no default lens. For this "
            f"capture: posetrak --session DB capture set-intrinsics {number} CAMERA CALIBRATION, then retry; "
            "for coming ones: posetrak calib default CALIBRATION")


def prepare(database, capture_id, requested, target_path, settling_s=0.25):
    """Read only; bind complete registered sources and reject unstable files."""
    if target_path is None or not Path(target_path).is_file():
        raise NotAnalyzed("Measured target request is missing (daemon.wand_request)")
    template = demo.read_json(target_path)
    target = template.get("target", {})
    if (
        not target.get("provenance")
        or not target.get("markers")
        or not target.get("banks")
    ):
        raise NotAnalyzed("Measured target geometry/provenance is missing")
    if len(requested) < 3:
        raise NotAnalyzed("At least three requested cameras required")
    with closing(
        sqlite3.connect(Path(database).resolve().as_uri() + "?mode=ro", uri=True)
    ) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            "SELECT * FROM capture_videos WHERE shot_id=? ORDER BY camera_instance_id,id",
            (capture_id,),
        ).fetchall()
        if len(rows) != len(requested) or {
            r["camera_instance_id"] for r in rows
        } != set(requested):
            raise NotAnalyzed(
                "Complete one-chapter-per-requested-camera sources required"
            )
        models = {
            r[0]
            for r in conn.execute(
                "SELECT DISTINCT c.camera_model_id FROM capture_videos v JOIN camera_instances c ON c.id=v.camera_instance_id WHERE v.shot_id=?",
                (capture_id,),
            )
        }
        if len(models) != 1 or len({r["camera_mode_id"] for r in rows}) != 1:
            raise NotAnalyzed(
                "Heterogeneous cameras/modes are not released for ingestion wand analysis"
            )
        stats = {}
        videos = list_wand_videos(conn, capture_id)
        for r, video in zip(rows, videos):
            cam = r["camera_instance_id"]
            if r["camera_mode_id"] != requested[cam] or r["verify_status"] != "ok":
                raise demo.StaleInputs("Unverified or changed capture mode: " + cam)
            if not r["sha256"] or not r["collected_at"] or not r["source_path"]:
                raise NotAnalyzed(
                    "Sources are not finalized with collection provenance and hash"
                )
            path = Path(r["file_path"])
            if not path.is_absolute():
                raise NotAnalyzed("Finalized media path must be absolute")
            if not path.is_file():
                raise demo.StaleInputs("Missing finalized source: " + str(path))
            s = path.stat()
            stats[str(path)] = [s.st_size, s.st_mtime_ns, s.st_ino]
            if video.camera_model is None:
                raise NotAnalyzed(_missing_lens_text(conn, capture_id))
            if demo.is_static(target) and video.readout is None:
                raise NotAnalyzed(demo.no_readout_text(video))
        request, sources = demo.capture_inputs(
            capture_id, videos, target, template.get("options", {})
        )
        try:
            bindings = _bindings(conn, capture_id, sources)
        except (ValueError, OSError) as error:
            raise demo.StaleInputs(str(error)) from error
        registration = [dict(r) for r in rows]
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
    )


@contextmanager
def _analysis_lease(path, cancelled):
    """OS-released lease also bounds overlap with an orphan after daemon death."""
    with Path(path).open("a+b") as lock:
        if lock.tell() == 0:
            lock.write(b"0")
            lock.flush()
        acquired = False
        while not acquired:
            if cancelled():
                raise InterruptedError("Cancelled while waiting for analysis lease")
            lock.seek(0)
            try:
                if os.name == "nt":
                    import msvcrt

                    msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl

                    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                acquired = True
            except OSError:
                time.sleep(0.05)
        try:
            yield
        finally:
            lock.seek(0)
            if os.name == "nt":
                msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(lock.fileno(), fcntl.LOCK_UN)


def _child(
    database, capture_id, prepared, folder, workers, resource_cap, cancel, messages
):
    parent = mp.parent_process()

    def cancelled():
        return cancel.is_set() or (parent is not None and not parent.is_alive())

    def progress(event):
        try:
            messages.put_nowait(event)
        except queue.Full:
            pass

    try:
        with _analysis_lease(Path(folder).parents[1] / ".analysis.lock", cancelled):
            scratch = Path(folder) / "session.db"
            demo.copy_session(database, scratch)
            with demo.connect(scratch) as conn:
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
                )
            receipt = demo.read_json(Path(folder) / "analysis/run.json")
            demo.write_json(
                Path(folder) / "worker-result.json",
                dict(bundle=receipt["bundle"], summary=result),
            )
    except BaseException as error:
        demo.write_json(
            Path(folder) / "worker-error.json",
            dict(error=type(error).__name__, message=str(error)),
        )
        raise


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
            target: The measured target request; None leaves captures not analysed.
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
        self.target = Path(target) if target else None
        self.root = Path(root) if root else default_root(database)
        self.workers = workers
        self.resource_cap = resource_cap
        self._runner = runner or self._process
        self.settling_s = settling_s
        self._on_stored = on_stored
        self.records = {}
        self._queue = asyncio.Queue()
        self._task = None
        self._closing = False
        self._cancel = {}
        self._publication = asyncio.Lock()

    def view(self):
        return dict(
            target_configured=self.target is not None,
            captures=self.records,
            simultaneous_captures=1,
            camera_workers=self.workers,
            resource_cap=self.resource_cap,
        )

    def _record(self, capture, **values):
        record = self.records.setdefault(capture, dict(capture_id=capture, attempts=0))
        record.update(values)
        self.root.mkdir(parents=True, exist_ok=True)
        path = state_path(self.root, capture)
        temporary = path.with_suffix(".tmp")
        demo.write_json(temporary, record)
        temporary.replace(path)
        self.bus.publish("wand_analysis", **record)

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
        if self.root.exists():
            for p in self.root.glob("*.json"):
                try:
                    r = demo.read_json(p)
                    capture = r["capture_id"]
                    self.records[capture] = r
                    if r["state"] in ("queued", "running"):
                        self._record(
                            capture,
                            state="queued",
                            reason="Interrupted daemon; bounded restart",
                        )
                        self._queue.put_nowait(capture)
                except (OSError, ValueError, KeyError):
                    continue
        self._task = asyncio.create_task(self._run())

    def enqueue(self, capture, requested, *, finalized=True):
        try:
            old = self.records.get(capture, {})
            if old.get("state") in ("queued", "running"):
                return
            self._record(
                capture,
                requested=dict(requested),
                state="queued" if finalized else "not_analyzed",
                reason=None
                if finalized
                else "Not all requested cameras finalized successfully",
                attempts=0 if old.get("state") == "stored" else old.get("attempts", 0),
            )
            if finalized:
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
        if event:
            event.set()
        else:
            self._record(
                capture, state="not_analyzed", reason="Cancelled before analysis"
            )

    def retry(self, capture):
        r = self.records.get(capture)
        if r is None:
            raise ValueError("No recorded wand ingestion for capture")
        if r.get("state") in ("queued", "running"):
            return
        self.enqueue(capture, r["requested"])

    async def close(self):
        self._closing = True
        for event in self._cancel.values():
            event.set()
        self._queue.put_nowait(None)
        if self._task:
            await self._task
        self._task = None

    async def wait(self):
        await self._queue.join()

    async def _process(self, capture, prepared, folder, cancel, progress):
        context = mp.get_context("spawn")
        event = context.Event()
        messages = context.Queue(128)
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
        try:
            while process.is_alive():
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
                await asyncio.sleep(0.05)
            await asyncio.to_thread(process.join)
            if cancel.is_set():
                raise InterruptedError("Cancelled")
            if process.exitcode:
                error = folder / "worker-error.json"
                text = (
                    demo.read_json(error)["message"]
                    if error.exists()
                    else f"Analysis process died ({process.exitcode})"
                )
                if error.exists() and demo.read_json(error)["error"] == "StaleInputs":
                    raise demo.StaleInputs(text)
                raise RuntimeError(text)
            return demo.read_json(folder / "worker-result.json")["bundle"]
        finally:
            event.set()
            if process.is_alive():
                await asyncio.to_thread(process.join, 2)
                if process.is_alive():
                    process.terminate()
                    await asyncio.to_thread(process.join)
            messages.close()

    async def _run(self):
        while True:
            capture = await self._queue.get()
            try:
                if capture is None:
                    return
                if self._closing or self.records[capture]["state"] != "queued":
                    continue
                await self._one(capture)
            except Exception as error:
                try:
                    self._record(capture, state="not_analyzed", reason=str(error))
                except (OSError, ValueError):
                    self.records[capture].update(
                        state="not_analyzed",
                        reason="Operational state unavailable: " + str(error),
                    )
            finally:
                self._queue.task_done()

    async def _admit(self, capture, prepared, bundle, folder, cancel):
        values, _, _ = await asyncio.to_thread(demo.read_wand_bundle, bundle)
        if (
            values["request"] != prepared["request"]
            or values["sources"] != prepared["sources"]
        ):
            raise demo.StaleInputs(
                "Worker result differs from finalized target/source request"
            )
        current = await asyncio.to_thread(
            prepare,
            self.database,
            capture,
            self.records[capture]["requested"],
            self.target,
            self.settling_s,
        )
        if fingerprint(current) != fingerprint(prepared):
            raise demo.StaleInputs("Finalized inputs changed during analysis")
        if cancel.is_set() or self._closing:
            raise InterruptedError("Cancelled")
        async with self._publication:

            def publish():
                def guard(conn):
                    conn.row_factory = sqlite3.Row
                    current = [
                        dict(r)
                        for r in conn.execute(
                            "SELECT * FROM capture_videos WHERE shot_id=? ORDER BY camera_instance_id,id",
                            (capture,),
                        )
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
                        or _hash(self.target) != prepared["target_sha256"]
                    ):
                        raise demo.StaleInputs(
                            "Finalized registration/target changed before publication"
                        )

                with demo.connect(self.database, allow_live=True) as conn:
                    result = demo.analyze(
                        conn,
                        capture,
                        output=folder / "published",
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

            result = await asyncio.to_thread(publish)
        return result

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
                if not record:
                    continue
                path = Path(record["bundle"])
                if not path.resolve().is_relative_to(self.root.resolve()):
                    continue
                try:
                    values, _, _ = demo.read_wand_bundle(path)
                    if (
                        values["request"] == prepared["request"]
                        and values["sources"] == prepared["sources"]
                    ):
                        load_wand_analysis(conn, key)
                        return dict(
                            input_sha256=fingerprint(prepared), bundle=str(path)
                        )
                except (ValueError, OSError):
                    continue
        return None

    async def _one(self, capture):
        cancel = threading.Event()
        self._cancel[capture] = cancel
        record = self.records[capture]
        started = time.monotonic()
        try:
            prepared = await asyncio.to_thread(
                prepare,
                self.database,
                capture,
                record["requested"],
                self.target,
                self.settling_s,
            )
            identity = fingerprint(prepared)
            if identity != record.get("input_sha256"):
                record["attempts"] = 0
            self._record(capture, input_sha256=identity)
            prior = record.get("last_success")
            if not prior or prior["input_sha256"] != identity:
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
                self._record(
                    capture,
                    state="stored",
                    reason=None,
                    config_id=result["sync_config_id"],
                    outcome=result["qualification"]["status"],
                    summary=result,
                    wall_s=time.monotonic() - started,
                )
                self._stored(capture)
                return
            try:
                await asyncio.to_thread(demo._decoder_required)
            except RuntimeError as error:
                raise NotAnalyzed(str(error)) from error
            while record["attempts"] < MAX_ATTEMPTS:
                if cancel.is_set() or self._closing:
                    raise InterruptedError("Cancelled")
                attempt = record["attempts"] + 1
                folder = run_folder(self.root, capture, identity) / f"attempt-{attempt}"
                if folder.exists():
                    # A killed attempt never supplies a trusted completion receipt.
                    record["attempts"] = attempt
                    continue
                folder.mkdir(parents=True)
                self._record(capture, state="running", attempts=attempt, reason=None)
                last = [0.0]

                def progress(event):
                    if time.monotonic() - last[0] >= 0.5:
                        last[0] = time.monotonic()
                        self._record(capture, progress=event)

                try:
                    bundle = await self._runner(
                        capture, prepared, folder, cancel, progress
                    )
                    result = await self._admit(
                        capture, prepared, bundle, folder, cancel
                    )
                    self._record(
                        capture,
                        state="stored",
                        reason=None,
                        config_id=result["sync_config_id"],
                        outcome=result["qualification"]["status"],
                        wall_s=time.monotonic() - started,
                        summary=result,
                        last_success=dict(input_sha256=identity, bundle=str(bundle)),
                    )
                    self._stored(capture)
                    return
                except (demo.StaleInputs, InterruptedError):
                    raise
                except Exception as error:
                    self._record(capture, reason=str(error), last_error=str(error))
            self._record(
                capture,
                state="not_analyzed",
                reason="Retry bound exhausted",
                wall_s=time.monotonic() - started,
            )
        except demo.StaleInputs as error:
            self._record(capture, state="stale", reason=str(error))
        except (NotAnalyzed, InterruptedError, OSError, ValueError) as error:
            self._record(capture, state="not_analyzed", reason=str(error))
        finally:
            self._cancel.pop(capture, None)
