# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Fake finalized ingestion exercises real qualification/storage without cameras."""

import asyncio
from contextlib import closing
from copy import deepcopy
import gc
import json
from pathlib import Path
import sqlite3
import threading
import time
import pytest
from click.testing import CliRunner
from pipeline.capture import wand_ingestion as hook
from pipeline.capture.events import EventBus
from posetrak.cli.main import main
from posetrak.db.db import create_session
from posetrak.db.wand_analysis import selected_wand_config_id, select_wand_candidate
from posetrak.sync.from_analysis import fingerprint
from posetrak.sync.from_wand_analysis import compile_wand_candidate, camera_model
from posetrak.sync.wand_clock_validation import binding
from .wand_fixture import decoder, make_interval_bundle
from .test_wand_analysis import seed, write_bundle


@pytest.fixture
def rig(tmp_path, monkeypatch):
    media = tmp_path / "media"
    media.mkdir()
    c, q, r, a = make_interval_bundle(media)
    db = tmp_path / "session.db"
    conn = create_session(db)
    seed(conn, c, q, r, a)
    conn.execute(
        "UPDATE capture_videos SET verify_status='ok',collected_at='fixture',source_path='camera-file'"
    )
    conn.commit()
    conn.close()
    target = tmp_path / "request.json"
    target.write_text(json.dumps(q))
    monkeypatch.setattr(hook.demo, "_decoder_required", lambda: None)
    requested = {s["camera_id"]: s["mode_id"] for s in a["sources"].values()}

    def bundle(prepared, folder, capture="capture"):
        result = deepcopy(r)
        args = deepcopy(a)
        request = prepared["request"]
        result["request_sha256"] = fingerprint(request)
        result["emission_group_id"] = request["emission_group_id"]
        # A decoder reports the options it ran with.
        result["options"].update(request["options"])
        wanted = {rv["video_id"]: rv for rv in request["videos"]}
        proof = args["clock_validation"]["manifest"]
        for document in (result, proof["refit_result"]):
            document["videos"] = [
                dict(v, camera_model=camera_model(wanted[v["video_id"]]["camera_model"]))
                for v in document["videos"] if v["video_id"] in wanted]
        for table in (args["indexes"], args["evidence"], args["clock_validation"]["evidence"], proof["domains"]):
            for video_id in table.keys() - wanted.keys():
                del table[video_id]
        args["sources"] = prepared["sources"]
        candidate = compile_wand_candidate(
            request,
            result,
            sources=args["sources"],
            indexes=args["indexes"],
            evidence=args["evidence"],
            capture_id=capture,
        )
        proof["binding"] = binding(
            candidate,
            request,
            result,
            sources=args["sources"],
            indexes=args["indexes"],
            evidence=args["evidence"],
        )
        proof["refit_result"]["request_sha256"] = result["request_sha256"]
        proof["refit_result"]["emission_group_id"] = result["emission_group_id"]
        proof["refit_result"]["options"].update(request["options"])
        output = folder / "bundle"
        write_bundle(output, candidate, request, result, args)
        return output

    return db, target, requested, bundle


def run(awaitable):
    return asyncio.run(awaitable)


def test_a_partial_result_is_stored_unselected_and_idempotent(rig, tmp_path):
    db, target, requested, bundle = rig

    async def go():
        async def worker(c, p, f, cancel, progress):
            return bundle(p, f, c)

        job = hook.WandIngestion(
            db, EventBus(), target=target, runner=worker, settling_s=0
        )
        job.start()
        job.enqueue("capture", requested)
        await job.wait()
        assert job.records["capture"]["state"] == "stored", job.records
        first = job.records["capture"]["config_id"]
        with sqlite3.connect(db) as conn:
            assert selected_wand_config_id(conn, "capture") is None
            select_wand_candidate(
                conn,
                "capture",
                first,
                job.records["capture"]["last_success"]["bundle"],
                accept_unknown_uncertainty=True,
                accept_excluded_intervals=True,
            )
        for _ in range(3):
            job.enqueue("capture", requested)
            await job.wait()
            assert job.records["capture"]["config_id"] == first
        with sqlite3.connect(db) as conn:
            assert selected_wand_config_id(conn, "capture") == first
            assert (
                conn.execute("SELECT count(*) FROM sync_wand_analyses").fetchone()[0]
                == 1
            )
        await job.close()

    run(go())
    response = CliRunner().invoke(
        main,
        ["--json", "--session", str(db), "sync", "show", "--capture", "capture"],
    )
    assert response.exit_code == 0, response.output
    assert json.loads(response.output)["state"] == "stored"


@pytest.mark.parametrize(
    "case",
    [
        "target",
        "decoder",
        "missing",
        "growing",
        "mode",
        "few",
        "static",
        "lens",
    ],
)
def test_not_analyzed_inputs_do_not_publish(rig, tmp_path, monkeypatch, case):
    db, target, requested, bundle = rig
    if case == "target":
        target = None
    if case == "decoder":

        def absent():
            raise RuntimeError("Install the optional sync-device decoder")

        monkeypatch.setattr(hook.demo, "_decoder_required", absent)
    if case == "lens":
        with sqlite3.connect(db) as conn:
            conn.execute("UPDATE capture_videos SET intrinsics_calibration_id=NULL")
    if case == "few":  # they are on their way
        with sqlite3.connect(db) as conn:
            conn.execute("DELETE FROM capture_videos")
    if case == "static":  # a static target, and the mode has no readout
        document = json.loads(target.read_text())
        document["target"]["static"] = True
        target.write_text(json.dumps(document))
    if case in ("missing", "mode"):
        with sqlite3.connect(db) as conn:
            if case == "missing":
                for path, in conn.execute("SELECT file_path FROM capture_videos"):
                    Path(path).unlink()
            if case == "mode":
                conn.execute("UPDATE capture_videos SET verify_status='mode_mismatch'")
    if case == "growing":

        def grow(seconds):
            with sqlite3.connect(db) as conn:
                path = Path(
                    conn.execute(
                        "SELECT file_path FROM capture_videos LIMIT 1"
                    ).fetchone()[0]
                )
            path.write_bytes(path.read_bytes() + b"growing")

        monkeypatch.setattr(hook.time, "sleep", grow)

    async def go():
        calls = []

        async def worker(*args):
            calls.append(1)
            raise AssertionError("must not run")

        job = hook.WandIngestion(
            db, EventBus(), target=target, runner=worker, settling_s=0
        )
        job.start()
        job.enqueue("capture", requested)
        await job.wait()
        assert job.records["capture"]["state"] in ("not_analyzed", "stale")
        assert not calls
        view = job.view()["captures"]["capture"]["view"]
        assert view["can_retry"] and view["attention"] and view["reason"]
        assert view["word"] == ("Waiting for videos" if case == "few" else "Not timed")
        assert (view["advice"] or "none").split(":")[0].split(" for ")[0] == {
            "few": "none", "target": "Choose the beacon or wand in the Settings of the "
            "capture page on the phone, then press Retry. If none is listed there, survey the beacon on the computer first.", "lens": "Choose a lens calibration",
            "static": "Store the readout of the camera mode of camera0, camera1, camera2 on the computer (posetrak "
                      "sync readout set), then press Retry.",
            "decoder": "Install the timing decoder (sync-device) on the computer, then press Retry.",
        }.get(case, "Press Retry. If that does not help, posetrak sync show on the computer says why.")
        if case in ("few", "missing", "mode", "lens"):
            assert view["reason"].startswith("0 of 3 cameras can be timed")
            assert all(c["reason"] for c in view["cameras"])
        if case == "static":
            assert "has no readout" in job.records["capture"]["reason"]
        if case == "lens":
            reason = job.records["capture"]["reason"]
            assert "camera0, camera1, camera2: no lens calibration" in reason
            assert "capture set-intrinsics 1 CAMERA CALIBRATION" in reason
            assert "calib default CALIBRATION" in reason
        await job.close()

    run(go())
    with sqlite3.connect(db) as conn:
        assert (
            conn.execute("SELECT count(*) FROM sync_wand_analyses").fetchone()[0] == 0
        )


def test_automatic_attempts_are_bounded_and_a_retry_by_hand_tries_again(rig):
    db, target, requested, bundle = rig
    calls = []

    async def go():
        async def fail(*args):
            calls.append(1)
            raise RuntimeError("one camera failed")

        job = hook.WandIngestion(
            db, EventBus(), target=target, runner=fail, settling_s=0
        )
        job.start()
        job.enqueue("capture", requested)
        await job.wait()
        assert len(calls) == 2
        await job.close()
        job = hook.WandIngestion(
            db, EventBus(), target=target, runner=fail, settling_s=0
        )
        job.start()
        job.enqueue("capture", requested)  # automatic: the bound outlives a restart
        await job.wait()
        assert len(calls) == 2
        assert "failed 2 times: one camera failed" in job.records["capture"]["reason"]
        # Another camera's missing video is not what is wrong.
        job.records["capture"]["cameras"].append(
            dict(camera_id="late", camera="late", video=False, reason="copying failed", code="no_video"))
        view = _view(job)
        assert (view["word"], view["advice"]) == ("Failed", "Press Retry to time the cameras again.")
        job.retry("capture")
        await job.wait()
        assert len(calls) == 4
        await job.close()

    run(go())


def test_cancel_and_mode_change_during_analysis(rig):
    db, target, requested, bundle = rig

    async def go(change):
        async def worker(c, p, f, cancel, progress):
            output = bundle(p, f, c)
            if change:
                with sqlite3.connect(db) as conn:
                    conn.execute(
                        "UPDATE capture_videos SET verify_status='mode_mismatch'"
                    )
            else:
                job.cancel(c)
            return output

        job = hook.WandIngestion(
            db, EventBus(), target=target, runner=worker, settling_s=0
        )
        job.start()
        job.enqueue("capture", requested)
        await job.wait()
        assert job.records["capture"]["state"] == (
            "stale" if change else "not_analyzed"
        ), job.records
        await job.close()

    run(go(False))
    run(go(True))
    with sqlite3.connect(db) as conn:
        assert (
            conn.execute("SELECT count(*) FROM sync_wand_analyses").fetchone()[0] == 0
        )


def test_interrupted_attempt_is_not_published_on_restart(rig):
    db, target, requested, bundle = rig
    calls = []

    async def go():
        # An interrupted attempt has diagnostics but no trusted parent admission.
        prepared = hook.prepare(db, "capture", requested, target, 0)
        identity = hook.input_identity(prepared)
        job = hook.WandIngestion(db, EventBus(), target=target, settling_s=0)
        job._record(
            "capture",
            state="running",
            requested=requested,
            input_sha256=identity,
            attempts=1,
        )
        folder = (
            job.root
            / hook.run_folder(job.root, "capture", identity).name
            / "attempt-1"
        )
        folder.mkdir(parents=True)
        bundle(prepared, folder)

        async def recover(c, p, f, cancel, progress):
            calls.append(f.name)
            return bundle(p, f, c)

        job._runner = recover
        job.start()
        await job.wait()
        assert calls == ["attempt-2"]
        assert job.records["capture"]["state"] == "stored", job.records
        await job.close()

    run(go())


def test_simultaneous_captures_are_serial_and_loop_stays_responsive(rig, monkeypatch):
    db, target, requested, bundle = rig
    original = hook.prepare
    active = 0
    peak = 0
    calls = []
    ticks = []

    # Three finalized groups exercise the scheduler; intentionally failing workers
    # avoid inventing additional timing maps solely for this concurrency test.
    def prepared(database, capture, *args, **kwargs):
        return original(database, "capture", *args, **kwargs)

    monkeypatch.setattr(hook, "prepare", prepared)

    async def go():
        async def worker(c, p, f, cancel, progress):
            nonlocal active, peak
            active += 1
            peak = max(peak, active)
            calls.append(c)
            await asyncio.sleep(0.02)
            active -= 1
            raise RuntimeError("camera failed")

        job = hook.WandIngestion(
            db, EventBus(), target=target, runner=worker, settling_s=0
        )
        job.start()
        for capture in ("capture", "second", "third"):
            job.enqueue(capture, requested)
        while job._queue.qsize() or job._cancel:
            ticks.append(time.monotonic())
            await asyncio.sleep(0.005)
        await job.wait()
        await job.close()

    run(go())
    assert peak == 1 and len(calls) == 6 and len(ticks) > 10


def _killed_daemon(database, target, requested):
    hook.demo._decoder_required = lambda: None

    async def go():
        async def wait_forever(*args):
            await asyncio.sleep(60)

        job = hook.WandIngestion(
            database, EventBus(), target=target, runner=wait_forever, settling_s=0
        )
        job.start()
        job.enqueue("capture", requested)
        await job.wait()

    asyncio.run(go())


def test_real_killed_daemon_leaves_no_admission_and_restart_recovers(rig):
    import multiprocessing as mp

    db, target, requested, bundle = rig
    child = mp.get_context("spawn").Process(
        target=_killed_daemon, args=(db, target, requested)
    )
    child.start()
    deadline = time.monotonic() + 20
    try:
        while time.monotonic() < deadline:
            if hook.read_state(db, "capture")["state"] == "running":
                break
            time.sleep(0.05)
        else:
            raise AssertionError("fake daemon did not reach running")
        child.terminate()
        child.join(10)
        assert not child.is_alive()
        with sqlite3.connect(db) as conn:
            assert (
                conn.execute("SELECT count(*) FROM sync_wand_analyses").fetchone()[0]
                == 0
            )
            assert selected_wand_config_id(conn, "capture") is None

        async def recover():
            async def worker(c, p, f, cancel, progress):
                return bundle(p, f, c)

            job = hook.WandIngestion(
                db, EventBus(), target=target, runner=worker, settling_s=0
            )
            job.start()
            await job.wait()
            assert job.records["capture"]["state"] == "stored", job.records
            assert job.records["capture"]["attempts"] == 2
            await job.close()

        run(recover())
    finally:
        if child.is_alive():
            child.terminate()
            child.join(10)


@pytest.mark.parametrize(
    "change", ["source", "intrinsics", "target", "publication-race"]
)
def test_changed_inputs_during_job_or_publication_cannot_store(
    rig, monkeypatch, change
):
    db, target, requested, bundle = rig

    async def go():
        async def worker(c, p, f, cancel, progress):
            output = bundle(p, f, c)
            if change == "source":
                path = Path(p["request"]["videos"][0]["path"])
                path.write_bytes(path.read_bytes() + b"changed")
            elif change == "intrinsics":
                with sqlite3.connect(db) as conn:
                    conn.execute("UPDATE intrinsics_calibrations SET fx=fx+1")
            elif change == "target":
                value = json.loads(target.read_text())
                value["target"]["provenance"] += " changed"
                target.write_text(json.dumps(value))
            return output

        if change == "publication-race":
            original = hook.demo.analyze

            def raced(*args, **kwargs):
                with sqlite3.connect(db) as conn:
                    conn.execute(
                        "UPDATE capture_videos SET verify_status='mode_mismatch'"
                    )
                return original(*args, **kwargs)

            monkeypatch.setattr(hook.demo, "analyze", raced)
        job = hook.WandIngestion(
            db, EventBus(), target=target, runner=worker, settling_s=0
        )
        job.start()
        job.enqueue("capture", requested)
        await job.wait()
        assert job.records["capture"]["state"] == "stale", job.records
        await job.close()

    run(go())
    with sqlite3.connect(db) as conn:
        assert (
            conn.execute("SELECT count(*) FROM sync_wand_analyses").fetchone()[0] == 0
        )
        assert selected_wand_config_id(conn, "capture") is None


def _lease_holder(path, ready):
    with hook._analysis_lease(path, lambda: False):
        ready.set()
        time.sleep(60)


def test_analysis_lease_survives_restart_until_killed_owner_exits(tmp_path):
    import multiprocessing as mp

    context = mp.get_context("spawn")
    first = context.Event()
    second = context.Event()
    path = tmp_path / "lease"
    owner = context.Process(target=_lease_holder, args=(path, first))
    waiter = context.Process(target=_lease_holder, args=(path, second))
    owner.start()
    try:
        assert first.wait(20)
        waiter.start()
        assert not second.wait(0.5)
        owner.terminate()
        owner.join(10)
        assert second.wait(20)
    finally:
        for process in (owner, waiter):
            if process.pid is not None:
                if process.is_alive():
                    process.terminate()
                process.join(10)


def test_restart_after_commit_before_state_update_reuses_actual_session_row(rig):
    db, target, requested, bundle = rig

    async def go():
        calls = []

        async def worker(c, p, f, cancel, progress):
            calls.append(1)
            return bundle(p, f, c)

        job = hook.WandIngestion(
            db, EventBus(), target=target, runner=worker, settling_s=0
        )
        job.start()
        job.enqueue("capture", requested)
        await job.wait()
        key = job.records["capture"]["config_id"]
        job.records["capture"].pop("last_success")
        job._record("capture", state="running")
        await job.close()
        job = hook.WandIngestion(
            db, EventBus(), target=target, runner=worker, settling_s=0
        )
        job.start()
        await job.wait()
        assert job.records["capture"]["state"] == "stored", job.records
        assert job.records["capture"]["config_id"] == key and calls == [1]
        with sqlite3.connect(db) as conn:
            assert (
                conn.execute("SELECT count(*) FROM sync_wand_analyses").fetchone()[0]
                == 1
            )
            assert selected_wand_config_id(conn, "capture") is None
        await job.close()

    run(go())

def test_process_terminates_worker_that_ignores_cancellation(monkeypatch, tmp_path):
    import threading

    cancel = threading.Event()
    cancel.set()
    instance = hook.WandIngestion.__new__(hook.WandIngestion)
    instance.database = tmp_path / "session.db"
    instance.workers = 1
    instance.resource_cap = 1
    instance._recording = False
    instance.records = {"capture": {}}
    signal = threading.Event()

    class Child:
        alive = True
        terminated = False

        def start(self):
            pass

        def is_alive(self):
            return self.alive

        def terminate(self):
            assert signal.is_set()
            self.terminated = True
            self.alive = False

        def join(self, timeout=None):
            assert self.terminated

    child = Child()
    import queue
    from types import SimpleNamespace

    messages = queue.Queue()
    messages.close = messages.cancel_join_thread = lambda: None
    context = SimpleNamespace(
        Event=lambda: signal, Queue=lambda size=0: messages,
        Process=lambda **kwargs: child,
    )
    monkeypatch.setattr(hook.mp, "get_context", lambda *args: context)
    monkeypatch.setattr(hook, "CANCEL_GRACE_S", 0.01)
    with pytest.raises(InterruptedError, match="Cancelled"):
        asyncio.run(instance._process("capture", {"sources": {}}, tmp_path, cancel, lambda event: None))
    assert child.terminated


def test_the_analysis_writes_no_path_longer_than_its_budget(rig, tmp_path, monkeypatch):
    """Every path of a run, the hidden staging folder of the clock validation included."""
    import tempfile

    from posetrak.analysis import wand_capture, wand_validation

    db, target, requested, bundle = rig
    root = tmp_path / "root"
    written = set()

    def note():
        written.update(p.relative_to(root).as_posix() for p in root.rglob("*"))

    def decode(request, *, sources, output, capture_id, **_):
        # The names the native analysis stages its files under before it renames the folder.
        stage = Path(tempfile.mkdtemp(prefix="." + output.name + "-partial-", dir=output.parent))
        made = bundle(dict(request=request, sources=sources), stage, capture_id)
        (made / "clock-validation.json").replace(tmp_path / "proof.json")
        proofs = {p.parent.name: p.read_bytes() for p in made.glob("*/clock-validation-evidence.npz")}
        for name, data in proofs.items():
            (tmp_path / f"{name}.npz").write_bytes(data)
            (made / name / "clock-validation-evidence.npz").unlink()
        note()
        made.rename(output)
        stage.rmdir()

    def validation(candidate, request, result, **_):
        import numpy as np

        evidence = {}
        for i, video in enumerate(result["videos"]):
            with np.load(tmp_path / f"video-{i:03d}.npz") as z:
                evidence[video["video_id"]] = {k: z[k].copy() for k in z.files}
        return dict(manifest=json.loads((tmp_path / "proof.json").read_text()), evidence=evidence)

    original = wand_validation.shutil.copytree

    def copytree(source, destination):
        original(source, destination)
        for folder in Path(destination).glob("video-*"):
            (folder / "clock-validation-evidence.npz").touch()
        note()

    monkeypatch.setattr(wand_capture, "analyze_reusable_wand_capture", decode)
    monkeypatch.setattr(wand_validation, "compute_clock_validation", validation)
    monkeypatch.setattr(wand_validation, "shutil", type("shutil", (), dict(copytree=staticmethod(copytree))))
    monkeypatch.setattr(hook.demo, "_index_recordings", lambda *a: {})
    monkeypatch.setattr(hook.demo, "_validation",
                        lambda source, destination, cancelled: wand_validation.augment_bundle(source, destination))

    async def go():
        async def worker(capture, prepared, folder, cancel, progress):
            import multiprocessing as mp
            import queue

            await asyncio.to_thread(hook._child, db, capture, prepared, folder, 1, None,
                                    mp.get_context("spawn").Event(), queue.Queue())
            return demo_bundle(folder)

        def demo_bundle(folder):
            return hook.demo.read_json(folder / "worker-result.json")["bundle"]

        job = hook.WandIngestion(db, EventBus(), target=target, root=root, runner=worker, settling_s=0)
        job.start()
        job.enqueue("capture", requested)
        await job.wait()
        await job.close()
        assert job.records["capture"]["state"] == "stored", job.records

    run(go())
    note()
    longest = max(written, key=len)
    assert longest.endswith("clock-validation-evidence.npz") and any("/.validated-" in p for p in written)
    assert len(longest) <= hook.WORK_PATH_BUDGET, (len(longest), longest)
    # A session path of 100 characters leaves room below Windows' limit of 259.
    assert 100 + len(".wand-ingestion/") + hook.WORK_PATH_BUDGET < 260


@pytest.mark.parametrize("present,total", [(2, 2), (2, 5), (3, 5), (4, 5)])
def test_the_cameras_that_arrived_are_bound_and_the_others_named(rig, present, total):
    """Also with a different model and mode for every camera."""
    db, target, requested, _ = rig
    with sqlite3.connect(db) as conn:
        conn.row_factory = sqlite3.Row

        def copy(table, source, **changes):
            row = dict(conn.execute(f"SELECT * FROM {table} WHERE id=?", (source,)).fetchone(), **changes)
            conn.execute(f"INSERT INTO {table} ({','.join(row)}) VALUES ({','.join('?' * len(row))})",
                         list(row.values()))

        video = dict(conn.execute("SELECT * FROM capture_videos WHERE id='v0'").fetchone())
        lens = video["intrinsics_calibration_id"]
        conn.execute("DELETE FROM capture_videos")
        wanted = {}
        for i in range(total):
            model = conn.execute("SELECT camera_model_id FROM camera_instances WHERE id='camera0'").fetchone()[0]
            copy("camera_models", model, id=f"model{i}", model_name=f"Model {i}")
            copy("camera_modes", video["camera_mode_id"], id=f"mode{i}", camera_model_id=f"model{i}")
            copy("intrinsics_calibrations", lens, id=f"lens{i}", camera_mode_id=f"mode{i}")
            copy("camera_instances", "camera0", id=f"cam{i}", camera_model_id=f"model{i}", serial_number=f"s{i}",
                 label=f"cam{i}")
            wanted[f"cam{i}"] = f"mode{i}"
            if i < present:
                path = Path(video["file_path"]).with_name(f"new{i}.mp4")
                path.write_bytes(Path(video["file_path"]).read_bytes())
                row = dict(video, id=f"n{i}", camera_instance_id=f"cam{i}", camera_mode_id=f"mode{i}",
                           intrinsics_calibration_id=f"lens{i}", file_path=str(path))
                conn.execute(f"INSERT INTO capture_videos ({','.join(row)}) VALUES ({','.join('?' * len(row))})",
                             list(row.values()))
    prepared = hook.prepare(db, "capture", wanted, target, 0, missing={f"cam{total - 1}": "copying failed: no card"})
    assert {s["camera_id"]: s["mode_id"] for s in prepared["sources"].values()} == {
        f"cam{i}": f"mode{i}" for i in range(present)}
    reasons = {c["camera"]: c["reason"] for c in prepared["cameras"]}
    assert len(reasons) == total and [r is None for r in reasons.values()] == [i < present for i in range(total)]
    if present < total:
        assert reasons[f"cam{total - 1}"] == "copying failed: no card"


def _analyse_here(db):
    """A runner that does the analysis in this process."""
    async def worker(capture, prepared, folder, cancel, progress):
        import multiprocessing as mp
        import queue

        await asyncio.to_thread(hook._child, db, capture, prepared, folder, 1, None,
                                mp.get_context("spawn").Event(), queue.Queue())
        return hook.demo.read_json(folder / "worker-result.json")["bundle"]

    return worker


@pytest.fixture
def cameras(rig, tmp_path, monkeypatch):
    """A daemon session whose cameras are read by the stand-in decoder: ``(job factory, state)``."""
    import shutil
    import types

    from posetrak.analysis import wand_capture

    db, target, requested, bundle = rig
    state = types.SimpleNamespace(calls=[], fail=set(), stop=set(), stored=[], db=db, requested=requested)
    decoded = bundle(hook.prepare(db, "capture", requested, target, 0), tmp_path)

    def decode(request, **kw):
        if request["videos"][0]["video_id"] in state.stop:
            raise InterruptedError("stopped")
        decoder(decoded, state.calls, state.fail)(request, **kw)

    monkeypatch.setattr(wand_capture, "analyze_reusable_wand_capture", decode)
    monkeypatch.setattr(hook.demo, "_index_recordings", lambda *a: {})
    monkeypatch.setattr(hook.demo, "_validation", lambda source, destination, cancelled: shutil.copytree(source, destination))
    return lambda: hook.WandIngestion(db, EventBus(), target=target, runner=_analyse_here(db), settling_s=0,
                                      on_stored=state.stored.append), state


def _view(job):
    return job.view()["captures"]["capture"]["view"]


def test_cameras_arriving_one_by_one_are_each_read_once(cameras):
    make, state = cameras

    async def go():
        job = make()
        job.start()
        for n, line in ((1, "1 of 3 cameras timed"), (2, "Ready, see notes · 2 of 3 cameras"),
                        (3, "Ready, see notes · 3 of 3 cameras")):
            with sqlite3.connect(state.db) as conn:
                conn.execute("PRAGMA foreign_keys=OFF")
                conn.execute("UPDATE capture_videos SET shot_id=IIF(id<?,'capture','elsewhere')", (f"v{n}",))
            job.enqueue("capture", state.requested)
            await job.wait()
            assert hook.view_line(_view(job)) == line
        assert state.calls == ["v0", "v1", "v2"]
        await job.close()

    run(go())


def _arrived(state, n):
    """The first *n* of the three cameras have their video."""
    with sqlite3.connect(state.db) as conn:
        conn.execute("PRAGMA foreign_keys=OFF")
        conn.execute("UPDATE capture_videos SET shot_id=IIF(id<?,'capture','elsewhere')", (f"v{n}",))


def _on_their_way(state, n):
    return sorted(state.requested)[n:]


def test_cameras_still_being_copied_are_no_failure(cameras):
    make, state = cameras

    async def go():
        job = make()
        job.start()
        lines = []
        for n in (0, 1, 2, 2):
            _arrived(state, n)
            last = len(lines) == 3  # the third camera's copy has failed
            job.enqueue("capture", state.requested, copying=[] if last else _on_their_way(state, n),
                        missing={"camera2": "copying failed: no card"} if last else {})
            await job.wait()
            view = _view(job)
            lines.append((hook.view_line(view).split(":")[0], view["step"], view["attention"], view["active"]))
            assert ("not timed" in str(view)) is False and ("left out" in str(view)) == last
            assert bool(view["advice"]) == last
        assert lines == [
            ("Waiting for videos", "3 more videos are being copied", False, True),
            ("Waiting for videos · 1 of 3 cameras timed", "2 more videos are being copied", False, True),
            ("Ready, see notes · 2 of 3 cameras", "1 more video is being copied", False, True),
            ("Ready, see notes · 2 of 3 cameras", None, False, False)]
        assert state.calls == ["v0", "v1"]
        await job.close()

    run(go())


@pytest.mark.parametrize("during", [True, False])
def test_a_daemon_stopped_between_two_cameras_times_both_after_the_restart(cameras, during):
    make, state = cameras

    async def go():
        job = make()
        analyse, reached = job._runner, asyncio.Event()

        async def runner(*args):
            bundle = await analyse(*args)
            if during and not reached.is_set():  # the second camera arrives now, and the daemon stops
                _arrived(state, 2)
                job.enqueue("capture", state.requested, copying=[])
                reached.set()
                await asyncio.sleep(0.2)
            return bundle

        job._runner = runner
        job.start()
        _arrived(state, 1)
        job.enqueue("capture", state.requested, copying=_on_their_way(state, 1))
        if during:
            await reached.wait()
        else:
            await job.wait()
        await job.close()
        _arrived(state, 2)
        job = make()
        job.start()
        await job.wait()
        if not during:  # no copy goes on by itself, so the page no longer says so
            assert _view(job)["word"] == "1 of 3 cameras timed" and not _view(job)["active"]
            job.enqueue("capture", state.requested, copying=[])
            await job.wait()
        assert _view(job)["count"] == "2 of 3 cameras" and state.calls == ["v0", "v1"]
        await job.close()

    run(go())


def test_a_camera_arriving_just_after_the_videos_were_looked_up_is_timed_too(cameras, monkeypatch):
    make, state = cameras
    prepare = hook.prepare

    async def go():
        job, loop = make(), asyncio.get_running_loop()
        looked_up = []

        def then_arrives(*args, **kw):
            found = prepare(*args, **kw)
            if not looked_up:
                looked_up.append(True)
                _arrived(state, 2)
                asyncio.run_coroutine_threadsafe(late(), loop).result()
            return found

        async def late():
            job.enqueue("capture", state.requested, copying=[])

        monkeypatch.setattr(hook, "prepare", then_arrives)
        job.start()
        _arrived(state, 1)
        job.enqueue("capture", state.requested, copying=_on_their_way(state, 1))
        await job.wait()
        assert _view(job)["count"] == "2 of 3 cameras" and state.calls == ["v0", "v1"]
        await job.close()

    run(go())


class _ThreadProcess:
    """The analysis process as a thread, in which the stand-in decoder is found."""

    exitcode = None

    def __init__(self, target, args):
        import threading

        args = [deepcopy(a) if isinstance(a, dict) else a for a in args]  # as a process gets them

        def work():
            try:
                target(*args)
                self.exitcode = 0
            except BaseException:
                self.exitcode = 1

        self._thread = threading.Thread(target=work)
        self.start, self.is_alive, self.join = self._thread.start, self._thread.is_alive, self._thread.join


@pytest.fixture
def joining(cameras, monkeypatch):
    """As *cameras*, with the daemon's own handling of the analysis; ``state.meanwhile`` maps a video id to what
    happens, in the thread that reads it, while it is read."""
    import queue
    import threading
    import types

    from posetrak.analysis import wand_capture

    make, state = cameras
    real, decode = hook.mp.get_context("spawn"), wand_capture.analyze_reusable_wand_capture
    channel = type("Channel", (queue.Queue,), dict(close=lambda self: None, cancel_join_thread=lambda self: None))
    monkeypatch.setattr(hook.mp, "get_context", lambda *a: types.SimpleNamespace(
        Event=threading.Event, Queue=channel, Process=_ThreadProcess, Value=real.Value))
    monkeypatch.setattr(hook.demo, "JOIN_POLL_S", 0.02)
    state.meanwhile = {}

    def read(request, **kw):
        state.meanwhile.pop(request["videos"][0]["video_id"], lambda: None)()
        decode(request, **kw)

    monkeypatch.setattr(wand_capture, "analyze_reusable_wand_capture", read)

    def job():
        made = make()
        made._runner, state.job, state.loop = made._process, made, asyncio.get_running_loop()
        return made

    return job, state


def _arrives(state, n):
    """The video of camera *n* arrives, noted from a thread of the analysis."""
    _arrived(state, n)

    async def note():
        state.job.enqueue("capture", state.requested, copying=_on_their_way(state, n))

    asyncio.run_coroutine_threadsafe(note(), state.loop).result(10)


def _until(condition):
    end = time.monotonic() + 20
    while not condition():
        assert time.monotonic() < end, "did not happen"
        time.sleep(0.01)


def _timings(state):
    with closing(sqlite3.connect(state.db)) as conn:
        return conn.execute("SELECT COUNT(*) FROM sync_wand_analyses").fetchone()[0]


def test_cameras_that_arrive_while_another_is_read_join_it(joining):
    make, state = joining
    seen = []

    def others_arrive():
        for n in (2, 3):
            _arrives(state, n)
            _until(lambda: len(state.calls) == n - 1)  # it is read while the first one still is
            seen.append(_view(state.job))

    async def go():
        job = make()
        job.start()
        _arrived(state, 1)
        state.meanwhile["v0"] = others_arrive
        job.enqueue("capture", state.requested, copying=_on_their_way(state, 1))
        await job.wait()
        assert sorted(state.calls) == ["v0", "v1", "v2"]
        assert _view(job)["count"] == "3 of 3 cameras"
        assert state.stored == ["capture"] and _timings(state) == 1  # put together once
        assert [v["count"] for v in seen] == ["2 of 3 cameras", "3 of 3 cameras"]
        assert [c["state"] for c in seen[0]["cameras"]] == ["", "", "being copied"]
        assert job.records["capture"]["attempts"] == 1 and not job.records["capture"]["rerun"]
        await job.close()

    run(go())


@pytest.mark.parametrize("too_late", [False, True])
def test_a_camera_that_arrives_after_the_reading_gets_another_round(joining, monkeypatch, too_late):
    make, state = joining
    choose, put_together = hook.demo.camera_timings.choose, []

    def arrives(cameras, *args):
        put_together.append(len(cameras))
        if len(put_together) == 1:
            _arrives(state, 2)
            if not too_late:  # it is handed over, but nobody takes it any more
                _until(lambda: state.job.records["capture"]["cameras"][1]["reason"] is None)
        return choose(cameras, *args)

    monkeypatch.setattr(hook.demo.camera_timings, "choose", arrives)

    async def go():
        job = make()
        job.start()
        _arrived(state, 1)
        job.enqueue("capture", state.requested, copying=_on_their_way(state, 1))
        await job.wait()
        assert put_together == [1, 2] and state.calls == ["v0", "v1"]
        assert _view(job)["count"] == "2 of 3 cameras"
        await job.close()

    run(go())


def test_a_camera_that_arrives_as_the_only_other_one_fails_is_timed(joining):
    make, state = joining
    state.fail = {"v0"}

    async def go():
        job = make()
        job.start()
        _arrived(state, 1)
        state.meanwhile["v0"] = lambda: _arrives(state, 2)
        job.enqueue("capture", state.requested, copying=[])
        await job.wait()
        view = _view(job)
        assert state.calls.count("v1") == 1 and state.calls.count("v0") == 2
        assert [c["state"] for c in view["cameras"]][:2] == ["left out", "timed"]
        await job.close()

    run(go())


def test_an_arrival_that_changes_nothing_starts_no_other_round(joining):
    make, state = joining

    def noted():
        _arrives(state, 1)
        _until(lambda: not state.job.records["capture"]["rerun"])

    async def go():
        job = make()
        job.start()
        _arrived(state, 1)
        state.meanwhile["v0"] = noted
        job.enqueue("capture", state.requested, copying=[])
        await job.wait()
        assert state.stored == ["capture"] and state.calls == ["v0"]
        await job.close()

    run(go())


def test_a_stop_during_the_reading_keeps_the_ones_that_joined_from_starting_again(joining):
    make, state = joining

    def joins_and_stops():
        _arrives(state, 2)
        _until(lambda: "v1" in state.calls)
        state.loop.call_soon_threadsafe(state.job.cancel, "capture")
        _until(lambda: state.job._cancel["capture"].is_set())
        time.sleep(0.1)

    async def go():
        job = make()
        job.start()
        _arrived(state, 1)
        state.stop = {"v0"}
        state.meanwhile["v0"] = joins_and_stops
        job.enqueue("capture", state.requested, copying=_on_their_way(state, 1))
        await job.wait()
        assert _view(job)["word"] == "Not timed"
        with closing(sqlite3.connect(state.db)) as conn:
            assert conn.execute("SELECT video_id FROM camera_timings").fetchall() == [("v1",)]  # it was finished
        state.stop = set()
        job.retry("capture")
        await job.wait()
        assert state.calls == ["v1", "v0"] and _view(job)["count"] == "2 of 3 cameras"
        await job.close()

    run(go())


def test_a_camera_noted_for_another_analysis_is_not_lost_by_a_stop(cameras):
    make, state = cameras

    async def go():
        job = make()
        job.start()
        _arrived(state, 1)
        job.enqueue("capture", state.requested)
        await job.wait()
        job._record("capture", rerun=True)  # the result of the first camera was stored as the daemon stopped
        await job.close()
        _arrived(state, 2)
        job = make()
        job.start()
        await job.wait()
        assert _view(job)["count"] == "2 of 3 cameras"
        await job.close()

    run(go())


def test_an_analysis_stopped_by_a_person_is_not_started_by_the_next_camera_of_the_copy(cameras):
    make, state = cameras

    async def go():
        job = make()
        job.start()
        _arrived(state, 1)
        job.set_recording(True)
        job.enqueue("capture", state.requested, copying=_on_their_way(state, 1))
        job.cancel("capture")
        job.set_recording(False)
        for n in (2, 3):
            _arrived(state, n)
            job.enqueue("capture", state.requested, copying=_on_their_way(state, n))
            await job.wait()
            assert state.calls == [] and _view(job)["word"] == "Not timed"
        job.retry("capture")
        await job.wait()
        assert _view(job)["count"] == "3 of 3 cameras"
        await job.close()

    run(go())


def test_a_queued_capture_says_what_it_waits_for_and_a_late_result_what_was_newest(cameras):
    make, state = cameras

    async def go():
        with sqlite3.connect(state.db) as conn:
            conn.execute("INSERT INTO captures (id, session_id, capture_number) "
                         "SELECT 'next', session_id, capture_number + 1 FROM captures WHERE id='capture'")
        job = make()
        analyse, seen = job._runner, []

        async def runner(*args):
            job.enqueue("next", {"camera0": None})
            seen.append(job.view()["captures"]["next"]["view"])
            job.set_recording(True)
            seen.append(job.view()["captures"]["next"]["view"])
            job.set_recording(False)
            return await analyse(*args)

        job._runner = runner
        job.start()
        job.enqueue("capture", state.requested)
        await job.wait()
        assert [(v["word"], v["step"]) for v in seen] == [
            ("Queued", "waits for the timing of capture 1"), ("Paused while recording", "continues after STOP")]
        assert (_view(job)["number"], _view(job)["newest_then"], _view(job)["active"]) == (1, 2, False)
        await job.close()

    run(go())


def test_a_video_registered_during_the_publication_does_not_fail_it(cameras, monkeypatch):
    make, state = cameras
    analyze, tries = hook.demo.analyze, []

    def busy(*args, **kw):
        if "input_guard" in kw:
            tries.append(kw["output"].name)
            if len(tries) == 1:
                raise sqlite3.OperationalError("database is locked")
        return analyze(*args, **kw)

    monkeypatch.setattr(hook.demo, "analyze", busy)

    async def go():
        job = make()
        job.start()
        job.enqueue("capture", state.requested)
        await job.wait()
        assert tries == ["published", "publish-2"] and _view(job)["count"] == "3 of 3 cameras"
        assert job.records["capture"]["attempts"] == 1
        await job.close()

    run(go())


def test_the_daemon_keeps_its_target_beside_the_session(cameras, tmp_path):
    from posetrak.analysis.wand_targets import DAEMON_TARGET, targets_dir

    make, _ = cameras
    request = make().targets.configured

    async def scenario(target):
        job = make()
        job.targets.configured = target
        job.start()
        await job.close()
        return targets_dir(job.database) / DAEMON_TARGET

    kept = run(scenario(request))
    assert json.loads(kept.read_text(encoding="utf-8")) == json.loads(request.read_text(encoding="utf-8"))["target"]
    broken = tmp_path / "broken.json"
    broken.write_text("{", encoding="utf-8")
    run(scenario(broken))  # the daemon starts all the same
    assert kept.is_file()
    run(scenario(None))
    assert not kept.exists()


def test_a_failed_camera_waits_for_a_retry_and_is_named(cameras):
    make, state = cameras

    async def go():
        job = make()
        job.start()
        state.fail = {"v2"}
        job.enqueue("capture", state.requested)
        await job.wait()
        assert sorted(state.calls) == ["v0", "v1", "v2", "v2"]
        view = _view(job)
        assert view["count"] == "2 of 3 cameras" and view["can_retry"] and view["attention"]
        assert view["cameras"][2]["state"] == "left out" and "no LEDs found" in view["cameras"][2]["reason"]
        assert view["advice"] == "Press Retry to time camera2 again."
        job.enqueue("capture", state.requested)  # by itself it is not tried a third time
        await job.wait()
        assert len(state.calls) == 4 and "no LEDs found" in _view(job)["cameras"][2]["reason"]
        state.fail = set()
        job.retry("capture")
        await job.wait()
        assert state.calls[4:] == ["v2"] and _view(job)["count"] == "3 of 3 cameras"
        assert not _view(job)["can_retry"]
        await job.close()

    run(go())


def test_when_every_camera_fails_only_a_retry_tries_again(cameras):
    make, state = cameras

    async def go():
        job = make()
        job.start()
        state.fail = {"v0", "v1", "v2"}
        job.enqueue("capture", state.requested)
        await job.wait()
        assert len(state.calls) == 6 and _view(job)["word"] == "Failed" and _view(job)["can_retry"]
        job.enqueue("capture", state.requested)
        await job.wait()
        assert len(state.calls) == 6
        await job.close()

    run(go())


def test_a_stopped_analysis_keeps_its_finished_cameras(cameras):
    make, state = cameras

    async def go():
        job = make()
        job.start()
        state.stop = {"v2"}
        job.enqueue("capture", state.requested)
        await job.wait()
        assert _view(job)["word"] == "Not timed"
        with sqlite3.connect(state.db) as conn:
            assert [r[0] for r in conn.execute("SELECT video_id FROM camera_timings ORDER BY video_id")] == ["v0", "v1"]
        assert state.stored == ["capture"]  # they are in the capture folder too
        state.stop = set()
        job.retry("capture")
        await job.wait()
        assert state.calls == ["v0", "v1", "v2"] and _view(job)["count"] == "3 of 3 cameras"
        await job.close()

    run(go())


def _record(**values):
    cameras = [dict(camera_id=f"c{i}", camera=f"cam{i}", video=i < 3, reason=None if i < 3 else "copying failed")
               for i in range(5)]
    return dict(dict(capture_id="capture", number=7, requested={}, cameras=cameras), **values)


def _stored(outcome, levels):
    return _record(state="stored", outcome=outcome, config_id="new", summary=dict(
        cameras={f"c{i}": dict(level=level) for i, level in enumerate(levels)}, qualification=dict(reasons=[])))


@pytest.mark.parametrize("record,paused,line", [
    (_record(state="queued"), False, "Queued"),
    (_record(state="queued"), True, "Paused while recording"),
    (_record(state="queued", interrupted=True), False, "Interrupted, continues by itself"),
    (_record(state="running", percent=40), False, "Timing… · 3 of 5 cameras · 40 %"),
    (_record(state="running", percent=40), True, "Paused while recording"),
    (_stored("ready", ["fine", "fine", "coarse"]), False, "Ready · 3 of 5 cameras"),
    (_stored("partial", ["fine", "fine", "none"]), False, "Ready, see notes · 2 of 5 cameras"),
    (_stored("needs-attention", ["fine", "fine", "none"]), False, "Needs a look · 2 of 5 cameras"),
    (_stored("needs-attention", ["fine", "none", "none"]), False, "1 of 5 cameras timed"),
    (_record(state="not_analyzed", reason="no target"), False, "Not timed: no target"),
    (_record(state="not_analyzed", reason="1 of 5", waiting=True), False, "Waiting for videos: 1 of 5"),
])
def test_the_state_is_shown_in_these_words(record, paused, line):
    view = hook.timing_view(record, paused)
    assert hook.view_line(view) == line
    assert view["can_retry"] == (record["state"] == "not_analyzed")
    assert [c["reason"] for c in view["cameras"]] == [None] * 3 + ["copying failed"] * 2
    waits = record["state"] in ("queued", "running") or record.get("waiting")
    assert view["advice"] == (None if waits else "Copy the video of cam3, cam4 to the computer to time it too.")


def test_a_missing_video_is_advised_only_when_nothing_else_is_wrong():
    record = _record(state="not_analyzed", reason="0 of 5 cameras can be timed")
    for camera in record["cameras"][:3]:
        camera.update(reason="no lens calibration", code="no_lens")
    assert hook.timing_view(record)["advice"].startswith("Choose a lens calibration for cam0, cam1, cam2 ")
    for camera in record["cameras"][:3]:
        camera.update(reason="its capture mode is not confirmed", code="retry")
    assert hook.timing_view(record)["advice"].startswith("Press Retry.")


def test_nothing_starts_while_a_take_is_recording_and_a_late_camera_is_taken_along(rig):
    db, target, requested, bundle = rig

    async def go():
        calls = []

        async def worker(c, p, f, cancel, progress):
            calls.append(len(p["sources"]))
            if len(calls) == 1:
                with sqlite3.connect(db) as conn:
                    conn.execute("UPDATE capture_videos SET shot_id='capture'")
                job.enqueue(c, requested)
            raise RuntimeError("no LEDs")

        with sqlite3.connect(db) as conn:
            conn.execute("PRAGMA foreign_keys=OFF")
            conn.execute("UPDATE capture_videos SET shot_id='elsewhere' WHERE id='v2'")
        bus = EventBus()
        job = hook.WandIngestion(db, bus, target=target, runner=worker, settling_s=0)
        job.start()
        job.set_recording(True)
        job.enqueue("capture", requested)
        await asyncio.sleep(0.3)
        assert not calls and job.view()["captures"]["capture"]["view"]["word"] == "Paused while recording"
        job.set_recording(False)
        await job.wait()
        assert calls[0] == 2 and calls[-1] == 3
        await job.close()

    run(go())


def test_the_analysis_waits_while_paused_and_a_cancellation_ends_the_wait():
    import threading

    from posetrak.analysis.wand_capture import pausable

    pause, cancel = threading.Event(), threading.Event()
    check = pausable(cancel.is_set, pause)
    assert check() is False
    pause.set()
    results = []
    thread = threading.Thread(target=lambda: results.append(check()))
    thread.start()
    thread.join(0.3)
    assert thread.is_alive()
    cancel.set()
    thread.join(5)
    assert results == [True]


def test_the_words_say_that_a_timing_is_quick():
    record = _stored("ready", ["fine", "fine", "coarse"])
    record["summary"]["cameras"]["c1"]["quick"] = True
    assert hook.view_line(hook.timing_view(record, False)) == "Ready · quick · 3 of 5 cameras"


def test_a_video_read_once_counts_whole():
    p = hook.Progress(["a", "b"])
    assert p.update(dict(stage="decode", video_id="a", percent=80, passes=1)) == ("reading the videos", 40)


def test_progress_counts_the_videos_on_their_way_and_the_ones_that_joined():
    p = hook.Progress(["a"])
    p.expected = 2
    assert p.update(dict(stage="finished", video_id="a")) == ("reading the videos", 50)
    assert p.update(dict(stage="decode", video_id="b", percent=50, passes=1)) == ("reading the videos", 75)


def test_progress_counts_both_passes_of_every_video():
    p = hook.Progress(["a", "b"])
    assert p.update(dict(stage="decode", video_id="a", percent=80)) == ("reading the videos", 20)
    assert p.update(dict(stage="decode", video_id="a", percent=20)) == ("reading the videos", 30)
    assert p.update(dict(stage="finished", video_id="a")) == ("reading the videos", 50)
    assert p.update(dict(stage="clock_validation")) == ("checking the clocks", None)


def test_a_retry_after_another_beacon_was_chosen_reads_the_one_of_the_recording(rig, tmp_path):
    from posetrak.analysis.wand_targets import describe_target, targets_dir
    from posetrak.db.wand_analysis import timing_target

    db, target, requested, bundle = rig
    recorded = json.loads(target.read_text())["target"]
    folder = targets_dir(db)
    folder.mkdir()
    other = dict(recorded, id="beacon-1-2-20261224-101500", schema="sync-device.wand-target.v1")
    (folder / "other.json").write_text(json.dumps(other))
    seen = []

    async def worker(c, p, f, cancel, progress):
        seen.append(p["request"]["target"]["id"])
        if len(seen) <= hook.MAX_ATTEMPTS:
            raise RuntimeError("no LEDs")
        return bundle(p, f, c)

    def make():
        return hook.WandIngestion(db, EventBus(), target=target, runner=worker, settling_s=0)

    async def go():
        job = make()
        job.start()
        job.enqueue("capture", requested)
        await job.wait()
        assert job.records["capture"]["state"] == "not_analyzed"
        job.choose_target(other["id"])
        assert json.loads((folder / "capture-daemon.json").read_text())["id"] == other["id"]  # for analyses by hand
        await job.close()

        job = make()  # the daemon was restarted
        assert job.view()["target"]["id"] == other["id"]
        job.start()
        job.retry("capture")
        await job.wait()
        assert job.records["capture"]["state"] == "stored", job.records
        await job.close()
        return job.records["capture"]["config_id"]

    config = run(go())
    assert seen == [recorded["id"]] * (hook.MAX_ATTEMPTS + 1)
    with sqlite3.connect(db) as conn:
        assert timing_target(conn, "capture", config) == recorded
        assert timing_target(conn, "capture") is None  # nothing is selected
    assert describe_target(db, recorded)["id"] == recorded["id"]


@pytest.mark.parametrize("original", ["gone", "still there"])
@pytest.mark.parametrize("before", ["as it was left", "state lost", "a camera left out"])
def test_a_copied_session_directory_goes_on_with_its_captures_and_beacon(
        cameras, tmp_path, tmp_path_factory, original, before):
    """Also when nothing of the first computer can be reached, and its configuration names another target."""
    import shutil

    from posetrak.analysis.wand_targets import targets_dir
    from posetrak.db.db import open_session

    make, state = cameras
    recorded = make().targets.view()["id"]
    other = dict(json.loads((tmp_path / "request.json").read_text())["target"], id="beacon-1-2-20261224-101500",
                 schema="sync-device.wand-target.v1")
    targets_dir(state.db).mkdir()
    (targets_dir(state.db) / "other.json").write_text(json.dumps(other))
    if before == "a camera left out":
        state.fail.add("v2")

    async def first():
        job = make()
        job.start()
        job.bind_target("capture")
        job.enqueue("capture", state.requested)
        await job.wait()
        job.choose_target(other["id"])
        await job.close()
        return job.records["capture"], hook.view_line(_view(job))

    record, line = run(first())
    assert record["state"] == "stored", record
    with closing(sqlite3.connect(state.db)) as conn:
        for name, sha256 in conn.execute("SELECT file_path, sha256 FROM capture_videos"):  # as the copying from a camera does
            Path(name + ".json").write_text(json.dumps(dict(sha256=sha256, size=Path(name).stat().st_size)))
    new = tmp_path_factory.mktemp("usb") / "session"
    gc.collect()  # connections that the fixtures left open keep Windows from moving the file
    (shutil.move if original == "gone" else shutil.copytree)(tmp_path, new)
    db, read = new / "session.db", list(state.calls)
    open_session(db).close()
    if before == "state lost":
        path = hook.state_path(hook.default_root(db), "capture")
        path.write_text(json.dumps(json.loads(path.read_text()) | {"state": "running", "last_success": None}))

    async def second():
        job = hook.WandIngestion(db, EventBus(), target=None, runner=_analyse_here(db), settling_s=0)
        assert (job.view()["target"]["id"], job.targets.of("capture").parent) == (
            other["id"], hook.default_root(db) / "targets")
        job.start()
        await job.wait()
        assert hook.view_line(_view(job)) == line
        job.enqueue("capture", state.requested)  # as when another video arrives
        await job.wait()
        assert job.records["capture"]["state"] == "stored", job.records
        assert hook.view_line(_view(job)) == line
        job.retry("capture")
        await job.wait()
        await job.close()
        return job.records["capture"]

    after = run(second())
    assert after["state"] == "stored" and after["config_id"] == record["config_id"], after
    assert json.loads((hook.default_root(db) / "targets" / f"{json.loads((hook.default_root(db) / 'targets' / 'index.json').read_text())['captures']['capture']}.json").read_text())["target"]["id"] == recorded
    again = state.calls[len(read):]
    assert set(again) <= {"v2"} if before == "a camera left out" else not again, again
    if original == "gone":
        assert not tmp_path.exists()


def test_a_camera_read_whole_is_shown_and_put_together_with_the_others(rig, monkeypatch):
    from posetrak.analysis.whole_fallback import held

    db, target, requested, bundle = rig
    calls = []

    async def go():
        async def worker(c, p, f, cancel, progress):
            calls.append(held())
            return bundle(p, f, c)

        job = hook.WandIngestion(db, EventBus(), target=target, runner=worker, settling_s=0)
        job.start()
        job.enqueue("capture", requested)
        await job.wait()
        view = lambda: job.view()["captures"]["capture"]["view"]
        before = view()
        job._show_whole("capture", "camera0: reading the whole video, 40 %", False)
        # The state stays; one line tells what goes on, in place of the advice to do it by hand.
        assert view() == dict(before, step="camera0: reading the whole video, 40 %", advice=None)
        assert job.records["capture"]["state"] == "stored" and held() == ""
        stopped = []
        monkeypatch.setattr(job._whole, "capture_id", "capture")
        monkeypatch.setattr(job._whole, "stop", lambda: stopped.append(1))
        job.cancel("capture")
        assert stopped and job.records["capture"]["state"] == "stored"
        job.set_recording(True)
        assert "recorded" in held()
        job.set_recording(False)
        assert held() == ""
        job._show_whole("capture", "", True)
        assert "timed" in held()
        await job.wait()
        assert len(calls) == 2 and all(calls)  # analysed again although nothing of it changed
        assert view() == before and held() == ""
        job._show_whole("another", "camera0: reading the whole video, 40 %", False)  # not of this daemon
        await job.close()

    run(go())


def _reading(database, stop, seen):
    """A program that looks at the state of a capture all the time."""
    while not stop.is_set():
        try:
            seen.append(hook.running_timing(database, "capture"))
        except (OSError, ValueError):
            seen.append("written just now")


@pytest.mark.parametrize("reader", ["looks all the time", "keeps the file open"])
def test_a_reader_never_makes_the_daemon_fail_or_lose_a_state(rig, reader):
    db, target, requested, bundle = rig
    states, stop, seen, opened = [], threading.Event(), [], []

    async def go():
        async def worker(c, p, f, cancel, progress):
            if reader == "keeps the file open":
                opened.append(path.open())
            for percent in range(0, 100, 20):
                job._record(c, percent=percent, step="reading the videos")
                states.append(json.loads(path.read_text())["percent"])
            return bundle(p, f, c)

        job = hook.WandIngestion(db, EventBus(), target=target, runner=worker, settling_s=0)
        path = hook.state_path(job.root, "capture")
        job.start()
        job.enqueue("capture", requested)
        await job.wait()
        assert job.records["capture"]["state"] == "stored" and job.records["capture"]["attempts"] == 1
        await job.close()
        assert json.loads(path.read_text()) == json.loads(json.dumps(job.records["capture"]))

    threads = [threading.Thread(target=_reading, args=(db, stop, seen)) for _ in range(2)]
    if reader == "looks all the time":
        [t.start() for t in threads]
    try:
        run(go())
    finally:
        stop.set()
        [t.join() for t in threads if t.is_alive()]
        [file.close() for file in opened]
    assert states == [0, 20, 40, 60, 80]


def test_a_running_timing_is_told_while_its_daemon_lives(rig):
    db, target, requested, bundle = rig
    seen = []

    async def go():
        async def worker(c, p, f, cancel, progress):
            job._record(c, percent=45, step="reading the videos")
            seen.append(hook.running_timing(db, "capture"))
            return bundle(p, f, c)

        job = hook.WandIngestion(db, EventBus(), target=target, runner=worker, settling_s=0)
        job.start()
        assert hook.running_timing(db, "capture") is None
        job.enqueue("capture", requested)
        seen.append(hook.running_timing(db, "capture"))
        await job.wait()
        assert hook.running_timing(db, "capture") is None
        job._record("capture", state="queued")
        assert hook.running_timing(db, "capture")
        await job.close()

    run(go())
    assert seen[0][0] == "Queued"
    assert seen[1] == ("Timing…", "3 of 3 cameras · reading the videos", 45)
    # The next start goes on with it; another session's daemon does not.
    assert hook.read_state(db, "capture")["state"] == "queued"
    busy = hook.daemon_lock()
    assert busy.acquire() and hook.running_timing(db, "capture") is None
    busy.release()
