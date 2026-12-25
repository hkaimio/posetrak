# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Offline, explicitly addressed wand admission on disposable session copies."""

from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import contextmanager
import datetime
import json
import math
import multiprocessing
import os
from pathlib import Path
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time

from posetrak.analysis.native_video import (
    UnsupportedOrientation,
    check_calibration_orientation,
    file_view,
)
from posetrak.db import camera_timings
from posetrak.db.db import SESSION_SCHEMA_VERSION
from posetrak.db.manual_sync import dealt_with
from posetrak.db.wand_analysis import (
    _bindings,
    _transaction,
    list_wand_videos,
    read_wand_bundle,
    load_wand_analysis,
    store_wand_candidate,
    select_wand_candidate,
    selected_wand_config_id,
)
from posetrak.db.sync_repository import POLICY, UnsupportedSyncFormat
from posetrak.sync.from_analysis import fingerprint
from posetrak.analysis.quick_wand import decoder_reads_quick, quick_problem
from posetrak.analysis.reusable_wand import decoder_reads_static
from posetrak.sync.qualification_text import advice, timing_words


#: How often an analysis that reads videos looks whether another camera's has arrived.
JOIN_POLL_S = 0.5


class StaleInputs(ValueError):
    """Previously admitted inputs no longer match their authenticated bindings."""


class CamerasFailed(RuntimeError):
    """No camera of an analysis could be timed.

    Args:
        errors: Camera id -> why.
    """

    def __init__(self, errors):
        super().__init__("; ".join(dict.fromkeys(errors.values())))
        self.errors = errors


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_request(path):
    """Read a decode request; its video paths are relative to the request file."""
    request = read_json(path)
    for video in request["videos"]:
        video["path"] = str((Path(path).parent / video["path"]).resolve())
    return request


def read_target(path):
    """(target, decoder options) from a wand target file or a decode request."""
    document = read_json(path)
    if not isinstance(document, dict):
        raise ValueError("Not a wand target or decode request file: " + str(path))
    if "target" in document:
        # A request with videos was made for one analysis, and its options for that one.
        return document["target"], {} if document.get("videos") else document.get("options", {})
    return document, {}


def is_static(target):
    """Whether a wand target stays still: its file says ``"static": true``.

    A static target covers too few image rows to fit a camera's readout, so its analysis
    takes each camera's readout from the camera mode instead (``camera_mode_readouts``).

    Args:
        target: The target, as :func:`read_target` gives it.

    Returns:
        True for a static target.

    Raises:
        ValueError: If ``static`` is present and not true or false.
    """
    value = target.get("static", False)
    if not isinstance(value, bool):
        raise ValueError(f'Wand target "static" must be true or false, not {value!r}')
    return value


NO_HASH = "file hash (SHA-256) not recorded"


def no_readout_text(video):
    """The problem of a camera whose mode has no readout, for a static target."""
    return (f"camera mode {(video.mode_id or '?')[:8]} has no readout, which a static target "
            "cannot fit (set it with: posetrak sync readout set)")


def source_problems(video, static=False):
    """What the capture lacks to analyze this ``WandVideo``; empty when complete.

    Args:
        video: The ``WandVideo``.
        static: Whether the target is static, which needs the mode's readout.

    Returns:
        The problems, in words.
    """
    problems = []
    if video.camera_model is None:
        problems.append("camera mode or intrinsics not recorded")
    elif static and video.readout is None:
        problems.append(no_readout_text(video))
    if not video.sha256:
        problems.append(NO_HASH)
    if not Path(video.path).is_absolute():
        problems.append("stored file path is not absolute")
    elif not Path(video.path).is_file():
        problems.append("file not found")
    if video.first_frame:
        problems.append(f"capture starts at file frame {video.first_frame}, not 0")
    try:
        _check_orientation(video)
    except UnsupportedOrientation as error:
        problems.append(str(error))
    return problems


def source_note(video):
    """What a ``WandVideo``'s analysis assumes without being able to check it; None if nothing."""
    try:
        return _check_orientation(video)
    except UnsupportedOrientation:
        return None  # a problem, not a note


def _check_orientation(video):
    """Check both sizes an analysis relies on: the calibration's own, which its intrinsics are
    for, and the camera mode's, which the analysis takes as the picture size."""
    note = check_calibration_orientation(video.path, video.calibration_size or (None, None))
    model = video.camera_model
    if model is not None:
        check_calibration_orientation(video.path, (model["width"], model["height"]), "camera mode")
    return note


# The decoder's defaults, on which the rule below depends.
_WINDOW_S = 6.0
_HELD_OUT_FRACTION = 0.4
_MINIMUM_CHECK_WINDOWS = 8


def check_windows(durations_s):
    """Held-out windows per camera for files of these durations (None where unknown).

    Each camera takes its windows from its own file, so two cameras are compared only
    where the windows of both fall on the same stretch of the take. They need enough of
    them to cover the cameras' different start times and the stretches where one of them
    loses sight of the wand: at least 48 s, and a quarter of the held-out part of a long
    file. Time and memory grow with the number of windows; on six 4K files of seven to
    eight minutes, eight instead of the decoder's two added about a fifth of the time.
    """
    longest = max((d for d in durations_s if d), default=0.0)
    return max(_MINIMUM_CHECK_WINDOWS,
               math.ceil(longest * _HELD_OUT_FRACTION / _WINDOW_S / 4))


def capture_inputs(capture_id, videos, target, options, *, quick=False):
    """``analyze``'s request and sources for ``WandVideo`` objects, one per camera.

    Options that do not set ``validation_windows`` get ``check_windows`` of the files.
    For a static target (:func:`is_static`) each camera model carries its mode's readout.
    The request keeps the ``static`` key when the installed decoder reads it
    (:func:`~posetrak.analysis.reusable_wand.decoder_reads_static`); an older decoder gets
    the request without it and analyses the target as a moving wand with fixed readouts.

    With *quick* a static target is timed from a few stretches of each video, if the installed decoder can;
    a moving target needs its videos whole.

    Raises:
        ValueError: If a camera lacks mode, intrinsics or hash, two videos share a camera,
            or, for a static target, a camera's mode has no readout.
    """
    static = is_static(target)
    if not (static and decoder_reads_static()):
        target = {k: v for k, v in target.items() if k != "static"}
    options = {"validation_windows": check_windows([v.duration_s for v in videos]), **options}
    if quick and target.get("static") and decoder_reads_quick():
        options["quick"] = True
    cameras = [v.camera_id for v in videos]
    if len(set(cameras)) != len(cameras):
        raise ValueError("One video file per camera; chaptered cameras are not supported")
    rows, sources = [], {}
    for v in videos:
        if v.camera_model is None or not v.sha256:
            raise ValueError(f"Video {v.video_id}: camera mode, intrinsics or hash missing")
        model = v.camera_model
        if static:
            if v.readout is None:
                raise ValueError(f"Video {v.video_id}: {no_readout_text(v)}")
            # These words are in the fingerprint of stored timings: others would have their videos read again.
            model = dict(model, readout_ms=v.readout.readout_ms,
                         provenance=f"{model['provenance']}; readout {v.readout.describe('entered by hand')}")
        common = dict(camera_id=v.camera_id, chapter_index=0)
        rows.append(
            dict(common, video_id=v.video_id, path=str(Path(v.path)), camera_model=model)
        )
        view = file_view(v.path)
        if view is not None and view.rotation:
            rows[-1]["image_rotation_deg"] = view.rotation
        sources[v.video_id] = dict(
            common,
            sha256=v.sha256,
            mode_id=v.mode_id,
            mode=v.mode,
            camera_model=model,
        )
    request = dict(
        schema="sync-device.wand-decode-request.v1",
        target=target,
        options=options,
        emission_group_id="capture:" + capture_id,
        run_id=None,
        videos=rows,
    )
    return request, sources


def default_output(session_path, now=None):
    """A new analysis directory beside the session: ``<stem>.wand-analyses/<YYYYmmdd-HHMMSS>``.

    Args:
        session_path: The session database.
        now: The time to name it by; None for the current time.

    Returns:
        The directory's path; it is not created.
    """
    session_path = Path(session_path)
    stamp = (now or datetime.datetime.now()).strftime("%Y%m%d-%H%M%S")
    return session_path.parent / f"{session_path.stem}.wand-analyses" / stamp


def default_inputs(session, capture_id, *, videos=None, target_path=None, validation_windows=None,
                   quick=False):
    """``analyze``'s request and sources as the "Timing" window makes them.

    Args:
        session: The session database.
        capture_id: The capture.
        videos: The ``WandVideo`` objects to analyze; None for every video of the
            capture that :func:`source_problems` finds complete for the target.
        target_path: The wand target or decode request file; None for the bundled
            target ``posetrak.data.wand.TARGET_PATH``.
        validation_windows: Held-out check windows per camera; None for
            :func:`check_windows` of the files, unless the target file sets them.
        quick: As in :func:`capture_inputs`.

    Returns:
        (request, sources), as :func:`capture_inputs` gives them.

    Raises:
        ValueError: If no video is complete, or as :func:`capture_inputs`.
        OSError: If the target file cannot be read.
    """
    from posetrak.data.wand import TARGET_PATH

    target, options = read_target(target_path or TARGET_PATH)
    if videos is None:
        static = is_static(target)
        videos = [v for v in list_wand_videos(session, capture_id) if not source_problems(v, static)]
    if not videos:
        raise ValueError(f"Capture {capture_id} has no video ready for a wand analysis")
    if validation_windows:
        options = {**options, "validation_windows": validation_windows}
    return capture_inputs(capture_id, videos, target, options, quick=quick)


def write_json(path, value):
    Path(path).write_text(
        json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def replace_json(path, value):
    """Write a JSON file that other programs may be reading.

    Windows refuses to replace an open file. One that stays open is written in place, which is allowed.
    """
    temporary = Path(path).with_suffix(".tmp")
    write_json(temporary, value)
    for _ in range(20):
        try:
            temporary.replace(path)
            return
        except PermissionError:
            time.sleep(0.005)
    write_json(path, value)


def copy_session(source, database):
    """SQLite backup includes committed WAL content; never opens the source writable."""
    source, database = Path(source).resolve(), Path(database).resolve()
    if not source.is_file() or database.exists():
        raise ValueError("Source must exist and the copy must be new")
    if not database.parent.is_dir():
        raise ValueError("Create the scratch parent directory explicitly")
    with sqlite3.connect(source.as_uri() + "?mode=ro", uri=True) as original:
        with sqlite3.connect(database) as destination:
            original.backup(destination)
    return dict(database=str(database), source=str(source))


@contextmanager
def connect(database, *, readonly=False):
    path = Path(database).resolve()
    if not path.is_file():
        raise ValueError("An explicit existing session database is required")
    conn = sqlite3.connect(
        path.as_uri() + ("?mode=ro" if readonly else "?mode=rw"), uri=True
    )
    try:
        conn.execute("PRAGMA foreign_keys=ON")
        if conn.execute("PRAGMA user_version").fetchone()[0] != SESSION_SCHEMA_VERSION:
            raise ValueError(
                "Session schema is not current; migrate a copy with the official migration tools"
            )
        yield conn
        if not readonly:
            conn.commit()
    except BaseException:
        conn.rollback()
        raise
    finally:
        conn.close()


def summary(session, config_id, *, timings=None, reused=False):
    stored = load_wand_analysis(session, config_id)
    q, m = stored["qualification"], stored["manifest"]
    return dict(
        schema="posetrak.wand-demonstrator-summary.v1",
        capture_id=m["capture_id"],
        sync_config_id=config_id,
        selected_sync_config_id=selected_wand_config_id(session, m["capture_id"]),
        reused=reused,
        qualification=dict(status=q["status"], reasons=q["reasons"]),
        cameras={
            c: dict(
                v,
                mode=m["sources"][v["video_id"]]["mode"],
                mode_id=m["sources"][v["video_id"]]["mode_id"],
            )
            for c, v in q["cameras"].items()
        },
        excluded_intervals=q.get("excluded_intervals", []),
        common_usable_spans=q["common_usable_spans"],
        relative_reference=q["relative_reference"],
        uncertainty=q["uncertainty"],
        target_note=q.get("target_note"),  # what to know of the target's survey, None for a survey within the limits
        timings_s=timings or {},
        not_claimed=[
            "Independent physical synchronization accuracy",
            "Absolute UTC alignment",
            "Timing through unsupported frames",
            "Automatic consumer adoption of the capture selection",
            "Extrinsics calibration",
            "Qualified covariance or physical systematic uncertainty",
        ],
    )


def summary_advice(session, value):
    """What a person can do about a timing (:func:`~posetrak.sync.qualification_text.advice`).

    Args:
        session: The session database.
        value: Its :func:`summary`, or what :func:`analyze` returned.

    Returns:
        One sentence, or None when there is nothing to do.
    """
    cameras, dealt = value["cameras"], dealt_with(session, value.get("capture_id"))
    reasons = [*value["qualification"]["reasons"], *(f"{c}:left_out" for c in value.get("left_out", {}))]
    return advice([r for r in reasons if r.split(":")[0] not in dealt],
                  dict(session.execute("SELECT id,label FROM camera_instances")),
                  timed=any(v.get("level", "fine") in ("fine", "coarse") for v in cameras.values()),
                  quick=[c for c, v in cameras.items() if v.get("quick")])


def render_summary(value):
    lines = [
        f"Capture {value['capture_id']}: " + timing_words(
            value["qualification"]["status"], {c: v.get("level", "fine") for c, v in value["cameras"].items()},
            any(v.get("quick") for v in value["cameras"].values()),
            len(value["cameras"]) + len(value.get("left_out", {}))),
        f"Configuration: {value['sync_config_id']} (reused={value['reused']})",
        f"Selected: {value['selected_sync_config_id']}"
        + (" (this timing, selected by itself)" if value.get("selected_by_itself") else ""),
        *([f"Not selected: {value['selection_error']}"] if value.get("selection_error") else []),
        *([value["target_note"]] if value.get("target_note") else []),
        *([f"What to do: {value['advice']}"] if value.get("advice") else []),
        "Reference: image-derived, independently unverified. Uncertainty: unknown.",
    ]
    lines.extend("Reason: " + r for r in value["qualification"]["reasons"])
    for cam, v in value["cameras"].items():
        lines.append(
            f"{cam}: mode {v['mode_id']} {v['mode']}; observed {v['observed_frames']}/{v['native_frames']}; unsupported {v['unsupported_frames']} {v['unsupported_reasons']}"
        )
    for span in value["common_usable_spans"]:
        lines.append(
            f"Common {span['cameras']}: longest {span['longest_span_s']:.6f} s, total {span['total_span_s']:.6f} s in {len(span['observed_spans_s'])} separate spans"
        )
    lines.append("Excluded intervals (end frame exclusive):")
    lines.extend(
        f"  {r['camera_id']} {r['video_id']} [{r['first_frame']}, {r['end_frame']}): {r['reason']}"
        for r in value["excluded_intervals"]
    )
    lines.extend(f"Left out {camera}: {why}" for camera, why in value.get("left_out", {}).items())
    lines.extend(
        f"Earlier analysis {s['sync_config_id']} not compared: {s['reason']}"
        for s in value.get("skipped_analyses", ())
    )
    lines.append("Stage seconds: " + str(value["timings_s"]))
    lines.append("Not claimed: " + "; ".join(value["not_claimed"]))
    return "\n".join(lines) + "\n"


def _decoder_required():
    try:
        from .reusable_wand import _decoder_api

        _decoder_api()
    except (ImportError, RuntimeError) as error:
        raise RuntimeError(
            "Install the optional sync-device decoder: pip install /path/to/sync-device (plus its dependencies)"
        ) from error


def _validation(source, destination, cancelled):
    """Run optional numerical fitting in a bounded, interruptible child process."""
    environment = dict(
        os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1"
    )
    process = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "posetrak.analysis.wand_validation",
            "--bundle",
            str(source),
            "--output",
            str(destination),
        ],
        env=environment,
    )
    try:
        while process.poll() is None:
            if cancelled():
                raise InterruptedError("Wand validation cancelled")
            time.sleep(0.05)
        if process.returncode:
            raise RuntimeError(f"Clock validation failed ({process.returncode})")
    finally:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


def _earlier_analyses(session, capture_id):
    """Load the capture's stored analyses, which a new result may duplicate.

    Return ``(loaded, skipped)``. A record whose timing map has another format
    is skipped without further checks: a new analysis only stores the current
    format, so the two can never be identical. Any other unreadable record might
    be the duplicate and raises StaleInputs.
    """
    loaded, skipped = {}, []
    for key, stored_format in session.execute(
        "SELECT a.sync_config_id, c.format FROM sync_wand_analyses a "
        "LEFT JOIN sync_configs c ON c.id=a.sync_config_id "
        "WHERE json_extract(a.manifest_json, '$.capture_id')=?",
        (capture_id,),
    ).fetchall():
        if stored_format not in (None, POLICY):
            reason = str(UnsupportedSyncFormat(key, stored_format, POLICY))
            skipped.append(dict(sync_config_id=key, reason=reason))
            continue
        try:
            loaded[key] = load_wand_analysis(session, key)
        except ValueError as error:
            raise StaleInputs(str(error)) from error
    return loaded, skipped


def _index_recordings(session, request, sources, cancelled):
    """``{request position: recording}`` for the videos of *request* that the session has
    no verified frame index for, made before any file is read."""
    from .video_index import SessionIndexProvider

    provider = SessionIndexProvider(session)
    recordings = {}
    for i, video in enumerate(request["videos"]):
        if provider.load(video["video_id"], Path(video["path"]), cancelled)[0] is None:
            recordings[i] = provider.record(video["video_id"], Path(video["path"]))
    return recordings


def _publish_indexes(recordings, request, sources, folder, progress):
    """Store the frame index of each recorded video whose pass was written to *folder*;
    a refusal only means that the index is built when a detection first needs it."""
    from .video_index import publish_pass

    for i, recording in recordings.items():
        saved = Path(folder) / f"video-{i:03}.npz"
        video_id = request["videos"][i]["video_id"]
        if not saved.exists():
            message = "frame list not stored: the analysis did not read the whole file"
        else:
            why = publish_pass(recording, saved, video_id, sources[video_id]["sha256"])
            message = (f"frame list not stored: {why}; the video is checked again next run"
                       if why else "frame list stored for next time")
        progress(dict(stage="frame_index", video_id=video_id, message=message))


def _register_earlier(session, capture_id, manifest):
    """Store the cameras of an analysis stored before cameras were stored by themselves, if its files are there."""
    path = manifest.get("offline_admission", {}).get("bundle") or manifest.get("carried", {}).get("path")
    if "camera_timings" in manifest or not path:
        return
    try:
        camera_timings.register(session, capture_id, path)
    except (OSError, ValueError):
        pass  # its videos are read again


def _wanted_windows(session, capture_id, request):
    """``{video id: check windows}`` of a request.

    The number :func:`capture_inputs` takes by default follows from the longest video; each camera gets the
    number for its own video instead, so that no other camera changes what is read of it.
    """
    durations = {v.video_id: v.duration_s for v in list_wand_videos(session, capture_id)}
    videos = [v["video_id"] for v in request["videos"]]
    asked = request.get("options", {}).get("validation_windows")
    if asked != check_windows([durations.get(v) for v in videos]):
        return dict.fromkeys(videos, asked)
    return {v: check_windows([durations.get(v)]) for v in videos}


def _time_cameras(session, capture_id, request, sources, *, camera_dir, output, workers, resource_cap, cache,
                  cancelled, progress, first_pass_dir, pause, again, keep, more, coming):
    """The timing of each camera of *request*: the stored one, or read from its video now.

    Every camera is stored and committed as soon as it is finished, unless the caller has a transaction
    open. One that fails is tried once more and then left out; the others go on.

    Args:
        camera_dir: Folder of the cameras' own bundles, one folder per input. What a stopped analysis
            finished there is taken up.
        output: Folder for temporary files.
        again: As in :func:`analyze`.
        keep: As in :func:`analyze`.
        Others: As :func:`analyze`.

    Returns:
        ``(cameras, failed, request, sources)``: the ``CameraTiming`` of the finished ones, camera id -> the
        error of the others, and the request and sources with the cameras that joined.
    """
    found, todo = _stored_or_not(session, capture_id, request, sources, camera_dir, output, progress, again, keep)
    failed = {}
    if not todo:
        return found, failed, request, sources
    _decoder_required()
    from .wand_capture import analyze_reusable_wand_capture

    commits = not session.in_transaction
    known = camera_timings.check_moment(found)
    moment = multiprocessing.get_context("spawn").Value("d", math.nan if known is None else known)
    stop = threading.Event()
    stopped = lambda: stop.is_set() or cancelled()
    workers = min(workers, len(todo) + coming)
    cap = max(1, (resource_cap or min(24, os.process_cpu_count() or 1)) // workers)
    recordings = {}

    def read(key, source, clear_of, indexes):
        one, folder = todo[key]
        fast = "quick" in one["options"]
        for last in (False, True):
            folder.mkdir(parents=True, exist_ok=True)
            try:
                if not (folder / "validated").exists():
                    if not (folder / "native").exists():
                        lists = Path(indexes) / folder.name
                        lists.mkdir(exist_ok=True)
                        analyze_reusable_wand_capture(
                            one, sources={key: source}, output=folder / "native", capture_id=capture_id,
                            workers=1, resource_cap=cap, cache=cache, cancelled=stopped, progress=progress,
                            first_pass_dir=first_pass_dir,
                            **(dict(moment=moment) if fast else dict(clear_of=clear_of) if clear_of else {}),
                            **(dict(frame_index_dir=lists) if key in recordings and not fast else {}),
                            **(dict(pause=pause) if pause is not None else {}))
                    progress(dict(stage="clock_validation", video_id=key))
                    _validation(folder / "native", folder / "validated", stopped)
                return read_wand_bundle(folder / "validated")
            except (InterruptedError, StaleInputs):
                raise
            except Exception:
                if last or stopped():
                    raise
                # What is there may be damaged, as after a power failure.
                shutil.rmtree(folder, ignore_errors=True)

    with tempfile.TemporaryDirectory(prefix="frame-index-", dir=output) as indexes, \
            ThreadPoolExecutor(workers) as pool:
        jobs = {}

        def submit(keys):
            waiting = dict(request, videos=[todo[key][0]["videos"][0] for key in keys])
            recordings.update((waiting["videos"][i]["video_id"], r)
                              for i, r in _index_recordings(session, waiting, sources, cancelled).items())
            clear_of = camera_timings.quick_checks(found)
            jobs.update((pool.submit(read, key, sources[key], clear_of, indexes), key) for key in keys)

        try:
            submit(list(todo))
            while True:
                if joined := more():
                    before = set(sources)
                    request, sources = joined
                    stored, unread = _stored_or_not(session, capture_id, request, sources, camera_dir, output,
                                                    progress, again, keep, before)
                    found += stored
                    todo.update(unread)
                    submit(list(unread))
                if not jobs:
                    break
                for job in wait(jobs, JOIN_POLL_S, FIRST_COMPLETED).done:
                    key = jobs.pop(job)
                    one, folder = todo[key]
                    try:
                        content = job.result()
                    except (InterruptedError, StaleInputs):
                        raise
                    except Exception as error:
                        failed[sources[key]["camera_id"]] = str(error)
                        progress(dict(stage="finished", video_id=key, status=f"failed: {error}"))
                        continue
                    found += camera_timings.register(session, capture_id, folder / "validated", content)
                    if key in recordings and "quick" not in one["options"] and (Path(indexes) / folder.name).exists():
                        _publish_indexes({0: recordings[key]}, one, sources, Path(indexes) / folder.name, progress)
                    if commits:
                        session.commit()
        except BaseException:
            stop.set()
            raise
    return found, failed, request, sources


def _stored_or_not(session, capture_id, request, sources, camera_dir, output, progress, again, keep, known=()):
    """Look up the timing of each camera of *request*; the arguments are those of :func:`_time_cameras`.

    Args:
        known: Video ids to pass over, looked up before.
        Others: As :func:`_time_cameras`.

    Returns:
        ``(found, todo)``: the stored ``CameraTiming`` list, and for each other camera video id ->
        ``(its own request, the folder of its bundle)``.
    """
    windows = _wanted_windows(session, capture_id, request)
    found, todo = [], {}
    quick = bool(request.get("options", {}).get("quick"))
    for video in request["videos"]:
        key = video["video_id"]
        if key in known:
            continue
        options = camera_timings.own_options(request.get("options", {}), False)
        if windows[key] is not None:
            options["validation_windows"] = windows[key]
        one = dict(request, videos=[video], options=options)
        digest = camera_timings.camera_input(one, sources[key], key)
        either = quick or key in keep
        # A camera timed whole keeps that timing when a quick one is asked for.
        stored = None if key in again else camera_timings.stored_camera(
            session, key, digest, 0 if either else windows[key] or 0)
        if either and not (stored and camera_timings.sound(stored, capture_id)):
            short = dict(one, options=camera_timings.own_options(options, True))
            other = camera_timings.camera_input(short, sources[key], key)
            fast = None if key in again else camera_timings.stored_camera(session, key, other, 0)
            if not stored or (fast and camera_timings.sound(fast, capture_id)):
                stored = fast
            if quick and not stored:
                why = quick_problem(video["path"], options)
                if why is None:
                    one, digest = short, other
                else:
                    progress(dict(stage="whole_instead", video_id=key, message=f"read whole: {why}"))
        if stored:
            found.append(stored)
            progress(dict(stage="finished", video_id=key, status=stored.video["status"], reused=True))
        else:
            todo[key] = (one, Path(camera_dir) / (f"{digest[:16]}-{windows[key] or 0}"
                                                  + (f"-{Path(output).name}" if key in again else "")))
    return found, todo


def _logged_starts(session, capture_id):
    """``{video id: start}`` in seconds of the daemon's clock, for the cameras whose recording it started."""
    from posetrak.db.bookmark_time import _cameras

    return {c.chapters[0][0]: c.start[0] for c in _cameras(session, capture_id) if c.start and c.chapters}


def _timed_before(session, capture_id, analyses):
    """The video ids of the timing in use: the capture's selected one, else the newest usable one."""
    usable = [k for k, a in analyses.items() if a["qualification"]["status"] != "needs-attention"]
    selected = selected_wand_config_id(session, capture_id)
    key = selected if selected in analyses else next(reversed(usable), None)
    return set(analyses[key]["manifest"]["sources"]) if key else set()


def analyze(
    session,
    capture_id,
    *,
    output,
    bundle=None,
    request=None,
    sources=None,
    workers=3,
    resource_cap=None,
    cache=None,
    cancelled=lambda: False,
    progress=lambda e: None,
    input_guard=lambda session: None,
    first_pass_dir=None,
    pause=None,
    camera_dir=None,
    again=frozenset(),
    keep=frozenset(),
    more=lambda: None,
    coming=0,
):
    """Authenticate, analyze, qualify and append once. Never changes selection.

    Each camera is timed by itself and stored (:mod:`posetrak.db.camera_timings`); a camera timed before
    from the same inputs is not read again. The capture's timing is then put together from them. A camera
    that failed, or that would spoil the timing of the others, is left out of it and named in the
    result's ``left_out`` (camera id -> reason); ``failed`` lists the ids of those that failed.
    *camera_dir* holds the cameras' own bundles; None for ``cameras`` beside *output*.

    A request with the option ``quick`` reads a few stretches of each video (:mod:`posetrak.analysis.quick_wand`);
    a camera timed whole before keeps that timing, unless only its quick one passes its own checks, and a video too
    short for it is read whole. *again* names
    videos to read although they have a timing, and *keep* those whose stored timing, quick or whole, will do
    for a request of the whole videos.

    *pause* is a multiprocessing event that holds the camera workers while it is set; the
    caller's *cancelled* has to hold this process the same way
    (:func:`~posetrak.analysis.wand_capture.pausable`). A clock validation that has begun
    finishes, on one thread.

    *more* is asked while videos are read: when the videos of further cameras have arrived, it returns the request
    and sources of all of them, those of the call included, and has put their rows in *session*. They are read as
    soon as a worker is free. *coming* is how many may arrive, whose share of the workers is kept.

    Retained bundles avoid decoding. Existing output is a receipt, not a cache
    authority: every reuse revalidates the original artifacts and host bindings.
    """
    started = time.monotonic()
    times = {}
    left_out, failed = {}, []
    output = Path(output).resolve()
    if (bundle is not None and (request is not None or sources is not None)) or (
        bundle is None and (request is None or sources is None)
    ):
        raise ValueError("Supply either --bundle or both --request and --sources")
    if bundle is not None:
        bundle = Path(bundle).resolve()
        beside = bundle.parent / "run.json"  # of the analysis that made it, which knows what it left out
        made = read_json(beside) if beside.is_file() else {}
        if made.get("bundle") == str(bundle):
            left_out, failed = made.get("left_out", {}), made.get("failed", [])
        values, q, files = read_wand_bundle(bundle)
        request, sources = values["request"], values["sources"]
    else:
        files = None
    if bundle is not None and output.is_relative_to(bundle):
        raise ValueError("Output must be outside immutable input bundle")
    if cancelled():
        raise InterruptedError("Wand admission cancelled")
    progress(dict(stage="authenticate", capture_id=capture_id))
    # An unreadable earlier analysis must refuse before any video is decoded.
    readable, skipped = _earlier_analyses(session, capture_id)
    for note in skipped:
        progress(dict(stage="skipped_analysis", **note))
    try:
        bindings = _bindings(session, capture_id, sources)
    except (ValueError, OSError) as error:
        raise StaleInputs(str(error)) from error
    # Not the worker count or resource cap: they change how fast the analysis runs, never its
    # result, so an analysis run with fewer workers for lack of memory is still reused.
    def fingerprinted():
        return fingerprint(
            dict(
                capture_id=capture_id,
                request=request,
                sources=sources,
                bindings=bindings,
                artifacts=files,
                **(dict(keep=sorted(keep)) if keep else {}),
            )
        )

    input_id = fingerprinted()
    times["authenticate"] = time.monotonic() - started
    receipt_path = output / "run.json"
    retained_run = None
    # The cameras' own timings are looked up for a quick request: one of them may have been read whole since.
    if not output.exists() and bundle is None and not again and not request.get("options", {}).get("quick"):
        for earlier in readable.values():
            record = earlier["manifest"].get("offline_admission")
            if record and record["input_sha256"] == input_id and not record.get("failed"):
                retained_run = record
                bundle = Path(record["bundle"])
                progress(dict(stage="reuse_analysis"))
                break
    if receipt_path.exists():
        old = read_json(receipt_path)
        if old["input_sha256"] != input_id:
            raise StaleInputs(
                "Stale output: source, request, mode, intrinsics or artifact inputs changed"
            )
        bundle = Path(old["bundle"])
    elif output.exists():
        raise ValueError(
            "Incomplete output exists; preserve diagnostics and use a new output directory"
        )
    else:
        output.mkdir(parents=True)
        if bundle is None:
            commits = not session.in_transaction
            for earlier in readable.values():
                _register_earlier(session, capture_id, earlier["manifest"])
            if commits:
                session.commit()  # reading the videos takes minutes, in which others write to the session
            progress(dict(stage="decode"))
            stage = time.monotonic()
            asked = request
            cameras, errors, request, sources = _time_cameras(
                session, capture_id, request, sources, camera_dir=camera_dir or output.parent / "cameras",
                output=output, workers=workers, resource_cap=resource_cap, cache=cache, cancelled=cancelled,
                progress=progress, first_pass_dir=first_pass_dir, pause=pause, again=again, keep=keep,
                more=more, coming=coming)
            if request is not asked:
                bindings = _bindings(session, capture_id, sources)
                input_id = fingerprinted()
            times["native_analysis"] = time.monotonic() - stage
            if not cameras:
                raise CamerasFailed(errors)
            combination, left_out = camera_timings.choose(
                cameras, capture_id, _timed_before(session, capture_id, readable), _logged_starts(session, capture_id))
            left_out.update((camera, f"its timing failed: {error}") for camera, error in errors.items())
            failed = sorted(errors)
            bundle = output / "combined"
            camera_timings.write(combination, bundle)
        if not (bundle / "clock-validation.json").exists():
            _decoder_required()
            progress(dict(stage="clock_validation"))
            if cancelled():
                raise InterruptedError("Wand admission cancelled")
            stage = time.monotonic()
            _validation(bundle, output / "validated", cancelled)
            times["clock_validation"] = time.monotonic() - stage
            bundle = output / "validated"
    progress(dict(stage="qualify"))
    stage = time.monotonic()
    values, q, files = read_wand_bundle(bundle)
    times["qualification"] = time.monotonic() - stage
    expected_files = (
        old["bundle_sha256"]
        if receipt_path.exists()
        else (retained_run["bundle_sha256"] if retained_run else None)
    )
    if expected_files is not None and expected_files != fingerprint(files):
        raise StaleInputs("Stored receipt bundle artifacts changed")
    if not covers(request, sources, values) or values["candidate"]["capture_id"] != capture_id:
        raise StaleInputs("Bundle does not match requested capture inputs")
    record = old if receipt_path.exists() else retained_run or dict(left_out=left_out, failed=failed)
    left_out, failed = record.get("left_out", {}), record.get("failed", [])
    # From here on only the cameras that are in the timing count.
    sources = values["sources"]
    bindings = dict(capture_membership=[m for m in bindings["capture_membership"] if m[0] in sources],
                    video_bindings={k: v for k, v in bindings["video_bindings"].items() if k in sources})
    if cancelled():
        raise InterruptedError("Wand admission cancelled")
    progress(dict(stage="store"))
    stage = time.monotonic()
    with _transaction(session, "wand_offline_admission"):
        input_guard(session)
        try:
            current = _bindings(session, capture_id, sources)
        except (ValueError, OSError) as error:
            raise StaleInputs(str(error)) from error
        if current != bindings:
            raise StaleInputs("Capture bindings changed during analysis")
        # Loaded again: records may have changed while the videos were decoded.
        current_analyses, skipped = _earlier_analyses(session, capture_id)
        matches = []
        for key, stored in current_analyses.items():
            m = stored["manifest"]
            if (
                m["capture_id"] == capture_id
                and m["candidate_sha256"] == fingerprint(values["candidate"])
                and stored["qualification"] == q
                and m["artifacts"] == files
            ):
                matches.append(key)
        reused = bool(matches)
        key = (
            matches[0] if matches else store_wand_candidate(session, capture_id, bundle)
        )
        if not reused:
            raw = session.execute(
                "SELECT manifest_json FROM sync_wand_analyses WHERE sync_config_id=?",
                (key,),
            ).fetchone()[0]
            manifest = json.loads(raw)
            manifest["offline_admission"] = dict(
                input_sha256=input_id,
                bundle=str(bundle),
                bundle_sha256=fingerprint(files),
                initial_timings_s=dict(times),
                left_out=left_out,
                failed=failed,
            )
            session.execute(
                "UPDATE sync_wand_analyses SET manifest_json=?,manifest_sha256=? WHERE sync_config_id=?",
                (json.dumps(manifest, sort_keys=True), fingerprint(manifest), key),
            )
        times["storage"] = time.monotonic() - stage
        times["total"] = time.monotonic() - started
        result = summary(session, key, timings=times, reused=reused)
        initial_times = (
            old.get("initial_timings_s", times)
            if receipt_path.exists()
            else (retained_run["initial_timings_s"] if retained_run else times)
        )
        result["original_run_timings_s"] = initial_times
        result["left_out"], result["failed"] = left_out, failed
        if skipped:
            result["skipped_analyses"] = skipped
        if cancelled():
            raise InterruptedError("Wand admission cancelled before commit")
        # A write failure must roll back admission too. The receipt is checked
        # against the database on reuse, so a later outer rollback is harmless.
        write_json(
            receipt_path,
            dict(
                initial_timings_s=initial_times,
                input_sha256=input_id,
                bundle=str(bundle),
                bundle_sha256=fingerprint(files),
                sync_config_id=key,
                left_out=left_out,
                failed=failed,
            ),
        )
        write_json(output / "summary.json", result)
        (output / "summary.txt").write_text(render_summary(result), encoding="utf-8")
    progress(dict(stage="complete", sync_config_id=key, reused=reused))
    return result


def covers(request, sources, values):
    """Whether an analysis answers a request for some or all of its videos.

    Args:
        request: The decode request.
        sources: Its sources.
        values: ``request`` and ``sources`` of the analysis (:func:`read_wand_bundle`).

    Returns:
        True if the target and options are the same, except for the number of check windows and whether the
        videos were read quickly, and every video of the analysis is one of the request with the same inputs.
        Where the file is does not count: the sources name its hash.
    """
    def inputs(request, source, video_id):
        options = camera_timings.own_options(request.get("options", {}), False)
        return camera_timings.camera_input(dict(request, options=options), source, video_id)

    timed = {v["video_id"] for v in request["videos"]}
    return all(
        v["video_id"] in sources and v["video_id"] in timed
        and inputs(values["request"], values["sources"][v["video_id"]], v["video_id"])
        == inputs(request, sources[v["video_id"]], v["video_id"])
        for v in values["request"]["videos"])


def select(session, capture_id, config_id, bundle, **acks):
    return select_wand_candidate(
        session, capture_id, config_id, bundle, return_details=True, **acks
    )
