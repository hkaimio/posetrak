# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Offline, explicitly addressed wand admission on disposable session copies."""

from contextlib import contextmanager
import datetime
import json
import math
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import time

from posetrak.analysis.native_video import (
    UnsupportedOrientation,
    check_calibration_orientation,
    file_view,
)
from posetrak.db.db import SESSION_SCHEMA_VERSION
from posetrak.db.wand_analysis import (
    _bindings,
    _hash,
    _transaction,
    read_wand_bundle,
    load_wand_analysis,
    store_wand_candidate,
    select_wand_candidate,
    selected_wand_config_id,
)
from posetrak.db.sync_repository import POLICY, UnsupportedSyncFormat
from posetrak.sync.from_analysis import fingerprint
from posetrak.analysis.reusable_wand import decoder_reads_static
from posetrak.sync.qualification_text import state_word


class StaleInputs(ValueError):
    """Previously admitted inputs no longer match their authenticated bindings."""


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
        return document["target"], document.get("options", {})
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
            "cannot fit (set it with: posetrak wand readout set)")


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


def capture_inputs(capture_id, videos, target, options):
    """``analyze``'s request and sources for ``WandVideo`` objects, one per camera.

    Options that do not set ``validation_windows`` get ``check_windows`` of the files.
    For a static target (:func:`is_static`) each camera model carries its mode's readout.
    The request keeps the ``static`` key when the installed decoder reads it
    (:func:`~posetrak.analysis.reusable_wand.decoder_reads_static`); an older decoder gets
    the request without it and analyses the target as a moving wand with fixed readouts.

    Raises:
        ValueError: If a camera lacks mode, intrinsics or hash, two videos share a camera,
            or, for a static target, a camera's mode has no readout.
    """
    static = is_static(target)
    if not (static and decoder_reads_static()):
        target = {k: v for k, v in target.items() if k != "static"}
    options = {"validation_windows": check_windows([v.duration_s for v in videos]), **options}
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
            model = dict(model, readout_ms=v.readout.readout_ms,
                         provenance=f"{model['provenance']}; readout {v.readout.describe()}")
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


def default_inputs(session, capture_id, *, videos=None, target_path=None, validation_windows=None):
    """``analyze``'s request and sources as the "Create wand sync" dialog makes them.

    Args:
        session: The session database.
        capture_id: The capture.
        videos: The ``WandVideo`` objects to analyze; None for every video of the
            capture that :func:`source_problems` finds complete for the target.
        target_path: The wand target or decode request file; None for the bundled
            target ``posetrak.data.wand.TARGET_PATH``.
        validation_windows: Held-out check windows per camera; None for
            :func:`check_windows` of the files, unless the target file sets them.

    Returns:
        (request, sources), as :func:`capture_inputs` gives them.

    Raises:
        ValueError: If no video is complete, or as :func:`capture_inputs`.
        OSError: If the target file cannot be read.
    """
    from posetrak.data.wand import TARGET_PATH
    from posetrak.db.wand_analysis import list_wand_videos

    target, options = read_target(target_path or TARGET_PATH)
    if videos is None:
        static = is_static(target)
        videos = [v for v in list_wand_videos(session, capture_id) if not source_problems(v, static)]
    if not videos:
        raise ValueError(f"Capture {capture_id} has no video ready for a wand analysis")
    if validation_windows:
        options = {**options, "validation_windows": validation_windows}
    return capture_inputs(capture_id, videos, target, options)


def write_json(path, value):
    Path(path).write_text(
        json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def scratch_marker(database):
    return Path(str(Path(database).resolve()) + ".wand-scratch.json")


def copy_session(source, database):
    """SQLite backup includes committed WAL content; never opens the source writable."""
    source, database = Path(source).resolve(), Path(database).resolve()
    if not source.is_file() or database.exists() or scratch_marker(database).exists():
        raise ValueError("Source must exist and scratch database/marker must be new")
    if not database.parent.is_dir():
        raise ValueError("Create the scratch parent directory explicitly")
    with sqlite3.connect(source.as_uri() + "?mode=ro", uri=True) as original:
        with sqlite3.connect(database) as destination:
            original.backup(destination)
    write_json(
        scratch_marker(database),
        dict(
            schema="posetrak.wand-scratch.v1",
            database=str(database),
            source=str(source),
            initial_sha256=_hash(database),
        ),
    )
    return dict(database=str(database), source=str(source))


@contextmanager
def connect(database, *, allow_live=False, readonly=False):
    path = Path(database).resolve()
    if not path.is_file():
        raise ValueError("An explicit existing session database is required")
    if not readonly and not allow_live:
        marker = scratch_marker(path)
        if not marker.is_file():
            raise ValueError(
                "Refuse unmarked/live database; use wand scratch-copy or explicitly --allow-live"
            )
        record = read_json(marker)
        if record.get("schema") != "posetrak.wand-scratch.v1" or record.get(
            "database"
        ) != str(path):
            raise ValueError("Scratch provenance marker does not match database")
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


def render_summary(value):
    lines = [
        f"Capture {value['capture_id']}: {state_word(value['qualification']['status'])}",
        f"Configuration: {value['sync_config_id']} (reused={value['reused']})",
        f"Selected: {value['selected_sync_config_id']}",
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
):
    """Authenticate, analyze, qualify and append once. Never changes selection.

    *pause* is a multiprocessing event that holds the camera workers while it is set; the
    caller's *cancelled* has to hold this process the same way
    (:func:`~posetrak.analysis.wand_capture.pausable`). A clock validation that has begun
    finishes, on one thread.

    Retained bundles avoid decoding. Existing output is a receipt, not a cache
    authority: every reuse revalidates the original artifacts and host bindings.
    """
    started = time.monotonic()
    times = {}
    output = Path(output).resolve()
    if (bundle is not None and (request is not None or sources is not None)) or (
        bundle is None and (request is None or sources is None)
    ):
        raise ValueError("Supply either --bundle or both --request and --sources")
    if bundle is not None:
        bundle = Path(bundle).resolve()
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
    input_id = fingerprint(
        dict(
            capture_id=capture_id,
            request=request,
            sources=sources,
            bindings=bindings,
            artifacts=files,
        )
    )
    times["authenticate"] = time.monotonic() - started
    receipt_path = output / "run.json"
    retained_run = None
    if not output.exists() and bundle is None:
        for earlier in readable.values():
            record = earlier["manifest"].get("offline_admission")
            if record and record["input_sha256"] == input_id:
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
            _decoder_required()
            from .wand_capture import analyze_reusable_wand_capture

            progress(dict(stage="decode"))
            stage = time.monotonic()
            recordings = _index_recordings(session, request, sources, cancelled)
            with tempfile.TemporaryDirectory(prefix="frame-index-", dir=output) as indexes:
                analyze_reusable_wand_capture(
                    request,
                    sources=sources,
                    output=output / "native",
                    capture_id=capture_id,
                    workers=workers,
                    resource_cap=resource_cap,
                    cache=cache,
                    cancelled=cancelled,
                    progress=progress,
                    first_pass_dir=first_pass_dir,
                    **(dict(frame_index_dir=indexes) if recordings else {}),
                    **(dict(pause=pause) if pause is not None else {}),
                )
                _publish_indexes(recordings, request, sources, indexes, progress)
            times["native_analysis"] = time.monotonic() - stage
            bundle = output / "native"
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
    if (
        values["request"] != request
        or values["sources"] != sources
        or values["candidate"]["capture_id"] != capture_id
    ):
        raise StaleInputs("Bundle does not match requested capture inputs")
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
            ),
        )
        write_json(output / "summary.json", result)
        (output / "summary.txt").write_text(render_summary(result), encoding="utf-8")
    progress(dict(stage="complete", sync_config_id=key, reused=reused))
    return result


def select(session, capture_id, config_id, bundle, **acks):
    return select_wand_candidate(
        session, capture_id, config_id, bundle, return_details=True, **acks
    )
