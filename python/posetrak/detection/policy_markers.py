# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Marker and reflective-dot detection on a time map, from verified native frames."""

import queue
import threading
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from posetrak.calibration.fiducial_markers import MarkerRigDetector
from posetrak.analysis.native_source import NativeSource, scan_all
from posetrak.analysis.video_index import SessionIndexProvider
from posetrak.analysis.decoder_configuration import (
    DecoderConfiguration,
    opencv_thread_budget,
    require_decoder_configuration,
)
from posetrak.db.db import _connect
from posetrak.db.video_indexes import stored_keyframes
from posetrak.db.detection_producers import DetectionProducerRepository, MarkerJob
from posetrak.detection.marker_pipeline import (
    DotDetectionConfig,
    FrameSource,
    MarkerCameraInfo,
    background_sample_frames,
    camera_bytes,
    cameras_in_memory,
    dot_run_record,
    process_camera,
    _DetectorSpec,
    _build_detector,
)
from posetrak.sync.policy_frames import camera_timing
from posetrak.sync.time_map import TimeMap
from app.pose.db_cache import (
    create_marker_detection_run,
    mark_run_complete,
)


@dataclass(frozen=True, slots=True)
class MarkerRunSettings:
    marker_ids: tuple[str, ...]
    dictionary: str
    first_time_s: float
    end_time_s: float
    frame_step: int
    min_marker_perimeter_rate: float | None
    trial_id: str | None
    object_id: str | None
    body_id: str | None
    dot_cameras: frozenset[str] = frozenset()  # camera instance ids that also detect dots
    dot_config: DotDetectionConfig | None = None  # required with dot_cameras


@dataclass(frozen=True, slots=True)
class NativeMarkerResult:
    run_id: str
    cameras: tuple[str, ...]
    frames: int
    status: str


def _frames_in_range(timeline, video_id: str, start_s: float, end_s: float, times=None) -> tuple[int, ...]:
    """Frames of a file timed within [start_s, end_s), and every frame the clock gives no
    time: such a frame cannot be placed outside the range, so it keeps its detections.
    *times* are the file's frame times if the caller has them already (``camera_timing(...).times_s``)."""
    if times is None:
        times = camera_timing(timeline, video_id).times_s
    return tuple(map(int, np.flatnonzero(np.isnan(times) | ((times >= start_s) & (times < end_s)))))


def native_frames(source, index, ordinals, origin: int, *, own_opencv_pool=True) -> FrameSource:
    """Every n-th of *ordinals*, counted from frame *origin*, read from the verified source."""
    def every(n: int):
        wanted = [o for o in ordinals if (o - origin) % n == 0]
        with closing(source.selected(index, wanted, own_opencv_pool=own_opencv_pool)) as frames:
            for frame in frames:
                yield frame.reference.ordinal, frame.image.bgr()
    return every


def native_samples(source, index, wanted, *, own_opencv_pool=True):
    """The frames *wanted*, each run of consecutive ordinals read from the key frame before it
    instead of in one pass over the range: a background sample costs the decoding from there."""
    def read():
        groups = [[wanted[0]]] if wanted else []
        for ordinal in wanted[1:]:
            if ordinal == groups[-1][-1] + 1:
                groups[-1].append(ordinal)
            else:
                groups.append([ordinal])
        for group in groups:
            with closing(source.selected(index, group, own_opencv_pool=own_opencv_pool, seek_lead=0)) as frames:
                for frame in frames:
                    yield frame.reference.ordinal, frame.image.bgr()
    return read


# Share of the machine's decoder thread budget per video that is detected at the same time.
_THREADS_PER_VIDEO = 4


def _detect_side_by_side(path, jobs, workers, decoder_config, cancelled, progress, done, camera_progress=None):
    """Run several videos' detection at a time, each on a connection of its own to the session
    file *path*. *jobs* are ``(camera id, frame total, detect(conn, cancelled, on_progress))``.
    *progress* and *done* are called on the calling thread; *progress* counts the frames of all
    videos together; *camera_progress* is called with (camera id, frames done, frames of the
    camera) as each video advances. A failure or cancellation stops the other videos. Returns the
    number of frames processed."""
    stop = threading.Event()
    updates = queue.SimpleQueue()
    counts = [0] * len(jobs)
    total = sum(job[1] for job in jobs)

    def stopped():
        return stop.is_set() or cancelled()

    def work(i):
        if stopped():
            return 0
        try:
            with closing(_connect(Path(path))) as conn:
                return jobs[i][2](conn, stopped, lambda n, *_: updates.put((i, n)))
        except InterruptedError:
            stop.set()
            return 0
        except BaseException:
            stop.set()
            raise

    def report():
        while not updates.empty():
            i, n = updates.get()
            counts[i] = n
            if progress:
                progress(sum(counts), total, f"{len(jobs)} videos")
            if camera_progress:
                camera_progress(jobs[i][0], n, jobs[i][1])

    frames = 0
    # OpenCV's pool is set once for all readers; they leave it alone.
    with opencv_thread_budget(decoder_config), ThreadPoolExecutor(max_workers=workers) as pool:
        running = {pool.submit(work, i): i for i in range(len(jobs))}
        try:
            while running:
                finished, _ = wait(running, timeout=0.1, return_when=FIRST_COMPLETED)
                report()
                for future in finished:
                    i = running.pop(future)
                    frames += future.result()
                    if not stopped():
                        done(jobs[i][0])
        except BaseException:
            stop.set()
            raise
    return frames


def run_native_markers(
    connection,
    job: MarkerJob,
    detector,
    settings: MarkerRunSettings,
    *,
    decoder_config: DecoderConfiguration,
    cancelled=lambda: False,
    progress=None,
    camera_done=None,
    prepare=None,
    camera_progress=None,
):
    decoder_config = require_decoder_configuration(decoder_config)
    from posetrak.db.recording_policy import RecordingPolicyConfig, RecordingBindingRepository
    recording = isinstance(job.policy, RecordingPolicyConfig)
    if recording:
        job.policy.validate_window(settings.first_time_s,settings.end_time_s)
    repository = DetectionProducerRepository(connection)
    sources = []
    # A completed scan and exact policy comparison precede any canonical row.
    # Every camera gets a producer record, also one this run does not decode: a sequence
    # needs the record of each camera of its timing configuration.
    ledgers = {video.video_id: video.ledger for video in job.policy.configuration.videos}
    readers = [NativeSource(video.path, video.video_id, cancelled=cancelled,
                            decoder_config=decoder_config,
                            index_provider=SessionIndexProvider(connection),
                            timing_ledger=ledgers[video.video_id])
               for video in job.sources]
    cameras = {video.video_id: video.camera_id for video in job.sources}
    indexes = scan_all(readers, report=lambda source, text:
                       prepare and prepare(cameras[source.video_id], text))
    for video, source, index in zip(job.sources, readers, indexes):
        repository.verify_index(job, index)
        sources.append((video, source, index))
    timeline = TimeMap.from_snapshot(job.policy.configuration)
    selected = {video.video_id: _frames_in_range(timeline, video.video_id,
                                                 settings.first_time_s, settings.end_time_s)
                for video, _, _ in sources}
    if not any(selected.values()):
        raise ValueError("No video frames in the requested shared-time range")
    if cancelled():
        raise InterruptedError("Marker detection cancelled before run creation")
    run = create_marker_detection_run(
        connection,
        shot_id=job.policy.capture_id,
        sync_config_id=job.policy.config_id,
        time_start_s=settings.first_time_s,
        time_end_s=settings.end_time_s,
        dictionary=settings.dictionary,
        marker_ids=list(settings.marker_ids),
        min_marker_perimeter_rate=settings.min_marker_perimeter_rate,
        frame_step=settings.frame_step,
        trial_id=settings.trial_id,
        capture_object_id=settings.object_id,
        marker_body_definition_id=settings.body_id,
        decoder_configuration=decoder_config,
        dot_detection_config=(dot_run_record(settings.dot_cameras, settings.dot_config)
                              if settings.dot_cameras else None),
        seg_quality_run_id=settings.dot_config.mask_seg_run if settings.dot_cameras else None,
        seg_revision=settings.dot_config.mask_revision if settings.dot_cameras else None,
    )
    if prepare and settings.dot_cameras and settings.dot_config.uses_background():
        for video, _, _ in sources:
            if video.camera_id in settings.dot_cameras:
                prepare(video.camera_id, "preparing backgrounds")
    processed = []
    count = 0
    status = "complete"
    try:
        for _, _, index in sources:
            repository.register(run, job, index)
        if recording:
            RecordingBindingRepository(connection).register(run, job.policy)
        connection.commit()
        global_first = ({part.source_video_id:part.global_first
                         for selected in job.policy.selections
                         for part in selected.index.split_range(0,selected.index.recording.frame_count)}
                        if recording else {})
        remaining = {v.camera_id:sum(x.camera_id==v.camera_id for x,_,_ in sources) for v,_,_ in sources}
        def done(camera_id):
            remaining[camera_id] -= 1
            if remaining[camera_id] == 0:
                processed.append(camera_id)
                if camera_done:
                    camera_done(len(processed), len(remaining))

        def own_detector(shared):
            # Videos run side by side each get a detector of their own, as one object is not
            # known to be safe to share between threads.
            if shared or detector is None:
                return detector
            return _build_detector(_DetectorSpec(
                settings.dictionary, settings.min_marker_perimeter_rate,
                detector.config if isinstance(detector, MarkerRigDetector) else None))

        def job(video, source, index, own_opencv_pool):
            """(camera id, frames to process, detect) of one video; detect is None if the
            video need not be decoded."""
            ordinals = selected[video.video_id]
            # Without a coded-marker pass a camera that detects no dots has nothing to decode.
            if not ordinals or (detector is None and video.camera_id not in settings.dot_cameras):
                return video.camera_id, 0, None
            # The stride counts from the first frame of the range; across the files of
            # a recording it counts from the recording's first frame.
            origin = -global_first.get(video.video_id, 0) if recording else ordinals[0]
            total = sum((o - origin) % settings.frame_step == 0 for o in ordinals)

            samples = None
            if not recording and video.camera_id in settings.dot_cameras and settings.dot_config.uses_background():
                keyframes = source.key_frames or stored_keyframes(connection, video.video_id, len(index.identities))
                samples = native_samples(source, index, background_sample_frames(
                    ordinals, keyframes, settings.dot_config.bg_sample_count), own_opencv_pool=own_opencv_pool)

            def detect(conn, stopped, on_progress):
                return process_camera(
                    conn, own_detector(own_opencv_pool), run,
                    MarkerCameraInfo(video.video_id, video.camera_id, video.path, 0.0, 0, 0.0,
                                     video.camera_id),
                    list(settings.marker_ids), settings.frame_step, stopped,
                    video.camera_id in settings.dot_cameras, settings.dot_config,
                    native_frames(source, index, ordinals, origin, own_opencv_pool=own_opencv_pool),
                    ordinals[-1] + 1 - ordinals[0], total, on_progress, samples,
                )
            return video.camera_id, total, detect

        # Several videos are taken at a time, each on a connection of its own, which needs a
        # session that is a file.
        session_path = connection.execute("PRAGMA database_list").fetchone()[2]
        jobs = [job(*s, False) for s in sources]
        decoding = [j for j in jobs if j[2]]
        workers = min(len(decoding), decoder_config.resource_cap // _THREADS_PER_VIDEO)
        if settings.dot_cameras and settings.dot_config.uses_background():
            workers = min(workers, cameras_in_memory(len(decoding), camera_bytes(
                settings.dot_config.bg_sample_count, bool(settings.dot_config.mask_seg_run))))
        if session_path and workers > 1:
            for camera_id, _, detect in jobs:
                if detect is None:
                    done(camera_id)
            count = _detect_side_by_side(session_path, decoding, workers, decoder_config,
                                         cancelled, progress, done, camera_progress)
            if cancelled():
                raise InterruptedError("Marker detection cancelled")
        else:
            for video, source, index in sources:
                camera_id, _, detect = job(video, source, index, True)
                if detect is not None:
                    def advance(n, total, name, camera_id=camera_id):
                        if progress:
                            progress(n, total, name)
                        if camera_progress:
                            camera_progress(camera_id, n, total)
                    count += detect(connection, cancelled, advance)
                if cancelled():
                    raise InterruptedError("Marker detection cancelled")
                done(camera_id)
    except InterruptedError:
        status = "failed"
    except BaseException:
        mark_run_complete(connection, run, "failed")
        raise
    mark_run_complete(connection, run, status)
    # Videos finish in any order; the result lists cameras in the order of the job.
    order = list(dict.fromkeys(video.camera_id for video, _, _ in sources))
    return NativeMarkerResult(run, tuple(c for c in order if c in processed), count, status)
