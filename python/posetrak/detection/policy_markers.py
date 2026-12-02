# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Marker and reflective-dot detection on a time map, from verified native frames."""

from contextlib import closing
from dataclasses import dataclass

import numpy as np

from posetrak.analysis.native_source import NativeSource, scan_all
from posetrak.analysis.video_index import SessionIndexProvider
from posetrak.analysis.decoder_configuration import (
    DecoderConfiguration,
    require_decoder_configuration,
)
from posetrak.db.detection_producers import DetectionProducerRepository, MarkerJob
from posetrak.detection.marker_pipeline import (
    DotDetectionConfig,
    FrameSource,
    MarkerCameraInfo,
    dot_run_record,
    process_camera,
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


def _frames_in_range(timeline, video_id: str, start_s: float, end_s: float) -> tuple[int, ...]:
    """Frames of a file timed within [start_s, end_s), and every frame the clock gives no
    time: such a frame cannot be placed outside the range, so it keeps its detections."""
    times = camera_timing(timeline, video_id).times_s
    return tuple(map(int, np.flatnonzero(np.isnan(times) | ((times >= start_s) & (times < end_s)))))


def native_frames(source, index, ordinals, origin: int) -> FrameSource:
    """Every n-th of *ordinals*, counted from frame *origin*, read from the verified source."""
    def every(n: int):
        wanted = [o for o in ordinals if (o - origin) % n == 0]
        with closing(source.selected(index, wanted)) as frames:
            for frame in frames:
                yield frame.reference.ordinal, frame.image.bgr()
    return every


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
    readers = [NativeSource(video.path, video.video_id, cancelled=cancelled,
                            decoder_config=decoder_config,
                            index_provider=SessionIndexProvider(connection))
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
    )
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
        for video, source, index in sources:
            ordinals = selected[video.video_id]
            # Without a coded-marker pass a camera that detects no dots has nothing to decode.
            if ordinals and (detector is not None or video.camera_id in settings.dot_cameras):
                # The stride counts from the first frame of the range; across the files of
                # a recording it counts from the recording's first frame.
                origin = -global_first.get(video.video_id, 0) if recording else ordinals[0]
                count += process_camera(
                    connection, detector, run,
                    MarkerCameraInfo(video.video_id, video.camera_id, video.path, 0.0, 0, 0.0,
                                     video.camera_id),
                    list(settings.marker_ids), settings.frame_step, cancelled,
                    video.camera_id in settings.dot_cameras, settings.dot_config,
                    native_frames(source, index, ordinals, origin),
                    ordinals[-1] + 1 - ordinals[0],
                    sum((o - origin) % settings.frame_step == 0 for o in ordinals), progress,
                )
            if cancelled():
                raise InterruptedError("Marker detection cancelled")
            remaining[video.camera_id] -= 1
            if remaining[video.camera_id] == 0:
                processed.append(video.camera_id)
                if camera_done:
                    camera_done(len(processed), len(remaining))
    except InterruptedError:
        status = "failed"
    except BaseException:
        mark_run_complete(connection, run, "failed")
        raise
    mark_run_complete(connection, run, status)
    return NativeMarkerResult(run, tuple(processed), count, status)
